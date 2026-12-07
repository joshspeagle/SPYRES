// SPDX-License-Identifier: GPL-3.0-or-later
//! Mombarg OP monochromatic radiative-acceleration gradient (`#286`).
//!
//! Ports from MESA `26.4.1`:
//! * `kap/private/op_eval_mombarg.f90`: `compute_grad` (`:45-300`),
//!   `compute_gamma_grid` (`:304-410`), and `compute_grad_fast` (`:414-630`).
//! * `kap/public/kap_lib.f90`: `call_compute_grad_mombarg` (`:712-749`) and
//!   `call_compute_gamma_grid_mombarg` (`:751-766`).

use std::sync::{LazyLock, PoisonError, RwLock};

use rayon::prelude::*;
use spyres_const::PI;
use spyres_math::{libm_log10, log10};

use super::cubic_interpolator::Interpolator;
use super::master_grid::{MasterGrid, NEL, NP, NPTOT};
use super::mombarg::{
    check_dims, dot, log_amu_mix, mix_epa_amu, mix_log_t_rho, select_stencil,
    stencil_error, Grid4, StencilRule, DV, LOG10_BOHR_RADIUS_SQR,
};
use super::OpMonoError;

/// Speed-of-light logarithm `log_c` (`op_eval_mombarg.f90:35`).
const LOG_C: f64 = 10.476_820_702_927_927;

/// Number of gradient precomputed composition slots `ngp` (`kap_lib.f90:35`).
pub const NGP: usize = 2;

/// Output of `compute_grad` (`op_eval_mombarg.f90:45-300`).
#[derive(Debug, Clone, PartialEq)]
pub struct ComputedGrad {
    /// Interpolated $\log_{10} \kappa_{\mathrm{Ross}}$.
    pub lkap_ross_cell: f64,
    /// $\log_{10} g_{\mathrm{rad}}$ across the 17 OP elements (`1..=2` fixed to `-30.0`).
    pub lgrad_cell: [f64; NEL],
    /// Stencil temperatures `logT_grid(4,4)`.
    pub log_t_grid: Grid4,
    /// Stencil densities `logRho_grid(4,4)`.
    pub log_rho_grid: Grid4,
    /// Stencil $\log_{10} \kappa_{\mathrm{Ross}}(4,4)$.
    pub lkap_ross: Grid4,
}

/// Output of `compute_gamma_grid` (`op_eval_mombarg.f90:304-410`).
#[derive(Debug, Clone, PartialEq)]
pub struct GammaGrid {
    /// $\log_{10} \gamma_k(1..=17, 1..=1648)$; rows `0..2` are `NaN` (`#169, #1311`).
    pub lgamm_pcg: Vec<[f64; NP]>,
    /// $\log_{10} \kappa_{\mathrm{Ross}}(1..=1648)$.
    pub lkap_face_pcg: Vec<f64>,
    /// $\log_{10} T(1..=1648)$.
    pub log_t_pcg: Vec<f64>,
    /// $\log_{10} \rho(1..=1648)$.
    pub log_rho_pcg: Vec<f64>,
}

/// Output of `call_compute_grad_mombarg` (`kap/public/kap_lib.f90:712-749`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MombargGradResult {
    /// `logKappa` is never written in upstream (`#169, #1312`), set to `NaN`.
    pub log_kappa: f64,
    /// $\log_{10} g_{\mathrm{rad}}(1..=17)$.
    pub lgrad: [f64; NEL],
}

pub(crate) fn clamp_gamma(g: f64) -> f64 {
    if g < 0.0 {
        10.0e-30
    } else {
        g
    }
}

/// Compute `sig_Ross` and `gamma_k(3..=17)` at OP grid point `i` (0-based)
/// matching `op_eval_mombarg.f90:224-266, 369-399`.
fn point_sig_and_gamma(
    grid: &MasterGrid,
    fk: &[f64; NEL],
    i: usize,
) -> (f64, [f64; NEL - 2]) {
    let sig = grid.sig_flat();
    let eumesh = grid.eumesh_flat();
    #[allow(clippy::cast_possible_truncation)]
    let mix: Vec<f32> = (0..NPTOT)
        .map(|m| {
            let off = NEL * (i + NP * m);
            dot(fk, &sig[off..off + NEL]) as f32
        })
        .collect();

    let mut sig_ross = 0.0_f64;
    for m in 0..NPTOT - 1 {
        let s32 = 1.0_f32 / mix[m] + 1.0_f32 / mix[m + 1];
        #[allow(clippy::cast_possible_truncation)]
        let sig_int = (f64::from(s32) / 2.0 * DV) as f32;
        sig_ross += f64::from(sig_int);
    }

    let mut gamma_tail = [0.0_f64; NEL - 2];
    for (slot, ke) in (2..NEL).enumerate() {
        let mut gam = 0.0_f64;
        for m in 0..NPTOT - 1 {
            let off0 = ke + NEL * (i + NP * m);
            let off1 = ke + NEL * (i + NP * (m + 1));
            gam += eumesh[off0] / f64::from(mix[m])
                + eumesh[off1] / f64::from(mix[m + 1]);
        }
        gamma_tail[slot] = gam / 2.0 * DV;
    }

    (sig_ross, gamma_tail)
}

pub(crate) fn eval_lgrad_from_gamma(
    amamu: &[f64],
    amu_mix_cell: f64,
    lkap_ross_cell: f64,
    lgamm_tail: &[f64; NEL - 2],
    l: f64,
    r: f64,
) -> [f64; NEL] {
    let mut lgamm_cell = [0.0_f64; NEL];
    lgamm_cell[0] = -30.0;
    lgamm_cell[1] = -30.0;
    lgamm_cell[2..NEL].copy_from_slice(lgamm_tail);

    let flux = l / (4.0 * PI * r * r);
    let sf =
        lkap_ross_cell - LOG_C + libm_log10(flux) + libm_log10(amu_mix_cell);

    let mut lgrad_cell = [0.0_f64; NEL];
    for ke in 0..NEL {
        lgrad_cell[ke] = sf + lgamm_cell[ke] - libm_log10(amamu[ke]);
    }
    lgrad_cell[0] = -30.0;
    lgrad_cell[1] = -30.0;
    lgrad_cell
}

fn interp_grid4(
    log_t_grid: &Grid4,
    log_rho_grid: &Grid4,
    vals: &Grid4,
    log_t_face: f64,
    log_rho_face: f64,
) -> Result<f64, OpMonoError> {
    let mut it = Interpolator::new();
    for jj in 0..4 {
        for ii in 0..4 {
            it.add_point(
                log_t_grid[ii][jj],
                log_rho_grid[ii][jj],
                vals[ii][jj],
            )?;
        }
    }
    it.evaluate(log_t_face, log_rho_face)
}

/// Port of `compute_grad` (`kap/private/op_eval_mombarg.f90:45-300`).
///
/// # Errors
/// Returns [`OpMonoError::Ierr`] (`1`) when stencil search exceeds `tries > 2`,
/// [`OpMonoError::Unset`] when `ii_min`/`jj_min` has no matching branch
/// (`#169, #903`), or [`OpMonoError::Stop`] on bad grid dimensions or interpolator errors.
#[allow(clippy::too_many_arguments)]
pub fn compute_grad(
    grid: &MasterGrid,
    k: usize,
    fk: &[f64; NEL],
    log_t_face: f64,
    log_rho_face: f64,
    l: f64,
    r: f64,
) -> Result<ComputedGrad, OpMonoError> {
    check_dims(grid)?;
    let (epa, amu) = mix_epa_amu(grid, fk);
    let log_amu_mix_cell = log_amu_mix(amu)?;
    let (log_t, log_rho) = mix_log_t_rho(grid, &epa, amu);

    let st = select_stencil(
        StencilRule::ComputeGrad,
        k,
        grid.ite(),
        grid.jne(),
        &log_t,
        &log_rho,
        log_t_face,
        log_rho_face,
    )
    .map_err(stencil_error)?;

    let mut lkap_ross: Grid4 = [[0.0; 4]; 4];
    let mut lgamm_grids: [Grid4; NEL - 2] = [[[0.0; 4]; 4]; NEL - 2];
    for jj in 0..4 {
        for ii in 0..4 {
            let (sig_ross, gamma_tail) =
                point_sig_and_gamma(grid, fk, st.i_grid[ii][jj]);
            lkap_ross[ii][jj] =
                LOG10_BOHR_RADIUS_SQR - log_amu_mix_cell - libm_log10(sig_ross);
            for (slot, &g) in gamma_tail.iter().enumerate() {
                lgamm_grids[slot][ii][jj] = libm_log10(clamp_gamma(g));
            }
        }
    }

    let lkap_ross_cell = interp_grid4(
        &st.log_t,
        &st.log_rho,
        &lkap_ross,
        log_t_face,
        log_rho_face,
    )?;

    let mut lgamm_tail = [0.0_f64; NEL - 2];
    for (slot, out) in lgamm_tail.iter_mut().enumerate() {
        *out = interp_grid4(
            &st.log_t,
            &st.log_rho,
            &lgamm_grids[slot],
            log_t_face,
            log_rho_face,
        )?;
    }

    let lgrad_cell = eval_lgrad_from_gamma(
        grid.amamu(),
        amu,
        lkap_ross_cell,
        &lgamm_tail,
        l,
        r,
    );
    Ok(ComputedGrad {
        lkap_ross_cell,
        lgrad_cell,
        log_t_grid: st.log_t,
        log_rho_grid: st.log_rho,
        lkap_ross,
    })
}

/// Port of `compute_gamma_grid` (`kap/private/op_eval_mombarg.f90:304-410`).
///
/// Upstream leaves `gamma_k(1:2, :)` uninitialized before `where (gamma_k < 0.0d0)`
/// and `log10(gamma_k)` (`#169, #1311`); rows `0..2` in [`GammaGrid::lgamm_pcg`]
/// are explicitly populated with `f64::NAN`.
///
/// # Errors
/// Returns [`OpMonoError::Stop`] if `grid` does not have `(17, 1648, 10000)` shape.
pub fn compute_gamma_grid(
    grid: &MasterGrid,
    fk_all: &[f64; NEL],
) -> Result<GammaGrid, OpMonoError> {
    check_dims(grid)?;
    let (epa, amu) = mix_epa_amu(grid, fk_all);
    let log_amu_mix_cell = log_amu_mix(amu)?;
    let (log_t_pcg, log_rho_pcg) = mix_log_t_rho(grid, &epa, amu);

    let per_pt: Vec<(f64, [f64; NEL - 2])> = (0..NP)
        .into_par_iter()
        .map(|i| point_sig_and_gamma(grid, fk_all, i))
        .collect();

    let mut lkap_face_pcg = Vec::with_capacity(NP);
    let mut lgamm_pcg = vec![[f64::NAN; NP]; NEL];
    for (i, (sig_ross, gamma_tail)) in per_pt.into_iter().enumerate() {
        lkap_face_pcg.push(
            LOG10_BOHR_RADIUS_SQR - log_amu_mix_cell - libm_log10(sig_ross),
        );
        for (slot, &g) in gamma_tail.iter().enumerate() {
            lgamm_pcg[slot + 2][i] = libm_log10(clamp_gamma(g));
        }
    }

    Ok(GammaGrid {
        lgamm_pcg,
        lkap_face_pcg,
        log_t_pcg,
        log_rho_pcg,
    })
}

/// Port of `compute_grad_fast` (`kap/private/op_eval_mombarg.f90:414-630`).
///
/// # Errors
/// Returns [`OpMonoError::Ierr`] (`1`) when stencil search fails,
/// [`OpMonoError::Unset`] on `#903` or `#909` gaps, or [`OpMonoError::Stop`] on
/// mismatched grid/array lengths.
#[allow(clippy::too_many_arguments)]
pub fn compute_grad_fast(
    grid: &MasterGrid,
    k: usize,
    fk: &[f64; NEL],
    log_t_face: f64,
    log_rho_face: f64,
    l: f64,
    r: f64,
    log_t_pcg: &[f64],
    log_rho_pcg: &[f64],
    lgamm_pcg: &[[f64; NP]],
    lkap_face_pcg: &[f64],
) -> Result<[f64; NEL], OpMonoError> {
    check_dims(grid)?;
    if log_t_pcg.len() != NP
        || log_rho_pcg.len() != NP
        || lkap_face_pcg.len() != NP
        || lgamm_pcg.len() != NEL
    {
        return Err(OpMonoError::Stop(format!(
            "compute_grad_fast: expected NP={NP} and NEL={NEL} slices"
        )));
    }
    let amu_mix_cell = dot(fk, grid.amamu());
    compute_grad_fast_raw(
        k,
        amu_mix_cell,
        grid.ite(),
        grid.jne(),
        grid.amamu(),
        log_t_face,
        log_rho_face,
        l,
        r,
        log_t_pcg,
        log_rho_pcg,
        lgamm_pcg,
        lkap_face_pcg,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compute_grad_fast_raw(
    k: usize,
    amu_mix_cell: f64,
    ite: &[i32],
    jne: &[i32],
    amamu: &[f64],
    log_t_face: f64,
    log_rho_face: f64,
    l: f64,
    r: f64,
    log_t_pcg: &[f64],
    log_rho_pcg: &[f64],
    lgamm_pcg: &[[f64; NP]],
    lkap_face_pcg: &[f64],
) -> Result<[f64; NEL], OpMonoError> {
    let st = select_stencil(
        StencilRule::FastGrad,
        k,
        ite,
        jne,
        log_t_pcg,
        log_rho_pcg,
        log_t_face,
        log_rho_face,
    )
    .map_err(stencil_error)?;

    let mut lkap_ross: Grid4 = [[0.0; 4]; 4];
    let mut lgamm_grids: [Grid4; NEL - 2] = [[[0.0; 4]; 4]; NEL - 2];
    for jj in 0..4 {
        for ii in 0..4 {
            let ik = st.i_grid[ii][jj];
            lkap_ross[ii][jj] = lkap_face_pcg[ik];
            for slot in 0..(NEL - 2) {
                lgamm_grids[slot][ii][jj] = lgamm_pcg[slot + 2][ik];
            }
        }
    }

    let lkap_ross_cell = interp_grid4(
        &st.log_t,
        &st.log_rho,
        &lkap_ross,
        log_t_face,
        log_rho_face,
    )?;

    let mut lgamm_tail = [0.0_f64; NEL - 2];
    for (slot, out) in lgamm_tail.iter_mut().enumerate() {
        *out = interp_grid4(
            &st.log_t,
            &st.log_rho,
            &lgamm_grids[slot],
            log_t_face,
            log_rho_face,
        )?;
    }

    Ok(eval_lgrad_from_gamma(
        amamu,
        amu_mix_cell,
        lkap_ross_cell,
        &lgamm_tail,
        l,
        r,
    ))
}

#[derive(Debug, Default)]
struct GradSlot {
    fk: [f64; NEL],
    grid: Option<GammaGrid>,
}

/// Process-global `kap_lib` gradient grid cache (`kap/public/kap_lib.f90:35-39`).
#[derive(Debug, Default)]
pub struct MombargGradState {
    slots: RwLock<[GradSlot; NGP]>,
}

static GRAD_STATE: LazyLock<MombargGradState> =
    LazyLock::new(MombargGradState::default);

/// Global [`MombargGradState`] backing `call_compute_gamma_grid_mombarg` and
/// `call_compute_grad_mombarg`.
#[must_use]
pub fn mombarg_grad_state() -> &'static MombargGradState {
    &GRAD_STATE
}

impl MombargGradState {
    /// Port of `call_compute_gamma_grid_mombarg` (`kap/public/kap_lib.f90:751-766`).
    ///
    /// `j` is 1-based (`1..=NGP`).
    ///
    /// # Errors
    /// Returns [`OpMonoError::Unset`] if `j` is outside `1..=2` (`#169, #1312`),
    /// or propagates [`compute_gamma_grid`] errors.
    pub fn call_compute_gamma_grid_mombarg(
        &self,
        grid: &MasterGrid,
        j: i32,
        fk: &[f64; NEL],
    ) -> Result<(), OpMonoError> {
        let idx = usize::try_from(j - 1)
            .ok()
            .filter(|&s| s < NGP)
            .ok_or_else(|| {
                OpMonoError::Unset(format!(
                    "call_compute_gamma_grid_mombarg (kap/public/kap_lib.f90:\
                     751-766): j = {j} outside 1..={NGP} (#169, #1312)"
                ))
            })?;
        let computed = compute_gamma_grid(grid, fk)?;
        let mut guard =
            self.slots.write().unwrap_or_else(PoisonError::into_inner);
        guard[idx].fk = *fk;
        guard[idx].grid = Some(computed);
        Ok(())
    }

    /// Port of `call_compute_grad_mombarg` (`kap/public/kap_lib.f90:712-749`).
    ///
    /// When `j == -1`, evaluates both precomputed slots `1` and `2` and blends
    /// `lgrad = lgrad1 * blend + lgrad2 * (1 - blend)`. Otherwise `j` must be in
    /// `1..=2`. Note upstream never writes `logKappa` (`#169, #1312`), so
    /// [`MombargGradResult::log_kappa`] is `f64::NAN`.
    ///
    /// # Errors
    /// Returns [`OpMonoError::Unset`] if `j` is invalid or the required gamma
    /// grid slot has not yet been computed (`#169, #1312`), or propagates
    /// [`compute_grad_fast`] errors.
    #[allow(clippy::too_many_arguments)]
    pub fn call_compute_grad_mombarg(
        &self,
        grid: &MasterGrid,
        k: usize,
        j: i32,
        blend: f64,
        _fk: &[f64; NEL],
        t_face: f64,
        rho_face: f64,
        l: f64,
        r: f64,
    ) -> Result<MombargGradResult, OpMonoError> {
        let log_t_face = log10(t_face);
        let log_rho_face = log10(rho_face);

        let guard = self.slots.read().unwrap_or_else(PoisonError::into_inner);
        let run_slot = |slot_idx: usize| -> Result<[f64; NEL], OpMonoError> {
            let slot = &guard[slot_idx];
            let g = slot.grid.as_ref().ok_or_else(|| {
                OpMonoError::Unset(format!(
                    "call_compute_grad_mombarg (kap/public/kap_lib.f90:\
                     732-748): gamma grid slot {} not yet initialized (#169, #1312)",
                    slot_idx + 1
                ))
            })?;
            compute_grad_fast(
                grid,
                k,
                &slot.fk,
                log_t_face,
                log_rho_face,
                l,
                r,
                &g.log_t_pcg,
                &g.log_rho_pcg,
                &g.lgamm_pcg,
                &g.lkap_face_pcg,
            )
        };

        let lgrad = if j == -1 {
            let lgrad1 = run_slot(0)?;
            let lgrad2 = run_slot(1)?;
            let mut blended = [0.0_f64; NEL];
            for i in 0..NEL {
                blended[i] = lgrad1[i] * blend + lgrad2[i] * (1.0 - blend);
            }
            blended
        } else if (1..=NGP as i32).contains(&j) {
            run_slot((j - 1) as usize)?
        } else {
            return Err(OpMonoError::Unset(format!(
                "call_compute_grad_mombarg (kap/public/kap_lib.f90:732-748): \
                 j = {j} outside {{ -1, 1..={NGP} }} (#169, #1312)"
            )));
        };

        Ok(MombargGradResult {
            log_kappa: f64::NAN,
            lgrad,
        })
    }
}
