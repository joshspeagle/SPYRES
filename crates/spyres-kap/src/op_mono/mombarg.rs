// SPDX-License-Identifier: GPL-3.0-or-later
//! Mombarg OP monochromatic Rosseland opacity (`#286`, package P2).
//!
//! Ports, from MESA `26.4.1`:
//!
//! - `kap/private/op_eval_mombarg.f90`: the constants (`:35-40`),
//!   `compute_kappa` (`:634-842`), `compute_kappa_grid` (`:847-931`),
//!   `compute_kappa_fast` (`:935-1138`) and `interpolate_kappa`
//!   (`:1142-1170`);
//! - `kap/public/kap_lib.f90`: the process-global state (`:31-41`),
//!   `call_compute_kappa_mombarg` (`:768-852`) and
//!   `call_compute_kappa_grid_mombarg` (`:854-866`).
//!
//! # Arithmetic reproduced
//! - `op_eval_mombarg.f90` does not `use math_lib`, so its `log10` is the
//!   Fortran intrinsic, which the reference build resolves to glibc's
//!   `log10` (the object file imports the libm symbol `log10`). It is
//!   [`spyres_math::libm_log10`] here. `kap_lib.f90`'s `exp10` is
//!   `math_lib`'s, [`spyres_math::exp10`].
//! - `dot_product` is a sequential sum from `0` in index order.
//! - The monochromatic cross-sections of the mixture, `sig_mix_cell`, and the
//!   integrand `sig_int` are single precision (`real`, `:676`, `:870`). The
//!   double-precision `dot_product` is rounded to `f32`; `1/sig_mix_cell(m) +
//!   1/sig_mix_cell(m+1)` is evaluated in `f32`, promoted to `f64` for
//!   `/2.0d0 * dv`, and rounded to `f32` again on assignment; the Rosseland sum
//!   adds each `f32` term to an `f64` accumulator.
//! - `MAXVAL(..., MASK=...)` skips `NaN` entries, is `NaN` only when every
//!   selected entry is `NaN`, and is `-HUGE(1d0)` when the mask selects
//!   nothing; `MINLOC` returns the first index of the minimum, skipping
//!   `NaN`s (`#286` quirk measurements).
//!
//! # Process-global state
//! Upstream keeps `fk_pcg`, `lkap_ross_pcg` and the per-cell cache
//! (`fk_old`, `logT_grid_old`, `logRho_grid_old`, `lkap_grid_old`,
//! `logT_cntr_old`, `logRho_cntr_old`, indexed by cell `k <= nzm = 3000`) in
//! `SAVE` variables of `kap_lib`, shared by every star of the process and
//! never reset. [`MombargKap`] holds the same state; [`mombarg_state`] is the
//! one process-global instance the engine uses, so the per-cell cache
//! persists across Newton iterations, retries and remeshes exactly as
//! upstream's does. The state starts at zero here; MESA's
//! `-finit-real=snan` starts upstream's at a signalling NaN, which no result
//! depends on: a cell is interpolated only after `compute_kappa` has set its
//! whole cache entry.
//!
//! # Where SPYRES errors and upstream does not (`#169`)
//! - Cell `k > nzm = 3000` (or `k < 1`): upstream indexes `fk_old(k,:)` out of
//!   bounds (`kap_lib.f90:36-39,807-830`); [`OpMonoError::Unset`], returned
//!   before any indexing (`#905`).
//! - No `(ii_min, jj_min)` branch matches (`op_eval_mombarg.f90:713-731`,
//!   `:1009-1026`): upstream then reads the unset integers;
//!   [`OpMonoError::Unset`] (`#903`).
//! - A `compute_kappa_fast` "difficult point" stencil entry that no pass ever
//!   found (`:1093-1110`): upstream would read an unset `i_grid`;
//!   [`OpMonoError::Unset`] (`#909`).
//! - The fast branch before any `compute_kappa_grid` (`lkap_ross_pcg` not
//!   associated, `kap_lib.f90:834-839`); [`OpMonoError::Unset`] (`#910`).
//!
//! "Cannot find points for interpolation" (`:780-787`, `:1072-1112`) is
//! upstream's own `ierr = 1`, returned here as [`OpMonoError::Ierr`]; the
//! caller then reads the unset `kap` (`#906`).

use std::sync::{Arc, LazyLock, Mutex, PoisonError, RwLock};

use rayon::prelude::*;
use spyres_chem::NuclideCatalog;
use spyres_math::{exp10, libm_log10};

use super::cubic_interpolator::Interpolator;
use super::master_grid::{MasterGrid, NEL, NP, NPTOT};
use super::OpMonoError;
use crate::types::KapConfig;

/// Cells held by the per-cell cache, `nzm` (`kap_lib.f90:36`).
pub const NZM: usize = 3000;

/// `log10_bohr_radius_sqr` (`op_eval_mombarg.f90:36`).
pub(super) const LOG10_BOHR_RADIUS_SQR: f64 = -16.55280;
/// `logNa`, $\log_{10} N_A$ (`op_eval_mombarg.f90:37`).
pub(super) const LOG_NA: f64 = 23.779_750_912_481_397;
/// `diff_v = v(u(1)) - v(u(nptot))` (`op_eval_mombarg.f90:39`), folded at
/// compile time as gfortran folds the parameter.
const DIFF_V: f64 = 1.055_297_611_731_974_8 - 0.000_105_655_165_898_926_75;
/// `dv = diff_v/nptot` (`op_eval_mombarg.f90:663,867,958`).
#[allow(clippy::cast_precision_loss)]
pub(super) const DV: f64 = DIFF_V / NPTOT as f64;
/// `1.660538782d-24`, the atomic mass unit used for `mH`
/// (`op_eval_mombarg.f90:692,893`).
const AMU_G: f64 = 1.660_538_782e-24;

/// The 17 element names of the Mombarg mixture vector `fk`, in order
/// (`star/private/micro.f90:116-132`, `star/private/kap_support.f90:416-432`,
/// `kap_lib.f90:798-799`).
pub const FK_NAMES: [&str; NEL] = [
    "h1", "he4", "c12", "n14", "o16", "ne20", "na23", "mg24", "al27", "si28",
    "s32", "ar40", "ca40", "cr52", "mn55", "fe56", "ni58",
];

/// The Mombarg mixture vector `fk(1:17)` from a composition, as
/// `star/private/kap_support.f90:413-434` (and `star/private/micro.f90:
/// 113-134` for the centre) build it: for each species in order, its name cut
/// to `character(len=4)` selects the slot of [`FK_NAMES`] and
/// `fk(slot) = xa / W`; then `fk = fk / sum(fk)`.
///
/// `species` yields `(name, W, xa)` per species.
#[must_use]
pub fn mixture_fk<'a>(
    species: impl IntoIterator<Item = (&'a str, f64, f64)>,
) -> [f64; NEL] {
    let mut fk = [0.0_f64; NEL];
    for (name, w, xa) in species {
        // `e_name = chem_isos% name(...)` with `character(len=4) :: e_name`.
        let cut: String = name.chars().take(4).collect();
        let cut = cut.trim_end();
        if let Some(slot) = FK_NAMES.iter().position(|&n| n == cut) {
            fk[slot] = xa / w;
        }
    }
    let mut sum = 0.0_f64;
    for v in fk {
        sum += v;
    }
    for v in &mut fk {
        *v /= sum;
    }
    fk
}

/// A 4x4 stencil, indexed `[ii-1][jj-1]` as upstream's `(ii, jj)`.
pub type Grid4 = [[f64; 4]; 4];

/// Result of [`MombargKap::call_compute_kappa_mombarg`] when the opacity was
/// set (`kap_lib.f90:768-852`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MombargKapResult {
    /// $\kappa$ (cm$^2$ g$^{-1}$), radiative combined with conduction.
    pub kap: f64,
    /// $\partial \ln\kappa / \partial \ln T$.
    pub dlnkap_dlnt: f64,
    /// $\partial \ln\kappa / \partial \ln\rho$.
    pub dlnkap_dlnrho: f64,
    /// $\log_{10} \kappa_{\mathrm{rad}}$ of the cell.
    pub log_kap_rad_cell: f64,
    /// `0`, or `-1` when `combine_rad_with_conduction` found a bad value
    /// (`kap/private/kap_eval.f90:751-781`). With `-1`, `kap` is set and the
    /// derivatives after the bad one are unset upstream (`NaN` here).
    pub ierr: i32,
    /// Which branch produced the radiative opacity.
    pub branch: MombargBranch,
}

/// Branch taken by `call_compute_kappa_mombarg` (`kap_lib.f90:816-841`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MombargBranch {
    /// `compute_kappa` (`:818-826`).
    Compute,
    /// `interpolate_kappa` (`:827-832`).
    Interpolate,
    /// `compute_kappa_fast` with the precomputed grid (`:834-839`).
    Fast,
}

/// Rosseland opacity of one cell and its derivatives, from the bicubic fit:
/// `(lkap_ross_cell, dlnkap_rad_dlnT, dlnkap_rad_dlnRho)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellKappa {
    /// $\log_{10}\kappa_{\mathrm{rad}}$.
    pub lkap_ross_cell: f64,
    /// $\partial \log\kappa_{\mathrm{rad}} / \partial \log T$.
    pub dlnkap_rad_dlnt: f64,
    /// $\partial \log\kappa_{\mathrm{rad}} / \partial \log\rho$.
    pub dlnkap_rad_dlnrho: f64,
}

/// `compute_kappa` output: the cell opacity and the stencil it stores in the
/// per-cell cache.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComputedKappa {
    /// Opacity and derivatives at the cell.
    pub kappa: CellKappa,
    /// `logT_grid(4,4)`.
    pub log_t_grid: Grid4,
    /// `logRho_grid(4,4)`.
    pub log_rho_grid: Grid4,
    /// `lkap_Ross(4,4)`.
    pub lkap_ross: Grid4,
}

// ---------------------------------------------------------------------------
// Shared arithmetic
// ---------------------------------------------------------------------------

/// gfortran's inline `dot_product`: `s = 0; s = s + a(i)*b(i)`.
pub(super) fn dot(a: &[f64; NEL], b: &[f64]) -> f64 {
    let mut s = 0.0_f64;
    for (x, y) in a.iter().zip(b) {
        s += x * y;
    }
    s
}

/// gfortran `MAXVAL(vals, MASK=mask)`: the largest non-`NaN` selected value,
/// `NaN` when every selected value is `NaN`, `-HUGE(1d0)` when none is
/// selected.
#[must_use]
pub fn maxval_masked(vals: &[f64], mask: &[bool]) -> f64 {
    let mut any_selected = false;
    let mut best: Option<f64> = None;
    for (&v, &m) in vals.iter().zip(mask) {
        if !m {
            continue;
        }
        any_selected = true;
        if v.is_nan() {
            continue;
        }
        best = Some(match best {
            Some(b) if v <= b => b,
            _ => v,
        });
    }
    if !any_selected {
        return -f64::MAX;
    }
    best.unwrap_or(f64::NAN)
}

/// gfortran `MINLOC(a, DIM=1)` (0-based here): first index of the smallest
/// non-`NaN` value; index `0` when every value is `NaN`.
#[must_use]
pub fn minloc(a: &[f64]) -> usize {
    let mut best: Option<(usize, f64)> = None;
    for (i, &v) in a.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        match best {
            Some((_, b)) if v >= b => {}
            _ => best = Some((i, v)),
        }
    }
    best.map_or(0, |(i, _)| i)
}

/// `epa_mix_cell(1:1648)` and `amu_mix_cell`
/// (`op_eval_mombarg.f90:686-689, 885-889, 983-987`).
pub(super) fn mix_epa_amu(
    grid: &MasterGrid,
    fk: &[f64; NEL],
) -> (Vec<f64>, f64) {
    let epatom = grid.epatom_flat();
    let epa: Vec<f64> = (0..NP)
        .map(|i| dot(fk, &epatom[i * NEL..(i + 1) * NEL]))
        .collect();
    let amu = dot(fk, grid.amamu());
    (epa, amu)
}

/// `logT = 0.025d0*ite` and
/// `logRho = 0.25d0*jne + log10(amu_mix_cell) - log10(epa_mix_cell) - logNa`
/// (`op_eval_mombarg.f90:695-697, 922-923, 990-991`).
pub(super) fn mix_log_t_rho(
    grid: &MasterGrid,
    epa: &[f64],
    amu: f64,
) -> (Vec<f64>, Vec<f64>) {
    let log_t: Vec<f64> =
        grid.ite().iter().map(|&t| 0.025 * f64::from(t)).collect();
    let log_amu = libm_log10(amu);
    let log_rho: Vec<f64> = grid
        .jne()
        .iter()
        .zip(epa)
        .map(|(&j, &e)| 0.25 * f64::from(j) + log_amu - libm_log10(e) - LOG_NA)
        .collect();
    (log_t, log_rho)
}

/// `log10(amu_mix_cell * mH)` with `mH = chem_isos% W(ih1) * 1.660538782d-24`
/// (`op_eval_mombarg.f90:692-693, 893-894`).
pub(super) fn log_amu_mix(amu: f64) -> Result<f64, OpMonoError> {
    let w_h1 = NuclideCatalog::builtin_ref()
        .get_by_name("h1")
        .map(|e| e.w)
        .ok_or_else(|| {
            OpMonoError::Stop(String::from("chem_isos has no h1 entry"))
        })?;
    let m_h = w_h1 * AMU_G;
    Ok(libm_log10(amu * m_h))
}

/// Rosseland mean cross-section of one OP point `i` (0-based) for the mixture:
/// `sig_mix_cell` in `f32`, then the trapezoid sum over the `v` mesh
/// (`op_eval_mombarg.f90:794-813, 899-917`).
pub(super) fn sig_ross_at(sig: &[f64], fk: &[f64; NEL], i: usize) -> f64 {
    // `sig_mix_cell(m) = dot_product(fk, sig(:,i,m))`, rounded to `real`.
    #[allow(clippy::cast_possible_truncation)]
    let mix: Vec<f32> = (0..NPTOT)
        .map(|m| {
            let off = NEL * (i + NP * m);
            dot(fk, &sig[off..off + NEL]) as f32
        })
        .collect();
    let mut sig_ross = 0.0_f64;
    for m in 0..NPTOT - 1 {
        // `sig_int = (1/sig_mix(m) + 1/sig_mix(m+1))/2.0d0 * dv`: the sum is
        // `real`, `/2.0d0 * dv` is `real(dp)`, the result is stored as `real`.
        let s32: f32 = 1.0_f32 / mix[m] + 1.0_f32 / mix[m + 1];
        #[allow(clippy::cast_possible_truncation)]
        let sig_int = (f64::from(s32) / 2.0 * DV) as f32;
        sig_ross += f64::from(sig_int);
    }
    sig_ross
}

// ---------------------------------------------------------------------------
// Stencil selection (`op_eval_mombarg.f90:699-791, 993-1104`)
// ---------------------------------------------------------------------------

/// Which routine selects the stencil: they differ in the give-up rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilRule {
    /// `compute_kappa`: give up after `tries > 4` (`:780-787`).
    Compute,
    /// `compute_kappa_fast`: after `tries > 2`, the four hard-coded "difficult
    /// points" use a wider stencil, others give up (`:1072-1112`).
    Fast,
    /// `compute_grad`: give up after `tries > 2` (`:206-213`).
    ComputeGrad,
    /// `compute_grad_fast`: after `tries > 2`, the four hard-coded
    /// "difficult points" use a wider stencil, others give up (`:554-587`).
    FastGrad,
}

/// The 4x4 stencil chosen around the cell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stencil {
    /// `logT_grid(ii,jj)`.
    pub log_t: Grid4,
    /// `logRho_grid(ii,jj)`.
    pub log_rho: Grid4,
    /// `i_grid(ii,jj)`, 0-based point index.
    pub i_grid: [[usize; 4]; 4],
    /// `tries` when the loop ended.
    pub tries: i32,
    /// Whether the fast routine used the "difficult point" stencil.
    pub difficult_point: bool,
}

/// Outcome of [`select_stencil`] when upstream gives up.
#[derive(Debug, Clone, PartialEq)]
pub enum StencilFailure {
    /// Upstream returns `ierr = 1` ("Cannot find points for interpolation").
    CannotFindPoints(String),
    /// Upstream reads an unset variable (`#169`).
    Unset(String),
}

/// Select the 4x4 interpolation stencil around $(\log T, \log\rho)$
/// (`op_eval_mombarg.f90:699-791` for [`StencilRule::Compute`],
/// `:993-1104` for [`StencilRule::Fast`]).
///
/// `ite`, `jne`, `log_t` and `log_rho` are the 1648 OP points; `k` is only
/// used in messages.
///
/// # Errors
/// [`StencilFailure`] as documented on its variants.
#[allow(clippy::too_many_lines)]
pub fn select_stencil(
    rule: StencilRule,
    k: usize,
    ite: &[i32],
    jne: &[i32],
    log_t: &[f64],
    log_rho: &[f64],
    log_t_cntr: f64,
    log_rho_cntr: f64,
) -> Result<Stencil, StencilFailure> {
    const ITE_STEP: i32 = 2;
    const JNE_STEP: i32 = 2;
    let routine = match rule {
        StencilRule::Compute => "compute_kappa",
        StencilRule::Fast => "compute_kappa_fast",
        StencilRule::ComputeGrad => "compute_grad",
        StencilRule::FastGrad => "compute_grad_fast",
    };

    // `delta = sqrt((logRho - logRho_cntr)**2/0.25d0 + (logT - logT_cntr)**2
    // /0.025d0)` written as products, as upstream (`:704, :998`).
    let delta: Vec<f64> = log_rho
        .iter()
        .zip(log_t)
        .map(|(&r, &t)| {
            spyres_math::f_sqrt_mesa(
                (r - log_rho_cntr) * (r - log_rho_cntr) / 0.25
                    + (t - log_t_cntr) * (t - log_t_cntr) / 0.025,
            )
        })
        .collect();
    let delta_min_idx = minloc(&delta);
    let ite_min = ite[delta_min_idx];
    let jne_min = jne[delta_min_idx];
    let log_t_min = log_t[delta_min_idx];
    let log_rho_min = log_rho[delta_min_idx];

    // `:713-731` and `:1009-1026`.
    let (ii_min, jj_min): (i32, i32) =
        if log_t_min <= log_t_cntr && log_rho_min <= log_rho_cntr {
            (2, 2)
        } else if log_t_min < log_t_cntr && log_rho_min > log_rho_cntr {
            (2, 3)
        } else if log_t_min > log_t_cntr && log_rho_min < log_rho_cntr {
            (3, 2)
        } else if log_t_min > log_t_cntr && log_rho_min > log_rho_cntr {
            (3, 3)
        } else {
            // `#169, #903`: upstream's if/else-if chain has no else.
            let lines = match rule {
                StencilRule::Compute => "719-731",
                StencilRule::Fast => "1013-1026",
                StencilRule::ComputeGrad => "129-141",
                StencilRule::FastGrad => "481-493",
            };
            return Err(StencilFailure::Unset(format!(
                "{routine} (kap/private/op_eval_mombarg.f90:{lines}): no \
                 branch sets ii_min/jj_min for the nearest OP point \
                 (logT = {log_t_min}, logRho = {log_rho_min}) and the cell \
                 (logT = {log_t_cntr}, logRho = {log_rho_cntr}) at k = {k}, \
                 so upstream reads them unset (#169, #903)"
            )));
        };

    let mut st = Stencil {
        log_t: [[0.0; 4]; 4],
        log_rho: [[0.0; 4]; 4],
        i_grid: [[0; 4]; 4],
        tries: 0,
        difficult_point: false,
    };
    // Which stencil entries some pass has assigned (upstream's are unset
    // locals until then).
    let mut ever_set = [[false; 4]; 4];
    let mut assign = |st: &mut Stencil, ii: usize, jj: usize, i: usize| {
        st.log_t[ii][jj] = log_t[i];
        st.log_rho[ii][jj] = log_rho[i];
        st.i_grid[ii][jj] = i;
        ever_set[ii][jj] = true;
    };

    let mut offset1: i32 = 0;
    let mut offset2: i32 = 0;
    let mut tries: i32 = 0;
    let mut retry = true;
    while retry {
        let mut missing = [[1_i32; 4]; 4];
        retry = false;
        for jj in 1..=4_i32 {
            for ii in 1..=4_i32 {
                let dite = (ii - ii_min + offset1) * ITE_STEP;
                let djne = (jj - jj_min + offset2) * JNE_STEP;
                for i in 0..ite.len() {
                    if ite[i] == ite_min + dite && jne[i] == jne_min + djne {
                        let (a, b) = (idx(ii), idx(jj));
                        assign(&mut st, a, b, i);
                        missing[a][b] = 0;
                    }
                }
            }
        }

        let sum = |i0: usize, i1: usize, j0: usize, j1: usize| -> i32 {
            let mut s = 0;
            for row in &missing[i0..=i1] {
                for v in &row[j0..=j1] {
                    s += v;
                }
            }
            s
        };
        if sum(0, 3, 0, 3) > 0 {
            retry = true;
            // `missing_point(2:4,1:3)` etc., 1-based (ii, jj) ranges.
            if sum(1, 3, 0, 2) == 0 {
                offset1 += 1;
                offset2 -= 1;
            } else if sum(0, 2, 0, 2) == 0 {
                offset1 -= 1;
                offset2 -= 1;
            } else if sum(1, 3, 1, 3) == 0 {
                offset1 += 1;
                offset2 += 1;
            } else if sum(0, 2, 1, 3) == 0 {
                offset1 -= 1;
                offset2 += 1;
            } else if ii_min == 3 && jj_min == 2 {
                offset1 += 2;
                offset2 -= 2;
            } else if ii_min == 2 && jj_min == 3 {
                offset1 -= 2;
                offset2 += 2;
            } else if ii_min == 2 && jj_min == 2 {
                offset1 -= 2;
                offset2 -= 2;
            } else if ii_min == 3 && jj_min == 3 {
                offset1 += 2;
                offset2 -= 1;
            }
        }

        // The give-up test runs after every pass, including one that found
        // every point (`:206, :554, :780, :1072`).
        match rule {
            StencilRule::Compute | StencilRule::ComputeGrad => {
                let (limit, lines) = match rule {
                    StencilRule::Compute => (4, "780-787"),
                    StencilRule::ComputeGrad => (2, "206-213"),
                    _ => unreachable!(),
                };
                if tries > limit {
                    return Err(StencilFailure::CannotFindPoints(format!(
                        "Cannot find points for interpolation {routine} \
                         (kap/private/op_eval_mombarg.f90:{lines}): k = {k}, \
                         ite_min = {ite_min}, jne_min = {jne_min}, logT = \
                         {log_t_cntr}, logRho = {log_rho_cntr}, ii_min = \
                         {ii_min}, jj_min = {jj_min}, offsets = ({offset1}, \
                         {offset2})"
                    )));
                }
            }
            StencilRule::Fast | StencilRule::FastGrad => {
                let lines = if rule == StencilRule::Fast {
                    "1072-1112"
                } else {
                    "554-587"
                };
                if tries > 2 {
                    let difficult = (ite_min == 226
                        && jne_min == 90
                        && ii_min == 2
                        && jj_min == 3)
                        || (ite_min == 226
                            && jne_min == 88
                            && ii_min == 2
                            && jj_min == 2)
                        || (ite_min == 230
                            && jne_min == 88
                            && ii_min == 3
                            && jj_min == 2)
                        || (ite_min == 230
                            && jne_min == 90
                            && ii_min == 3
                            && jj_min == 3);
                    if difficult {
                        for jj in 1..=4_i32 {
                            for ii in 1..=4_i32 {
                                let dite = (ii - ii_min) * 2 * ITE_STEP;
                                let djne = (jj - jj_min - 1) * JNE_STEP;
                                for i in 0..ite.len() {
                                    if ite[i] == ite_min + dite
                                        && jne[i] == jne_min + djne
                                    {
                                        assign(&mut st, idx(ii), idx(jj), i);
                                    }
                                }
                            }
                        }
                        retry = false;
                        st.difficult_point = true;
                    } else {
                        return Err(StencilFailure::CannotFindPoints(format!(
                            "Cannot find points for interpolation \
                             {routine} \
                             (kap/private/op_eval_mombarg.f90:{lines}): \
                             k = {k}, ite_min = {ite_min}, jne_min = \
                             {jne_min}, logT = {log_t_cntr}, logRho = \
                             {log_rho_cntr}, ii_min = {ii_min}, jj_min = \
                             {jj_min}, offsets = ({offset1}, {offset2})"
                        )));
                    }
                }
            }
        }
        tries += 1;
    }
    st.tries = tries;

    if let Some((ii, jj)) = (0..4)
        .flat_map(|jj| (0..4).map(move |ii| (ii, jj)))
        .find(|&(ii, jj)| !ever_set[ii][jj])
    {
        // #169, #909: a difficult-point stencil entry no pass
        // assigned.
        return Err(StencilFailure::Unset(format!(
            "{routine} (kap/private/op_eval_mombarg.f90:1093-1118): the \
             difficult-point stencil entry (ii, jj) = ({}, {}) was never \
             found, so upstream reads logT_grid and i_grid unset at k = {k} \
             (#169, #909)",
            ii + 1,
            jj + 1
        )));
    }
    Ok(st)
}

/// 0-based array index of a 1-based stencil position.
fn idx(one_based: i32) -> usize {
    usize::try_from(one_based - 1).expect("stencil index is in 1..=4")
}

/// The stencil [`compute_kappa`] ([`StencilRule::Compute`]) or
/// [`compute_kappa_fast`] ([`StencilRule::Fast`]) selects for the mixture
/// `fk` at $(\log T, \log\rho)$; for diagnostics and tests.
///
/// # Errors
/// [`StencilFailure`] as the routines meet it.
pub fn stencil_for(
    grid: &MasterGrid,
    fk: &[f64; NEL],
    rule: StencilRule,
    k: usize,
    log_t_cntr: f64,
    log_rho_cntr: f64,
) -> Result<Stencil, StencilFailure> {
    let (epa, amu) = mix_epa_amu(grid, fk);
    let (log_t, log_rho) = mix_log_t_rho(grid, &epa, amu);
    select_stencil(
        rule,
        k,
        grid.ite(),
        grid.jne(),
        &log_t,
        &log_rho,
        log_t_cntr,
        log_rho_cntr,
    )
}

/// Fit the bicubic interpolator to a stencil and evaluate it at the cell
/// (`op_eval_mombarg.f90:820-834, 1124-1136, 1159-1168`): points added with
/// `jj` outer and `ii` inner.
fn fit_and_evaluate(
    log_t_grid: &Grid4,
    log_rho_grid: &Grid4,
    lkap: &Grid4,
    log_t_cntr: f64,
    log_rho_cntr: f64,
) -> Result<CellKappa, OpMonoError> {
    let mut it = Interpolator::new();
    for jj in 0..4 {
        for ii in 0..4 {
            it.add_point(
                log_t_grid[ii][jj],
                log_rho_grid[ii][jj],
                lkap[ii][jj],
            )?;
        }
    }
    let lkap_ross_cell = it.evaluate(log_t_cntr, log_rho_cntr)?;
    let dlnkap_rad_dlnt =
        it.evaluate_deriv(log_t_cntr, log_rho_cntr, true, false)?;
    let dlnkap_rad_dlnrho =
        it.evaluate_deriv(log_t_cntr, log_rho_cntr, false, true)?;
    Ok(CellKappa {
        lkap_ross_cell,
        dlnkap_rad_dlnt,
        dlnkap_rad_dlnrho,
    })
}

pub(super) fn stencil_error(f: StencilFailure) -> OpMonoError {
    match f {
        StencilFailure::CannotFindPoints(msg) => OpMonoError::Ierr(1, msg),
        StencilFailure::Unset(msg) => OpMonoError::Unset(msg),
    }
}

pub(super) fn check_dims(grid: &MasterGrid) -> Result<(), OpMonoError> {
    if grid.dims() == (NEL, NP, NPTOT) {
        Ok(())
    } else {
        Err(OpMonoError::Stop(format!(
            "Mombarg opacity needs the (17, 1648, 10000) master grid, got {:?}",
            grid.dims()
        )))
    }
}

// ---------------------------------------------------------------------------
// The four routines of `op_eval_mombarg.f90`
// ---------------------------------------------------------------------------

/// `compute_kappa` (`op_eval_mombarg.f90:634-842`): Rosseland opacity of one
/// cell from the monochromatic cross-sections of a 4x4 stencil.
///
/// # Errors
/// [`OpMonoError::Ierr`] with `1` where upstream returns `ierr = 1` (no
/// stencil after 6 passes), [`OpMonoError::Unset`] for an unset `ii_min`,
/// [`OpMonoError::Stop`] where the interpolator stops.
pub fn compute_kappa(
    grid: &MasterGrid,
    k: usize,
    fk: &[f64; NEL],
    log_t_cntr: f64,
    log_rho_cntr: f64,
) -> Result<ComputedKappa, OpMonoError> {
    check_dims(grid)?;
    let (epa, amu) = mix_epa_amu(grid, fk);
    let log_amu_mix_cell = log_amu_mix(amu)?;
    let (log_t, log_rho) = mix_log_t_rho(grid, &epa, amu);
    let st = select_stencil(
        StencilRule::Compute,
        k,
        grid.ite(),
        grid.jne(),
        &log_t,
        &log_rho,
        log_t_cntr,
        log_rho_cntr,
    )
    .map_err(stencil_error)?;

    let sig = grid.sig_flat();
    let mut lkap_ross: Grid4 = [[0.0; 4]; 4];
    for jj in 0..4 {
        for ii in 0..4 {
            let sig_ross = sig_ross_at(sig, fk, st.i_grid[ii][jj]);
            // `lkap_Ross = log10_bohr_radius_sqr - log_amu_mix_cell -
            // log10(sig_Ross)` (`:815`).
            lkap_ross[ii][jj] =
                LOG10_BOHR_RADIUS_SQR - log_amu_mix_cell - libm_log10(sig_ross);
        }
    }
    let kappa = fit_and_evaluate(
        &st.log_t,
        &st.log_rho,
        &lkap_ross,
        log_t_cntr,
        log_rho_cntr,
    )?;
    Ok(ComputedKappa {
        kappa,
        log_t_grid: st.log_t,
        log_rho_grid: st.log_rho,
        lkap_ross,
    })
}

/// `compute_kappa_grid` (`op_eval_mombarg.f90:847-931`): $\log_{10}$
/// Rosseland opacity at all 1648 OP points for the mixture `fk`.
///
/// Upstream's two OpenMP loops run over disjoint points `i`, so each entry is
/// computed exactly as a serial loop would; the rayon loop here does the same.
///
/// # Errors
/// [`OpMonoError::Stop`] for a grid of the wrong shape.
pub fn compute_kappa_grid(
    grid: &MasterGrid,
    fk: &[f64; NEL],
) -> Result<Vec<f64>, OpMonoError> {
    check_dims(grid)?;
    let (_epa, amu) = mix_epa_amu(grid, fk);
    let log_amu_mix_cell = log_amu_mix(amu)?;
    let sig = grid.sig_flat();
    let sig_ross: Vec<f64> = (0..NP)
        .into_par_iter()
        .map(|i| sig_ross_at(sig, fk, i))
        .collect();
    // `lkap_ross_pcg = log10_bohr_radius_sqr - log_amu_mix_cell -
    // log10(sig_Ross)` (`:927`). `logT_pcg` and `logRho_pcg` (`:922-923`)
    // are computed upstream but never used.
    Ok(sig_ross
        .iter()
        .map(|&s| LOG10_BOHR_RADIUS_SQR - log_amu_mix_cell - libm_log10(s))
        .collect())
}

/// `compute_kappa_fast` (`op_eval_mombarg.f90:935-1138`): interpolate the
/// precomputed grid `lkap_ross_pcg` of the mixture `fk` (= `fk_pcg`).
///
/// # Errors
/// As [`compute_kappa`], with the fast routine's give-up rule.
pub fn compute_kappa_fast(
    grid: &MasterGrid,
    k: usize,
    fk: &[f64; NEL],
    log_t_cntr: f64,
    log_rho_cntr: f64,
    lkap_ross_pcg: &[f64],
) -> Result<CellKappa, OpMonoError> {
    check_dims(grid)?;
    let (epa, amu) = mix_epa_amu(grid, fk);
    let (log_t, log_rho) = mix_log_t_rho(grid, &epa, amu);
    let st = select_stencil(
        StencilRule::Fast,
        k,
        grid.ite(),
        grid.jne(),
        &log_t,
        &log_rho,
        log_t_cntr,
        log_rho_cntr,
    )
    .map_err(stencil_error)?;
    let mut lkap: Grid4 = [[0.0; 4]; 4];
    for jj in 0..4 {
        for ii in 0..4 {
            lkap[ii][jj] = lkap_ross_pcg[st.i_grid[ii][jj]];
        }
    }
    fit_and_evaluate(&st.log_t, &st.log_rho, &lkap, log_t_cntr, log_rho_cntr)
}

/// `interpolate_kappa` (`op_eval_mombarg.f90:1142-1170`): reuse a stencil
/// stored by an earlier [`compute_kappa`] of the same cell.
///
/// # Errors
/// [`OpMonoError::Stop`] where the interpolator stops.
pub fn interpolate_kappa(
    log_t_cntr: f64,
    log_rho_cntr: f64,
    log_t_grid: &Grid4,
    log_rho_grid: &Grid4,
    lkap_grid: &Grid4,
) -> Result<CellKappa, OpMonoError> {
    fit_and_evaluate(
        log_t_grid,
        log_rho_grid,
        lkap_grid,
        log_t_cntr,
        log_rho_cntr,
    )
}

// ---------------------------------------------------------------------------
// `kap_lib.f90` state and drivers
// ---------------------------------------------------------------------------

/// One cell's entry of the per-cell cache (`kap_lib.f90:37-39`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellCache {
    /// `fk_old(k,:)`.
    pub fk_old: [f64; NEL],
    /// `logT_grid_old(k,:,:)`.
    pub log_t_grid: Grid4,
    /// `logRho_grid_old(k,:,:)`.
    pub log_rho_grid: Grid4,
    /// `lkap_grid_old(k,:,:)`.
    pub lkap_grid: Grid4,
    /// `logT_cntr_old(k)`.
    pub log_t_cntr_old: f64,
    /// `logRho_cntr_old(k)`.
    pub log_rho_cntr_old: f64,
}

impl CellCache {
    const ZERO: Self = Self {
        fk_old: [0.0; NEL],
        log_t_grid: [[0.0; 4]; 4],
        log_rho_grid: [[0.0; 4]; 4],
        lkap_grid: [[0.0; 4]; 4],
        log_t_cntr_old: 0.0,
        log_rho_cntr_old: 0.0,
    };
}

/// `fk_pcg` and `lkap_ross_pcg` (`kap_lib.f90:33,38`).
#[derive(Debug, Clone)]
struct Pcg {
    fk_pcg: [f64; NEL],
    lkap_ross_pcg: Option<Arc<Vec<f64>>>,
}

/// The Mombarg opacity state of `kap_lib` (`kap_lib.f90:31-41`): the grid
/// mixture `fk_pcg`, its opacity grid `lkap_ross_pcg`, and the per-cell cache.
#[derive(Debug)]
pub struct MombargKap {
    pcg: RwLock<Pcg>,
    cells: Box<[Mutex<CellCache>]>,
}

impl Default for MombargKap {
    fn default() -> Self {
        Self::new()
    }
}

/// The process-global Mombarg state used by the engine.
static STATE: LazyLock<MombargKap> = LazyLock::new(MombargKap::new);

/// The process-global [`MombargKap`] (`kap_lib`'s `SAVE` variables).
#[must_use]
pub fn mombarg_state() -> &'static MombargKap {
    &STATE
}

impl MombargKap {
    /// Fresh state: every module variable at zero, no grid.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pcg: RwLock::new(Pcg {
                fk_pcg: [0.0; NEL],
                lkap_ross_pcg: None,
            }),
            cells: (0..NZM).map(|_| Mutex::new(CellCache::ZERO)).collect(),
        }
    }

    /// Cached mixture `fk_pcg` (`kap/public/kap_lib.f90:39,854-866`).
    #[must_use]
    pub fn fk_pcg(&self) -> [f64; NEL] {
        self.pcg
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .fk_pcg
    }

    /// `lkap_ross_pcg`, once a grid has been computed.
    #[must_use]
    pub fn lkap_ross_pcg(&self) -> Option<Arc<Vec<f64>>> {
        self.pcg
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .lkap_ross_pcg
            .clone()
    }

    /// A copy of cell `k`'s cache entry (1-based `k`).
    ///
    /// # Errors
    /// [`OpMonoError::Unset`] for `k` outside `1..=3000`.
    pub fn cell(&self, k: usize) -> Result<CellCache, OpMonoError> {
        Ok(*self.cells[cell_index(k)?]
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
    }

    /// `call_compute_kappa_grid_mombarg` (`kap_lib.f90:854-866`):
    /// `fk_pcg = fk`, then `compute_kappa_grid`.
    ///
    /// # Errors
    /// As [`compute_kappa_grid`].
    pub fn call_compute_kappa_grid_mombarg(
        &self,
        grid: &MasterGrid,
        fk: &[f64; NEL],
    ) -> Result<(), OpMonoError> {
        self.pcg
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .fk_pcg = *fk;
        let lkap = compute_kappa_grid(grid, fk)?;
        self.pcg
            .write()
            .unwrap_or_else(PoisonError::into_inner)
            .lkap_ross_pcg = Some(Arc::new(lkap));
        Ok(())
    }

    /// `call_compute_kappa_mombarg` (`kap_lib.f90:768-852`) for cell `k`
    /// (1-based) with mixture `fk`, at $(\log T, \log\rho)$.
    ///
    /// # Errors
    /// - [`OpMonoError::Ierr`] where upstream returns a nonzero `ierr` with
    ///   its state defined and before setting `kap`: `ierr = 1` from the
    ///   stencil search of `compute_kappa_fast`, or an error of the electron
    ///   conduction (`kap/private/kap_eval.f90:731-735`). The caller retries.
    ///   `interpolate_kappa` sets `ierr = 0` and has no failure path
    ///   (`kap/private/op_eval_mombarg.f90:1157`);
    /// - [`OpMonoError::Unset`] for `k` outside `1..=3000`, an unset `ii_min`,
    ///   the fast branch before any grid was computed, or a failed
    ///   `compute_kappa`, whose store of the cell cache on failure is not
    ///   ported (`#906`);
    /// - [`OpMonoError::Stop`] where upstream stops.
    #[allow(clippy::too_many_arguments)]
    pub fn call_compute_kappa_mombarg(
        &self,
        grid: &MasterGrid,
        cfg: &KapConfig,
        k: usize,
        fk: &[f64; NEL],
        log_t_cntr: f64,
        log_rho_cntr: f64,
        zbar: f64,
    ) -> Result<MombargKapResult, OpMonoError> {
        self.call_with_kernels(
            cfg,
            k,
            fk,
            log_t_cntr,
            log_rho_cntr,
            zbar,
            |fk| compute_kappa(grid, k, fk, log_t_cntr, log_rho_cntr),
            |fk_pcg, lkap| {
                compute_kappa_fast(
                    grid,
                    k,
                    fk_pcg,
                    log_t_cntr,
                    log_rho_cntr,
                    lkap,
                )
            },
        )
    }

    /// The body of [`Self::call_compute_kappa_mombarg`], with its two grid
    /// kernels passed in: `compute` is [`compute_kappa`] of the mixture and
    /// `fast` is [`compute_kappa_fast`] of `fk_pcg` on `lkap_ross_pcg`. Tests
    /// pass kernels that fail, so each branch's failure can be checked
    /// without a master grid.
    #[allow(clippy::too_many_arguments)]
    fn call_with_kernels(
        &self,
        cfg: &KapConfig,
        k: usize,
        fk: &[f64; NEL],
        log_t_cntr: f64,
        log_rho_cntr: f64,
        zbar: f64,
        compute: impl FnOnce(&[f64; NEL]) -> Result<ComputedKappa, OpMonoError>,
        fast: impl FnOnce(&[f64; NEL], &[f64]) -> Result<CellKappa, OpMonoError>,
    ) -> Result<MombargKapResult, OpMonoError> {
        let cell_slot = &self.cells[cell_index(k)?];
        let (fk_pcg, lkap_pcg) = {
            let p = self.pcg.read().unwrap_or_else(PoisonError::into_inner);
            (p.fk_pcg, p.lkap_ross_pcg.clone())
        };
        let mut cell = cell_slot.lock().unwrap_or_else(PoisonError::into_inner);

        // `kap_lib.f90:807-813`.
        let delta = rel_change(fk, &fk_pcg);
        let mut delta2 = rel_change(fk, &cell.fk_old);
        let mut sum_old = 0.0_f64;
        for v in cell.fk_old {
            sum_old += v;
        }
        if sum_old == 0.0 {
            delta2 = 1.0e99;
        }

        let (kappa, branch) = if delta > 1.0e-4 {
            if delta2 > 1.0e-4
                || (log_t_cntr - cell.log_t_cntr_old).abs() > 0.01
                || (log_rho_cntr - cell.log_rho_cntr_old).abs() > 0.1
            {
                // `:818-826`. Upstream stores `fk_old`, `logT_cntr_old` and
                // `logRho_cntr_old` and copies the grid sections out even
                // when `compute_kappa` fails, so a later call near this cell
                // interpolates on those grids (#906). That store is not
                // ported, and the caller would retry, so a failure here is
                // an explicit error and not an `Ierr` the caller retries.
                // The module arrays are `.data` holding `7FF4000000000000`
                // (`objvar_probe.py` on `kap_lib.o`: `fk_old`,
                // `logT_cntr_old`, `logRho_cntr_old`, `logT_grid_old`,
                // `logRho_grid_old`, `lkap_grid_old`).
                let c = compute(fk).map_err(|e| match e {
                        OpMonoError::Ierr(code, msg) => OpMonoError::Unset(format!(
                            "call_compute_kappa_mombarg (kap/public/kap_lib.f90:818-826) at k = {k}: compute_kappa returned ierr = {code} ({msg}); upstream still stores fk_old, logT_cntr_old and logRho_cntr_old, which a later call near this cell reads (#906)"
                        )),
                        other => other,
                    })?;
                cell.log_t_grid = c.log_t_grid;
                cell.log_rho_grid = c.log_rho_grid;
                cell.lkap_grid = c.lkap_ross;
                cell.fk_old = *fk;
                cell.log_t_cntr_old = log_t_cntr;
                cell.log_rho_cntr_old = log_rho_cntr;
                (c.kappa, MombargBranch::Compute)
            } else {
                let c = interpolate_kappa(
                    log_t_cntr,
                    log_rho_cntr,
                    &cell.log_t_grid,
                    &cell.log_rho_grid,
                    &cell.lkap_grid,
                )?;
                (c, MombargBranch::Interpolate)
            }
        } else {
            // #169, #910: no grid yet.
            let lkap = lkap_pcg.ok_or_else(|| {
                OpMonoError::Unset(format!(
                    "call_compute_kappa_mombarg (kap/public/kap_lib.f90:\
                     834-839) at k = {k}: compute_kappa_fast reads \
                     lkap_ross_pcg before any kappa grid was computed \
                     (#169, #910)"
                ))
            })?;
            let c = fast(&fk_pcg, &lkap)?;
            (c, MombargBranch::Fast)
        };
        drop(cell);

        // `kap_lib.f90:843-850`.
        let log_kap_rad_cell = kappa.lkap_ross_cell;
        let kap_rad = exp10(log_kap_rad_cell);
        let (kap, dlnkap_dlnrho, dlnkap_dlnt, ierr) = super::combine_with_ierr(
            cfg,
            log_rho_cntr,
            log_t_cntr,
            zbar,
            kap_rad,
            kappa.dlnkap_rad_dlnrho,
            kappa.dlnkap_rad_dlnt,
        )
        .map_err(|e| match e {
            OpMonoError::Ierr(code, msg) => {
                OpMonoError::Ierr(code, format!("{msg} at k = {k}"))
            }
            other => other,
        })?;
        Ok(MombargKapResult {
            kap,
            dlnkap_dlnt,
            dlnkap_dlnrho,
            log_kap_rad_cell,
            ierr,
            branch,
        })
    }
}

/// `MAXVAL(ABS(fk - old)/old, MASK=old>0)` (`kap_lib.f90:807-808`).
fn rel_change(fk: &[f64; NEL], old: &[f64; NEL]) -> f64 {
    let mut vals = [0.0_f64; NEL];
    let mut mask = [false; NEL];
    for i in 0..NEL {
        vals[i] = (fk[i] - old[i]).abs() / old[i];
        mask[i] = old[i] > 0.0;
    }
    maxval_masked(&vals, &mask)
}

/// 0-based index of the 1-based cell `k` in the `nzm = 3000` cache.
///
/// # Errors
/// [`OpMonoError::Unset`] for `k` outside `1..=3000`, checked before any
/// indexing (#169, #905).
fn cell_index(k: usize) -> Result<usize, OpMonoError> {
    if (1..=NZM).contains(&k) {
        Ok(k - 1)
    } else {
        // #169, #905: upstream indexes fk_old(k,:) out of bounds.
        Err(OpMonoError::Unset(format!(
            "call_compute_kappa_mombarg (kap/public/kap_lib.f90:36-39, \
             807-830): cell k = {k} is outside the per-cell cache \
             fk_old(1:nzm, :) with nzm = {NZM}, which upstream indexes out of \
             bounds (#169, #905)"
        )))
    }
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_mombarg.rs"]
mod tests;
