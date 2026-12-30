// SPDX-License-Identifier: GPL-3.0-or-later
//! Adiabatic hydrostatic initial model builder (`build_initial_model`,
//! `PSerrfunc`, `derivs`, `get_kap_from_rhoT`, `get_TRho_from_PS` in
//! `star/private/create_initial_model.f90:70-501`, and `init.f90:950-966`).
//!
//! Uses a 2D Newton shooting solve in `(Pc, S)` with fourth-order Runge-Kutta
//! outward integration in pressure to match target mass `M` and radius `R`
//! down to optical depth `tau = 2/3`. Zero `spyres-star` dependency and zero
//! process-wide mutable state.
//!
//! Departure from MESA (`#2205`): replaces MESA's nested `eosPT_get_T` /
//! `eosDT_get_Rho` inversion (`create_initial_model.f90:463-499`) with a
//! coupled 2x2 Newton solve for `(ln_rho, ln_T)` from `(ln_P, ln_S)` (total
//! `P = P_gas + P_rad`) using one [`FastEos::eval_zone`] evaluation per
//! iteration, warm-started from the previous RK stage (and with shoot 0's
//! center solved serially first so shoots 1 and 2 start from `center0`,
//! matching serial execution bit-for-bit). The three RK4 outward integrations
//! per shooting iteration run in parallel via nested `rayon::join` (zero `Vec`
//! allocations, matching MESA's `!$OMP PARALLEL DO` at
//! `create_initial_model.f90:176-188`). `FastEos` (and its hoisted
//! `SpeciesProps`) is constructed once per build. Same target physics and
//! tolerance (`<= 1e-6` on both residuals); hard error after 30 iterations
//! with no fallback to the nested inversion.
//!
//! Departure from MESA (#2393): outer shooting solves in (ln Pc, ln S) with
//! step-halving backtracking instead of damped linear (Pc, S)
//! (create_initial_model.f90:192-206).

use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{
    AVO, BOLTZM, BOLTZ_SIGMA, CRAD, FOUR_THIRDS_PI, KERG, LN10, MP, M_SUN,
    ONE_THIRD, PI, PI4, SECYER, STANDARD_CGRAV, TWO_THIRDS,
};
use spyres_eos::{EosConfig, I_LN_PGAS, I_LN_S};
use spyres_kap::{get_kap_results, KapConfig};
use spyres_math::{exp, hypot, log, log10, log1p, powi};
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_eos::FastEos;

use crate::error::ToyError as StarError;
use crate::init_mod::{
    apply_overrides, LoadedModel, ModHeader, StartOverrides,
};
use crate::init_prems::standard_metals_xa;
use crate::init_zams::resolve_initial_y;
use crate::species::Species;

const NZMAX: usize = 100_000;
const TAU_SURFACE: f64 = 2.0 / 3.0;
const T_MIN_INTEGRATION: f64 = 150.0;
const EOS_MAX_ITER: usize = 30;
const EOS_RES_TOL: f64 = 1.0e-6;
const EOS_MAX_STEP_LN: f64 = 2.0;
const EOS_FD_STEP_LN: f64 = 1.0e-6;
const EOS_BACKTRACK_ALPHAS: [f64; 5] = [1.0, 0.5, 0.25, 0.125, 0.0625];
const EOS_LOG_T_GUESS: f64 = 4.0;
const FD_REL_STEP: f64 = 0.01;
const OUTER_MAX_STEP_LN: f64 = 2.0;
const MAX_BACKTRACK: i32 = 12;
const INIT_DT_YR_SEC: f64 = 1.0e-5 * SECYER;

/// Typed inputs for [`build_initial_model`], matching MESA `26.4.1` defaults
/// (`star/defaults/star_job.defaults:518-559`).
#[derive(Debug, Clone, PartialEq)]
pub struct InitialModelSpec {
    /// Target mass `mass_in_gm_for_create_initial_model` (`g`).
    pub mass_g: f64,
    /// Target radius `radius_in_cm_for_create_initial_model` (`cm`).
    pub radius_cm: f64,
    /// Initial metallicity `initial_z`.
    pub initial_z: f64,
    /// Initial helium mass fraction `initial_y` (`< 0.0` uses
    /// [`resolve_initial_y`]).
    pub initial_y: f64,
    /// Solar metal mixture index `initial_zfracs` (`3` = GS98).
    pub initial_zfracs: i32,
    /// `dump_missing_metals_into_heaviest`.
    pub dump_missing_metals_into_heaviest: bool,
    /// Integration step accuracy `initial_model_eps` (default `0.05`).
    pub initial_model_eps: f64,
    /// Initial guess `center_logP_1st_try_for_create_initial_model`
    /// (`log10(dyn cm^-2)`, default `10.9`).
    pub center_log_p_1st_try: f64,
    /// Initial guess `entropy_1st_try_for_create_initial_model`
    /// (in units of `k_B / m_p`, default `11.5`).
    pub entropy_1st_try: f64,
    /// Maximum Newton tries `max_tries_for_create_initial_model` (default
    /// `100`).
    pub max_tries: usize,
    /// Relative mass tolerance `abs_e01_tolerance_for_create_initial_model`
    /// (default `1e-4`).
    pub abs_e01_tol: f64,
    /// Relative radius tolerance `abs_e02_tolerance_for_create_initial_model`
    /// (default `1e-4`).
    pub abs_e02_tol: f64,
    /// Post-build relax step count `initial_model_relax_num_steps` (default
    /// `10`).
    pub relax_num_steps: i64,
    /// Target network name.
    pub net_name: String,
    /// EOS configuration.
    pub eos_cfg: EosConfig,
    /// Opacity configuration.
    pub kap_cfg: KapConfig,
    /// Optional `&star_job` scalar overrides.
    pub overrides: StartOverrides,
}

impl InitialModelSpec {
    /// Creates an [`InitialModelSpec`] populated with MESA `26.4.1` defaults.
    #[must_use]
    pub fn new(mass_g: f64, radius_cm: f64, initial_z: f64) -> Self {
        Self {
            mass_g,
            radius_cm,
            initial_z,
            initial_y: -1.0,
            initial_zfracs: 3,
            dump_missing_metals_into_heaviest: false,
            initial_model_eps: 0.05,
            center_log_p_1st_try: 10.9,
            entropy_1st_try: 11.5,
            max_tries: 100,
            abs_e01_tol: 1.0e-4,
            abs_e02_tol: 1.0e-4,
            relax_num_steps: 10,
            net_name: String::from("basic.net"),
            eos_cfg: EosConfig::default(),
            kap_cfg: KapConfig {
                zbase: initial_z,
                ..KapConfig::default()
            },
            overrides: StartOverrides::default(),
        }
    }
}

struct CompCtx<'a> {
    eos: &'a FastEos,
    spec: &'a InitialModelSpec,
    xa: &'a [f64],
    x: f64,
    z: f64,
    zbar: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    xne: f64,
}

/// Output of [`build_initial_model_with_stats`], carrying shooting diagnostics
/// so callers (rather than library code) decide whether to report them.
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltInitialModel {
    /// Constructed stellar model (`State`, `ModHeader`, `dt_next`).
    pub model: LoadedModel,
    /// Number of 2D Newton shooting iterations executed.
    pub shoots: u64,
    /// Total [`FastEos::eval_zone`] evaluations summed deterministically
    /// (`center + base + dPc + dS`).
    pub eos_evals: u64,
}

#[derive(Debug, Clone, PartialEq)]
struct IntegratedProfile {
    rg: Vec<f64>,
    mg: Vec<f64>,
    pg: Vec<f64>,
    tg: Vec<f64>,
    taug: Vec<f64>,
    lg: Vec<f64>,
    rhog: Vec<f64>,
    int_dm_tg: Vec<f64>,
    mass: f64,
    radius: f64,
}

/// Converts relative residuals `e_rel = [(M - M_t)/M_t, (R - R_t)/R_t]` into
/// log-ratio residuals `f_log = [ln(M / M_t), ln(R / R_t)]` via `log1p`.
fn log_ratio_from_rel(e_rel: [f64; 2]) -> Result<[f64; 2], StarError> {
    if !(e_rel[0].is_finite()
        && e_rel[1].is_finite()
        && e_rel[0] > -1.0
        && e_rel[1] > -1.0)
    {
        return Err(StarError::Model(format!(
            "create_initial_model: non-positive or non-finite M/R ratio \
             (e_rel=[{:e}, {:e}])",
            e_rel[0], e_rel[1]
        )));
    }
    let f0 = log1p(e_rel[0]);
    let f1 = log1p(e_rel[1]);
    if !(f0.is_finite() && f1.is_finite()) {
        return Err(StarError::Model(format!(
            "create_initial_model: non-finite log-ratio residual \
             (f_log=[{f0:e}, {f1:e}])"
        )));
    }
    Ok([f0, f1])
}

#[inline]
fn log_res_norm(f_log: [f64; 2]) -> f64 {
    hypot(f_log[0], f_log[1])
}

/// Computes the clamped 2x2 Newton step `(d_ln_pc, d_ln_s)` for the log-ratio
/// residual `f0` using forward finite-difference perturbations `f1`
/// (`ln_pc + FD_REL_STEP`) and `f2` (`ln_s + FD_REL_STEP`).
///
/// Departure from MESA (#2393): outer shooting solves in (ln Pc, ln S) with
/// step-halving backtracking instead of damped linear (Pc, S)
/// (create_initial_model.f90:192-206).
///
/// # Errors
/// Returns [`StarError::Model`] if the 2x2 Jacobian determinant is zero or
/// non-finite, or if the resulting step is non-finite.
fn newton_ln_ps_step(
    f0: [f64; 2],
    f1: [f64; 2],
    f2: [f64; 2],
) -> Result<(f64, f64), StarError> {
    let h = FD_REL_STEP;
    let j11 = (f1[0] - f0[0]) / h;
    let j12 = (f2[0] - f0[0]) / h;
    let j21 = (f1[1] - f0[1]) / h;
    let j22 = (f2[1] - f0[1]) / h;
    let det = j11 * j22 - j12 * j21;
    if !det.is_finite() || det == 0.0 {
        return Err(StarError::Model(format!(
            "create_initial_model: singular 2x2 Jacobian (det = {det})"
        )));
    }
    let d_ln_pc = -(j22 * f0[0] - j12 * f0[1]) / det;
    let d_ln_s = -(-j21 * f0[0] + j11 * f0[1]) / det;
    let step_max = d_ln_pc.abs().max(d_ln_s.abs());
    if !step_max.is_finite() {
        return Err(StarError::Model(format!(
            "create_initial_model: non-finite outer Newton step \
             (d_ln_pc={d_ln_pc:e}, d_ln_s={d_ln_s:e})"
        )));
    }
    let scale = if step_max > OUTER_MAX_STEP_LN {
        OUTER_MAX_STEP_LN / step_max
    } else {
        1.0
    };
    Ok((scale * d_ln_pc, scale * d_ln_s))
}

/// Linearly interpolates the final outward shell to `tau = 2/3` and fills the
/// luminosity profile `L(m) = L_surf * int_dmT(m) / int_dmT(M)`
/// (`create_initial_model.f90:363-381`).
///
/// # Errors
/// Returns [`StarError::Model`] if fewer than 2 points were recorded or if the
/// interpolation denominators are zero or non-finite.
fn finalize_profile_at_tau_surface(
    prof: &mut IntegratedProfile,
) -> Result<(), StarError> {
    let n = prof.pg.len();
    if n < 2 {
        return Err(StarError::Model(
            "create_initial_model: fewer than 2 integration points".to_owned(),
        ));
    }
    let i = n - 1;
    let dtau = prof.taug[i] - prof.taug[i - 1];
    if !dtau.is_finite() || dtau == 0.0 {
        return Err(StarError::Model(
            "create_initial_model: zero dtau at photosphere interpolation"
                .to_owned(),
        ));
    }
    let dp_prev = prof.pg[i] - prof.pg[i - 1];
    if !dp_prev.is_finite() || dp_prev == 0.0 {
        return Err(StarError::Model(
            "create_initial_model: zero dP at photosphere interpolation"
                .to_owned(),
        ));
    }
    let p_surf =
        prof.pg[i - 1] + dp_prev * (TAU_SURFACE - prof.taug[i - 1]) / dtau;
    let frac = (p_surf - prof.pg[i - 1]) / dp_prev;
    prof.rg[i] = prof.rg[i - 1] + (prof.rg[i] - prof.rg[i - 1]) * frac;
    prof.mg[i] = prof.mg[i - 1] + (prof.mg[i] - prof.mg[i - 1]) * frac;
    prof.tg[i] = prof.tg[i - 1] + (prof.tg[i] - prof.tg[i - 1]) * frac;
    prof.rhog[i] = prof.rhog[i - 1] + (prof.rhog[i] - prof.rhog[i - 1]) * frac;
    prof.int_dm_tg[i] = prof.int_dm_tg[i - 1]
        + (prof.int_dm_tg[i] - prof.int_dm_tg[i - 1]) * frac;
    prof.pg[i] = p_surf;
    prof.taug[i] = TAU_SURFACE;

    prof.mass = prof.mg[i];
    prof.radius = prof.rg[i];
    let teff = prof.tg[i];
    let teff2 = teff * teff;
    let lum_surf =
        PI4 * (prof.radius * prof.radius) * BOLTZ_SIGMA * teff2 * teff2;
    let int_tot = prof.int_dm_tg[i];
    if !int_tot.is_finite() || int_tot <= 0.0 {
        return Err(StarError::Model(format!(
            "create_initial_model: invalid int_dmT total = {int_tot}"
        )));
    }
    prof.lg.resize(n, 0.0);
    for k in 0..n {
        prof.lg[k] = lum_surf * prof.int_dm_tg[k] / int_tot;
    }
    Ok(())
}

/// Converts center-outward integration arrays (skipping the `r=0` origin at
/// index `0`) into a surface-first engine [`State`] (`create_initial_model.f90:207-238`).
fn assemble_surface_first_state(
    prof: &IntegratedProfile,
    xa: &[f64],
    initial_z: f64,
    net_name: &str,
) -> Result<LoadedModel, StarError> {
    let nz = prof.pg.len().checked_sub(1).ok_or_else(|| {
        StarError::Model(
            "create_initial_model: empty integration profile".to_owned(),
        )
    })?;
    if nz == 0 {
        return Err(StarError::Model(
            "create_initial_model: zero non-center zones".to_owned(),
        ));
    }
    let ns = xa.len();
    let xmstar = prof.mass;
    if !xmstar.is_finite() || xmstar <= 0.0 {
        return Err(StarError::Model(format!(
            "create_initial_model: invalid total mass {xmstar}"
        )));
    }
    let mut ln_rho = Vec::with_capacity(nz);
    let mut ln_t = Vec::with_capacity(nz);
    let mut ln_r = Vec::with_capacity(nz);
    let mut lum = Vec::with_capacity(nz);
    let mut q = Vec::with_capacity(nz);
    for k in 0..nz {
        // Center-outward index skipping origin (`0`): `k=0` is surface
        // (`prof.pg.len() - 1`), `k=nz-1` is first point off center (`1`).
        let i = nz - k;
        ln_rho.push(log(prof.rhog[i]));
        ln_t.push(log(prof.tg[i]));
        ln_r.push(log(prof.rg[i]));
        lum.push(prof.lg[i]);
        q.push(prof.mg[i] / xmstar);
    }
    let mut dm = vec![0.0_f64; nz];
    dm[nz - 1] = q[nz - 1] * xmstar;
    for k in 0..nz - 1 {
        dm[k] = (q[k] - q[k + 1]) * xmstar;
    }
    let mut x = SpeciesMajor::zeros(ns, nz);
    for (s, &val) in xa.iter().enumerate() {
        x.species_mut(s).fill(val);
    }
    let state = State {
        dm,
        ln_rho,
        ln_t,
        ln_r,
        lum,
        vel: None,
        u: None,
        j_rot: None,
        x,
        age: 0.0,
        dt: 0.0,
        model_number: 0,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        fields: Vec::new(),
    };
    let header = ModHeader {
        m_msun: xmstar / M_SUN,
        model_number: 0,
        star_age_yr: 0.0,
        initial_z,
        n_shells: nz,
        net_name: net_name.to_owned(),
        species_count: ns,
        xmstar: Some(xmstar),
        ..ModHeader::default()
    };
    Ok(LoadedModel {
        state,
        header,
        has_mlt_vc: false,
        cumulative_energy_error: 0.0,
        num_retries: 0,
        dt_next: Some(INIT_DT_YR_SEC),
        prev_dt: None,
        prev_mass_g: None,
        prev_n_shells: None,
    })
}

struct EosIterState {
    ln_rho: f64,
    ln_t: f64,
    ln_p: f64,
    ln_s: f64,
    r_p: f64,
    r_s: f64,
    j: [f64; 4],
    r_norm: f64,
}

fn eos_newton_step(
    j: [f64; 4],
    r_p: f64,
    r_s: f64,
    ln_rho: f64,
    ln_t: f64,
    ln_p_target: f64,
    ln_s_target: f64,
) -> Result<(f64, f64), StarError> {
    let [j11, j12, j21, j22] = j;
    let det = j11 * j22 - j12 * j21;
    if !det.is_finite() || det == 0.0 {
        return Err(StarError::Model(format!(
            "create_initial_model: singular EOS Jacobian (det={det}, \
             ln_rho={ln_rho:.6}, ln_T={ln_t:.6}, ln_P={ln_p_target:.6}, \
             ln_S={ln_s_target:.6})"
        )));
    }
    let step_rho = -(j22 * r_p - j12 * r_s) / det;
    let step_temp = -(-j21 * r_p + j11 * r_s) / det;
    let step_max = step_rho.abs().max(step_temp.abs());
    if !step_max.is_finite() {
        return Err(StarError::Model(format!(
            "create_initial_model: non-finite EOS Newton step \
             (d_ln_rho={step_rho:e}, d_ln_T={step_temp:e})"
        )));
    }
    let scale = if step_max > EOS_MAX_STEP_LN {
        EOS_MAX_STEP_LN / step_max
    } else {
        1.0
    };
    Ok((scale * step_rho, scale * step_temp))
}

fn eos_backtrack_step<F>(
    cur: &EosIterState,
    step_rho: f64,
    step_temp: f64,
    ln_p_target: f64,
    ln_s_target: f64,
    eval: &mut F,
) -> Option<EosIterState>
where
    F: FnMut(f64, f64) -> Result<(f64, f64, [f64; 4]), StarError>,
{
    for alpha in EOS_BACKTRACK_ALPHAS {
        let t_rho = cur.ln_rho + alpha * step_rho;
        let t_t = cur.ln_t + alpha * step_temp;
        if !(t_rho.is_finite() && t_t.is_finite()) {
            continue;
        }
        let Ok((p_t, s_t, j_t)) = eval(t_rho, t_t) else {
            continue;
        };
        let r_pres_t = p_t - ln_p_target;
        let r_entr_t = s_t - ln_s_target;
        if !(r_pres_t.is_finite() && r_entr_t.is_finite()) {
            continue;
        }
        let r_norm_t = hypot(r_pres_t, r_entr_t);
        if r_norm_t < cur.r_norm {
            return Some(EosIterState {
                ln_rho: t_rho,
                ln_t: t_t,
                ln_p: p_t,
                ln_s: s_t,
                r_p: r_pres_t,
                r_s: r_entr_t,
                j: j_t,
                r_norm: r_norm_t,
            });
        }
    }
    None
}

/// Coupled 2x2 Newton solve for `(ln_rho, ln_T)` given `(ln_p_target,
/// ln_s_target)` using one density-temperature evaluation per normal
/// iteration, with monotone step-halving backtracking and a 2-eval forward FD
/// Jacobian fallback only when analytical backtracking stalls.
///
/// Departure from MESA (`#2205`): replaces the nested `eosPT_get_T` /
/// `eosDT_get_Rho` inversion (`create_initial_model.f90:463-499`) with a
/// direct 2x2 Newton solve in `(ln_rho, ln_T)` against
/// `(I_LN_PGAS, I_LN_S)`. Stops at `|r_lnP| <= 1e-6 && |r_lnS| <= 1e-6`;
/// returns a hard error after `EOS_MAX_ITER` (30) iterations with no fallback.
fn solve_trho_from_ps_newton<F>(
    ln_p_target: f64,
    ln_s_target: f64,
    ln_rho: f64,
    ln_t: f64,
    mut eval: F,
) -> Result<(f64, f64), StarError>
where
    F: FnMut(f64, f64) -> Result<(f64, f64, [f64; 4]), StarError>,
{
    if !(ln_p_target.is_finite()
        && ln_s_target.is_finite()
        && ln_rho.is_finite()
        && ln_t.is_finite())
    {
        return Err(StarError::Model(format!(
            "create_initial_model: non-finite EOS Newton input \
             (ln_P={ln_p_target:e}, ln_S={ln_s_target:e}, \
             ln_rho={ln_rho:e}, ln_T={ln_t:e})"
        )));
    }
    let (pres0, entr0, j0) = eval(ln_rho, ln_t)?;
    let r_pres0 = pres0 - ln_p_target;
    let r_entr0 = entr0 - ln_s_target;
    if !(r_pres0.is_finite() && r_entr0.is_finite()) {
        return Err(StarError::Model(format!(
            "create_initial_model: non-finite EOS residual \
             (ln_P={pres0:e}, ln_S={entr0:e}, ln_rho={ln_rho:.6}, \
             ln_T={ln_t:.6})"
        )));
    }
    if r_pres0.abs() <= EOS_RES_TOL && r_entr0.abs() <= EOS_RES_TOL {
        return Ok((ln_rho, ln_t));
    }
    let mut cur = EosIterState {
        ln_rho,
        ln_t,
        ln_p: pres0,
        ln_s: entr0,
        r_p: r_pres0,
        r_s: r_entr0,
        j: j0,
        r_norm: hypot(r_pres0, r_entr0),
    };

    for _iter in 0..EOS_MAX_ITER {
        let (step_rho, step_temp) = eos_newton_step(
            cur.j,
            cur.r_p,
            cur.r_s,
            cur.ln_rho,
            cur.ln_t,
            ln_p_target,
            ln_s_target,
        )?;
        let next = match eos_backtrack_step(
            &cur,
            step_rho,
            step_temp,
            ln_p_target,
            ln_s_target,
            &mut eval,
        ) {
            Some(state) => state,
            None => {
                // Analytical backtracking stalled (e.g. blend-seam derivative
                // mismatch): retry once with a 2-eval forward FD Jacobian.
                let h = EOS_FD_STEP_LN;
                let (p_d, s_d, _) = eval(cur.ln_rho + h, cur.ln_t)?;
                let (p_t, s_t, _) = eval(cur.ln_rho, cur.ln_t + h)?;
                let j_fd = [
                    (p_d - cur.ln_p) / h,
                    (p_t - cur.ln_p) / h,
                    (s_d - cur.ln_s) / h,
                    (s_t - cur.ln_s) / h,
                ];
                if !j_fd.iter().all(|v| v.is_finite()) {
                    return Err(StarError::Model(format!(
                        "create_initial_model: non-finite EOS FD Jacobian \
                         (ln_P={ln_p_target:.6}, ln_S={ln_s_target:.6}, \
                         ln_rho={:.6}, ln_T={:.6}, r_lnP={:e}, r_lnS={:e})",
                        cur.ln_rho, cur.ln_t, cur.r_p, cur.r_s
                    )));
                }
                let (fd_step_rho, fd_step_temp) = eos_newton_step(
                    j_fd,
                    cur.r_p,
                    cur.r_s,
                    cur.ln_rho,
                    cur.ln_t,
                    ln_p_target,
                    ln_s_target,
                )?;
                eos_backtrack_step(
                    &cur,
                    fd_step_rho,
                    fd_step_temp,
                    ln_p_target,
                    ln_s_target,
                    &mut eval,
                )
                .ok_or_else(|| {
                    StarError::Model(format!(
                        "create_initial_model: 2x2 EOS Newton failed to \
                         decrease residual (ln_P={ln_p_target:.6}, \
                         ln_S={ln_s_target:.6}, ln_rho={:.6}, ln_T={:.6}, \
                         r_lnP={:e}, r_lnS={:e})",
                        cur.ln_rho, cur.ln_t, cur.r_p, cur.r_s
                    ))
                })?
            }
        };
        cur = next;
        if cur.r_p.abs() <= EOS_RES_TOL && cur.r_s.abs() <= EOS_RES_TOL {
            return Ok((cur.ln_rho, cur.ln_t));
        }
    }
    Err(StarError::Model(format!(
        "create_initial_model: 2x2 EOS Newton failed to converge in \
         {EOS_MAX_ITER} iterations (ln_P={ln_p_target:.6}, \
         ln_S={ln_s_target:.6}, ln_rho={:.6}, ln_T={:.6}, \
         r_lnP={:e}, r_lnS={:e})",
        cur.ln_rho, cur.ln_t, cur.r_p, cur.r_s
    )))
}

fn get_trho_from_ps(
    ctx: &CompCtx<'_>,
    p: f64,
    s: f64,
    guess: &mut (f64, f64),
    evals: &mut u64,
) -> Result<(f64, f64), StarError> {
    if !p.is_finite() || p <= 0.0 || !s.is_finite() || s <= 0.0 {
        return Err(StarError::Model(format!(
            "create_initial_model: invalid (P={p:e}, S={s:e}) in \
             get_trho_from_ps"
        )));
    }
    let ln_p_target = log(p);
    let ln_s_target = log(s);
    let eos = ctx.eos;
    let xa = ctx.xa;
    let (ln_rho, ln_t) = solve_trho_from_ps_newton(
        ln_p_target,
        ln_s_target,
        guess.0,
        guess.1,
        |lnd, lnt| {
            *evals += 1;
            let z = eos.eval_zone(lnd, lnt, xa, 0).map_err(|e| {
                StarError::Model(format!("FastEos::eval_zone failed: {e}"))
            })?;
            let p_gas = exp(z.res[I_LN_PGAS]);
            let p_rad = (ONE_THIRD * CRAD) * exp(4.0 * lnt);
            let p_tot = p_gas + p_rad;
            let fg = p_gas / p_tot;
            let fr = p_rad / p_tot;
            Ok((
                log(p_tot),
                z.res[I_LN_S],
                [
                    fg * z.d_dlnd[I_LN_PGAS],
                    fg * z.d_dln_t[I_LN_PGAS] + 4.0 * fr,
                    z.d_dlnd[I_LN_S],
                    z.d_dln_t[I_LN_S],
                ],
            ))
        },
    )?;
    *guess = (ln_rho, ln_t);
    Ok((exp(ln_t), exp(ln_rho)))
}

/// Solves the center `(T_c, rho_c)` from `(pc, s)` starting at `guess`; if
/// that warm-started solve fails, retries once from the ideal-gas estimate.
fn solve_center_with_fallback(
    ctx: &CompCtx<'_>,
    pc: f64,
    s: f64,
    guess: (f64, f64),
    abar: f64,
    ln_t_init: f64,
    evals: &mut u64,
) -> Result<(f64, f64, (f64, f64)), StarError> {
    let mut center = guess;
    match get_trho_from_ps(ctx, pc, s, &mut center, evals) {
        Ok((tc, rhoc)) => Ok((tc, rhoc, center)),
        Err(_) => {
            let rho_ideal = (pc * abar) / (exp(ln_t_init) * AVO * KERG);
            if !rho_ideal.is_finite() || rho_ideal <= 0.0 {
                return Err(StarError::Model(format!(
                    "create_initial_model: invalid ideal-gas fallback \
                     density (rho={rho_ideal:e}, Pc={pc:e})"
                )));
            }
            let mut fallback = (log(rho_ideal), ln_t_init);
            let (tc, rhoc) =
                get_trho_from_ps(ctx, pc, s, &mut fallback, evals)?;
            Ok((tc, rhoc, fallback))
        }
    }
}

fn get_kap_from_rho_t(
    ctx: &CompCtx<'_>,
    log_rho: f64,
    log_t: f64,
) -> Result<f64, StarError> {
    // Matches `create_initial_model.f90:435-436`: ignores `lnfree_e` and `eta`.
    let out = get_kap_results(
        &ctx.spec.kap_cfg,
        ctx.zbar,
        ctx.x,
        ctx.z,
        ctx.xc,
        ctx.xn,
        ctx.xo,
        ctx.xne,
        log_rho,
        log_t,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    .map_err(|e| StarError::Model(format!("kap_get failed: {e}")))?;
    Ok(out.kap)
}

fn derivs_from_trho(y: [f64; 3], t: f64, rho: f64) -> [f64; 3] {
    let r = y[0];
    let m = y[1];
    let r2 = r * r;
    let gm = STANDARD_CGRAV * m;
    let dr_dp = -r2 / (gm * rho);
    let dm_dp = -PI4 * (r2 * r2) / gm;
    let dint_dp = dm_dp * t;
    [dr_dp, dm_dp, dint_dp]
}

fn derivs(
    ctx: &CompCtx<'_>,
    p: f64,
    s: f64,
    y: [f64; 3],
    guess: &mut (f64, f64),
    evals: &mut u64,
) -> Result<[f64; 3], StarError> {
    let (t, rho) = get_trho_from_ps(ctx, p, s, guess, evals)?;
    Ok(derivs_from_trho(y, t, rho))
}

fn ps_errfunc(
    ctx: &CompCtx<'_>,
    pc: f64,
    s: f64,
    center_guess: (f64, f64),
    evals: &mut u64,
) -> Result<(IntegratedProfile, [f64; 2]), StarError> {
    let mut guess = center_guess;
    let (tc, rhoc) = get_trho_from_ps(ctx, pc, s, &mut guess, evals)?;
    ps_errfunc_from_center(ctx, pc, s, tc, rhoc, guess, evals)
}

fn ps_errfunc_from_center(
    ctx: &CompCtx<'_>,
    pc: f64,
    s: f64,
    tc: f64,
    rhoc: f64,
    solved_center: (f64, f64),
    evals: &mut u64,
) -> Result<(IntegratedProfile, [f64; 2]), StarError> {
    let eps = ctx.spec.initial_model_eps;
    let r_try = ctx.spec.radius_cm;
    let mut guess = solved_center;

    let r1 = 1.0e-2 * r_try * eps.min(0.1);
    let m1 = FOUR_THIRDS_PI * rhoc * r1 * r1 * r1;
    let mut p = pc - TWO_THIRDS * PI * STANDARD_CGRAV * rhoc * rhoc * r1 * r1;
    let int_dm_t1 = m1 * tc;
    let mut y = [r1, m1, int_dm_t1];
    let (mut t_cur, mut rho_cur) =
        get_trho_from_ps(ctx, p, s, &mut guess, evals)?;

    let mut prof = IntegratedProfile {
        rg: vec![0.0, r1],
        mg: vec![0.0, m1],
        pg: vec![pc, p],
        tg: vec![tc, t_cur],
        taug: vec![1.0e20, 1.0e20],
        lg: vec![0.0, 0.0],
        rhog: vec![rhoc, rho_cur],
        int_dm_tg: vec![0.0, int_dm_t1],
        mass: 0.0,
        radius: 0.0,
    };

    loop {
        if prof.pg.len() >= NZMAX {
            return Err(StarError::Model(format!(
                "create_initial_model: exceeded NZMAX ({NZMAX}) shells"
            )));
        }
        let d0 = derivs_from_trho(y, t_cur, rho_cur);
        let d_p = -eps * p.min((y[0] / d0[0]).abs()).min((y[1] / d0[1]).abs());
        if !d_p.is_finite() || d_p >= 0.0 || p + d_p <= 0.0 {
            return Err(StarError::Model(format!(
                "create_initial_model: invalid step dP={d_p:e} at P={p:e}"
            )));
        }

        let dy1 = [d0[0] * d_p, d0[1] * d_p, d0[2] * d_p];
        let y_mid1 = [
            y[0] + 0.5 * dy1[0],
            y[1] + 0.5 * dy1[1],
            y[2] + 0.5 * dy1[2],
        ];
        let mut stage_guess = guess;
        let d1 =
            derivs(ctx, p + 0.5 * d_p, s, y_mid1, &mut stage_guess, evals)?;
        let dy2 = [d1[0] * d_p, d1[1] * d_p, d1[2] * d_p];
        let y_mid2 = [
            y[0] + 0.5 * dy2[0],
            y[1] + 0.5 * dy2[1],
            y[2] + 0.5 * dy2[2],
        ];
        let d2 =
            derivs(ctx, p + 0.5 * d_p, s, y_mid2, &mut stage_guess, evals)?;
        let dy3 = [d2[0] * d_p, d2[1] * d_p, d2[2] * d_p];
        let y_end = [y[0] + dy3[0], y[1] + dy3[1], y[2] + dy3[2]];
        let d3 = derivs(ctx, p + d_p, s, y_end, &mut stage_guess, evals)?;
        let dy4 = [d3[0] * d_p, d3[1] * d_p, d3[2] * d_p];

        for j in 0..3 {
            y[j] += (dy1[j] + 2.0 * dy2[j] + 2.0 * dy3[j] + dy4[j]) / 6.0;
        }
        p += d_p;
        guess = stage_guess;

        let (t, rho) = get_trho_from_ps(ctx, p, s, &mut guess, evals)?;
        t_cur = t;
        rho_cur = rho;
        let kap = get_kap_from_rho_t(ctx, log10(rho), log10(t))?;
        let grav = STANDARD_CGRAV * y[1] / (y[0] * y[0]);
        let tau = kap * p / grav;

        prof.rg.push(y[0]);
        prof.mg.push(y[1]);
        prof.pg.push(p);
        prof.tg.push(t);
        prof.rhog.push(rho);
        prof.taug.push(tau);
        prof.int_dm_tg.push(y[2]);
        prof.lg.push(0.0);

        if t < T_MIN_INTEGRATION {
            return Err(StarError::Model(format!(
                "create_initial_model: temperature too low in integration \
                 (T = {t:e} K < {T_MIN_INTEGRATION} K)"
            )));
        }
        if tau < TAU_SURFACE {
            break;
        }
    }

    finalize_profile_at_tau_surface(&mut prof)?;
    let err = [
        (prof.mass - ctx.spec.mass_g) / ctx.spec.mass_g,
        (prof.radius - ctx.spec.radius_cm) / ctx.spec.radius_cm,
    ];
    Ok((prof, err))
}

/// Evaluates three independent RK4 outward integrations in parallel using
/// nested `rayon::join` (zero `Vec` allocations, respects the active `rayon`
/// pool / `RAYON_NUM_THREADS`), returning results and evaluation counts in
/// deterministic order `[0, 1, 2]`.
fn run_shoot_triplet_parallel<T, F0, F1, F2>(
    f0: F0,
    f1: F1,
    f2: F2,
) -> ([Result<T, StarError>; 3], [u64; 3])
where
    T: Send,
    F0: FnOnce(&mut u64) -> Result<T, StarError> + Send,
    F1: FnOnce(&mut u64) -> Result<T, StarError> + Send,
    F2: FnOnce(&mut u64) -> Result<T, StarError> + Send,
{
    let mut ev0 = 0_u64;
    let mut ev1 = 0_u64;
    let mut ev2 = 0_u64;
    let (r0, (r1, r2)) = rayon::join(
        || f0(&mut ev0),
        || rayon::join(|| f1(&mut ev1), || f2(&mut ev2)),
    );
    ([r0, r1, r2], [ev0, ev1, ev2])
}

/// Evaluates the two finite-difference perturbation shoots in parallel via
/// `rayon::join` after a backtracked outer step is accepted.
fn run_fd_pair_parallel<T, F1, F2>(
    f1: F1,
    f2: F2,
) -> ([Result<T, StarError>; 2], [u64; 2])
where
    T: Send,
    F1: FnOnce(&mut u64) -> Result<T, StarError> + Send,
    F2: FnOnce(&mut u64) -> Result<T, StarError> + Send,
{
    let mut ev1 = 0_u64;
    let mut ev2 = 0_u64;
    let (r1, r2) = rayon::join(|| f1(&mut ev1), || f2(&mut ev2));
    ([r1, r2], [ev1, ev2])
}

enum ShootStep<T> {
    Converged(T),
    Step {
        e0: [f64; 2],
        e1: [f64; 2],
        e2: [f64; 2],
    },
}

/// Inspects shoot 0 before shoots 1 and 2 so an already-converged base shoot
/// short-circuits without propagating perturbation shoot errors, preserving
/// serial convergence and error semantics bit-for-bit.
fn classify_shoot_triplet<T>(
    r0: Result<(T, [f64; 2]), StarError>,
    r1: Result<(T, [f64; 2]), StarError>,
    r2: Result<(T, [f64; 2]), StarError>,
    abs_e01_tol: f64,
    abs_e02_tol: f64,
) -> Result<ShootStep<T>, StarError> {
    let (prof0, e0) = r0?;
    if e0[0].abs() < abs_e01_tol && e0[1].abs() < abs_e02_tol {
        return Ok(ShootStep::Converged(prof0));
    }
    let (_, e1) = r1?;
    let (_, e2) = r2?;
    Ok(ShootStep::Step { e0, e1, e2 })
}

/// Builds an initial adiabatic model matching `(spec.mass_g, spec.radius_cm)`
/// (`star/private/create_initial_model.f90:70-241`).
///
/// # Errors
/// Returns [`StarError::Model`] on invalid mass/radius/parameters, unknown
/// species, EOS/opacity failures, or failure to converge within
/// `spec.max_tries`.
pub fn build_initial_model(
    target: &Species,
    spec: &InitialModelSpec,
) -> Result<LoadedModel, StarError> {
    build_initial_model_with_stats(target, spec).map(|b| b.model)
}

/// Builds an initial adiabatic model matching `(spec.mass_g, spec.radius_cm)`
/// and returns shooting diagnostics (`shoots`, `eos_evals`) without printing.
///
/// Solves shoot 0's center serially from `last_center_guess`, updates
/// `last_center_guess = center0`, and then launches all three RK4 outward
/// integrations in parallel via nested `rayon::join` with shoots 1 and 2
/// seeded from `center0` so results match serial execution bit-for-bit.
///
/// # Errors
/// As [`build_initial_model`].
pub fn build_initial_model_with_stats(
    target: &Species,
    spec: &InitialModelSpec,
) -> Result<BuiltInitialModel, StarError> {
    if !spec.mass_g.is_finite() || spec.mass_g <= 0.0 {
        return Err(StarError::Model(format!(
            "must set positive mass_in_gm_for_create_initial_model (got {})",
            spec.mass_g
        )));
    }
    if !spec.radius_cm.is_finite() || spec.radius_cm <= 0.0 {
        return Err(StarError::Model(format!(
            "must set positive radius_in_cm_for_create_initial_model (got {})",
            spec.radius_cm
        )));
    }
    if !spec.initial_model_eps.is_finite() || spec.initial_model_eps <= 0.0 {
        return Err(StarError::Model(format!(
            "initial_model_eps must be positive (got {})",
            spec.initial_model_eps
        )));
    }
    if !spec.entropy_1st_try.is_finite() || spec.entropy_1st_try <= 0.0 {
        return Err(StarError::Model(format!(
            "entropy_1st_try must be positive (got {})",
            spec.entropy_1st_try
        )));
    }
    let initial_y = resolve_initial_y(spec.initial_z, spec.initial_y);
    let initial_h1 = (1.0 - (spec.initial_z + initial_y)).clamp(0.0, 1.0);
    let x3 = spyres_chem::chem_xsol("he3");
    let x4 = spyres_chem::chem_xsol("he4");
    let initial_he3 = initial_y * x3 / (x3 + x4);
    let initial_he4 = initial_y * x4 / (x3 + x4);

    let catalog = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = target
        .names()
        .iter()
        .map(|name| {
            catalog.get_by_name(name).map(|e| e.chem_id).ok_or_else(|| {
                StarError::Model(format!("unknown isotope {name}"))
            })
        })
        .collect::<Result<_, _>>()?;
    let xa = standard_metals_xa(
        &chem_id,
        catalog,
        initial_h1,
        0.0,
        initial_he3,
        initial_he4,
        spec.initial_zfracs,
        spec.dump_missing_metals_into_heaviest,
    )?;
    let comp = get_composition_info(catalog, &chem_id, &xa, true)
        .map_err(|e| StarError::Model(e.to_string()))?;
    let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
    for (&cid, &xj) in chem_id.iter().zip(&xa) {
        match catalog.get_by_id(cid).map(|e| e.z) {
            Some(6) => xc += xj,
            Some(7) => xn += xj,
            Some(8) => xo += xj,
            Some(10) => xne += xj,
            _ => {}
        }
    }
    let eos = FastEos::with_config(chem_id, spec.eos_cfg)
        .map_err(|e| StarError::Model(format!("FastEos::with_config: {e}")))?;
    let ctx = CompCtx {
        eos: &eos,
        spec,
        xa: &xa,
        x: comp.xh,
        z: comp.xz,
        zbar: comp.zbar,
        xc,
        xn,
        xo,
        xne,
    };

    let mut ln_pc = spec.center_log_p_1st_try * LN10;
    let mut ln_s = log((BOLTZM / MP) * spec.entropy_1st_try);
    let ln_t_init = EOS_LOG_T_GUESS * LN10;
    let rho_init = (exp(ln_pc) * comp.abar) / (exp(ln_t_init) * AVO * KERG);
    let mut last_center_guess = (log(rho_init), ln_t_init);
    let mut converged_profile = None;
    let mut shoots_used = 0_u64;
    let mut total_evals = 0_u64;
    let mut step_f_logs = None;

    if spec.max_tries > 0 {
        let pc0 = exp(ln_pc);
        let s0 = exp(ln_s);
        let mut ev_center = 0_u64;
        let (tc0, rhoc0, center0) = solve_center_with_fallback(
            &ctx,
            pc0,
            s0,
            last_center_guess,
            comp.abar,
            ln_t_init,
            &mut ev_center,
        )?;
        last_center_guess = center0;

        let pc1 = exp(ln_pc + FD_REL_STEP);
        let s2 = exp(ln_s + FD_REL_STEP);
        let ([r0, r1, r2], [ev0, ev1, ev2]) = run_shoot_triplet_parallel(
            |ev| ps_errfunc_from_center(&ctx, pc0, s0, tc0, rhoc0, center0, ev),
            |ev| ps_errfunc(&ctx, pc1, s0, center0, ev),
            |ev| ps_errfunc(&ctx, pc0, s2, center0, ev),
        );
        shoots_used += 1;
        total_evals += ev_center + ev0 + ev1 + ev2;

        match classify_shoot_triplet(
            r0,
            r1,
            r2,
            spec.abs_e01_tol,
            spec.abs_e02_tol,
        )? {
            ShootStep::Converged(prof0) => {
                converged_profile = Some(prof0);
            }
            ShootStep::Step { e0, e1, e2 } => {
                step_f_logs = Some((
                    log_ratio_from_rel(e0)?,
                    log_ratio_from_rel(e1)?,
                    log_ratio_from_rel(e2)?,
                ));
            }
        }
    }

    'outer: for _itry in 1..spec.max_tries {
        let Some((cur_f0, cur_f1, cur_f2)) = step_f_logs else {
            break;
        };
        let cur_norm = log_res_norm(cur_f0);
        let (d_ln_pc, d_ln_s) = newton_ln_ps_step(cur_f0, cur_f1, cur_f2)?;

        // Optimistic alpha = 1.0 trial (3-way parallel).
        let t_ln_pc = ln_pc + d_ln_pc;
        let t_ln_s = ln_s + d_ln_s;
        let t_pc = exp(t_ln_pc);
        let t_s = exp(t_ln_s);
        let mut ev_tc = 0_u64;
        if let Ok((t_tc, t_rhoc, t_center)) = solve_center_with_fallback(
            &ctx,
            t_pc,
            t_s,
            last_center_guess,
            comp.abar,
            ln_t_init,
            &mut ev_tc,
        ) {
            let t_pc1 = exp(t_ln_pc + FD_REL_STEP);
            let t_s2 = exp(t_ln_s + FD_REL_STEP);
            let ([r0, r1, r2], [ev0, ev1, ev2]) = run_shoot_triplet_parallel(
                |ev| {
                    ps_errfunc_from_center(
                        &ctx, t_pc, t_s, t_tc, t_rhoc, t_center, ev,
                    )
                },
                |ev| ps_errfunc(&ctx, t_pc1, t_s, t_center, ev),
                |ev| ps_errfunc(&ctx, t_pc, t_s2, t_center, ev),
            );
            total_evals += ev_tc + ev0 + ev1 + ev2;
            if let Ok((prof, e_rel)) = r0 {
                if let Ok(trial_f0) = log_ratio_from_rel(e_rel) {
                    if log_res_norm(trial_f0) < cur_norm {
                        if e_rel[0].abs() < spec.abs_e01_tol
                            && e_rel[1].abs() < spec.abs_e02_tol
                        {
                            shoots_used += 1;
                            converged_profile = Some(prof);
                            break 'outer;
                        }
                        if let (Ok((_, e1)), Ok((_, e2))) = (r1, r2) {
                            if let (Ok(trial_f1), Ok(trial_f2)) =
                                (log_ratio_from_rel(e1), log_ratio_from_rel(e2))
                            {
                                ln_pc = t_ln_pc;
                                ln_s = t_ln_s;
                                last_center_guess = t_center;
                                shoots_used += 1;
                                step_f_logs =
                                    Some((trial_f0, trial_f1, trial_f2));
                                continue 'outer;
                            }
                        }
                    }
                }
            }
        } else {
            total_evals += ev_tc;
        }

        // Backtracking: halve step up to MAX_BACKTRACK times (single shoot 0).
        let mut accepted = false;
        for k in 1..=MAX_BACKTRACK {
            let alpha = powi(0.5_f64, k);
            let b_ln_pc = ln_pc + alpha * d_ln_pc;
            let b_ln_s = ln_s + alpha * d_ln_s;
            let b_pc = exp(b_ln_pc);
            let b_s = exp(b_ln_s);
            let mut ev_bc = 0_u64;
            let Ok((b_tc, b_rhoc, b_center)) = solve_center_with_fallback(
                &ctx,
                b_pc,
                b_s,
                last_center_guess,
                comp.abar,
                ln_t_init,
                &mut ev_bc,
            ) else {
                total_evals += ev_bc;
                continue;
            };
            let mut ev_b0 = 0_u64;
            let r_b0 = ps_errfunc_from_center(
                &ctx, b_pc, b_s, b_tc, b_rhoc, b_center, &mut ev_b0,
            );
            total_evals += ev_bc + ev_b0;
            let Ok((prof, e_rel)) = r_b0 else {
                continue;
            };
            let Ok(trial_f0) = log_ratio_from_rel(e_rel) else {
                continue;
            };
            if log_res_norm(trial_f0) < cur_norm {
                if e_rel[0].abs() < spec.abs_e01_tol
                    && e_rel[1].abs() < spec.abs_e02_tol
                {
                    shoots_used += 1;
                    converged_profile = Some(prof);
                    break 'outer;
                }
                let b_pc1 = exp(b_ln_pc + FD_REL_STEP);
                let b_s2 = exp(b_ln_s + FD_REL_STEP);
                let ([r1, r2], [ev1, ev2]) = run_fd_pair_parallel(
                    |ev| ps_errfunc(&ctx, b_pc1, b_s, b_center, ev),
                    |ev| ps_errfunc(&ctx, b_pc, b_s2, b_center, ev),
                );
                total_evals += ev1 + ev2;
                let (Ok((_, e1)), Ok((_, e2))) = (r1, r2) else {
                    continue;
                };
                let (Ok(trial_f1), Ok(trial_f2)) =
                    (log_ratio_from_rel(e1), log_ratio_from_rel(e2))
                else {
                    continue;
                };
                ln_pc = b_ln_pc;
                ln_s = b_ln_s;
                last_center_guess = b_center;
                shoots_used += 1;
                step_f_logs = Some((trial_f0, trial_f1, trial_f2));
                accepted = true;
                break;
            }
        }
        if !accepted {
            return Err(StarError::Model(format!(
                "create_initial_model: backtracking stalled after \
                 {MAX_BACKTRACK} halvings (f_log=[{:e}, {:e}], \
                 norm={cur_norm:e}, ln_Pc={ln_pc:.6}, ln_S={ln_s:.6})",
                cur_f0[0], cur_f0[1]
            )));
        }
    }
    let prof = converged_profile.ok_or_else(|| {
        StarError::Model(format!(
            "create initial model failed to converge in {} tries",
            spec.max_tries
        ))
    })?;
    let mut loaded = assemble_surface_first_state(
        &prof,
        &xa,
        spec.initial_z,
        &spec.net_name,
    )?;
    apply_overrides(&mut loaded, &spec.overrides);
    Ok(BuiltInitialModel {
        model: loaded,
        shoots: shoots_used,
        eos_evals: total_evals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn newton_ln_ps_step_matches_power_law_and_clamps() {
        // Exact power law:
        //   M = M* * (Pc / Pc*)^a * (S / S*)^b
        //   R = R* * (Pc / Pc*)^c * (S / S*)^d
        // Log-ratio residuals are strictly linear in (ln_Pc, ln_S), so one
        // FD Newton step recovers the exact root when unclamped.
        let (a, b, c, d) = (1.5_f64, -0.8_f64, -0.25_f64, 1.2_f64);
        let ln_pc_star = 25.0_f64;
        let ln_s_star = 20.0_f64;
        let f_log = |ln_pc: f64, ln_s: f64| -> [f64; 2] {
            let dp = ln_pc - ln_pc_star;
            let ds = ln_s - ln_s_star;
            [a * dp + b * ds, c * dp + d * ds]
        };

        let ln_pc0 = ln_pc_star - 0.8;
        let ln_s0 = ln_s_star + 0.5;
        let f0 = f_log(ln_pc0, ln_s0);
        let f1 = f_log(ln_pc0 + FD_REL_STEP, ln_s0);
        let f2 = f_log(ln_pc0, ln_s0 + FD_REL_STEP);
        let (d_ln_pc, d_ln_s) =
            newton_ln_ps_step(f0, f1, f2).expect("unclamped step");
        assert!((ln_pc0 + d_ln_pc - ln_pc_star).abs() <= 1.0e-12);
        assert!((ln_s0 + d_ln_s - ln_s_star).abs() <= 1.0e-12);

        // Large step is clamped to OUTER_MAX_STEP_LN while preserving direction.
        let far_pc = ln_pc_star - 6.0;
        let far_s = ln_s_star + 3.0;
        let (cp, cs) = newton_ln_ps_step(
            f_log(far_pc, far_s),
            f_log(far_pc + FD_REL_STEP, far_s),
            f_log(far_pc, far_s + FD_REL_STEP),
        )
        .expect("clamped step");
        assert!((cp.abs().max(cs.abs()) - OUTER_MAX_STEP_LN).abs() <= 1.0e-12);
        assert!((cs / cp - (-0.5)).abs() <= 1.0e-12);
        assert!((cp - OUTER_MAX_STEP_LN).abs() <= 1.0e-12);
        assert!((cs + 1.0).abs() <= 1.0e-12);

        // Singular Jacobian returns an error.
        let err =
            newton_ln_ps_step([1.0, 1.0], [1.0, 1.0], [1.0, 1.0]).unwrap_err();
        assert!(err.to_string().contains("singular"));
    }

    #[test]
    fn finalize_and_assemble_match_tau_interp_and_surface_first_layout() {
        let mut prof = IntegratedProfile {
            rg: vec![0.0, 1.0e9, 2.0e9, 3.0e9],
            mg: vec![0.0, 0.2e31, 0.8e31, 1.2e31],
            pg: vec![1.0e12, 1.0e11, 2.0e10, 1.0e10],
            tg: vec![1.0e6, 5.0e5, 3.0e3, 2.0e3],
            taug: vec![1.0e20, 1.0e20, 1.0, 0.0],
            lg: vec![0.0; 4],
            rhog: vec![10.0, 5.0, 1.0e-4, 5.0e-5],
            int_dm_tg: vec![0.0, 0.5e36, 1.5e36, 2.5e36],
            mass: 0.0,
            radius: 0.0,
        };
        finalize_profile_at_tau_surface(&mut prof).expect("finalize");
        // tau=2/3 lies 1/3 of the way from index 2 (tau=1) to index 3 (tau=0).
        let frac = 1.0 / 3.0;
        let expected_m = 0.8e31 + frac * 0.4e31;
        let expected_r = 2.0e9 + frac * 1.0e9;
        let expected_t = 3.0e3 + frac * (2.0e3 - 3.0e3);
        assert!((prof.mass - expected_m).abs() <= 1.0e-14 * expected_m);
        assert!((prof.radius - expected_r).abs() <= 1.0e-14 * expected_r);
        assert!((prof.tg[3] - expected_t).abs() <= 1.0e-14 * expected_t);
        assert!((prof.taug[3] - TAU_SURFACE).abs() <= 1.0e-15);

        let loaded = assemble_surface_first_state(
            &prof,
            &[0.72, 0.28],
            0.0001,
            "basic.net",
        )
        .expect("assemble");
        assert_eq!(loaded.state.n_zones(), 3);
        assert_eq!(loaded.header.n_shells, 3);
        assert_eq!(loaded.dt_next, Some(INIT_DT_YR_SEC));
        let dm_sum: f64 = loaded.state.dm.iter().sum();
        assert!((dm_sum - expected_m).abs() <= 1.0e-14 * expected_m);
        // Surface zone (k=0) carries interpolated photosphere radius & T.
        assert!(
            (exp(loaded.state.ln_r[0]) - expected_r).abs()
                <= 1.0e-14 * expected_r
        );
        assert!(
            (exp(loaded.state.ln_t[0]) - expected_t).abs()
                <= 1.0e-14 * expected_t
        );
        // Inner zone (k=2) carries first non-center point (i=1).
        assert_eq!(loaded.state.ln_r[2], log(1.0e9_f64));
        assert_eq!(loaded.state.x.species(0), &[0.72; 3]);
        assert_eq!(loaded.state.x.species(1), &[0.28; 3]);
    }

    #[test]
    fn newton_2x2_eos_converges_for_ideal_monatomic_gas() {
        // Ideal monatomic gas:
        //   ln P = ln_rho + ln_T + c_p
        //   ln S = 1.5 * ln_T - ln_rho + c_s
        // Analytic exact solution at (ln_P*, ln_S*):
        //   2.5 * ln_T* = (ln_P* - c_p) + (ln_S* - c_s)
        //   ln_rho*     = (ln_P* - c_p) - ln_T*
        let c_p = 17.5_f64;
        let c_s = 12.0_f64;
        let ln_p_t = 25.0_f64;
        let ln_s_t = 20.0_f64;
        let expected_lnt = ((ln_p_t - c_p) + (ln_s_t - c_s)) / 2.5;
        let expected_lnd = (ln_p_t - c_p) - expected_lnt;
        let mut evals = 0_usize;
        let (lnd, lnt) = solve_trho_from_ps_newton(
            ln_p_t,
            ln_s_t,
            expected_lnd + 3.0,
            expected_lnt - 1.5,
            |d, t| {
                evals += 1;
                Ok((d + t + c_p, 1.5 * t - d + c_s, [1.0, 1.0, -1.0, 1.5]))
            },
        )
        .expect("converged");
        assert!((lnd - expected_lnd).abs() <= EOS_RES_TOL);
        assert!((lnt - expected_lnt).abs() <= EOS_RES_TOL);
        assert!(evals <= 5, "unexpected eval count {evals}");
    }

    #[test]
    fn newton_2x2_eos_breaks_oscillating_kink_and_converges() {
        // Wrong-sign analytical Jacobian makes every positive backtracking
        // alpha increase r_norm, triggering the 2-eval forward FD fallback
        // which recovers the exact linear Jacobian and converges in 1 step.
        let mut evals = 0_usize;
        let (lnd, lnt) =
            solve_trho_from_ps_newton(0.0, 0.0, 0.4, -0.3, |d, t| {
                evals += 1;
                Ok((d + 0.5 * t, -0.2 * d + 1.5 * t, [-1.0, 0.0, 0.0, -1.0]))
            })
            .expect("FD fallback converged");
        assert!(lnd.abs() <= EOS_RES_TOL, "lnd={lnd:e}");
        assert!(lnt.abs() <= EOS_RES_TOL, "lnt={lnt:e}");
        assert!(evals <= EOS_MAX_ITER, "evals={evals}");
    }

    #[test]
    fn newton_2x2_eos_errors_after_30_iters_without_fallback() {
        // Overestimated slope (100.0 vs true 1.0) shrinks residual monotonically
        // by 0.99x per step so all 30 iterations run without stalling or
        // reaching EOS_RES_TOL.
        let mut evals = 0_usize;
        let err = solve_trho_from_ps_newton(10.0, 5.0, 1.0, 0.0, |d, t| {
            evals += 1;
            Ok((10.0 + d, 5.0 + t, [100.0, 0.0, 0.0, 1.0]))
        })
        .unwrap_err();
        assert_eq!(evals, EOS_MAX_ITER + 1);
        assert!(
            err.to_string().contains("30 iterations"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn newton_2x2_eos_errors_on_singular_jacobian() {
        let err = solve_trho_from_ps_newton(10.0, 5.0, 0.0, 9.0, |_d, _t| {
            Ok((11.0, 6.0, [1.0, 1.0, 1.0, 1.0]))
        })
        .unwrap_err();
        assert!(
            err.to_string().contains("singular"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn shoot_triplet_parallel_preserves_order_and_sums_evals() {
        let ([r0, r1, r2], [e0, e1, e2]) = run_shoot_triplet_parallel(
            |ev| {
                *ev = 5;
                Ok(10_i32)
            },
            |ev| {
                *ev = 7;
                Ok(20_i32)
            },
            |ev| {
                *ev = 9;
                Ok(30_i32)
            },
        );
        assert_eq!((r0.unwrap(), e0), (10, 5));
        assert_eq!((r1.unwrap(), e1), (20, 7));
        assert_eq!((r2.unwrap(), e2), (30, 9));
        assert_eq!(e0 + e1 + e2, 21);
    }

    #[test]
    fn shoot_convergence_short_circuits_before_perturbation_errors() {
        let err1 = || StarError::Model("shoot 1 failed".to_owned());
        let err2 = || StarError::Model("shoot 2 failed".to_owned());
        let converged = classify_shoot_triplet(
            Ok((42_usize, [1.0e-5, -2.0e-5])),
            Err(err1()),
            Err(err2()),
            1.0e-4,
            1.0e-4,
        )
        .expect("shoot 0 converged before checking r1/r2");
        assert!(matches!(converged, ShootStep::Converged(42)));

        let step_err = classify_shoot_triplet(
            Ok((42_usize, [5.0e-4, 0.0])),
            Err(err1()),
            Ok((99_usize, [0.0, 0.0])),
            1.0e-4,
            1.0e-4,
        );
        assert!(
            matches!(step_err, Err(e) if e.to_string().contains("shoot 1")),
            "expected shoot 1 error when shoot 0 has not converged"
        );
    }
}
