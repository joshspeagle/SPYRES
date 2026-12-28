// SPDX-License-Identifier: GPL-3.0-or-later
//! Nonlinear implicit `RSP` `HYD` timestepper with step-halving retries
//! (`init_HYD`, `HYD`, `get_Psurf`, `copy_results` in
//! `star/private/rsp_step.f90:202-640`, `star/private/rsp_def.f90:797-830`,
//! `#2407`).

use std::time::Instant;

use spyres_const::{CRAD, PI};
use spyres_math::{f_max_mesa, Quad};

use crate::envelope::{
    DerivedConsts, EnvelopeError, MesaRanmar, F_EDD_ISOTROPIC,
};
use crate::hyd_eqns::{
    apply_corrections, eval_eqns, solve_for_corrections_timed,
};
use crate::hyd_turb::eval_vars;
use crate::micro::RspMicro;
use crate::params::RspParams;
use crate::state::{RspState, RspWorkspace};

/// Sets isotropic Eddington factor $f_{\mathrm{Edd}} = 1/3$ and $g_{\mathrm{Edd}} = 0.5$
/// (`set_f_Edd` in `star/private/rsp_step.f90:633-640`).
pub fn set_f_edd(state: &mut RspState) {
    state.g_edd = 0.5;
    state.f_edd.fill(F_EDD_ISOTROPIC);
}

/// Evaluates surface boundary pressure $P_{\mathrm{surf}}$ (`get_Psurf` in
/// `star/private/rsp_step.f90:507-534`).
///
/// # Errors
/// Returns [`EnvelopeError::InvalidInput`] if `use_atm_grey_with_kap_for_psurf`
/// is enabled (deferred beyond M2).
pub fn get_psurf(
    state: &RspState,
    params: &RspParams,
) -> Result<f64, EnvelopeError> {
    if params.fixed_psurf {
        Ok(state.psurf)
    } else if params.use_atm_grey_with_kap_for_psurf {
        Err(EnvelopeError::InvalidInput(
            "use_atm_grey_with_kap_for_psurf is not yet wired in spyres-next-rsp"
                .to_owned(),
        ))
    } else if params.use_prad_for_psurf {
        Ok(CRAD * spyres_math::powi_f90(state.t[0], 4) / 3.0)
    } else if params.psurf >= 0.0 {
        Ok(params.psurf)
    } else {
        Ok(0.0)
    }
}

/// Initializes `HYD` start-of-step quantities and residuals on a freshly built
/// `RSP` state (`init_HYD` in `star/private/rsp_step.f90:580-595`).
///
/// # Errors
/// Propagates microphysics or turbulence evaluation errors.
pub fn init_hyd(
    state: &mut RspState,
    micro: &RspMicro,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
) -> Result<(), EnvelopeError> {
    let nz = state.nz;
    ws.hyd.load_w_from_et(&state.et);
    set_f_edd(state);
    eval_vars(state, micro, params, dc, ws, 0, 1, nz)?;
    state.save_start_vars(&ws.hyd.w);
    let p_surf = state.psurf;
    eval_eqns(state, params, dc, ws, p_surf);
    Ok(())
}

/// Copies converged shell variables and refreshes `rho`, `vol`, `rmid`, and
/// face `lum` (`copy_results` in `star/private/rsp_def.f90:797-830`).
///
/// # Errors
/// Returns [`EnvelopeError::InvalidInput`] if `nz < 2`.
pub fn copy_results(
    state: &mut RspState,
    dc: &DerivedConsts,
) -> Result<(), EnvelopeError> {
    let nzn = state.nz;
    if nzn < 2 {
        return Err(EnvelopeError::InvalidInput(format!(
            "copy_results requires nz >= 2 (got {nzn})"
        )));
    }
    for k in 0..nzn {
        let w = spyres_math::f_sqrt_mesa(state.et[k]);
        state.et[k] = spyres_math::f_mul_mesa(w, w);
        let ln_r = spyres_math::log(state.r[k]);
        state.r[k] = spyres_math::exp(ln_r);
        let ln_t = spyres_math::log(state.t[k]);
        state.t[k] = spyres_math::exp(ln_t);
        let r_in = if k + 1 < nzn {
            state.r[k + 1]
        } else {
            state.r_center
        };
        state.rmid[k] = f64::midpoint(state.r[k], r_in);
    }
    for i in 1..=nzn {
        let k = nzn - i;
        let t1 = dc.p43 / state.dm[k];
        let vol = if i == 1 {
            t1 * (spyres_math::pow3(state.r[k])
                - spyres_math::pow3(state.r_center))
        } else {
            let q1 = Quad::from_f64(t1);
            let q2 = Quad::from_f64(state.r[k]);
            let q3 = Quad::from_f64(state.r[k + 1]);
            (q1 * (q2.powi(3) - q3.powi(3))).to_f64()
        };
        let lnd = spyres_math::log(1.0 / vol);
        state.rho[k] = spyres_math::exp(lnd);
        state.vol[k] = 1.0 / state.rho[k];
        state.lum[k] = 4.0 * PI * spyres_math::pow2(state.r[k]) * state.fr[k]
            + state.lc[k]
            + state.lt[k];
    }
    Ok(())
}

/// Advances the coupled 5-equation nonlinear `RSP` envelope by one implicit
/// `HYD` step with step-halving retries (`HYD` in
/// `star/private/rsp_step.f90:202-504`).
///
/// Returns `(solver_iterations, retries_taken)`.
///
/// # Errors
/// Returns [`EnvelopeError`] on inner-cell compression, non-convergence past
/// `max_retries_per_step`, singular Jacobian, or microphysics failure.
pub fn hyd_step(
    state: &mut RspState,
    micro: &RspMicro,
    params: &RspParams,
    dc: &DerivedConsts,
    ws: &mut RspWorkspace,
    rng: &mut MesaRanmar,
) -> Result<(usize, usize), EnvelopeError> {
    let nz = state.nz;
    let prec2 = params.tol_max_corr;
    let dxh = 0.3_f64;
    let max_retries = params.max_retries_per_step;
    let max_iters = params.max_iters_per_try;

    ws.hyd.load_w_from_et(&state.et);
    state.save_start_vars(&ws.hyd.w);
    for k0 in 0..nz {
        let l_k = state.fr[k0] * 4.0 * PI * spyres_math::pow2(state.r[k0])
            + state.lc[k0]
            + state.lt[k0];
        state.lum[k0] = l_k;
        state.lum_start[k0] = l_k;
    }
    set_f_edd(state);
    let p_surf = get_psurf(state, params)?;
    set_min_k_for_turbulent_flux(state, params, dc);

    if state.v_center > state.v[nz - 1] && state.v_center > 0.0 {
        let dt_max = 1.0e-2 * (state.r[nz - 1] - state.r_center)
            / (state.v_center - state.v[nz - 1]);
        if state.dt > dt_max {
            return Err(EnvelopeError::InvalidInput(
                "HYD compressing innermost cell".to_owned(),
            ));
        }
    }

    let mut retries = 0_usize;
    for num_tries in 1..=(max_retries + 1) {
        let mut converged = false;
        set_1st_iter_r_using_v_start(state);
        state.r_center += state.dt * state.v_center;

        for iter in 1..=max_iters {
            eval_vars(state, micro, params, dc, ws, iter, 1, nz)?;
            let t_eq = ws.timings.is_some().then(Instant::now);
            eval_eqns(state, params, dc, ws, p_surf);
            if let (Some(tm), Some(t0)) = (ws.timings.as_mut(), t_eq) {
                tm.eval_eqns_ns = tm.eval_eqns_ns.saturating_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            if converged {
                return Ok((iter - 1, retries));
            }
            solve_for_corrections_timed(&mut ws.band, ws.timings.as_mut())?;
            let t_corr = ws.timings.is_some().then(Instant::now);
            let c = apply_corrections(state, dc, ws, rng, dxh)?;
            if let (Some(tm), Some(t0)) = (ws.timings.as_mut(), t_corr) {
                tm.apply_corr_ns = tm.apply_corr_ns.saturating_add(
                    u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
                );
            }
            if iter == 1 {
                continue;
            }
            converged = c.xxt.abs() < prec2 && c.xxc.abs() < prec2;
        }

        if num_tries == max_retries + 1 {
            return Err(EnvelopeError::ConvergenceFailure(format!(
                "RSP HYD exceeded max_retries_per_step at model {}",
                state.model_number
            )));
        }
        state.restore_start_vars(&mut ws.hyd.w);
        state.dt *= 0.5;
        retries += 1;
    }
    Err(EnvelopeError::ConvergenceFailure(format!(
        "NO CONVERGENCE IN HYD at model {}",
        state.model_number
    )))
}

fn set_min_k_for_turbulent_flux(
    state: &mut RspState,
    params: &RspParams,
    dc: &DerivedConsts,
) {
    if dc.alfat <= 0.0 {
        state.min_k_for_turbulent_flux = 0;
        return;
    }
    let nz = state.nz;
    let mut tau = 0.0_f64;
    let mut min_k = nz;
    for k0 in 0..(nz.saturating_sub(1)) {
        let rmid = f64::midpoint(state.r[k0], state.r[k0 + 1]);
        tau += state.dm[k0] * state.opacity[k0]
            / (4.0 * PI * spyres_math::pow2(rmid));
        if tau >= params.turb.min_tau_for_turbulent_flux {
            min_k = k0 + 1;
            break;
        }
    }
    state.min_k_for_turbulent_flux = min_k;
}

fn set_1st_iter_r_using_v_start(state: &mut RspState) {
    let nzn = state.nz;
    let mut ehjt = 1.0_f64;
    for k0 in 0..nzn {
        let eh1 = if k0 + 1 == nzn {
            -(state.v_start[k0] - state.v_center) * state.dt
                / (state.r_start[k0] - state.r_center)
                / 0.8
        } else {
            -(state.v_start[k0] - state.v_start[k0 + 1]) * state.dt
                / (state.r_start[k0] - state.r_start[k0 + 1])
                / 0.8
        };
        ehjt = 1.0 / f_max_mesa(eh1, f_max_mesa(1.0 / ehjt, 1.0));
    }
    for k0 in 0..nzn {
        state.r[k0] = state.r_start[k0] + ehjt * state.dt * state.v_start[k0];
        state.v[k0] = (2.0 * ehjt - 1.0) * state.v_start[k0];
    }
}
