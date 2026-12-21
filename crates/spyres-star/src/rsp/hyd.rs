// SPDX-License-Identifier: GPL-3.0-or-later
//! Nonlinear implicit `RSP` `HYD` timestepper (`HYD`, `init_HYD`,
//! `apply_corrections`, `calculate_energies`, and `rsp_set_Teff` in
//! `star/private/rsp_step.f90:202-696, 945-1083`).

use spyres_atm::atm_teff;
use spyres_const::{CRAD, PI};

use spyres_autodiff::f_max_mesa;

use crate::controls::StarError;
use crate::rsp::def::{RspDerivedConsts, F_EDD_ISOTROPIC};
use crate::rsp::eos_kap::{get_surf_p_t_kap, RspChemCache};
use crate::rsp::eqns::{eval_eqns, solve_for_corrections, RspHydBand, NV};
use crate::rsp::hyd_vars::eval_vars;
use crate::rsp::hyd_work::RspHydWork;
use crate::state::model::StarModel;

/// Initializes `HYD` start-of-step quantities and residuals on a freshly built
/// or loaded `RSP` model (`init_HYD` in `star/private/rsp_step.f90:580-595`).
pub fn init_hyd(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    band: &mut RspHydBand,
) -> Result<(), StarError> {
    let nz = model.nz;
    model.aux.rsp.f_edd_rsp[..nz].fill(F_EDD_ISOTROPIC);
    eval_vars(model, chem, dc, wk, 0, 1, nz)?;
    set_f_edd(model);
    save_start_vars(model, wk);
    eval_eqns(model, dc, wk, band, 0.0);
    Ok(())
}

/// Advances the coupled 5-equation nonlinear `RSP` envelope by one implicit
/// `HYD` step with step-halving retries (`HYD` in `star/private/rsp_step.f90:202-504`).
///
/// Returns `(solver_iterations, retries_taken)`.
pub fn hyd(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    band: &mut RspHydBand,
) -> Result<(usize, usize), StarError> {
    let nz = model.nz;
    // `star/private/rsp_step.f90:219-229`: the solver partials self-test.
    let mut iter_for_dfridr: i64 = -1;
    let test_partials_k = model.controls.solver_test_partials_k;
    model.with_internal_controls_diff(
        "rsp_step:solver_test_partials_k:l225",
        "star/private/rsp_step.f90:219-229",
        |c| c.solver_test_partials_k = 0,
    );
    if model.model_number as i64
        == model.controls.solver_test_partials_call_number
        && model.controls.solver_test_partials_dx_0 > 0.0
        && model.controls.solver_test_partials_iter_number > 0
        && test_partials_k > 0
    {
        iter_for_dfridr = model.controls.solver_test_partials_iter_number;
    }
    let prec2 = model.controls.rsp.tol_max_corr;
    let dxh = 0.3_f64;
    let max_retries = model.controls.rsp.max_retries_per_step;
    let max_iters = model.controls.rsp.max_iters_per_try;
    let r_center_start = model.r_center;

    save_start_vars(model, wk);
    for k0 in 0..nz {
        let l_k = model.aux.rsp.fr_rsp[k0]
            * 4.0
            * PI
            * spyres_math::pow2(model.r[k0])
            + model.aux.rsp.lc_rsp[k0]
            + model.aux.rsp.lt_rsp[k0];
        model.lum[k0] = l_k;
        model.lum_start[k0] = l_k;
    }
    set_f_edd(model);
    let p_surf = get_psurf(model, chem)?;
    set_min_k_for_turbulent_flux(model, dc);

    if model.v_center > model.v[nz - 1] && model.v_center > 0.0 {
        let dt_max = 1.0e-2 * (model.r[nz - 1] - model.r_center)
            / (model.v_center - model.v[nz - 1]);
        if model.dt > dt_max {
            // Unconditional `mesa_error` (`star/private/rsp_step.f90:268`).
            return Err(StarError::InvalidInput(String::from(
                "mesa_error: HYD compressing innermost cell \
                 (star/private/rsp_step.f90:268)",
            )));
        }
    }
    // `star/private/rsp_step.f90:278-280`: the general `&controls` values.
    let f_min = model.controls.ts_stop.force_timestep_min;
    if model.dt < f_min && f_min > 0.0 {
        model.dt = f_min;
    }
    if model.controls.ts_stop.force_timestep > 0.0 {
        model.dt = model.controls.ts_stop.force_timestep;
    }

    let mut retries = 0usize;
    for num_tries in 1..=(max_retries + 1) {
        let mut converged = false;
        set_1st_iter_r_using_v_start(model);
        model.r_center += model.dt * model.v_center;

        for iter in 1..=max_iters {
            model.aux.solver_iter = iter;
            if iter as i64 == iter_for_dfridr {
                model.with_internal_controls_diff(
                    "rsp_step:solver_test_partials_k:restore",
                    "star/private/rsp_step.f90:219-229",
                    |c| c.solver_test_partials_k = test_partials_k,
                );
            }
            eval_vars(model, chem, dc, wk, iter, 1, nz)?;
            eval_eqns(model, dc, wk, band, p_surf);
            if iter as i64 == iter_for_dfridr {
                // `check_partial` (`star/private/rsp_step.f90:365-382`): no
                // `RSP` equation sets `solver_test_partials_var` (every
                // `test_partials` is `.false.`), so it stays at the `0` stored
                // at `:227` and `check_partial` always stops at `:373`.
                return Err(StarError::InvalidInput(String::from(
                    "mesa_error: check_partial: need to set \
                     test_partials_var (star/private/rsp_step.f90:371-373)",
                )));
            }
            if crate::io::stepdump::active() {
                if iter == 1 {
                    stepdump_rsp_call(model, wk, band, num_tries, p_surf);
                } else {
                    let (rnorm, rmax, rk, rj) =
                        stepdump_rsp_stats(nz, &band.hr, true);
                    let conv = i64::from(converged);
                    stepdump_rsp_line(
                        model.model_number,
                        wk.nzn,
                        "RSP_RESID",
                        &[num_tries as i64, iter as i64, conv],
                        &[rnorm, rmax],
                        &[rk, rj],
                    );
                }
            }
            if converged {
                model.with_internal_controls_diff(
                    "rsp_step:solver_test_partials_k:restore",
                    "star/private/rsp_step.f90:219-229",
                    |c| c.solver_test_partials_k = test_partials_k,
                );
                return Ok((iter - 1, retries));
            }
            // `start_time` / `update_time(..., s% time_solver_matrix)`
            // around `solve_for_corrections` and `apply_corrections`
            // (`star/private/rsp_step.f90:303-307`).
            let timing_start = model.aux.timing.start_time();
            solve_for_corrections(band)?;
            if crate::io::stepdump::active() {
                let (dxnorm, dxmax, dxk, dxj) =
                    stepdump_rsp_stats(nz, &band.hr, false);
                stepdump_rsp_line(
                    model.model_number,
                    wk.nzn,
                    "RSP_SOLVE",
                    &[num_tries as i64, iter as i64],
                    &[dxnorm, dxmax],
                    &[dxk, dxj],
                );
            }
            let c = apply_corrections(model, dc, wk, band, dxh)?;
            model.aux.timing.update_time(
                timing_start,
                crate::state::timing::TimeBucket::SolverMatrix,
            );
            if crate::io::stepdump::active() {
                stepdump_rsp_line(
                    model.model_number,
                    wk.nzn,
                    "RSP_CORR",
                    &[num_tries as i64, iter as i64],
                    &[c.ezh, c.xxt, c.xxc, c.xxe, c.xxl],
                    &[c.kt_max, c.kw_max, c.ke_max, c.kl_max],
                );
            }
            if iter == 1 {
                continue;
            }
            // `HYD` passes its `DXXT, DXXC` as the `XXT, XXC` arguments of
            // `apply_corrections` (`star/private/rsp_step.f90:305-306, 945-947`).
            converged = c.xxt.abs() < prec2 && c.xxc.abs() < prec2;
        }

        // `doing_retry` (`star/private/rsp_step.f90:336-352`).
        if num_tries == max_retries + 1 {
            return Err(StarError::InvalidInput(format!(
                "mesa_error: RSP: step num_retries = RSP_max_retries_per_step \
                 at model {} (star/private/rsp_step.f90:341)",
                model.model_number
            )));
        }
        restore_start_vars(model, wk);
        model.r_center = r_center_start;
        model.dt /= 2.0;
        retries += 1;
        // `s% num_retries` is accumulated by the caller from the returned
        // count, so the running total here is `num_retries + retries`.
        let max_number_retries = model.controls.max_number_retries;
        if max_number_retries >= 0
            && (model.num_retries + retries) as isize > max_number_retries
        {
            return Err(StarError::InvalidInput(format!(
                "mesa_error: RSP: num_retries > max_number_retries at model {} \
                 (star/private/rsp_step.f90:349)",
                model.model_number
            )));
        }
    }

    // `write(*,*) ' NO CONVERGENCE IN HYD ...'; stop`
    // (`star/private/rsp_step.f90:316-317`).
    Err(StarError::InvalidInput(format!(
        "stop: NO CONVERGENCE IN HYD, TIME STEP: {} \
         (star/private/rsp_step.f90:316-317)",
        model.model_number
    )))
}

/// Evaluates surface pressure $P_{\mathrm{surf}}$ (`get_Psurf` in `star/private/rsp_step.f90:507-534`).
pub fn get_psurf(
    model: &StarModel,
    chem: &RspChemCache,
) -> Result<f64, StarError> {
    if model.controls.rsp.fixed_psurf {
        Ok(model.aux.rsp.psurf_from_atm)
    } else if model.controls.rsp.use_atm_grey_with_kap_for_psurf {
        let (_t_s, p_s, _kap_s, _teff_a) = get_surf_p_t_kap(
            model,
            chem,
            model.m[0],
            model.r[0],
            model.lum[0],
            (2.0 / 3.0) * model.controls.tau_factor,
            1.0e-2,
        )?;
        Ok(p_s)
    } else if model.controls.rsp.use_prad_for_psurf {
        Ok(CRAD * spyres_math::powi_f90(model.t[0], 4) / 3.0)
    } else if model.controls.rsp.psurf >= 0.0 {
        Ok(model.controls.rsp.psurf)
    } else {
        Ok(0.0)
    }
}

/// Evaluates thermal, turbulent, kinetic, gravitational, and radiated energies
/// (`calculate_energies` in `star/private/rsp_step.f90:537-577`,
/// `star/private/star_utils.f90:2176-2277`).
pub fn calculate_energies(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &RspHydWork,
) -> f64 {
    let nzn = wk.nzn;
    let mut egrv = 0.0_f64;
    let mut ethe = 0.0_f64;
    let mut ekin = 0.0_f64;
    let mut econ = 0.0_f64;

    for i in 1..=nzn {
        let k0 = nzn - i;
        let dm = model.dm[k0];
        ethe += (model.aux.rsp.egas_rsp[k0] + model.aux.rsp.erad_rsp[k0]) * dm;
        econ += spyres_math::pow2(wk.w[k0]) * dm;
        ekin += crate::hydro::cell_energy::cell_specific_ke(model, k0) * dm;
        egrv += crate::hydro::cell_energy::cell_specific_pe(model, k0) * dm;
    }

    let total_radiation = if model.controls.rsp.hydro_only {
        0.0
    } else {
        model.dt
            * (model.l_center
                - (dc.wtr * model.lum[0] + dc.wtr1 * model.lum_start[0]))
    };

    let rsp = &mut model.aux.rsp;
    rsp.ethe = ethe;
    rsp.econ = econ;
    rsp.ekin = ekin;
    rsp.egrv = egrv;
    rsp.etot = ethe + ekin + econ + egrv;
    rsp.ede_start -= rsp.e0;
    if ekin > rsp.ekmax {
        rsp.ekmax = ekin;
    }
    if ekin < rsp.ekmin {
        rsp.ekmin = ekin;
    }
    total_radiation
}

/// Evaluates photospheric radius and updates `model.teff` via `get_phot_info` +
/// `atm_Teff` (`rsp_set_Teff` in `star/private/rsp_step.f90:621-630`, `star/private/star_utils.f90:1129-1208`).
pub fn rsp_set_teff(model: &mut StarModel) {
    let (l_phot, r_phot) = get_phot_l_and_r(model);
    model.teff = atm_teff(l_phot, r_phot);
}

/// Photospheric `(L, r)` outputs of `get_phot_info` that `rsp_set_Teff`
/// reads (`star/private/star_utils.f90:1128-1207`); `dtau` uses the stored
/// `s% rmid(k)` (`:1162`), which the `RSP` path keeps as
/// `0.5*(r(k) + r(k+1))` (`star/private/rsp_def.f90:557, 612`).
fn get_phot_l_and_r(model: &StarModel) -> (f64, f64) {
    let nz = model.nz;
    let l_surf = f_max_mesa(1.0, model.lum[0]);
    if model.controls.tau_factor >= 1.0 {
        return (l_surf, model.r[0]);
    }
    let tau_phot = model.tau_base;
    let mut tau00 = model.controls.tau_factor * model.tau_base;
    let pi4 = 4.0 * PI;
    for k0 in 0..(nz.saturating_sub(1)) {
        let dtau = model.dm[k0] * model.opacity[k0]
            / (pi4 * model.rmid[k0] * model.rmid[k0]);
        let taup1 = tau00 + dtau;
        if taup1 >= tau_phot && dtau > 0.0 {
            let r003 = spyres_math::pow3(model.r[k0]);
            let rp13 = spyres_math::pow3(model.r[k0 + 1]);
            let r3 = r003 + (rp13 - r003) * (tau_phot - tau00) / dtau;
            return (l_surf, spyres_math::pow(r3, 1.0 / 3.0));
        }
        tau00 = taup1;
    }
    (f_max_mesa(1.0, model.l_center), model.r_center)
}

/// Sets the Eddington factor $f_{\mathrm{Edd}} = 1/3$ and surface Eddington factor
/// $g_{\mathrm{Edd}} = 0.5$ (`set_f_Edd` in `star/private/rsp_step.f90:633-640`).
pub fn set_f_edd(model: &mut StarModel) {
    let nz = model.nz;
    model.aux.rsp.g_edd = 0.5;
    model.aux.rsp.f_edd_rsp[..nz].fill(F_EDD_ISOTROPIC);
}

fn set_min_k_for_turbulent_flux(model: &mut StarModel, dc: &RspDerivedConsts) {
    if dc.alfat <= 0.0 {
        model.aux.rsp.min_k_for_turbulent_flux = 0;
        return;
    }
    let nz = model.nz;
    let mut tau = 0.0_f64;
    let mut min_k = nz;
    for k0 in 0..(nz.saturating_sub(1)) {
        let rmid = 0.5 * (model.r[k0] + model.r[k0 + 1]);
        tau += model.dm[k0] * model.opacity[k0]
            / (4.0 * PI * spyres_math::pow2(rmid));
        if tau >= model.controls.rsp.min_tau_for_turbulent_flux {
            min_k = k0 + 1;
            break;
        }
    }
    model.aux.rsp.min_k_for_turbulent_flux = min_k;
}

fn set_1st_iter_r_using_v_start(model: &mut StarModel) {
    let nzn = model.nz;
    let mut ehjt = 1.0_f64;
    for k0 in 0..nzn {
        let eh1 = if k0 + 1 == nzn {
            -(model.aux.rsp.v_start_rsp[k0] - model.v_center) * model.dt
                / (model.aux.rsp.r_start_rsp[k0] - model.r_center)
                / 0.8
        } else {
            -(model.aux.rsp.v_start_rsp[k0] - model.aux.rsp.v_start_rsp[k0 + 1])
                * model.dt
                / (model.aux.rsp.r_start_rsp[k0]
                    - model.aux.rsp.r_start_rsp[k0 + 1])
                / 0.8
        };
        ehjt = 1.0 / f_max_mesa(eh1, f_max_mesa(1.0 / ehjt, 1.0));
    }
    for k0 in 0..nzn {
        model.r[k0] = model.aux.rsp.r_start_rsp[k0]
            + ehjt * model.dt * model.aux.rsp.v_start_rsp[k0];
        model.v[k0] = (2.0 * ehjt - 1.0) * model.aux.rsp.v_start_rsp[k0];
    }
}

/// Snapshots current zone and face fields into `*_start` arrays at the
/// beginning of a nonlinear step (`save_start_vars` in
/// `star/private/rsp_step.f90:643-667`).
pub fn save_start_vars(model: &mut StarModel, wk: &RspHydWork) {
    for i in 1..=wk.nzn {
        let k0 = wk.nzn - i;
        let rsp = &mut model.aux.rsp;
        rsp.t_start_rsp[k0] = model.t[k0];
        rsp.r_start_rsp[k0] = model.r[k0];
        rsp.pgas_start[k0] = model.pgas[k0];
        rsp.prad_start[k0] = model.prad[k0];
        rsp.pvsc_start[k0] = rsp.pvsc_rsp[k0];
        rsp.vol_start[k0] = rsp.vol_rsp[k0];
        rsp.csound_start_rsp[k0] = model.csound[k0];
        rsp.opacity_start[k0] = model.opacity[k0];
        rsp.egas_start[k0] = rsp.egas_rsp[k0];
        rsp.erad_start[k0] = rsp.erad_rsp[k0];
        rsp.w_start[k0] = wk.w[k0];
        rsp.ptrb_start[k0] = rsp.ptrb_rsp[k0];
        rsp.chi_start[k0] = rsp.chi_rsp[k0];
        rsp.v_start_rsp[k0] = model.v[k0];
        rsp.fr_start[k0] = rsp.fr_rsp[k0];
        rsp.lc_start[k0] = rsp.lc_rsp[k0];
        rsp.lt_start[k0] = rsp.lt_rsp[k0];
        rsp.coupl_start[k0] = rsp.coupl_rsp[k0];
    }
}

fn restore_start_vars(model: &mut StarModel, wk: &mut RspHydWork) {
    for i in 1..=wk.nzn {
        let k0 = wk.nzn - i;
        let rsp = &mut model.aux.rsp;
        model.t[k0] = rsp.t_start_rsp[k0];
        model.r[k0] = rsp.r_start_rsp[k0];
        model.pgas[k0] = rsp.pgas_start[k0];
        model.prad[k0] = rsp.prad_start[k0];
        rsp.pvsc_rsp[k0] = rsp.pvsc_start[k0];
        rsp.vol_rsp[k0] = rsp.vol_start[k0];
        model.csound[k0] = rsp.csound_start_rsp[k0];
        model.opacity[k0] = rsp.opacity_start[k0];
        rsp.egas_rsp[k0] = rsp.egas_start[k0];
        rsp.erad_rsp[k0] = rsp.erad_start[k0];
        wk.w[k0] = rsp.w_start[k0];
        rsp.et_rsp[k0] = wk.w[k0] * wk.w[k0];
        rsp.ptrb_rsp[k0] = rsp.ptrb_start[k0];
        rsp.chi_rsp[k0] = rsp.chi_start[k0];
        model.v[k0] = rsp.v_start_rsp[k0];
        model.lum[k0] = model.lum_start[k0];
        rsp.fr_rsp[k0] = rsp.fr_start[k0];
        rsp.lc_rsp[k0] = rsp.lc_start[k0];
        rsp.lt_rsp[k0] = rsp.lt_start[k0];
        rsp.coupl_rsp[k0] = rsp.coupl_start[k0];
    }
}

/// Correction diagnostics of `apply_corrections` (`EZH`, the signed
/// `XXT, XXC, XXE, XXL`, and the 1-based cells `kT_max, kW_max, kE_max, kL_max`).
struct RspCorrStats {
    ezh: f64,
    xxt: f64,
    xxc: f64,
    xxe: f64,
    xxl: f64,
    kt_max: i64,
    kw_max: i64,
    ke_max: i64,
    kl_max: i64,
}

fn stepdump_rsp_names(
    nz: usize,
) -> (Vec<String>, Vec<String>, usize, usize, usize) {
    let vars = ["T", "RSP_w", "erad", "Fr", "r", "v"]
        .into_iter()
        .map(String::from)
        .collect();
    let equs = ["equ_T", "equ_w", "equ_erad", "equ_Fr", "equ_r"]
        .into_iter()
        .map(String::from)
        .collect();
    (vars, equs, 6, 0, nz)
}

fn stepdump_rsp_stats(
    nz: usize,
    vec: &[f64],
    negate: bool,
) -> (f64, f64, i64, i64) {
    let mut sum_sq = 0.0_f64;
    let mut max_val = 0.0_f64;
    let mut max_k: i64 = -1;
    let mut max_j: i64 = -1;
    for k in 1..=nz {
        let i = nz + 1 - k;
        let base = 1 + NV * (i - 1);
        for j in 1..=NV {
            let mut v = vec[base + j];
            if negate {
                v = -v;
            }
            sum_sq += v * v;
            if v.abs() > max_val.abs() {
                max_val = v;
                max_k = k as i64;
                max_j = j as i64;
            }
        }
    }
    let norm_val = if nz > 0 {
        (sum_sq / ((NV * nz) as f64)).sqrt()
    } else {
        0.0
    };
    (norm_val, max_val, max_k, max_j)
}

fn stepdump_rsp_call(
    model: &StarModel,
    wk: &RspHydWork,
    band: &RspHydBand,
    num_tries: usize,
    p_surf: f64,
) {
    let dump_model = model.model_number;
    let (rnorm, rmax, max_k, max_j) =
        stepdump_rsp_stats(wk.nzn, &band.hr, true);
    crate::io::stepdump::record_kind(
        2,
        dump_model,
        || stepdump_rsp_names(wk.nzn),
        |buf, id, new_model| {
            crate::io::stepdump::push_line(
                buf,
                "CALL",
                id,
                dump_model,
                &[],
                &[model.dt, rnorm, rmax],
                &[max_k, max_j],
            );
            if new_model {
                let rsp = &model.aux.rsp;
                for k in 1..=wk.nzn {
                    let k0 = k - 1;
                    let i = wk.nzn + 1 - k;
                    let base = 1 + NV * (i - 1);
                    let state = [
                        model.t[k0],
                        wk.w[k0],
                        rsp.erad_rsp[k0],
                        rsp.fr_rsp[k0],
                        model.r[k0],
                        model.v[k0],
                    ];
                    crate::io::stepdump::push_line(
                        buf,
                        "STATE",
                        id,
                        dump_model,
                        &[k as i64],
                        &state,
                        &[],
                    );
                    crate::io::stepdump::push_line(
                        buf,
                        "DM",
                        id,
                        dump_model,
                        &[k as i64],
                        &[model.dm[k0]],
                        &[],
                    );
                    let rspaux = [
                        rsp.vol_rsp[k0],
                        model.pgas[k0],
                        model.prad[k0],
                        rsp.egas_rsp[k0],
                        model.csound[k0],
                        model.cp[k0],
                        rsp.qq_rsp[k0],
                        model.opacity[k0],
                        rsp.hp_face[k0],
                        rsp.y_face_rsp[k0],
                        rsp.pii_rsp[k0],
                        rsp.pvsc_rsp[k0],
                        rsp.ptrb_rsp[k0],
                        rsp.chi_rsp[k0],
                        rsp.eq_rsp[k0],
                        rsp.coupl_rsp[k0],
                        rsp.lc_rsp[k0],
                        rsp.lt_rsp[k0],
                        rsp.uq_rsp[k0],
                    ];
                    crate::io::stepdump::push_line(
                        buf,
                        "RSPAUX",
                        id,
                        dump_model,
                        &[k as i64],
                        &rspaux,
                        &[],
                    );
                    let equ = [
                        -band.hr[base + 1],
                        -band.hr[base + 2],
                        -band.hr[base + 3],
                        -band.hr[base + 4],
                        -band.hr[base + 5],
                    ];
                    crate::io::stepdump::push_line(
                        buf,
                        "EQU",
                        id,
                        dump_model,
                        &[k as i64],
                        &equ,
                        &[],
                    );
                }
            }
            crate::io::stepdump::push_line(
                buf,
                "RSP_TRY",
                id,
                dump_model,
                &[num_tries as i64],
                &[model.dt, model.r_center, p_surf],
                &[],
            );
        },
    );
}

fn stepdump_rsp_line(
    dump_model: usize,
    nz: usize,
    tag: &str,
    ints: &[i64],
    vals: &[f64],
    tail: &[i64],
) {
    crate::io::stepdump::record_kind(
        2,
        dump_model,
        || stepdump_rsp_names(nz),
        |buf, id, _| {
            crate::io::stepdump::push_line(
                buf, tag, id, dump_model, ints, vals, tail,
            );
        },
    );
}

/// Applies the under-relaxed Newton correction `DX` to `T`, `erad`, `w`, `v`,
/// `r`, and `Fr` and returns the correction diagnostics
/// (`apply_corrections` in `star/private/rsp_step.f90:945-1083`).
///
/// The returned `xxt` and `xxc` are upstream's signed `XXT = DX(IT)/T(k)` and
/// `XXC = DX(IW)/max(1d-99, w(k))` at the last zone that raised the running
/// maxima; `HYD` tests convergence on their absolute values.
///
/// Upstream also stores `s% Lr(k) = s% Fr(k)*4d0*pi*s% r(k)**2`
/// (`star/private/rsp_step.f90:1059`); `s% Lr` has no reader in MESA `26.4.1`
/// outside `star/private/hydro_rsp2.f90` (which overwrites it), so it is not
/// mirrored here.
fn apply_corrections(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
    band: &RspHydBand,
    dxh: f64,
) -> Result<RspCorrStats, StarError> {
    let dx = &band.hr;
    let mut ezh = 1.0_f64;
    for i in 1..=wk.nzn {
        let k0 = wk.nzn - i;
        let (it, iw, ie, _il, ir) = RspHydBand::row_indices(i);
        let xxc = if wk.w[k0] > 1.0e2 * dc.efl0 {
            (dx[iw] / wk.w[k0]).abs() / dxh
        } else {
            0.0
        };
        let xxr = if i == 1 {
            (-dx[ir] / (model.r[k0] - model.r_center)) / dxh
        } else {
            ((dx[ir - NV] - dx[ir]) / (model.r[k0] - model.r[k0 + 1])) / dxh
        };
        let xxe = (dx[ie] / model.aux.rsp.erad_rsp[k0]).abs() / dxh;
        let xxt = (dx[it] / model.t[k0]).abs() / dxh;
        ezh = 1.0
            / f_max_mesa(
                f_max_mesa(1.0 / ezh, xxe),
                f_max_mesa(f_max_mesa(xxt, xxc), xxr),
            );
    }

    let mut dxxt = 0.0_f64;
    let mut dxxc = 0.0_f64;
    let mut dxxe = 0.0_f64;
    let mut dxxl = 0.0_f64;
    let (mut xxt, mut xxc, mut xxe, mut xxl) =
        (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
    let (mut kt_max, mut kw_max, mut ke_max, mut kl_max) =
        (0_i64, 0_i64, 0_i64, 0_i64);
    for i in 1..=wk.nzn {
        let k0 = wk.nzn - i;
        let (it, iw, ie, il, ir) = RspHydBand::row_indices(i);
        model.t[k0] += ezh * dx[it];
        model.aux.rsp.erad_rsp[k0] += ezh * dx[ie];
        if i > dc.ibotom && i < wk.nzn {
            if wk.w[k0] + ezh * dx[iw] <= 0.0 {
                wk.w[k0] = dc.efl0 * model.aux.rsp.rng.next_f64()? * 1.0e-6;
            } else {
                wk.w[k0] += ezh * dx[iw];
            }
            model.aux.rsp.et_rsp[k0] = wk.w[k0] * wk.w[k0];
        }
        model.v[k0] = model.v[k0]
            - (model.v[k0] + model.aux.rsp.v_start_rsp[k0])
            + 2.0 / model.dt
                * (ezh * dx[ir]
                    + (model.r[k0] - model.aux.rsp.r_start_rsp[k0]));
        model.r[k0] += ezh * dx[ir];
        model.aux.rsp.fr_rsp[k0] += ezh * dx[il];

        let dxkt = dxxt;
        let dxkc = dxxc;
        let dxke = dxxe;
        let dxkl = dxxl;
        dxxt = f_max_mesa((dx[it] / model.t[k0]).abs(), dxxt);
        dxxe = f_max_mesa((dx[ie] / model.aux.rsp.erad_rsp[k0]).abs(), dxxe);
        dxxl = f_max_mesa((dx[il] / model.aux.rsp.fr_rsp[k0]).abs(), dxxl);
        if wk.w[k0] > 1.0e-2 * dc.efl0 {
            dxxc = f_max_mesa((dx[iw] / wk.w[k0]).abs(), dxxc);
        }
        let k1 = (k0 + 1) as i64;
        if dxxc > dxkc {
            kw_max = k1;
            xxc = dx[iw] / f_max_mesa(wk.w[k0], 1.0e-99);
        }
        if dxxt > dxkt {
            kt_max = k1;
            xxt = dx[it] / model.t[k0];
        }
        if dxxe > dxke {
            ke_max = k1;
            xxe = dx[ie] / model.aux.rsp.erad_rsp[k0];
        }
        if dxxl > dxkl {
            kl_max = k1;
            xxl = dx[il] / model.aux.rsp.fr_rsp[k0];
        }
    }
    Ok(RspCorrStats {
        ezh,
        xxt,
        xxc,
        xxe,
        xxl,
        kt_max,
        kw_max,
        ke_max,
        kl_max,
    })
}

#[cfg(test)]
#[path = "../unit_tests/inline/rsp_hyd.rs"]
mod tests;
