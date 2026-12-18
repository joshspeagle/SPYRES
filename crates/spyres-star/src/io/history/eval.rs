// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-step `history.data` scalar and nuclide row evaluation
//! (`star/private/history.f90`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_colors::{ColorsContext, ColorsError, ColorsEvalOutput};
use spyres_const::{
    CLIGHT, FOUR_PI, LN10, L_SUN, M_SUN, PI, R_SUN, SECDAY, SECYER,
};
use spyres_eos::I_LN_PGAS;

use super::specs::{HistoryColumnSpec, HistoryIsoQuery, MesaCellValue};
use crate::controls::StarError;
use crate::evolve::core_masses::{get_ejecta_mass, get_remnant_mass};
use crate::io::history::integrals::{apsidal_constant, get_int_k_r_dr};
use crate::io::report::{
    center_avg_x_by_name, center_avg_x_slot, center_value, center_value_by,
    csound_face_at, equatorial_and_polar_r_cm, eval_astero_report_scalars,
    eval_cell_entropy_kerg, eval_center_omega_div_omega_crit,
    eval_conv_time_scales, eval_csound_at, eval_history_burning_regions,
    eval_history_mixing_regions, eval_ledd_erg_s, eval_shock_info,
    eval_surface_w_div_w_kep, eval_upstream_omega_crit, get_lrad_div_ledd,
    gravity_darkening_l_coeff, gravity_darkening_teff_coeff,
    iso_slot_for_chem_id, resolve_iso_slot, safe_log10, star_avg_x_slot,
    surface_avg_x_by_name, surface_avg_x_slot, StepReportContext,
};
use crate::state::core_boundaries::CoreBoundaryInfo;
use crate::state::model::StarModel;

fn eval_core_bdy_prop(bdy: &CoreBoundaryInfo, suffix: &str) -> MesaCellValue {
    match suffix {
        "radius" => MesaCellValue::Float(bdy.radius_rsun),
        "lgT" => MesaCellValue::Float(bdy.lg_t),
        "lgRho" => MesaCellValue::Float(bdy.lg_rho),
        "L" => MesaCellValue::Float(bdy.lum_lsun),
        "v" => MesaCellValue::Float(bdy.vel_cms),
        "omega" => MesaCellValue::Float(bdy.omega),
        "omega_div_omega_crit" => {
            MesaCellValue::Float(bdy.omega_div_omega_crit)
        }
        _ => MesaCellValue::Int(bdy.kbdy_1based as i64),
    }
}

/// Evaluates `cz_*` and `cz_top_*` scalars for the largest convective mixing
/// region (`star/private/history.f90:2438-2704`).
fn eval_largest_cz_prop(
    model: &StarModel,
    ctx: &StepReportContext,
    is_top: bool,
    suffix: &str,
) -> MesaCellValue {
    let nz = model.nz;
    let region_k =
        ctx.mix
            .largest_conv_top_bot
            .map(|(top, bot)| if is_top { top } else { bot });
    let Some(k) = region_k else {
        let missing_val = match suffix {
            "log_xmass" | "log_xmsun" => -99.0,
            _ => 0.0,
        };
        return MesaCellValue::Float(missing_val);
    };
    let sum_dq_above =
        || -> f64 { model.dq.get(..k).map_or(0.0, |s| s.iter().sum()) };
    let v = match suffix {
        "log_xmass" => safe_log10(model.xmstar * sum_dq_above()),
        "log_xmsun" => safe_log10(model.xmstar * sum_dq_above() / M_SUN),
        "xm" => model.xmstar * sum_dq_above() / M_SUN,
        "logT" => model.ln_t[k] / LN10,
        "logRho" => model.lnd[k] / LN10,
        "logP" => model.ln_peos[k] / LN10,
        "log_column_depth" => safe_log10(
            model.xmstar * sum_dq_above() / (FOUR_PI * model.r[k] * model.r[k]),
        ),
        "log_radial_depth" => safe_log10(model.r[0] - model.r[k]),
        "luminosity" => model.lum[k] / L_SUN,
        "log_tau" => safe_log10(model.tau[k]),
        "opacity" => model.opacity[k],
        "log_eps_nuc" => safe_log10(model.eps_nuc[k]),
        "t_heat" => {
            if model.eps_nuc[k] <= 0.0 {
                1.0e99
            } else {
                model.cp[k] * model.t[k] / model.eps_nuc[k]
            }
        }
        "eta" => model.eta[k],
        "csound" => model.csound[k],
        "scale_height" => model.scale_height.get(k).copied().unwrap_or(0.0),
        "grav" => model.grav[k],
        "zone_logdq" => safe_log10(model.dq[k]),
        "omega" => {
            if model.controls.rotation_flag {
                model.omega[k]
            } else {
                0.0
            }
        }
        "omega_div_omega_crit" => {
            if model.controls.rotation_flag {
                model.omega[k] / eval_upstream_omega_crit(model, k)
            } else {
                0.0
            }
        }
        "bot_mass" => {
            if k + 1 == nz {
                model.m_center / M_SUN
            } else {
                model.m[k] / M_SUN
            }
        }
        "bot_radius" => {
            if k + 1 == nz {
                model.r_center / R_SUN
            } else {
                model.r.get(k).copied().unwrap_or(0.0) / R_SUN
            }
        }
        "radius" => model.r.get(k).copied().unwrap_or(0.0) / R_SUN,
        _ => model.m[k] / M_SUN,
    };
    MesaCellValue::Float(v)
}

/// `set_abs_du_div_cs` (`star/private/star_utils.f90:1268-1325`): the
/// velocity jump plus sound speed `abs_du_plus_cs` and the smoothed jump over
/// sound speed `abs_du_div_cs` of each cell, from the start-of-step
/// velocities and the current `csound`. `set_hydro_vars` calls it when it
/// sets the mixing information (`star/private/hydro_vars.f90:555-563`), and
/// `min_dr_div_cs` reads the stored values.
pub(crate) fn set_abs_du_div_cs(model: &mut StarModel) {
    let nz = model.nz;
    let aux = &mut model.aux;
    aux.abs_du_plus_cs.resize(nz, 1.0e99);
    aux.abs_du_div_cs.resize(nz, 1.0e99);
    // `maxval(s% csound(max(1,k-5):min(nz,k+5)))`, 0-based `k`.
    let cs_window = |csound: &[f64], k: usize| -> f64 {
        let lo = k.saturating_sub(5);
        let hi = (k + 5).min(nz - 1);
        csound[lo..=hi]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f_max_mesa)
    };
    let smooth = |d: &mut [f64]| {
        // `do j = 1,3; do k=2,nz-1; abs_du_div_cs(k) =
        // sum(abs_du_div_cs(k-1:k+1))/3d0`.
        for _ in 0..3 {
            for k in 1..nz - 1 {
                d[k] = (d[k - 1] + d[k] + d[k + 1]) / 3.0;
            }
        }
    };
    if model.controls.v_flag {
        let vs = &model.v_start;
        for k in 1..nz {
            let abs_du = (vs[k] - vs[k - 1]).abs();
            let cs = cs_window(&model.csound, k);
            aux.abs_du_plus_cs[k] = abs_du + cs;
            aux.abs_du_div_cs[k] = abs_du / cs;
        }
        aux.abs_du_plus_cs[0] = aux.abs_du_plus_cs[1];
        aux.abs_du_div_cs[0] = aux.abs_du_div_cs[1];
        smooth(&mut aux.abs_du_div_cs);
    } else if model.controls.u_flag {
        let us = &model.u_start;
        for k in 1..nz - 1 {
            let abs_du = f_max_mesa(
                (us[k] - us[k + 1]).abs(),
                (us[k] - us[k - 1]).abs(),
            );
            let cs = cs_window(&model.csound, k);
            aux.abs_du_plus_cs[k] = abs_du + cs;
            aux.abs_du_div_cs[k] = abs_du / cs;
        }
        let k = nz - 1;
        aux.abs_du_plus_cs[k] = (us[k] - us[k - 1]).abs() + aux.csound_start[k];
        aux.abs_du_div_cs[k] = (us[k] - us[k - 1]).abs() / aux.csound_start[k];
        let k = 1;
        aux.abs_du_plus_cs[k] = (us[k] - us[k + 1]).abs() + aux.csound_start[k];
        aux.abs_du_div_cs[k] = (us[k] - us[k + 1]).abs() / aux.csound_start[k];
        aux.abs_du_plus_cs[0] = aux.abs_du_plus_cs[1];
        aux.abs_du_div_cs[0] = aux.abs_du_div_cs[1];
        smooth(&mut aux.abs_du_div_cs);
    } else {
        aux.abs_du_plus_cs.fill(1.0e99);
        aux.abs_du_div_cs.fill(1.0e99);
    }
}

/// `min_dr_div_cs` (`star/private/star_utils.f90:1488-1541`): the shortest
/// sound (`v_flag`) or signal (`u_flag`) crossing time of the cells between
/// `min_k_for_dt_div_min_dr_div_cs_limit` and `nz - 1` in the selected `q`
/// range, with the 1-based cell, from the `abs_du_plus_cs` and
/// `abs_du_div_cs` that `set_abs_du_div_cs` stored.
pub(crate) fn eval_min_dr_div_cs(model: &StarModel) -> (f64, i64) {
    let nz = model.nz;
    let mut min_k_1based = nz as i64;
    let mut min_dr_div_cs = 1.0e99_f64;
    let o = &model.controls.output;
    let min_q = o.min_q_for_dt_div_min_dr_div_cs_limit;
    let max_q = o.max_q_for_dt_div_min_dr_div_cs_limit;
    let k_min_0 = o.min_k_for_dt_div_min_dr_div_cs_limit.max(1) - 1;
    let remnant_mass = if model
        .controls
        .ts_stop
        .check_remnant_only_for_dt_div_min_dr_div_cs_limit
    {
        // `get_remnant_mass` (`star/private/star_utils.f90:1918-1921`).
        get_remnant_mass(model)
    } else {
        model.m[0]
    };
    let min_abs_u_div_cs = o.min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit;
    let min_abs_du_div_cs = o.min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit;
    let aux = &model.aux;
    if model.controls.v_flag {
        for k in k_min_0..nz.saturating_sub(1) {
            if model.m[k] > remnant_mass {
                continue;
            }
            if model.q[k] > max_q {
                continue;
            }
            if model.q[k] < min_q {
                break;
            }
            if model.v_start[k].abs() / model.csound[k] < min_abs_u_div_cs {
                continue;
            }
            if aux.abs_du_div_cs[k] < min_abs_du_div_cs {
                continue;
            }
            let dr_div_cs = (model.r[k] - model.r[k + 1]) / model.csound[k];
            if dr_div_cs < min_dr_div_cs {
                min_dr_div_cs = dr_div_cs;
                min_k_1based = (k + 1) as i64;
            }
        }
        return (min_dr_div_cs, min_k_1based);
    }
    if !model.controls.u_flag {
        return (min_dr_div_cs, min_k_1based);
    }
    for k in k_min_0..nz.saturating_sub(1) {
        if model.m[k] > remnant_mass {
            continue;
        }
        if model.q[k] > max_q {
            continue;
        }
        if model.q[k] < min_q {
            break;
        }
        if model.u_start[k].abs() / model.csound[k] < min_abs_u_div_cs {
            continue;
        }
        if aux.abs_du_div_cs[k] < min_abs_du_div_cs {
            continue;
        }
        let dr = model.r[k] - model.r[k + 1];
        let dt = dr / aux.abs_du_plus_cs[k];
        if dt < min_dr_div_cs {
            min_dr_div_cs = dt;
            min_k_1based = (k + 1) as i64;
        }
    }
    (min_dr_div_cs, min_k_1based)
}

/// `eval_min_cell_collapse_time(s, 2, nz, min_k, ierr)` as the history
/// columns call it (`star/private/history.f90:2407-2409`).
pub(crate) fn eval_min_cell_collapse_time(model: &StarModel) -> f64 {
    eval_min_cell_collapse_time_range(model, 2, model.nz).0
}

/// `eval_min_cell_collapse_time(s, k_lo, k_hi, min_collapse_k, ierr)`
/// (`star/private/star_utils.f90:1799-1835`) over the 1-based cells
/// `k_hi` down to `k_lo`: the shortest time for a cell to collapse,
/// `(r00 - rp1)/(vp1 - v00)`, and its 1-based cell (`-1` when none). Returns
/// `(1d99, -1)` without `v_flag` and `(-1, -1)` at the first cell whose
/// radius is not above the one below it (upstream's early return before its
/// unreachable `mesa_error`).
pub fn eval_min_cell_collapse_time_range(
    model: &StarModel,
    k_lo: usize,
    k_hi: usize,
) -> (f64, i64) {
    let mut rp1 = model.r_center;
    let mut vp1 = model.v_center;
    let mut min_collapse_time = 1.0e99;
    let mut min_collapse_k: i64 = -1;
    if !model.controls.v_flag {
        return (min_collapse_time, min_collapse_k);
    }
    let mut k = k_hi;
    while k >= k_lo && k >= 1 {
        let v00 = model.v[k - 1];
        let r00 = model.r[k - 1];
        if r00 <= rp1 {
            return (-1.0, -1);
        }
        if vp1 > v00 {
            let time = (r00 - rp1) / (vp1 - v00);
            if time < min_collapse_time {
                min_collapse_time = time;
                min_collapse_k = i64::try_from(k).unwrap_or(i64::MAX);
            }
        }
        rp1 = r00;
        vp1 = v00;
        k -= 1;
    }
    (min_collapse_time, min_collapse_k)
}

/// `s% photosphere_column_density` (`ysum`), which upstream leaves unset
/// when `tau_factor >= 1` (`star/private/star_utils.f90:1155-1158`, #467).
fn phot_column_density(
    ctx: &StepReportContext,
    name: &str,
) -> Result<f64, StarError> {
    ctx.phot.column_density.ok_or_else(|| {
        StarError::InvalidInput(format!(
            "history column '{name}' is undefined when tau_factor >= 1: upstream never sets ysum (star/private/star_utils.f90:1155-1158, #467)"
        ))
    })
}

#[allow(clippy::too_many_lines)]
fn eval_scalar_column(
    name: &'static str,
    model: &StarModel,
    ctx: &StepReportContext,
    astero_cache: &mut Option<(f64, f64, f64, f64)>,
) -> Result<MesaCellValue, StarError> {
    let nz = model.nz;
    let star_mass = model.mstar / M_SUN;
    let star_mdot = model.mstar_dot / (M_SUN / SECYER);
    // Stored `s% time_step` (`report.f90:226`, `history.f90:1414-1425`).
    let time_step_yr = model.aux.time_step_yr;
    let l_surf_lsun = model.surface_l_lsun();
    let r_surf_cm = model.r.first().copied().unwrap_or(0.0);
    let r_surf_rsun = r_surf_cm / R_SUN;
    let g_surf = model.grav.first().copied().unwrap_or(0.0);
    let csound_face0 = if nz > 0 {
        csound_face_at(model, 0)
    } else {
        0.0
    };
    let csound_surf = if nz > 0 {
        eval_csound_at(model, 0)?
    } else {
        0.0
    };
    let v_surf = if model.controls.u_flag {
        model.u.first().copied().unwrap_or(0.0)
    } else if model.controls.v_flag {
        model.v.first().copied().unwrap_or(0.0)
    } else {
        0.0
    };
    let has_vel = model.controls.u_flag || model.controls.v_flag;
    let vel_slice: &[f64] = if model.controls.u_flag {
        &model.u
    } else {
        &model.v
    };
    let sh = &model.aux.step_hist;
    let rc = &model.run_counters;
    let e_end = ctx.energies_erg.5;

    Ok(match name {
        "model_number" => MesaCellValue::Int(model.model_number as i64),
        "num_zones" | "zones" => MesaCellValue::Int(nz as i64),
        "species" => MesaCellValue::Int(model.species as i64),
        "num_retries" | "retries" => {
            MesaCellValue::Int(model.num_retries as i64)
        }
        // `star/private/history.f90:1548-1580`.
        "total_step_attempts" => MesaCellValue::Int(sh.total_step_attempts),
        "total_step_retries" => MesaCellValue::Int(sh.total_step_retries),
        "total_step_redos" => MesaCellValue::Int(sh.total_step_redos),
        "total_steps_taken" => MesaCellValue::Int(
            sh.total_step_attempts
                - sh.total_step_retries
                - sh.total_step_redos,
        ),
        "total_steps_finished" => MesaCellValue::Int(sh.total_steps_finished),
        "total_relax_step_attempts" => {
            MesaCellValue::Int(sh.total_relax_step_attempts)
        }
        "total_relax_step_retries" => {
            MesaCellValue::Int(sh.total_relax_step_retries)
        }
        "total_relax_step_redos" => {
            MesaCellValue::Int(sh.total_relax_step_redos)
        }
        "total_relax_steps_taken" => MesaCellValue::Int(
            sh.total_relax_step_attempts
                - sh.total_relax_step_retries
                - sh.total_relax_step_redos,
        ),
        "total_relax_steps_finished" => {
            MesaCellValue::Int(sh.total_relax_steps_finished)
        }
        "total_num_solver_iterations" => {
            MesaCellValue::Int(model.total_num_solver_iterations as i64)
        }
        "total_num_solver_calls_made" => {
            MesaCellValue::Int(model.total_num_solver_calls as i64)
        }
        // `star/private/history.f90:1512-1579`.
        "avg_skipped_setvars_per_step" => MesaCellValue::Float(
            rc.num_skipped_setvars as f64 / model.model_number.max(1) as f64,
        ),
        "avg_setvars_per_step" => MesaCellValue::Float(
            rc.num_setvars as f64 / model.model_number.max(1) as f64,
        ),
        "avg_solver_setvars_per_step" => MesaCellValue::Float(
            model.aux.num_solver_setvars as f64
                / model.model_number.max(1) as f64,
        ),
        "total_num_solver_calls_converged" => {
            MesaCellValue::Int(rc.total_num_solver_calls_converged)
        }
        "total_num_solver_calls_failed" => MesaCellValue::Int(
            model.total_num_solver_calls as i64
                - rc.total_num_solver_calls_converged,
        ),
        "total_num_solver_relax_iterations" => {
            MesaCellValue::Int(rc.total_num_solver_relax_iterations)
        }
        "total_num_solver_relax_calls_made" => {
            MesaCellValue::Int(rc.total_num_solver_relax_calls_made)
        }
        "total_num_solver_relax_calls_converged" => {
            MesaCellValue::Int(rc.total_num_solver_relax_calls_converged)
        }
        "total_num_solver_relax_calls_failed" => MesaCellValue::Int(
            rc.total_num_solver_relax_calls_made
                - rc.total_num_solver_relax_calls_converged,
        ),
        // `star/private/history.f90:2288-2289`.
        "tau_QHSE_yrs" => MesaCellValue::Float(rc.max_qhse_time_scale / SECYER),
        // `star/private/history.f90:2741-2742`.
        "elapsed_time" => MesaCellValue::Float(rc.total_elapsed_time),
        // `star/private/history.f90:2817-2831`.
        "k_for_test_CpT_absMdot_div_L" => {
            MesaCellValue::Int(rc.k_for_test_cpt_absmdot_div_l)
        }
        "q_for_test_CpT_absMdot_div_L" => {
            let k = rc.k_for_test_cpt_absmdot_div_l;
            if k == nz as i64 {
                MesaCellValue::Float(0.0)
            } else if k >= 1 && k <= nz as i64 {
                MesaCellValue::Float(model.q[(k - 1) as usize])
            } else {
                return Err(StarError::InvalidInput(format!(
                    "q_for_test_CpT_absMdot_div_L: upstream reads q({k}) out of bounds 1..{nz} before do_adjust_mass sets k_for_test_CpT_absMdot_div_L (star/private/history.f90:2824)"
                )));
            }
        }
        "logxq_for_test_CpT_absMdot_div_L" => {
            let k = rc.k_for_test_cpt_absmdot_div_l;
            if k == nz as i64 {
                MesaCellValue::Float(0.0)
            } else {
                // `sum(dq(1:k-1))`: empty for `k <= 1`; past `nz` upstream
                // reads `dq` out of bounds (#169).
                let n = usize::try_from(k - 1).unwrap_or(0);
                if n > nz {
                    return Err(StarError::InvalidInput(format!(
                        "logxq_for_test_CpT_absMdot_div_L: upstream sums dq(1:{n}) past nz={nz} (star/private/history.f90:2830)"
                    )));
                }
                let mut sum = 0.0_f64;
                for &dq in &model.dq[..n] {
                    sum += dq;
                }
                MesaCellValue::Float(safe_log10(sum))
            }
        }
        // `star/private/history.f90:3004-3011`.
        "TDC_num_cells" => MesaCellValue::Int(
            model
                .aux
                .mixing
                .tdc_num_iters
                .get(..nz)
                .ok_or_else(|| {
                    StarError::InvalidInput(String::from(
                        "TDC_num_cells: tdc_num_iters shorter than nz",
                    ))
                })?
                .iter()
                .filter(|&&n| n > 0)
                .count() as i64,
        ),
        "avg_num_solver_iters" => MesaCellValue::Float(
            (model.total_num_solver_iterations as f64)
                / (model.total_num_solver_calls as f64),
        ),
        "num_solver_iterations" | "num_iters" => {
            MesaCellValue::Int(sh.last_solver_iterations as i64)
        }
        "num_hydro_merges" => {
            MesaCellValue::Int(model.aux.num_hydro_merges as i64)
        }
        "num_hydro_splits" => {
            MesaCellValue::Int(model.aux.num_hydro_splits as i64)
        }
        "burn_solver_maxsteps" => {
            MesaCellValue::Int(if model.controls.op_split_burn {
                sh.burn_max_num_substeps as i64
            } else {
                0
            })
        }
        "rotation_solver_steps" => {
            MesaCellValue::Int(sh.num_rotation_solver_steps as i64)
        }
        "diffusion_solver_steps" => {
            MesaCellValue::Int(sh.num_diffusion_solver_steps as i64)
        }
        "diffusion_solver_iters" => {
            MesaCellValue::Int(sh.num_diffusion_solver_iters as i64)
        }
        "photosphere_cell_k" => {
            MesaCellValue::Int(ctx.phot.cell_k_1based as i64)
        }
        "phase_of_evolution" => {
            MesaCellValue::Int(i64::from(sh.phase_of_evolution))
        }

        "star_age" | "star_age_yr" => MesaCellValue::Float(model.star_age),
        "log_star_age" => MesaCellValue::Float(safe_log10(model.star_age)),
        "star_age_sec" => MesaCellValue::Float(model.star_age * SECYER),
        "log_star_age_sec" => {
            MesaCellValue::Float(safe_log10(model.star_age * SECYER))
        }
        "star_age_min" => MesaCellValue::Float(model.star_age * SECYER / 60.0),
        // `s% star_age * secyer / 60 / 60` and `/ 60 / 60 / 24`
        // (`star/private/history.f90:1406, 1408`), divided in that order.
        "star_age_hr" => {
            MesaCellValue::Float(model.star_age * SECYER / 60.0 / 60.0)
        }
        "star_age_day" | "day" => {
            MesaCellValue::Float(model.star_age * SECYER / 60.0 / 60.0 / 24.0)
        }

        "time_step" => MesaCellValue::Float(time_step_yr),
        "log_dt" => MesaCellValue::Float(safe_log10(time_step_yr)),
        "time_step_sec" => MesaCellValue::Float(model.dt),
        "log_dt_sec" => MesaCellValue::Float(safe_log10(time_step_yr * SECYER)),
        // `s% time_step * secyer / 60 / 60 / 24` (`history.f90:1423, 1425`).
        "time_step_days" => {
            MesaCellValue::Float(time_step_yr * SECYER / 60.0 / 60.0 / 24.0)
        }
        "log_dt_days" => MesaCellValue::Float(safe_log10(
            time_step_yr * SECYER / 60.0 / 60.0 / 24.0,
        )),

        "star_mass" | "Mass" => MesaCellValue::Float(star_mass),
        "log_star_mass" => MesaCellValue::Float(safe_log10(star_mass)),
        "log_xmstar" => MesaCellValue::Float(safe_log10(model.xmstar)),
        "delta_mass" => {
            MesaCellValue::Float(star_mass - model.controls.initial_mass)
        }
        "star_mdot" => MesaCellValue::Float(star_mdot),
        "log_abs_mdot" | "lg_Mdot" => {
            MesaCellValue::Float(safe_log10(star_mdot.abs()))
        }

        "m_center" => MesaCellValue::Float(model.m_center / M_SUN),
        "m_center_gm" => MesaCellValue::Float(model.m_center),
        "r_center" => MesaCellValue::Float(model.r_center / R_SUN),
        "r_center_cm" => MesaCellValue::Float(model.r_center),
        "r_center_km" => MesaCellValue::Float(model.r_center * 1.0e-5),
        "L_center" => MesaCellValue::Float(model.l_center / L_SUN),
        "log_L_center_ergs_s" => {
            MesaCellValue::Float(safe_log10(model.l_center))
        }
        "log_L_center" => {
            MesaCellValue::Float(safe_log10(model.l_center / L_SUN))
        }
        "v_center" => MesaCellValue::Float(model.v_center),
        "v_center_kms" => MesaCellValue::Float(model.v_center * 1.0e-5),
        "infall_div_cs" => {
            MesaCellValue::Float(if model.v_center < 0.0 && nz > 0 {
                -model.v_center / model.csound[nz - 1]
            } else {
                0.0
            })
        }

        "mdot_timescale" => MesaCellValue::Float(
            star_mass / f_max_mesa(1.0e-99, star_mdot.abs()),
        ),
        "kh_div_mdot_timescales" => MesaCellValue::Float(
            ctx.kh_timescale_yr
                / (star_mass / f_max_mesa(1.0e-99, star_mdot.abs())),
        ),
        // `star/private/history.f90:1469-1472`.
        "dlnR_dlnM" => {
            if nz > 0
                && star_mdot.abs() > 1.0e-99
                && !model.ln_r_start.is_empty()
            {
                let dlnm = (model.mstar - model.mstar_old)
                    / (0.5 * (model.mstar + model.mstar_old));
                MesaCellValue::Float(
                    (model.ln_r[0] - model.ln_r_start[0]) / dlnm,
                )
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "star_gravitational_mass" => MesaCellValue::Float(
            model.m_grav.first().copied().unwrap_or(0.0) / M_SUN,
        ),
        "star_mass_grav_div_mass" => {
            MesaCellValue::Float(if nz > 0 && model.m[0] > 0.0 {
                model.m_grav[0] / model.m[0]
            } else {
                1.0
            })
        }
        "e_thermal" => MesaCellValue::Float(
            (0..nz)
                .map(|k| model.dm[k] * model.t[k] * model.cp[k])
                .sum(),
        ),
        "total_angular_momentum" => {
            MesaCellValue::Float(ctx.total_angular_momentum)
        }
        "log_total_angular_momentum" => {
            MesaCellValue::Float(safe_log10(ctx.total_angular_momentum))
        }
        // `h_Tsurf_factor` (`star/private/history.f90:1487-1488`).
        "Tsurf_factor" => MesaCellValue::Float(model.controls.misc.tsurf_factor),
        "tau_factor" => MesaCellValue::Float(model.controls.tau_factor),
        "tau_surface" | "surface_optical_depth" => {
            MesaCellValue::Float(model.controls.tau_factor * model.tau_base)
        }
        "log_surf_optical_depth" => MesaCellValue::Float(safe_log10(
            model.controls.tau_factor * model.tau_base,
        )),
        "log_tau_center" => MesaCellValue::Float(if nz > 0 {
            safe_log10(model.tau[nz - 1])
        } else {
            -99.0
        }),
        "logT_max" | "log_max_T" => MesaCellValue::Float(if nz > 0 {
            model.ln_t[..nz]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max)
                / LN10
        } else {
            0.0
        }),
        "max_T" => MesaCellValue::Float(if nz > 0 {
            spyres_math::exp10(
                model.ln_t[..nz]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max)
                    / LN10,
            )
        } else {
            0.0
        }),
        "gamma1_min" => MesaCellValue::Float(
            crate::evolve::core_masses::eval_min_gamma1(model),
        ),
        "logQ_max" => MesaCellValue::Float(if nz > 0 {
            (0..nz)
                .map(|k| {
                    model.lnd[k] / LN10 - 2.0 * model.ln_t[k] / LN10 + 12.0
                })
                .fold(f64::NEG_INFINITY, f64::max)
        } else {
            0.0
        }),
        "logQ_min" => MesaCellValue::Float(if nz > 0 {
            (0..nz)
                .map(|k| {
                    model.lnd[k] / LN10 - 2.0 * model.ln_t[k] / LN10 + 12.0
                })
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        }),

        "surf_c12_minus_o16" => MesaCellValue::Float(
            surface_avg_x_by_name(model, "c12")
                - surface_avg_x_by_name(model, "o16"),
        ),
        "surf_num_c12_div_num_o16" => MesaCellValue::Float(
            (16.0 / 12.0) * surface_avg_x_by_name(model, "c12")
                // MESA 26.4.1 object __history_MOD_history_getval.constprop.0.isra.0+0x58db: operand order per `maxsd`/`minsd` (#1301).
                / f_max_mesa(surface_avg_x_by_name(model, "o16"), 1.0e-99),
        ),
        "conv_mx1_top" => MesaCellValue::Float(ctx.mix.conv_mx_q[0]),
        "conv_mx1_bot" => MesaCellValue::Float(ctx.mix.conv_mx_q[1]),
        "conv_mx2_top" => MesaCellValue::Float(ctx.mix.conv_mx_q[2]),
        "conv_mx2_bot" => MesaCellValue::Float(ctx.mix.conv_mx_q[3]),
        "mx1_top" => MesaCellValue::Float(ctx.mix.mx_q[0]),
        "mx1_bot" => MesaCellValue::Float(ctx.mix.mx_q[1]),
        "mx2_top" => MesaCellValue::Float(ctx.mix.mx_q[2]),
        "mx2_bot" => MesaCellValue::Float(ctx.mix.mx_q[3]),
        "conv_mx1_top_r" => MesaCellValue::Float(ctx.mix.conv_mx_r[0]),
        "conv_mx1_bot_r" => MesaCellValue::Float(ctx.mix.conv_mx_r[1]),
        "conv_mx2_top_r" => MesaCellValue::Float(ctx.mix.conv_mx_r[2]),
        "conv_mx2_bot_r" => MesaCellValue::Float(ctx.mix.conv_mx_r[3]),
        "mx1_top_r" => MesaCellValue::Float(ctx.mix.mx_r[0]),
        "mx1_bot_r" => MesaCellValue::Float(ctx.mix.mx_r[1]),
        "mx2_top_r" => MesaCellValue::Float(ctx.mix.mx_r[2]),
        "mx2_bot_r" => MesaCellValue::Float(ctx.mix.mx_r[3]),
        "mass_conv_core" => MesaCellValue::Float(ctx.mix.mass_conv_core),
        "mass_semiconv_core" => {
            MesaCellValue::Float(ctx.mix.mass_semiconv_core)
        }

        "epsnuc_M_1" => MesaCellValue::Float(ctx.epsnuc_out[0]),
        "epsnuc_M_2" => MesaCellValue::Float(ctx.epsnuc_out[1]),
        "epsnuc_M_3" => MesaCellValue::Float(ctx.epsnuc_out[2]),
        "epsnuc_M_4" => MesaCellValue::Float(ctx.epsnuc_out[3]),
        "epsnuc_M_5" => MesaCellValue::Float(ctx.epsnuc_out[4]),
        "epsnuc_M_6" => MesaCellValue::Float(ctx.epsnuc_out[5]),
        "epsnuc_M_7" => MesaCellValue::Float(ctx.epsnuc_out[6]),
        "epsnuc_M_8" => MesaCellValue::Float(ctx.epsnuc_out[7]),

        "power_h_burn" => MesaCellValue::Float(ctx.powers.power_h_burn),
        "log_LH" => MesaCellValue::Float(safe_log10(ctx.powers.power_h_burn)),
        "power_he_burn" => MesaCellValue::Float(ctx.powers.power_he_burn),
        "log_LHe" => MesaCellValue::Float(safe_log10(ctx.powers.power_he_burn)),
        "power_photo" => MesaCellValue::Float(ctx.powers.power_photo),
        "Lnuc_photo" | "lg_Lphoto" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_photo.abs()))
        }
        "power_z_burn" => MesaCellValue::Float(ctx.powers.power_z_burn),
        "log_LZ" => MesaCellValue::Float(safe_log10(ctx.powers.power_z_burn)),
        "log_Lneu" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_neutrinos))
        }
        "lg_Lneu" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_neutrinos.abs()))
        }
        "log_Lneu_nuc" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_nuc_neutrinos))
        }
        "log_Lneu_nonnuc" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_non_nuc_neu))
        }
        "power_nuc_burn" => MesaCellValue::Float(ctx.powers.power_nuc_burn),
        "log_power_nuc_burn" | "lg_Lnuc_tot" => {
            MesaCellValue::Float(safe_log10(ctx.powers.power_nuc_burn))
        }
        "Lnuc" => MesaCellValue::Float(
            ctx.powers.power_nuc_burn - ctx.powers.power_photo,
        ),
        "log_Lnuc" => MesaCellValue::Float(safe_log10(
            ctx.powers.power_nuc_burn - ctx.powers.power_photo,
        )),
        "log_Lnuc_ergs_s" => MesaCellValue::Float(safe_log10(
            (ctx.powers.power_nuc_burn - ctx.powers.power_photo) * L_SUN,
        )),
        "log_Lnuc_sub_log_L" => MesaCellValue::Float(
            safe_log10(ctx.powers.power_nuc_burn - ctx.powers.power_photo)
                - safe_log10(l_surf_lsun),
        ),

        "Lsurf_m" => MesaCellValue::Float(
            model.m.first().copied().unwrap_or(0.0) / M_SUN,
        ),
        "luminosity" => MesaCellValue::Float(l_surf_lsun),
        "log_L" => MesaCellValue::Float(safe_log10(l_surf_lsun)),
        "luminosity_ergs_s" => MesaCellValue::Float(l_surf_lsun * L_SUN),
        "log_L_ergs_s" => MesaCellValue::Float(safe_log10(l_surf_lsun * L_SUN)),
        "log_Teff" => MesaCellValue::Float(safe_log10(model.teff)),
        "Teff" | "effective_T" => MesaCellValue::Float(model.teff),
        "radius_cm" => MesaCellValue::Float(r_surf_cm),
        "log_R_cm" => MesaCellValue::Float(safe_log10(r_surf_cm)),
        "radius" => MesaCellValue::Float(r_surf_rsun),
        "log_R" => MesaCellValue::Float(safe_log10(r_surf_rsun)),
        "gravity" => MesaCellValue::Float(g_surf),
        "log_g" => MesaCellValue::Float(safe_log10(g_surf)),

        "photosphere_cell_log_density" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(
                model.lnd.get(k).copied().unwrap_or(0.0) / LN10,
            )
        }
        "photosphere_cell_density" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(model.rho.get(k).copied().unwrap_or(0.0))
        }
        "photosphere_cell_log_opacity" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(safe_log10(
                model.opacity.get(k).copied().unwrap_or(0.0),
            ))
        }
        "photosphere_cell_opacity" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(model.opacity.get(k).copied().unwrap_or(0.0))
        }
        "photosphere_cell_log_free_e" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(
                model.lnfree_e.get(k).copied().unwrap_or(0.0) / LN10,
            )
        }
        "photosphere_cell_free_e" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(spyres_math::exp(
                model.lnfree_e.get(k).copied().unwrap_or(0.0),
            ))
        }
        "photosphere_cell_log_T" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(
                model.ln_t.get(k).copied().unwrap_or(0.0) / LN10,
            )
        }
        "photosphere_cell_T" => {
            let k = ctx
                .phot
                .cell_k_1based
                .saturating_sub(1)
                .min(nz.saturating_sub(1));
            MesaCellValue::Float(model.t.get(k).copied().unwrap_or(0.0))
        }
        "photosphere_T" => MesaCellValue::Float(ctx.phot.t_phot),
        "photosphere_black_body_T" => {
            MesaCellValue::Float(ctx.phot.black_body_t)
        }
        "photosphere_logg" => MesaCellValue::Float(ctx.phot.logg),
        "photosphere_m" => MesaCellValue::Float(ctx.phot.m_msun),
        "photosphere_xm" => MesaCellValue::Float(star_mass - ctx.phot.m_msun),
        "photosphere_L" => MesaCellValue::Float(ctx.phot.l_lsun),
        "photosphere_r" => MesaCellValue::Float(ctx.phot.r_rsun),
        "photosphere_log_L" => {
            MesaCellValue::Float(safe_log10(ctx.phot.l_lsun))
        }
        "photosphere_log_r" => {
            MesaCellValue::Float(safe_log10(ctx.phot.r_rsun))
        }
        "photosphere_csound" => MesaCellValue::Float(ctx.phot.csound),
        "photosphere_opacity" => MesaCellValue::Float(ctx.phot.opacity),
        // `evaluate_star_history_cells_with_ctx` returns the `#467` error
        // first when `column_density` is unset; every other caller gets the
        // same error here instead of a made-up value (#1606).
        "photosphere_column_density" => {
            MesaCellValue::Float(phot_column_density(ctx, name)?)
        }
        "photosphere_log_column_density" => {
            MesaCellValue::Float(safe_log10(phot_column_density(ctx, name)?))
        }
        "one_div_yphot" => {
            MesaCellValue::Float(1.0 / phot_column_density(ctx, name)?)
        }
        "log_one_div_yphot" => MesaCellValue::Float(safe_log10(
            1.0 / phot_column_density(ctx, name)?,
        )),
        "photosphere_v_km_s" | "v_phot_km_s" => {
            // `s% photosphere_v / 1d5` (`star/private/history.f90:1740`).
            MesaCellValue::Float(ctx.phot.v_cm_s / 1.0e5)
        }
        "photosphere_v_div_cs" => {
            MesaCellValue::Float(ctx.phot.v_cm_s / ctx.phot.csound)
        }

        "min_opacity" => MesaCellValue::Float(if nz > 0 {
            model.opacity[..nz]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
        } else {
            0.0
        }),
        "log_min_opacity" => MesaCellValue::Float(if nz > 0 {
            safe_log10(
                model.opacity[..nz]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min),
            )
        } else {
            -99.0
        }),
        "log_cntr_dr_cm" => MesaCellValue::Float(if nz > 0 {
            safe_log10(model.r[nz - 1] - model.r_center)
        } else {
            -99.0
        }),
        "log_cntr_T" | "log_center_T" => {
            MesaCellValue::Float(center_value(model, &model.ln_t)? / LN10)
        }
        "log_cntr_Rho" | "log_center_Rho" => {
            MesaCellValue::Float(center_value(model, &model.lnd)? / LN10)
        }
        "log_cntr_P" | "log_center_P" => {
            MesaCellValue::Float(center_value(model, &model.ln_peos)? / LN10)
        }
        "center_T" => MesaCellValue::Float(spyres_math::exp10(
            center_value(model, &model.ln_t)? / LN10,
        )),
        "center_Rho" => MesaCellValue::Float(spyres_math::exp10(
            center_value(model, &model.lnd)? / LN10,
        )),
        "center_P" => MesaCellValue::Float(spyres_math::exp10(
            center_value(model, &model.ln_peos)? / LN10,
        )),

        "total_entropy" => MesaCellValue::Float(
            (0..nz)
                .map(|k| model.dm[k] * eval_cell_entropy_kerg(model, k))
                .sum(),
        ),
        "log_mesh_adjust_IE_conservation" => MesaCellValue::Float(safe_log10(
            model.aux.mesh_adjust_ie_conservation,
        )),
        "log_mesh_adjust_PE_conservation" => MesaCellValue::Float(safe_log10(
            model.aux.mesh_adjust_pe_conservation,
        )),
        "log_mesh_adjust_KE_conservation" => MesaCellValue::Float(safe_log10(
            model.aux.mesh_adjust_ke_conservation,
        )),
        "total_IE_div_IE_plus_KE" | "tot_IE_div_IE_plus_KE" => {
            MesaCellValue::Float(
                ctx.energies_erg.0 / (ctx.energies_erg.0 + ctx.energies_erg.2),
            )
        }
        "total_internal_energy_after_adjust_mass" => {
            MesaCellValue::Float(sh.total_internal_energy_after_adjust_mass)
        }
        "total_gravitational_energy_after_adjust_mass" => MesaCellValue::Float(
            sh.total_gravitational_energy_after_adjust_mass,
        ),
        "total_radial_kinetic_energy_after_adjust_mass" => {
            MesaCellValue::Float(
                sh.total_radial_kinetic_energy_after_adjust_mass,
            )
        }
        "total_rotational_kinetic_energy_after_adjust_mass" => {
            MesaCellValue::Float(
                sh.total_rotational_kinetic_energy_after_adjust_mass,
            )
        }
        "total_turbulent_energy_after_adjust_mass" => {
            MesaCellValue::Float(sh.total_turbulent_energy_after_adjust_mass)
        }
        "total_energy_after_adjust_mass" => {
            MesaCellValue::Float(sh.total_energy_after_adjust_mass)
        }
        "total_internal_energy" | "tot_IE" => {
            MesaCellValue::Float(ctx.energies_erg.0)
        }
        "total_gravitational_energy" | "tot_PE" => {
            MesaCellValue::Float(ctx.energies_erg.1)
        }
        "total_radial_kinetic_energy" | "tot_KE" => {
            MesaCellValue::Float(ctx.energies_erg.2)
        }
        "total_rotational_kinetic_energy" => {
            MesaCellValue::Float(ctx.energies_erg.3)
        }
        "total_turbulent_energy" | "tot_Et" => {
            MesaCellValue::Float(ctx.energies_erg.4)
        }
        "total_energy" | "tot_E" => MesaCellValue::Float(e_end),
        "total_energy_foe" => MesaCellValue::Float(e_end * 1.0e-51),
        "log_total_internal_energy" | "log_tot_IE" => {
            MesaCellValue::Float(safe_log10(ctx.energies_erg.0))
        }
        "log_total_gravitational_energy" | "log_tot_PE" => {
            MesaCellValue::Float(safe_log10(ctx.energies_erg.1.abs()))
        }
        "log_total_radial_kinetic_energy" | "log_tot_KE" => {
            MesaCellValue::Float(safe_log10(ctx.energies_erg.2))
        }
        "log_total_rotational_kinetic_energy" => {
            MesaCellValue::Float(safe_log10(ctx.energies_erg.3))
        }
        "log_total_turbulent_energy" | "log_tot_Et" => {
            MesaCellValue::Float(safe_log10(ctx.energies_erg.4))
        }
        "log_total_energy" | "log_tot_E" => {
            MesaCellValue::Float(safe_log10(e_end.abs()))
        }

        "total_eps_grav" => MesaCellValue::Float(sh.total_eps_grav),
        "work_outward_at_surface" => {
            MesaCellValue::Float(sh.work_outward_at_surface)
        }
        "work_inward_at_center" => {
            MesaCellValue::Float(sh.work_inward_at_center)
        }
        "total_nuclear_heating" => {
            MesaCellValue::Float(sh.total_nuclear_heating)
        }
        "total_non_nuc_neu_cooling" => {
            MesaCellValue::Float(sh.total_non_nuc_neu_cooling)
        }
        "total_irradiation_heating" => {
            MesaCellValue::Float(sh.total_irradiation_heating)
        }
        "total_WD_sedimentation_heating" => {
            MesaCellValue::Float(if model.controls.do_element_diffusion {
                sh.total_wd_sedimentation_heating
            } else {
                0.0
            })
        }
        "total_extra_heating" => MesaCellValue::Float(sh.total_extra_heating),
        "total_energy_sources_and_sinks" => {
            MesaCellValue::Float(sh.total_energy_sources_and_sinks)
        }
        "tot_E_equ_err" => MesaCellValue::Float(sh.tot_e_equ_err),

        "error_in_energy_conservation" | "tot_E_err" => {
            MesaCellValue::Float(sh.error_in_energy_conservation)
        }
        "rel_error_in_energy_conservation" | "rel_E_err" => {
            MesaCellValue::Float(if e_end == 0.0 {
                0.0
            } else {
                sh.error_in_energy_conservation / e_end.abs()
            })
        }
        "abs_rel_E_err" => MesaCellValue::Float(if e_end == 0.0 {
            0.0
        } else {
            (sh.error_in_energy_conservation / e_end).abs()
        }),
        "log_rel_error_in_energy_conservation" | "log_rel_E_err" => {
            MesaCellValue::Float(if e_end == 0.0 {
                0.0
            } else {
                safe_log10((sh.error_in_energy_conservation / e_end).abs())
            })
        }
        "cumulative_energy_error" => {
            MesaCellValue::Float(model.aux.cumulative_energy_error)
        }
        "rel_cumulative_energy_error" => {
            MesaCellValue::Float(if e_end == 0.0 {
                0.0
            } else {
                model.aux.cumulative_energy_error / e_end.abs()
            })
        }
        "log_rel_cumulative_energy_error" | "log_rel_run_E_err" => {
            MesaCellValue::Float(if e_end == 0.0 {
                0.0
            } else {
                safe_log10((model.aux.cumulative_energy_error / e_end).abs())
            })
        }
        "rel_run_E_err" => MesaCellValue::Float(if e_end == 0.0 {
            0.0
        } else {
            model.aux.cumulative_energy_error / e_end
        }),

        "avg_abs_v_div_cs" => MesaCellValue::Float(if has_vel && nz > 0 {
            (0..nz)
                .map(|k| vel_slice[k].abs() / model.csound[k])
                .sum::<f64>()
                / (nz as f64)
        } else {
            0.0
        }),
        "log_avg_abs_v_div_cs" => MesaCellValue::Float(if has_vel && nz > 0 {
            safe_log10(
                (0..nz)
                    .map(|k| vel_slice[k].abs() / model.csound[k])
                    .sum::<f64>()
                    / (nz as f64),
            )
        } else {
            0.0
        }),
        "max_abs_v_div_cs" => MesaCellValue::Float(if has_vel && nz > 0 {
            (0..nz)
                .map(|k| vel_slice[k].abs() / model.csound[k])
                .fold(f64::NEG_INFINITY, f_max_mesa)
        } else {
            0.0
        }),
        "log_max_abs_v_div_cs" => MesaCellValue::Float(if has_vel && nz > 0 {
            safe_log10(
                (0..nz)
                    .map(|k| vel_slice[k].abs() / model.csound[k])
                    .fold(f64::NEG_INFINITY, f_max_mesa),
            )
        } else {
            0.0
        }),
        "avg_abs_v" => MesaCellValue::Float(if has_vel && nz > 0 {
            vel_slice[..nz].iter().map(|v| v.abs()).sum::<f64>() / (nz as f64)
        } else {
            0.0
        }),
        "log_avg_abs_v" => MesaCellValue::Float(if has_vel && nz > 0 {
            safe_log10(
                vel_slice[..nz].iter().map(|v| v.abs()).sum::<f64>()
                    / (nz as f64),
            )
        } else {
            0.0
        }),
        "max_abs_v" => MesaCellValue::Float(if has_vel && nz > 0 {
            vel_slice[..nz]
                .iter()
                .map(|v| v.abs())
                .fold(f64::NEG_INFINITY, f_max_mesa)
        } else {
            0.0
        }),
        "log_max_abs_v" => MesaCellValue::Float(if has_vel && nz > 0 {
            safe_log10(
                vel_slice[..nz]
                    .iter()
                    .map(|v| v.abs())
                    .fold(f64::NEG_INFINITY, f_max_mesa),
            )
        } else {
            0.0
        }),

        "u_surf_km_s" => {
            MesaCellValue::Float(if model.controls.u_flag && nz > 0 {
                model.aux.u_face_ad[0].val * 1.0e-5
            } else {
                0.0
            })
        }
        "u_surf" => MesaCellValue::Float(if model.controls.u_flag && nz > 0 {
            model.aux.u_face_ad[0].val
        } else {
            0.0
        }),
        "u_div_csound_max" => {
            MesaCellValue::Float(if model.controls.u_flag && nz > 0 {
                (0..nz)
                    .map(|k| model.u[k].abs() / model.csound[k])
                    .fold(f64::NEG_INFINITY, f_max_mesa)
            } else {
                0.0
            })
        }
        "u_div_csound_surf" => {
            MesaCellValue::Float(if model.controls.u_flag && nz > 0 {
                model.aux.u_face_ad[0].val / csound_face0
            } else {
                0.0
            })
        }
        "surf_escape_v" => MesaCellValue::Float(if nz > 0 {
            (2.0 * model.cgrav[0] * model.m[0] / r_surf_cm).sqrt()
        } else {
            0.0
        }),
        "v_surf_div_escape_v" | "v_div_vesc" => {
            let vesc = if nz > 0 {
                (2.0 * model.cgrav[0] * model.m[0] / r_surf_cm).sqrt()
            } else {
                0.0
            };
            MesaCellValue::Float(if vesc > 0.0 { v_surf / vesc } else { 0.0 })
        }
        "v_surf_km_s" => MesaCellValue::Float(v_surf * 1.0e-5),
        "v_surf" => MesaCellValue::Float(v_surf),
        // Deferred upstream bug (#265): `star/private/history.f90:1956-1957`
        // computes `v_surf / (R_phot_Rsun / kh_timescale_yr)` in mixed units
        // (`cm/s * yr / Rsun`); reproduced verbatim until #169 decides.
        "v_surf_div_v_kh" => MesaCellValue::Float(
            v_surf / (ctx.phot.r_rsun / ctx.kh_timescale_yr),
        ),
        "v_div_csound_max" => MesaCellValue::Float(if has_vel && nz > 0 {
            (0..nz)
                .map(|k| vel_slice[k].abs() / csound_face_at(model, k))
                .fold(f64::NEG_INFINITY, f_max_mesa)
        } else {
            0.0
        }),
        "v_div_csound_surf" => MesaCellValue::Float(if nz == 0 {
            return Err(StarError::InvalidInput(String::from(
                "v_div_csound_surf: model.nz == 0",
            )));
        } else {
            v_surf / csound_surf
        }),
        "v_div_cs" => {
            MesaCellValue::Float(if nz > 0 && model.csound[0] > 0.0 {
                v_surf / model.csound[0]
            } else {
                0.0
            })
        }

        // `h_log_Ledd` (`star/private/history.f90:2398-2404`).
        "log_Ledd" => {
            let ledd = eval_ledd_erg_s(model);
            MesaCellValue::Float(if ledd <= 0.0 {
                0.0
            } else {
                safe_log10(ledd / L_SUN)
            })
        }
        // `h_log_L_div_Ledd` (`star/private/history.f90:1975-1981`).
        "log_L_div_Ledd" => {
            let ledd = eval_ledd_erg_s(model);
            MesaCellValue::Float(if ledd == 0.0 {
                0.0
            } else {
                safe_log10(l_surf_lsun * L_SUN / ledd)
            })
        }
        // `h_lum_div_Ledd` (`star/private/history.f90:1983-1989`).
        "lum_div_Ledd" => {
            let ledd = eval_ledd_erg_s(model);
            MesaCellValue::Float(if ledd == 0.0 {
                0.0
            } else {
                l_surf_lsun * L_SUN / ledd
            })
        }
        "remnant_M" => MesaCellValue::Float(get_remnant_mass(model) / M_SUN),
        "ejecta_M" => MesaCellValue::Float(get_ejecta_mass(model) / M_SUN),
        "max_L_rad_div_Ledd" => {
            let mut v = 0.0_f64;
            for k in 0..nz {
                let tmp = get_lrad_div_ledd(model, k)?;
                if tmp > v {
                    v = tmp;
                }
            }
            MesaCellValue::Float(v)
        }
        "max_L_rad_div_Ledd_div_phi_Joss" => {
            if model.eos_d_dlnt.len() < nz {
                return Err(StarError::InvalidInput(format!(
                    "max_L_rad_div_Ledd_div_phi_Joss: eos_d_dlnt length {} < nz ({nz}) (star/private/history.f90:2004-2009)",
                    model.eos_d_dlnt.len(),
                )));
            }
            let mut v = 0.0_f64;
            for k in 0..nz {
                let tmp = get_lrad_div_ledd(model, k)?;
                let phi_joss = 1.0
                    / (1.0
                        + (model.pgas[k] / (4.0 * model.prad[k]))
                            * model.eos_d_dlnt[k][I_LN_PGAS]);
                if tmp / phi_joss > v {
                    v = tmp / phi_joss;
                }
            }
            MesaCellValue::Float(v)
        }

        "i_rot_total" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                (0..nz).map(|k| model.dm_bar[k] * model.aux.i_rot[k]).sum()
            } else {
                0.0
            })
        }
        "surf_avg_j_rot" => MesaCellValue::Float(ctx.surf_rot.j_rot),
        "surf_avg_omega" => MesaCellValue::Float(ctx.surf_rot.omega),
        "surf_avg_omega_crit" => MesaCellValue::Float(ctx.surf_rot.omega_crit),
        "surf_avg_omega_div_omega_crit" => {
            MesaCellValue::Float(ctx.surf_rot.w_div_w_crit)
        }
        "surf_avg_v_rot" => {
            MesaCellValue::Float(ctx.surf_rot.v_rot_cm_s * 1.0e-5)
        }
        "surf_avg_v_crit" => {
            MesaCellValue::Float(ctx.surf_rot.v_crit_cm_s * 1.0e-5)
        }
        "surf_avg_v_div_v_crit" => {
            MesaCellValue::Float(ctx.surf_rot.v_div_v_crit)
        }
        "surf_avg_Lrad_div_Ledd" => {
            MesaCellValue::Float(ctx.surf_rot.lrad_div_ledd)
        }
        "surf_avg_opacity" => MesaCellValue::Float(ctx.surf_rot.opacity),
        "surf_avg_logT" => MesaCellValue::Float(ctx.surf_rot.log_t),
        "surf_avg_logRho" => MesaCellValue::Float(ctx.surf_rot.log_rho),
        "rotational_mdot_boost" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                sh.rotational_mdot_boost_old
            } else {
                0.0
            })
        }
        "log_rotational_mdot_boost" => {
            MesaCellValue::Float(safe_log10(if model.controls.rotation_flag {
                sh.rotational_mdot_boost_old
            } else {
                0.0
            }))
        }
        "kh_mdot_limit" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                model.controls.mix_wind.rotational_mdot_kh_fac * star_mass
                    / ctx.kh_timescale_yr
            } else {
                0.0
            })
        }
        "surf_r_equatorial_div_r_polar" => {
            MesaCellValue::Float(if model.controls.rotation_flag && nz > 0 {
                let (re, rp) = equatorial_and_polar_r_cm(model, 0);
                re / rp
            } else {
                1.0
            })
        }
        "surf_r_equatorial_div_r" => {
            MesaCellValue::Float(if model.controls.rotation_flag && nz > 0 {
                let (re, _) = equatorial_and_polar_r_cm(model, 0);
                re / r_surf_cm
            } else {
                1.0
            })
        }
        "surf_r_polar_div_r" => {
            MesaCellValue::Float(if model.controls.rotation_flag && nz > 0 {
                let (_, rp) = equatorial_and_polar_r_cm(model, 0);
                rp / r_surf_cm
            } else {
                1.0
            })
        }
        // `star/private/history.f90:2043-2045` (km/s).
        "v_wind_Km_per_s" => {
            let denom = FOUR_PI * ctx.phot.r_rsun * R_SUN * model.tau_base;
            MesaCellValue::Float(if nz > 0 && denom > 0.0 {
                1.0e-5 * model.opacity[0] * f_max_mesa(0.0, -model.mstar_dot)
                    / denom
            } else {
                0.0
            })
        }
        // `star/private/history.f90:2901-2928` (pole `i = 0`, equator `pi / 2`).
        "grav_dark_L_polar"
        | "grav_dark_Teff_polar"
        | "grav_dark_L_equatorial"
        | "grav_dark_Teff_equatorial" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                let w_div_w_kep = eval_surface_w_div_w_kep(model);
                match name {
                    "grav_dark_L_polar" => {
                        gravity_darkening_l_coeff(w_div_w_kep, 0.0)
                            * l_surf_lsun
                    }
                    "grav_dark_Teff_polar" => {
                        gravity_darkening_teff_coeff(w_div_w_kep, 0.0)
                            * model.teff
                    }
                    "grav_dark_L_equatorial" => {
                        gravity_darkening_l_coeff(w_div_w_kep, 0.5 * PI)
                            * l_surf_lsun
                    }
                    _ => {
                        gravity_darkening_teff_coeff(w_div_w_kep, 0.5 * PI)
                            * model.teff
                    }
                }
            } else {
                0.0
            })
        }

        "min_Pgas_div_P" => MesaCellValue::Float(if nz > 0 {
            (0..nz)
                .map(|k| model.pgas[k] / model.peos[k])
                .fold(f64::INFINITY, f_min_mesa)
        } else {
            1.0
        }),
        // `case(h_center_degeneracy): val = s% center_degeneracy`
        // (`star/private/history.f90:2061`, set by `report.f90:177`).
        "center_degeneracy" => {
            let eta = model.aux.center_degeneracy.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "history column `center_degeneracy`: unset; no do_report \
                     has populated s% center_degeneracy \
                     (star/private/report.f90:177, history.f90:2061)",
                ))
            })?;
            MesaCellValue::Float(eta)
        }
        "center_eps_nuc" => {
            MesaCellValue::Float(center_value(model, &model.eps_nuc)?)
        }
        "log_center_eps_nuc" => MesaCellValue::Float(safe_log10(center_value(
            model,
            &model.eps_nuc,
        )?)),
        "d_center_eps_nuc_dlnT" => {
            MesaCellValue::Float(center_value(model, &model.d_epsnuc_dlnt)?)
        }
        "d_center_eps_nuc_dlnd" => {
            MesaCellValue::Float(center_value(model, &model.d_epsnuc_dlnd)?)
        }
        "center_eps_grav" => MesaCellValue::Float(center_value_by(
            model,
            model.eps_grav_ad.len(),
            |k| model.eps_grav_ad[k].val,
        )?),
        "center_non_nuc_neu" => {
            MesaCellValue::Float(center_value(model, &model.non_nuc_neu)?)
        }
        "center_gamma" => {
            MesaCellValue::Float(center_value(model, &model.gam)?)
        }
        "center_zbar" => {
            MesaCellValue::Float(center_value(model, &model.zbar)?)
        }
        "center_abar" => {
            MesaCellValue::Float(center_value(model, &model.abar)?)
        }
        "center_mu" => MesaCellValue::Float(center_value(model, &model.mu)?),
        "center_ye" => MesaCellValue::Float(center_value(model, &model.ye)?),
        "center_entropy" => MesaCellValue::Float(ctx.center_entropy(model)?),
        "max_entropy" => MesaCellValue::Float(if nz > 0 {
            spyres_math::exp(
                model.ln_s[..nz]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max),
            ) * spyres_const::AMU
                / spyres_const::KERG
        } else {
            0.0
        }),
        "center_omega" => {
            MesaCellValue::Float(if model.controls.rotation_flag {
                center_value(model, &model.omega)?
            } else {
                0.0
            })
        }
        "center_omega_div_omega_crit" => {
            MesaCellValue::Float(eval_center_omega_div_omega_crit(model)?)
        }

        "compactness" | "compactness_parameter" => {
            let target_m = 2.5 * M_SUN;
            if nz >= 2 && model.m[0] > target_m {
                let mut k0 = 0_usize;
                for k in (0..(nz - 1)).rev() {
                    k0 = k;
                    if model.m[k] > target_m {
                        break;
                    }
                }
                let r = model.r[k0 + 1]
                    + (model.r[k0] - model.r[k0 + 1])
                        * (target_m - model.m[k0 + 1])
                        / model.dm[k0];
                MesaCellValue::Float(2.5 / (r / 1.0e8))
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "m4" => {
            if nz >= 2 && eval_cell_entropy_kerg(model, 0) > 4.0 {
                let mut k0 = 0_usize;
                for k in (0..(nz - 1)).rev() {
                    k0 = k;
                    if eval_cell_entropy_kerg(model, k) > 4.0 {
                        break;
                    }
                }
                MesaCellValue::Float(model.m[k0] / M_SUN)
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "mu4" => {
            let deltam = 0.3 * M_SUN;
            if nz >= 2 && eval_cell_entropy_kerg(model, 0) > 4.0 {
                let mut k0 = 0_usize;
                for k in (0..(nz - 1)).rev() {
                    k0 = k;
                    if eval_cell_entropy_kerg(model, k) > 4.0 {
                        break;
                    }
                }
                let mut k2 = 0_usize;
                for k in (0..(nz - 1)).rev() {
                    k2 = k;
                    if model.m[k] > model.m[k0] + deltam {
                        break;
                    }
                }
                let dr = (model.r[k2] - model.r[k0]) / 1.0e8;
                MesaCellValue::Float(if dr == 0.0 { 0.0 } else { 0.3 / dr })
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        "max_infall_speed" => MesaCellValue::Float(if has_vel && nz > 0 {
            -vel_slice[..nz]
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                * 1.0e-5
        } else {
            0.0
        }),

        "h_rich_layer_mass" | "envelope_mass" => {
            MesaCellValue::Float(star_mass - ctx.cores.he_core_mass)
        }
        "he_rich_layer_mass" => MesaCellValue::Float(f_max_mesa(
            0.0,
            ctx.cores.he_core_mass - ctx.cores.co_core_mass,
        )),
        "co_rich_layer_mass" => MesaCellValue::Float(f_max_mesa(
            0.0,
            ctx.cores.co_core_mass - ctx.cores.he_core_mass,
        )),
        "envelope_fraction_left" => MesaCellValue::Float(
            if model.controls.initial_mass > ctx.cores.he_core_mass {
                (star_mass - ctx.cores.he_core_mass)
                    / (model.controls.initial_mass - ctx.cores.he_core_mass)
            } else {
                1.0
            },
        ),
        "he_core_mass" | "He_core" => {
            MesaCellValue::Float(ctx.cores.he_core_mass)
        }
        "co_core_mass" | "CO_core" => {
            MesaCellValue::Float(ctx.cores.co_core_mass)
        }
        "one_core_mass" => MesaCellValue::Float(ctx.cores.one_core_mass),
        "fe_core_mass" | "Fe_core" => {
            MesaCellValue::Float(ctx.cores.fe_core_mass)
        }
        "neutron_rich_core_mass" => {
            MesaCellValue::Float(ctx.cores.neutron_rich_core_mass)
        }
        "he_core_radius"
        | "he_core_lgT"
        | "he_core_lgRho"
        | "he_core_L"
        | "he_core_v"
        | "he_core_omega"
        | "he_core_omega_div_omega_crit"
        | "he_core_k"
        | "co_core_radius"
        | "co_core_lgT"
        | "co_core_lgRho"
        | "co_core_L"
        | "co_core_v"
        | "co_core_omega"
        | "co_core_omega_div_omega_crit"
        | "co_core_k"
        | "one_core_radius"
        | "one_core_lgT"
        | "one_core_lgRho"
        | "one_core_L"
        | "one_core_v"
        | "one_core_omega"
        | "one_core_omega_div_omega_crit"
        | "one_core_k"
        | "fe_core_radius"
        | "fe_core_lgT"
        | "fe_core_lgRho"
        | "fe_core_L"
        | "fe_core_v"
        | "fe_core_omega"
        | "fe_core_omega_div_omega_crit"
        | "neutron_rich_core_radius"
        | "neutron_rich_core_lgT"
        | "neutron_rich_core_lgRho"
        | "neutron_rich_core_L"
        | "neutron_rich_core_v"
        | "neutron_rich_core_omega"
        | "neutron_rich_core_omega_div_omega_crit"
        | "neutron_rich_core_k" => {
            let (bdy, suffix) =
                if let Some(s) = name.strip_prefix("neutron_rich_core_") {
                    (&ctx.cores.neutron_rich_bdy, s)
                } else if let Some(s) = name.strip_prefix("he_core_") {
                    (&ctx.cores.he_bdy, s)
                } else if let Some(s) = name.strip_prefix("co_core_") {
                    (&ctx.cores.co_bdy, s)
                } else if let Some(s) = name.strip_prefix("one_core_") {
                    (&ctx.cores.one_bdy, s)
                } else {
                    (
                        &ctx.cores.fe_bdy,
                        name.strip_prefix("fe_core_").unwrap_or("k"),
                    )
                };
            eval_core_bdy_prop(bdy, suffix)
        }

        "dynamic_timescale" => MesaCellValue::Float(ctx.dynamic_timescale_s),
        "kh_timescale" => MesaCellValue::Float(ctx.kh_timescale_yr),
        "nuc_timescale" => MesaCellValue::Float(ctx.nuc_timescale_yr),
        "eps_grav_integral" => MesaCellValue::Float(
            (0..nz)
                .map(|k| model.dm[k] * model.eps_grav_ad[k].val)
                .sum::<f64>()
                / L_SUN,
        ),
        "log_abs_Lgrav" => MesaCellValue::Float(safe_log10(
            ((0..nz)
                .map(|k| model.dm[k] * model.eps_grav_ad[k].val)
                .sum::<f64>()
                / L_SUN)
                .abs(),
        )),
        "extra_L" => MesaCellValue::Float(
            (0..nz)
                .map(|k| model.dm[k] * model.aux.extra_heat[k])
                .sum::<f64>()
                / L_SUN,
        ),
        "log_extra_L" => MesaCellValue::Float(safe_log10(
            (0..nz)
                .map(|k| model.dm[k] * model.aux.extra_heat[k])
                .sum::<f64>()
                / L_SUN,
        )),
        "mass_loc_of_max_eps_nuc" => {
            if nz == 0 {
                MesaCellValue::Float(0.0)
            } else {
                let k = (0..nz)
                    .max_by(|&a, &b| {
                        model.eps_nuc[a].total_cmp(&model.eps_nuc[b])
                    })
                    .unwrap_or(0);
                MesaCellValue::Float((model.m[k] - 0.5 * model.dm[k]) / M_SUN)
            }
        }
        "mass_ext_to_max_eps_nuc" => {
            if nz == 0 {
                MesaCellValue::Float(0.0)
            } else {
                let k = (0..nz)
                    .max_by(|&a, &b| {
                        model.eps_nuc[a].total_cmp(&model.eps_nuc[b])
                    })
                    .unwrap_or(0);
                MesaCellValue::Float(
                    (1.0 - model.q[k] + 0.5 * model.dq[k]) * model.xmstar
                        / M_SUN,
                )
            }
        }
        "total_ni_co_56" => {
            let co = resolve_iso_slot(model, "co56").ok().and_then(|(_, s)| s);
            let ni = resolve_iso_slot(model, "ni56").ok().and_then(|(_, s)| s);
            if let (Some(jc), Some(jn)) = (co, ni) {
                let tot: f64 = (0..nz)
                    .map(|k| {
                        model.dm[k]
                            * (model.cell_xa(k)[jc] + model.cell_xa(k)[jn])
                    })
                    .sum();
                MesaCellValue::Float(tot / M_SUN)
            } else {
                MesaCellValue::Float(0.0)
            }
        }

        "log_surf_cell_opacity" => MesaCellValue::Float(safe_log10(
            model.opacity.first().copied().unwrap_or(0.0),
        )),
        "log_surf_cell_density" | "lg_Dsurf" => MesaCellValue::Float(
            model.lnd.first().copied().unwrap_or(0.0) / LN10,
        ),
        "surface_cell_temperature" => {
            MesaCellValue::Float(model.t.first().copied().unwrap_or(0.0))
        }
        "log_surf_cell_temperature" => MesaCellValue::Float(
            model.ln_t.first().copied().unwrap_or(0.0) / LN10,
        ),
        "surface_cell_entropy" => {
            if nz == 0 {
                return Err(StarError::InvalidInput(String::from(
                    "surface_cell_entropy requires nz > 0 \
                     (star/private/history.f90:2384-2385)",
                )));
            }
            // Bit-identical to `s% entropy(1)` (`report.f90:278`) after
            // `do_report_entropy`, and safe on pre-report callers.
            MesaCellValue::Float(eval_cell_entropy_kerg(model, 0))
        }
        "log_surf_cell_P" | "log_surf_cell_pressure" => MesaCellValue::Float(
            model.ln_peos.first().copied().unwrap_or(0.0) / LN10,
        ),
        "log_surf_cell_z" => {
            if nz == 0 {
                MesaCellValue::Float(-99.0)
            } else {
                let mut h_he = 0.0;
                for iso in ["h1", "h2", "he3", "he4"] {
                    if let Ok((_, Some(j))) = resolve_iso_slot(model, iso) {
                        h_he += model.cell_xa(0)[j];
                    }
                }
                MesaCellValue::Float(safe_log10(1.0 - h_he))
            }
        }

        "diffusion_time_H_He_bdy" => {
            MesaCellValue::Float(if let Some(k) = ctx.cores.he_core_k {
                (model.tau[k] - model.controls.tau_factor * model.tau_base)
                    * model.r[k]
                    / CLIGHT
            } else {
                0.0
            })
        }
        "temperature_H_He_bdy" => {
            MesaCellValue::Float(if let Some(k) = ctx.cores.he_core_k {
                model.t[k]
            } else {
                0.0
            })
        }

        "min_dr_div_cs_k" => MesaCellValue::Int(eval_min_dr_div_cs(model).1),
        "min_dr_div_cs" => MesaCellValue::Float(eval_min_dr_div_cs(model).0),
        "log_min_dr_div_cs" => {
            MesaCellValue::Float(safe_log10(eval_min_dr_div_cs(model).0))
        }
        "min_dr_div_cs_yr" => {
            MesaCellValue::Float(eval_min_dr_div_cs(model).0 / SECYER)
        }
        "log_min_dr_div_cs_yr" => MesaCellValue::Float(safe_log10(
            eval_min_dr_div_cs(model).0 / SECYER,
        )),
        "dt_div_min_dr_div_cs" => {
            let (mdr, mk) = eval_min_dr_div_cs(model);
            MesaCellValue::Float(if mk <= 0 { 1.0e99 } else { model.dt / mdr })
        }
        "log_dt_div_min_dr_div_cs" => {
            let (mdr, mk) = eval_min_dr_div_cs(model);
            MesaCellValue::Float(if mk <= 0 {
                1.0e99
            } else {
                safe_log10(model.dt / mdr)
            })
        }
        "dt_cell_collapse" => {
            MesaCellValue::Float(eval_min_cell_collapse_time(model))
        }
        "dt_div_dt_cell_collapse" => {
            MesaCellValue::Float(model.dt / eval_min_cell_collapse_time(model))
        }

        "cz_bot_mass" => eval_largest_cz_prop(model, ctx, false, "bot_mass"),
        "cz_bot_radius" => {
            eval_largest_cz_prop(model, ctx, false, "bot_radius")
        }
        "cz_log_xmass" => eval_largest_cz_prop(model, ctx, false, "log_xmass"),
        "cz_log_xmsun" => eval_largest_cz_prop(model, ctx, false, "log_xmsun"),
        "cz_xm" => eval_largest_cz_prop(model, ctx, false, "xm"),
        "cz_logT" => eval_largest_cz_prop(model, ctx, false, "logT"),
        "cz_logRho" => eval_largest_cz_prop(model, ctx, false, "logRho"),
        "cz_logP" => eval_largest_cz_prop(model, ctx, false, "logP"),
        "cz_log_column_depth" => {
            eval_largest_cz_prop(model, ctx, false, "log_column_depth")
        }
        "cz_log_radial_depth" => {
            eval_largest_cz_prop(model, ctx, false, "log_radial_depth")
        }
        "cz_luminosity" => {
            eval_largest_cz_prop(model, ctx, false, "luminosity")
        }
        "cz_log_tau" => eval_largest_cz_prop(model, ctx, false, "log_tau"),
        "cz_opacity" => eval_largest_cz_prop(model, ctx, false, "opacity"),
        "cz_log_eps_nuc" => {
            eval_largest_cz_prop(model, ctx, false, "log_eps_nuc")
        }
        "cz_t_heat" => eval_largest_cz_prop(model, ctx, false, "t_heat"),
        "cz_eta" => eval_largest_cz_prop(model, ctx, false, "eta"),
        "cz_csound" => eval_largest_cz_prop(model, ctx, false, "csound"),
        "cz_scale_height" => {
            eval_largest_cz_prop(model, ctx, false, "scale_height")
        }
        "cz_grav" => eval_largest_cz_prop(model, ctx, false, "grav"),
        "cz_omega" => eval_largest_cz_prop(model, ctx, false, "omega"),
        "cz_omega_div_omega_crit" => {
            eval_largest_cz_prop(model, ctx, false, "omega_div_omega_crit")
        }
        "cz_mass" => eval_largest_cz_prop(model, ctx, false, "mass"),
        "cz_top_mass" => eval_largest_cz_prop(model, ctx, true, "mass"),
        "cz_top_log_xmass" => {
            eval_largest_cz_prop(model, ctx, true, "log_xmass")
        }
        "cz_top_log_xmsun" => {
            eval_largest_cz_prop(model, ctx, true, "log_xmsun")
        }
        "cz_top_xm" => eval_largest_cz_prop(model, ctx, true, "xm"),
        "cz_top_logT" => eval_largest_cz_prop(model, ctx, true, "logT"),
        "cz_top_logRho" => eval_largest_cz_prop(model, ctx, true, "logRho"),
        "cz_top_logP" => eval_largest_cz_prop(model, ctx, true, "logP"),
        "cz_top_log_column_depth" => {
            eval_largest_cz_prop(model, ctx, true, "log_column_depth")
        }
        "cz_top_log_radial_depth" => {
            eval_largest_cz_prop(model, ctx, true, "log_radial_depth")
        }
        "cz_top_luminosity" => {
            eval_largest_cz_prop(model, ctx, true, "luminosity")
        }
        "cz_top_log_tau" => eval_largest_cz_prop(model, ctx, true, "log_tau"),
        "cz_top_opacity" => eval_largest_cz_prop(model, ctx, true, "opacity"),
        "cz_top_log_eps_nuc" => {
            eval_largest_cz_prop(model, ctx, true, "log_eps_nuc")
        }
        "cz_top_t_heat" => eval_largest_cz_prop(model, ctx, true, "t_heat"),
        "cz_top_eta" => eval_largest_cz_prop(model, ctx, true, "eta"),
        "cz_top_csound" => eval_largest_cz_prop(model, ctx, true, "csound"),
        "cz_top_scale_height" => {
            eval_largest_cz_prop(model, ctx, true, "scale_height")
        }
        "cz_top_grav" => eval_largest_cz_prop(model, ctx, true, "grav"),
        "cz_top_radius" => eval_largest_cz_prop(model, ctx, true, "radius"),
        "cz_top_zone_logdq" => {
            eval_largest_cz_prop(model, ctx, true, "zone_logdq")
        }
        "cz_top_omega" => eval_largest_cz_prop(model, ctx, true, "omega"),
        "cz_top_omega_div_omega_crit" => {
            eval_largest_cz_prop(model, ctx, true, "omega_div_omega_crit")
        }
        "cz_zone" => MesaCellValue::Int(
            ctx.mix
                .largest_conv_top_bot
                .map_or(0, |(_, bot)| (bot + 1) as i64),
        ),
        "cz_top_zone" => MesaCellValue::Int(
            ctx.mix
                .largest_conv_top_bot
                .map_or(0, |(top, _)| (top + 1) as i64),
        ),

        "max_gradT_div_grada" => {
            let mut v = 0.0;
            for k in 1..nz {
                // `s% grada_face(k)` (`history.f90:2706-2712`).
                let ga = model.aux.mixing.grada_face[k];
                if ga != 0.0 && model.gradt[k] / ga > v {
                    v = model.gradt[k] / ga;
                }
            }
            MesaCellValue::Float(v)
        }
        "max_gradT_sub_grada" => {
            let mut v = 0.0;
            for k in 1..nz {
                // `s% grada_face(k)` (`history.f90:2713-2718`).
                let ga = model.aux.mixing.grada_face[k];
                if model.gradt[k] - ga > v {
                    v = model.gradt[k] - ga;
                }
            }
            MesaCellValue::Float(v)
        }
        "min_log_mlt_Gamma" => {
            let mut v = 1.0e99;
            for k in 1..nz {
                if model.mlt_gamma[k] > 0.0 && model.mlt_gamma[k] < v {
                    v = model.mlt_gamma[k];
                }
            }
            MesaCellValue::Float(safe_log10(v))
        }
        "max_conv_vel_div_csound" => {
            // `h_max_conv_vel_div_csound` in `star/private/history.f90:2726-2731`.
            let max_q = model.controls.output.max_conv_vel_div_csound_maxq;
            let mut v = 0.0;
            for k in 1..nz {
                if model.q[k] > max_q || model.csound[k] == 0.0 {
                    continue;
                }
                if model.conv_vel[k] / model.csound[k] > v {
                    v = model.conv_vel[k] / csound_face_at(model, k);
                }
            }
            MesaCellValue::Float(v)
        }
        "min_t_eddy" => {
            let mut v = 1.0e99;
            for k in 1..nz {
                if model.conv_vel[k] > 0.0 {
                    let te = model.scale_height[k] / model.conv_vel[k];
                    if te < v {
                        v = te;
                    }
                }
            }
            MesaCellValue::Float(v)
        }

        "delta_nu"
        | "delta_Pg"
        | "log_delta_Pg"
        | "nu_max"
        | "acoustic_radius"
        | "acoustic_cutoff"
        | "nu_max_3_4th_div_delta_nu"
        | "gs_per_delta_nu"
        | "ng_for_nu_max" => {
            let (ac_r, dnu, nmax, dpg) =
                *astero_cache.get_or_insert_with(|| {
                    eval_astero_report_scalars(model, &ctx.phot)
                });
            match name {
                "acoustic_radius" => MesaCellValue::Float(ac_r),
                "delta_nu" => MesaCellValue::Float(dnu),
                "nu_max" => MesaCellValue::Float(nmax),
                "delta_Pg" => MesaCellValue::Float(dpg),
                "log_delta_Pg" => {
                    MesaCellValue::Float(if model.controls.calculate_brunt_n2 {
                        safe_log10(dpg)
                    } else {
                        0.0
                    })
                }
                // `star/private/history.f90:2758-2772`.
                "nu_max_3_4th_div_delta_nu" => MesaCellValue::Float(
                    spyres_math::pow(nmax, 0.75) / (1.0e6 / (2.0 * ac_r)),
                ),
                "gs_per_delta_nu" => MesaCellValue::Float(
                    if model.controls.calculate_brunt_n2
                        && nmax > 0.0
                        && dpg >= 0.0
                    {
                        let dnu_ac = 1.0e6 / (2.0 * ac_r);
                        1.0e6 * dnu_ac / (nmax * nmax * dpg)
                    } else {
                        0.0
                    },
                ),
                "ng_for_nu_max" => MesaCellValue::Float(
                    if model.controls.calculate_brunt_n2
                        && nmax > 0.0
                        && dpg >= 0.0
                    {
                        1.0e6 / (nmax * dpg)
                    } else {
                        0.0
                    },
                ),
                _ => MesaCellValue::Float(if nz > 0 {
                    (0.25e6 / spyres_const::PI)
                        * g_surf
                        * (model.gamma1[0] * model.rho[0] / model.peos[0])
                            .sqrt()
                } else {
                    0.0
                }),
            }
        }
        // `star/private/history.f90:2774-2791, 3086-3182`.
        "int_k_r_dr_nu_max_Sl1"
        | "int_k_r_dr_2pt0_nu_max_Sl1"
        | "int_k_r_dr_0pt5_nu_max_Sl1"
        | "int_k_r_dr_nu_max_Sl2"
        | "int_k_r_dr_2pt0_nu_max_Sl2"
        | "int_k_r_dr_0pt5_nu_max_Sl2"
        | "int_k_r_dr_nu_max_Sl3"
        | "int_k_r_dr_2pt0_nu_max_Sl3"
        | "int_k_r_dr_0pt5_nu_max_Sl3" => {
            if model.controls.calculate_brunt_n2 {
                let (_, _, nmax, _) = *astero_cache.get_or_insert_with(|| {
                    eval_astero_report_scalars(model, &ctx.phot)
                });
                let (el, nu_factor) = match name {
                    "int_k_r_dr_nu_max_Sl1" => (1, 1.0),
                    "int_k_r_dr_2pt0_nu_max_Sl1" => (1, 2.0),
                    "int_k_r_dr_0pt5_nu_max_Sl1" => (1, 0.5),
                    "int_k_r_dr_nu_max_Sl2" => (2, 1.0),
                    "int_k_r_dr_2pt0_nu_max_Sl2" => (2, 2.0),
                    "int_k_r_dr_0pt5_nu_max_Sl2" => (2, 0.5),
                    "int_k_r_dr_nu_max_Sl3" => (3, 1.0),
                    "int_k_r_dr_2pt0_nu_max_Sl3" => (3, 2.0),
                    _ => (3, 0.5),
                };
                MesaCellValue::Float(get_int_k_r_dr(
                    model, el, nmax, nu_factor,
                )?)
            } else {
                MesaCellValue::Float(0.0)
            }
        }
        // `star/private/history.f90:2930-2931, 3185-3206`.
        "apsidal_constant_k2" => {
            MesaCellValue::Float(apsidal_constant(model, 2)?)
        }

        "rsp_DeltaR" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.delta_r
        } else {
            0.0
        }),
        "rsp_DeltaMag" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.delta_mag
        } else {
            0.0
        }),
        "rsp_GREKM" => MesaCellValue::Float(if model.controls.rsp_flag {
            model.aux.rsp.grekm
        } else {
            0.0
        }),
        // `star/private/history.f90:2893-2894`:
        // `if (s% RSP_flag) val = (s% time - rsp_phase_time0()) / RSP_period`.
        "rsp_phase" => MesaCellValue::Float(if model.controls.rsp_flag {
            (model.time_sec - model.aux.rsp.tt1) / model.aux.rsp.period
        } else {
            0.0
        }),
        "rsp_period_in_days" => {
            MesaCellValue::Float(if model.controls.rsp_flag {
                model.aux.rsp.period / SECDAY
            } else {
                0.0
            })
        }
        "rsp_num_periods" => MesaCellValue::Int(if model.controls.rsp_flag {
            model.aux.rsp.num_periods as i64
        } else {
            0
        }),

        // `star/private/history.f90:2938-2939` (`history.o:0x34ea`).
        "H_rich" => MesaCellValue::Float(
            star_mass
                - f_max_mesa(ctx.cores.he_core_mass, ctx.cores.co_core_mass),
        ),
        "H_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "h1")?),
        "He_cntr" => MesaCellValue::Float(
            center_avg_x_by_name(model, "he3")?
                + center_avg_x_by_name(model, "he4")?,
        ),
        "C_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "c12")?),
        "N_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "n14")?),
        "O_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "o16")?),
        "Ne_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "ne20")?),
        "Si_cntr" => MesaCellValue::Float(center_avg_x_by_name(model, "si28")?),
        "eta_cntr" => {
            MesaCellValue::Float(if nz > 0 { model.eta[nz - 1] } else { 0.0 })
        }
        "gam_cntr" => {
            MesaCellValue::Float(if nz > 0 { model.gam[nz - 1] } else { 0.0 })
        }
        // `star/private/evolve.f90:1173-1174` & `star/private/history.f90:1875-1880`.
        "virial_thm_P_avg" | "virial_thm_rel_err" => {
            let virial = if sh.virial_thm_p_avg == 0.0 {
                (0..nz)
                    .map(|k| 3.0 * model.dm[k] * model.peos[k] / model.rho[k])
                    .sum()
            } else {
                sh.virial_thm_p_avg
            };
            MesaCellValue::Float(match name {
                "virial_thm_P_avg" => virial,
                _ => {
                    if virial == 0.0 {
                        0.0
                    } else {
                        (virial + ctx.energies_erg.1) / virial
                    }
                }
            })
        }
        // `set_conv_time_scales` in `star/private/star_utils.f90:3706-3751`
        // and `star/private/history.f90:2276-2287`.
        "max_tau_conv"
        | "min_tau_conv"
        | "log_max_tau_conv"
        | "log_min_tau_conv"
        | "dt_div_max_tau_conv"
        | "dt_div_min_tau_conv" => {
            let (min_tc, max_tc) = eval_conv_time_scales(model);
            match name {
                "max_tau_conv" => MesaCellValue::Float(max_tc),
                "min_tau_conv" => MesaCellValue::Float(min_tc),
                "log_max_tau_conv" => MesaCellValue::Float(safe_log10(max_tc)),
                "log_min_tau_conv" => MesaCellValue::Float(safe_log10(min_tc)),
                "dt_div_max_tau_conv" => {
                    MesaCellValue::Float(if max_tc > 0.0 {
                        model.dt / max_tc
                    } else {
                        0.0
                    })
                }
                _ => MesaCellValue::Float(if min_tc > 0.0 {
                    model.dt / min_tc
                } else {
                    0.0
                }),
            }
        }
        // `int_val = s% fe_core_k` (`star/private/history.f90:2242-2243`), the
        // value `do_report` last stored (`report.f90:906, 1071-1120`).
        "fe_core_k" => MesaCellValue::Int(
            model.aux.step_hist.fe_core_k.map_or(0, |k| k as i64 + 1),
        ),
        // `star/private/history.f90:2131-2136` (km/s) reads the values
        // `do_report` last stored (`report.f90:376-436`).
        "fe_core_infall" | "non_fe_core_infall" | "non_fe_core_rebound" => {
            let (fe_infall_cms, non_fe_infall_cms, non_fe_rebound_cms) =
                model.aux.step_hist.core_infall_rebound_cms;
            MesaCellValue::Float(match name {
                "fe_core_infall" => fe_infall_cms * 1.0e-5,
                "non_fe_core_infall" => non_fe_infall_cms * 1.0e-5,
                _ => non_fe_rebound_cms * 1.0e-5,
            })
        }
        // `star/private/history.f90:1991-1996`.
        "gradT_excess_alpha" => {
            MesaCellValue::Float(model.aux.mixing.gradt_excess_alpha)
        }
        "gradT_excess_min_beta" => {
            MesaCellValue::Float(model.aux.mixing.gradt_excess_min_beta)
        }
        "gradT_excess_max_lambda" => {
            MesaCellValue::Float(model.aux.mixing.gradt_excess_max_lambda)
        }
        // `star/private/history.f90:2793-2799` (1-based `k_below_const_q`).
        "k_below_const_q" => {
            MesaCellValue::Int(model.aux.k_below_const_q as i64)
        }
        "q_below_const_q" => {
            let k1 = model.aux.k_below_const_q;
            MesaCellValue::Float(if k1 > 0 && k1 <= nz {
                model.q[k1 - 1]
            } else {
                0.0
            })
        }
        "logxq_below_const_q" => {
            let k1 = model.aux.k_below_const_q;
            MesaCellValue::Float(if k1 > 0 && nz > 0 {
                let sum_dq: f64 = model.dq[..(k1 - 1).min(nz)].iter().sum();
                safe_log10(sum_dq)
            } else {
                0.0
            })
        }
        // `star/private/history.f90:2801-2807` (`aux.k_const_mass` is
        // stored 0-based for `hydro_vars`; convert to 1-based here).
        "k_const_mass" => MesaCellValue::Int(if nz > 0 {
            ((model.aux.k_const_mass + 1).min(nz)) as i64
        } else {
            0
        }),
        "q_const_mass" => MesaCellValue::Float(if nz > 0 {
            let k1 = (model.aux.k_const_mass + 1).min(nz);
            model.q[k1 - 1]
        } else {
            0.0
        }),
        "logxq_const_mass" => MesaCellValue::Float(if nz > 0 {
            let k1 = (model.aux.k_const_mass + 1).min(nz);
            let sum_dq: f64 = model.dq[..(k1 - 1)].iter().sum();
            safe_log10(sum_dq)
        } else {
            0.0
        }),
        // `star/private/history.f90:2809-2815` (1-based `k_below_just_added`).
        "k_below_just_added" => {
            MesaCellValue::Int(model.k_below_just_added as i64)
        }
        "q_below_just_added" => {
            if nz == 0
                || model.k_below_just_added == 0
                || model.k_below_just_added > nz
            {
                return Err(StarError::InvalidInput(format!(
                    "q_below_just_added: k_below_just_added={} out of range 1..={nz} (star/private/history.f90:2812-2813)",
                    model.k_below_just_added,
                )));
            }
            MesaCellValue::Float(model.q[model.k_below_just_added - 1])
        }
        "logxq_below_just_added" => MesaCellValue::Float(if nz > 0 {
            let n_above = model.k_below_just_added.saturating_sub(1).min(nz);
            let sum_dq: f64 = model.dq[..n_above].iter().sum();
            safe_log10(sum_dq)
        } else {
            0.0
        }),
        // `star/private/history.f90:2336-2370`,
        // `star/private/star_utils.f90:1328-1485`, and
        // `star_data/public/star_data_step_work.inc:781`.
        "shock_mass" | "shock_mass_gm" | "shock_q" | "shock_radius"
        | "shock_radius_cm" | "shock_velocity" | "shock_csound"
        | "shock_v_div_cs" | "shock_lgT" | "shock_lgRho" | "shock_lgP"
        | "shock_gamma1" | "shock_entropy" | "shock_tau" | "shock_k"
        | "shock_pre_lgRho" => {
            let info = eval_shock_info(model);
            if name == "shock_k" {
                MesaCellValue::Int(info.k_1based as i64)
            } else if name == "shock_v_div_cs" {
                MesaCellValue::Float(if info.csound_cms > 0.0 {
                    info.velocity_cms / info.csound_cms
                } else {
                    0.0
                })
            } else if info.k_1based == 0 {
                MesaCellValue::Float(0.0)
            } else {
                MesaCellValue::Float(match name {
                    "shock_mass" => info.mass_msun,
                    "shock_mass_gm" => info.mass_msun * M_SUN,
                    "shock_q" => info.q,
                    "shock_radius" => info.radius_rsun,
                    "shock_radius_cm" => info.radius_rsun * R_SUN,
                    "shock_velocity" => info.velocity_cms,
                    "shock_csound" => info.csound_cms,
                    "shock_lgT" => info.lg_t,
                    "shock_lgRho" => info.lg_rho,
                    "shock_lgP" => info.lg_p,
                    "shock_gamma1" => info.gamma1,
                    "shock_entropy" => info.entropy,
                    "shock_tau" => info.tau,
                    // Initialized to `0.0` in `star_data_step_work.inc:781`
                    // and never reassigned in `star/private/`.
                    _ => 0.0,
                })
            }
        }
        // `star/private/init.f90:704` and `history.f90:1593-1594`: initialized to `0.0`
        // and never reassigned anywhere in `star/private/`.
        "h1_czb_mass" => MesaCellValue::Float(0.0),
        other => unreachable!(
            "validated history scalar column {other:?} missing evaluator arm"
        ),
    })
}

/// `star_get_history_output` (`star/public/star_lib.f90:3019-3047`) for a
/// star with no extra or binary history columns: see
/// [`star_get_history_output_with_columns`].
///
/// # Errors
/// As [`star_get_history_output_with_columns`].
pub fn star_get_history_output(
    model: &StarModel,
    name: &str,
) -> Result<f64, StarError> {
    star_get_history_output_with_columns(model, name, &[], &[])
}

/// `get_history_values` (`star/private/history.f90:3339-3397`): the value
/// of each spec, `None` where upstream sets `failed_to_find_value`: a spec
/// of `-1` (`None`) or a column whose `history_getval` fails.
///
/// # Errors
/// As [`StepReportContext::compute_checked`] and the row-level checks of
/// [`evaluate_star_history_cells_with_ctx`].
pub fn get_history_values(
    model: &StarModel,
    specs: &[Option<HistoryColumnSpec>],
) -> Result<Vec<Option<MesaCellValue>>, StarError> {
    let ctx = StepReportContext::compute_checked(model)?;
    specs
        .iter()
        .map(|sp| {
            let Some(sp) = sp else { return Ok(None) };
            let cells = evaluate_star_history_cells_with_ctx(
                model,
                std::slice::from_ref(sp),
                &ctx,
            )?;
            Ok(cells
                .into_iter()
                .next()
                .and_then(Result::ok)
                .map(|(_, v)| v))
        })
        .collect()
}

/// `star_get_history_output` (`star/public/star_lib.f90:3019-3047`): the
/// current value of history column `name`, integers converted to `f64`.
///
/// `get_history_specs` and `get_history_values` evaluate `name` as one
/// history item; when that fails, `get1_hist_value`
/// (`star/private/history.f90:3266-3337`) looks the name up among the
/// defined history columns and reads it from `extra_cols`
/// (`data_for_extra_history_columns`) or `binary_cols`
/// (`data_for_binary_history_columns`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the name is found nowhere
/// (upstream returns `-huge` with `ierr = 1`, `star_lib.f90:3035-3040`).
pub fn star_get_history_output_with_columns(
    model: &StarModel,
    name: &str,
    extra_cols: &[(String, f64)],
    binary_cols: &[(String, f64)],
) -> Result<f64, StarError> {
    let specs = super::parser::get_history_specs(model, &[name], false);
    if let Some(Some(v)) = get_history_values(model, &specs)?.first() {
        return Ok(v.as_f64());
    }
    super::names::get1_hist_value(model, name, extra_cols, binary_cols)
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "star_get_history_output: '{name}' is not a history column \
                 (ierr = 1, star/public/star_lib.f90:3035-3040)"
            ))
        })
}

/// `get_iso_val` (`star/private/history.f90:3400-3447`): `str` is
/// `"<query> <iso>"` with `query` one of `center`, `surface`, `average`,
/// `total_mass`, `log_total_mass`, `log_average`, `log_center` or
/// `log_surface`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] where upstream sets `ierr = -1`: no
/// interior blank, an unknown nuclide, or an unknown query.
pub fn get_iso_val(model: &StarModel, s: &str) -> Result<f64, StarError> {
    let bad = || {
        StarError::InvalidInput(format!(
            "get_iso_val: bad request '{s}' (ierr = -1, star/private/history.f90:3415-3445)"
        ))
    };
    let t = s.trim_end();
    let n = t.len();
    // `:3412-3418`: the first blank, 1-based.
    let split = t.find(' ').map_or(0, |i| i + 1);
    if split <= 1 || split >= n {
        return Err(bad());
    }
    let (_, slot) = resolve_iso_slot(model, &t[split..]).map_err(|_| bad())?;
    Ok(match &t[..split - 1] {
        "center" => center_avg_x_slot(model, slot)?,
        "surface" => surface_avg_x_slot(model, slot),
        "average" => star_avg_x_slot(model, slot),
        "total_mass" => star_avg_x_slot(model, slot) * model.xmstar / M_SUN,
        "log_total_mass" => {
            safe_log10(star_avg_x_slot(model, slot) * model.xmstar / M_SUN)
        }
        "log_average" => safe_log10(star_avg_x_slot(model, slot)),
        "log_center" => safe_log10(center_avg_x_slot(model, slot)?),
        "log_surface" => safe_log10(surface_avg_x_slot(model, slot)),
        _ => return Err(bad()),
    })
}

/// Evaluates all `specs` for `model` at the current step (`star/private/history.f90`).
///
/// # Errors
/// See [`evaluate_star_history_row_with_ctx`].
pub fn evaluate_star_history_row(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
) -> Result<Vec<(String, MesaCellValue)>, StarError> {
    let ctx = StepReportContext::compute_checked(model)?;
    evaluate_star_history_row_with_ctx(model, specs, &ctx)
}

/// Evaluates all `specs` for `model` reusing a precomputed [`StepReportContext`].
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `photosphere_column_density`,
/// `photosphere_log_column_density`, `one_div_yphot`, or `log_one_div_yphot`
/// is requested while `tau_factor >= 1`: upstream reads `ysum` without setting
/// it there (`star/private/star_utils.f90:1155-1158`,
/// `star/private/history.f90:1735-1738, 1746-1749`).
pub fn evaluate_star_history_row_with_ctx(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
    ctx: &StepReportContext,
) -> Result<Vec<(String, MesaCellValue)>, StarError> {
    evaluate_star_history_cells_with_ctx(model, specs, ctx)?
        .into_iter()
        .collect()
}

/// `do_col_pass3` (`star/private/history.f90:1073-1163`) for every column:
/// one result per spec, so a caller can write upstream's
/// `-99999999` for a column whose `history_getval` failed (`:1150-1156`)
/// and keep the rest of the row.
///
/// # Errors
/// As [`evaluate_star_history_row_with_ctx`] for the row-level checks; the
/// per-column errors are in the returned cells.
#[allow(clippy::type_complexity)]
pub fn evaluate_star_history_cells_with_ctx(
    model: &StarModel,
    specs: &[HistoryColumnSpec],
    ctx: &StepReportContext,
) -> Result<Vec<Result<(String, MesaCellValue), StarError>>, StarError> {
    for sp in specs {
        if let HistoryColumnSpec::Scalar(
            name @ ("photosphere_column_density"
            | "photosphere_log_column_density"
            | "one_div_yphot"
            | "log_one_div_yphot"),
        ) = *sp
        {
            // Upstream reads `ysum` unset when `tau_factor >= 1` (#467).
            phot_column_density(ctx, name)?;
        }
    }
    let mut max_mix = 0_usize;
    let mut max_mix_relr = 0_usize;
    let mut max_burn = 0_usize;
    let mut max_burn_relr = 0_usize;
    for sp in specs {
        match *sp {
            HistoryColumnSpec::MixType(ii) | HistoryColumnSpec::MixQtop(ii) => {
                max_mix = max_mix.max(ii);
            }
            HistoryColumnSpec::MixRelrType(ii)
            | HistoryColumnSpec::MixRelrTop(ii) => {
                max_mix_relr = max_mix_relr.max(ii);
            }
            HistoryColumnSpec::BurnType(ii)
            | HistoryColumnSpec::BurnQtop(ii) => {
                max_burn = max_burn.max(ii);
            }
            HistoryColumnSpec::BurnRelrType(ii)
            | HistoryColumnSpec::BurnRelrTop(ii) => {
                max_burn_relr = max_burn_relr.max(ii);
            }
            _ => {}
        }
    }
    let mix_regs =
        eval_history_mixing_regions(model, &ctx.mix.cz_bdy_dq, max_mix)?;
    // `mix_relr_type` is built with its own count (`history.f90:437-443`).
    let mix_relr_regs =
        eval_history_mixing_regions(model, &ctx.mix.cz_bdy_dq, max_mix_relr)?;
    let max_b_all = max_burn.max(max_burn_relr);
    let burn_regs = eval_history_burning_regions(model, max_b_all);
    let mut astero_cache = None;
    let mut colors_cache: Option<ColorsEvalOutput> = None;

    let nz = model.nz;
    Ok(specs
        .iter()
        .map(|sp| {
            let val = match sp {
                HistoryColumnSpec::Scalar(name) => {
                    eval_scalar_column(name, model, ctx, &mut astero_cache)?
                }
                HistoryColumnSpec::CategoryLuminosity(cid) => {
                    // `category_L` (`star/private/history.f90:3057-3065`):
                    // `dot_product(eps_nuc_categories(i,1:nz), dm(1:nz))/Lsun`.
                    let mut dot = 0.0_f64;
                    for k in 0..nz {
                        dot += model.aux.eps_nuc_categories[k][cid - 1]
                            * model.dm[k];
                    }
                    MesaCellValue::Float(safe_log10(dot / L_SUN))
                }
                HistoryColumnSpec::CenterLogEpsBurn(cid) => {
                    MesaCellValue::Float(safe_log10(
                        ctx.center_eps_burn[cid - 1].abs(),
                    ))
                }
                HistoryColumnSpec::Nuclide(q, cid, _) => {
                    let slot = iso_slot_for_chem_id(model, *cid);
                    let v = match q {
                        HistoryIsoQuery::Center => {
                            center_avg_x_slot(model, slot)?
                        }
                        HistoryIsoQuery::Surface => {
                            surface_avg_x_slot(model, slot)
                        }
                        HistoryIsoQuery::Average => {
                            star_avg_x_slot(model, slot)
                        }
                        HistoryIsoQuery::TotalMass => {
                            star_avg_x_slot(model, slot) * model.xmstar / M_SUN
                        }
                        HistoryIsoQuery::LogCenter => {
                            safe_log10(center_avg_x_slot(model, slot)?)
                        }
                        HistoryIsoQuery::LogSurface => {
                            safe_log10(surface_avg_x_slot(model, slot))
                        }
                        HistoryIsoQuery::LogAverage => {
                            safe_log10(star_avg_x_slot(model, slot))
                        }
                        HistoryIsoQuery::LogTotalMass => safe_log10(
                            star_avg_x_slot(model, slot) * model.xmstar / M_SUN,
                        ),
                        HistoryIsoQuery::MaxEpsNucLog => {
                            // `max_eps_nuc_log_x`
                            // (`star/private/history.f90:3024-3032`):
                            // `maxloc` takes the first maximum and skips
                            // NaN; with every value NaN it gives 1.
                            let x = slot.filter(|_| nz > 0).map_or(0.0, |j| {
                                let eps = &model.eps_nuc[..nz];
                                let mut k = eps
                                    .iter()
                                    .position(|v| !v.is_nan())
                                    .unwrap_or(0);
                                for (i, &v) in eps.iter().enumerate().skip(k + 1)
                                {
                                    if v > eps[k] {
                                        k = i;
                                    }
                                }
                                model.cell_xa(k)[j]
                            });
                            safe_log10(x)
                        }
                        HistoryIsoQuery::CzTopLog => {
                            let x = match (slot, ctx.mix.largest_conv_top_bot) {
                                (Some(j), Some((top, _))) if top > 0 => {
                                    model.cell_xa(top - 1)[j]
                                }
                                _ => 0.0,
                            };
                            safe_log10(x)
                        }
                        HistoryIsoQuery::CzLog => {
                            let x = match (slot, ctx.mix.largest_conv_top_bot) {
                                (Some(j), Some((_, bot))) if bot > 0 => {
                                    model.cell_xa(bot - 1)[j]
                                }
                                _ => 0.0,
                            };
                            safe_log10(x)
                        }
                    };
                    MesaCellValue::Float(v)
                }
                HistoryColumnSpec::MixType(ii) => {
                    MesaCellValue::Int(mix_regs[ii - 1].0)
                }
                HistoryColumnSpec::MixQtop(ii) => {
                    MesaCellValue::Float(mix_regs[ii - 1].1)
                }
                HistoryColumnSpec::MixRelrType(ii) => {
                    MesaCellValue::Int(mix_relr_regs[ii - 1].0)
                }
                HistoryColumnSpec::MixRelrTop(ii) => {
                    MesaCellValue::Float(mix_relr_regs[ii - 1].2)
                }
                HistoryColumnSpec::BurnType(ii) => {
                    MesaCellValue::Int(burn_regs[ii - 1].0)
                }
                HistoryColumnSpec::BurnQtop(ii) => {
                    MesaCellValue::Float(burn_regs[ii - 1].1)
                }
                HistoryColumnSpec::BurnRelrType(ii) => {
                    MesaCellValue::Int(burn_regs[ii - 1].2)
                }
                HistoryColumnSpec::BurnRelrTop(ii) => {
                    MesaCellValue::Float(burn_regs[ii - 1].3)
                }
                HistoryColumnSpec::Rate(kind, i, _) => {
                    // `star/private/history.f90:1272-1302`:
                    // `val = val + rate(i, k)*dm(k)` for `k = 1..nz`.
                    let mut val = 0.0_f64;
                    for k in 0..nz {
                        let r = model.zone_rates.get(*kind, i - 1, k).ok_or_else(|| {
                            StarError::InvalidInput(format!(
                                "history rate column: reaction {i} at zone {} has no rate stored by save_rates (star/private/net.f90:790-811)",
                                k + 1
                            ))
                        })?;
                        val += r * model.dm[k];
                    }
                    MesaCellValue::Float(val)
                }
                HistoryColumnSpec::ColorBolMag(c_ctx) => {
                    let out = get_or_eval_colors(
                        model,
                        ctx,
                        c_ctx,
                        &mut colors_cache,
                    )?;
                    MesaCellValue::Float(out.mag_bol)
                }
                HistoryColumnSpec::ColorBolFlux(c_ctx) => {
                    let out = get_or_eval_colors(
                        model,
                        ctx,
                        c_ctx,
                        &mut colors_cache,
                    )?;
                    MesaCellValue::Float(out.flux_bol)
                }
                HistoryColumnSpec::ColorInterpRad(c_ctx) => {
                    let out = get_or_eval_colors(
                        model,
                        ctx,
                        c_ctx,
                        &mut colors_cache,
                    )?;
                    MesaCellValue::Float(out.interp_rad)
                }
                HistoryColumnSpec::ColorBand(c_ctx, idx) => {
                    let out = get_or_eval_colors(
                        model,
                        ctx,
                        c_ctx,
                        &mut colors_cache,
                    )?;
                    let &mag = out.filter_mags.get(*idx).ok_or_else(|| {
                        StarError::InvalidInput(format!(
                            "ColorBand index {idx} out of range (len={})",
                            out.filter_mags.len()
                        ))
                    })?;
                    MesaCellValue::Float(mag)
                }
            };
            Ok((sp.column_name(), val))
        })
        .collect::<Vec<Result<_, StarError>>>())
}

pub(crate) fn eval_photosphere_xz(
    model: &StarModel,
    ctx: &StepReportContext,
) -> Result<(f64, f64), StarError> {
    if model.nz == 0
        || model.species == 0
        || model.xa.len() < model.nz * model.species
    {
        return Err(StarError::InvalidInput(format!(
            "eval_photosphere_xz requires nz > 0, species > 0, and populated \
             xa (got nz={}, species={}, xa.len()={}; \
             star/private/history.f90:285)",
            model.nz,
            model.species,
            model.xa.len()
        )));
    }
    if ctx.phot.cell_k_1based == 0 || ctx.phot.cell_k_1based > model.nz {
        return Err(StarError::InvalidInput(format!(
            "eval_photosphere_xz: photosphere_cell_k={} out of range 1..={} \
             (star/private/history.f90:285)",
            ctx.phot.cell_k_1based, model.nz
        )));
    }
    let k = ctx.phot.cell_k_1based - 1;
    let cell = model.cell_xa(k);
    let mut x = 0.0;
    for iso in ["h1", "h2"] {
        if let Ok((_, Some(j))) = resolve_iso_slot(model, iso) {
            x += cell.get(j).copied().unwrap_or(0.0);
        }
    }
    let mut y = 0.0;
    for iso in ["he3", "he4"] {
        if let Ok((_, Some(j))) = resolve_iso_slot(model, iso) {
            y += cell.get(j).copied().unwrap_or(0.0);
        }
    }
    // Reproduces `get_XYZ` (`star/private/star_utils.f90:2029-2043`), which
    // populates `s% X(k)` and `s% Z(k)` read at `star/private/history.f90:285`:
    // `maxsd 0` then `minsd 1` (`star_utils.o:0xb5bb,0xb5c3`, `#1036`).
    let x = f_min_mesa(f_max_mesa(x, 0.0), 1.0);
    let y = f_min_mesa(f_max_mesa(y, 0.0), 1.0);
    let z = f_min_mesa(f_max_mesa(1.0 - (x + y), 0.0), 1.0);
    Ok((x, z))
}

pub(super) fn eval_colors_for_model(
    model: &StarModel,
    ctx: &StepReportContext,
    c_ctx: &ColorsContext,
    write_csv: bool,
) -> Result<ColorsEvalOutput, StarError> {
    let (phot_x, phot_z) = eval_photosphere_xz(model, ctx)?;
    let &t_eff = model.t.first().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "eval_colors_for_model requires populated surface T(1) \
             (star/private/history.f90:292)",
        ))
    })?;
    let &r_cm = model.r.first().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "eval_colors_for_model requires populated surface R(1) \
             (star/private/history.f90:292)",
        ))
    })?;
    let &g_surf = model.grav.first().ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "eval_colors_for_model requires populated surface grav(1) \
             (star/private/history.f90:292)",
        ))
    })?;
    // `star/private/history.f90:292` (compiled with `crmath` `log10`,
    // `__crmath_MOD_log10_r_dp_` in `libstar.a(history.o)`): passes
    // `s% grav(1)` straight to `log10` without an extra positivity check.
    let log_g = spyres_math::log10(g_surf);
    c_ctx
        .eval_and_maybe_write_csv(
            t_eff,
            log_g,
            phot_x,
            phot_z,
            r_cm,
            model.model_number,
            write_csv,
        )
        .map_err(|e| match e {
            ColorsError::IoError { .. }
            | ColorsError::HistoryEvalFailed { is_io: true, .. }
            | ColorsError::SyntheticCsvIo { .. } => {
                StarError::IoError(e.to_string())
            }
            other => StarError::InvalidInput(other.to_string()),
        })
}

fn get_or_eval_colors<'a>(
    model: &StarModel,
    ctx: &StepReportContext,
    c_ctx: &ColorsContext,
    cache: &'a mut Option<ColorsEvalOutput>,
) -> Result<&'a ColorsEvalOutput, StarError> {
    if cache.is_none() {
        *cache = Some(eval_colors_for_model(model, ctx, c_ctx, false)?);
    }
    Ok(cache.as_ref().expect("populated above"))
}
