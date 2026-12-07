// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream `do_check_limits` (`star/private/do_one_utils.f90:565-1465`) and
//! `check_termination_limits` compatibility wrappers.

use spyres_chem::NuclideCatalog;
use spyres_const::{AMU, CLIGHT, KERG, LN10, M_SUN, R_SUN, SECDAY};

use super::core_masses::{
    eval_core_infall_and_rebound_cms, eval_min_gamma1,
    eval_phase_of_evolution_checked, get_ejecta_mass, get_remnant_mass,
    get_shock_mass_msun, PHASE_C_BURN, PHASE_HE_BURN, PHASE_IAMS,
    PHASE_NE_BURN, PHASE_O_BURN, PHASE_PREMS, PHASE_SI_BURN, PHASE_TACHEB,
    PHASE_TAMS, PHASE_TP_AGB, PHASE_WDCS, PHASE_ZACHEB, PHASE_ZAMS,
};
use crate::controls::StarError;
use crate::io::history_cols_legacy::HistoryRow;
use crate::io::report::{
    center_avg_x_slot, center_value, csound_face_at,
    eval_astero_report_scalars, eval_upstream_omega_crit, iso_slot_for_chem_id,
    safe_log10, surface_avg_x_slot, StepReportContext,
};
use crate::state::model::StarModel;

/// Outcome returned by [`do_check_limits`] (`star_data_def.inc:17-23`).
#[derive(Debug, Clone, PartialEq)]
pub enum LimitCheckOutcome {
    /// Continue evolution normally (`keep_going`).
    KeepGoing,
    /// Repeat the current step from start-of-step state with reduced `dt_new`
    /// to land closer to a stopping target (`redo`, `when_to_stop_rtol`/`atol`).
    Redo {
        /// Halved timestep in seconds (`0.5 * s% dt`).
        dt_new: f64,
        /// Human-readable description of the target that triggered `redo`.
        reason: String,
    },
    /// Repeat the current step through the retry cascade (`retry`, e.g.
    /// `retry_for_v_above_clight`).
    Retry {
        /// Human-readable description of the retry trigger.
        reason: String,
    },
    /// Terminate evolution cleanly with upstream MESA `termination_code_str`.
    Terminate {
        /// Canonical MESA `termination_code_str` (`star_private_def.f90:85-210`).
        code: String,
        /// Human-readable description of the stopping condition.
        reason: String,
    },
}

pub(super) fn species_col_index(
    model: &StarModel,
    catalog: &NuclideCatalog,
    iso_name: &str,
) -> Option<usize> {
    let trimmed = iso_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    let cid = catalog.get_nuclide_index(trimmed)?;
    iso_slot_for_chem_id(model, cid)
}

fn get_species_mass_msun(
    model: &StarModel,
    catalog: &NuclideCatalog,
    iso_name: &str,
) -> f64 {
    let Some(j) = species_col_index(model, catalog, iso_name) else {
        return -1.0;
    };
    let mut iso_mass_g = 0.0_f64;
    for k in 0..model.nz {
        iso_mass_g += model.dm[k] * model.cell_xa(k)[j];
    }
    iso_mass_g / M_SUN
}

#[inline]
fn compare_to_target(
    model: &StarModel,
    desc: &str,
    value: f64,
    target_value: f64,
    code: &str,
) -> LimitCheckOutcome {
    let ts = &model.controls.ts_stop;
    let denom = ts.when_to_stop_atol
        + ts.when_to_stop_rtol
            * spyres_autodiff::f_max_mesa(value.abs(), target_value.abs());
    let err = (value - target_value).abs() / denom;
    if err > 1.0 {
        LimitCheckOutcome::Redo {
            dt_new: 0.5 * model.dt,
            reason: format!(
                "redo with smaller timestep to get closer to stopping target {desc} (value={value:.6e}, target={target_value:.6e})"
            ),
        }
    } else {
        LimitCheckOutcome::Terminate {
            code: code.to_owned(),
            reason: desc.to_owned(),
        }
    }
}

fn check_xa_limits_block(
    model: &StarModel,
    catalog: &NuclideCatalog,
    species_names: &[String],
    limits: &[f64],
    is_upper: bool,
    region: &str,
    code: &str,
    eval_avg: impl Fn(&StarModel, usize) -> Result<f64, StarError>,
) -> Result<Option<LimitCheckOutcome>, StarError> {
    let n = species_names.len().min(limits.len());
    for j in 0..n {
        let lim = limits[j];
        if lim <= 0.0 || (is_upper && lim >= 1.0) {
            continue;
        }
        let name = species_names[j].trim();
        if name.is_empty() {
            continue;
        }
        let Some(cid) = catalog.get_nuclide_index(name) else {
            return Ok(Some(LimitCheckOutcome::Terminate {
                code: String::new(),
                reason: format!("invalid species '{name}' for {code}"),
            }));
        };
        let Some(i) = iso_slot_for_chem_id(model, cid) else {
            continue;
        };
        let avg_x = eval_avg(model, i)?;
        let hit = if is_upper { avg_x > lim } else { avg_x < lim };
        if hit {
            let desc = if is_upper {
                format!("have risen above {region} upper limit for {name}")
            } else {
                format!("have dropped below {region} lower limit for {name}")
            };
            return Ok(Some(compare_to_target(model, &desc, avg_x, lim, code)));
        }
    }
    Ok(None)
}

fn eval_check_limits_core(
    model: &StarModel,
    ctx: &StepReportContext,
    phase: i32,
) -> Result<LimitCheckOutcome, StarError> {
    let c = &model.controls;
    let ts = &c.ts_stop;
    let nz = model.nz;
    if nz == 0 {
        return Ok(LimitCheckOutcome::KeepGoing);
    }
    let catalog = NuclideCatalog::builtin_ref();

    let (max_period_number, period_number, grekm_avg_abs) = if c.rsp_flag {
        (
            c.rsp_max_num_periods,
            model.aux.rsp.num_periods as isize,
            model.aux.rsp.grekm_avg_abs,
        )
    } else {
        (0_isize, -1_isize, 1.0e99)
    };

    let species_mass_for_min_limit = get_species_mass_msun(
        model,
        catalog,
        &c.star_species_mass_min_limit_iso,
    );
    let species_mass_for_max_limit = get_species_mass_msun(
        model,
        catalog,
        &c.star_species_mass_max_limit_iso,
    );

    let csound_surf = csound_face_at(model, 0);
    let (v_surf, v_div_csound_max, max_abs_vel) =
        if c.u_flag && model.u.len() >= nz {
            let mut max_vc = 0.0_f64;
            let mut max_v = 0.0_f64;
            for k in 0..nz {
                let vc = (model.u[k] / model.csound[k]).abs();
                max_vc = spyres_autodiff::f_max_mesa(vc, max_vc);
                if model.u[k].abs() > max_v.abs() {
                    max_v = model.u[k];
                }
            }
            (model.u[0], max_vc, max_v)
        } else if c.v_flag && model.v.len() >= nz {
            let mut max_vc = 0.0_f64;
            let mut max_v = 0.0_f64;
            for k in 0..nz {
                let cs = csound_face_at(model, k);
                let vc = (model.v[k] / cs).abs();
                max_vc = spyres_autodiff::f_max_mesa(vc, max_vc);
                if model.v[k].abs() > max_v.abs() {
                    max_v = model.v[k];
                }
            }
            (model.v[0], max_vc, max_v)
        } else {
            (0.0, 0.0, 0.0)
        };

    let remnant_mass = get_remnant_mass(model) / M_SUN;
    let ejecta_mass = get_ejecta_mass(model) / M_SUN;

    let (v_surf_div_v_kh, v_surf_div_v_esc) = if ctx.phot.r_rsun > 0.0 {
        // Reproduces `star/private/do_one_utils.f90:635` verbatim (`#265` under `#169`):
        // mixed units `abs(v_surf) [cm/s] * kh_timescale [yr] / photosphere_r [Rsun]`.
        let v_kh = v_surf.abs() * ctx.kh_timescale_yr / ctx.phot.r_rsun;
        let v_esc = if model.cgrav[0] <= 0.0 {
            0.0
        } else {
            v_surf
                / (2.0 * model.cgrav[0] * model.m[0]
                    / (ctx.phot.r_rsun * R_SUN))
                    .sqrt()
        };
        (v_kh, v_esc)
    } else {
        (0.0, 0.0)
    };

    let log_surface_gravity = safe_log10(model.grav[0]);
    let log_surface_temperature = model.ln_t[0] / LN10;
    let log_surface_density = model.lnd[0] / LN10;
    let log_surface_pressure = model.ln_peos[0] / LN10;
    let log_surface_radius = safe_log10(model.r[0] / R_SUN);
    // Upstream `star/private/star_utils.f90:1110-1119` defines `L_phot = photosphere_L`
    // separately from `log_surface_luminosity = log10(max(1d-99, L(1)/Lsun))`.
    let log_surface_luminosity = safe_log10(model.surface_l_lsun());

    let center_gamma = center_value(model, &model.gam)?;
    let center_degeneracy = center_value(model, &model.eta)?;
    let center_ye = center_value(model, &model.ye)?;
    let log_center_temperature = center_value(model, &model.ln_t)? / LN10;
    let log_center_density = center_value(model, &model.lnd)? / LN10;
    let center_entropy = ctx.center_entropy(model)?;
    let max_lns = super::timestep::maxval_mesa(&model.ln_s[..nz]);
    let max_entropy = spyres_math::exp(max_lns) * AMU / KERG;
    let log_max_temperature =
        super::timestep::maxval_mesa(&model.ln_t[..nz]) / LN10;

    let center_h1 = match species_col_index(model, catalog, "h1") {
        Some(j) => center_avg_x_slot(model, Some(j))?,
        None => 0.0,
    };
    let center_he4 = match species_col_index(model, catalog, "he4") {
        Some(j) => center_avg_x_slot(model, Some(j))?,
        None => 0.0,
    };

    let power_nuc_burn = ctx.powers.power_nuc_burn;
    let power_h_burn = ctx.powers.power_h_burn;
    let power_he_burn = ctx.powers.power_he_burn;
    let power_z_burn = ctx.powers.power_z_burn;
    // `star/private/do_one_utils.f90:657`: `log_Teff = safe_log10(s% Teff)`.
    let log_teff = safe_log10(model.teff);
    let lnuc_div_l = if ctx.phot.l_lsun > 0.0 {
        power_nuc_burn / ctx.phot.l_lsun
    } else {
        0.0
    };

    let need_astero = ts.delta_nu_lower_limit > 0.0
        || ts.delta_nu_upper_limit > 0.0
        || ts.delta_pg_lower_limit > 0.0
        || ts.delta_pg_upper_limit > 0.0;
    let (delta_nu, delta_pg) = if need_astero {
        let (_, dnu, _, dpg) = eval_astero_report_scalars(model, &ctx.phot);
        (if ctx.phot.l_lsun > 0.0 { dnu } else { 0.0 }, dpg)
    } else {
        (0.0, 0.0)
    };

    let peak_burn_vconv_div_cs = if c.dxdt_nuc_factor > 0.0 {
        let mut k_peak = 0_usize;
        let mut eps_peak = f64::NEG_INFINITY;
        for k in 0..nz {
            if model.eps_nuc[k] > eps_peak {
                eps_peak = model.eps_nuc[k];
                k_peak = k;
            }
        }
        let cs = model.csound[k_peak];
        if cs > 0.0 {
            model.conv_vel[k_peak] / cs
        } else {
            0.0
        }
    } else {
        0.0
    };

    let star_mass = model.mstar / M_SUN;
    let envelope_fraction_left = if c.initial_mass > ctx.cores.he_core_mass {
        (star_mass - ctx.cores.he_core_mass)
            / (c.initial_mass - ctx.cores.he_core_mass)
    } else {
        1.0
    };

    let mut min_pgas_div_p = 1.0e99_f64;
    for k in (0..nz).rev() {
        if model.q[k] > ts.pgas_div_p_limit_max_q {
            break;
        }
        let peos_k = model.peos[k];
        if peos_k > 0.0 {
            let ratio = spyres_math::exp(model.ln_pgas[k]) / peos_k;
            if ratio < min_pgas_div_p {
                min_pgas_div_p = ratio;
            }
        }
    }

    let min_gamma1 = eval_min_gamma1(model);

    let mut max_omega_div_omega_crit = 0.0_f64;
    if c.rotation_flag && ts.omega_div_omega_crit_limit > 0.0 {
        for k in 0..nz {
            let wc = eval_upstream_omega_crit(model, k);
            if wc > 0.0 {
                let ratio = model.omega[k].abs() / wc;
                if ratio > max_omega_div_omega_crit {
                    max_omega_div_omega_crit = ratio;
                }
            }
        }
    }

    let (fe_core_infall, non_fe_core_infall, non_fe_core_rebound) =
        eval_core_infall_and_rebound_cms(model, &ctx.cores);

    // --- Pre-cascade checks (`do_one_utils.f90:713-745`) ---
    if ts.max_abs_rel_run_e_err > 0.0 && !model.aux.doing_relax {
        let e_tot = model.aux.total_energy;
        if e_tot != 0.0
            && (model.aux.cumulative_energy_error / e_tot).abs()
                > ts.max_abs_rel_run_e_err
        {
            return Ok(LimitCheckOutcome::Terminate {
                code: String::from("exceeded max abs rel_run_E_err"),
                reason: String::from(
                    "abs rel_run_E_err exceeds max_abs_rel_run_E_err",
                ),
            });
        }
    }

    // Upstream checks signed `max_abs_vel > clight` (`star/private/do_one_utils.f90:622-631, 726-736`).
    if max_abs_vel > CLIGHT && ts.retry_for_v_above_clight {
        return Ok(LimitCheckOutcome::Retry {
            reason: format!(
                "maximum velocity ({max_abs_vel:.3e} cm/s) exceeds speed of light"
            ),
        });
    }

    // Reproduces `star/private/do_one_utils.f90:738-745` verbatim (`#264` under `#169`):
    // upstream aborts via `mesa_error` at `0.75 * peak_burn_vconv_div_cs_limit`
    // before the clean `>= limit` stop at line 790 can be reached.
    if peak_burn_vconv_div_cs > 0.75 * ts.peak_burn_vconv_div_cs_limit {
        return Err(StarError::InvalidInput(format!(
            "peak_burn_vconv_div_cs ({peak_burn_vconv_div_cs:.6e}) > 0.75 * peak_burn_vconv_div_cs_limit ({:.6e}) (`do_one_utils.f90:738-745`, #264)",
            ts.peak_burn_vconv_div_cs_limit
        )));
    }

    // `s% time` in seconds (`star/private/do_one_utils.f90:773-779`).
    let time_sec = model.time_sec;

    // --- Main `if / else if` stopping cascade (`do_one_utils.f90:769-1258`) ---
    let mut outcome = LimitCheckOutcome::KeepGoing;

    if c.max_age > 0.0 && model.star_age >= c.max_age {
        outcome = compare_to_target(
            model,
            "star_age >= max_age",
            model.star_age,
            c.max_age,
            "max_age",
        );
    } else if ts.max_age_in_days > 0.0
        && time_sec >= ts.max_age_in_days * SECDAY
    {
        outcome = compare_to_target(
            model,
            "time >= max_age_in_days",
            time_sec / SECDAY,
            ts.max_age_in_days,
            "max_age",
        );
    } else if c
        .max_age_in_seconds
        .is_some_and(|lim| lim > 0.0 && time_sec >= lim)
    {
        let lim = c.max_age_in_seconds.unwrap_or(0.0);
        outcome = compare_to_target(
            model,
            "time >= max_age_in_seconds",
            time_sec,
            lim,
            "max_age",
        );
    } else if ts.omega_div_omega_crit_limit > 0.0
        && max_omega_div_omega_crit >= ts.omega_div_omega_crit_limit
    {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("max_omega_div_omega_crit"),
            reason: String::from(
                "max_omega_div_omega_crit >= omega_div_omega_crit_limit",
            ),
        };
    } else if peak_burn_vconv_div_cs >= ts.peak_burn_vconv_div_cs_limit {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("peak_burn_vconv_div_cs_limit"),
            reason: String::from(
                "peak_burn_vconv_div_cs >= peak_burn_vconv_div_cs_limit",
            ),
        };
    } else if c
        .max_model_number
        .is_some_and(|max_mod| model.model_number >= max_mod)
    {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("max_model_number"),
            reason: String::from("model_number >= max_model_number"),
        };
    } else if max_period_number >= 0 && period_number >= max_period_number {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("reached max number of periods"),
            reason: String::from("period_number >= max_period_number"),
        };
    } else if c.rsp.grekm_avg_abs_limit >= 0.0
        && period_number >= 10
        && grekm_avg_abs < c.rsp.grekm_avg_abs_limit
    {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("RSP_GREKM_avg_abs_limit"),
            reason: String::from("GREKM_avg_abs < RSP_GREKM_avg_abs_limit"),
        };
    } else if let Some(lim) =
        ts.eta_center_limit.filter(|&lim| center_degeneracy >= lim)
    {
        outcome = compare_to_target(
            model,
            "center_degeneracy >= eta_center_limit",
            center_degeneracy,
            lim,
            "eta_center_limit",
        );
    } else if log_center_temperature >= c.log_center_temp_upper_limit {
        outcome = compare_to_target(
            model,
            "log_center_temperature >= log_center_temp_upper_limit",
            log_center_temperature,
            c.log_center_temp_upper_limit,
            "log_center_temp_upper_limit",
        );
    } else if let Some(lim) = c
        .log_center_temp_lower_limit
        .filter(|&lim| log_center_temperature <= lim)
    {
        outcome = compare_to_target(
            model,
            "log_center_temperature <= log_center_temp_lower_limit",
            log_center_temperature,
            lim,
            "log_center_temp_lower_limit",
        );
    } else if max_entropy >= ts.max_entropy_upper_limit {
        outcome = compare_to_target(
            model,
            "max_entropy >= max_entropy_upper_limit",
            max_entropy,
            ts.max_entropy_upper_limit,
            "max_entropy_upper_limit",
        );
    } else if max_entropy <= ts.max_entropy_lower_limit {
        outcome = compare_to_target(
            model,
            "max_entropy <= max_entropy_lower_limit",
            max_entropy,
            ts.max_entropy_lower_limit,
            "max_entropy_lower_limit",
        );
    } else if center_entropy >= ts.center_entropy_upper_limit {
        outcome = compare_to_target(
            model,
            "center_entropy >= center_entropy_upper_limit",
            center_entropy,
            ts.center_entropy_upper_limit,
            "center_entropy_upper_limit",
        );
    } else if center_entropy <= ts.center_entropy_lower_limit {
        outcome = compare_to_target(
            model,
            "center_entropy <= center_entropy_lower_limit",
            center_entropy,
            ts.center_entropy_lower_limit,
            "center_entropy_lower_limit",
        );
    } else if let Some(lim) = c
        .log_center_density_lower_limit
        .filter(|&lim| log_center_density <= lim)
    {
        outcome = compare_to_target(
            model,
            "log_center_density <= log_center_density_lower_limit",
            log_center_density,
            lim,
            "log_center_density_lower_limit",
        );
    } else if log_center_density >= c.log_center_density_upper_limit {
        outcome = compare_to_target(
            model,
            "log_center_density >= log_center_density_upper_limit",
            log_center_density,
            c.log_center_density_upper_limit,
            "log_center_density_upper_limit",
        );
    } else if let Some(lim) =
        c.gamma_center_limit.filter(|&lim| center_gamma > lim)
    {
        outcome = compare_to_target(
            model,
            "center_gamma > gamma_center_limit",
            center_gamma,
            lim,
            "gamma_center_limit",
        );
    } else if log_max_temperature >= c.log_max_temp_upper_limit {
        outcome = compare_to_target(
            model,
            "log_max_temperature >= log_max_temp_upper_limit",
            log_max_temperature,
            c.log_max_temp_upper_limit,
            "log_max_temp_upper_limit",
        );
    } else if log_max_temperature <= ts.log_max_temp_lower_limit {
        outcome = compare_to_target(
            model,
            "log_max_temperature <= log_max_temp_lower_limit",
            log_max_temperature,
            ts.log_max_temp_lower_limit,
            "log_max_temp_lower_limit",
        );
    } else if center_he4 < ts.hb_limit && center_h1 < 1.0e-4 {
        outcome = compare_to_target(
            model,
            "center he4 < HB_limit",
            center_he4,
            ts.hb_limit,
            "HB_limit",
        );
    } else if c.star_mass_min_limit > 0.0 && star_mass <= c.star_mass_min_limit
    {
        outcome = compare_to_target(
            model,
            "star_mass <= star_mass_min_limit",
            star_mass,
            c.star_mass_min_limit,
            "star_mass_min_limit",
        );
    } else if c.star_mass_max_limit > 0.0 && star_mass >= c.star_mass_max_limit
    {
        outcome = compare_to_target(
            model,
            "star_mass >= star_mass_max_limit",
            star_mass,
            c.star_mass_max_limit,
            "star_mass_max_limit",
        );
    } else if c.remnant_mass_min_limit > 0.0
        && remnant_mass <= c.remnant_mass_min_limit
    {
        outcome = compare_to_target(
            model,
            "remnant_mass <= remnant_mass_min_limit",
            remnant_mass,
            c.remnant_mass_min_limit,
            "remnant_mass_min_limit",
        );
    } else if ts.ejecta_mass_max_limit > 0.0
        && ejecta_mass >= ts.ejecta_mass_max_limit
    {
        outcome = compare_to_target(
            model,
            "ejecta_mass >= ejecta_mass_max_limit",
            ejecta_mass,
            ts.ejecta_mass_max_limit,
            "ejecta_mass_max_limit",
        );
    } else if species_mass_for_min_limit >= 0.0
        && species_mass_for_min_limit <= c.star_species_mass_min_limit
    {
        outcome = compare_to_target(
            model,
            "species total mass <= star_species_mass_min_limit",
            species_mass_for_min_limit,
            c.star_species_mass_min_limit,
            "star_species_mass_min_limit",
        );
    } else if species_mass_for_max_limit >= 0.0
        && species_mass_for_max_limit >= c.star_species_mass_max_limit
    {
        outcome = compare_to_target(
            model,
            "species total mass >= star_species_mass_max_limit",
            species_mass_for_max_limit,
            c.star_species_mass_max_limit,
            "star_species_mass_max_limit",
        );
    } else if ts.xmstar_min_limit > 0.0 && model.xmstar <= ts.xmstar_min_limit {
        outcome = compare_to_target(
            model,
            "xmstar <= xmstar_min_limit",
            model.xmstar,
            ts.xmstar_min_limit,
            "xmstar_min_limit",
        );
    } else if ts.xmstar_max_limit > 0.0 && model.xmstar >= ts.xmstar_max_limit {
        outcome = compare_to_target(
            model,
            "xmstar >= xmstar_max_limit",
            model.xmstar,
            ts.xmstar_max_limit,
            "xmstar_max_limit",
        );
    } else if star_mass - ctx.cores.he_core_mass < c.envelope_mass_limit {
        outcome = compare_to_target(
            model,
            "envelope mass < envelope_mass_limit",
            star_mass - ctx.cores.he_core_mass,
            c.envelope_mass_limit,
            "envelope_mass_limit",
        );
    } else if envelope_fraction_left < ts.envelope_fraction_left_limit {
        outcome = compare_to_target(
            model,
            "envelope_fraction_left < limit",
            envelope_fraction_left,
            ts.envelope_fraction_left_limit,
            "envelope_fraction_left_limit",
        );
    } else if let Some(lim) = c
        .he_core_mass_limit
        .filter(|&lim| ctx.cores.he_core_mass >= lim)
    {
        outcome = compare_to_target(
            model,
            "he_core_mass >= he_core_mass_limit",
            ctx.cores.he_core_mass,
            lim,
            "he_core_mass_limit",
        );
    } else if let Some(lim) = c
        .co_core_mass_limit
        .filter(|&lim| ctx.cores.co_core_mass >= lim)
    {
        outcome = compare_to_target(
            model,
            "co_core_mass >= co_core_mass_limit",
            ctx.cores.co_core_mass,
            lim,
            "co_core_mass_limit",
        );
    } else if let Some(lim) = c
        .one_core_mass_limit
        .filter(|&lim| ctx.cores.one_core_mass >= lim)
    {
        outcome = compare_to_target(
            model,
            "one_core_mass >= one_core_mass_limit",
            ctx.cores.one_core_mass,
            lim,
            "one_core_mass_limit",
        );
    } else if ctx.cores.fe_core_mass >= ts.fe_core_mass_limit {
        outcome = compare_to_target(
            model,
            "fe_core_mass >= fe_core_mass_limit",
            ctx.cores.fe_core_mass,
            ts.fe_core_mass_limit,
            "fe_core_mass_limit",
        );
    } else if ctx.cores.neutron_rich_core_mass
        >= ts.neutron_rich_core_mass_limit
    {
        outcome = compare_to_target(
            model,
            "neutron_rich_core_mass >= neutron_rich_core_mass_limit",
            ctx.cores.neutron_rich_core_mass,
            ts.neutron_rich_core_mass_limit,
            "neutron_rich_core_mass_limit",
        );
    } else if ctx.cores.he_core_mass >= ctx.cores.co_core_mass
        && ctx.cores.co_core_mass > 0.0
        && center_he4 < 1.0e-4
        && (ctx.cores.he_core_mass - ctx.cores.co_core_mass)
            < c.he_layer_mass_lower_limit
    {
        outcome = compare_to_target(
            model,
            "he layer mass < he_layer_mass_lower_limit",
            ctx.cores.he_core_mass - ctx.cores.co_core_mass,
            c.he_layer_mass_lower_limit,
            "he_layer_mass_lower_limit",
        );
    } else if ts.abs_diff_lg_lh_lg_ls_limit > 0.0
        && (safe_log10(power_h_burn) - log_surface_luminosity).abs()
            <= ts.abs_diff_lg_lh_lg_ls_limit
    {
        let diff = (safe_log10(power_h_burn) - log_surface_luminosity).abs();
        outcome = compare_to_target(
            model,
            "abs(lg_LH - lg_Ls) <= limit",
            diff,
            ts.abs_diff_lg_lh_lg_ls_limit,
            "abs_diff_lg_LH_lg_Ls_limit",
        );
    } else if let Some(lim) =
        c.teff_lower_limit.filter(|&lim| model.teff <= lim)
    {
        // `star/private/do_one_utils.f90:958-964`: compare `s% Teff` directly.
        outcome = compare_to_target(
            model,
            "Teff <= Teff_lower_limit",
            model.teff,
            lim,
            "Teff_lower_limit",
        );
    } else if let Some(lim) =
        c.teff_upper_limit.filter(|&lim| model.teff >= lim)
    {
        outcome = compare_to_target(
            model,
            "Teff >= Teff_upper_limit",
            model.teff,
            lim,
            "Teff_upper_limit",
        );
    } else if ts.delta_nu_lower_limit > 0.0
        && delta_nu <= ts.delta_nu_lower_limit
    {
        outcome = compare_to_target(
            model,
            "delta_nu <= delta_nu_lower_limit",
            delta_nu,
            ts.delta_nu_lower_limit,
            "delta_nu_lower_limit",
        );
    } else if ts.delta_nu_upper_limit > 0.0
        && delta_nu >= ts.delta_nu_upper_limit
    {
        outcome = compare_to_target(
            model,
            "delta_nu >= delta_nu_upper_limit",
            delta_nu,
            ts.delta_nu_upper_limit,
            "delta_nu_upper_limit",
        );
    } else if ts.delta_pg_lower_limit > 0.0
        && delta_pg <= ts.delta_pg_lower_limit
    {
        outcome = compare_to_target(
            model,
            "delta_Pg <= delta_Pg_lower_limit",
            delta_pg,
            ts.delta_pg_lower_limit,
            "delta_Pg_lower_limit",
        );
    } else if ts.delta_pg_upper_limit > 0.0
        && delta_pg >= ts.delta_pg_upper_limit
    {
        outcome = compare_to_target(
            model,
            "delta_Pg >= delta_Pg_upper_limit",
            delta_pg,
            ts.delta_pg_upper_limit,
            "delta_Pg_upper_limit",
        );
    } else if ctx.phot.m_msun - model.m_center / M_SUN
        <= ts.photosphere_m_sub_m_center_limit
    {
        outcome = compare_to_target(
            model,
            "photosphere_m - M_center/Msun <= photosphere_m_sub_M_center_limit",
            ctx.phot.m_msun - model.m_center / M_SUN,
            ts.photosphere_m_sub_m_center_limit,
            "photosphere_m_sub_M_center_limit",
        );
    } else if ctx.phot.m_msun <= ts.photosphere_m_lower_limit {
        outcome = compare_to_target(
            model,
            "photosphere_m <= photosphere_m_lower_limit",
            ctx.phot.m_msun,
            ts.photosphere_m_lower_limit,
            "photosphere_m_lower_limit",
        );
    } else if ctx.phot.m_msun >= ts.photosphere_m_upper_limit {
        outcome = compare_to_target(
            model,
            "photosphere_m >= photosphere_m_upper_limit",
            ctx.phot.m_msun,
            ts.photosphere_m_upper_limit,
            "photosphere_m_upper_limit",
        );
    } else if ctx.phot.r_rsun <= ts.photosphere_r_lower_limit {
        outcome = compare_to_target(
            model,
            "photosphere_r <= photosphere_r_lower_limit",
            ctx.phot.r_rsun,
            ts.photosphere_r_lower_limit,
            "photosphere_r_lower_limit",
        );
    } else if ctx.phot.r_rsun >= ts.photosphere_r_upper_limit {
        outcome = compare_to_target(
            model,
            "photosphere_r >= photosphere_r_upper_limit",
            ctx.phot.r_rsun,
            ts.photosphere_r_upper_limit,
            "photosphere_r_upper_limit",
        );
    } else if let Some(lim) =
        c.log_teff_lower_limit.filter(|&lim| log_teff <= lim)
    {
        outcome = compare_to_target(
            model,
            "log_Teff <= log_Teff_lower_limit",
            log_teff,
            lim,
            "log_Teff_lower_limit",
        );
    } else if let Some(lim) =
        c.log_teff_upper_limit.filter(|&lim| log_teff >= lim)
    {
        outcome = compare_to_target(
            model,
            "log_Teff >= log_Teff_upper_limit",
            log_teff,
            lim,
            "log_Teff_upper_limit",
        );
    } else if log_surface_temperature <= ts.log_tsurf_lower_limit {
        outcome = compare_to_target(
            model,
            "log_surface_temperature <= log_Tsurf_lower_limit",
            log_surface_temperature,
            ts.log_tsurf_lower_limit,
            "log_Tsurf_lower_limit",
        );
    } else if log_surface_temperature >= ts.log_tsurf_upper_limit {
        outcome = compare_to_target(
            model,
            "log_surface_temperature >= log_Tsurf_upper_limit",
            log_surface_temperature,
            ts.log_tsurf_upper_limit,
            "log_Tsurf_upper_limit",
        );
    } else if log_surface_radius <= ts.log_rsurf_lower_limit {
        outcome = compare_to_target(
            model,
            "log_surface_radius <= log_Rsurf_lower_limit",
            log_surface_radius,
            ts.log_rsurf_lower_limit,
            "log_Rsurf_lower_limit",
        );
    } else if let Some(lim) = c
        .log_rsurf_upper_limit
        .filter(|&lim| log_surface_radius >= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_radius >= log_Rsurf_upper_limit",
            log_surface_radius,
            lim,
            "log_Rsurf_upper_limit",
        );
    } else if log_surface_pressure <= ts.log_psurf_lower_limit {
        outcome = compare_to_target(
            model,
            "log_surface_pressure <= log_Psurf_lower_limit",
            log_surface_pressure,
            ts.log_psurf_lower_limit,
            "log_Psurf_lower_limit",
        );
    } else if let Some(lim) = c
        .log_psurf_upper_limit
        .filter(|&lim| log_surface_pressure >= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_pressure >= log_Psurf_upper_limit",
            log_surface_pressure,
            lim,
            "log_Psurf_upper_limit",
        );
    } else if log_surface_density <= ts.log_dsurf_lower_limit {
        outcome = compare_to_target(
            model,
            "log_surface_density <= log_Dsurf_lower_limit",
            log_surface_density,
            ts.log_dsurf_lower_limit,
            "log_Dsurf_lower_limit",
        );
    } else if log_surface_density >= ts.log_dsurf_upper_limit {
        outcome = compare_to_target(
            model,
            "log_surface_density >= log_Dsurf_upper_limit",
            log_surface_density,
            ts.log_dsurf_upper_limit,
            "log_Dsurf_upper_limit",
        );
    } else if let Some(lim) = c
        .log_l_lower_limit
        .filter(|&lim| log_surface_luminosity <= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_luminosity <= log_L_lower_limit",
            log_surface_luminosity,
            lim,
            "log_L_lower_limit",
        );
    } else if let Some(lim) = c
        .log_l_upper_limit
        .filter(|&lim| log_surface_luminosity >= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_luminosity >= log_L_upper_limit",
            log_surface_luminosity,
            lim,
            "log_L_upper_limit",
        );
    } else if let Some(lim) = c
        .log_g_lower_limit
        .filter(|&lim| log_surface_gravity <= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_gravity <= log_g_lower_limit",
            log_surface_gravity,
            lim,
            "log_g_lower_limit",
        );
    } else if let Some(lim) = c
        .log_g_upper_limit
        .filter(|&lim| log_surface_gravity >= lim)
    {
        outcome = compare_to_target(
            model,
            "log_surface_gravity >= log_g_upper_limit",
            log_surface_gravity,
            lim,
            "log_g_upper_limit",
        );
    } else if let Some(lim) = c
        .power_nuc_burn_upper_limit
        .filter(|&lim| power_nuc_burn >= lim)
    {
        outcome = compare_to_target(
            model,
            "power_nuc_burn >= power_nuc_burn_upper_limit",
            power_nuc_burn,
            lim,
            "power_nuc_burn_upper_limit",
        );
    } else if let Some(lim) = ts
        .power_h_burn_upper_limit
        .filter(|&lim| power_h_burn >= lim)
    {
        outcome = compare_to_target(
            model,
            "power_h_burn >= power_h_burn_upper_limit",
            power_h_burn,
            lim,
            "power_h_burn_upper_limit",
        );
    } else if let Some(lim) = c
        .power_he_burn_upper_limit
        .filter(|&lim| power_he_burn >= lim)
    {
        outcome = compare_to_target(
            model,
            "power_he_burn >= power_he_burn_upper_limit",
            power_he_burn,
            lim,
            "power_he_burn_upper_limit",
        );
    } else if let Some(lim) = ts
        .power_z_burn_upper_limit
        .filter(|&lim| power_z_burn >= lim)
    {
        outcome = compare_to_target(
            model,
            "power_z_burn >= power_z_burn_upper_limit",
            power_z_burn,
            lim,
            "power_z_burn_upper_limit",
        );
    } else if let Some(lim) = c
        .power_nuc_burn_lower_limit
        .filter(|&lim| power_nuc_burn < lim)
    {
        outcome = compare_to_target(
            model,
            "power_nuc_burn < power_nuc_burn_lower_limit",
            power_nuc_burn,
            lim,
            "power_nuc_burn_lower_limit",
        );
    } else if let Some(lim) = ts
        .power_h_burn_lower_limit
        .filter(|&lim| power_h_burn < lim)
    {
        outcome = compare_to_target(
            model,
            "power_h_burn < power_h_burn_lower_limit",
            power_h_burn,
            lim,
            "power_h_burn_lower_limit",
        );
    } else if let Some(lim) = ts
        .power_he_burn_lower_limit
        .filter(|&lim| power_he_burn < lim)
    {
        outcome = compare_to_target(
            model,
            "power_he_burn < power_he_burn_lower_limit",
            power_he_burn,
            lim,
            "power_he_burn_lower_limit",
        );
    } else if let Some(lim) = ts
        .power_z_burn_lower_limit
        .filter(|&lim| power_z_burn < lim)
    {
        outcome = compare_to_target(
            model,
            "power_z_burn < power_z_burn_lower_limit",
            power_z_burn,
            lim,
            "power_z_burn_lower_limit",
        );
    } else if center_ye < ts.center_ye_lower_limit {
        outcome = compare_to_target(
            model,
            "center_Ye < center_Ye_lower_limit",
            center_ye,
            ts.center_ye_lower_limit,
            "center_Ye_lower_limit",
        );
    } else if let Some(lim) =
        c.center_r_lower_limit.filter(|&lim| model.r_center < lim)
    {
        outcome = compare_to_target(
            model,
            "R_center < center_R_lower_limit",
            model.r_center,
            lim,
            "center_R_lower_limit",
        );
    } else if fe_core_infall > c.fe_core_infall_limit {
        let e_end = model.aux.step_hist.total_energy_end;
        let e_err = model.aux.step_hist.error_in_energy_conservation;
        let rel_ok = if e_end == 0.0 && e_err == 0.0 {
            ts.hard_limit_for_rel_error_in_energy_conservation > 0.0
        } else if e_end != 0.0 {
            (e_err / e_end).abs()
                < ts.hard_limit_for_rel_error_in_energy_conservation
        } else {
            false
        };
        if rel_ok {
            outcome = LimitCheckOutcome::Terminate {
                code: String::from("fe_core_infall_limit"),
                reason: String::from("fe_core_infall > fe_core_infall_limit"),
            };
        }
    } else if let Some(lim) = ts
        .non_fe_core_infall_limit
        .filter(|&lim| non_fe_core_infall > lim)
    {
        outcome = compare_to_target(
            model,
            "non_fe_core_infall > non_fe_core_infall_limit",
            non_fe_core_infall,
            lim,
            "non_fe_core_infall_limit",
        );
    } else if non_fe_core_rebound > ts.non_fe_core_rebound_limit {
        outcome = compare_to_target(
            model,
            "non_fe_core_rebound > non_fe_core_rebound_limit",
            non_fe_core_rebound,
            ts.non_fe_core_rebound_limit,
            "non_fe_core_rebound_limit",
        );
    } else if csound_surf > 0.0
        && (v_surf / csound_surf) > ts.v_div_csound_surf_limit
    {
        outcome = compare_to_target(
            model,
            "v_surf/csound_surf > v_div_csound_surf_limit",
            v_surf / csound_surf,
            ts.v_div_csound_surf_limit,
            "v_div_csound_surf_limit",
        );
    } else if v_div_csound_max > ts.v_div_csound_max_limit {
        outcome = compare_to_target(
            model,
            "v_div_csound_max > v_div_csound_max_limit",
            v_div_csound_max,
            ts.v_div_csound_max_limit,
            "v_div_csound_max_limit",
        );
    } else if min_gamma1 < ts.gamma1_limit {
        outcome = compare_to_target(
            model,
            "min_gamma1 < gamma1_limit",
            min_gamma1,
            ts.gamma1_limit,
            "gamma1_limit",
        );
    } else if min_pgas_div_p < ts.pgas_div_p_limit {
        outcome = compare_to_target(
            model,
            "min_pgas_div_p < Pgas_div_P_limit",
            min_pgas_div_p,
            ts.pgas_div_p_limit,
            "Pgas_div_P_limit",
        );
    } else if lnuc_div_l <= ts.lnuc_div_l_lower_limit {
        outcome = compare_to_target(
            model,
            "Lnuc_div_L <= Lnuc_div_L_lower_limit",
            lnuc_div_l,
            ts.lnuc_div_l_lower_limit,
            "Lnuc_div_L_lower_limit",
        );
    } else if lnuc_div_l >= ts.lnuc_div_l_upper_limit {
        outcome = compare_to_target(
            model,
            "Lnuc_div_L >= Lnuc_div_L_upper_limit",
            lnuc_div_l,
            ts.lnuc_div_l_upper_limit,
            "Lnuc_div_L_upper_limit",
        );
    } else if v_surf_div_v_kh <= ts.v_surf_div_v_kh_lower_limit {
        outcome = compare_to_target(
            model,
            "v_surf_div_v_kh <= v_surf_div_v_kh_lower_limit",
            v_surf_div_v_kh,
            ts.v_surf_div_v_kh_lower_limit,
            "v_surf_div_v_kh_lower_limit",
        );
    } else if let Some(lim) = c
        .v_surf_div_v_kh_upper_limit
        .filter(|&lim| v_surf_div_v_kh >= lim)
    {
        outcome = compare_to_target(
            model,
            "v_surf_div_v_kh >= v_surf_div_v_kh_upper_limit",
            v_surf_div_v_kh,
            lim,
            "v_surf_div_v_kh_upper_limit",
        );
    } else if let Some(lim) = c
        .v_surf_div_v_esc_limit
        .filter(|&lim| v_surf_div_v_esc >= lim)
    {
        outcome = compare_to_target(
            model,
            "v_surf_div_v_esc >= v_surf_div_v_esc_limit",
            v_surf_div_v_esc,
            lim,
            "v_surf_div_v_esc_limit",
        );
    } else if v_surf * 1.0e-5 >= ts.v_surf_kms_limit {
        outcome = compare_to_target(
            model,
            "v_surf_kms >= v_surf_kms_limit",
            v_surf * 1.0e-5,
            ts.v_surf_kms_limit,
            "v_surf_kms_limit",
        );
    } else if ts.stop_when_reach_this_cumulative_extra_heating > 0.0
        && model.aux.step_hist.cumulative_extra_heating
            >= ts.stop_when_reach_this_cumulative_extra_heating
    {
        outcome = compare_to_target(
            model,
            "cumulative_extra_heating >= limit",
            model.aux.step_hist.cumulative_extra_heating,
            ts.stop_when_reach_this_cumulative_extra_heating,
            "cumulative extra heating",
        );
    } else if c.stop_near_zams && lnuc_div_l >= c.lnuc_div_l_zams_limit {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from("Lnuc_div_L_zams_limit"),
            reason: String::from("Lnuc_div_L >= Lnuc_div_L_zams_limit"),
        };
    } else if let Some(phase_code) = match_stop_at_phase(model, phase) {
        outcome = LimitCheckOutcome::Terminate {
            code: String::from(phase_code),
            reason: format!("phase_of_evolution == {phase_code}"),
        };
    }

    // Hydro shock mass check (`do_one_utils.f90:1260-1265`, runs after `end if`
    // in upstream, so overrides `outcome` if triggered).
    if (c.u_flag || c.v_flag) && ts.shock_mass_upper_limit > 0.0 {
        let shock_mass = get_shock_mass_msun(model);
        if shock_mass >= ts.shock_mass_upper_limit {
            outcome = compare_to_target(
                model,
                "shock_mass >= shock_mass_upper_limit",
                shock_mass,
                ts.shock_mass_upper_limit,
                "shock_mass_upper_limit",
            );
        }
    }

    if outcome != LimitCheckOutcome::KeepGoing {
        return Ok(outcome);
    }

    // Abundance limits (`do_one_utils.f90:1269-1422`).
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &c.xa_central_lower_limit_species,
        &c.xa_central_lower_limit,
        false,
        "central",
        "xa_central_lower_limit",
        |m, j| center_avg_x_slot(m, Some(j)),
    )? {
        return Ok(res);
    }
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &c.xa_central_upper_limit_species,
        &c.xa_central_upper_limit,
        true,
        "central",
        "xa_central_upper_limit",
        |m, j| center_avg_x_slot(m, Some(j)),
    )? {
        return Ok(res);
    }
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &ts.xa_surface_lower_limit_species,
        &ts.xa_surface_lower_limit,
        false,
        "surface",
        "xa_surface_lower_limit",
        |m, j| Ok(surface_avg_x_slot(m, Some(j))),
    )? {
        return Ok(res);
    }
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &ts.xa_surface_upper_limit_species,
        &ts.xa_surface_upper_limit,
        true,
        "surface",
        "xa_surface_upper_limit",
        |m, j| Ok(surface_avg_x_slot(m, Some(j))),
    )? {
        return Ok(res);
    }
    let avg_dot_dq = |m: &StarModel, i: usize| -> Result<f64, StarError> {
        Ok((0..m.nz).map(|k| m.dq[k] * m.cell_xa(k)[i]).sum())
    };
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &ts.xa_average_lower_limit_species,
        &ts.xa_average_lower_limit,
        false,
        "average",
        "xa_average_lower_limit",
        avg_dot_dq,
    )? {
        return Ok(res);
    }
    if let Some(res) = check_xa_limits_block(
        model,
        catalog,
        &ts.xa_average_upper_limit_species,
        &ts.xa_average_upper_limit,
        true,
        "average",
        "xa_average_upper_limit",
        avg_dot_dq,
    )? {
        return Ok(res);
    }

    Ok(LimitCheckOutcome::KeepGoing)
}

fn match_stop_at_phase(model: &StarModel, phase: i32) -> Option<&'static str> {
    let c = &model.controls;
    let ts = &c.ts_stop;
    if ts.stop_at_phase_prems && phase == PHASE_PREMS {
        Some("phase_PreMS")
    } else if ts.stop_at_phase_zams && phase == PHASE_ZAMS {
        Some("phase_ZAMS")
    } else if ts.stop_at_phase_iams && phase == PHASE_IAMS {
        Some("phase_IAMS")
    } else if ts.stop_at_phase_tams && phase == PHASE_TAMS {
        Some("phase_TAMS")
    } else if ts.stop_at_phase_he_burn && phase == PHASE_HE_BURN {
        Some("phase_He_Burn")
    } else if ts.stop_at_phase_zacheb && phase == PHASE_ZACHEB {
        Some("phase_ZACHeB")
    } else if ts.stop_at_phase_tacheb && phase == PHASE_TACHEB {
        Some("phase_TACHeB")
    } else if c.stop_at_phase_tp_agb && phase == PHASE_TP_AGB {
        Some("phase_TP_AGB")
    } else if c.stop_at_phase_c_burn && phase == PHASE_C_BURN {
        Some("phase_C_Burn")
    } else if c.stop_at_phase_ne_burn && phase == PHASE_NE_BURN {
        Some("phase_Ne_Burn")
    } else if c.stop_at_phase_o_burn && phase == PHASE_O_BURN {
        Some("phase_O_Burn")
    } else if ts.stop_at_phase_si_burn && phase == PHASE_SI_BURN {
        Some("phase_Si_Burn")
    } else if ts.stop_at_phase_wdcs && phase == PHASE_WDCS {
        Some("phase_WDCS")
    } else {
        None
    }
}

/// Evaluates all MESA `26.4.1` stopping limits, target-hitting redos, velocity
/// retries, and evolutionary phase stops matching `do_check_limits` in
/// `star/private/do_one_utils.f90:565-1465`, updating
/// `model.aux.step_hist.phase_of_evolution`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `peak_burn_vconv_div_cs` exceeds
/// `0.75 * peak_burn_vconv_div_cs_limit` (reproducing upstream `mesa_error` at
/// `do_one_utils.f90:738-745`, `#264`).
pub fn do_check_limits(
    model: &mut StarModel,
    ctx: Option<&StepReportContext>,
    doing_first_model_of_run: bool,
) -> Result<LimitCheckOutcome, StarError> {
    let owned_ctx;
    let report_ctx = if let Some(existing) = ctx {
        existing
    } else {
        owned_ctx = StepReportContext::compute_checked(model)?;
        &owned_ctx
    };
    let phase = eval_phase_of_evolution_checked(
        model,
        report_ctx,
        doing_first_model_of_run,
    )?;
    model.aux.step_hist.phase_of_evolution = phase;
    eval_check_limits_core(model, report_ctx, phase)
}

/// Evaluates all built-in `&controls` stopping limits on `model`
/// (`star/private/do_one_utils.f90:565-1465`), returning the full
/// [`LimitCheckOutcome`] (`KeepGoing`, `Redo`, `Retry`, or `Terminate`) without
/// suppressing non-terminating outcomes.
///
/// # Errors
/// Returns [`StarError`] if a fatal upstream condition triggers (such as
/// `peak_burn_vconv_div_cs > 0.75 * peak_burn_vconv_div_cs_limit`, `#264`).
pub fn check_termination_limits(
    model: &StarModel,
) -> Result<LimitCheckOutcome, StarError> {
    check_termination_limits_with_history(model, None)
}

/// Evaluates all built-in `&controls` stopping limits on `model`, delegating to
/// the canonical `do_check_limits` cascade and preserving `Redo`, `Retry`,
/// `Terminate`, and error outcomes verbatim (`star/private/do_one_utils.f90`).
///
/// # Errors
/// Returns [`StarError`] if a fatal upstream condition triggers (such as
/// `peak_burn_vconv_div_cs > 0.75 * peak_burn_vconv_div_cs_limit`, `#264`).
pub fn check_termination_limits_with_history(
    model: &StarModel,
    _cached_hr: Option<&HistoryRow>,
) -> Result<LimitCheckOutcome, StarError> {
    if model.nz == 0 {
        return Ok(LimitCheckOutcome::KeepGoing);
    }
    let ctx = StepReportContext::compute_checked(model)?;
    let phase = eval_phase_of_evolution_checked(model, &ctx, false)?;
    eval_check_limits_core(model, &ctx, phase)
}
