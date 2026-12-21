// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of `binary/private/binary_ctrls_io.f90`
//! (`write_binary_controls`, `get_binary_control`, `set_binary_control`),
//! `binary/private/binary_job_ctrls_io.f90` (`do_write_binary_job`,
//! `get_binary_job`, `set_binary_job`), and `binary/public/binary_lib.f90`
//! (`binary_get_control_namelist`, `binary_set_control_namelist`,
//! `binary_get_star_job_namelist`, `binary_set_star_job_namelist`).

use std::fmt::Write as _;
use std::fs;
use std::io::Write;
use std::path::Path;

use spyres_schema::{parse_namelist_text, ControlValue};
use spyres_star::StarError;

use crate::inlist::controls::BinaryInlistControls;
use crate::system::system::BinarySystem;

fn fmt_logical(v: bool) -> &'static str {
    if v {
        ".true."
    } else {
        ".false."
    }
}

fn fmt_f64(v: f64) -> String {
    if v == 0.0 {
        String::from("0.0d0")
    } else {
        format!("{v:.16e}").replace('e', "d")
    }
}

fn parse_namelist_value(
    group: &str,
    name: &str,
    val: &str,
) -> Result<(String, Option<String>, ControlValue), StarError> {
    let snippet = format!("&{group} {name} = {val} /");
    let blocks = parse_namelist_text(&snippet).map_err(|e| {
        StarError::InvalidInput(format!("failed parsing {group} {name}: {e}"))
    })?;
    let block = blocks.first().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "empty namelist parsed for {group} {name}"
        ))
    })?;
    let assign = block.assignments.first().ok_or_else(|| {
        StarError::InvalidInput(format!(
            "missing assignment for {group} {name}"
        ))
    })?;
    Ok((
        assign.name.to_ascii_lowercase(),
        assign.subscript.clone(),
        assign.value.clone(),
    ))
}

fn expect_bool(v: ControlValue, name: &str) -> Result<bool, StarError> {
    match v {
        ControlValue::Logical(b) => Ok(b),
        other => Err(StarError::InvalidInput(format!(
            "expected logical for {name}, got {other:?}"
        ))),
    }
}

fn expect_i64(v: ControlValue, name: &str) -> Result<i64, StarError> {
    match v {
        ControlValue::Integer(i) => Ok(i),
        other => Err(StarError::InvalidInput(format!(
            "expected integer for {name}, got {other:?}"
        ))),
    }
}

fn expect_f64(v: ControlValue, name: &str) -> Result<f64, StarError> {
    match v {
        ControlValue::Float(f) => Ok(f),
        ControlValue::Integer(i) => Ok(i as f64),
        other => Err(StarError::InvalidInput(format!(
            "expected real for {name}, got {other:?}"
        ))),
    }
}

fn expect_string(v: ControlValue, name: &str) -> Result<String, StarError> {
    match v {
        ControlValue::String(s) => Ok(s.trim().to_string()),
        other => Err(StarError::InvalidInput(format!(
            "expected string for {name}, got {other:?}"
        ))),
    }
}

macro_rules! for_each_binary_job_field {
    ($ctrl:expr, $cb:ident) => {
        $cb!(
            $ctrl,
            str,
            "binary_history_columns_file",
            binary_history_columns_file
        );
        $cb!($ctrl, bool, "evolve_both_stars", evolve_both_stars);
        $cb!(
            $ctrl,
            bool,
            "change_initial_ignore_rlof_flag",
            change_initial_ignore_rlof_flag
        );
        $cb!(
            $ctrl,
            bool,
            "change_ignore_rlof_flag",
            change_ignore_rlof_flag
        );
        $cb!($ctrl, bool, "new_ignore_rlof_flag", new_ignore_rlof_flag);
        $cb!($ctrl, bool, "change_point_mass_i", change_point_mass_i);
        $cb!(
            $ctrl,
            bool,
            "change_initial_point_mass_i",
            change_initial_point_mass_i
        );
        $cb!($ctrl, i64, "new_point_mass_i", new_point_mass_i);
        $cb!($ctrl, bool, "change_m1", change_m1);
        $cb!($ctrl, bool, "change_initial_m1", change_initial_m1);
        $cb!($ctrl, f64, "new_m1", new_m1);
        $cb!($ctrl, bool, "change_m2", change_m2);
        $cb!($ctrl, bool, "change_initial_m2", change_initial_m2);
        $cb!($ctrl, f64, "new_m2", new_m2);
        $cb!(
            $ctrl,
            bool,
            "change_separation_eccentricity",
            change_separation_eccentricity
        );
        $cb!(
            $ctrl,
            bool,
            "change_initial_separation_eccentricity",
            change_initial_separation_eccentricity
        );
        $cb!(
            $ctrl,
            bool,
            "change_period_eccentricity",
            change_period_eccentricity
        );
        $cb!(
            $ctrl,
            bool,
            "change_initial_period_eccentricity",
            change_initial_period_eccentricity
        );
        $cb!($ctrl, f64, "new_separation", new_separation);
        $cb!($ctrl, f64, "new_period", new_period);
        $cb!($ctrl, f64, "new_eccentricity", new_eccentricity);
        $cb!(
            $ctrl,
            bool,
            "change_model_twins_flag",
            change_model_twins_flag
        );
        $cb!(
            $ctrl,
            bool,
            "change_initial_model_twins_flag",
            change_initial_model_twins_flag
        );
        $cb!($ctrl, bool, "new_model_twins_flag", new_model_twins_flag);
        $cb!(
            $ctrl,
            bool,
            "show_binary_log_description_at_start",
            show_binary_log_description_at_start
        );
        $cb!($ctrl, bool, "warn_binary_extra", warn_binary_extra);
        $cb!(
            $ctrl,
            bool,
            "relax_primary_to_th_eq",
            relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            f64,
            "log_Lnuc_div_L_for_relax_primary_to_th_eq",
            log_lnuc_div_l_for_relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            f64,
            "min_age_for_relax_primary_to_th_eq",
            min_age_for_relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            i64,
            "max_steps_for_relax_primary_to_th_eq",
            max_steps_for_relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            bool,
            "no_history_during_relax_primary_to_th_eq",
            no_history_during_relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            bool,
            "reset_age_for_relax_primary_to_th_eq",
            reset_age_for_relax_primary_to_th_eq
        );
        $cb!(
            $ctrl,
            f64,
            "tsync_for_relax_primary_to_th_eq",
            tsync_for_relax_primary_to_th_eq
        );
        $cb!($ctrl, bool, "pgbinary_flag", pgbinary_flag);
    };
}

macro_rules! for_each_binary_control_field {
    ($ctrl:expr, $cb:ident) => {
        $cb!($ctrl, str, "log_directory", log_directory);
        $cb!($ctrl, str, "history_name", history_name);
        $cb!($ctrl, usize, "history_interval", history_interval);
        $cb!(
            $ctrl,
            bool,
            "append_to_star_history",
            append_to_star_history
        );
        $cb!($ctrl, f64, "m1", m1_msun);
        $cb!($ctrl, f64, "m2", m2_msun);
        $cb!($ctrl, f64, "initial_period_in_days", initial_period_in_days);
        $cb!(
            $ctrl,
            f64,
            "initial_separation_in_Rsuns",
            initial_separation_in_rsuns
        );
        $cb!($ctrl, f64, "initial_eccentricity", initial_eccentricity);
        $cb!($ctrl, f64, "min_eccentricity", min_eccentricity);
        $cb!($ctrl, f64, "max_eccentricity", max_eccentricity);
        $cb!($ctrl, f64, "max_abs_edot_tidal", max_abs_edot_tidal);
        $cb!($ctrl, f64, "initial_bh_spin", initial_bh_spin);
        $cb!($ctrl, bool, "keep_donor_fixed", keep_donor_fixed);
        $cb!(
            $ctrl,
            f64,
            "mdot_limit_donor_switch",
            mdot_limit_donor_switch
        );
        $cb!($ctrl, str, "mdot_scheme", mdot_scheme);
        $cb!($ctrl, i64, "max_tries_to_achieve", max_tries_to_achieve);
        $cb!($ctrl, str, "solver_type", solver_type);
        $cb!(
            $ctrl,
            f64,
            "implicit_scheme_tolerance",
            implicit_scheme_tolerance
        );
        $cb!(
            $ctrl,
            f64,
            "implicit_scheme_tiny_factor",
            implicit_scheme_tiny_factor
        );
        $cb!($ctrl, f64, "initial_change_factor", initial_change_factor);
        $cb!($ctrl, f64, "change_factor_fraction", change_factor_fraction);
        $cb!($ctrl, f64, "implicit_lambda", implicit_lambda);
        $cb!($ctrl, f64, "max_change_factor", max_change_factor);
        $cb!($ctrl, f64, "min_change_factor", min_change_factor);
        $cb!(
            $ctrl,
            i64,
            "num_tries_for_increase_change_factor",
            num_tries_for_increase_change_factor
        );
        $cb!($ctrl, f64, "change_factor_increase", change_factor_increase);
        $cb!(
            $ctrl,
            bool,
            "report_rlo_solver_progress",
            report_rlo_solver_progress
        );
        $cb!($ctrl, f64, "roche_min_mdot", roche_min_mdot);
        $cb!($ctrl, f64, "min_mdot_for_implicit", min_mdot_for_implicit);
        $cb!($ctrl, f64, "max_implicit_abs_mdot", max_implicit_abs_mdot);
        $cb!($ctrl, f64, "starting_mdot", starting_mdot);
        $cb!($ctrl, f64, "cur_mdot_frac", cur_mdot_frac);
        $cb!($ctrl, f64, "max_explicit_abs_mdot", max_explicit_abs_mdot);
        $cb!(
            $ctrl,
            f64,
            "accretor_overflow_terminate",
            accretor_overflow_terminate
        );
        $cb!(
            $ctrl,
            bool,
            "terminate_if_initial_overflow",
            terminate_if_initial_overflow
        );
        $cb!(
            $ctrl,
            bool,
            "terminate_if_L2_overflow",
            terminate_if_l2_overflow
        );
        $cb!($ctrl, f64, "mass_transfer_alpha", mass_transfer_alpha);
        $cb!($ctrl, f64, "mass_transfer_beta", mass_transfer_beta);
        $cb!($ctrl, f64, "mass_transfer_delta", mass_transfer_delta);
        $cb!($ctrl, f64, "mass_transfer_gamma", mass_transfer_gamma);
        $cb!(
            $ctrl,
            bool,
            "limit_retention_by_mdot_edd",
            limit_retention_by_mdot_edd
        );
        $cb!(
            $ctrl,
            bool,
            "use_es_opacity_for_mdot_edd",
            use_es_opacity_for_mdot_edd
        );
        $cb!(
            $ctrl,
            f64,
            "use_this_for_mdot_edd_eta",
            use_this_for_mdot_edd_eta
        );
        $cb!(
            $ctrl,
            bool,
            "use_radiation_corrected_transfer_rate",
            use_radiation_corrected_transfer_rate
        );
        $cb!($ctrl, f64, "use_this_for_mdot_edd", use_this_for_mdot_edd);
        $cb!($ctrl, bool, "do_enhance_wind_1", do_enhance_wind_1);
        $cb!($ctrl, bool, "do_enhance_wind_2", do_enhance_wind_2);
        $cb!($ctrl, f64, "tout_B_wind_1", tout_b_wind_1);
        $cb!($ctrl, f64, "tout_B_wind_2", tout_b_wind_2);
        $cb!(
            $ctrl,
            bool,
            "do_wind_mass_transfer_1",
            do_wind_mass_transfer_1
        );
        $cb!(
            $ctrl,
            bool,
            "do_wind_mass_transfer_2",
            do_wind_mass_transfer_2
        );
        $cb!($ctrl, f64, "wind_BH_alpha_1", wind_bh_alpha_1);
        $cb!($ctrl, f64, "wind_BH_beta_1", wind_bh_beta_1);
        $cb!(
            $ctrl,
            f64,
            "max_wind_transfer_fraction_1",
            max_wind_transfer_fraction_1
        );
        $cb!($ctrl, f64, "wind_BH_alpha_2", wind_bh_alpha_2);
        $cb!($ctrl, f64, "wind_BH_beta_2", wind_bh_beta_2);
        $cb!(
            $ctrl,
            f64,
            "max_wind_transfer_fraction_2",
            max_wind_transfer_fraction_2
        );
        $cb!($ctrl, bool, "do_jdot_gr", do_jdot_gr);
        $cb!($ctrl, bool, "do_jdot_ml", do_jdot_ml);
        $cb!($ctrl, bool, "do_jdot_ls", do_jdot_ls);
        $cb!($ctrl, bool, "do_jdot_missing_wind", do_jdot_missing_wind);
        $cb!($ctrl, bool, "do_jdot_mb", do_jdot_mb);
        $cb!($ctrl, bool, "include_accretor_mb", include_accretor_mb);
        $cb!($ctrl, f64, "magnetic_braking_gamma", magnetic_braking_gamma);
        $cb!($ctrl, bool, "keep_mb_on", keep_mb_on);
        $cb!($ctrl, f64, "jdot_mb_min_qconv_env", jdot_mb_min_qconv_env);
        $cb!($ctrl, f64, "jdot_mb_max_qconv_env", jdot_mb_max_qconv_env);
        $cb!($ctrl, f64, "jdot_mb_max_qconv_core", jdot_mb_max_qconv_core);
        $cb!(
            $ctrl,
            f64,
            "jdot_mb_qlim_for_check_rad_core",
            jdot_mb_qlim_for_check_rad_core
        );
        $cb!(
            $ctrl,
            f64,
            "jdot_mb_qlim_for_check_conv_env",
            jdot_mb_qlim_for_check_conv_env
        );
        $cb!(
            $ctrl,
            bool,
            "jdot_mb_scale_for_low_qconv_env",
            jdot_mb_scale_for_low_qconv_env
        );
        $cb!(
            $ctrl,
            f64,
            "jdot_mb_mass_frac_for_scale",
            jdot_mb_mass_frac_for_scale
        );
        $cb!($ctrl, f64, "jdot_multiplier", jdot_multiplier);
        $cb!($ctrl, bool, "do_j_accretion", do_j_accretion);
        $cb!($ctrl, bool, "do_tidal_sync", do_tidal_sync);
        $cb!($ctrl, str, "sync_type_1", sync_type_1);
        $cb!($ctrl, str, "sync_type_2", sync_type_2);
        $cb!($ctrl, str, "sync_mode_1", sync_mode_1);
        $cb!($ctrl, str, "sync_mode_2", sync_mode_2);
        $cb!($ctrl, f64, "Ftid_1", ftid_1);
        $cb!($ctrl, f64, "Ftid_2", ftid_2);
        $cb!(
            $ctrl,
            bool,
            "do_initial_orbit_sync_1",
            do_initial_orbit_sync_1
        );
        $cb!(
            $ctrl,
            bool,
            "do_initial_orbit_sync_2",
            do_initial_orbit_sync_2
        );
        $cb!($ctrl, f64, "tidal_reduction", tidal_reduction);
        $cb!($ctrl, bool, "do_tidal_circ", do_tidal_circ);
        $cb!($ctrl, str, "circ_type_1", circ_type_1);
        $cb!($ctrl, str, "circ_type_2", circ_type_2);
        $cb!(
            $ctrl,
            bool,
            "use_eccentricity_enhancement",
            use_eccentricity_enhancement
        );
        $cb!($ctrl, f64, "max_abs_edot_enhance", max_abs_edot_enhance);
        $cb!($ctrl, usize, "anomaly_steps", anomaly_steps);
        $cb!($ctrl, bool, "use_tidal_deformation", use_tidal_deformation);
        $cb!(
            $ctrl,
            f64,
            "f_sync_switch_from_rot_defor",
            f_sync_switch_from_rot_defor
        );
        $cb!($ctrl, f64, "f_sync_switch_width", f_sync_switch_width);
        $cb!($ctrl, f64, "f_sync_switch_lim", f_sync_switch_lim);
        $cb!($ctrl, f64, "time_delta_coeff", time_delta_coeff);
        $cb!($ctrl, f64, "fm", fm);
        $cb!($ctrl, f64, "fm_hard", fm_hard);
        $cb!($ctrl, f64, "fm_limit", fm_limit);
        $cb!($ctrl, f64, "fr", fr);
        $cb!($ctrl, f64, "fr_hard", fr_hard);
        $cb!($ctrl, f64, "fr_limit", fr_limit);
        $cb!($ctrl, f64, "fr_dt_limit", fr_dt_limit);
        $cb!($ctrl, f64, "fj", fj);
        $cb!($ctrl, f64, "fj_hard", fj_hard);
        $cb!($ctrl, f64, "fa", fa);
        $cb!($ctrl, f64, "fa_hard", fa_hard);
        $cb!($ctrl, f64, "fe", fe);
        $cb!($ctrl, f64, "fe_hard", fe_hard);
        $cb!($ctrl, f64, "fe_limit", fe_limit);
        $cb!($ctrl, f64, "fdm", fdm);
        $cb!($ctrl, f64, "fdm_hard", fdm_hard);
        $cb!($ctrl, f64, "dt_softening_factor", dt_softening_factor);
        $cb!(
            $ctrl,
            f64,
            "dt_reduction_factor_for_j",
            dt_reduction_factor_for_j
        );
        $cb!($ctrl, f64, "varcontrol_case_a", varcontrol_case_a);
        $cb!($ctrl, f64, "varcontrol_case_b", varcontrol_case_b);
        $cb!($ctrl, f64, "varcontrol_ms", varcontrol_ms);
        $cb!($ctrl, f64, "varcontrol_post_ms", varcontrol_post_ms);
        $cb!(
            $ctrl,
            bool,
            "accretion_powered_irradiation",
            accretion_powered_irradiation
        );
        $cb!(
            $ctrl,
            f64,
            "col_depth_for_eps_extra",
            col_depth_for_eps_extra
        );
        $cb!(
            $ctrl,
            bool,
            "use_accretor_luminosity_for_irrad",
            use_accretor_luminosity_for_irrad
        );
        $cb!(
            $ctrl,
            f64,
            "irrad_flux_at_std_distance",
            irrad_flux_at_std_distance
        );
        $cb!(
            $ctrl,
            f64,
            "std_distance_for_irradiation",
            std_distance_for_irradiation
        );
        $cb!($ctrl, f64, "max_F_irr", max_f_irr);
        $cb!(
            $ctrl,
            bool,
            "CE_begin_at_max_implicit_abs_mdot",
            ce_begin_at_max_implicit_abs_mdot
        );
        $cb!(
            $ctrl,
            bool,
            "use_other_check_implicit_rlo",
            use_other_check_implicit_rlo
        );
        $cb!(
            $ctrl,
            bool,
            "use_other_implicit_function_to_solve",
            use_other_implicit_function_to_solve
        );
        $cb!($ctrl, bool, "use_other_rlo_mdot", use_other_rlo_mdot);
        $cb!(
            $ctrl,
            bool,
            "use_other_adjust_mdots",
            use_other_adjust_mdots
        );
        $cb!($ctrl, bool, "use_other_mdot_edd", use_other_mdot_edd);
        $cb!(
            $ctrl,
            bool,
            "use_other_accreted_material_j",
            use_other_accreted_material_j
        );
        $cb!($ctrl, str, "history_dbl_format", history_dbl_format);
        $cb!($ctrl, str, "history_int_format", history_int_format);
        $cb!($ctrl, str, "history_txt_format", history_txt_format);
        $cb!($ctrl, i64, "terminal_interval", terminal_interval);
        $cb!($ctrl, i64, "write_header_frequency", write_header_frequency);
        $cb!(
            $ctrl,
            str,
            "extra_binary_terminal_output_file",
            extra_binary_terminal_output_file
        );
        $cb!($ctrl, f64, "CE_alpha", ce_alpha);
        $cb!($ctrl, f64, "CE_alpha_th", ce_alpha_th);
        $cb!($ctrl, f64, "CE_alpha_core", ce_alpha_core);
        $cb!($ctrl, f64, "CE_mass_loss_rate_high", ce_mass_loss_rate_high);
        $cb!($ctrl, f64, "CE_mass_loss_rate_low", ce_mass_loss_rate_low);
        $cb!(
            $ctrl,
            f64,
            "CE_rel_rlo_for_detachment",
            ce_rel_rlo_for_detachment
        );
        $cb!(
            $ctrl,
            f64,
            "CE_years_detached_to_terminate",
            ce_years_detached_to_terminate
        );
        $cb!(
            $ctrl,
            f64,
            "CE_xa_diff_to_terminate",
            ce_xa_diff_to_terminate
        );
        $cb!(
            $ctrl,
            bool,
            "CE_terminate_when_core_overflows",
            ce_terminate_when_core_overflows
        );
        $cb!(
            $ctrl,
            f64,
            "CE_min_period_in_minutes",
            ce_min_period_in_minutes
        );
        $cb!(
            $ctrl,
            f64,
            "CE_energy_factor_HII_toHI",
            ce_energy_factor_hii_tohi
        );
        $cb!(
            $ctrl,
            f64,
            "CE_energy_factor_HeII_toHeI",
            ce_energy_factor_heii_tohei
        );
        $cb!(
            $ctrl,
            f64,
            "CE_energy_factor_HeIII_toHeII",
            ce_energy_factor_heiii_toheii
        );
        $cb!($ctrl, f64, "CE_energy_factor_H2", ce_energy_factor_h2);
        $cb!($ctrl, f64, "CE_fixed_lambda", ce_fixed_lambda);
        $cb!($ctrl, bool, "use_other_tsync", use_other_tsync);
        $cb!(
            $ctrl,
            bool,
            "use_other_sync_spin_to_orbit",
            use_other_sync_spin_to_orbit
        );
        $cb!(
            $ctrl,
            bool,
            "use_other_binary_wind_transfer",
            use_other_binary_wind_transfer
        );
        $cb!($ctrl, bool, "use_other_edot_tidal", use_other_edot_tidal);
        $cb!(
            $ctrl,
            bool,
            "use_other_edot_enhance",
            use_other_edot_enhance
        );
        $cb!($ctrl, bool, "use_other_extra_edot", use_other_extra_edot);
        $cb!($ctrl, bool, "use_other_CE_init", use_other_ce_init);
        $cb!($ctrl, bool, "use_other_CE_rlo_mdot", use_other_ce_rlo_mdot);
        $cb!(
            $ctrl,
            bool,
            "use_other_CE_binary_evolve_step",
            use_other_ce_binary_evolve_step
        );
        $cb!(
            $ctrl,
            bool,
            "use_other_CE_binary_finish_step",
            use_other_ce_binary_finish_step
        );
    };
}

/// Formats the `&binary_controls` namelist block and writes it to `writer`
/// (`write_binary_controls`, `binary/private/binary_ctrls_io.f90:747-751`).
///
/// # Errors
/// Returns [`StarError::IoError`] if writing to `writer` fails.
pub fn write_binary_controls(
    ctrl: &BinaryInlistControls,
    writer: &mut impl Write,
) -> Result<(), StarError> {
    let mut out = String::from("&binary_controls\n");
    macro_rules! emit_field {
        ($c:expr, str, $name:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = '{}'", $name, $c.$field);
        };
        ($c:expr, bool, $name:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $name, fmt_logical($c.$field));
        };
        ($c:expr, i64, $name:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $name, $c.$field);
        };
        ($c:expr, usize, $name:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $name, $c.$field);
        };
        ($c:expr, f64, $name:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $name, fmt_f64($c.$field));
        };
    }
    for_each_binary_control_field!(ctrl, emit_field);
    out.push_str("/\n");
    writer.write_all(out.as_bytes()).map_err(|e| {
        StarError::IoError(format!("write_binary_controls failed: {e}"))
    })
}

/// Looks up the serialized string value of a `&binary_controls` parameter
/// case-insensitively (`get_binary_control`,
/// `binary/private/binary_ctrls_io.f90:754-796`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `name` does not match any supported
/// `&binary_controls` field.
pub fn get_binary_control(
    ctrl: &BinaryInlistControls,
    name: &str,
) -> Result<String, StarError> {
    let key = name.trim().to_ascii_lowercase();
    macro_rules! get_field {
        ($c:expr, str, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok($c.$field.clone());
            }
        };
        ($c:expr, bool, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok(String::from(fmt_logical($c.$field)));
            }
        };
        ($c:expr, i64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok($c.$field.to_string());
            }
        };
        ($c:expr, usize, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok($c.$field.to_string());
            }
        };
        ($c:expr, f64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok(fmt_f64($c.$field));
            }
        };
    }
    for_each_binary_control_field!(ctrl, get_field);
    Err(StarError::InvalidInput(format!(
        "get_binary_control: unknown control '{name}'"
    )))
}

/// Parses and applies one `&binary_controls <name> = <val> /` assignment onto
/// `ctrl` (`set_binary_control`,
/// `binary/private/binary_ctrls_io.f90:798-818`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if parsing fails, the value type does
/// not match the control, or `name` is unknown.
pub fn set_binary_control(
    ctrl: &mut BinaryInlistControls,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let (key, _sub, parsed) =
        parse_namelist_value("binary_controls", name, val)?;
    macro_rules! set_field {
        ($c:expr, str, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_string(parsed, $n)?;
                return Ok(());
            }
        };
        ($c:expr, bool, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_bool(parsed, $n)?;
                return Ok(());
            }
        };
        ($c:expr, i64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_i64(parsed, $n)?;
                return Ok(());
            }
        };
        ($c:expr, usize, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                let iv = expect_i64(parsed, $n)?;
                let min_v = if $n == "anomaly_steps" { 2 } else { 0 };
                if iv < min_v {
                    return Err(StarError::InvalidInput(format!(
                        "set_binary_control: {} must be >= {min_v}, got {iv}",
                        $n
                    )));
                }
                $c.$field = iv as usize;
                return Ok(());
            }
        };
        ($c:expr, f64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_f64(parsed, $n)?;
                return Ok(());
            }
        };
    }
    for_each_binary_control_field!(ctrl, set_field);
    Err(StarError::InvalidInput(format!(
        "set_binary_control: unknown control '{name}'"
    )))
}

/// Writes the `&binary_job` namelist block to `filename`
/// (`do_write_binary_job`, `binary/private/binary_job_ctrls_io.f90:245-260`).
///
/// # Errors
/// Returns [`StarError::IoError`] if writing `filename` fails.
pub fn do_write_binary_job(
    ctrl: &BinaryInlistControls,
    filename: &Path,
) -> Result<(), StarError> {
    let mut out = String::from("&binary_job\n");
    let _ = writeln!(out, "  inlist_names(1) = '{}'", ctrl.inlist_names[0]);
    let _ = writeln!(out, "  inlist_names(2) = '{}'", ctrl.inlist_names[1]);
    macro_rules! emit_job {
        ($c:expr, str, $n:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = '{}'", $n, $c.$field);
        };
        ($c:expr, bool, $n:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $n, fmt_logical($c.$field));
        };
        ($c:expr, i64, $n:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $n, $c.$field);
        };
        ($c:expr, f64, $n:literal, $field:ident) => {
            let _ = writeln!(out, "  {} = {}", $n, fmt_f64($c.$field));
        };
    }
    for_each_binary_job_field!(ctrl, emit_job);
    out.push_str("/\n");
    fs::write(filename, out).map_err(|e| {
        StarError::IoError(format!(
            "failed to open {}: {e}",
            filename.display()
        ))
    })
}

/// Looks up the serialized string value of a `&binary_job` parameter
/// case-insensitively (`get_binary_job`,
/// `binary/private/binary_job_ctrls_io.f90:263-305`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `name` is unknown.
pub fn get_binary_job(
    ctrl: &BinaryInlistControls,
    name: &str,
) -> Result<String, StarError> {
    let key = name.trim().to_ascii_lowercase();
    if key == "inlist_names(1)" || key == "inlist_names" {
        return Ok(ctrl.inlist_names[0].clone());
    }
    if key == "inlist_names(2)" {
        return Ok(ctrl.inlist_names[1].clone());
    }
    macro_rules! get_job {
        ($c:expr, str, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok($c.$field.clone());
            }
        };
        ($c:expr, bool, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok(String::from(fmt_logical($c.$field)));
            }
        };
        ($c:expr, i64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok($c.$field.to_string());
            }
        };
        ($c:expr, f64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                return Ok(fmt_f64($c.$field));
            }
        };
    }
    for_each_binary_job_field!(ctrl, get_job);
    Err(StarError::InvalidInput(format!(
        "get_binary_job: unknown binary_job parameter '{name}'"
    )))
}

/// Parses and applies one `&binary_job <name> = <val> /` assignment onto `ctrl`
/// (`set_binary_job`, `binary/private/binary_job_ctrls_io.f90:307-327`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if parsing fails, `new_point_mass_i`
/// lies outside `0..=2`, subscript is invalid, or `name` is unknown.
pub fn set_binary_job(
    ctrl: &mut BinaryInlistControls,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let (key, sub, parsed) = parse_namelist_value("binary_job", name, val)?;
    if key == "inlist_names" {
        let s = expect_string(parsed, "inlist_names")?;
        let idx = match sub {
            None => 1_usize,
            Some(ref raw) => raw.trim().parse::<usize>().map_err(|_| {
                StarError::InvalidInput(format!(
                    "invalid subscript '({raw})' for inlist_names"
                ))
            })?,
        };
        if !(1..=2).contains(&idx) {
            return Err(StarError::InvalidInput(format!(
                "inlist_names subscript {idx} out of range 1..=2"
            )));
        }
        ctrl.inlist_names[idx - 1] = s;
        return Ok(());
    }
    macro_rules! set_job {
        ($c:expr, str, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_string(parsed, $n)?;
                return Ok(());
            }
        };
        ($c:expr, bool, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_bool(parsed, $n)?;
                return Ok(());
            }
        };
        ($c:expr, i64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                let iv = expect_i64(parsed, $n)?;
                if $n == "new_point_mass_i" && !(0..=2).contains(&iv) {
                    return Err(StarError::InvalidInput(format!(
                        "invalid '&binary_job::new_point_mass_i' = {iv}"
                    )));
                }
                $c.$field = iv;
                return Ok(());
            }
        };
        ($c:expr, f64, $n:literal, $field:ident) => {
            if key == $n.to_ascii_lowercase() {
                $c.$field = expect_f64(parsed, $n)?;
                return Ok(());
            }
        };
    }
    for_each_binary_job_field!(ctrl, set_job);
    Err(StarError::InvalidInput(format!(
        "set_binary_job: unknown binary_job parameter '{name}'"
    )))
}

/// Reads a `&binary_controls` entry on `sys`
/// (`binary_get_control_namelist`, `binary/public/binary_lib.f90:165-179`).
///
/// # Errors
/// Propagates [`get_binary_control`].
pub fn binary_get_control_namelist(
    sys: &BinarySystem,
    name: &str,
) -> Result<String, StarError> {
    get_binary_control(&sys.controls, name)
}

fn split_namelist_key(name: &str) -> (&str, Option<&str>) {
    let trimmed = name.trim();
    if let Some(open) = trimmed.find('(') {
        if let Some(close) = trimmed.rfind(')') {
            if close > open {
                return (
                    trimmed[..open].trim(),
                    Some(trimmed[open + 1..close].trim()),
                );
            }
        }
    }
    (trimmed, None)
}

/// Sets a `&binary_controls` entry on `sys`
/// (`binary_set_control_namelist`, `binary/public/binary_lib.f90:181-195`).
///
/// # Errors
/// Propagates [`set_binary_control`].
pub fn binary_set_control_namelist(
    sys: &mut BinarySystem,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let mut probe = sys.controls.get().clone();
    set_binary_control(&mut probe, name, val)?;
    let old_val = get_binary_control(&sys.controls, name)
        .ok()
        .map(spyres_schema::provenance::ProvenanceValue::String);
    let (key, subscript) = split_namelist_key(name);
    let mn = i64::try_from(sys.model_number).ok();
    sys.controls
        .apply_override(
            spyres_schema::provenance::WriteRecord {
                kind: spyres_schema::provenance::WriteKind::ExplicitOverride,
                namelist: "binary_controls",
                key,
                subscript,
                old_value: old_val,
                value: spyres_schema::provenance::ProvenanceValue::String(
                    val.to_owned(),
                ),
                model_number: mn,
                source: spyres_schema::provenance::SourceLocation::new(
                    "binary_lib:binary_set_control_namelist",
                    None,
                    "binary_controls",
                ),
                reason: Some("binary_lib namelist setter"),
                actor: Some("binary_lib:binary_set_control_namelist"),
                site_id: None,
            },
            |ctrl| {
                set_binary_control(ctrl, name, val).map_err(|e| {
                    spyres_schema::provenance::OverrideError::ValidationFailed {
                        message: e.to_string(),
                    }
                })
            },
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))
}

/// Reads a `&binary_job` entry on `sys`
/// (`binary_get_star_job_namelist`, `binary/public/binary_lib.f90:198-212`).
///
/// # Errors
/// Propagates [`get_binary_job`].
pub fn binary_get_star_job_namelist(
    sys: &BinarySystem,
    name: &str,
) -> Result<String, StarError> {
    get_binary_job(&sys.controls, name)
}

/// Sets a `&binary_job` entry on `sys`
/// (`binary_set_star_job_namelist`, `binary/public/binary_lib.f90:214-228`).
///
/// # Errors
/// Propagates [`set_binary_job`].
pub fn binary_set_star_job_namelist(
    sys: &mut BinarySystem,
    name: &str,
    val: &str,
) -> Result<(), StarError> {
    let mut probe = sys.controls.get().clone();
    set_binary_job(&mut probe, name, val)?;
    let old_val = get_binary_job(&sys.controls, name)
        .ok()
        .map(spyres_schema::provenance::ProvenanceValue::String);
    let (key, subscript) = split_namelist_key(name);
    let mn = i64::try_from(sys.model_number).ok();
    sys.controls
        .apply_override(
            spyres_schema::provenance::WriteRecord {
                kind: spyres_schema::provenance::WriteKind::ExplicitOverride,
                namelist: "binary_job",
                key,
                subscript,
                old_value: old_val,
                value: spyres_schema::provenance::ProvenanceValue::String(
                    val.to_owned(),
                ),
                model_number: mn,
                source: spyres_schema::provenance::SourceLocation::new(
                    "binary_lib:binary_set_star_job_namelist",
                    None,
                    "binary_job",
                ),
                reason: Some("binary_lib namelist setter"),
                actor: Some("binary_lib:binary_set_star_job_namelist"),
                site_id: None,
            },
            |ctrl| {
                set_binary_job(ctrl, name, val).map_err(|e| {
                    spyres_schema::provenance::OverrideError::ValidationFailed {
                        message: e.to_string(),
                    }
                })
            },
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))
}

#[cfg(test)]
mod tests {
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        binary_get_control_namelist, binary_get_star_job_namelist,
        binary_set_control_namelist, binary_set_star_job_namelist,
        do_write_binary_job, get_binary_control, get_binary_job,
        write_binary_controls,
    };
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_binary_namelist_io_and_lib() {
        let mut donor = load_zams_model(
            StarControls {
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        let mut sys =
            BinarySystem::new_point_mass(donor, 1.0, 5.0, 0.0, false, 0.0);

        let mut buf = Vec::new();
        write_binary_controls(&sys.controls, &mut buf).unwrap();
        let nml = String::from_utf8(buf).unwrap();
        assert!(nml.contains("&binary_controls"));
        assert!(nml.contains("mdot_scheme"));

        binary_set_control_namelist(&mut sys, "m1", "2.5d0").unwrap();
        assert!((sys.controls.m1_msun - 2.5).abs() < 1.0e-15);
        assert!(get_binary_control(&sys.controls, "M1")
            .unwrap()
            .starts_with("2.5"));

        binary_set_control_namelist(&mut sys, "do_jdot_gr", ".false.").unwrap();
        assert_eq!(
            binary_get_control_namelist(&sys, "do_jdot_gr").unwrap(),
            ".false."
        );

        binary_set_star_job_namelist(&mut sys, "evolve_both_stars", ".true.")
            .unwrap();
        assert_eq!(
            get_binary_job(&sys.controls, "evolve_both_stars").unwrap(),
            ".true."
        );
        binary_set_star_job_namelist(
            &mut sys,
            "inlist_names(2)",
            "'inlist_acc'",
        )
        .unwrap();
        assert_eq!(
            binary_get_star_job_namelist(&sys, "inlist_names(2)").unwrap(),
            "inlist_acc"
        );

        let tmp = std::env::temp_dir().join("spyres_binary_job_smoke.nml");
        do_write_binary_job(&sys.controls, &tmp).unwrap();
        let job_txt = std::fs::read_to_string(&tmp).unwrap();
        assert!(job_txt.contains("&binary_job"));
        assert!(job_txt.contains("inlist_acc"));
        let _ = std::fs::remove_file(&tmp);
    }
}
