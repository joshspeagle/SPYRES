// SPDX-License-Identifier: GPL-3.0-or-later
//! Recursive `&binary_job` and `&binary_controls` Fortran namelist loader
//! (`binary/private/binary_{job_ctrls_io,ctrls_io}.f90`).

use std::path::Path;

use spyres_star::{
    InlistBundle, InlistLoadOptions, SectionControls, StarError,
};

use crate::inlist::controls::{
    ensure_no_unported_binary_driver_controls, BinaryInlistControls,
};
use crate::inlist::inventory::validate_binary_sections;

impl BinaryInlistControls {
    /// Loads `&binary_job` and `&binary_controls` from `case_dir`, starting at
    /// `inlist` when present (recursively resolving `read_extra_binary_*` chains)
    /// and falling back to `inlist_project` only if `inlist` is absent, with strict
    /// default validation (`allow_unsupported_controls = false`).
    pub fn from_case_dir(case_dir: &Path) -> Result<Self, StarError> {
        Self::from_case_dir_with_options(case_dir, InlistLoadOptions::default())
    }

    /// Loads `&binary_job` and `&binary_controls` from `case_dir` with explicit
    /// [`InlistLoadOptions`].
    pub fn from_case_dir_with_options(
        case_dir: &Path,
        options: InlistLoadOptions,
    ) -> Result<Self, StarError> {
        let entry = if case_dir.join("inlist").is_file() {
            "inlist"
        } else {
            "inlist_project"
        };
        Self::from_inlist_file_with_options(case_dir, entry, options)
    }

    /// Loads `&binary_job` and `&binary_controls` from `entry_file` relative to
    /// `case_dir` with strict default validation (`allow_unsupported_controls = false`).
    pub fn from_inlist_file(
        case_dir: &Path,
        entry_file: &str,
    ) -> Result<Self, StarError> {
        Self::from_inlist_file_with_options(
            case_dir,
            entry_file,
            InlistLoadOptions::default(),
        )
    }

    /// Loads `&binary_job` and `&binary_controls` from `entry_file` relative to
    /// `case_dir` with explicit [`InlistLoadOptions`].
    pub fn from_inlist_file_with_options(
        case_dir: &Path,
        entry_file: &str,
        options: InlistLoadOptions,
    ) -> Result<Self, StarError> {
        let sections =
            InlistBundle::load_sections_in_case_dir(case_dir, entry_file)?;
        let report = validate_binary_sections(&sections);
        report
            .into_result(options.allow_unsupported_controls)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;

        let mut out = Self::default();
        if let Some(bjob) = sections.get("binary_job") {
            out.apply_binary_job(bjob)?;
        }
        if let Some(bctrl) = sections.get("binary_controls") {
            out.apply_binary_controls(bctrl)?;
        }
        out.validate_values()?;
        Ok(out)
    }

    pub(crate) fn validate_values(&mut self) -> Result<(), StarError> {
        ensure_no_unported_binary_driver_controls(self, false)?;
        if !self.initial_bh_spin.is_finite() {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::initial_bh_spin' = {} (must be finite)",
                self.initial_bh_spin
            )));
        }
        // Upstream `binary/private/binary_evolve.f90:144-150` warns and clamps
        // `initial_bh_spin` to `[0, 1]` using explicit inequalities.
        #[allow(clippy::manual_clamp)]
        if self.initial_bh_spin < 0.0 {
            self.initial_bh_spin = 0.0;
        } else if self.initial_bh_spin > 1.0 {
            self.initial_bh_spin = 1.0;
        }
        if !self.m1_msun.is_finite() || self.m1_msun <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::m1' = {} (must be > 0)",
                self.m1_msun
            )));
        }
        if !self.m2_msun.is_finite() || self.m2_msun <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::m2' = {} (must be > 0)",
                self.m2_msun
            )));
        }
        if !self.initial_period_in_days.is_finite() {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::initial_period_in_days' = {} (must be finite)",
                self.initial_period_in_days
            )));
        }
        // `binary_evolve.f90:106-118`: `initial_separation_in_Rsuns` is used
        // whenever `initial_period_in_days <= 0` and must define a positive orbit.
        if self.initial_period_in_days <= 0.0
            && (!self.initial_separation_in_rsuns.is_finite()
                || self.initial_separation_in_rsuns <= 0.0)
        {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::initial_separation_in_rsuns' = {} (must be > 0 when initial_period_in_days <= 0)",
                self.initial_separation_in_rsuns
            )));
        }
        if !self.initial_eccentricity.is_finite()
            || self.initial_eccentricity < 0.0
            || self.initial_eccentricity >= 1.0
        {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::initial_eccentricity' = {} (must lie in [0, 1))",
                self.initial_eccentricity
            )));
        }
        if !self.dt_reduction_factor_for_j.is_finite()
            || self.dt_reduction_factor_for_j <= 0.0
            || self.dt_reduction_factor_for_j >= 1.0
        {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::dt_reduction_factor_for_j' = {} (must lie in (0, 1))",
                self.dt_reduction_factor_for_j
            )));
        }
        if !self.time_delta_coeff.is_finite() || self.time_delta_coeff <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "invalid '&binary_controls::time_delta_coeff' = {} (must be > 0)",
                self.time_delta_coeff
            )));
        }
        if !matches!(
            self.mdot_scheme.trim().to_ascii_lowercase().as_str(),
            "ritter" | "kolb" | "roche_lobe" | "contact" | "arras"
        ) {
            return Err(StarError::InvalidInput(format!(
                "unrecognized '&binary_controls::mdot_scheme' option '{}'",
                self.mdot_scheme
            )));
        }
        if !matches!(
            self.solver_type.trim().to_ascii_lowercase().as_str(),
            "cubic" | "bisect" | "both"
        ) {
            return Err(StarError::InvalidInput(format!(
                "unrecognized '&binary_controls::solver_type' option '{}'",
                self.solver_type
            )));
        }
        crate::system::tides::validate_sync_type(&self.sync_type_1)?;
        crate::system::tides::validate_sync_type(&self.sync_type_2)?;
        crate::system::tides::validate_sync_mode(&self.sync_mode_1)?;
        crate::system::tides::validate_sync_mode(&self.sync_mode_2)?;
        crate::system::tides::validate_circ_type(&self.circ_type_1)?;
        crate::system::tides::validate_circ_type(&self.circ_type_2)?;
        Ok(())
    }

    fn apply_binary_job(
        &mut self,
        bjob: &SectionControls,
    ) -> Result<(), StarError> {
        use spyres_schema::ControlValue;

        // `binary/defaults/binary_job.defaults:55-56`, `binary_job_controls.inc:8`:
        // `inlist_names` is `dimension(2)` with 1-based Fortran subscripts;
        // preserve sparse assignments such as `inlist_names(2) = '...'`.
        if let Some(val) = bjob.scalars.get("inlist_names") {
            match val {
                ControlValue::String(s) => {
                    let trimmed = s.trim();
                    if !trimmed.is_empty() {
                        self.inlist_names[0] = trimmed.to_string();
                    }
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "expected string for '&binary_job::inlist_names', found {other:?}"
                    )));
                }
            }
        }
        if let Some(list) = bjob.indexed.get("inlist_names") {
            for (sub, val) in list {
                let idx = sub.trim().parse::<usize>().map_err(|_| {
                    StarError::InvalidInput(format!(
                        "invalid subscript '({sub})' for '&binary_job::inlist_names'"
                    ))
                })?;
                if idx == 0 || idx > self.inlist_names.len() {
                    return Err(StarError::InvalidInput(format!(
                        "out-of-bounds subscript '({idx})' for '&binary_job::inlist_names' (expected 1 or 2)"
                    )));
                }
                match val {
                    ControlValue::String(s) => {
                        let trimmed = s.trim();
                        if !trimmed.is_empty() {
                            self.inlist_names[idx - 1] = trimmed.to_string();
                        }
                    }
                    other => {
                        return Err(StarError::InvalidInput(format!(
                            "expected string for '&binary_job::inlist_names({idx})', found {other:?}"
                        )));
                    }
                }
            }
        }
        if let Some(v) =
            bjob.try_get_str("binary_job", "binary_history_columns_file")?
        {
            self.binary_history_columns_file = v.trim().to_string();
        }
        if let Some(v) = bjob.try_get_i64("binary_job", "new_point_mass_i")? {
            if !(0..=2).contains(&v) {
                return Err(StarError::InvalidInput(format!(
                    "invalid '&binary_job::new_point_mass_i' = {v} (must be 0, 1, or 2)"
                )));
            }
            self.new_point_mass_i = v;
        }
        for (dst, key) in [
            (&mut self.evolve_both_stars, "evolve_both_stars"),
            (
                &mut self.change_initial_ignore_rlof_flag,
                "change_initial_ignore_rlof_flag",
            ),
            (&mut self.change_ignore_rlof_flag, "change_ignore_rlof_flag"),
            (&mut self.new_ignore_rlof_flag, "new_ignore_rlof_flag"),
            (&mut self.change_point_mass_i, "change_point_mass_i"),
            (
                &mut self.change_initial_point_mass_i,
                "change_initial_point_mass_i",
            ),
            (&mut self.change_m1, "change_m1"),
            (&mut self.change_initial_m1, "change_initial_m1"),
            (&mut self.change_m2, "change_m2"),
            (&mut self.change_initial_m2, "change_initial_m2"),
            (
                &mut self.change_separation_eccentricity,
                "change_separation_eccentricity",
            ),
            (
                &mut self.change_initial_separation_eccentricity,
                "change_initial_separation_eccentricity",
            ),
            (
                &mut self.change_period_eccentricity,
                "change_period_eccentricity",
            ),
            (
                &mut self.change_initial_period_eccentricity,
                "change_initial_period_eccentricity",
            ),
            (&mut self.change_model_twins_flag, "change_model_twins_flag"),
            (
                &mut self.change_initial_model_twins_flag,
                "change_initial_model_twins_flag",
            ),
            (&mut self.new_model_twins_flag, "new_model_twins_flag"),
        ] {
            bjob.try_bool_into("binary_job", dst, key)?;
        }
        for (dst, key) in [
            (&mut self.new_m1, "new_m1"),
            (&mut self.new_m2, "new_m2"),
            (&mut self.new_separation, "new_separation"),
            (&mut self.new_period, "new_period"),
            (&mut self.new_eccentricity, "new_eccentricity"),
        ] {
            bjob.try_f64_into("binary_job", dst, key)?;
        }
        Ok(())
    }

    fn apply_binary_controls(
        &mut self,
        s: &SectionControls,
    ) -> Result<(), StarError> {
        if let Some(v) =
            s.try_get_i64("binary_controls", "max_tries_to_achieve")?
        {
            self.max_tries_to_achieve = v;
        }
        if let Some(v) = s.try_get_i64(
            "binary_controls",
            "num_tries_for_increase_change_factor",
        )? {
            self.num_tries_for_increase_change_factor = v;
        }
        if let Some(v) = s.try_get_i64("binary_controls", "anomaly_steps")? {
            if v < 2 {
                return Err(StarError::InvalidInput(format!(
                    "invalid '&binary_controls::anomaly_steps' = {v} (must be >= 2)"
                )));
            }
            self.anomaly_steps = v as usize;
        }
        s.try_usize_into(
            "binary_controls",
            &mut self.history_interval,
            "history_interval",
            0,
        )?;
        if let Some(v) = s.try_get_i64("binary_controls", "photo_interval")? {
            self.photo_interval = v;
        }
        s.try_usize_into(
            "binary_controls",
            &mut self.photo_digits,
            "photo_digits",
            1,
        )?;
        for (dst, key) in [
            (&mut self.log_directory, "log_directory"),
            (&mut self.history_name, "history_name"),
            (&mut self.photo_directory, "photo_directory"),
            (&mut self.mdot_scheme, "mdot_scheme"),
            (&mut self.solver_type, "solver_type"),
            (&mut self.sync_type_1, "sync_type_1"),
            (&mut self.sync_type_2, "sync_type_2"),
            (&mut self.sync_mode_1, "sync_mode_1"),
            (&mut self.sync_mode_2, "sync_mode_2"),
            (&mut self.circ_type_1, "circ_type_1"),
            (&mut self.circ_type_2, "circ_type_2"),
        ] {
            if let Some(v) = s.try_get_str("binary_controls", key)? {
                *dst = v.trim().to_string();
            }
        }
        for (dst, key) in [
            (&mut self.append_to_star_history, "append_to_star_history"),
            (&mut self.keep_donor_fixed, "keep_donor_fixed"),
            (
                &mut self.terminate_if_initial_overflow,
                "terminate_if_initial_overflow",
            ),
            (
                &mut self.terminate_if_l2_overflow,
                "terminate_if_l2_overflow",
            ),
            (
                &mut self.limit_retention_by_mdot_edd,
                "limit_retention_by_mdot_edd",
            ),
            (
                &mut self.use_es_opacity_for_mdot_edd,
                "use_es_opacity_for_mdot_edd",
            ),
            (
                &mut self.use_radiation_corrected_transfer_rate,
                "use_radiation_corrected_transfer_rate",
            ),
            (&mut self.do_enhance_wind_1, "do_enhance_wind_1"),
            (&mut self.do_enhance_wind_2, "do_enhance_wind_2"),
            (&mut self.do_wind_mass_transfer_1, "do_wind_mass_transfer_1"),
            (&mut self.do_wind_mass_transfer_2, "do_wind_mass_transfer_2"),
            (&mut self.do_jdot_gr, "do_jdot_gr"),
            (&mut self.do_jdot_ml, "do_jdot_ml"),
            (&mut self.do_jdot_ls, "do_jdot_ls"),
            (&mut self.do_jdot_missing_wind, "do_jdot_missing_wind"),
            (&mut self.do_jdot_mb, "do_jdot_mb"),
            (&mut self.include_accretor_mb, "include_accretor_mb"),
            (&mut self.keep_mb_on, "keep_mb_on"),
            (
                &mut self.jdot_mb_scale_for_low_qconv_env,
                "jdot_mb_scale_for_low_qconv_env",
            ),
            (&mut self.do_j_accretion, "do_j_accretion"),
            (&mut self.do_tidal_sync, "do_tidal_sync"),
            (&mut self.do_initial_orbit_sync_1, "do_initial_orbit_sync_1"),
            (&mut self.do_initial_orbit_sync_2, "do_initial_orbit_sync_2"),
            (&mut self.do_tidal_circ, "do_tidal_circ"),
            (
                &mut self.use_eccentricity_enhancement,
                "use_eccentricity_enhancement",
            ),
            (&mut self.use_tidal_deformation, "use_tidal_deformation"),
            (
                &mut self.use_other_tidal_deformation_switch_function,
                "use_other_tidal_deformation_switch_function",
            ),
            (&mut self.use_other_jdot_gr, "use_other_jdot_gr"),
            (&mut self.use_other_jdot_ml, "use_other_jdot_ml"),
            (&mut self.use_other_jdot_ls, "use_other_jdot_ls"),
            (
                &mut self.use_other_jdot_missing_wind,
                "use_other_jdot_missing_wind",
            ),
            (&mut self.use_other_jdot_mb, "use_other_jdot_mb"),
            (&mut self.use_other_extra_jdot, "use_other_extra_jdot"),
            (
                &mut self.report_rlo_solver_progress,
                "report_rlo_solver_progress",
            ),
            (
                &mut self.accretion_powered_irradiation,
                "accretion_powered_irradiation",
            ),
            (
                &mut self.use_accretor_luminosity_for_irrad,
                "use_accretor_luminosity_for_irrad",
            ),
            (
                &mut self.ce_begin_at_max_implicit_abs_mdot,
                "ce_begin_at_max_implicit_abs_mdot",
            ),
            (
                &mut self.use_other_check_implicit_rlo,
                "use_other_check_implicit_rlo",
            ),
            (
                &mut self.use_other_implicit_function_to_solve,
                "use_other_implicit_function_to_solve",
            ),
            (&mut self.use_other_rlo_mdot, "use_other_rlo_mdot"),
            (&mut self.use_other_adjust_mdots, "use_other_adjust_mdots"),
            (&mut self.use_other_mdot_edd, "use_other_mdot_edd"),
            (
                &mut self.use_other_accreted_material_j,
                "use_other_accreted_material_j",
            ),
        ] {
            s.try_bool_into("binary_controls", dst, key)?;
        }
        for (dst, key) in [
            (&mut self.m1_msun, "m1"),
            (&mut self.m2_msun, "m2"),
            (&mut self.initial_period_in_days, "initial_period_in_days"),
            (
                &mut self.initial_separation_in_rsuns,
                "initial_separation_in_rsuns",
            ),
            (&mut self.initial_eccentricity, "initial_eccentricity"),
            (&mut self.min_eccentricity, "min_eccentricity"),
            (&mut self.max_eccentricity, "max_eccentricity"),
            (&mut self.max_abs_edot_tidal, "max_abs_edot_tidal"),
            (&mut self.max_abs_edot_enhance, "max_abs_edot_enhance"),
            (
                &mut self.f_sync_switch_from_rot_defor,
                "f_sync_switch_from_rot_defor",
            ),
            (&mut self.f_sync_switch_width, "f_sync_switch_width"),
            (&mut self.f_sync_switch_lim, "f_sync_switch_lim"),
            (&mut self.initial_bh_spin, "initial_bh_spin"),
            (&mut self.mdot_limit_donor_switch, "mdot_limit_donor_switch"),
            (
                &mut self.implicit_scheme_tolerance,
                "implicit_scheme_tolerance",
            ),
            (
                &mut self.implicit_scheme_tiny_factor,
                "implicit_scheme_tiny_factor",
            ),
            (&mut self.initial_change_factor, "initial_change_factor"),
            (&mut self.change_factor_fraction, "change_factor_fraction"),
            (&mut self.implicit_lambda, "implicit_lambda"),
            (&mut self.max_change_factor, "max_change_factor"),
            (&mut self.min_change_factor, "min_change_factor"),
            (&mut self.change_factor_increase, "change_factor_increase"),
            (&mut self.roche_min_mdot, "roche_min_mdot"),
            (&mut self.min_mdot_for_implicit, "min_mdot_for_implicit"),
            (&mut self.max_implicit_abs_mdot, "max_implicit_abs_mdot"),
            (&mut self.starting_mdot, "starting_mdot"),
            (&mut self.cur_mdot_frac, "cur_mdot_frac"),
            (&mut self.max_explicit_abs_mdot, "max_explicit_abs_mdot"),
            (
                &mut self.accretor_overflow_terminate,
                "accretor_overflow_terminate",
            ),
            (&mut self.mass_transfer_alpha, "mass_transfer_alpha"),
            (&mut self.mass_transfer_beta, "mass_transfer_beta"),
            (&mut self.mass_transfer_delta, "mass_transfer_delta"),
            (&mut self.mass_transfer_gamma, "mass_transfer_gamma"),
            (
                &mut self.use_this_for_mdot_edd_eta,
                "use_this_for_mdot_edd_eta",
            ),
            (&mut self.use_this_for_mdot_edd, "use_this_for_mdot_edd"),
            (&mut self.tout_b_wind_1, "tout_b_wind_1"),
            (&mut self.tout_b_wind_2, "tout_b_wind_2"),
            (&mut self.wind_bh_alpha_1, "wind_bh_alpha_1"),
            (&mut self.wind_bh_beta_1, "wind_bh_beta_1"),
            (
                &mut self.max_wind_transfer_fraction_1,
                "max_wind_transfer_fraction_1",
            ),
            (&mut self.wind_bh_alpha_2, "wind_bh_alpha_2"),
            (&mut self.wind_bh_beta_2, "wind_bh_beta_2"),
            (
                &mut self.max_wind_transfer_fraction_2,
                "max_wind_transfer_fraction_2",
            ),
            (&mut self.magnetic_braking_gamma, "magnetic_braking_gamma"),
            (&mut self.jdot_mb_min_qconv_env, "jdot_mb_min_qconv_env"),
            (&mut self.jdot_mb_max_qconv_env, "jdot_mb_max_qconv_env"),
            (&mut self.jdot_mb_max_qconv_core, "jdot_mb_max_qconv_core"),
            (
                &mut self.jdot_mb_qlim_for_check_rad_core,
                "jdot_mb_qlim_for_check_rad_core",
            ),
            (
                &mut self.jdot_mb_qlim_for_check_conv_env,
                "jdot_mb_qlim_for_check_conv_env",
            ),
            (
                &mut self.jdot_mb_mass_frac_for_scale,
                "jdot_mb_mass_frac_for_scale",
            ),
            (&mut self.jdot_multiplier, "jdot_multiplier"),
            (&mut self.ftid_1, "ftid_1"),
            (&mut self.ftid_2, "ftid_2"),
            (&mut self.tidal_reduction, "tidal_reduction"),
            (&mut self.time_delta_coeff, "time_delta_coeff"),
            (&mut self.fm, "fm"),
            (&mut self.fm_hard, "fm_hard"),
            (&mut self.fm_limit, "fm_limit"),
            (&mut self.fr, "fr"),
            (&mut self.fr_hard, "fr_hard"),
            (&mut self.fr_limit, "fr_limit"),
            (&mut self.fr_dt_limit, "fr_dt_limit"),
            (&mut self.fj, "fj"),
            (&mut self.fj_hard, "fj_hard"),
            (&mut self.fa, "fa"),
            (&mut self.fa_hard, "fa_hard"),
            (&mut self.fe, "fe"),
            (&mut self.fe_hard, "fe_hard"),
            (&mut self.fe_limit, "fe_limit"),
            (&mut self.fdm, "fdm"),
            (&mut self.fdm_hard, "fdm_hard"),
            (&mut self.dt_softening_factor, "dt_softening_factor"),
            (
                &mut self.dt_reduction_factor_for_j,
                "dt_reduction_factor_for_j",
            ),
            (&mut self.varcontrol_case_a, "varcontrol_case_a"),
            (&mut self.varcontrol_case_b, "varcontrol_case_b"),
            (&mut self.varcontrol_ms, "varcontrol_ms"),
            (&mut self.varcontrol_post_ms, "varcontrol_post_ms"),
            (&mut self.col_depth_for_eps_extra, "col_depth_for_eps_extra"),
            (
                &mut self.irrad_flux_at_std_distance,
                "irrad_flux_at_std_distance",
            ),
            (
                &mut self.std_distance_for_irradiation,
                "std_distance_for_irradiation",
            ),
            (&mut self.max_f_irr, "max_f_irr"),
        ] {
            s.try_f64_into("binary_controls", dst, key)?;
        }
        Ok(())
    }
}
