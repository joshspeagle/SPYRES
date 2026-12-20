// SPDX-License-Identifier: GPL-3.0-or-later
//! Typed control struct population (`InlistBundle::populate_typed_structs`)
//! mapping flattened `&star_job`, `&eos`, `&kap`, and `&controls` namelist
//! sections into [`crate::StarJobControls`], [`spyres_eos::EosConfig`],
//! [`spyres_kap::KapConfig`], and [`crate::StarControls`].

use spyres_turb::{MltOption, SemiconvectionOption, ThermohalineOption};

use crate::controls::{
    AtmIrradiatedOpacity, AtmOption, AtmTTauOpacity, AtmTTauRelation,
    EnergyEqnOption, StarControls, StarError, StarJobControls,
};
use crate::inlist::parser::{InlistBundle, SectionControls};

macro_rules! map_bools {
    ($sec_name:expr, $sec:expr, $dst:expr, [$($field:ident),* $(,)?]) => {
        $( $sec.try_bool_into($sec_name, &mut $dst.$field, stringify!($field))?; )*
    };
}

macro_rules! map_f64s {
    ($sec_name:expr, $sec:expr, $dst:expr, [$($field:ident),* $(,)?]) => {
        $( $sec.try_f64_into($sec_name, &mut $dst.$field, stringify!($field))?; )*
    };
}

macro_rules! map_strs {
    ($sec_name:expr, $sec:expr, $dst:expr, [$($field:ident),* $(,)?]) => {
        $( $sec.try_str_into($sec_name, &mut $dst.$field, stringify!($field))?; )*
    };
}

macro_rules! map_opt_f64s {
    ($sec_name:expr, $sec:expr, $dst:expr, [$($field:ident),* $(,)?]) => {
        $(
            if let Some(v) = $sec.try_get_f64($sec_name, stringify!($field))? {
                $dst.$field = Some(v);
            }
        )*
    };
}

pub(crate) use {map_bools, map_f64s, map_opt_f64s, map_strs};

impl SectionControls {
    /// Reads a finite scalar real for `&section::key` into `dst` when present.
    #[inline]
    pub fn try_f64_into(
        &self,
        section: &str,
        dst: &mut f64,
        key: &str,
    ) -> Result<(), StarError> {
        if let Some(v) = self.try_get_f64(section, key)? {
            *dst = v;
        }
        Ok(())
    }

    /// Reads a boolean scalar for `&section::key` into `dst` when present.
    #[inline]
    pub fn try_bool_into(
        &self,
        section: &str,
        dst: &mut bool,
        key: &str,
    ) -> Result<(), StarError> {
        if let Some(v) = self.try_get_bool(section, key)? {
            *dst = v;
        }
        Ok(())
    }

    /// Reads a string scalar for `&section::key` into `dst` when present.
    #[inline]
    pub fn try_str_into(
        &self,
        section: &str,
        dst: &mut String,
        key: &str,
    ) -> Result<(), StarError> {
        if let Some(s) = self.try_get_str(section, key)? {
            *dst = s.to_string();
        }
        Ok(())
    }

    /// Reads a non-negative integer >= `min_val` for `&section::key` into `dst`.
    #[inline]
    pub fn try_usize_into(
        &self,
        section: &str,
        dst: &mut usize,
        key: &str,
        min_val: usize,
    ) -> Result<(), StarError> {
        if let Some(v) = self.try_get_i64(section, key)? {
            if v < (min_val as i64) {
                return Err(StarError::InvalidInput(format!(
                    "'&{section}::{key}' must be >= {min_val}, got {v}"
                )));
            }
            *dst = v as usize;
        }
        Ok(())
    }

    /// Reads a signed `i64` scalar for `&section::key` into `dst` when present.
    #[inline]
    pub fn try_i64_into(
        &self,
        section: &str,
        dst: &mut i64,
        key: &str,
    ) -> Result<(), StarError> {
        if let Some(v) = self.try_get_i64(section, key)? {
            *dst = v;
        }
        Ok(())
    }

    /// Reads a signed integer for `&section::key` into `dst` when present.
    #[inline]
    pub fn try_isize_into(
        &self,
        section: &str,
        dst: &mut isize,
        key: &str,
    ) -> Result<(), StarError> {
        if let Some(v) = self.try_get_i64(section, key)? {
            *dst = v as isize;
        }
        Ok(())
    }
}

impl InlistBundle {
    /// Populates `self.job`, `self.eos_config`, `self.kap_config`, and
    /// `self.controls` from `self.sections`, validating types, ranges, and
    /// enumerated option strings (`#147`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on any type mismatch, out-of-range
    /// integer/float, or unrecognized option string.
    pub(crate) fn populate_typed_structs_with_options(
        &mut self,
        allow_unsupported_controls: bool,
    ) -> Result<(), StarError> {
        self.populate_star_job()?;
        self.populate_star_job_misc()?;
        self.populate_eos_kap_with_options(allow_unsupported_controls)?;
        self.populate_colors()?;
        self.populate_controls_physics()?;
        self.populate_controls_output()?;
        self.populate_controls_solver()?;
        self.populate_controls_limits()?;
        self.populate_controls_phase5b()?;
        self.populate_controls_misc()?;
        if let Some(ctrl) = self.sections.get("controls") {
            crate::controls::diffusion::populate_diffusion_controls(
                ctrl,
                &mut self.controls.diffusion,
            )?;
            crate::controls::op_mono::populate_op_mono_controls(
                ctrl,
                &mut self.controls.op_mono,
            )?;
        }
        self.populate_user_x_controls()?;
        super::populate_rsp::populate_rsp_inlist(
            self.sections.get("star_job"),
            self.sections.get("controls"),
            &mut self.job,
            &mut self.controls,
        )?;
        Ok(())
    }

    /// `store_controls` for a mid-run read (`star/private/ctrls_io.f90:694`,
    /// `:767-2486`): validates the `&controls` namelist state `namelist`
    /// and stores it, starting from [`StarControls::default`], with the
    /// routines [`Self::populate_typed_structs_with_options`] uses for the
    /// `&controls` group, in the same order. Returns the stored controls and
    /// `job` with the two `&controls` variables kept in [`StarJobControls`]
    /// (`use_other_build_initial_model`, `pulse_data_format`) stored into it.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] for an unknown or unsupported
    /// control (unless `allow_unsupported_controls`) and for any value the
    /// store rejects.
    pub(crate) fn store_controls_from_namelist(
        case_dir: &std::path::Path,
        namelist: &SectionControls,
        job: &StarJobControls,
        allow_unsupported_controls: bool,
    ) -> Result<(StarControls, StarJobControls), StarError> {
        let mut b = Self {
            case_dir: case_dir.to_path_buf(),
            entry_inlist: String::new(),
            job: job.clone(),
            controls: StarControls::default(),
            eos_config: spyres_eos::EosConfig::default(),
            kap_config: spyres_kap::KapConfig::default(),
            validation_report: spyres_schema::ControlValidationReport::default(
            ),
            sections: std::collections::HashMap::from([(
                String::from("controls"),
                namelist.clone(),
            )]),
            allow_unsupported_controls,
            resolution_factor: None,
        };
        b.validate_star_sections()
            .into_result(allow_unsupported_controls)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        b.populate_controls_micro()?;
        b.populate_controls_physics()?;
        b.populate_controls_output()?;
        b.populate_controls_solver()?;
        b.populate_controls_limits()?;
        b.populate_controls_phase5b()?;
        b.populate_controls_misc()?;
        if let Some(ctrl) = b.sections.get("controls") {
            crate::controls::diffusion::populate_diffusion_controls(
                ctrl,
                &mut b.controls.diffusion,
            )?;
            crate::controls::op_mono::populate_op_mono_controls(
                ctrl,
                &mut b.controls.op_mono,
            )?;
        }
        b.populate_user_x_controls()?;
        super::populate_rsp::populate_rsp_inlist(
            None,
            b.sections.get("controls"),
            &mut b.job,
            &mut b.controls,
        )?;
        Ok((b.controls, b.job))
    }

    fn populate_star_job(&mut self) -> Result<(), StarError> {
        let Some(sj) = self.sections.get("star_job") else {
            return Ok(());
        };
        let j = &mut self.job;
        sj.try_bool_into(
            "star_job",
            &mut j.create_pre_ms_model,
            "create_pre_main_sequence_model",
        )?;
        sj.try_isize_into(
            "star_job",
            &mut j.pre_ms_relax_num_steps,
            "pre_ms_relax_num_steps",
        )?;
        sj.try_isize_into(
            "star_job",
            &mut j.num_steps_to_relax_rotation,
            "num_steps_to_relax_rotation",
        )?;
        for (dst, name) in [
            (
                &mut j.set_near_zams_omega_steps,
                "set_near_zams_omega_steps",
            ),
            (
                &mut j.set_near_zams_omega_div_omega_crit_steps,
                "set_near_zams_omega_div_omega_crit_steps",
            ),
            (
                &mut j.set_near_zams_surface_rotation_v_steps,
                "set_near_zams_surface_rotation_v_steps",
            ),
            (&mut j.set_omega_step_limit, "set_omega_step_limit"),
            (
                &mut j.set_omega_div_omega_crit_step_limit,
                "set_omega_div_omega_crit_step_limit",
            ),
            (
                &mut j.set_surf_rotation_v_step_limit,
                "set_surf_rotation_v_step_limit",
            ),
        ] {
            sj.try_isize_into("star_job", dst, name)?;
        }
        // Fortran names are case-insensitive: `..._He_burn` / `..._C_burn`.
        for (dst, name) in [
            (
                &mut j.set_tau_factor_after_core_he_burn,
                "set_tau_factor_after_core_he_burn",
            ),
            (
                &mut j.set_tau_factor_after_core_c_burn,
                "set_tau_factor_after_core_c_burn",
            ),
            (
                &mut j.relax_tau_factor_after_core_he_burn,
                "relax_tau_factor_after_core_he_burn",
            ),
            (
                &mut j.relax_tau_factor_after_core_c_burn,
                "relax_tau_factor_after_core_c_burn",
            ),
        ] {
            sj.try_f64_into("star_job", dst, name)?;
        }
        sj.try_bool_into(
            "star_job",
            &mut j.pre_ms_relax_to_start_radiative_core,
            "pre_ms_relax_to_start_radiative_core",
        )?;
        sj.try_isize_into(
            "star_job",
            &mut j.pre_ms_min_steps_before_check_radiative_core,
            "pre_ms_min_steps_before_check_radiative_core",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.pre_ms_check_radiative_core_start,
            "pre_ms_check_radiative_core_start",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.pre_ms_check_radiative_core_stop,
            "pre_ms_check_radiative_core_stop",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.pre_ms_check_radiative_core_lnuc_div_l_limit,
            "pre_ms_check_radiative_core_Lnuc_div_L_limit",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.pre_ms_check_radiative_core_min_mass,
            "pre_ms_check_radiative_core_min_mass",
        )?;
        sj.try_bool_into(
            "star_job",
            &mut j.set_cumulative_energy_error_each_relax,
            "set_cumulative_energy_error_each_relax",
        )?;
        sj.try_i64_into(
            "star_job",
            &mut j.set_cumulative_energy_error_at_step,
            "set_cumulative_energy_error_at_step",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.center_log_p_1st_try_for_create_initial_model,
            "center_logP_1st_try_for_create_initial_model",
        )?;
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                entropy_1st_try_for_create_initial_model,
                abs_e01_tolerance_for_create_initial_model,
                abs_e02_tolerance_for_create_initial_model,
                initial_model_eps,
            ]
        );
        sj.try_isize_into(
            "star_job",
            &mut j.max_tries_for_create_initial_model,
            "max_tries_for_create_initial_model",
        )?;
        sj.try_isize_into(
            "star_job",
            &mut j.initial_model_relax_num_steps,
            "initial_model_relax_num_steps",
        )?;
        sj.try_i64_into("star_job", &mut j.remove_center_at_cell_k, "remove_center_at_cell_k")?;
        sj.try_i64_into("star_job", &mut j.remove_initial_center_at_cell_k, "remove_initial_center_at_cell_k")?;
        sj.try_i64_into("star_job", &mut j.remove_surface_at_cell_k, "remove_surface_at_cell_k")?;
        sj.try_i64_into("star_job", &mut j.remove_initial_surface_at_cell_k, "remove_initial_surface_at_cell_k")?;
        // Composition actions of `do_star_job_controls_after`
        // (`star/job/run_star_support.f90:2188-2355`).
        map_bools!(
            "star_job",
            sj,
            j,
            [
                set_to_xa_for_accretion,
                set_initial_to_xa_for_accretion,
                set_uniform_xa_from_file,
                set_uniform_initial_xa_from_file,
                mix_section,
                mix_initial_section,
                zero_alpha_rti,
                zero_initial_alpha_rti,
                set_abundance,
                set_initial_abundance,
                replace_element,
                replace_initial_element,
            ]
        );
        for (dst, key) in [
            (&mut j.set_nzlo, "set_nzlo"),
            (&mut j.set_nzhi, "set_nzhi"),
            (&mut j.mix_section_nzlo, "mix_section_nzlo"),
            (&mut j.mix_section_nzhi, "mix_section_nzhi"),
            (&mut j.set_abundance_nzlo, "set_abundance_nzlo"),
            (&mut j.set_abundance_nzhi, "set_abundance_nzhi"),
            (&mut j.replace_element_nzlo, "replace_element_nzlo"),
            (&mut j.replace_element_nzhi, "replace_element_nzhi"),
        ] {
            sj.try_i64_into("star_job", dst, key)?;
        }
        map_f64s!(
            "star_job",
            sj,
            j,
            [mix_envelope_down_to_t, mix_initial_envelope_down_to_t, new_frac]
        );
        map_strs!(
            "star_job",
            sj,
            j,
            [file_for_uniform_xa, chem_name, chem_name1, chem_name2]
        );
        // `do_before_evolve_loop`, `before_step_loop` and `after_evolve_loop`
        // (`star/job/run_star_support.f90:499-631, 899-903`).
        map_strs!("star_job", sj, j, [echo_at_start, echo_at_end]);
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                limit_center_logp_at_each_step,
                remove_center_logrho_limit,
                center_ye_limit_for_v_flag,
                report_cell_for_xm,
            ]
        );
        map_bools!("star_job", sj, j, [report_mass_not_fe56]);
        // Relax actions of `do_star_job_controls_after`
        // (`star/job/run_star_support.f90:2435-2584`).
        map_bools!(
            "star_job",
            sj,
            j,
            [
                relax_dxdt_nuc_factor,
                relax_initial_dxdt_nuc_factor,
                relax_eps_nuc_factor,
                relax_initial_eps_nuc_factor,
                relax_opacity_max,
                relax_initial_opacity_max,
                relax_max_surf_dq,
                relax_initial_max_surf_dq,
                relax_mass_change,
                relax_initial_mass_change,
                relax_initial_r_center,
                relax_v_center,
                relax_initial_v_center,
                relax_initial_l_center,
            ]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                new_dxdt_nuc_factor,
                dxdt_nuc_factor_multiplier,
                new_eps_nuc_factor,
                eps_nuc_factor_multiplier,
                new_opacity_max,
                opacity_max_multiplier,
                new_max_surf_dq,
                max_surf_dq_multiplier,
                relax_mass_change_max_yrs_dt,
                relax_mass_change_init_mdot,
                relax_mass_change_final_mdot,
                dlgr_per_step,
                relax_r_center_dt,
                dv_per_step,
                relax_v_center_dt,
                dlgl_per_step,
                relax_l_center_dt,
            ]
        );
        sj.try_i64_into(
            "star_job",
            &mut j.relax_mass_change_min_steps,
            "relax_mass_change_min_steps",
        )?;
        map_bools!(
            "star_job",
            sj,
            j,
            [relax_opacity_factor, relax_initial_opacity_factor]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [relax_to_this_opacity_factor, d_opacity_factor]
        );
        // `do_saves` (`star/job/run_star_support.f90:1260-1298`).
        sj.try_i64_into(
            "star_job",
            &mut j.save_pulse_data_for_model_number,
            "save_pulse_data_for_model_number",
        )?;
        sj.try_i64_into(
            "star_job",
            &mut j.profile_model_number,
            "profile_model_number",
        )?;
        map_strs!("star_job", sj, j, [stop_if_this_file_exists]);
        // `do_star_job_controls_after`, `star/job/run_star_support.f90:1918-1925`.
        map_bools!("star_job", sj, j, [change_small_net, change_initial_small_net]);
        map_strs!("star_job", sj, j, [new_small_net_name]);
        // `do_remove_center`, `star/job/run_star_support.f90:3194-3204`.
        map_bools!("star_job", sj, j, [remove_fe_core, remove_initial_fe_core]);
        // `do_relax_initial_angular_momentum`, `star/job/run_star_support.f90:2857-2884`.
        map_strs!("star_job", sj, j, [relax_angular_momentum_filename]);
        // `do_star_job_controls_after`, `star/job/run_star_support.f90:2363-2367, 2750-2777` (written by `job_init::write_start_info`).
        map_bools!("star_job", sj, j, [list_net_reactions, show_net_reactions_info, show_net_species_info, show_eqns_and_vars_names, do_special_test]);
        // `before_step_loop`, `star/job/run_star_support.f90:545-561`; a no-op in SPYRES (see `StageStepper::step`).
        sj.try_i64_into("star_job", &mut j.num_steps_for_garbage_collection, "num_steps_for_garbage_collection")?;
        sj.try_bool_into("star_job", &mut j.report_garbage_collection, "report_garbage_collection")?;
        // `before_step_loop` and `do_star_job_controls_after`, `star/job/run_star_support.f90:527-543, 2021-2025, 2195-2196`.
        sj.try_i64_into(
            "star_job",
            &mut j.first_model_for_timing,
            "first_model_for_timing",
        )?;
        sj.try_i64_into(
            "star_job",
            &mut j.steps_before_start_timing,
            "steps_before_start_timing",
        )?;
        // the step loop of `run1_star`, `star/job/run_star_support.f90:219-222`.
        map_bools!("star_job", sj, j, [report_retries]);
        // `do_star_job_controls_after`, `star/job/run_star_support.f90:2660-2670`.
        map_bools!("star_job", sj, j, [set_max_dt_to_frac_lifetime]);
        map_f64s!("star_job", sj, j, [max_frac_of_lifetime_per_step]);
        // `do_star_job_controls_after`, `star/job/run_star_support.f90:2027-2049`, into the `rates_def` blend globals.
        map_f64s!("star_job", sj, j, [t9_weaklib_full_off, t9_weaklib_full_on, t9_weaklib_full_off_hi_z, t9_weaklib_full_on_hi_z]);
        sj.try_i64_into("star_job", &mut j.weaklib_blend_hi_z, "weaklib_blend_hi_z")?;
        // `set_Tsurf_factor` and `relax_Tsurf_factor` in `do_star_job_controls_after`, `star/job/run_star_support.f90:1955-1959, 2534-2540`, and `read_model.f90:317-318` / `photo_in.f90:102`.
        map_bools!("star_job", sj, j, [set_tsurf_factor, set_initial_tsurf_factor, relax_tsurf_factor, relax_initial_tsurf_factor]);
        map_f64s!("star_job", sj, j, [set_to_this_tsurf_factor, relax_to_this_tsurf_factor, dlogtsurf_factor]);
        sj.try_bool_into(
            "star_job",
            &mut j.dump_missing_metals_into_heaviest,
            "dump_missing_metals_into_heaviest",
        )?;
        map_bools!(
            "star_job",
            sj,
            j,
            [
                create_initial_model,
                create_rsp_model,
                load_saved_model,
                save_model_when_terminate,
                save_photo_when_terminate,
                save_pulse_data_when_terminate,
                show_retry_counts_when_terminate,
                show_timestep_limit_counts_when_terminate,
                show_log_description_at_start,
                pause_before_terminate,
                auto_extend_net,
                set_initial_age,
                set_initial_model_number,
                set_initial_number_retries,
                set_initial_dt,
                limit_initial_dt,
                set_initial_cumulative_energy_error,
                set_cumulative_energy_error,
                set_uniform_initial_composition,
                relax_initial_to_xaccrete,
                set_initial_v_center,
                set_initial_l_center,
                set_v_center,
                set_l_center,
                set_irradiation,
                set_initial_irradiation,
                relax_initial_angular_momentum,
                relax_initial_entropy,
                new_rti_flag,
                pgstar_flag,
                change_w_div_wc_flag,
                change_initial_w_div_wc_flag,
                new_w_div_wc_flag,
                change_initial_j_rot_flag,
                change_j_rot_flag,
                new_j_rot_flag,
                use_j_rot_flag_with_rotation,
                use_w_div_wc_flag_with_rotation,
                write_profile_when_terminate,
                profile_starting_model,
                set_omega,
                set_initial_omega,
                set_omega_div_omega_crit,
                set_initial_omega_div_omega_crit,
                set_surface_rotation_v,
                set_initial_surface_rotation_v,
                relax_omega,
                relax_initial_omega,
                relax_omega_div_omega_crit,
                relax_initial_omega_div_omega_crit,
                relax_surface_rotation_v,
                relax_initial_surface_rotation_v,
                near_zams_relax_omega,
                near_zams_relax_omega_div_omega_crit,
                near_zams_relax_initial_surface_rotation_v,
                adjust_tau_factor_to_surf_density,
                astero_just_call_my_extras_check_model,
                enable_adaptive_network,
                adjust_abundances_for_new_isos,
            ]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [min_x_for_keep, min_x_for_n, min_x_for_add,]
        );
        sj.try_f64_into("star_job", &mut j.max_z_for_add, "max_Z_for_add")?;
        sj.try_f64_into("star_job", &mut j.max_n_for_add, "max_N_for_add")?;
        sj.try_f64_into("star_job", &mut j.max_a_for_add, "max_A_for_add")?;
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                pre_ms_t_c,
                pre_ms_guess_rho_c,
                pre_ms_d_log10_p,
                radius_in_cm_for_create_initial_model,
                mass_in_gm_for_create_initial_model,
                initial_age,
                years_for_initial_dt,
                seconds_for_initial_dt,
                new_cumulative_energy_error,
                set_cumulative_energy_error_each_step_if_age_less_than,
                initial_h1,
                initial_h2,
                initial_he3,
                initial_he4,
                new_mass,
                new_z,
                new_y,
                core_avg_rho,
                core_avg_eps,
                new_r_center,
                new_l_center,
                new_omega,
                new_omega_div_omega_crit,
                new_surface_rotation_v,
                relax_omega_max_yrs_dt,
                base_for_adjust_tau_factor_to_surf_density,
                remove_initial_center_by_temperature,
                remove_initial_center_by_entropy,
                remove_center_by_entropy,
                remove_surface_at_he_core_boundary,
                remove_surface_by_optical_depth,
                remove_surface_by_density,
                remove_surface_by_pressure,
                remove_surface_by_mass_fraction_q,
                remove_surface_by_mass_gm,
                remove_surface_by_mass_msun,
                remove_surface_by_radius_cm,
                remove_surface_by_radius_rsun,
                remove_surface_by_v_surf_km_s,
                remove_surface_by_v_surf_div_cs,
                remove_surface_by_v_surf_div_v_escape,
                remove_initial_surface_at_he_core_boundary,
                remove_initial_surface_by_optical_depth,
                remove_initial_surface_by_density,
                remove_initial_surface_by_pressure,
                remove_initial_surface_by_mass_fraction_q,
                remove_initial_surface_by_mass_gm,
                remove_initial_surface_by_mass_msun,
                remove_initial_surface_by_radius_cm,
                remove_initial_surface_by_radius_rsun,
                remove_initial_surface_by_v_surf_km_s,
                remove_initial_surface_by_v_surf_div_cs,
                remove_initial_surface_by_v_surf_div_v_escape,
                min_q_for_remove_surface_by_v_surf_div_v_escape,
                max_q_for_remove_surface_by_v_surf_div_v_escape,
                remove_center_by_temperature,
                remove_center_by_mass_fraction_q,
                remove_center_by_delta_mass_gm,
                remove_center_by_delta_mass_msun,
                remove_center_by_mass_gm,
                remove_center_by_mass_msun,
                remove_center_by_radius_cm,
                remove_center_by_radius_rsun,
                remove_center_by_he4,
                remove_center_by_c12_o16,
                remove_center_by_si28,
                remove_center_by_ye,
                remove_center_by_infall_kms,
                remove_center_to_reduce_co56_ni56,
                remove_initial_center_by_mass_fraction_q,
                remove_initial_center_by_delta_mass_gm,
                remove_initial_center_by_delta_mass_msun,
                remove_initial_center_by_mass_gm,
                remove_initial_center_by_mass_msun,
                remove_initial_center_by_radius_cm,
                remove_initial_center_by_radius_rsun,
                remove_initial_center_by_he4,
                remove_initial_center_by_c12_o16,
                remove_initial_center_by_si28,
                remove_initial_center_by_ye,
                remove_initial_center_by_infall_kms,
                remove_initial_center_to_reduce_co56_ni56,
                new_v_center,
                set_to_this_irrad_flux,
                remove_fallback_speed_limit,
            ]
        );
        map_bools!(
            "star_job",
            sj,
            j,
            [
                remove_center_set_zero_v_center,
                remove_center_at_inner_max_abs_v,
                remove_initial_center_at_inner_max_abs_v,
                remove_center_adjust_l_center,
                remove_fallback_at_each_step,
                fallback_check_total_energy,
            ]
        );
        map_strs!(
            "star_job",
            sj,
            j,
            [
                save_model_filename,
                save_photo_filename,
                save_pulse_data_filename,
                h_he_net,
                co_net,
                adv_net,
                mesa_dir,
                history_columns_file,
                profile_columns_file,
                filename_for_profile_when_terminate,
            ]
        );
        if let Some(list) = sj.indexed.get("required_termination_code_string") {
            for (sub, _) in list {
                let idx = sub.trim().parse::<usize>().map_err(|_| {
                    StarError::InvalidInput(format!(
                        "invalid subscript '({sub})' for '&star_job::required_termination_code_string'"
                    ))
                })?;
                if idx == 0 || idx > 9 {
                    return Err(StarError::InvalidInput(format!(
                        "subscript '({idx})' out of 1-based bounds (1..=9) for '&star_job::required_termination_code_string'"
                    )));
                }
            }
        }
        let codes = sj.try_get_indexed_strings(
            "star_job",
            "required_termination_code_string",
        )?;
        if !codes.is_empty() {
            j.required_termination_code_string = codes;
        }
        if let Some(s) = sj.try_get_str("star_job", "load_model_filename")? {
            j.saved_model_name = s.to_string();
        }
        sj.try_isize_into(
            "star_job",
            &mut j.save_model_number,
            "save_model_number",
        )?;
        sj.try_isize_into(
            "star_job",
            &mut j.save_photo_number,
            "save_photo_number",
        )?;
        // Type-check `&star_job` terminal keys accepted under `#147`
        // (`star/job/other_extras.f90:38-204`).
        let _ = sj.try_get_bool("star_job", "warn_run_star_extras")?;
        if let Some(b) = sj.try_get_bool("star_job", "change_net")? {
            j.change_net = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "change_initial_net")? {
            j.change_initial_net = b;
        }
        if let Some(s) = sj.try_get_str("star_job", "new_net_name")? {
            j.new_net_name = s.to_string();
            // A fresh run builds or loads on `new_net_name` under either flag
            // (`star/job/run_star_support.f90:1666, 1695`).
            if j.change_net || j.change_initial_net {
                j.net_name = s.to_string();
            }
        }
        // The flag changes are applied to the loaded or created model by
        // `do_star_job_controls_after` (`star/job/run_star_support.f90:
        // 2056-2136`, `crate::init::job_flags`), not here.
        for (key, dst) in [
            ("change_v_flag", &mut j.change_v_flag),
            ("change_initial_v_flag", &mut j.change_initial_v_flag),
            ("new_v_flag", &mut j.new_v_flag),
            ("change_u_flag", &mut j.change_u_flag),
            ("change_initial_u_flag", &mut j.change_initial_u_flag),
            ("new_u_flag", &mut j.new_u_flag),
            ("change_rotation_flag", &mut j.change_rotation_flag),
            (
                "change_initial_rotation_flag",
                &mut j.change_initial_rotation_flag,
            ),
            ("new_rotation_flag", &mut j.new_rotation_flag),
            ("change_D_omega_flag", &mut j.change_d_omega_flag),
            (
                "change_initial_D_omega_flag",
                &mut j.change_initial_d_omega_flag,
            ),
            ("new_D_omega_flag", &mut j.new_d_omega_flag),
            ("change_am_nu_rot_flag", &mut j.change_am_nu_rot_flag),
            (
                "change_initial_am_nu_rot_flag",
                &mut j.change_initial_am_nu_rot_flag,
            ),
            ("new_am_nu_rot_flag", &mut j.new_am_nu_rot_flag),
        ] {
            if let Some(b) = sj.try_get_bool("star_job", key)? {
                *dst = b;
            }
        }
        if let Some(b) =
            sj.try_get_bool("star_job", "use_D_omega_for_am_nu_rot")?
        {
            j.use_d_omega_for_am_nu_rot = b;
        }
        sj.try_usize_into(
            "star_job",
            &mut j.initial_model_number,
            "initial_model_number",
            0,
        )?;
        sj.try_usize_into(
            "star_job",
            &mut j.initial_number_retries,
            "initial_number_retries",
            0,
        )?;
        if let Some(v) = sj.try_get_i64("star_job", "initial_zfracs")? {
            if !(1..=10).contains(&v) {
                return Err(StarError::InvalidInput(format!(
                    "unsupported '&star_job::initial_zfracs' = {v} (expected 1..=10)"
                )));
            }
            j.initial_zfracs = v as i32;
        }
        map_bools!(
            "star_job",
            sj,
            j,
            [
                relax_mass,
                relax_initial_mass,
                relax_mass_scale,
                relax_initial_mass_scale,
                relax_z,
                relax_initial_z,
                change_z,
                change_initial_z,
                relax_y,
                relax_initial_y,
                change_y,
                change_initial_y,
                relax_initial_composition,
            ]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                lg_max_abs_mdot,
                dlgm_per_step,
                change_mass_years_for_dt,
                relax_z_minq,
                relax_z_maxq,
                relax_y_minq,
                relax_y_maxq,
                timescale_for_relax_composition,
            ]
        );
        sj.try_usize_into(
            "star_job",
            &mut j.num_steps_to_relax_composition,
            "num_steps_to_relax_composition",
            0,
        )?;
        map_strs!(
            "star_job",
            sj,
            j,
            [
                relax_composition_filename,
                relax_entropy_filename,
                get_entropy_for_relax_from_eos,
            ]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                timescale_for_relax_entropy,
                max_dt_for_relax_entropy,
                num_timescales_for_relax_entropy,
            ]
        );
        sj.try_usize_into(
            "star_job",
            &mut j.max_steps_to_relax_entropy,
            "max_steps_to_relax_entropy",
            0,
        )?;
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                timescale_for_relax_angular_momentum,
                max_dt_for_relax_angular_momentum,
                num_timescales_for_relax_angular_momentum,
            ]
        );
        sj.try_usize_into(
            "star_job",
            &mut j.max_steps_to_relax_angular_momentum,
            "max_steps_to_relax_angular_momentum",
            0,
        )?;
        map_bools!(
            "star_job",
            sj,
            j,
            [relax_angular_momentum_constant_omega_center]
        );
        map_bools!(
            "star_job",
            sj,
            j,
            [
                set_tau_factor,
                set_initial_tau_factor,
                relax_tau_factor,
                relax_initial_tau_factor,
                relax_core,
                relax_initial_core,
                relax_m_center,
                relax_initial_m_center,
                relax_irradiation,
                relax_initial_irradiation,
            ]
        );
        map_f64s!(
            "star_job",
            sj,
            j,
            [
                set_to_this_tau_factor,
                relax_to_this_tau_factor,
                dlogtau_factor,
                new_core_mass,
                dlg_core_mass_per_step,
                relax_core_years_for_dt,
                relax_irradiation_max_yrs_dt,
            ]
        );
        sj.try_f64_into(
            "star_job",
            &mut j.relax_m_center_dt,
            "relax_M_center_dt",
        )?;
        if let Some(v) =
            sj.try_get_i64("star_job", "relax_irradiation_min_steps")?
        {
            j.relax_irradiation_min_steps = v;
        }
        // `relax_R_center` / `relax_L_center` and their `initial` forms are
        // separate controls (`star/job/run_star_support.f90:2510-2532`).
        map_bools!("star_job", sj, j, [relax_r_center, relax_l_center]);
        sj.try_f64_into(
            "star_job",
            &mut j.new_irradiation_flux,
            "relax_to_this_irrad_flux",
        )?;
        sj.try_f64_into(
            "star_job",
            &mut j.column_depth_for_irradiation,
            "irrad_col_depth",
        )?;
        map_bools!(
            "star_job",
            sj,
            j,
            [
                relax_initial_mass_to_remove_h_env,
                relax_mass_to_remove_h_env,
                remove_surface_by_relax_to_star_cut,
                remove_surface_do_jrot,
                remove_surface_do_entropy,
                remove_surface_turn_off_energy_sources_and_sinks,
            ]
        );
        sj.try_f64_into(
            "star_job",
            &mut j.extra_mass_retained_by_remove_h_env,
            "extra_mass_retained_by_remove_H_env",
        )?;
        if let Some(b) = sj.try_get_bool("star_job", "change_RTI_flag")? {
            j.change_rti_flag = b;
        }
        if let Some(b) =
            sj.try_get_bool("star_job", "change_initial_RTI_flag")?
        {
            j.change_initial_rti_flag = b;
        }
        if let Some(v) =
            sj.try_get_i64("star_job", "steps_to_take_before_terminate")?
        {
            if v < -1 {
                return Err(StarError::InvalidInput(format!(
                    "'&star_job::steps_to_take_before_terminate' must be >= -1, got {v}"
                )));
            }
            j.steps_to_take_before_terminate = v as isize;
        }
        Ok(())
    }

    fn populate_eos_kap_with_options(
        &mut self,
        allow_unsupported_controls: bool,
    ) -> Result<(), StarError> {
        self.populate_eos_and_kap_configs(allow_unsupported_controls)
    }

    fn populate_controls_physics(&mut self) -> Result<(), StarError> {
        let Some(ctrl) = self.sections.get("controls") else {
            return Ok(());
        };
        let c = &mut self.controls;
        map_f64s!(
            "controls",
            ctrl,
            c,
            [
                initial_mass,
                initial_z,
                initial_y,
                initial_he3,
                min_timestep_limit,
                mixing_length_alpha,
                alpha_semiconvection,
                thermohaline_coeff,
                min_d_mix,
                opacity_factor,
                non_nuc_neu_factor,
                max_logt_for_net,
                max_abar_for_burning,
                eps_nuc_factor,
                nonlocal_nico_kap_gamma,
                dtau_gamma_nico_decay_heat,
                dxdt_nuc_factor,
                mesh_delta_coeff,
                varcontrol_target,
                mass_change,
                accretion_h1,
                accretion_he4,
                super_eddington_scaling_factor,
                hot_wind_full_on_t,
                cool_wind_full_on_t,
                reimers_scaling_factor,
                blocker_scaling_factor,
                vink_scaling_factor,
                dutch_scaling_factor,
                irradiation_flux,
                column_depth_for_irradiation,
                rsp_mass,
                rsp_teff,
                rsp_l,
                rsp_x,
                rsp_z,
                l_theta_for_velocity_time_centering,
                p_theta_for_velocity_time_centering,
                max_logt_for_include_p_and_l_in_velocity_time_centering,
                op_split_burn_min_t,
                op_split_burn_eps,
                op_split_burn_odescal,
                op_split_burn_eps_nuc_infall_limit,
                op_split_burn_min_t_for_variable_t_solver,
                sig_term_limit,
                fe56ec_fake_factor,
                min_t_for_fe56ec_fake_factor,
                max_conv_vel_div_csound,
                henyey_mlt_y_param,
                henyey_mlt_nu_param,
                tdc_alpha_d,
                tdc_alpha_r,
                tdc_alpha_pt,
                tdc_alpha_c,
                tdc_alpha_s,
                tdc_alpha_m,
                alpha_rti_diffusion_factor,
                dedt_rti_diffusion_factor,
                dudt_rti_diffusion_factor,
                dlnddt_rti_diffusion_factor,
                composition_rti_diffusion_factor,
                alpha_rti_src_min_v_div_cs,
                alpha_rti_src_min_q,
                alpha_rti_src_max_q,
                rti_a,
                rti_b,
                rti_c,
                rti_d,
                rti_max_alpha,
                rti_smooth_mass,
                rti_smooth_fraction,
                rti_min_dm_behind_shock_for_full_on,
                rti_m_no_boost,
                rti_m_full_boost,
                rti_log_max_boost,
                rti_dm_for_center_eta_nondecreasing,
                rti_d_mix_floor,
                warning_limit_for_max_residual,
                rti_min_m_for_d_mix_floor,
                min_m_rti_factors_full_off,
                max_m_rti_factors_full_on,
                rti_c_x_factor,
                rti_c_x0_frac,
                drag_coefficient,
                min_q_for_drag,
                mlt_pturb_factor,
                pvsc_cq,
                eps_grav_factor,
                velocity_q_upper_bound,
                velocity_tau_lower_bound,
                velocity_logt_lower_bound,
                max_dt_yrs_for_velocity_logt_lower_bound,
                mix_factor,
                pextra_factor,
                fspot,
                xspot,
                min_kap_for_dprad_dm_eqn,
                fixed_psurf,
                fixed_vsurf,
            ]
        );
        ctrl.try_usize_into(
            "controls",
            &mut c.burn_steps_hard_limit,
            "burn_steps_hard_limit",
            0,
        )?;
        if let Some(v) =
            ctrl.try_get_i64("controls", "rti_smooth_iterations")?
        {
            c.rti_smooth_iterations = v;
        }
        ctrl.try_f64_into(
            "controls",
            &mut c.threshold_grad_mu_for_double_point,
            "threshold_grad_mu_for_double_point",
        )?;
        for (dst, key) in [
            (
                &mut c.max_number_of_double_points,
                "max_number_of_double_points",
            ),
            (&mut c.gyre_data_schema, "gyre_data_schema"),
            (&mut c.fgong_ivers, "fgong_ivers"),
        ] {
            let mut v = isize::try_from(*dst).unwrap_or(0);
            ctrl.try_isize_into("controls", &mut v, key)?;
            *dst = i32::try_from(v).map_err(|_| {
                StarError::InvalidInput(format!(
                    "'&controls::{key}' out of range: {v}"
                ))
            })?;
        }
        ctrl.try_str_into(
            "controls",
            &mut c.format_for_osc_data,
            "format_for_osc_data",
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.fgong_zero_a_inside_r,
            "fgong_zero_a_inside_r",
        )?;
        map_strs!(
            "controls",
            ctrl,
            c,
            [
                zams_filename,
                cool_wind_rgb_scheme,
                cool_wind_agb_scheme,
                phase_separation_option,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            c,
            [
                use_ledoux_criterion,
                calculate_brunt_b,
                calculate_brunt_n2,
                do_starspots,
                add_atmosphere_to_pulse_data,
                write_pulse_data_with_profile,
                add_center_point_to_pulse_data,
                add_double_points_to_pulse_data,
                interpolate_rho_for_pulse_data,
                op_split_burn,
                accrete_same_as_surface,
                set_rho_to_dm_div_dv,
                accrete_given_mass_fractions,
                do_element_diffusion,
                do_conv_premix,
                do_phase_separation,
                do_phase_separation_heating,
                use_other_cgrav,
                use_other_alpha_mlt,
                use_other_opacity_factor,
                use_other_before_struct_burn_mix,
                use_other_solver_monitor,
                use_other_wind,
                use_other_adjust_mdot,
                use_other_j_for_adjust_j_lost,
                use_other_torque,
                use_other_torque_implicit,
                use_other_energy,
                use_other_eps_grav,
                use_other_neu,
                use_other_kap,
                report_solver_progress,
                solver_show_correction_info,
                solver_check_everything,
                trace_solver_damping,
                use_other_split_burn,
                use_other_after_struct_burn_mix,
                use_other_am_mixing,
                use_other_eval_fp_ft,
                use_other_eval_i_rot,
                use_other_remove_surface,
                solver_test_partials_write_eos_call_info,
                solver_test_eos_partials,
                solver_test_kap_partials,
                solver_test_net_partials,
                solver_test_atm_partials,
                tdc_hydro_use_mass_interp_face_values,
                tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation,
                tdc_use_density_form_for_eddy_viscosity,
                use_other_mlt_results,
                include_mlt_in_velocity_time_centering,
                use_rsp_form_of_scale_height,
                include_mlt_pturb_in_thermodynamic_gradients,
                use_other_accreting_state,
                use_other_close_gaps,
                use_other_d_mix,
                use_other_brunt_smoothing,
                use_other_brunt,
                use_other_screening,
                use_other_rate_get,
                use_other_surface_pt,
                use_other_pressure,
                use_other_momentum,
                use_other_momentum_implicit,
                include_l_in_velocity_time_centering,
                include_p_in_velocity_time_centering,
                use_p_d_1_div_rho_form_of_work_when_time_centering_velocity,
                nonlocal_nico_decay_heat,
                do_premix_heating,
                include_mlt_corr_to_tdc,
                tdc_include_eturb_in_energy_equation,
                use_drag_energy,
                use_pvsc_art_visc,
                use_time_centered_eps_grav,
                include_composition_in_eps_grav,
                use_gravity_rotation_correction,
                include_rotation_in_total_energy,
                absolute_cumulative_energy_err,
                use_mass_corrections,
                use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn,
                use_dprad_dm_form_of_t_gradient_eqn,
                use_flux_limiting_with_dprad_dm_form,
                use_rsp_l_eqn_outer_bc,
                use_momentum_outer_bc,
                use_zero_pgas_outer_bc,
                use_compression_outer_bc,
                use_fixed_psurf_outer_bc,
                use_fixed_vsurf_outer_bc,
                okay_to_remesh,
                remove_mixing_glitches,
                redo_conv_for_dr_lt_mixing_length,
            ]
        );
        if let Some(v) = ctrl.try_get_f64("controls", "pvsc_zsh")? {
            c.pvsc_zshock = v;
        }
        ctrl.try_f64_into(
            "controls",
            &mut c.gamma_ln_s_eps_grav_full_on,
            "gamma_lns_eps_grav_full_on",
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.gamma_ln_s_eps_grav_full_off,
            "gamma_lns_eps_grav_full_off",
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut c.steps_before_use_tdc,
            "steps_before_use_tdc",
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut c.steps_before_use_velocity_time_centering,
            "steps_before_use_velocity_time_centering",
        )?;
        ctrl.try_bool_into(
            "controls",
            &mut self.job.use_other_build_initial_model,
            "use_other_build_initial_model",
        )?;
        c.accretion_species_id =
            ctrl.try_get_indexed_strings("controls", "accretion_species_id")?;
        c.accretion_species_xa =
            ctrl.try_get_indexed_f64s("controls", "accretion_species_xa")?;

        // Wind scheme names are not validated here: upstream compares them
        // only when `eval_wind_for_scheme` runs and then sets `ierr = -1`
        // for an unknown name (`star/private/winds.f90:399-403`).
        if ctrl
            .try_get_str("controls", "phase_separation_option")?
            .is_some()
            && !matches!(
                c.phase_separation_option
                    .trim()
                    .to_ascii_lowercase()
                    .as_str(),
                "co" | "one"
            )
        {
            return Err(StarError::InvalidInput(format!(
                "unrecognized '&controls::phase_separation_option' option '{}'",
                c.phase_separation_option
            )));
        }

        if let Some(s) = ctrl.try_get_str("controls", "mlt_option")? {
            c.mlt_option = match s.trim_end_matches(' ') {
                "Cox" => MltOption::Cox,
                "Henyey" => MltOption::Henyey,
                "ML1" => MltOption::Ml1,
                "ML2" => MltOption::Ml2,
                "Mihalas" => MltOption::Mihalas,
                "TDC" => MltOption::Tdc,
                "none" => MltOption::None,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::mlt_option' option '{other}'"
                    )));
                }
            };
        }
        if let Some(s) = ctrl.try_get_str("controls", "atm_option")? {
            // `select case` is case-sensitive and ignores only trailing
            // ASCII spaces (`star/private/atm_support.f90:72-104`).
            c.atm_option = match s.trim_end_matches(' ') {
                "T_tau" => AtmOption::TTau,
                "table" => AtmOption::Table,
                "irradiated_grey" => AtmOption::IrradiatedGrey,
                // Trivial atmospheres handled by `get_surf_PT`
                // (`star/private/hydro_vars.f90:862-950`).
                "fixed_Teff" => AtmOption::FixedTeff,
                "fixed_Tsurf" => AtmOption::FixedTsurf,
                "fixed_Psurf" => AtmOption::FixedPsurf,
                "fixed_Psurf_and_Tsurf" => AtmOption::FixedPsurfAndTsurf,
                // Deprecated options such as 'simple_photosphere' stop here (#468).
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized/unsupported '&controls::atm_option' option '{other}' (`star/private/atm_support.f90:900-930`)"
                    )));
                }
            };
        }
        if let Some(s) = ctrl.try_get_str("controls", "atm_table")? {
            // Stored as given; `get_table_id` matches it only when
            // `atm_option == 'table'` (`star/private/atm_support.f90:185-191,
            // 692-733`).
            c.atm_table = String::from(s.trim_end_matches(' '));
        }
        // Upstream (`star/private/atm_support.f90:604-634`) checks
        // `atm_off_table_option` only during evaluation when `atm_option ==
        // 'table'` and `alfa /= 0`; under SPYRES's fail-loudly inlist
        // contract (`#147`), unknown strings are rejected eagerly at parse
        // time (while `get_table` also keeps the evaluation check for
        // programmatic callers).
        if let Some(s) = ctrl.try_get_str("controls", "atm_off_table_option")? {
            c.atm_off_table_option = match s.trim_end_matches(' ') {
                "T_tau" => String::from("T_tau"),
                "" => String::new(),
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::atm_off_table_option' option '{other}' (`star/private/atm_support.f90:606-634`)"
                    )));
                }
            };
        }
        if let Some(s) = ctrl.try_get_str("controls", "atm_t_tau_relation")? {
            // `star/private/atm_support.f90:411-422`.
            c.atm_t_tau_relation = match s.trim_end_matches(' ') {
                "Eddington" => AtmTTauRelation::Eddington,
                "solar_Hopf" => AtmTTauRelation::SolarHopf,
                "Krishna_Swamy" => AtmTTauRelation::KrishnaSwamy,
                "Trampedach_solar" => AtmTTauRelation::TrampedachSolar,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::atm_t_tau_relation' option '{other}'"
                    )));
                }
            };
        }
        if let Some(s) = ctrl.try_get_str("controls", "atm_t_tau_opacity")? {
            // `star/private/atm_support.f90:278-338`.
            c.atm_t_tau_opacity = match s.trim_end_matches(' ') {
                "fixed" => AtmTTauOpacity::Fixed,
                "iterated" => AtmTTauOpacity::Iterated,
                "varying" => AtmTTauOpacity::Varying,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::atm_t_tau_opacity' option '{other}' (`star/private/atm_support.f90:336-340`)"
                    )));
                }
            };
        }
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_t_tau_errtol,
            "atm_t_tau_errtol",
        )?;
        ctrl.try_usize_into(
            "controls",
            &mut c.atm_t_tau_max_iters,
            "atm_t_tau_max_iters",
            0,
        )?;
        ctrl.try_usize_into(
            "controls",
            &mut c.atm_t_tau_max_steps,
            "atm_t_tau_max_steps",
            0,
        )?;
        if let Some(s) =
            ctrl.try_get_str("controls", "atm_irradiated_opacity")?
        {
            // `star/private/atm_support.f90:790-823`.
            c.atm_irradiated_opacity = match s.trim_end() {
                "fixed" => AtmIrradiatedOpacity::Fixed,
                "iterated" => AtmIrradiatedOpacity::Iterated,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::atm_irradiated_opacity' option '{other}' (`star/private/atm_support.f90:790-823`)"
                    )));
                }
            };
        }
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_irradiated_errtol,
            "atm_irradiated_errtol",
        )?;
        map_f64s!(
            "controls",
            ctrl,
            c,
            [atm_build_tau_outer, atm_build_dlogtau, atm_build_errtol]
        );
        ctrl.try_usize_into(
            "controls",
            &mut c.atm_irradiated_max_iters,
            "atm_irradiated_max_iters",
            0,
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_irradiated_t_eq,
            "atm_irradiated_t_eq",
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_irradiated_kap_v_div_kap_th,
            "atm_irradiated_kap_v_div_kap_th",
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_irradiated_kap_v,
            "atm_irradiated_kap_v",
        )?;
        ctrl.try_f64_into(
            "controls",
            &mut c.atm_irradiated_p_surf,
            "atm_irradiated_p_surf",
        )?;
        if !c.atm_irradiated_errtol.is_finite()
            || c.atm_irradiated_errtol <= 0.0
        {
            return Err(StarError::InvalidInput(format!(
                "'&controls::atm_irradiated_errtol' must be > 0, got {}",
                c.atm_irradiated_errtol
            )));
        }
        if !c.atm_irradiated_t_eq.is_finite() || c.atm_irradiated_t_eq < 0.0 {
            return Err(StarError::InvalidInput(format!(
                "'&controls::atm_irradiated_t_eq' must be >= 0, got {}",
                c.atm_irradiated_t_eq
            )));
        }
        if !c.atm_irradiated_kap_v_div_kap_th.is_finite()
            || c.atm_irradiated_kap_v_div_kap_th < 0.0
        {
            return Err(StarError::InvalidInput(format!(
                "'&controls::atm_irradiated_kap_v_div_kap_th' must be >= 0, got {}",
                c.atm_irradiated_kap_v_div_kap_th
            )));
        }
        if !c.atm_irradiated_kap_v.is_finite() || c.atm_irradiated_kap_v < 0.0 {
            return Err(StarError::InvalidInput(format!(
                "'&controls::atm_irradiated_kap_v' must be >= 0, got {}",
                c.atm_irradiated_kap_v
            )));
        }
        if !c.atm_irradiated_p_surf.is_finite()
            || c.atm_irradiated_p_surf <= 0.0
        {
            return Err(StarError::InvalidInput(format!(
                "'&controls::atm_irradiated_p_surf' must be > 0, got {}",
                c.atm_irradiated_p_surf
            )));
        }
        if c.atm_option == AtmOption::IrradiatedGrey {
            if c.atm_irradiated_kap_v_div_kap_th == 0.0
                && c.atm_irradiated_kap_v <= 0.0
            {
                return Err(StarError::InvalidInput(format!(
                    "'&controls::atm_irradiated_kap_v' must be > 0 when atm_irradiated_kap_v_div_kap_th == 0, got {}",
                    c.atm_irradiated_kap_v
                )));
            }
            if c.atm_irradiated_opacity == AtmIrradiatedOpacity::Iterated
                && c.atm_irradiated_max_iters == 0
            {
                return Err(StarError::InvalidInput(String::from(
                    "'&controls::atm_irradiated_max_iters' must be > 0 when atm_irradiated_opacity == 'iterated'",
                )));
            }
        }
        if let Some(s) = ctrl.try_get_str("controls", "screening_mode")? {
            // Kept as given; parsed where it is used (`get_screening_mode`,
            // `star/private/net.f90:562-575`).
            if let Some(mode) = crate::micro::net::screening_option(s) {
                c.screening_mode = mode;
            }
            c.screening_mode_name = s.to_string();
        }
        ctrl.try_bool_into(
            "controls",
            &mut c.no_dedt_form_during_relax,
            "no_dedt_form_during_relax",
        )?;
        if let Some(s) = ctrl.try_get_str("controls", "energy_eqn_option")? {
            c.energy_eqn_option = match s.trim().to_ascii_lowercase().as_str() {
                "dedt" => EnergyEqnOption::Dedt,
                "eps_grav" => EnergyEqnOption::EpsGrav,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::energy_eqn_option' option '{other}'"
                    )));
                }
            };
        }
        if let Some(s) =
            ctrl.try_get_str("controls", "semiconvection_option")?
        {
            c.semiconvection_option = match s.trim_end_matches(' ') {
                "Langer_85 mixing; gradT = gradr" => {
                    SemiconvectionOption::Langer85GradTIsGradr
                }
                "Langer_85" => SemiconvectionOption::Langer85,
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::semiconvection_option' option '{other}'"
                    )));
                }
            };
        }
        if let Some(s) = ctrl.try_get_str("controls", "thermohaline_option")? {
            c.thermohaline_option = match s.trim_end_matches(' ') {
                "Kippenhahn" => ThermohalineOption::Kippenhahn,
                "Traxler_Garaud_Stellmach_11" => {
                    ThermohalineOption::TraxlerGaraudStellmach11
                }
                "Brown_Garaud_Stellmach_13" => {
                    ThermohalineOption::BrownGaraudStellmach13
                }
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::thermohaline_option' option '{other}'"
                    )));
                }
            };
        }
        ctrl.try_isize_into(
            "controls",
            &mut c.rsp_max_num_periods,
            "rsp_max_num_periods",
        )?;
        if let Some(v) =
            ctrl.try_get_i64("controls", "rsp_target_steps_per_cycle")?
        {
            if v <= 0 {
                return Err(StarError::InvalidInput(format!(
                    "'&controls::rsp_target_steps_per_cycle' must be > 0, got {v}"
                )));
            }
            c.rsp_target_steps_per_cycle = v as usize;
        }
        Ok(())
    }

    fn populate_controls_output(&mut self) -> Result<(), StarError> {
        let Some(ctrl) = self.sections.get("controls") else {
            return Ok(());
        };
        let o = &mut self.controls.output;
        map_strs!(
            "controls",
            ctrl,
            o,
            [
                photo_directory,
                log_directory,
                star_history_name,
                star_history_header_name,
                profiles_index_name,
                profile_data_prefix,
                profile_data_suffix,
                profile_data_header_suffix,
                model_data_prefix,
                model_data_suffix,
                controls_data_prefix,
                controls_data_suffix,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            o,
            [
                do_history_file,
                write_profiles_flag,
                write_model_with_profile,
                write_controls_info_with_profile,
                keep_surface_point_for_pulse_data,
                profile_header_include_sys_details,
                get_delta_nu_from_scaled_solar,
                delta_pg_traditional,
                report_max_infall_inside_fe_core,
            ]
        );
        map_f64s!(
            "controls",
            ctrl,
            o,
            [
                mixing_d_limit_for_log,
                burn_min1,
                burn_min2,
                center_avg_value_dq,
                surface_avg_abundance_dq,
                surf_avg_tau_min,
                surf_avg_tau,
                nu_max_sun,
                delta_nu_sun,
                astero_teff_sun,
                delta_pg_mode_freq,
                max_conv_vel_div_csound_maxq,
                gamma1_limit_max_q,
                gamma1_limit_max_v_div_vesc,
                max_x_for_conv_timescale,
                min_x_for_conv_timescale,
                max_q_for_conv_timescale,
                min_q_for_conv_timescale,
                min_q_for_dt_div_min_dr_div_cs_limit,
                max_q_for_dt_div_min_dr_div_cs_limit,
                min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit,
                min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit,
                warn_when_large_rel_run_e_err,
                warn_when_large_virial_thm_rel_err,
                max_safe_logt_for_rates,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            o,
            [report_ierr, warn_rates_for_high_temp]
        );
        ctrl.try_usize_into(
            "controls",
            &mut o.min_k_for_dt_div_min_dr_div_cs_limit,
            "min_k_for_dt_div_min_dr_div_cs_limit",
            1,
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut o.photo_interval,
            "photo_interval",
        )?;
        ctrl.try_usize_into(
            "controls",
            &mut o.photo_digits,
            "photo_digits",
            1,
        )?;
        if o.photo_digits > 18 {
            return Err(StarError::InvalidInput(format!(
                "'&controls::photo_digits' must be in 1..=18, got {}",
                o.photo_digits
            )));
        }
        // Terminal header, summary and trace controls
        // (`star/private/do_one_utils.f90:116-501`).
        ctrl.try_str_into(
            "controls",
            &mut o.extra_terminal_output_file,
            "extra_terminal_output_file",
        )?;
        ctrl.try_i64_into(
            "controls",
            &mut o.write_header_frequency,
            "write_header_frequency",
        )?;
        ctrl.try_str_into(
            "controls",
            &mut o.terminal_show_age_units,
            "terminal_show_age_units",
        )?;
        ctrl.try_str_into(
            "controls",
            &mut o.terminal_show_timestep_units,
            "terminal_show_timestep_units",
        )?;
        ctrl.try_bool_into(
            "controls",
            &mut o.terminal_show_log_dt,
            "terminal_show_log_dt",
        )?;
        ctrl.try_bool_into(
            "controls",
            &mut o.terminal_show_log_age,
            "terminal_show_log_age",
        )?;
        let trace_names = ctrl.try_get_indexed_strings_bounded(
            "controls",
            "trace_history_value_name",
            Some(o.trace_history_value_name.len()),
        )?;
        for (dst, name) in
            o.trace_history_value_name.iter_mut().zip(trace_names)
        {
            *dst = name;
        }
        ctrl.try_isize_into(
            "controls",
            &mut o.terminal_interval,
            "terminal_interval",
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut o.num_trace_history_values,
            "num_trace_history_values",
        )?;
        ctrl.try_usize_into(
            "controls",
            &mut o.history_interval,
            "history_interval",
            0,
        )?;
        ctrl.try_usize_into(
            "controls",
            &mut o.profile_interval,
            "profile_interval",
            0,
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut o.priority_profile_interval,
            "priority_profile_interval",
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut o.max_num_profile_zones,
            "max_num_profile_zones",
        )?;
        ctrl.try_isize_into(
            "controls",
            &mut o.max_num_profile_models,
            "max_num_profile_models",
        )?;
        ctrl.try_isize_into("controls", &mut o.profile_model, "profile_model")?;
        ctrl.try_str_into(
            "controls",
            &mut self.job.pulse_data_format,
            "pulse_data_format",
        )?;
        if ctrl.try_get_str("controls", "pulse_data_format")?.is_some() {
            match self
                .job
                .pulse_data_format
                .trim()
                .to_ascii_lowercase()
                .as_str()
            {
                "" | "gyre" | "fgong" | "osc" | "gsm" | "saio" | "cafein"
                | "gr1d" => {}
                other => {
                    return Err(StarError::InvalidInput(format!(
                        "unrecognized '&controls::pulse_data_format' option '{other}'"
                    )));
                }
            }
        }
        Ok(())
    }

    fn populate_colors(&mut self) -> Result<(), StarError> {
        let Some(sec) = self.sections.get("colors") else {
            return Ok(());
        };
        let c = &mut self.controls.colors;
        sec.try_bool_into("colors", &mut c.use_colors, "use_colors")?;
        sec.try_str_into("colors", &mut c.instrument, "instrument")?;
        sec.try_str_into("colors", &mut c.stellar_atm, "stellar_atm")?;
        sec.try_str_into("colors", &mut c.vega_sed, "vega_sed")?;
        sec.try_f64_into("colors", &mut c.distance, "distance")?;
        sec.try_bool_into("colors", &mut c.make_csv, "make_csv")?;
        sec.try_str_into(
            "colors",
            &mut c.colors_results_directory,
            "colors_results_directory",
        )?;
        sec.try_str_into("colors", &mut c.mag_system, "mag_system")?;
        sec.try_bool_into("colors", &mut c.sed_per_model, "sed_per_model")?;
        sec.try_f64_into("colors", &mut c.z_over_x_ref, "z_over_x_ref")?;
        // `read_namelist` (`colors/private/colors_ctrls_io.f90:62-73`) stores the
        // values without checking `mag_system`, `distance`, `z_over_x_ref`
        // or the path strings (#1157); the colors module acts on them.
        Ok(())
    }
}

/// Maps an upstream `atm_table` string to the corresponding `spyres_atm` table ID.
pub(crate) fn atm_table_id(name: &str) -> Option<i32> {
    // `get_table_id` (`star/private/atm_support.f90:692-733`): exact match.
    spyres_atm::get_table_id(name).ok()
}

#[cfg(test)]
#[path = "../unit_tests/inline/inlist_populate.rs"]
mod tests;
