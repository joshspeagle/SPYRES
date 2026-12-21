// SPDX-License-Identifier: GPL-3.0-or-later
//! Exhaustive bit-exact SHA-256 control-struct digests for `StarJobControls`,
//! `StarControls`, `EosConfig`, and `KapConfig` (`#1827`).
//!
//! Zero-wildcard struct destructuring guarantees adding any field fails
//! compilation until it is included here.

use spyres_eos::{
    CmsConfig, EosConfig, FreeEosConfig, HelmConfig, OpalScvhConfig, PcConfig,
    SkyeConfig,
};
use spyres_kap::KapConfig;

use crate::controls::diffusion::DiffusionControls;
use crate::controls::misc::MiscControls;
use crate::controls::mix_wind::{
    MixWindControls, OvershootParamSet, PredictiveParamSet,
};
use crate::controls::op_mono::OpMonoControls;
use crate::controls::output::OutputControls;
use crate::controls::star_job::StarJobControls;
use crate::controls::star_job_misc::StarJobMisc;
use crate::controls::timestep_stop::TimestepStopControls;
use crate::controls::{ColorsControls, StarControls};
use crate::rsp::config::{Rsp2Controls, RspConfig};

/// Deterministic canonical recorder capturing field paths and exact
/// IEEE-754 bit patterns (`#1827`).
#[derive(Debug, Default)]
pub struct ControlDigestRecorder {
    entries: Vec<(String, String)>,
}

impl ControlDigestRecorder {
    /// Creates an empty recorder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Consumes the recorder into `(field_path, canonical_value)` entries.
    #[must_use]
    pub fn into_entries(self) -> Vec<(String, String)> {
        self.entries
    }

    /// Computes a deterministic SHA-256 hex digest over all recorded entries.
    #[must_use]
    pub fn sha256_hex(&self) -> String {
        let mut bytes = Vec::new();
        for (k, v) in &self.entries {
            bytes.extend_from_slice(&(k.len() as u64).to_le_bytes());
            bytes.extend_from_slice(k.as_bytes());
            bytes.extend_from_slice(&(v.len() as u64).to_le_bytes());
            bytes.extend_from_slice(v.as_bytes());
        }
        spyres_utils::sha256::compute_sha256_bytes(&bytes)
    }

    /// Records a `f64` using its exact IEEE-754 bit pattern.
    pub fn f64(&mut self, path: &str, val: f64) {
        self.entries.push((
            path.to_owned(),
            format!("f64:{:#018x}:{val:?}", val.to_bits()),
        ));
    }

    /// Records a `bool`.
    pub fn bool(&mut self, path: &str, val: bool) {
        self.entries.push((path.to_owned(), format!("bool:{val}")));
    }

    /// Records an `i64`.
    pub fn i64(&mut self, path: &str, val: i64) {
        self.entries.push((path.to_owned(), format!("i64:{val}")));
    }

    /// Records an `isize`.
    pub fn isize(&mut self, path: &str, val: isize) {
        self.entries.push((path.to_owned(), format!("isize:{val}")));
    }

    /// Records a `usize`.
    pub fn usize(&mut self, path: &str, val: usize) {
        self.entries.push((path.to_owned(), format!("usize:{val}")));
    }

    /// Records a UTF-8 string.
    pub fn str(&mut self, path: &str, val: &str) {
        self.entries.push((path.to_owned(), format!("str:{val:?}")));
    }

    /// Records an `Option<f64>` with exact bit pattern when `Some`.
    pub fn opt_f64(&mut self, path: &str, val: Option<f64>) {
        match val {
            Some(v) => self.f64(path, v),
            None => self.entries.push((path.to_owned(), String::from("none"))),
        }
    }

    /// Records an `Option<usize>`.
    pub fn opt_usize(&mut self, path: &str, val: Option<usize>) {
        match val {
            Some(v) => self.usize(path, v),
            None => self.entries.push((path.to_owned(), String::from("none"))),
        }
    }

    /// Records an `Option<i64>`.
    pub fn opt_i64(&mut self, path: &str, val: Option<i64>) {
        match val {
            Some(v) => self.i64(path, v),
            None => self.entries.push((path.to_owned(), String::from("none"))),
        }
    }

    /// Records an `Option<bool>`.
    pub fn opt_bool(&mut self, path: &str, val: Option<bool>) {
        match val {
            Some(v) => self.bool(path, v),
            None => self.entries.push((path.to_owned(), String::from("none"))),
        }
    }

    /// Records an `Option<&str>`.
    pub fn opt_str(&mut self, path: &str, val: Option<&str>) {
        match val {
            Some(v) => self.str(path, v),
            None => self.entries.push((path.to_owned(), String::from("none"))),
        }
    }

    /// Records a `Debug`-formatted enum or value.
    pub fn debug<T: std::fmt::Debug>(&mut self, path: &str, val: &T) {
        self.entries.push((path.to_owned(), format!("dbg:{val:?}")));
    }

    /// Records a slice of `f64` values element by element with exact bits.
    pub fn slice_f64(&mut self, path: &str, vals: &[f64]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.f64(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a slice of `i64` values.
    pub fn slice_i64(&mut self, path: &str, vals: &[i64]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.i64(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a slice of `i32` values.
    pub fn slice_i32(&mut self, path: &str, vals: &[i32]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.i64(&format!("{path}[{i}]"), i64::from(v));
        }
    }

    /// Records a slice of `isize` values.
    pub fn slice_isize(&mut self, path: &str, vals: &[isize]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.isize(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a slice of `usize` values.
    pub fn slice_usize(&mut self, path: &str, vals: &[usize]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.usize(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a slice of `bool` values.
    pub fn slice_bool(&mut self, path: &str, vals: &[bool]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, &v) in vals.iter().enumerate() {
            self.bool(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a slice of `String` values.
    pub fn slice_str(&mut self, path: &str, vals: &[String]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, v) in vals.iter().enumerate() {
            self.str(&format!("{path}[{i}]"), v);
        }
    }

    /// Records a ragged 2D `Vec<Vec<f64>>` matrix with exact bits.
    pub fn mat_f64(&mut self, path: &str, vals: &[Vec<f64>]) {
        self.usize(&format!("{path}.__len"), vals.len());
        for (i, row) in vals.iter().enumerate() {
            self.slice_f64(&format!("{path}[{i}]"), row);
        }
    }
}

/// Computes `(field_path, left_val, right_val)` mismatches between two
/// recorded control snapshots.
#[must_use]
pub fn diff_recorded_entries(
    left: &[(String, String)],
    right: &[(String, String)],
) -> Vec<(String, String, String)> {
    let mut diffs = Vec::new();
    let max_len = left.len().max(right.len());
    for i in 0..max_len {
        match (left.get(i), right.get(i)) {
            (Some((lk, lv)), Some((rk, rv))) if lk == rk && lv == rv => {}
            (Some((lk, lv)), Some((rk, rv))) => {
                let label = if lk == rk {
                    lk.clone()
                } else {
                    format!("{lk} vs {rk}")
                };
                diffs.push((label, lv.clone(), rv.clone()));
            }
            (Some((lk, lv)), None) => {
                diffs.push((lk.clone(), lv.clone(), String::from("<missing>")));
            }
            (None, Some((rk, rv))) => {
                diffs.push((rk.clone(), String::from("<missing>"), rv.clone()));
            }
            (None, None) => {}
        }
    }
    diffs
}

#[allow(clippy::too_many_lines)]
fn rec_star_controls(
    val: &StarControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let StarControls {
        initial_mass,
        initial_z,
        initial_y,
        initial_he3,
        zbase,
        zams_filename,
        max_model_number,
        max_age,
        max_age_in_seconds,
        max_number_retries,
        relax_max_number_retries,
        relax_dy,
        relax_dlnz,
        max_years_for_timestep,
        min_timestep_limit,
        mixing_length_alpha,
        mlt_option,
        use_ledoux_criterion,
        alpha_semiconvection,
        semiconvection_option,
        thermohaline_coeff,
        thermohaline_option,
        pextra_factor,
        do_starspots,
        fspot,
        xspot,
        min_d_mix,
        remove_mixing_glitches,
        redo_conv_for_dr_lt_mixing_length,
        atm_option,
        atm_table,
        atm_off_table_option,
        atm_t_tau_relation,
        atm_t_tau_opacity,
        atm_t_tau_errtol,
        atm_t_tau_max_iters,
        atm_t_tau_max_steps,
        atm_build_tau_outer,
        atm_build_dlogtau,
        atm_build_errtol,
        atm_irradiated_opacity,
        atm_irradiated_errtol,
        atm_irradiated_max_iters,
        atm_irradiated_t_eq,
        atm_irradiated_kap_v_div_kap_th,
        atm_irradiated_kap_v,
        atm_irradiated_p_surf,
        tau_factor,
        opacity_factor,
        use_simple_es_for_kap,
        use_starting_composition_for_kap,
        opacity_max,
        opacity_min,
        non_nuc_neu_factor,
        max_logt_for_net,
        net_logtcut_lo,
        net_logtcut_lim,
        max_abar_for_burning,
        op_split_burn,
        eps_nuc_factor,
        dxdt_nuc_factor,
        weak_rate_factor,
        reaction_neuqs_factor,
        max_abs_eps_nuc,
        screening_mode,
        screening_mode_name,
        calculate_brunt_b,
        calculate_brunt_n2,
        add_atmosphere_to_pulse_data,
        write_pulse_data_with_profile,
        add_center_point_to_pulse_data,
        add_double_points_to_pulse_data,
        interpolate_rho_for_pulse_data,
        threshold_grad_mu_for_double_point,
        max_number_of_double_points,
        gyre_data_schema,
        fgong_ivers,
        format_for_osc_data,
        fgong_zero_a_inside_r,
        energy_eqn_option,
        no_dedt_form_during_relax,
        okay_to_remesh,
        mesh_delta_coeff,
        varcontrol_target,
        solver_max_tries_before_reject,
        max_tries1,
        max_tries_for_retry,
        max_tries_after_5_retries,
        max_tries_after_10_retries,
        max_tries_after_20_retries,
        tol_correction_norm,
        tol_max_correction,
        v_flag,
        u_flag,
        rotation_flag,
        w_div_wc_flag,
        j_rot_flag,
        d_omega_flag,
        am_nu_rot_flag,
        rsp_flag,
        set_rho_to_dm_div_dv,
        rsp2_flag,
        do_element_diffusion,
        do_conv_premix,
        do_phase_separation,
        do_phase_separation_heating,
        phase_separation_option,
        irradiation_flux,
        column_depth_for_irradiation,
        use_momentum_outer_bc,
        use_zero_pgas_outer_bc,
        use_compression_outer_bc,
        use_fixed_psurf_outer_bc,
        fixed_psurf,
        use_fixed_vsurf_outer_bc,
        fixed_vsurf,
        mass_change,
        accrete_same_as_surface,
        accrete_given_mass_fractions,
        accretion_h1,
        accretion_he4,
        accretion_species_id,
        accretion_species_xa,
        super_eddington_scaling_factor,
        hot_wind_full_on_t,
        cool_wind_full_on_t,
        reimers_scaling_factor,
        blocker_scaling_factor,
        vink_scaling_factor,
        dutch_scaling_factor,
        cool_wind_rgb_scheme,
        cool_wind_agb_scheme,
        stop_near_zams,
        lnuc_div_l_zams_limit,
        xa_central_lower_limit_species,
        xa_central_lower_limit,
        xa_central_upper_limit_species,
        xa_central_upper_limit,
        log_l_upper_limit,
        log_l_lower_limit,
        teff_upper_limit,
        teff_lower_limit,
        log_teff_upper_limit,
        log_teff_lower_limit,
        log_center_temp_upper_limit,
        log_center_temp_lower_limit,
        log_center_density_upper_limit,
        log_center_density_lower_limit,
        log_max_temp_upper_limit,
        log_g_upper_limit,
        log_g_lower_limit,
        log_psurf_upper_limit,
        log_rsurf_upper_limit,
        center_r_lower_limit,
        he_core_mass_limit,
        co_core_mass_limit,
        one_core_mass_limit,
        envelope_mass_limit,
        he_layer_mass_lower_limit,
        power_nuc_burn_upper_limit,
        power_nuc_burn_lower_limit,
        power_he_burn_upper_limit,
        star_mass_max_limit,
        star_mass_min_limit,
        remnant_mass_min_limit,
        star_species_mass_min_limit,
        star_species_mass_min_limit_iso,
        star_species_mass_max_limit,
        star_species_mass_max_limit_iso,
        fe_core_infall_limit,
        v_surf_div_v_kh_upper_limit,
        gamma_center_limit,
        v_surf_div_v_esc_limit,
        surf_omega_div_omega_crit_limit,
        conv_core_gap_dq_limit,
        stop_at_phase_tp_agb,
        stop_at_phase_c_burn,
        stop_at_phase_ne_burn,
        stop_at_phase_o_burn,
        rsp_max_num_periods,
        rsp_target_steps_per_cycle,
        rsp_mass,
        rsp_teff,
        rsp_l,
        rsp_x,
        rsp_z,
        rsp,
        rsp2,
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
        tdc_hydro_use_mass_interp_face_values,
        tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation,
        tdc_use_density_form_for_eddy_viscosity,
        use_other_mlt_results,
        use_other_accreting_state,
        use_other_close_gaps,
        use_other_d_mix,
        use_other_brunt_smoothing,
        use_other_brunt,
        use_other_screening,
        use_other_rate_get,
        use_other_surface_pt,
        use_other_pressure,
        use_other_overshooting_scheme,
        use_other_momentum,
        use_other_momentum_implicit,
        x_ctrl,
        x_integer_ctrl,
        x_logical_ctrl,
        x_character_ctrl,
        using_velocity_time_centering,
        steps_before_use_velocity_time_centering,
        include_l_in_velocity_time_centering,
        include_p_in_velocity_time_centering,
        l_theta_for_velocity_time_centering,
        p_theta_for_velocity_time_centering,
        max_logt_for_include_p_and_l_in_velocity_time_centering,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity,
        include_mlt_pturb_in_thermodynamic_gradients,
        include_mlt_in_velocity_time_centering,
        use_rsp_form_of_scale_height,
        do_normalize_dqs_as_part_of_set_qs,
        op_split_burn_min_t,
        op_split_burn_eps,
        op_split_burn_odescal,
        op_split_burn_eps_nuc_infall_limit,
        op_split_burn_min_t_for_variable_t_solver,
        burn_steps_hard_limit,
        nonlocal_nico_decay_heat,
        nonlocal_nico_kap_gamma,
        dtau_gamma_nico_decay_heat,
        do_premix_heating,
        sig_term_limit,
        fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor,
        max_conv_vel_div_csound,
        henyey_mlt_y_param,
        henyey_mlt_nu_param,
        steps_before_use_tdc,
        tdc_alpha_d,
        tdc_alpha_r,
        tdc_alpha_pt,
        tdc_alpha_c,
        tdc_alpha_s,
        tdc_alpha_m,
        include_mlt_corr_to_tdc,
        tdc_include_eturb_in_energy_equation,
        rti_flag,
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
        rti_smooth_iterations,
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
        use_drag_energy,
        drag_coefficient,
        min_q_for_drag,
        mlt_pturb_factor,
        use_pvsc_art_visc,
        pvsc_cq,
        pvsc_zshock,
        use_time_centered_eps_grav,
        include_composition_in_eps_grav,
        eps_grav_factor,
        gamma_ln_s_eps_grav_full_on,
        gamma_ln_s_eps_grav_full_off,
        use_gravity_rotation_correction,
        use_mass_corrections,
        use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn,
        use_dprad_dm_form_of_t_gradient_eqn,
        use_flux_limiting_with_dprad_dm_form,
        min_kap_for_dprad_dm_eqn,
        use_rsp_l_eqn_outer_bc,
        velocity_q_upper_bound,
        velocity_tau_lower_bound,
        velocity_logt_lower_bound,
        max_dt_yrs_for_velocity_logt_lower_bound,
        do_burn,
        do_mix,
        mix_factor,
        include_l_in_correction_limits,
        include_v_in_correction_limits,
        include_u_in_correction_limits,
        include_w_in_correction_limits,
        correction_xa_limit,
        ignore_species_in_max_correction,
        xa_scale,
        min_chem_eqn_scale,
        dedt_eqn_r_scale,
        convergence_ignore_equl_residuals,
        convergence_ignore_alpha_rti_residuals,
        tol_residual_norm1,
        tol_max_residual1,
        iter_for_resid_tol2,
        tol_residual_norm2,
        tol_max_residual2,
        iter_for_resid_tol3,
        tol_residual_norm3,
        tol_max_residual3,
        use_gold_tolerances,
        steps_before_use_gold_tolerances,
        max_t_for_gold_tolerances,
        gold_tol_residual_norm1,
        gold_tol_max_residual1,
        gold_iter_for_resid_tol2,
        gold_tol_residual_norm2,
        gold_tol_max_residual2,
        gold_iter_for_resid_tol3,
        gold_tol_residual_norm3,
        gold_tol_max_residual3,
        use_gold2_tolerances,
        steps_before_use_gold2_tolerances,
        gold2_tol_residual_norm1,
        gold2_tol_max_residual1,
        gold2_iter_for_resid_tol2,
        gold2_tol_residual_norm2,
        gold2_tol_max_residual2,
        gold2_iter_for_resid_tol3,
        gold2_tol_residual_norm3,
        gold2_tol_max_residual3,
        solver_itermin,
        solver_test_partials_dx_0,
        solver_test_partials_k,
        solver_test_partials_k_low,
        solver_test_partials_k_high,
        solver_test_partials_call_number,
        solver_test_partials_iter_number,
        solver_test_partials_var_name,
        solver_test_partials_show_dx_var_name,
        solver_test_partials_sink_name,
        solver_test_partials_equ_name,
        solver_test_eos_partials,
        solver_test_kap_partials,
        solver_test_net_partials,
        solver_test_atm_partials,
        solver_test_partials_write_eos_call_info,
        solver_itermin_until_reduce_min_corr_coeff,
        solver_reduced_min_corr_coeff,
        tiny_corr_coeff_limit,
        scale_correction_norm,
        corr_param_factor,
        scale_max_correction,
        ignore_too_large_correction,
        corr_coeff_limit,
        tiny_corr_factor,
        ignore_min_corr_coeff_for_scale_max_correction,
        corr_norm_jump_limit,
        max_corr_jump_limit,
        resid_norm_jump_limit,
        max_resid_jump_limit,
        tol_correction_high_t_limit,
        tol_correction_norm_high_t,
        tol_max_correction_high_t,
        tol_correction_extreme_t_limit,
        tol_correction_norm_extreme_t,
        tol_max_correction_extreme_t,
        tol_bad_max_correction,
        bad_max_correction_series_limit,
        relax_use_gold_tolerances,
        relax_solver_iters_timestep_limit,
        relax_tol_correction_norm,
        relax_tol_max_correction,
        relax_tol_residual_norm1,
        relax_tol_max_residual1,
        relax_iter_for_resid_tol2,
        relax_tol_residual_norm2,
        relax_tol_max_residual2,
        relax_iter_for_resid_tol3,
        relax_tol_residual_norm3,
        relax_tol_max_residual3,
        relax_maxt_for_gold_tolerances,
        min_xa_hard_limit,
        min_xa_hard_limit_for_hight,
        logt_max_for_min_xa_hard_limit,
        logt_min_for_min_xa_hard_limit_for_hight,
        sum_xa_hard_limit,
        sum_xa_hard_limit_for_hight,
        logt_max_for_sum_xa_hard_limit,
        logt_min_for_sum_xa_hard_limit_for_hight,
        do_solver_damping_for_neg_xa,
        scale_max_correction_for_negative_surf_lum,
        max_frac_for_negative_surf_lum,
        hydro_mtx_max_allowed_abs_dlogt,
        hydro_mtx_max_allowed_abs_dlogrho,
        min_logt_for_hydro_mtx_max_allowed,
        hydro_mtx_max_allowed_logt,
        hydro_mtx_max_allowed_logrho,
        hydro_mtx_min_allowed_logt,
        hydro_mtx_min_allowed_logrho,
        xa_clip_limit,
        rti_energy_floor,
        max_num_surf_revisions,
        max_abs_rel_change_surf_lns,
        max_tries_for_implicit_wind,
        iwind_tolerance,
        iwind_lambda,
        include_rotation_in_total_energy,
        absolute_cumulative_energy_err,
        stop_for_bad_nums,
        use_dgesvx_in_bcyclic,
        use_equilibration_in_dgesvx,
        report_min_rcond_from_dgesxv,
        mix_wind,
        ts_stop,
        output,
        misc,
        diffusion,
        op_mono,
        colors,
    } = val;
    rec.f64(&format!("{prefix}.initial_mass"), *initial_mass);
    rec.f64(&format!("{prefix}.initial_z"), *initial_z);
    rec.f64(&format!("{prefix}.initial_y"), *initial_y);
    rec.f64(&format!("{prefix}.initial_he3"), *initial_he3);
    rec.f64(&format!("{prefix}.zbase"), *zbase);
    rec.str(&format!("{prefix}.zams_filename"), zams_filename);
    rec.opt_usize(&format!("{prefix}.max_model_number"), *max_model_number);
    rec.f64(&format!("{prefix}.max_age"), *max_age);
    rec.opt_f64(&format!("{prefix}.max_age_in_seconds"), *max_age_in_seconds);
    rec.isize(&format!("{prefix}.max_number_retries"), *max_number_retries);
    rec.isize(
        &format!("{prefix}.relax_max_number_retries"),
        *relax_max_number_retries,
    );
    rec.f64(&format!("{prefix}.relax_dy"), *relax_dy);
    rec.f64(&format!("{prefix}.relax_dlnz"), *relax_dlnz);
    rec.f64(
        &format!("{prefix}.max_years_for_timestep"),
        *max_years_for_timestep,
    );
    rec.f64(&format!("{prefix}.min_timestep_limit"), *min_timestep_limit);
    rec.f64(
        &format!("{prefix}.mixing_length_alpha"),
        *mixing_length_alpha,
    );
    rec.debug(&format!("{prefix}.mlt_option"), mlt_option);
    rec.bool(
        &format!("{prefix}.use_ledoux_criterion"),
        *use_ledoux_criterion,
    );
    rec.f64(
        &format!("{prefix}.alpha_semiconvection"),
        *alpha_semiconvection,
    );
    rec.debug(
        &format!("{prefix}.semiconvection_option"),
        semiconvection_option,
    );
    rec.f64(&format!("{prefix}.thermohaline_coeff"), *thermohaline_coeff);
    rec.debug(
        &format!("{prefix}.thermohaline_option"),
        thermohaline_option,
    );
    rec.f64(&format!("{prefix}.pextra_factor"), *pextra_factor);
    rec.bool(&format!("{prefix}.do_starspots"), *do_starspots);
    rec.f64(&format!("{prefix}.fspot"), *fspot);
    rec.f64(&format!("{prefix}.xspot"), *xspot);
    rec.f64(&format!("{prefix}.min_d_mix"), *min_d_mix);
    rec.bool(
        &format!("{prefix}.remove_mixing_glitches"),
        *remove_mixing_glitches,
    );
    rec.bool(
        &format!("{prefix}.redo_conv_for_dr_lt_mixing_length"),
        *redo_conv_for_dr_lt_mixing_length,
    );
    rec.debug(&format!("{prefix}.atm_option"), atm_option);
    rec.str(&format!("{prefix}.atm_table"), atm_table);
    rec.str(
        &format!("{prefix}.atm_off_table_option"),
        atm_off_table_option,
    );
    rec.debug(&format!("{prefix}.atm_t_tau_relation"), atm_t_tau_relation);
    rec.debug(&format!("{prefix}.atm_t_tau_opacity"), atm_t_tau_opacity);
    rec.f64(&format!("{prefix}.atm_t_tau_errtol"), *atm_t_tau_errtol);
    rec.usize(
        &format!("{prefix}.atm_t_tau_max_iters"),
        *atm_t_tau_max_iters,
    );
    rec.usize(
        &format!("{prefix}.atm_t_tau_max_steps"),
        *atm_t_tau_max_steps,
    );
    rec.f64(
        &format!("{prefix}.atm_build_tau_outer"),
        *atm_build_tau_outer,
    );
    rec.f64(&format!("{prefix}.atm_build_dlogtau"), *atm_build_dlogtau);
    rec.f64(&format!("{prefix}.atm_build_errtol"), *atm_build_errtol);
    rec.debug(
        &format!("{prefix}.atm_irradiated_opacity"),
        atm_irradiated_opacity,
    );
    rec.f64(
        &format!("{prefix}.atm_irradiated_errtol"),
        *atm_irradiated_errtol,
    );
    rec.usize(
        &format!("{prefix}.atm_irradiated_max_iters"),
        *atm_irradiated_max_iters,
    );
    rec.f64(
        &format!("{prefix}.atm_irradiated_t_eq"),
        *atm_irradiated_t_eq,
    );
    rec.f64(
        &format!("{prefix}.atm_irradiated_kap_v_div_kap_th"),
        *atm_irradiated_kap_v_div_kap_th,
    );
    rec.f64(
        &format!("{prefix}.atm_irradiated_kap_v"),
        *atm_irradiated_kap_v,
    );
    rec.f64(
        &format!("{prefix}.atm_irradiated_p_surf"),
        *atm_irradiated_p_surf,
    );
    rec.f64(&format!("{prefix}.tau_factor"), *tau_factor);
    rec.f64(&format!("{prefix}.opacity_factor"), *opacity_factor);
    rec.bool(
        &format!("{prefix}.use_simple_es_for_kap"),
        *use_simple_es_for_kap,
    );
    rec.bool(
        &format!("{prefix}.use_starting_composition_for_kap"),
        *use_starting_composition_for_kap,
    );
    rec.f64(&format!("{prefix}.opacity_max"), *opacity_max);
    rec.f64(&format!("{prefix}.opacity_min"), *opacity_min);
    rec.f64(&format!("{prefix}.non_nuc_neu_factor"), *non_nuc_neu_factor);
    rec.f64(&format!("{prefix}.max_logt_for_net"), *max_logt_for_net);
    rec.f64(&format!("{prefix}.net_logtcut_lo"), *net_logtcut_lo);
    rec.f64(&format!("{prefix}.net_logtcut_lim"), *net_logtcut_lim);
    rec.f64(
        &format!("{prefix}.max_abar_for_burning"),
        *max_abar_for_burning,
    );
    rec.bool(&format!("{prefix}.op_split_burn"), *op_split_burn);
    rec.f64(&format!("{prefix}.eps_nuc_factor"), *eps_nuc_factor);
    rec.f64(&format!("{prefix}.dxdt_nuc_factor"), *dxdt_nuc_factor);
    rec.f64(&format!("{prefix}.weak_rate_factor"), *weak_rate_factor);
    rec.f64(
        &format!("{prefix}.reaction_neuqs_factor"),
        *reaction_neuqs_factor,
    );
    rec.f64(&format!("{prefix}.max_abs_eps_nuc"), *max_abs_eps_nuc);
    rec.debug(&format!("{prefix}.screening_mode"), screening_mode);
    rec.str(
        &format!("{prefix}.screening_mode_name"),
        screening_mode_name,
    );
    rec.bool(&format!("{prefix}.calculate_brunt_b"), *calculate_brunt_b);
    rec.bool(&format!("{prefix}.calculate_brunt_n2"), *calculate_brunt_n2);
    rec.bool(
        &format!("{prefix}.add_atmosphere_to_pulse_data"),
        *add_atmosphere_to_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.write_pulse_data_with_profile"),
        *write_pulse_data_with_profile,
    );
    rec.bool(
        &format!("{prefix}.add_center_point_to_pulse_data"),
        *add_center_point_to_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.add_double_points_to_pulse_data"),
        *add_double_points_to_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.interpolate_rho_for_pulse_data"),
        *interpolate_rho_for_pulse_data,
    );
    rec.f64(
        &format!("{prefix}.threshold_grad_mu_for_double_point"),
        *threshold_grad_mu_for_double_point,
    );
    rec.i64(
        &format!("{prefix}.max_number_of_double_points"),
        i64::from(*max_number_of_double_points),
    );
    rec.i64(
        &format!("{prefix}.gyre_data_schema"),
        i64::from(*gyre_data_schema),
    );
    rec.i64(&format!("{prefix}.fgong_ivers"), i64::from(*fgong_ivers));
    rec.str(
        &format!("{prefix}.format_for_osc_data"),
        format_for_osc_data,
    );
    rec.f64(
        &format!("{prefix}.fgong_zero_a_inside_r"),
        *fgong_zero_a_inside_r,
    );
    rec.debug(&format!("{prefix}.energy_eqn_option"), energy_eqn_option);
    rec.bool(
        &format!("{prefix}.no_dedt_form_during_relax"),
        *no_dedt_form_during_relax,
    );
    rec.bool(&format!("{prefix}.okay_to_remesh"), *okay_to_remesh);
    rec.f64(&format!("{prefix}.mesh_delta_coeff"), *mesh_delta_coeff);
    rec.f64(&format!("{prefix}.varcontrol_target"), *varcontrol_target);
    rec.usize(
        &format!("{prefix}.solver_max_tries_before_reject"),
        *solver_max_tries_before_reject,
    );
    rec.usize(&format!("{prefix}.max_tries1"), *max_tries1);
    rec.usize(
        &format!("{prefix}.max_tries_for_retry"),
        *max_tries_for_retry,
    );
    rec.usize(
        &format!("{prefix}.max_tries_after_5_retries"),
        *max_tries_after_5_retries,
    );
    rec.usize(
        &format!("{prefix}.max_tries_after_10_retries"),
        *max_tries_after_10_retries,
    );
    rec.usize(
        &format!("{prefix}.max_tries_after_20_retries"),
        *max_tries_after_20_retries,
    );
    rec.f64(
        &format!("{prefix}.tol_correction_norm"),
        *tol_correction_norm,
    );
    rec.f64(&format!("{prefix}.tol_max_correction"), *tol_max_correction);
    rec.bool(&format!("{prefix}.v_flag"), *v_flag);
    rec.bool(&format!("{prefix}.u_flag"), *u_flag);
    rec.bool(&format!("{prefix}.rotation_flag"), *rotation_flag);
    rec.bool(&format!("{prefix}.w_div_wc_flag"), *w_div_wc_flag);
    rec.bool(&format!("{prefix}.j_rot_flag"), *j_rot_flag);
    rec.bool(&format!("{prefix}.d_omega_flag"), *d_omega_flag);
    rec.bool(&format!("{prefix}.am_nu_rot_flag"), *am_nu_rot_flag);
    rec.bool(&format!("{prefix}.rsp_flag"), *rsp_flag);
    rec.bool(
        &format!("{prefix}.set_rho_to_dm_div_dv"),
        *set_rho_to_dm_div_dv,
    );
    rec.bool(&format!("{prefix}.rsp2_flag"), *rsp2_flag);
    rec.bool(
        &format!("{prefix}.do_element_diffusion"),
        *do_element_diffusion,
    );
    rec.bool(&format!("{prefix}.do_conv_premix"), *do_conv_premix);
    rec.bool(
        &format!("{prefix}.do_phase_separation"),
        *do_phase_separation,
    );
    rec.bool(
        &format!("{prefix}.do_phase_separation_heating"),
        *do_phase_separation_heating,
    );
    rec.str(
        &format!("{prefix}.phase_separation_option"),
        phase_separation_option,
    );
    rec.f64(&format!("{prefix}.irradiation_flux"), *irradiation_flux);
    rec.f64(
        &format!("{prefix}.column_depth_for_irradiation"),
        *column_depth_for_irradiation,
    );
    rec.bool(
        &format!("{prefix}.use_momentum_outer_bc"),
        *use_momentum_outer_bc,
    );
    rec.bool(
        &format!("{prefix}.use_zero_pgas_outer_bc"),
        *use_zero_pgas_outer_bc,
    );
    rec.bool(
        &format!("{prefix}.use_compression_outer_bc"),
        *use_compression_outer_bc,
    );
    rec.bool(
        &format!("{prefix}.use_fixed_psurf_outer_bc"),
        *use_fixed_psurf_outer_bc,
    );
    rec.f64(&format!("{prefix}.fixed_psurf"), *fixed_psurf);
    rec.bool(
        &format!("{prefix}.use_fixed_vsurf_outer_bc"),
        *use_fixed_vsurf_outer_bc,
    );
    rec.f64(&format!("{prefix}.fixed_vsurf"), *fixed_vsurf);
    rec.f64(&format!("{prefix}.mass_change"), *mass_change);
    rec.bool(
        &format!("{prefix}.accrete_same_as_surface"),
        *accrete_same_as_surface,
    );
    rec.bool(
        &format!("{prefix}.accrete_given_mass_fractions"),
        *accrete_given_mass_fractions,
    );
    rec.f64(&format!("{prefix}.accretion_h1"), *accretion_h1);
    rec.f64(&format!("{prefix}.accretion_he4"), *accretion_he4);
    rec.slice_str(
        &format!("{prefix}.accretion_species_id"),
        accretion_species_id,
    );
    rec.slice_f64(
        &format!("{prefix}.accretion_species_xa"),
        accretion_species_xa,
    );
    rec.f64(
        &format!("{prefix}.super_eddington_scaling_factor"),
        *super_eddington_scaling_factor,
    );
    rec.f64(&format!("{prefix}.hot_wind_full_on_t"), *hot_wind_full_on_t);
    rec.f64(
        &format!("{prefix}.cool_wind_full_on_t"),
        *cool_wind_full_on_t,
    );
    rec.f64(
        &format!("{prefix}.reimers_scaling_factor"),
        *reimers_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.blocker_scaling_factor"),
        *blocker_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.vink_scaling_factor"),
        *vink_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.dutch_scaling_factor"),
        *dutch_scaling_factor,
    );
    rec.str(
        &format!("{prefix}.cool_wind_rgb_scheme"),
        cool_wind_rgb_scheme,
    );
    rec.str(
        &format!("{prefix}.cool_wind_agb_scheme"),
        cool_wind_agb_scheme,
    );
    rec.bool(&format!("{prefix}.stop_near_zams"), *stop_near_zams);
    rec.f64(
        &format!("{prefix}.lnuc_div_l_zams_limit"),
        *lnuc_div_l_zams_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_central_lower_limit_species"),
        xa_central_lower_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_central_lower_limit"),
        xa_central_lower_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_central_upper_limit_species"),
        xa_central_upper_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_central_upper_limit"),
        xa_central_upper_limit,
    );
    rec.opt_f64(&format!("{prefix}.log_l_upper_limit"), *log_l_upper_limit);
    rec.opt_f64(&format!("{prefix}.log_l_lower_limit"), *log_l_lower_limit);
    rec.opt_f64(&format!("{prefix}.teff_upper_limit"), *teff_upper_limit);
    rec.opt_f64(&format!("{prefix}.teff_lower_limit"), *teff_lower_limit);
    rec.opt_f64(
        &format!("{prefix}.log_teff_upper_limit"),
        *log_teff_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.log_teff_lower_limit"),
        *log_teff_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_center_temp_upper_limit"),
        *log_center_temp_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.log_center_temp_lower_limit"),
        *log_center_temp_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_center_density_upper_limit"),
        *log_center_density_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.log_center_density_lower_limit"),
        *log_center_density_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_max_temp_upper_limit"),
        *log_max_temp_upper_limit,
    );
    rec.opt_f64(&format!("{prefix}.log_g_upper_limit"), *log_g_upper_limit);
    rec.opt_f64(&format!("{prefix}.log_g_lower_limit"), *log_g_lower_limit);
    rec.opt_f64(
        &format!("{prefix}.log_psurf_upper_limit"),
        *log_psurf_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.log_rsurf_upper_limit"),
        *log_rsurf_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.center_r_lower_limit"),
        *center_r_lower_limit,
    );
    rec.opt_f64(&format!("{prefix}.he_core_mass_limit"), *he_core_mass_limit);
    rec.opt_f64(&format!("{prefix}.co_core_mass_limit"), *co_core_mass_limit);
    rec.opt_f64(
        &format!("{prefix}.one_core_mass_limit"),
        *one_core_mass_limit,
    );
    rec.f64(
        &format!("{prefix}.envelope_mass_limit"),
        *envelope_mass_limit,
    );
    rec.f64(
        &format!("{prefix}.he_layer_mass_lower_limit"),
        *he_layer_mass_lower_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_nuc_burn_upper_limit"),
        *power_nuc_burn_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_nuc_burn_lower_limit"),
        *power_nuc_burn_lower_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_he_burn_upper_limit"),
        *power_he_burn_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.star_mass_max_limit"),
        *star_mass_max_limit,
    );
    rec.f64(
        &format!("{prefix}.star_mass_min_limit"),
        *star_mass_min_limit,
    );
    rec.f64(
        &format!("{prefix}.remnant_mass_min_limit"),
        *remnant_mass_min_limit,
    );
    rec.f64(
        &format!("{prefix}.star_species_mass_min_limit"),
        *star_species_mass_min_limit,
    );
    rec.str(
        &format!("{prefix}.star_species_mass_min_limit_iso"),
        star_species_mass_min_limit_iso,
    );
    rec.f64(
        &format!("{prefix}.star_species_mass_max_limit"),
        *star_species_mass_max_limit,
    );
    rec.str(
        &format!("{prefix}.star_species_mass_max_limit_iso"),
        star_species_mass_max_limit_iso,
    );
    rec.f64(
        &format!("{prefix}.fe_core_infall_limit"),
        *fe_core_infall_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.v_surf_div_v_kh_upper_limit"),
        *v_surf_div_v_kh_upper_limit,
    );
    rec.opt_f64(&format!("{prefix}.gamma_center_limit"), *gamma_center_limit);
    rec.opt_f64(
        &format!("{prefix}.v_surf_div_v_esc_limit"),
        *v_surf_div_v_esc_limit,
    );
    rec.f64(
        &format!("{prefix}.surf_omega_div_omega_crit_limit"),
        *surf_omega_div_omega_crit_limit,
    );
    rec.f64(
        &format!("{prefix}.conv_core_gap_dq_limit"),
        *conv_core_gap_dq_limit,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_tp_agb"),
        *stop_at_phase_tp_agb,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_c_burn"),
        *stop_at_phase_c_burn,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_ne_burn"),
        *stop_at_phase_ne_burn,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_o_burn"),
        *stop_at_phase_o_burn,
    );
    rec.isize(
        &format!("{prefix}.rsp_max_num_periods"),
        *rsp_max_num_periods,
    );
    rec.usize(
        &format!("{prefix}.rsp_target_steps_per_cycle"),
        *rsp_target_steps_per_cycle,
    );
    rec.f64(&format!("{prefix}.rsp_mass"), *rsp_mass);
    rec.f64(&format!("{prefix}.rsp_teff"), *rsp_teff);
    rec.f64(&format!("{prefix}.rsp_l"), *rsp_l);
    rec.f64(&format!("{prefix}.rsp_x"), *rsp_x);
    rec.f64(&format!("{prefix}.rsp_z"), *rsp_z);
    rec_rsp_config(rsp, &format!("{prefix}.rsp"), rec);
    rec_rsp2_controls(rsp2, &format!("{prefix}.rsp2"), rec);
    rec.bool(&format!("{prefix}.use_other_cgrav"), *use_other_cgrav);
    rec.bool(
        &format!("{prefix}.use_other_alpha_mlt"),
        *use_other_alpha_mlt,
    );
    rec.bool(
        &format!("{prefix}.use_other_opacity_factor"),
        *use_other_opacity_factor,
    );
    rec.bool(
        &format!("{prefix}.use_other_before_struct_burn_mix"),
        *use_other_before_struct_burn_mix,
    );
    rec.bool(
        &format!("{prefix}.use_other_solver_monitor"),
        *use_other_solver_monitor,
    );
    rec.bool(&format!("{prefix}.use_other_wind"), *use_other_wind);
    rec.bool(
        &format!("{prefix}.use_other_adjust_mdot"),
        *use_other_adjust_mdot,
    );
    rec.bool(
        &format!("{prefix}.use_other_j_for_adjust_j_lost"),
        *use_other_j_for_adjust_j_lost,
    );
    rec.bool(&format!("{prefix}.use_other_torque"), *use_other_torque);
    rec.bool(
        &format!("{prefix}.use_other_torque_implicit"),
        *use_other_torque_implicit,
    );
    rec.bool(&format!("{prefix}.use_other_energy"), *use_other_energy);
    rec.bool(&format!("{prefix}.use_other_eps_grav"), *use_other_eps_grav);
    rec.bool(&format!("{prefix}.use_other_neu"), *use_other_neu);
    rec.bool(&format!("{prefix}.use_other_kap"), *use_other_kap);
    rec.bool(
        &format!("{prefix}.report_solver_progress"),
        *report_solver_progress,
    );
    rec.bool(
        &format!("{prefix}.solver_show_correction_info"),
        *solver_show_correction_info,
    );
    rec.bool(
        &format!("{prefix}.solver_check_everything"),
        *solver_check_everything,
    );
    rec.bool(
        &format!("{prefix}.trace_solver_damping"),
        *trace_solver_damping,
    );
    rec.bool(
        &format!("{prefix}.use_other_split_burn"),
        *use_other_split_burn,
    );
    rec.bool(
        &format!("{prefix}.use_other_after_struct_burn_mix"),
        *use_other_after_struct_burn_mix,
    );
    rec.bool(
        &format!("{prefix}.use_other_am_mixing"),
        *use_other_am_mixing,
    );
    rec.bool(
        &format!("{prefix}.use_other_eval_fp_ft"),
        *use_other_eval_fp_ft,
    );
    rec.bool(
        &format!("{prefix}.use_other_eval_i_rot"),
        *use_other_eval_i_rot,
    );
    rec.bool(
        &format!("{prefix}.use_other_remove_surface"),
        *use_other_remove_surface,
    );
    rec.bool(
        &format!("{prefix}.tdc_hydro_use_mass_interp_face_values"),
        *tdc_hydro_use_mass_interp_face_values,
    );
    rec.bool(
        &format!(
            "{prefix}.tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation"
        ),
        *tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation,
    );
    rec.bool(
        &format!("{prefix}.tdc_use_density_form_for_eddy_viscosity"),
        *tdc_use_density_form_for_eddy_viscosity,
    );
    rec.bool(
        &format!("{prefix}.use_other_mlt_results"),
        *use_other_mlt_results,
    );
    rec.bool(
        &format!("{prefix}.use_other_accreting_state"),
        *use_other_accreting_state,
    );
    rec.bool(
        &format!("{prefix}.use_other_close_gaps"),
        *use_other_close_gaps,
    );
    rec.bool(&format!("{prefix}.use_other_d_mix"), *use_other_d_mix);
    rec.bool(
        &format!("{prefix}.use_other_brunt_smoothing"),
        *use_other_brunt_smoothing,
    );
    rec.bool(&format!("{prefix}.use_other_brunt"), *use_other_brunt);
    rec.bool(
        &format!("{prefix}.use_other_screening"),
        *use_other_screening,
    );
    rec.bool(&format!("{prefix}.use_other_rate_get"), *use_other_rate_get);
    rec.bool(
        &format!("{prefix}.use_other_surface_pt"),
        *use_other_surface_pt,
    );
    rec.bool(&format!("{prefix}.use_other_pressure"), *use_other_pressure);
    rec.bool(
        &format!("{prefix}.use_other_overshooting_scheme"),
        *use_other_overshooting_scheme,
    );
    rec.bool(&format!("{prefix}.use_other_momentum"), *use_other_momentum);
    rec.bool(
        &format!("{prefix}.use_other_momentum_implicit"),
        *use_other_momentum_implicit,
    );
    rec.slice_f64(&format!("{prefix}.x_ctrl"), x_ctrl);
    rec.slice_i64(&format!("{prefix}.x_integer_ctrl"), x_integer_ctrl);
    rec.slice_bool(&format!("{prefix}.x_logical_ctrl"), x_logical_ctrl);
    rec.slice_str(&format!("{prefix}.x_character_ctrl"), x_character_ctrl);
    rec.bool(
        &format!("{prefix}.using_velocity_time_centering"),
        *using_velocity_time_centering,
    );
    rec.isize(
        &format!("{prefix}.steps_before_use_velocity_time_centering"),
        *steps_before_use_velocity_time_centering,
    );
    rec.bool(
        &format!("{prefix}.include_l_in_velocity_time_centering"),
        *include_l_in_velocity_time_centering,
    );
    rec.bool(
        &format!("{prefix}.include_p_in_velocity_time_centering"),
        *include_p_in_velocity_time_centering,
    );
    rec.f64(
        &format!("{prefix}.l_theta_for_velocity_time_centering"),
        *l_theta_for_velocity_time_centering,
    );
    rec.f64(
        &format!("{prefix}.p_theta_for_velocity_time_centering"),
        *p_theta_for_velocity_time_centering,
    );
    rec.f64(
        &format!(
            "{prefix}.max_logt_for_include_p_and_l_in_velocity_time_centering"
        ),
        *max_logt_for_include_p_and_l_in_velocity_time_centering,
    );
    rec.bool(&format!("{prefix}.use_p_d_1_div_rho_form_of_work_when_time_centering_velocity"), *use_p_d_1_div_rho_form_of_work_when_time_centering_velocity);
    rec.bool(
        &format!("{prefix}.include_mlt_pturb_in_thermodynamic_gradients"),
        *include_mlt_pturb_in_thermodynamic_gradients,
    );
    rec.bool(
        &format!("{prefix}.include_mlt_in_velocity_time_centering"),
        *include_mlt_in_velocity_time_centering,
    );
    rec.bool(
        &format!("{prefix}.use_rsp_form_of_scale_height"),
        *use_rsp_form_of_scale_height,
    );
    rec.bool(
        &format!("{prefix}.do_normalize_dqs_as_part_of_set_qs"),
        *do_normalize_dqs_as_part_of_set_qs,
    );
    rec.f64(
        &format!("{prefix}.op_split_burn_min_t"),
        *op_split_burn_min_t,
    );
    rec.f64(&format!("{prefix}.op_split_burn_eps"), *op_split_burn_eps);
    rec.f64(
        &format!("{prefix}.op_split_burn_odescal"),
        *op_split_burn_odescal,
    );
    rec.f64(
        &format!("{prefix}.op_split_burn_eps_nuc_infall_limit"),
        *op_split_burn_eps_nuc_infall_limit,
    );
    rec.f64(
        &format!("{prefix}.op_split_burn_min_t_for_variable_t_solver"),
        *op_split_burn_min_t_for_variable_t_solver,
    );
    rec.usize(
        &format!("{prefix}.burn_steps_hard_limit"),
        *burn_steps_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.nonlocal_nico_decay_heat"),
        *nonlocal_nico_decay_heat,
    );
    rec.f64(
        &format!("{prefix}.nonlocal_nico_kap_gamma"),
        *nonlocal_nico_kap_gamma,
    );
    rec.f64(
        &format!("{prefix}.dtau_gamma_nico_decay_heat"),
        *dtau_gamma_nico_decay_heat,
    );
    rec.bool(&format!("{prefix}.do_premix_heating"), *do_premix_heating);
    rec.f64(&format!("{prefix}.sig_term_limit"), *sig_term_limit);
    rec.f64(&format!("{prefix}.fe56ec_fake_factor"), *fe56ec_fake_factor);
    rec.f64(
        &format!("{prefix}.min_t_for_fe56ec_fake_factor"),
        *min_t_for_fe56ec_fake_factor,
    );
    rec.f64(
        &format!("{prefix}.max_conv_vel_div_csound"),
        *max_conv_vel_div_csound,
    );
    rec.f64(&format!("{prefix}.henyey_mlt_y_param"), *henyey_mlt_y_param);
    rec.f64(
        &format!("{prefix}.henyey_mlt_nu_param"),
        *henyey_mlt_nu_param,
    );
    rec.isize(
        &format!("{prefix}.steps_before_use_tdc"),
        *steps_before_use_tdc,
    );
    rec.f64(&format!("{prefix}.tdc_alpha_d"), *tdc_alpha_d);
    rec.f64(&format!("{prefix}.tdc_alpha_r"), *tdc_alpha_r);
    rec.f64(&format!("{prefix}.tdc_alpha_pt"), *tdc_alpha_pt);
    rec.f64(&format!("{prefix}.tdc_alpha_c"), *tdc_alpha_c);
    rec.f64(&format!("{prefix}.tdc_alpha_s"), *tdc_alpha_s);
    rec.f64(&format!("{prefix}.tdc_alpha_m"), *tdc_alpha_m);
    rec.bool(
        &format!("{prefix}.include_mlt_corr_to_tdc"),
        *include_mlt_corr_to_tdc,
    );
    rec.bool(
        &format!("{prefix}.tdc_include_eturb_in_energy_equation"),
        *tdc_include_eturb_in_energy_equation,
    );
    rec.bool(&format!("{prefix}.rti_flag"), *rti_flag);
    rec.f64(
        &format!("{prefix}.alpha_rti_diffusion_factor"),
        *alpha_rti_diffusion_factor,
    );
    rec.f64(
        &format!("{prefix}.dedt_rti_diffusion_factor"),
        *dedt_rti_diffusion_factor,
    );
    rec.f64(
        &format!("{prefix}.dudt_rti_diffusion_factor"),
        *dudt_rti_diffusion_factor,
    );
    rec.f64(
        &format!("{prefix}.dlnddt_rti_diffusion_factor"),
        *dlnddt_rti_diffusion_factor,
    );
    rec.f64(
        &format!("{prefix}.composition_rti_diffusion_factor"),
        *composition_rti_diffusion_factor,
    );
    rec.f64(
        &format!("{prefix}.alpha_rti_src_min_v_div_cs"),
        *alpha_rti_src_min_v_div_cs,
    );
    rec.f64(
        &format!("{prefix}.alpha_rti_src_min_q"),
        *alpha_rti_src_min_q,
    );
    rec.f64(
        &format!("{prefix}.alpha_rti_src_max_q"),
        *alpha_rti_src_max_q,
    );
    rec.f64(&format!("{prefix}.rti_a"), *rti_a);
    rec.f64(&format!("{prefix}.rti_b"), *rti_b);
    rec.f64(&format!("{prefix}.rti_c"), *rti_c);
    rec.f64(&format!("{prefix}.rti_d"), *rti_d);
    rec.f64(&format!("{prefix}.rti_max_alpha"), *rti_max_alpha);
    rec.f64(&format!("{prefix}.rti_smooth_mass"), *rti_smooth_mass);
    rec.i64(
        &format!("{prefix}.rti_smooth_iterations"),
        *rti_smooth_iterations,
    );
    rec.f64(
        &format!("{prefix}.rti_smooth_fraction"),
        *rti_smooth_fraction,
    );
    rec.f64(
        &format!("{prefix}.rti_min_dm_behind_shock_for_full_on"),
        *rti_min_dm_behind_shock_for_full_on,
    );
    rec.f64(&format!("{prefix}.rti_m_no_boost"), *rti_m_no_boost);
    rec.f64(&format!("{prefix}.rti_m_full_boost"), *rti_m_full_boost);
    rec.f64(&format!("{prefix}.rti_log_max_boost"), *rti_log_max_boost);
    rec.f64(
        &format!("{prefix}.rti_dm_for_center_eta_nondecreasing"),
        *rti_dm_for_center_eta_nondecreasing,
    );
    rec.f64(&format!("{prefix}.rti_d_mix_floor"), *rti_d_mix_floor);
    rec.f64(
        &format!("{prefix}.warning_limit_for_max_residual"),
        *warning_limit_for_max_residual,
    );
    rec.f64(
        &format!("{prefix}.rti_min_m_for_d_mix_floor"),
        *rti_min_m_for_d_mix_floor,
    );
    rec.f64(
        &format!("{prefix}.min_m_rti_factors_full_off"),
        *min_m_rti_factors_full_off,
    );
    rec.f64(
        &format!("{prefix}.max_m_rti_factors_full_on"),
        *max_m_rti_factors_full_on,
    );
    rec.f64(&format!("{prefix}.rti_c_x_factor"), *rti_c_x_factor);
    rec.f64(&format!("{prefix}.rti_c_x0_frac"), *rti_c_x0_frac);
    rec.bool(&format!("{prefix}.use_drag_energy"), *use_drag_energy);
    rec.f64(&format!("{prefix}.drag_coefficient"), *drag_coefficient);
    rec.f64(&format!("{prefix}.min_q_for_drag"), *min_q_for_drag);
    rec.f64(&format!("{prefix}.mlt_pturb_factor"), *mlt_pturb_factor);
    rec.bool(&format!("{prefix}.use_pvsc_art_visc"), *use_pvsc_art_visc);
    rec.f64(&format!("{prefix}.pvsc_cq"), *pvsc_cq);
    rec.f64(&format!("{prefix}.pvsc_zshock"), *pvsc_zshock);
    rec.bool(
        &format!("{prefix}.use_time_centered_eps_grav"),
        *use_time_centered_eps_grav,
    );
    rec.bool(
        &format!("{prefix}.include_composition_in_eps_grav"),
        *include_composition_in_eps_grav,
    );
    rec.f64(&format!("{prefix}.eps_grav_factor"), *eps_grav_factor);
    rec.f64(
        &format!("{prefix}.gamma_ln_s_eps_grav_full_on"),
        *gamma_ln_s_eps_grav_full_on,
    );
    rec.f64(
        &format!("{prefix}.gamma_ln_s_eps_grav_full_off"),
        *gamma_ln_s_eps_grav_full_off,
    );
    rec.bool(
        &format!("{prefix}.use_gravity_rotation_correction"),
        *use_gravity_rotation_correction,
    );
    rec.bool(
        &format!("{prefix}.use_mass_corrections"),
        *use_mass_corrections,
    );
    rec.bool(
        &format!("{prefix}.use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn"),
        *use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn,
    );
    rec.bool(
        &format!("{prefix}.use_dprad_dm_form_of_t_gradient_eqn"),
        *use_dprad_dm_form_of_t_gradient_eqn,
    );
    rec.bool(
        &format!("{prefix}.use_flux_limiting_with_dprad_dm_form"),
        *use_flux_limiting_with_dprad_dm_form,
    );
    rec.f64(
        &format!("{prefix}.min_kap_for_dprad_dm_eqn"),
        *min_kap_for_dprad_dm_eqn,
    );
    rec.bool(
        &format!("{prefix}.use_rsp_l_eqn_outer_bc"),
        *use_rsp_l_eqn_outer_bc,
    );
    rec.f64(
        &format!("{prefix}.velocity_q_upper_bound"),
        *velocity_q_upper_bound,
    );
    rec.f64(
        &format!("{prefix}.velocity_tau_lower_bound"),
        *velocity_tau_lower_bound,
    );
    rec.f64(
        &format!("{prefix}.velocity_logt_lower_bound"),
        *velocity_logt_lower_bound,
    );
    rec.f64(
        &format!("{prefix}.max_dt_yrs_for_velocity_logt_lower_bound"),
        *max_dt_yrs_for_velocity_logt_lower_bound,
    );
    rec.bool(&format!("{prefix}.do_burn"), *do_burn);
    rec.bool(&format!("{prefix}.do_mix"), *do_mix);
    rec.f64(&format!("{prefix}.mix_factor"), *mix_factor);
    rec.bool(
        &format!("{prefix}.include_l_in_correction_limits"),
        *include_l_in_correction_limits,
    );
    rec.bool(
        &format!("{prefix}.include_v_in_correction_limits"),
        *include_v_in_correction_limits,
    );
    rec.bool(
        &format!("{prefix}.include_u_in_correction_limits"),
        *include_u_in_correction_limits,
    );
    rec.bool(
        &format!("{prefix}.include_w_in_correction_limits"),
        *include_w_in_correction_limits,
    );
    rec.f64(
        &format!("{prefix}.correction_xa_limit"),
        *correction_xa_limit,
    );
    rec.bool(
        &format!("{prefix}.ignore_species_in_max_correction"),
        *ignore_species_in_max_correction,
    );
    rec.f64(&format!("{prefix}.xa_scale"), *xa_scale);
    rec.f64(&format!("{prefix}.min_chem_eqn_scale"), *min_chem_eqn_scale);
    rec.f64(&format!("{prefix}.dedt_eqn_r_scale"), *dedt_eqn_r_scale);
    rec.bool(
        &format!("{prefix}.convergence_ignore_equl_residuals"),
        *convergence_ignore_equl_residuals,
    );
    rec.bool(
        &format!("{prefix}.convergence_ignore_alpha_rti_residuals"),
        *convergence_ignore_alpha_rti_residuals,
    );
    rec.f64(&format!("{prefix}.tol_residual_norm1"), *tol_residual_norm1);
    rec.f64(&format!("{prefix}.tol_max_residual1"), *tol_max_residual1);
    rec.usize(
        &format!("{prefix}.iter_for_resid_tol2"),
        *iter_for_resid_tol2,
    );
    rec.f64(&format!("{prefix}.tol_residual_norm2"), *tol_residual_norm2);
    rec.f64(&format!("{prefix}.tol_max_residual2"), *tol_max_residual2);
    rec.usize(
        &format!("{prefix}.iter_for_resid_tol3"),
        *iter_for_resid_tol3,
    );
    rec.f64(&format!("{prefix}.tol_residual_norm3"), *tol_residual_norm3);
    rec.f64(&format!("{prefix}.tol_max_residual3"), *tol_max_residual3);
    rec.bool(
        &format!("{prefix}.use_gold_tolerances"),
        *use_gold_tolerances,
    );
    rec.isize(
        &format!("{prefix}.steps_before_use_gold_tolerances"),
        *steps_before_use_gold_tolerances,
    );
    rec.f64(
        &format!("{prefix}.max_t_for_gold_tolerances"),
        *max_t_for_gold_tolerances,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_residual_norm1"),
        *gold_tol_residual_norm1,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_max_residual1"),
        *gold_tol_max_residual1,
    );
    rec.usize(
        &format!("{prefix}.gold_iter_for_resid_tol2"),
        *gold_iter_for_resid_tol2,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_residual_norm2"),
        *gold_tol_residual_norm2,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_max_residual2"),
        *gold_tol_max_residual2,
    );
    rec.usize(
        &format!("{prefix}.gold_iter_for_resid_tol3"),
        *gold_iter_for_resid_tol3,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_residual_norm3"),
        *gold_tol_residual_norm3,
    );
    rec.f64(
        &format!("{prefix}.gold_tol_max_residual3"),
        *gold_tol_max_residual3,
    );
    rec.bool(
        &format!("{prefix}.use_gold2_tolerances"),
        *use_gold2_tolerances,
    );
    rec.isize(
        &format!("{prefix}.steps_before_use_gold2_tolerances"),
        *steps_before_use_gold2_tolerances,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_residual_norm1"),
        *gold2_tol_residual_norm1,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_max_residual1"),
        *gold2_tol_max_residual1,
    );
    rec.usize(
        &format!("{prefix}.gold2_iter_for_resid_tol2"),
        *gold2_iter_for_resid_tol2,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_residual_norm2"),
        *gold2_tol_residual_norm2,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_max_residual2"),
        *gold2_tol_max_residual2,
    );
    rec.usize(
        &format!("{prefix}.gold2_iter_for_resid_tol3"),
        *gold2_iter_for_resid_tol3,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_residual_norm3"),
        *gold2_tol_residual_norm3,
    );
    rec.f64(
        &format!("{prefix}.gold2_tol_max_residual3"),
        *gold2_tol_max_residual3,
    );
    rec.usize(&format!("{prefix}.solver_itermin"), *solver_itermin);
    rec.f64(
        &format!("{prefix}.solver_test_partials_dx_0"),
        *solver_test_partials_dx_0,
    );
    rec.i64(
        &format!("{prefix}.solver_test_partials_k"),
        *solver_test_partials_k,
    );
    rec.i64(
        &format!("{prefix}.solver_test_partials_k_low"),
        *solver_test_partials_k_low,
    );
    rec.i64(
        &format!("{prefix}.solver_test_partials_k_high"),
        *solver_test_partials_k_high,
    );
    rec.i64(
        &format!("{prefix}.solver_test_partials_call_number"),
        *solver_test_partials_call_number,
    );
    rec.i64(
        &format!("{prefix}.solver_test_partials_iter_number"),
        *solver_test_partials_iter_number,
    );
    rec.str(
        &format!("{prefix}.solver_test_partials_var_name"),
        solver_test_partials_var_name,
    );
    rec.str(
        &format!("{prefix}.solver_test_partials_show_dx_var_name"),
        solver_test_partials_show_dx_var_name,
    );
    rec.str(
        &format!("{prefix}.solver_test_partials_sink_name"),
        solver_test_partials_sink_name,
    );
    rec.str(
        &format!("{prefix}.solver_test_partials_equ_name"),
        solver_test_partials_equ_name,
    );
    rec.bool(
        &format!("{prefix}.solver_test_eos_partials"),
        *solver_test_eos_partials,
    );
    rec.bool(
        &format!("{prefix}.solver_test_kap_partials"),
        *solver_test_kap_partials,
    );
    rec.bool(
        &format!("{prefix}.solver_test_net_partials"),
        *solver_test_net_partials,
    );
    rec.bool(
        &format!("{prefix}.solver_test_atm_partials"),
        *solver_test_atm_partials,
    );
    rec.bool(
        &format!("{prefix}.solver_test_partials_write_eos_call_info"),
        *solver_test_partials_write_eos_call_info,
    );
    rec.usize(
        &format!("{prefix}.solver_itermin_until_reduce_min_corr_coeff"),
        *solver_itermin_until_reduce_min_corr_coeff,
    );
    rec.f64(
        &format!("{prefix}.solver_reduced_min_corr_coeff"),
        *solver_reduced_min_corr_coeff,
    );
    rec.usize(
        &format!("{prefix}.tiny_corr_coeff_limit"),
        *tiny_corr_coeff_limit,
    );
    rec.f64(
        &format!("{prefix}.scale_correction_norm"),
        *scale_correction_norm,
    );
    rec.f64(&format!("{prefix}.corr_param_factor"), *corr_param_factor);
    rec.f64(
        &format!("{prefix}.scale_max_correction"),
        *scale_max_correction,
    );
    rec.bool(
        &format!("{prefix}.ignore_too_large_correction"),
        *ignore_too_large_correction,
    );
    rec.f64(&format!("{prefix}.corr_coeff_limit"), *corr_coeff_limit);
    rec.f64(&format!("{prefix}.tiny_corr_factor"), *tiny_corr_factor);
    rec.bool(
        &format!("{prefix}.ignore_min_corr_coeff_for_scale_max_correction"),
        *ignore_min_corr_coeff_for_scale_max_correction,
    );
    rec.f64(
        &format!("{prefix}.corr_norm_jump_limit"),
        *corr_norm_jump_limit,
    );
    rec.f64(
        &format!("{prefix}.max_corr_jump_limit"),
        *max_corr_jump_limit,
    );
    rec.f64(
        &format!("{prefix}.resid_norm_jump_limit"),
        *resid_norm_jump_limit,
    );
    rec.f64(
        &format!("{prefix}.max_resid_jump_limit"),
        *max_resid_jump_limit,
    );
    rec.f64(
        &format!("{prefix}.tol_correction_high_t_limit"),
        *tol_correction_high_t_limit,
    );
    rec.f64(
        &format!("{prefix}.tol_correction_norm_high_t"),
        *tol_correction_norm_high_t,
    );
    rec.f64(
        &format!("{prefix}.tol_max_correction_high_t"),
        *tol_max_correction_high_t,
    );
    rec.f64(
        &format!("{prefix}.tol_correction_extreme_t_limit"),
        *tol_correction_extreme_t_limit,
    );
    rec.f64(
        &format!("{prefix}.tol_correction_norm_extreme_t"),
        *tol_correction_norm_extreme_t,
    );
    rec.f64(
        &format!("{prefix}.tol_max_correction_extreme_t"),
        *tol_max_correction_extreme_t,
    );
    rec.f64(
        &format!("{prefix}.tol_bad_max_correction"),
        *tol_bad_max_correction,
    );
    rec.usize(
        &format!("{prefix}.bad_max_correction_series_limit"),
        *bad_max_correction_series_limit,
    );
    rec.bool(
        &format!("{prefix}.relax_use_gold_tolerances"),
        *relax_use_gold_tolerances,
    );
    rec.isize(
        &format!("{prefix}.relax_solver_iters_timestep_limit"),
        *relax_solver_iters_timestep_limit,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_correction_norm"),
        *relax_tol_correction_norm,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_max_correction"),
        *relax_tol_max_correction,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_residual_norm1"),
        *relax_tol_residual_norm1,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_max_residual1"),
        *relax_tol_max_residual1,
    );
    rec.usize(
        &format!("{prefix}.relax_iter_for_resid_tol2"),
        *relax_iter_for_resid_tol2,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_residual_norm2"),
        *relax_tol_residual_norm2,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_max_residual2"),
        *relax_tol_max_residual2,
    );
    rec.usize(
        &format!("{prefix}.relax_iter_for_resid_tol3"),
        *relax_iter_for_resid_tol3,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_residual_norm3"),
        *relax_tol_residual_norm3,
    );
    rec.f64(
        &format!("{prefix}.relax_tol_max_residual3"),
        *relax_tol_max_residual3,
    );
    rec.f64(
        &format!("{prefix}.relax_maxt_for_gold_tolerances"),
        *relax_maxt_for_gold_tolerances,
    );
    rec.f64(&format!("{prefix}.min_xa_hard_limit"), *min_xa_hard_limit);
    rec.f64(
        &format!("{prefix}.min_xa_hard_limit_for_hight"),
        *min_xa_hard_limit_for_hight,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_min_xa_hard_limit"),
        *logt_max_for_min_xa_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.logt_min_for_min_xa_hard_limit_for_hight"),
        *logt_min_for_min_xa_hard_limit_for_hight,
    );
    rec.f64(&format!("{prefix}.sum_xa_hard_limit"), *sum_xa_hard_limit);
    rec.f64(
        &format!("{prefix}.sum_xa_hard_limit_for_hight"),
        *sum_xa_hard_limit_for_hight,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_sum_xa_hard_limit"),
        *logt_max_for_sum_xa_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.logt_min_for_sum_xa_hard_limit_for_hight"),
        *logt_min_for_sum_xa_hard_limit_for_hight,
    );
    rec.bool(
        &format!("{prefix}.do_solver_damping_for_neg_xa"),
        *do_solver_damping_for_neg_xa,
    );
    rec.bool(
        &format!("{prefix}.scale_max_correction_for_negative_surf_lum"),
        *scale_max_correction_for_negative_surf_lum,
    );
    rec.f64(
        &format!("{prefix}.max_frac_for_negative_surf_lum"),
        *max_frac_for_negative_surf_lum,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_max_allowed_abs_dlogt"),
        *hydro_mtx_max_allowed_abs_dlogt,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_max_allowed_abs_dlogrho"),
        *hydro_mtx_max_allowed_abs_dlogrho,
    );
    rec.f64(
        &format!("{prefix}.min_logt_for_hydro_mtx_max_allowed"),
        *min_logt_for_hydro_mtx_max_allowed,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_max_allowed_logt"),
        *hydro_mtx_max_allowed_logt,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_max_allowed_logrho"),
        *hydro_mtx_max_allowed_logrho,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_min_allowed_logt"),
        *hydro_mtx_min_allowed_logt,
    );
    rec.f64(
        &format!("{prefix}.hydro_mtx_min_allowed_logrho"),
        *hydro_mtx_min_allowed_logrho,
    );
    rec.f64(&format!("{prefix}.xa_clip_limit"), *xa_clip_limit);
    rec.f64(&format!("{prefix}.rti_energy_floor"), *rti_energy_floor);
    rec.usize(
        &format!("{prefix}.max_num_surf_revisions"),
        *max_num_surf_revisions,
    );
    rec.f64(
        &format!("{prefix}.max_abs_rel_change_surf_lns"),
        *max_abs_rel_change_surf_lns,
    );
    rec.usize(
        &format!("{prefix}.max_tries_for_implicit_wind"),
        *max_tries_for_implicit_wind,
    );
    rec.f64(&format!("{prefix}.iwind_tolerance"), *iwind_tolerance);
    rec.f64(&format!("{prefix}.iwind_lambda"), *iwind_lambda);
    rec.bool(
        &format!("{prefix}.include_rotation_in_total_energy"),
        *include_rotation_in_total_energy,
    );
    rec.bool(
        &format!("{prefix}.absolute_cumulative_energy_err"),
        *absolute_cumulative_energy_err,
    );
    rec.bool(&format!("{prefix}.stop_for_bad_nums"), *stop_for_bad_nums);
    rec.bool(
        &format!("{prefix}.use_dgesvx_in_bcyclic"),
        *use_dgesvx_in_bcyclic,
    );
    rec.bool(
        &format!("{prefix}.use_equilibration_in_dgesvx"),
        *use_equilibration_in_dgesvx,
    );
    rec.bool(
        &format!("{prefix}.report_min_rcond_from_dgesxv"),
        *report_min_rcond_from_dgesxv,
    );
    rec_mix_wind_controls(mix_wind, &format!("{prefix}.mix_wind"), rec);
    rec_timestep_stop_controls(ts_stop, &format!("{prefix}.ts_stop"), rec);
    rec_output_controls(output, &format!("{prefix}.output"), rec);
    rec_misc_controls(misc, &format!("{prefix}.misc"), rec);
    rec_diffusion_controls(diffusion, &format!("{prefix}.diffusion"), rec);
    rec_op_mono_controls(op_mono, &format!("{prefix}.op_mono"), rec);
    rec_colors_controls(colors, &format!("{prefix}.colors"), rec);
}
#[allow(clippy::too_many_lines)]
fn rec_colors_controls(
    val: &ColorsControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let ColorsControls {
        use_colors,
        instrument,
        stellar_atm,
        vega_sed,
        distance,
        make_csv,
        colors_results_directory,
        mag_system,
        sed_per_model,
        z_over_x_ref,
    } = val;
    rec.bool(&format!("{prefix}.use_colors"), *use_colors);
    rec.str(&format!("{prefix}.instrument"), instrument);
    rec.str(&format!("{prefix}.stellar_atm"), stellar_atm);
    rec.str(&format!("{prefix}.vega_sed"), vega_sed);
    rec.f64(&format!("{prefix}.distance"), *distance);
    rec.bool(&format!("{prefix}.make_csv"), *make_csv);
    rec.str(
        &format!("{prefix}.colors_results_directory"),
        colors_results_directory,
    );
    rec.str(&format!("{prefix}.mag_system"), mag_system);
    rec.bool(&format!("{prefix}.sed_per_model"), *sed_per_model);
    rec.f64(&format!("{prefix}.z_over_x_ref"), *z_over_x_ref);
}
#[allow(clippy::too_many_lines)]
fn rec_diffusion_controls(
    val: &DiffusionControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let DiffusionControls {
        show_diffusion_info,
        show_diffusion_substep_info,
        show_diffusion_timing,
        diffusion_dt_limit,
        diffusion_use_paquette,
        diffusion_use_caplan,
        diffusion_use_iben_macdonald,
        diffusion_use_cgs_solver,
        cgs_thermal_diffusion_eta_full_on,
        cgs_thermal_diffusion_eta_full_off,
        do_wd_sedimentation_heating,
        min_xa_for_wd_sedimentation_heating,
        do_diffusion_heating,
        diffusion_min_dq_at_surface,
        diffusion_min_t_at_surface,
        diffusion_min_dq_ratio_at_surface,
        diffusion_dt_div_timescale,
        diffusion_min_num_substeps,
        diffusion_max_iters_per_substep,
        diffusion_max_retries_per_substep,
        diffusion_tol_correction_max,
        diffusion_tol_correction_norm,
        diffusion_min_x_hard_limit,
        diffusion_x_total_atol,
        diffusion_x_total_rtol,
        diffusion_upwind_abs_v_limit,
        diffusion_v_max,
        d_mix_ignore_diffusion,
        diffusion_gamma_full_off,
        diffusion_gamma_full_on,
        diffusion_t_full_on,
        diffusion_t_full_off,
        diffusion_calculates_ionization,
        diffusion_nsmooth_typical_charge,
        diffusion_sig_factor,
        diffusion_gt_factor,
        diffusion_ad_dm_full_on,
        diffusion_ad_dm_full_off,
        diffusion_ad_boost_factor,
        diffusion_vlimit_dm_full_on,
        diffusion_vlimit_dm_full_off,
        diffusion_vlimit,
        diffusion_min_t_for_radaccel,
        diffusion_max_t_for_radaccel,
        diffusion_min_z_for_radaccel,
        diffusion_max_z_for_radaccel,
        diffusion_screening_for_radaccel,
        diffusion_use_full_net,
        diffusion_num_classes,
        diffusion_class_representative,
        diffusion_class_a_max,
        diffusion_class_typical_charge,
        diffusion_class_factor,
        diffusion_use_isolve,
        diffusion_rtol_for_isolve,
        diffusion_atol_for_isolve,
        diffusion_maxsteps_for_isolve,
        diffusion_isolve_solver,
        diffusion_dump_call_number,
        phase_separation_mixing_use_brunt,
        phase_separation_no_diffusion,
        use_other_diffusion,
        use_other_diffusion_factor,
        use_other_diffusion_coefficients,
    } = val;
    rec.bool(
        &format!("{prefix}.show_diffusion_info"),
        *show_diffusion_info,
    );
    rec.bool(
        &format!("{prefix}.show_diffusion_substep_info"),
        *show_diffusion_substep_info,
    );
    rec.bool(
        &format!("{prefix}.show_diffusion_timing"),
        *show_diffusion_timing,
    );
    rec.f64(&format!("{prefix}.diffusion_dt_limit"), *diffusion_dt_limit);
    rec.bool(
        &format!("{prefix}.diffusion_use_paquette"),
        *diffusion_use_paquette,
    );
    rec.bool(
        &format!("{prefix}.diffusion_use_caplan"),
        *diffusion_use_caplan,
    );
    rec.bool(
        &format!("{prefix}.diffusion_use_iben_macdonald"),
        *diffusion_use_iben_macdonald,
    );
    rec.bool(
        &format!("{prefix}.diffusion_use_cgs_solver"),
        *diffusion_use_cgs_solver,
    );
    rec.f64(
        &format!("{prefix}.cgs_thermal_diffusion_eta_full_on"),
        *cgs_thermal_diffusion_eta_full_on,
    );
    rec.f64(
        &format!("{prefix}.cgs_thermal_diffusion_eta_full_off"),
        *cgs_thermal_diffusion_eta_full_off,
    );
    rec.bool(
        &format!("{prefix}.do_wd_sedimentation_heating"),
        *do_wd_sedimentation_heating,
    );
    rec.f64(
        &format!("{prefix}.min_xa_for_wd_sedimentation_heating"),
        *min_xa_for_wd_sedimentation_heating,
    );
    rec.bool(
        &format!("{prefix}.do_diffusion_heating"),
        *do_diffusion_heating,
    );
    rec.f64(
        &format!("{prefix}.diffusion_min_dq_at_surface"),
        *diffusion_min_dq_at_surface,
    );
    rec.f64(
        &format!("{prefix}.diffusion_min_t_at_surface"),
        *diffusion_min_t_at_surface,
    );
    rec.f64(
        &format!("{prefix}.diffusion_min_dq_ratio_at_surface"),
        *diffusion_min_dq_ratio_at_surface,
    );
    rec.f64(
        &format!("{prefix}.diffusion_dt_div_timescale"),
        *diffusion_dt_div_timescale,
    );
    rec.usize(
        &format!("{prefix}.diffusion_min_num_substeps"),
        *diffusion_min_num_substeps,
    );
    rec.usize(
        &format!("{prefix}.diffusion_max_iters_per_substep"),
        *diffusion_max_iters_per_substep,
    );
    rec.usize(
        &format!("{prefix}.diffusion_max_retries_per_substep"),
        *diffusion_max_retries_per_substep,
    );
    rec.f64(
        &format!("{prefix}.diffusion_tol_correction_max"),
        *diffusion_tol_correction_max,
    );
    rec.f64(
        &format!("{prefix}.diffusion_tol_correction_norm"),
        *diffusion_tol_correction_norm,
    );
    rec.f64(
        &format!("{prefix}.diffusion_min_x_hard_limit"),
        *diffusion_min_x_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.diffusion_x_total_atol"),
        *diffusion_x_total_atol,
    );
    rec.f64(
        &format!("{prefix}.diffusion_x_total_rtol"),
        *diffusion_x_total_rtol,
    );
    rec.f64(
        &format!("{prefix}.diffusion_upwind_abs_v_limit"),
        *diffusion_upwind_abs_v_limit,
    );
    rec.f64(&format!("{prefix}.diffusion_v_max"), *diffusion_v_max);
    rec.f64(
        &format!("{prefix}.d_mix_ignore_diffusion"),
        *d_mix_ignore_diffusion,
    );
    rec.f64(
        &format!("{prefix}.diffusion_gamma_full_off"),
        *diffusion_gamma_full_off,
    );
    rec.f64(
        &format!("{prefix}.diffusion_gamma_full_on"),
        *diffusion_gamma_full_on,
    );
    rec.f64(
        &format!("{prefix}.diffusion_t_full_on"),
        *diffusion_t_full_on,
    );
    rec.f64(
        &format!("{prefix}.diffusion_t_full_off"),
        *diffusion_t_full_off,
    );
    rec.bool(
        &format!("{prefix}.diffusion_calculates_ionization"),
        *diffusion_calculates_ionization,
    );
    rec.usize(
        &format!("{prefix}.diffusion_nsmooth_typical_charge"),
        *diffusion_nsmooth_typical_charge,
    );
    rec.f64(
        &format!("{prefix}.diffusion_sig_factor"),
        *diffusion_sig_factor,
    );
    rec.f64(
        &format!("{prefix}.diffusion_gt_factor"),
        *diffusion_gt_factor,
    );
    rec.f64(
        &format!("{prefix}.diffusion_ad_dm_full_on"),
        *diffusion_ad_dm_full_on,
    );
    rec.f64(
        &format!("{prefix}.diffusion_ad_dm_full_off"),
        *diffusion_ad_dm_full_off,
    );
    rec.f64(
        &format!("{prefix}.diffusion_ad_boost_factor"),
        *diffusion_ad_boost_factor,
    );
    rec.f64(
        &format!("{prefix}.diffusion_vlimit_dm_full_on"),
        *diffusion_vlimit_dm_full_on,
    );
    rec.f64(
        &format!("{prefix}.diffusion_vlimit_dm_full_off"),
        *diffusion_vlimit_dm_full_off,
    );
    rec.f64(&format!("{prefix}.diffusion_vlimit"), *diffusion_vlimit);
    rec.f64(
        &format!("{prefix}.diffusion_min_t_for_radaccel"),
        *diffusion_min_t_for_radaccel,
    );
    rec.f64(
        &format!("{prefix}.diffusion_max_t_for_radaccel"),
        *diffusion_max_t_for_radaccel,
    );
    rec.isize(
        &format!("{prefix}.diffusion_min_z_for_radaccel"),
        *diffusion_min_z_for_radaccel,
    );
    rec.isize(
        &format!("{prefix}.diffusion_max_z_for_radaccel"),
        *diffusion_max_z_for_radaccel,
    );
    rec.bool(
        &format!("{prefix}.diffusion_screening_for_radaccel"),
        *diffusion_screening_for_radaccel,
    );
    rec.bool(
        &format!("{prefix}.diffusion_use_full_net"),
        *diffusion_use_full_net,
    );
    rec.usize(
        &format!("{prefix}.diffusion_num_classes"),
        *diffusion_num_classes,
    );
    rec.slice_str(
        &format!("{prefix}.diffusion_class_representative"),
        diffusion_class_representative,
    );
    rec.slice_f64(
        &format!("{prefix}.diffusion_class_a_max"),
        diffusion_class_a_max,
    );
    rec.slice_f64(
        &format!("{prefix}.diffusion_class_typical_charge"),
        diffusion_class_typical_charge,
    );
    rec.slice_f64(
        &format!("{prefix}.diffusion_class_factor"),
        diffusion_class_factor,
    );
    rec.bool(
        &format!("{prefix}.diffusion_use_isolve"),
        *diffusion_use_isolve,
    );
    rec.f64(
        &format!("{prefix}.diffusion_rtol_for_isolve"),
        *diffusion_rtol_for_isolve,
    );
    rec.f64(
        &format!("{prefix}.diffusion_atol_for_isolve"),
        *diffusion_atol_for_isolve,
    );
    rec.usize(
        &format!("{prefix}.diffusion_maxsteps_for_isolve"),
        *diffusion_maxsteps_for_isolve,
    );
    rec.str(
        &format!("{prefix}.diffusion_isolve_solver"),
        diffusion_isolve_solver,
    );
    rec.isize(
        &format!("{prefix}.diffusion_dump_call_number"),
        *diffusion_dump_call_number,
    );
    rec.bool(
        &format!("{prefix}.phase_separation_mixing_use_brunt"),
        *phase_separation_mixing_use_brunt,
    );
    rec.bool(
        &format!("{prefix}.phase_separation_no_diffusion"),
        *phase_separation_no_diffusion,
    );
    rec.bool(
        &format!("{prefix}.use_other_diffusion"),
        *use_other_diffusion,
    );
    rec.bool(
        &format!("{prefix}.use_other_diffusion_factor"),
        *use_other_diffusion_factor,
    );
    rec.bool(
        &format!("{prefix}.use_other_diffusion_coefficients"),
        *use_other_diffusion_coefficients,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_misc_controls(
    val: &MiscControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let MiscControls {
        v_drag_factor,
        v_drag,
        q_for_v_drag_full_off,
        q_for_v_drag_full_on,
        fix_d_eos_dxa_partials,
        lgt_lo_for_set_new_abundances,
        lgt_hi_for_set_new_abundances,
        rsp2_min_lt_div_l_for_overshooting_mixing_type,
        rsp2_min_lc_div_l_for_convective_mixing_type,
        default_net_name,
        use_other_gradr_factor,
        use_other_energy_implicit,
        tdc_hydro_nz,
        tdc_hydro_nz_outer,
        tdc_hydro_t_anchor,
        tdc_hydro_dq_1_factor,
        remesh_for_tdc_pulsations_log_core_zoning,
        fgong_header,
        energy_conservation_dump_model_number,
        solver_save_photo_call_number,
        use_other_pgstar_plots,
        use_other_set_pgstar_controls,
        use_other_export_pulse_data,
        use_other_get_pulse_data,
        use_other_edit_pulse_data,
        save_controls_namelist,
        controls_namelist_name,
        atm_fixed_teff,
        atm_fixed_tsurf,
        atm_fixed_psurf,
        use_other_net_get,
        use_other_net_derivs,
        star_history_dbl_format,
        star_history_int_format,
        star_history_txt_format,
        profile_dbl_format,
        profile_int_format,
        profile_txt_format,
        tsurf_factor,
        use_other_astero_freq_corr,
    } = val;
    rec.f64(&format!("{prefix}.v_drag_factor"), *v_drag_factor);
    rec.f64(&format!("{prefix}.v_drag"), *v_drag);
    rec.f64(
        &format!("{prefix}.q_for_v_drag_full_off"),
        *q_for_v_drag_full_off,
    );
    rec.f64(
        &format!("{prefix}.q_for_v_drag_full_on"),
        *q_for_v_drag_full_on,
    );
    rec.bool(
        &format!("{prefix}.fix_d_eos_dxa_partials"),
        *fix_d_eos_dxa_partials,
    );
    rec.f64(
        &format!("{prefix}.lgt_lo_for_set_new_abundances"),
        *lgt_lo_for_set_new_abundances,
    );
    rec.f64(
        &format!("{prefix}.lgt_hi_for_set_new_abundances"),
        *lgt_hi_for_set_new_abundances,
    );
    rec.f64(
        &format!("{prefix}.rsp2_min_lt_div_l_for_overshooting_mixing_type"),
        *rsp2_min_lt_div_l_for_overshooting_mixing_type,
    );
    rec.f64(
        &format!("{prefix}.rsp2_min_lc_div_l_for_convective_mixing_type"),
        *rsp2_min_lc_div_l_for_convective_mixing_type,
    );
    rec.str(&format!("{prefix}.default_net_name"), default_net_name);
    rec.bool(
        &format!("{prefix}.use_other_gradr_factor"),
        *use_other_gradr_factor,
    );
    rec.bool(
        &format!("{prefix}.use_other_energy_implicit"),
        *use_other_energy_implicit,
    );
    rec.i64(&format!("{prefix}.tdc_hydro_nz"), *tdc_hydro_nz);
    rec.i64(&format!("{prefix}.tdc_hydro_nz_outer"), *tdc_hydro_nz_outer);
    rec.f64(&format!("{prefix}.tdc_hydro_t_anchor"), *tdc_hydro_t_anchor);
    rec.f64(
        &format!("{prefix}.tdc_hydro_dq_1_factor"),
        *tdc_hydro_dq_1_factor,
    );
    rec.bool(
        &format!("{prefix}.remesh_for_tdc_pulsations_log_core_zoning"),
        *remesh_for_tdc_pulsations_log_core_zoning,
    );
    rec.slice_str(&format!("{prefix}.fgong_header"), fgong_header);
    rec.i64(
        &format!("{prefix}.energy_conservation_dump_model_number"),
        *energy_conservation_dump_model_number,
    );
    rec.i64(
        &format!("{prefix}.solver_save_photo_call_number"),
        *solver_save_photo_call_number,
    );
    rec.bool(
        &format!("{prefix}.use_other_pgstar_plots"),
        *use_other_pgstar_plots,
    );
    rec.bool(
        &format!("{prefix}.use_other_set_pgstar_controls"),
        *use_other_set_pgstar_controls,
    );
    rec.bool(
        &format!("{prefix}.use_other_export_pulse_data"),
        *use_other_export_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.use_other_get_pulse_data"),
        *use_other_get_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.use_other_edit_pulse_data"),
        *use_other_edit_pulse_data,
    );
    rec.bool(
        &format!("{prefix}.save_controls_namelist"),
        *save_controls_namelist,
    );
    rec.str(
        &format!("{prefix}.controls_namelist_name"),
        controls_namelist_name,
    );
    rec.f64(&format!("{prefix}.atm_fixed_teff"), *atm_fixed_teff);
    rec.f64(&format!("{prefix}.atm_fixed_tsurf"), *atm_fixed_tsurf);
    rec.f64(&format!("{prefix}.atm_fixed_psurf"), *atm_fixed_psurf);
    rec.bool(&format!("{prefix}.use_other_net_get"), *use_other_net_get);
    rec.bool(
        &format!("{prefix}.use_other_net_derivs"),
        *use_other_net_derivs,
    );
    rec.str(
        &format!("{prefix}.star_history_dbl_format"),
        star_history_dbl_format,
    );
    rec.str(
        &format!("{prefix}.star_history_int_format"),
        star_history_int_format,
    );
    rec.str(
        &format!("{prefix}.star_history_txt_format"),
        star_history_txt_format,
    );
    rec.str(&format!("{prefix}.profile_dbl_format"), profile_dbl_format);
    rec.str(&format!("{prefix}.profile_int_format"), profile_int_format);
    rec.str(&format!("{prefix}.profile_txt_format"), profile_txt_format);
    rec.f64(&format!("{prefix}.tsurf_factor"), *tsurf_factor);
    rec.bool(
        &format!("{prefix}.use_other_astero_freq_corr"),
        *use_other_astero_freq_corr,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_overshoot_param_set(
    val: &OvershootParamSet,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let OvershootParamSet {
        scheme,
        zone_type,
        zone_loc,
        bdy_loc,
        f,
        f0,
        d0,
        delta0,
        mass_full_on,
        mass_full_off,
    } = val;
    rec.str(&format!("{prefix}.scheme"), scheme);
    rec.str(&format!("{prefix}.zone_type"), zone_type);
    rec.str(&format!("{prefix}.zone_loc"), zone_loc);
    rec.str(&format!("{prefix}.bdy_loc"), bdy_loc);
    rec.f64(&format!("{prefix}.f"), *f);
    rec.f64(&format!("{prefix}.f0"), *f0);
    rec.f64(&format!("{prefix}.d0"), *d0);
    rec.f64(&format!("{prefix}.delta0"), *delta0);
    rec.f64(&format!("{prefix}.mass_full_on"), *mass_full_on);
    rec.f64(&format!("{prefix}.mass_full_off"), *mass_full_off);
}
#[allow(clippy::too_many_lines)]
fn rec_predictive_param_set(
    val: &PredictiveParamSet,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let PredictiveParamSet {
        predictive_mix,
        zone_type,
        zone_loc,
        bdy_loc,
        bdy_q_min,
        bdy_q_max,
        superad_thresh,
        avoid_reversal,
        limit_ingestion,
        ingestion_factor,
    } = val;
    rec.bool(&format!("{prefix}.predictive_mix"), *predictive_mix);
    rec.str(&format!("{prefix}.zone_type"), zone_type);
    rec.str(&format!("{prefix}.zone_loc"), zone_loc);
    rec.str(&format!("{prefix}.bdy_loc"), bdy_loc);
    rec.f64(&format!("{prefix}.bdy_q_min"), *bdy_q_min);
    rec.f64(&format!("{prefix}.bdy_q_max"), *bdy_q_max);
    rec.f64(&format!("{prefix}.superad_thresh"), *superad_thresh);
    rec.str(&format!("{prefix}.avoid_reversal"), avoid_reversal);
    rec.str(&format!("{prefix}.limit_ingestion"), limit_ingestion);
    rec.f64(&format!("{prefix}.ingestion_factor"), *ingestion_factor);
}
#[allow(clippy::too_many_lines)]
fn rec_mix_wind_controls(
    val: &MixWindControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let MixWindControls {
        overshoot_sets,
        overshoot_d_min,
        overshoot_brunt_b_max,
        min_overshoot_q,
        overshoot_alpha,
        limit_overshoot_hp_using_size_of_convection_zone,
        burn_z_mix_region_logt,
        burn_he_mix_region_logt,
        burn_h_mix_region_logt,
        max_y_for_burn_z_mix_region,
        max_x_for_burn_he_mix_region,
        predictive_sets,
        conv_premix_avoid_increase,
        conv_premix_time_factor,
        conv_premix_fix_pgas,
        make_gradr_sticky_in_solver_iters,
        zero_when_allocate,
        min_logt_for_make_gradr_sticky_in_solver_iters,
        set_min_d_mix,
        mass_lower_limit_for_min_d_mix,
        mass_upper_limit_for_min_d_mix,
        min_center_ye_for_min_d_mix,
        okay_to_remove_mixing_singleton,
        clip_d_limit,
        min_convective_gap,
        min_thermohaline_gap,
        min_thermohaline_dropout,
        max_dropout_gradl_sub_grada,
        min_semiconvection_gap,
        remove_embedded_semiconvection,
        hot_wind_scheme,
        rgb_to_agb_wind_switch,
        dutch_wind_lowt_scheme,
        bjorklund_scaling_factor,
        de_jager_scaling_factor,
        van_loon_scaling_factor,
        nieuwenhuijzen_scaling_factor,
        min_wind,
        max_wind,
        mdot_omega_power,
        max_rotational_mdot_boost,
        max_mdot_jump_for_rotation,
        rotational_mdot_boost_fac,
        rotational_mdot_kh_fac,
        max_mdot_redo_cnt,
        min_years_dt_for_redo_mdot,
        surf_omega_div_omega_crit_tol,
        mdot_revise_factor,
        implicit_mdot_boost,
        surf_avg_tau_min,
        surf_avg_tau,
        am_d_mix_factor,
        no_wind_if_no_rotation,
        super_eddington_wind_ledd_factor,
        wind_boost_full_off_l_div_ledd,
        wind_boost_full_on_l_div_ledd,
        super_eddington_wind_max_boost,
        max_star_mass_for_gain,
        min_star_mass_for_loss,
        use_accreted_material_j,
        accreted_material_j,
        min_q_for_k_below_const_q,
        max_q_for_k_below_const_q,
        max_logt_for_k_below_const_q,
        min_q_for_k_const_mass,
        max_q_for_k_const_mass,
        max_logt_for_k_const_mass,
        eps_mdot_factor,
        eps_mdot_leak_frac_factor,
        eps_wd_sedimentation_factor,
        extra_power_source,
        inject_uniform_extra_heat,
        min_q_for_uniform_extra_heat,
        max_q_for_uniform_extra_heat,
        inject_extra_ergs_sec,
        base_of_inject_extra_ergs_sec,
        total_mass_for_inject_extra_ergs_sec,
        start_time_for_inject_extra_ergs_sec,
        duration_for_inject_extra_ergs_sec,
        inject_until_reach_model_with_total_energy,
        max_allowed_nz,
        remesh_max_allowed_logt,
        mesh_pgas_div_p_exponent,
        mesh_delta_coeff_for_hight,
        logt_max_for_standard_mesh_delta_coeff,
        logt_min_for_hight_mesh_delta_coeff,
        max_dq,
        min_dq,
        min_dq_for_split,
        min_dq_for_xa,
        min_dq_for_xa_convective,
        min_dq_for_logt,
        mesh_min_dlnr,
        merge_if_dlnr_too_small,
        mesh_min_dr_div_drstar,
        merge_if_dr_div_drstar_too_small,
        mesh_min_dr_div_cs,
        merge_if_dr_div_cs_too_small,
        mesh_max_allowed_ratio,
        max_delta_x_for_merge,
        max_surface_cell_dq,
        min_surface_cell_dq,
        max_center_cell_dq,
        max_num_subcells,
        max_num_merge_cells,
        max_num_merge_surface_cells,
        mesh_adjust_get_t_from_e,
        mesh_ok_to_merge,
        mesh_max_k_old_for_split,
        mesh_min_k_old_for_split,
        e_function_weight,
        e_function_param,
        p_function_weight,
        t_function1_weight,
        t_function2_weight,
        t_function2_param,
        r_function_weight,
        r_function_param,
        r_function2_weight,
        r_function2_param1,
        r_function2_param2,
        r_function3_weight,
        m_function_weight,
        m_function_param,
        gradt_function_weight,
        log_tau_function_weight,
        log_kap_function_weight,
        omega_function_weight,
        gam_function_weight,
        gam_function_param1,
        gam_function_param2,
        xa_function_species,
        xa_function_weight,
        xa_function_param,
        xa_mesh_delta_coeff,
        mesh_delta_coeff_factor_smooth_iters,
        mesh_logx_species,
        mesh_logx_min_for_extra,
        mesh_dlogx_dlogp_extra,
        mesh_dlogx_dlogp_full_on,
        mesh_dlogx_dlogp_full_off,
        mesh_dlog_eps_min_for_extra,
        mesh_dlog_eps_dlogp_full_on,
        mesh_dlog_eps_dlogp_full_off,
        mesh_dlog_pp_dlogp_extra,
        mesh_dlog_cno_dlogp_extra,
        mesh_dlog_3alf_dlogp_extra,
        mesh_dlog_burn_c_dlogp_extra,
        mesh_dlog_burn_n_dlogp_extra,
        mesh_dlog_burn_o_dlogp_extra,
        mesh_dlog_burn_ne_dlogp_extra,
        mesh_dlog_burn_na_dlogp_extra,
        mesh_dlog_burn_mg_dlogp_extra,
        mesh_dlog_cc_dlogp_extra,
        mesh_dlog_co_dlogp_extra,
        mesh_dlog_oo_dlogp_extra,
        mesh_dlog_burn_si_dlogp_extra,
        mesh_dlog_burn_s_dlogp_extra,
        mesh_dlog_burn_ar_dlogp_extra,
        mesh_dlog_burn_ca_dlogp_extra,
        mesh_dlog_burn_ti_dlogp_extra,
        mesh_dlog_burn_cr_dlogp_extra,
        mesh_dlog_burn_fe_dlogp_extra,
        mesh_dlog_pnhe4_dlogp_extra,
        mesh_dlog_other_dlogp_extra,
        mesh_dlog_photo_dlogp_extra,
        convective_bdy_weight,
        convective_bdy_dq_limit,
        convective_bdy_min_dt_yrs,
        max_rel_delta_ie_for_mesh_total_energy_balance,
        trace_mesh_adjust_error_in_conservation,
        restore_mesh_on_retry,
        num_steps_to_hold_mesh_after_retry,
        remesh_dt_limit,
        use_other_mesh_functions,
        use_other_mesh_delta_coeff_factor,
        use_hydro_merge_limits_in_mesh_plan,
        use_split_merge_amr,
        split_merge_amr_logtau_zoning,
        split_merge_amr_log_zoning,
        split_merge_amr_hybrid_zoning,
        split_merge_amr_flipped_hybrid_zoning,
        split_merge_amr_nz_baseline,
        split_merge_amr_nz_r_core,
        split_merge_amr_nz_r_core_fraction,
        split_merge_amr_mesh_delta_coeff,
        split_merge_amr_maxlong,
        split_merge_amr_maxshort,
        merge_amr_max_abs_du_div_cs,
        merge_amr_du_div_cs_limit_only_for_compression,
        merge_amr_inhibit_at_jumps,
        merge_amr_ignore_surface_cells,
        merge_amr_k_for_ignore_surface_cells,
        merge_amr_ignore_core_cells,
        merge_amr_logt_for_ignore_core_cells,
        split_amr_ignore_core_cells,
        split_amr_logt_for_ignore_core_cells,
        split_merge_amr_avoid_repeated_remesh,
        split_merge_amr_dq_min,
        split_merge_amr_dq_max,
        split_merge_amr_r_core_cm,
        split_merge_amr_max_iters,
        split_merge_amr_okay_to_split_1,
        split_merge_amr_okay_to_split_nz,
        equal_split_density_amr,
        delta_mdot_atol,
        delta_mdot_rtol,
        delta_mdot_limit,
        delta_mdot_hard_limit,
        w_div_wcrit_max,
        w_div_wcrit_max2,
        simple_i_rot_flag,
        am_gradmu_factor,
        d_dsi_factor,
        d_sh_factor,
        d_ssi_factor,
        d_es_factor,
        d_gsf_factor,
        d_st_factor,
        d_visc_factor,
        am_nu_factor,
        am_nu_non_rotation_factor,
        am_nu_dsi_factor,
        am_nu_sh_factor,
        am_nu_ssi_factor,
        am_nu_es_factor,
        am_nu_gsf_factor,
        am_nu_st_factor,
        am_nu_visc_factor,
        am_nu_omega_rot_factor,
        am_nu_omega_non_rot_factor,
        am_nu_j_rot_factor,
        am_nu_j_non_rot_factor,
        smooth_d_dsi,
        smooth_d_sh,
        smooth_d_ssi,
        smooth_d_es,
        smooth_d_gsf,
        smooth_d_st,
        smooth_nu_st,
        d_mix_rotation_max_logt_full_on,
        d_mix_rotation_min_logt_full_off,
        d_mix_rotation_min_tau_full_on,
        d_mix_rotation_min_tau_full_off,
        set_uniform_am_nu_non_rot,
        uniform_am_nu_non_rot,
        set_min_am_nu_non_rot,
        min_am_nu_non_rot,
        min_center_ye_for_min_am_nu_non_rot,
        smooth_d_omega,
        smooth_am_nu_rot,
        d_omega_mixing_rate,
        d_omega_mixing_across_convection_boundary,
        max_q_for_d_omega_zero_in_convection_region,
        nu_omega_mixing_rate,
        nu_omega_mixing_across_convection_boundary,
        max_q_for_nu_omega_zero_in_convection_region,
        st_angsmt,
        st_angsml,
        am_sig_term_limit,
        angular_momentum_error_warn,
        angular_momentum_error_retry,
        recalc_mixing_info_each_substep,
        premix_omega,
        do_adjust_j_lost,
        adjust_j_fraction,
        min_q_for_adjust_j_lost,
        min_j_div_delta_j,
        skip_rotation_in_convection_zones,
        num_cells_for_smooth_gradl_composition_term,
        threshold_for_smooth_gradl_composition_term,
        num_cells_for_smooth_brunt_b,
        threshold_for_smooth_brunt_b,
        min_magnitude_brunt_b,
        brunt_n2_coefficient,
        recalc_mix_info_after_evolve,
        t_mix_limit,
        set_min_d_mix_below_tmax,
        min_d_mix_below_tmax,
        set_min_d_mix_in_h_he,
        min_d_mix_in_h_he,
        d_mix_zero_region_bottom_q,
        d_mix_zero_region_top_q,
        dq_d_mix_zero_at_h_he_crossover,
        dq_d_mix_zero_at_h_c_crossover,
        prune_bad_cz_min_hp_height,
        prune_bad_cz_min_log_eps_nuc,
        sig_min_factor_for_high_tcenter,
        tcenter_min_for_sig_min_factor_full_on,
        tcenter_max_for_sig_min_factor_full_off,
        max_delta_m_to_bdy_for_sig_min_factor,
        delta_m_upper_for_sig_min_factor,
        delta_m_lower_for_sig_min_factor,
        use_t_tau_gradr_factor,
        alt_scale_height_flag,
        mlt_use_rotation_correction,
        remove_small_d_limit,
        mlt_make_surface_no_mixing,
        max_logt_for_mlt,
        no_mlt_below_shock,
        max_v_for_convection,
        max_q_for_convection_with_hydro_on,
        max_v_div_cs_for_convection,
        max_abs_du_div_cs_for_convection,
        mlt_gradt_fraction,
        use_superad_reduction,
        superad_reduction_gamma_limit,
        superad_reduction_gamma_limit_scale,
        superad_reduction_gamma_inv_scale,
        superad_reduction_diff_grads_limit,
        superad_reduction_limit,
        okay_to_reduce_gradt_excess,
        gradt_excess_f1,
        gradt_excess_f2,
        gradt_excess_age_fraction,
        gradt_excess_max_change,
        gradt_excess_lambda1,
        gradt_excess_beta1,
        gradt_excess_lambda2,
        gradt_excess_beta2,
        gradt_excess_dlambda,
        gradt_excess_dbeta,
        gradt_excess_max_center_h1,
        gradt_excess_min_center_he4,
        gradt_excess_max_logt,
        gradt_excess_min_log_tau_full_on,
        gradt_excess_max_log_tau_full_off,
        tdc_num_innermost_cells_forced_nonturbulent,
        tdc_num_outermost_cells_forced_nonturbulent,
        conv_premix_dump_snapshots,
        mass_change_full_on_dt,
        mass_change_full_off_dt,
        max_t_center_for_any_mass_loss,
        max_t_center_for_full_mass_loss,
        wind_h_envelope_limit,
        wind_h_he_envelope_limit,
        wind_he_layer_limit,
        rlo_scaling_factor,
        rlo_wind_min_l,
        rlo_wind_max_teff,
        rlo_wind_roche_lobe_radius,
        rlo_wind_base_mdot,
        rlo_wind_scale_height,
        roche_lobe_xfer_full_on,
        roche_lobe_xfer_full_off,
        num_accretion_species,
        accretion_h2,
        accretion_he3,
        accretion_zfracs,
        accretion_dump_missing_metals_into_heaviest,
        z_fraction_li,
        z_fraction_be,
        z_fraction_b,
        z_fraction_c,
        z_fraction_n,
        z_fraction_o,
        z_fraction_f,
        z_fraction_ne,
        z_fraction_na,
        z_fraction_mg,
        z_fraction_al,
        z_fraction_si,
        z_fraction_p,
        z_fraction_s,
        z_fraction_cl,
        z_fraction_ar,
        z_fraction_k,
        z_fraction_ca,
        z_fraction_sc,
        z_fraction_ti,
        z_fraction_v,
        z_fraction_cr,
        z_fraction_mn,
        z_fraction_fe,
        z_fraction_co,
        z_fraction_ni,
        z_fraction_cu,
        z_fraction_zn,
        smooth_outer_xa_big,
        smooth_outer_xa_small,
    } = val;
    for (idx, elem) in overshoot_sets.iter().enumerate() {
        rec_overshoot_param_set(
            elem,
            &format!("{prefix}.overshoot_sets[{idx}]"),
            rec,
        );
    }
    rec.f64(&format!("{prefix}.overshoot_d_min"), *overshoot_d_min);
    rec.f64(
        &format!("{prefix}.overshoot_brunt_b_max"),
        *overshoot_brunt_b_max,
    );
    rec.f64(&format!("{prefix}.min_overshoot_q"), *min_overshoot_q);
    rec.f64(&format!("{prefix}.overshoot_alpha"), *overshoot_alpha);
    rec.bool(
        &format!("{prefix}.limit_overshoot_hp_using_size_of_convection_zone"),
        *limit_overshoot_hp_using_size_of_convection_zone,
    );
    rec.f64(
        &format!("{prefix}.burn_z_mix_region_logt"),
        *burn_z_mix_region_logt,
    );
    rec.f64(
        &format!("{prefix}.burn_he_mix_region_logt"),
        *burn_he_mix_region_logt,
    );
    rec.f64(
        &format!("{prefix}.burn_h_mix_region_logt"),
        *burn_h_mix_region_logt,
    );
    rec.f64(
        &format!("{prefix}.max_y_for_burn_z_mix_region"),
        *max_y_for_burn_z_mix_region,
    );
    rec.f64(
        &format!("{prefix}.max_x_for_burn_he_mix_region"),
        *max_x_for_burn_he_mix_region,
    );
    for (idx, elem) in predictive_sets.iter().enumerate() {
        rec_predictive_param_set(
            elem,
            &format!("{prefix}.predictive_sets[{idx}]"),
            rec,
        );
    }
    rec.bool(
        &format!("{prefix}.conv_premix_avoid_increase"),
        *conv_premix_avoid_increase,
    );
    rec.f64(
        &format!("{prefix}.conv_premix_time_factor"),
        *conv_premix_time_factor,
    );
    rec.bool(
        &format!("{prefix}.conv_premix_fix_pgas"),
        *conv_premix_fix_pgas,
    );
    rec.bool(
        &format!("{prefix}.make_gradr_sticky_in_solver_iters"),
        *make_gradr_sticky_in_solver_iters,
    );
    rec.bool(&format!("{prefix}.zero_when_allocate"), *zero_when_allocate);
    rec.f64(
        &format!("{prefix}.min_logt_for_make_gradr_sticky_in_solver_iters"),
        *min_logt_for_make_gradr_sticky_in_solver_iters,
    );
    rec.bool(&format!("{prefix}.set_min_d_mix"), *set_min_d_mix);
    rec.f64(
        &format!("{prefix}.mass_lower_limit_for_min_d_mix"),
        *mass_lower_limit_for_min_d_mix,
    );
    rec.f64(
        &format!("{prefix}.mass_upper_limit_for_min_d_mix"),
        *mass_upper_limit_for_min_d_mix,
    );
    rec.f64(
        &format!("{prefix}.min_center_ye_for_min_d_mix"),
        *min_center_ye_for_min_d_mix,
    );
    rec.bool(
        &format!("{prefix}.okay_to_remove_mixing_singleton"),
        *okay_to_remove_mixing_singleton,
    );
    rec.f64(&format!("{prefix}.clip_d_limit"), *clip_d_limit);
    rec.f64(&format!("{prefix}.min_convective_gap"), *min_convective_gap);
    rec.f64(
        &format!("{prefix}.min_thermohaline_gap"),
        *min_thermohaline_gap,
    );
    rec.f64(
        &format!("{prefix}.min_thermohaline_dropout"),
        *min_thermohaline_dropout,
    );
    rec.f64(
        &format!("{prefix}.max_dropout_gradl_sub_grada"),
        *max_dropout_gradl_sub_grada,
    );
    rec.f64(
        &format!("{prefix}.min_semiconvection_gap"),
        *min_semiconvection_gap,
    );
    rec.bool(
        &format!("{prefix}.remove_embedded_semiconvection"),
        *remove_embedded_semiconvection,
    );
    rec.str(&format!("{prefix}.hot_wind_scheme"), hot_wind_scheme);
    rec.f64(
        &format!("{prefix}.rgb_to_agb_wind_switch"),
        *rgb_to_agb_wind_switch,
    );
    rec.str(
        &format!("{prefix}.dutch_wind_lowt_scheme"),
        dutch_wind_lowt_scheme,
    );
    rec.f64(
        &format!("{prefix}.bjorklund_scaling_factor"),
        *bjorklund_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.de_jager_scaling_factor"),
        *de_jager_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.van_loon_scaling_factor"),
        *van_loon_scaling_factor,
    );
    rec.f64(
        &format!("{prefix}.nieuwenhuijzen_scaling_factor"),
        *nieuwenhuijzen_scaling_factor,
    );
    rec.f64(&format!("{prefix}.min_wind"), *min_wind);
    rec.f64(&format!("{prefix}.max_wind"), *max_wind);
    rec.f64(&format!("{prefix}.mdot_omega_power"), *mdot_omega_power);
    rec.f64(
        &format!("{prefix}.max_rotational_mdot_boost"),
        *max_rotational_mdot_boost,
    );
    rec.f64(
        &format!("{prefix}.max_mdot_jump_for_rotation"),
        *max_mdot_jump_for_rotation,
    );
    rec.f64(
        &format!("{prefix}.rotational_mdot_boost_fac"),
        *rotational_mdot_boost_fac,
    );
    rec.f64(
        &format!("{prefix}.rotational_mdot_kh_fac"),
        *rotational_mdot_kh_fac,
    );
    rec.usize(&format!("{prefix}.max_mdot_redo_cnt"), *max_mdot_redo_cnt);
    rec.f64(
        &format!("{prefix}.min_years_dt_for_redo_mdot"),
        *min_years_dt_for_redo_mdot,
    );
    rec.f64(
        &format!("{prefix}.surf_omega_div_omega_crit_tol"),
        *surf_omega_div_omega_crit_tol,
    );
    rec.f64(&format!("{prefix}.mdot_revise_factor"), *mdot_revise_factor);
    rec.f64(
        &format!("{prefix}.implicit_mdot_boost"),
        *implicit_mdot_boost,
    );
    rec.f64(&format!("{prefix}.surf_avg_tau_min"), *surf_avg_tau_min);
    rec.f64(&format!("{prefix}.surf_avg_tau"), *surf_avg_tau);
    rec.f64(&format!("{prefix}.am_d_mix_factor"), *am_d_mix_factor);
    rec.bool(
        &format!("{prefix}.no_wind_if_no_rotation"),
        *no_wind_if_no_rotation,
    );
    rec.f64(
        &format!("{prefix}.super_eddington_wind_ledd_factor"),
        *super_eddington_wind_ledd_factor,
    );
    rec.f64(
        &format!("{prefix}.wind_boost_full_off_l_div_ledd"),
        *wind_boost_full_off_l_div_ledd,
    );
    rec.f64(
        &format!("{prefix}.wind_boost_full_on_l_div_ledd"),
        *wind_boost_full_on_l_div_ledd,
    );
    rec.f64(
        &format!("{prefix}.super_eddington_wind_max_boost"),
        *super_eddington_wind_max_boost,
    );
    rec.f64(
        &format!("{prefix}.max_star_mass_for_gain"),
        *max_star_mass_for_gain,
    );
    rec.f64(
        &format!("{prefix}.min_star_mass_for_loss"),
        *min_star_mass_for_loss,
    );
    rec.bool(
        &format!("{prefix}.use_accreted_material_j"),
        *use_accreted_material_j,
    );
    rec.f64(
        &format!("{prefix}.accreted_material_j"),
        *accreted_material_j,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_k_below_const_q"),
        *min_q_for_k_below_const_q,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_k_below_const_q"),
        *max_q_for_k_below_const_q,
    );
    rec.f64(
        &format!("{prefix}.max_logt_for_k_below_const_q"),
        *max_logt_for_k_below_const_q,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_k_const_mass"),
        *min_q_for_k_const_mass,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_k_const_mass"),
        *max_q_for_k_const_mass,
    );
    rec.f64(
        &format!("{prefix}.max_logt_for_k_const_mass"),
        *max_logt_for_k_const_mass,
    );
    rec.f64(&format!("{prefix}.eps_mdot_factor"), *eps_mdot_factor);
    rec.f64(
        &format!("{prefix}.eps_mdot_leak_frac_factor"),
        *eps_mdot_leak_frac_factor,
    );
    rec.f64(
        &format!("{prefix}.eps_wd_sedimentation_factor"),
        *eps_wd_sedimentation_factor,
    );
    rec.f64(&format!("{prefix}.extra_power_source"), *extra_power_source);
    rec.f64(
        &format!("{prefix}.inject_uniform_extra_heat"),
        *inject_uniform_extra_heat,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_uniform_extra_heat"),
        *min_q_for_uniform_extra_heat,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_uniform_extra_heat"),
        *max_q_for_uniform_extra_heat,
    );
    rec.f64(
        &format!("{prefix}.inject_extra_ergs_sec"),
        *inject_extra_ergs_sec,
    );
    rec.f64(
        &format!("{prefix}.base_of_inject_extra_ergs_sec"),
        *base_of_inject_extra_ergs_sec,
    );
    rec.f64(
        &format!("{prefix}.total_mass_for_inject_extra_ergs_sec"),
        *total_mass_for_inject_extra_ergs_sec,
    );
    rec.f64(
        &format!("{prefix}.start_time_for_inject_extra_ergs_sec"),
        *start_time_for_inject_extra_ergs_sec,
    );
    rec.f64(
        &format!("{prefix}.duration_for_inject_extra_ergs_sec"),
        *duration_for_inject_extra_ergs_sec,
    );
    rec.f64(
        &format!("{prefix}.inject_until_reach_model_with_total_energy"),
        *inject_until_reach_model_with_total_energy,
    );
    rec.isize(&format!("{prefix}.max_allowed_nz"), *max_allowed_nz);
    rec.f64(
        &format!("{prefix}.remesh_max_allowed_logt"),
        *remesh_max_allowed_logt,
    );
    rec.f64(
        &format!("{prefix}.mesh_pgas_div_p_exponent"),
        *mesh_pgas_div_p_exponent,
    );
    rec.f64(
        &format!("{prefix}.mesh_delta_coeff_for_hight"),
        *mesh_delta_coeff_for_hight,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_standard_mesh_delta_coeff"),
        *logt_max_for_standard_mesh_delta_coeff,
    );
    rec.f64(
        &format!("{prefix}.logt_min_for_hight_mesh_delta_coeff"),
        *logt_min_for_hight_mesh_delta_coeff,
    );
    rec.f64(&format!("{prefix}.max_dq"), *max_dq);
    rec.f64(&format!("{prefix}.min_dq"), *min_dq);
    rec.f64(&format!("{prefix}.min_dq_for_split"), *min_dq_for_split);
    rec.f64(&format!("{prefix}.min_dq_for_xa"), *min_dq_for_xa);
    rec.f64(
        &format!("{prefix}.min_dq_for_xa_convective"),
        *min_dq_for_xa_convective,
    );
    rec.f64(&format!("{prefix}.min_dq_for_logt"), *min_dq_for_logt);
    rec.f64(&format!("{prefix}.mesh_min_dlnr"), *mesh_min_dlnr);
    rec.bool(
        &format!("{prefix}.merge_if_dlnr_too_small"),
        *merge_if_dlnr_too_small,
    );
    rec.f64(
        &format!("{prefix}.mesh_min_dr_div_drstar"),
        *mesh_min_dr_div_drstar,
    );
    rec.bool(
        &format!("{prefix}.merge_if_dr_div_drstar_too_small"),
        *merge_if_dr_div_drstar_too_small,
    );
    rec.f64(&format!("{prefix}.mesh_min_dr_div_cs"), *mesh_min_dr_div_cs);
    rec.bool(
        &format!("{prefix}.merge_if_dr_div_cs_too_small"),
        *merge_if_dr_div_cs_too_small,
    );
    rec.f64(
        &format!("{prefix}.mesh_max_allowed_ratio"),
        *mesh_max_allowed_ratio,
    );
    rec.f64(
        &format!("{prefix}.max_delta_x_for_merge"),
        *max_delta_x_for_merge,
    );
    rec.f64(
        &format!("{prefix}.max_surface_cell_dq"),
        *max_surface_cell_dq,
    );
    rec.f64(
        &format!("{prefix}.min_surface_cell_dq"),
        *min_surface_cell_dq,
    );
    rec.f64(&format!("{prefix}.max_center_cell_dq"), *max_center_cell_dq);
    rec.usize(&format!("{prefix}.max_num_subcells"), *max_num_subcells);
    rec.usize(
        &format!("{prefix}.max_num_merge_cells"),
        *max_num_merge_cells,
    );
    rec.usize(
        &format!("{prefix}.max_num_merge_surface_cells"),
        *max_num_merge_surface_cells,
    );
    rec.bool(
        &format!("{prefix}.mesh_adjust_get_t_from_e"),
        *mesh_adjust_get_t_from_e,
    );
    rec.bool(&format!("{prefix}.mesh_ok_to_merge"), *mesh_ok_to_merge);
    rec.isize(
        &format!("{prefix}.mesh_max_k_old_for_split"),
        *mesh_max_k_old_for_split,
    );
    rec.isize(
        &format!("{prefix}.mesh_min_k_old_for_split"),
        *mesh_min_k_old_for_split,
    );
    rec.f64(&format!("{prefix}.e_function_weight"), *e_function_weight);
    rec.f64(&format!("{prefix}.e_function_param"), *e_function_param);
    rec.f64(&format!("{prefix}.p_function_weight"), *p_function_weight);
    rec.f64(&format!("{prefix}.t_function1_weight"), *t_function1_weight);
    rec.f64(&format!("{prefix}.t_function2_weight"), *t_function2_weight);
    rec.f64(&format!("{prefix}.t_function2_param"), *t_function2_param);
    rec.f64(&format!("{prefix}.r_function_weight"), *r_function_weight);
    rec.f64(&format!("{prefix}.r_function_param"), *r_function_param);
    rec.f64(&format!("{prefix}.r_function2_weight"), *r_function2_weight);
    rec.f64(&format!("{prefix}.r_function2_param1"), *r_function2_param1);
    rec.f64(&format!("{prefix}.r_function2_param2"), *r_function2_param2);
    rec.f64(&format!("{prefix}.r_function3_weight"), *r_function3_weight);
    rec.f64(&format!("{prefix}.m_function_weight"), *m_function_weight);
    rec.f64(&format!("{prefix}.m_function_param"), *m_function_param);
    rec.f64(
        &format!("{prefix}.gradt_function_weight"),
        *gradt_function_weight,
    );
    rec.f64(
        &format!("{prefix}.log_tau_function_weight"),
        *log_tau_function_weight,
    );
    rec.f64(
        &format!("{prefix}.log_kap_function_weight"),
        *log_kap_function_weight,
    );
    rec.f64(
        &format!("{prefix}.omega_function_weight"),
        *omega_function_weight,
    );
    rec.f64(
        &format!("{prefix}.gam_function_weight"),
        *gam_function_weight,
    );
    rec.f64(
        &format!("{prefix}.gam_function_param1"),
        *gam_function_param1,
    );
    rec.f64(
        &format!("{prefix}.gam_function_param2"),
        *gam_function_param2,
    );
    rec.slice_str(
        &format!("{prefix}.xa_function_species"),
        xa_function_species,
    );
    rec.slice_f64(&format!("{prefix}.xa_function_weight"), xa_function_weight);
    rec.slice_f64(&format!("{prefix}.xa_function_param"), xa_function_param);
    rec.slice_f64(
        &format!("{prefix}.xa_mesh_delta_coeff"),
        xa_mesh_delta_coeff,
    );
    rec.isize(
        &format!("{prefix}.mesh_delta_coeff_factor_smooth_iters"),
        *mesh_delta_coeff_factor_smooth_iters,
    );
    rec.slice_str(&format!("{prefix}.mesh_logx_species"), mesh_logx_species);
    rec.slice_f64(
        &format!("{prefix}.mesh_logx_min_for_extra"),
        mesh_logx_min_for_extra,
    );
    rec.slice_f64(
        &format!("{prefix}.mesh_dlogx_dlogp_extra"),
        mesh_dlogx_dlogp_extra,
    );
    rec.slice_f64(
        &format!("{prefix}.mesh_dlogx_dlogp_full_on"),
        mesh_dlogx_dlogp_full_on,
    );
    rec.slice_f64(
        &format!("{prefix}.mesh_dlogx_dlogp_full_off"),
        mesh_dlogx_dlogp_full_off,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_eps_min_for_extra"),
        *mesh_dlog_eps_min_for_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_eps_dlogp_full_on"),
        *mesh_dlog_eps_dlogp_full_on,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_eps_dlogp_full_off"),
        *mesh_dlog_eps_dlogp_full_off,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_pp_dlogp_extra"),
        *mesh_dlog_pp_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_cno_dlogp_extra"),
        *mesh_dlog_cno_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_3alf_dlogp_extra"),
        *mesh_dlog_3alf_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_c_dlogp_extra"),
        *mesh_dlog_burn_c_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_n_dlogp_extra"),
        *mesh_dlog_burn_n_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_o_dlogp_extra"),
        *mesh_dlog_burn_o_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_ne_dlogp_extra"),
        *mesh_dlog_burn_ne_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_na_dlogp_extra"),
        *mesh_dlog_burn_na_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_mg_dlogp_extra"),
        *mesh_dlog_burn_mg_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_cc_dlogp_extra"),
        *mesh_dlog_cc_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_co_dlogp_extra"),
        *mesh_dlog_co_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_oo_dlogp_extra"),
        *mesh_dlog_oo_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_si_dlogp_extra"),
        *mesh_dlog_burn_si_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_s_dlogp_extra"),
        *mesh_dlog_burn_s_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_ar_dlogp_extra"),
        *mesh_dlog_burn_ar_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_ca_dlogp_extra"),
        *mesh_dlog_burn_ca_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_ti_dlogp_extra"),
        *mesh_dlog_burn_ti_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_cr_dlogp_extra"),
        *mesh_dlog_burn_cr_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_burn_fe_dlogp_extra"),
        *mesh_dlog_burn_fe_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_pnhe4_dlogp_extra"),
        *mesh_dlog_pnhe4_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_other_dlogp_extra"),
        *mesh_dlog_other_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.mesh_dlog_photo_dlogp_extra"),
        *mesh_dlog_photo_dlogp_extra,
    );
    rec.f64(
        &format!("{prefix}.convective_bdy_weight"),
        *convective_bdy_weight,
    );
    rec.f64(
        &format!("{prefix}.convective_bdy_dq_limit"),
        *convective_bdy_dq_limit,
    );
    rec.f64(
        &format!("{prefix}.convective_bdy_min_dt_yrs"),
        *convective_bdy_min_dt_yrs,
    );
    rec.f64(
        &format!("{prefix}.max_rel_delta_ie_for_mesh_total_energy_balance"),
        *max_rel_delta_ie_for_mesh_total_energy_balance,
    );
    rec.bool(
        &format!("{prefix}.trace_mesh_adjust_error_in_conservation"),
        *trace_mesh_adjust_error_in_conservation,
    );
    rec.bool(
        &format!("{prefix}.restore_mesh_on_retry"),
        *restore_mesh_on_retry,
    );
    rec.isize(
        &format!("{prefix}.num_steps_to_hold_mesh_after_retry"),
        *num_steps_to_hold_mesh_after_retry,
    );
    rec.f64(&format!("{prefix}.remesh_dt_limit"), *remesh_dt_limit);
    rec.bool(
        &format!("{prefix}.use_other_mesh_functions"),
        *use_other_mesh_functions,
    );
    rec.bool(
        &format!("{prefix}.use_other_mesh_delta_coeff_factor"),
        *use_other_mesh_delta_coeff_factor,
    );
    rec.bool(
        &format!("{prefix}.use_hydro_merge_limits_in_mesh_plan"),
        *use_hydro_merge_limits_in_mesh_plan,
    );
    rec.bool(
        &format!("{prefix}.use_split_merge_amr"),
        *use_split_merge_amr,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_logtau_zoning"),
        *split_merge_amr_logtau_zoning,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_log_zoning"),
        *split_merge_amr_log_zoning,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_hybrid_zoning"),
        *split_merge_amr_hybrid_zoning,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_flipped_hybrid_zoning"),
        *split_merge_amr_flipped_hybrid_zoning,
    );
    rec.isize(
        &format!("{prefix}.split_merge_amr_nz_baseline"),
        *split_merge_amr_nz_baseline,
    );
    rec.isize(
        &format!("{prefix}.split_merge_amr_nz_r_core"),
        *split_merge_amr_nz_r_core,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_nz_r_core_fraction"),
        *split_merge_amr_nz_r_core_fraction,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_mesh_delta_coeff"),
        *split_merge_amr_mesh_delta_coeff,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_maxlong"),
        *split_merge_amr_maxlong,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_maxshort"),
        *split_merge_amr_maxshort,
    );
    rec.f64(
        &format!("{prefix}.merge_amr_max_abs_du_div_cs"),
        *merge_amr_max_abs_du_div_cs,
    );
    rec.bool(
        &format!("{prefix}.merge_amr_du_div_cs_limit_only_for_compression"),
        *merge_amr_du_div_cs_limit_only_for_compression,
    );
    rec.bool(
        &format!("{prefix}.merge_amr_inhibit_at_jumps"),
        *merge_amr_inhibit_at_jumps,
    );
    rec.bool(
        &format!("{prefix}.merge_amr_ignore_surface_cells"),
        *merge_amr_ignore_surface_cells,
    );
    rec.isize(
        &format!("{prefix}.merge_amr_k_for_ignore_surface_cells"),
        *merge_amr_k_for_ignore_surface_cells,
    );
    rec.bool(
        &format!("{prefix}.merge_amr_ignore_core_cells"),
        *merge_amr_ignore_core_cells,
    );
    rec.f64(
        &format!("{prefix}.merge_amr_logt_for_ignore_core_cells"),
        *merge_amr_logt_for_ignore_core_cells,
    );
    rec.bool(
        &format!("{prefix}.split_amr_ignore_core_cells"),
        *split_amr_ignore_core_cells,
    );
    rec.f64(
        &format!("{prefix}.split_amr_logt_for_ignore_core_cells"),
        *split_amr_logt_for_ignore_core_cells,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_avoid_repeated_remesh"),
        *split_merge_amr_avoid_repeated_remesh,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_dq_min"),
        *split_merge_amr_dq_min,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_dq_max"),
        *split_merge_amr_dq_max,
    );
    rec.f64(
        &format!("{prefix}.split_merge_amr_r_core_cm"),
        *split_merge_amr_r_core_cm,
    );
    rec.usize(
        &format!("{prefix}.split_merge_amr_max_iters"),
        *split_merge_amr_max_iters,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_okay_to_split_1"),
        *split_merge_amr_okay_to_split_1,
    );
    rec.bool(
        &format!("{prefix}.split_merge_amr_okay_to_split_nz"),
        *split_merge_amr_okay_to_split_nz,
    );
    rec.bool(
        &format!("{prefix}.equal_split_density_amr"),
        *equal_split_density_amr,
    );
    rec.f64(&format!("{prefix}.delta_mdot_atol"), *delta_mdot_atol);
    rec.f64(&format!("{prefix}.delta_mdot_rtol"), *delta_mdot_rtol);
    rec.f64(&format!("{prefix}.delta_mdot_limit"), *delta_mdot_limit);
    rec.f64(
        &format!("{prefix}.delta_mdot_hard_limit"),
        *delta_mdot_hard_limit,
    );
    rec.f64(&format!("{prefix}.w_div_wcrit_max"), *w_div_wcrit_max);
    rec.f64(&format!("{prefix}.w_div_wcrit_max2"), *w_div_wcrit_max2);
    rec.bool(&format!("{prefix}.simple_i_rot_flag"), *simple_i_rot_flag);
    rec.f64(&format!("{prefix}.am_gradmu_factor"), *am_gradmu_factor);
    rec.f64(&format!("{prefix}.d_dsi_factor"), *d_dsi_factor);
    rec.f64(&format!("{prefix}.d_sh_factor"), *d_sh_factor);
    rec.f64(&format!("{prefix}.d_ssi_factor"), *d_ssi_factor);
    rec.f64(&format!("{prefix}.d_es_factor"), *d_es_factor);
    rec.f64(&format!("{prefix}.d_gsf_factor"), *d_gsf_factor);
    rec.f64(&format!("{prefix}.d_st_factor"), *d_st_factor);
    rec.f64(&format!("{prefix}.d_visc_factor"), *d_visc_factor);
    rec.f64(&format!("{prefix}.am_nu_factor"), *am_nu_factor);
    rec.f64(
        &format!("{prefix}.am_nu_non_rotation_factor"),
        *am_nu_non_rotation_factor,
    );
    rec.f64(&format!("{prefix}.am_nu_dsi_factor"), *am_nu_dsi_factor);
    rec.f64(&format!("{prefix}.am_nu_sh_factor"), *am_nu_sh_factor);
    rec.f64(&format!("{prefix}.am_nu_ssi_factor"), *am_nu_ssi_factor);
    rec.f64(&format!("{prefix}.am_nu_es_factor"), *am_nu_es_factor);
    rec.f64(&format!("{prefix}.am_nu_gsf_factor"), *am_nu_gsf_factor);
    rec.f64(&format!("{prefix}.am_nu_st_factor"), *am_nu_st_factor);
    rec.f64(&format!("{prefix}.am_nu_visc_factor"), *am_nu_visc_factor);
    rec.f64(
        &format!("{prefix}.am_nu_omega_rot_factor"),
        *am_nu_omega_rot_factor,
    );
    rec.f64(
        &format!("{prefix}.am_nu_omega_non_rot_factor"),
        *am_nu_omega_non_rot_factor,
    );
    rec.f64(&format!("{prefix}.am_nu_j_rot_factor"), *am_nu_j_rot_factor);
    rec.f64(
        &format!("{prefix}.am_nu_j_non_rot_factor"),
        *am_nu_j_non_rot_factor,
    );
    rec.i64(&format!("{prefix}.smooth_d_dsi"), *smooth_d_dsi);
    rec.i64(&format!("{prefix}.smooth_d_sh"), *smooth_d_sh);
    rec.i64(&format!("{prefix}.smooth_d_ssi"), *smooth_d_ssi);
    rec.i64(&format!("{prefix}.smooth_d_es"), *smooth_d_es);
    rec.i64(&format!("{prefix}.smooth_d_gsf"), *smooth_d_gsf);
    rec.i64(&format!("{prefix}.smooth_d_st"), *smooth_d_st);
    rec.i64(&format!("{prefix}.smooth_nu_st"), *smooth_nu_st);
    rec.f64(
        &format!("{prefix}.d_mix_rotation_max_logt_full_on"),
        *d_mix_rotation_max_logt_full_on,
    );
    rec.f64(
        &format!("{prefix}.d_mix_rotation_min_logt_full_off"),
        *d_mix_rotation_min_logt_full_off,
    );
    rec.f64(
        &format!("{prefix}.d_mix_rotation_min_tau_full_on"),
        *d_mix_rotation_min_tau_full_on,
    );
    rec.f64(
        &format!("{prefix}.d_mix_rotation_min_tau_full_off"),
        *d_mix_rotation_min_tau_full_off,
    );
    rec.bool(
        &format!("{prefix}.set_uniform_am_nu_non_rot"),
        *set_uniform_am_nu_non_rot,
    );
    rec.f64(
        &format!("{prefix}.uniform_am_nu_non_rot"),
        *uniform_am_nu_non_rot,
    );
    rec.bool(
        &format!("{prefix}.set_min_am_nu_non_rot"),
        *set_min_am_nu_non_rot,
    );
    rec.f64(&format!("{prefix}.min_am_nu_non_rot"), *min_am_nu_non_rot);
    rec.f64(
        &format!("{prefix}.min_center_ye_for_min_am_nu_non_rot"),
        *min_center_ye_for_min_am_nu_non_rot,
    );
    rec.i64(&format!("{prefix}.smooth_d_omega"), *smooth_d_omega);
    rec.i64(&format!("{prefix}.smooth_am_nu_rot"), *smooth_am_nu_rot);
    rec.f64(
        &format!("{prefix}.d_omega_mixing_rate"),
        *d_omega_mixing_rate,
    );
    rec.bool(
        &format!("{prefix}.d_omega_mixing_across_convection_boundary"),
        *d_omega_mixing_across_convection_boundary,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_d_omega_zero_in_convection_region"),
        *max_q_for_d_omega_zero_in_convection_region,
    );
    rec.f64(
        &format!("{prefix}.nu_omega_mixing_rate"),
        *nu_omega_mixing_rate,
    );
    rec.bool(
        &format!("{prefix}.nu_omega_mixing_across_convection_boundary"),
        *nu_omega_mixing_across_convection_boundary,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_nu_omega_zero_in_convection_region"),
        *max_q_for_nu_omega_zero_in_convection_region,
    );
    rec.f64(&format!("{prefix}.st_angsmt"), *st_angsmt);
    rec.f64(&format!("{prefix}.st_angsml"), *st_angsml);
    rec.f64(&format!("{prefix}.am_sig_term_limit"), *am_sig_term_limit);
    rec.f64(
        &format!("{prefix}.angular_momentum_error_warn"),
        *angular_momentum_error_warn,
    );
    rec.f64(
        &format!("{prefix}.angular_momentum_error_retry"),
        *angular_momentum_error_retry,
    );
    rec.bool(
        &format!("{prefix}.recalc_mixing_info_each_substep"),
        *recalc_mixing_info_each_substep,
    );
    rec.bool(&format!("{prefix}.premix_omega"), *premix_omega);
    rec.bool(&format!("{prefix}.do_adjust_j_lost"), *do_adjust_j_lost);
    rec.f64(&format!("{prefix}.adjust_j_fraction"), *adjust_j_fraction);
    rec.f64(
        &format!("{prefix}.min_q_for_adjust_j_lost"),
        *min_q_for_adjust_j_lost,
    );
    rec.f64(&format!("{prefix}.min_j_div_delta_j"), *min_j_div_delta_j);
    rec.bool(
        &format!("{prefix}.skip_rotation_in_convection_zones"),
        *skip_rotation_in_convection_zones,
    );
    rec.usize(
        &format!("{prefix}.num_cells_for_smooth_gradl_composition_term"),
        *num_cells_for_smooth_gradl_composition_term,
    );
    rec.f64(
        &format!("{prefix}.threshold_for_smooth_gradl_composition_term"),
        *threshold_for_smooth_gradl_composition_term,
    );
    rec.usize(
        &format!("{prefix}.num_cells_for_smooth_brunt_b"),
        *num_cells_for_smooth_brunt_b,
    );
    rec.f64(
        &format!("{prefix}.threshold_for_smooth_brunt_b"),
        *threshold_for_smooth_brunt_b,
    );
    rec.f64(
        &format!("{prefix}.min_magnitude_brunt_b"),
        *min_magnitude_brunt_b,
    );
    rec.f64(
        &format!("{prefix}.brunt_n2_coefficient"),
        *brunt_n2_coefficient,
    );
    rec.bool(
        &format!("{prefix}.recalc_mix_info_after_evolve"),
        *recalc_mix_info_after_evolve,
    );
    rec.f64(&format!("{prefix}.t_mix_limit"), *t_mix_limit);
    rec.bool(
        &format!("{prefix}.set_min_d_mix_below_tmax"),
        *set_min_d_mix_below_tmax,
    );
    rec.f64(
        &format!("{prefix}.min_d_mix_below_tmax"),
        *min_d_mix_below_tmax,
    );
    rec.bool(
        &format!("{prefix}.set_min_d_mix_in_h_he"),
        *set_min_d_mix_in_h_he,
    );
    rec.f64(&format!("{prefix}.min_d_mix_in_h_he"), *min_d_mix_in_h_he);
    rec.f64(
        &format!("{prefix}.d_mix_zero_region_bottom_q"),
        *d_mix_zero_region_bottom_q,
    );
    rec.f64(
        &format!("{prefix}.d_mix_zero_region_top_q"),
        *d_mix_zero_region_top_q,
    );
    rec.f64(
        &format!("{prefix}.dq_d_mix_zero_at_h_he_crossover"),
        *dq_d_mix_zero_at_h_he_crossover,
    );
    rec.f64(
        &format!("{prefix}.dq_d_mix_zero_at_h_c_crossover"),
        *dq_d_mix_zero_at_h_c_crossover,
    );
    rec.f64(
        &format!("{prefix}.prune_bad_cz_min_hp_height"),
        *prune_bad_cz_min_hp_height,
    );
    rec.f64(
        &format!("{prefix}.prune_bad_cz_min_log_eps_nuc"),
        *prune_bad_cz_min_log_eps_nuc,
    );
    rec.f64(
        &format!("{prefix}.sig_min_factor_for_high_tcenter"),
        *sig_min_factor_for_high_tcenter,
    );
    rec.f64(
        &format!("{prefix}.tcenter_min_for_sig_min_factor_full_on"),
        *tcenter_min_for_sig_min_factor_full_on,
    );
    rec.f64(
        &format!("{prefix}.tcenter_max_for_sig_min_factor_full_off"),
        *tcenter_max_for_sig_min_factor_full_off,
    );
    rec.f64(
        &format!("{prefix}.max_delta_m_to_bdy_for_sig_min_factor"),
        *max_delta_m_to_bdy_for_sig_min_factor,
    );
    rec.f64(
        &format!("{prefix}.delta_m_upper_for_sig_min_factor"),
        *delta_m_upper_for_sig_min_factor,
    );
    rec.f64(
        &format!("{prefix}.delta_m_lower_for_sig_min_factor"),
        *delta_m_lower_for_sig_min_factor,
    );
    rec.bool(
        &format!("{prefix}.use_t_tau_gradr_factor"),
        *use_t_tau_gradr_factor,
    );
    rec.bool(
        &format!("{prefix}.alt_scale_height_flag"),
        *alt_scale_height_flag,
    );
    rec.bool(
        &format!("{prefix}.mlt_use_rotation_correction"),
        *mlt_use_rotation_correction,
    );
    rec.f64(
        &format!("{prefix}.remove_small_d_limit"),
        *remove_small_d_limit,
    );
    rec.bool(
        &format!("{prefix}.mlt_make_surface_no_mixing"),
        *mlt_make_surface_no_mixing,
    );
    rec.f64(&format!("{prefix}.max_logt_for_mlt"), *max_logt_for_mlt);
    rec.bool(&format!("{prefix}.no_mlt_below_shock"), *no_mlt_below_shock);
    rec.f64(
        &format!("{prefix}.max_v_for_convection"),
        *max_v_for_convection,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_convection_with_hydro_on"),
        *max_q_for_convection_with_hydro_on,
    );
    rec.f64(
        &format!("{prefix}.max_v_div_cs_for_convection"),
        *max_v_div_cs_for_convection,
    );
    rec.f64(
        &format!("{prefix}.max_abs_du_div_cs_for_convection"),
        *max_abs_du_div_cs_for_convection,
    );
    rec.f64(&format!("{prefix}.mlt_gradt_fraction"), *mlt_gradt_fraction);
    rec.bool(
        &format!("{prefix}.use_superad_reduction"),
        *use_superad_reduction,
    );
    rec.f64(
        &format!("{prefix}.superad_reduction_gamma_limit"),
        *superad_reduction_gamma_limit,
    );
    rec.f64(
        &format!("{prefix}.superad_reduction_gamma_limit_scale"),
        *superad_reduction_gamma_limit_scale,
    );
    rec.f64(
        &format!("{prefix}.superad_reduction_gamma_inv_scale"),
        *superad_reduction_gamma_inv_scale,
    );
    rec.f64(
        &format!("{prefix}.superad_reduction_diff_grads_limit"),
        *superad_reduction_diff_grads_limit,
    );
    rec.f64(
        &format!("{prefix}.superad_reduction_limit"),
        *superad_reduction_limit,
    );
    rec.bool(
        &format!("{prefix}.okay_to_reduce_gradt_excess"),
        *okay_to_reduce_gradt_excess,
    );
    rec.f64(&format!("{prefix}.gradt_excess_f1"), *gradt_excess_f1);
    rec.f64(&format!("{prefix}.gradt_excess_f2"), *gradt_excess_f2);
    rec.f64(
        &format!("{prefix}.gradt_excess_age_fraction"),
        *gradt_excess_age_fraction,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_max_change"),
        *gradt_excess_max_change,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_lambda1"),
        *gradt_excess_lambda1,
    );
    rec.f64(&format!("{prefix}.gradt_excess_beta1"), *gradt_excess_beta1);
    rec.f64(
        &format!("{prefix}.gradt_excess_lambda2"),
        *gradt_excess_lambda2,
    );
    rec.f64(&format!("{prefix}.gradt_excess_beta2"), *gradt_excess_beta2);
    rec.f64(
        &format!("{prefix}.gradt_excess_dlambda"),
        *gradt_excess_dlambda,
    );
    rec.f64(&format!("{prefix}.gradt_excess_dbeta"), *gradt_excess_dbeta);
    rec.f64(
        &format!("{prefix}.gradt_excess_max_center_h1"),
        *gradt_excess_max_center_h1,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_min_center_he4"),
        *gradt_excess_min_center_he4,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_max_logt"),
        *gradt_excess_max_logt,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_min_log_tau_full_on"),
        *gradt_excess_min_log_tau_full_on,
    );
    rec.f64(
        &format!("{prefix}.gradt_excess_max_log_tau_full_off"),
        *gradt_excess_max_log_tau_full_off,
    );
    rec.usize(
        &format!("{prefix}.tdc_num_innermost_cells_forced_nonturbulent"),
        *tdc_num_innermost_cells_forced_nonturbulent,
    );
    rec.usize(
        &format!("{prefix}.tdc_num_outermost_cells_forced_nonturbulent"),
        *tdc_num_outermost_cells_forced_nonturbulent,
    );
    rec.bool(
        &format!("{prefix}.conv_premix_dump_snapshots"),
        *conv_premix_dump_snapshots,
    );
    rec.f64(
        &format!("{prefix}.mass_change_full_on_dt"),
        *mass_change_full_on_dt,
    );
    rec.f64(
        &format!("{prefix}.mass_change_full_off_dt"),
        *mass_change_full_off_dt,
    );
    rec.f64(
        &format!("{prefix}.max_t_center_for_any_mass_loss"),
        *max_t_center_for_any_mass_loss,
    );
    rec.f64(
        &format!("{prefix}.max_t_center_for_full_mass_loss"),
        *max_t_center_for_full_mass_loss,
    );
    rec.f64(
        &format!("{prefix}.wind_h_envelope_limit"),
        *wind_h_envelope_limit,
    );
    rec.f64(
        &format!("{prefix}.wind_h_he_envelope_limit"),
        *wind_h_he_envelope_limit,
    );
    rec.f64(
        &format!("{prefix}.wind_he_layer_limit"),
        *wind_he_layer_limit,
    );
    rec.f64(&format!("{prefix}.rlo_scaling_factor"), *rlo_scaling_factor);
    rec.f64(&format!("{prefix}.rlo_wind_min_l"), *rlo_wind_min_l);
    rec.f64(&format!("{prefix}.rlo_wind_max_teff"), *rlo_wind_max_teff);
    rec.f64(
        &format!("{prefix}.rlo_wind_roche_lobe_radius"),
        *rlo_wind_roche_lobe_radius,
    );
    rec.f64(&format!("{prefix}.rlo_wind_base_mdot"), *rlo_wind_base_mdot);
    rec.f64(
        &format!("{prefix}.rlo_wind_scale_height"),
        *rlo_wind_scale_height,
    );
    rec.f64(
        &format!("{prefix}.roche_lobe_xfer_full_on"),
        *roche_lobe_xfer_full_on,
    );
    rec.f64(
        &format!("{prefix}.roche_lobe_xfer_full_off"),
        *roche_lobe_xfer_full_off,
    );
    rec.usize(
        &format!("{prefix}.num_accretion_species"),
        *num_accretion_species,
    );
    rec.f64(&format!("{prefix}.accretion_h2"), *accretion_h2);
    rec.f64(&format!("{prefix}.accretion_he3"), *accretion_he3);
    rec.i64(
        &format!("{prefix}.accretion_zfracs"),
        i64::from(*accretion_zfracs),
    );
    rec.bool(
        &format!("{prefix}.accretion_dump_missing_metals_into_heaviest"),
        *accretion_dump_missing_metals_into_heaviest,
    );
    rec.f64(&format!("{prefix}.z_fraction_li"), *z_fraction_li);
    rec.f64(&format!("{prefix}.z_fraction_be"), *z_fraction_be);
    rec.f64(&format!("{prefix}.z_fraction_b"), *z_fraction_b);
    rec.f64(&format!("{prefix}.z_fraction_c"), *z_fraction_c);
    rec.f64(&format!("{prefix}.z_fraction_n"), *z_fraction_n);
    rec.f64(&format!("{prefix}.z_fraction_o"), *z_fraction_o);
    rec.f64(&format!("{prefix}.z_fraction_f"), *z_fraction_f);
    rec.f64(&format!("{prefix}.z_fraction_ne"), *z_fraction_ne);
    rec.f64(&format!("{prefix}.z_fraction_na"), *z_fraction_na);
    rec.f64(&format!("{prefix}.z_fraction_mg"), *z_fraction_mg);
    rec.f64(&format!("{prefix}.z_fraction_al"), *z_fraction_al);
    rec.f64(&format!("{prefix}.z_fraction_si"), *z_fraction_si);
    rec.f64(&format!("{prefix}.z_fraction_p"), *z_fraction_p);
    rec.f64(&format!("{prefix}.z_fraction_s"), *z_fraction_s);
    rec.f64(&format!("{prefix}.z_fraction_cl"), *z_fraction_cl);
    rec.f64(&format!("{prefix}.z_fraction_ar"), *z_fraction_ar);
    rec.f64(&format!("{prefix}.z_fraction_k"), *z_fraction_k);
    rec.f64(&format!("{prefix}.z_fraction_ca"), *z_fraction_ca);
    rec.f64(&format!("{prefix}.z_fraction_sc"), *z_fraction_sc);
    rec.f64(&format!("{prefix}.z_fraction_ti"), *z_fraction_ti);
    rec.f64(&format!("{prefix}.z_fraction_v"), *z_fraction_v);
    rec.f64(&format!("{prefix}.z_fraction_cr"), *z_fraction_cr);
    rec.f64(&format!("{prefix}.z_fraction_mn"), *z_fraction_mn);
    rec.f64(&format!("{prefix}.z_fraction_fe"), *z_fraction_fe);
    rec.f64(&format!("{prefix}.z_fraction_co"), *z_fraction_co);
    rec.f64(&format!("{prefix}.z_fraction_ni"), *z_fraction_ni);
    rec.f64(&format!("{prefix}.z_fraction_cu"), *z_fraction_cu);
    rec.f64(&format!("{prefix}.z_fraction_zn"), *z_fraction_zn);
    rec.f64(
        &format!("{prefix}.smooth_outer_xa_big"),
        *smooth_outer_xa_big,
    );
    rec.f64(
        &format!("{prefix}.smooth_outer_xa_small"),
        *smooth_outer_xa_small,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_op_mono_controls(
    val: &OpMonoControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let OpMonoControls {
        op_mono_data_path,
        op_mono_data_cache_filename,
        op_mono_method,
        emesh_data_for_op_mono_path,
        high_logt_op_mono_full_off,
        high_logt_op_mono_full_on,
        low_logt_op_mono_full_off,
        low_logt_op_mono_full_on,
        op_mono_min_x_to_include,
        use_op_mono_alt_get_kap,
    } = val;
    rec.str(&format!("{prefix}.op_mono_data_path"), op_mono_data_path);
    rec.str(
        &format!("{prefix}.op_mono_data_cache_filename"),
        op_mono_data_cache_filename,
    );
    rec.str(&format!("{prefix}.op_mono_method"), op_mono_method);
    rec.str(
        &format!("{prefix}.emesh_data_for_op_mono_path"),
        emesh_data_for_op_mono_path,
    );
    rec.f64(
        &format!("{prefix}.high_logt_op_mono_full_off"),
        *high_logt_op_mono_full_off,
    );
    rec.f64(
        &format!("{prefix}.high_logt_op_mono_full_on"),
        *high_logt_op_mono_full_on,
    );
    rec.f64(
        &format!("{prefix}.low_logt_op_mono_full_off"),
        *low_logt_op_mono_full_off,
    );
    rec.f64(
        &format!("{prefix}.low_logt_op_mono_full_on"),
        *low_logt_op_mono_full_on,
    );
    rec.f64(
        &format!("{prefix}.op_mono_min_x_to_include"),
        *op_mono_min_x_to_include,
    );
    rec.bool(
        &format!("{prefix}.use_op_mono_alt_get_kap"),
        *use_op_mono_alt_get_kap,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_output_controls(
    val: &OutputControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let OutputControls {
        terminal_interval,
        photo_directory,
        photo_interval,
        photo_digits,
        log_directory,
        do_history_file,
        history_interval,
        star_history_name,
        num_trace_history_values,
        trace_history_value_name,
        write_header_frequency,
        extra_terminal_output_file,
        terminal_show_age_units,
        terminal_show_timestep_units,
        terminal_show_log_dt,
        terminal_show_log_age,
        need_to_set_history_names_etc,
        star_history_header_name,
        write_profiles_flag,
        profile_interval,
        priority_profile_interval,
        profiles_index_name,
        profile_data_prefix,
        profile_data_suffix,
        profile_data_header_suffix,
        write_model_with_profile,
        write_controls_info_with_profile,
        keep_surface_point_for_pulse_data,
        model_data_prefix,
        model_data_suffix,
        controls_data_prefix,
        controls_data_suffix,
        max_num_profile_zones,
        max_num_profile_models,
        profile_model,
        profile_header_include_sys_details,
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
        get_delta_nu_from_scaled_solar,
        delta_pg_traditional,
        delta_pg_mode_freq,
        max_conv_vel_div_csound_maxq,
        report_max_infall_inside_fe_core,
        gamma1_limit_max_q,
        gamma1_limit_max_v_div_vesc,
        max_x_for_conv_timescale,
        min_x_for_conv_timescale,
        max_q_for_conv_timescale,
        min_q_for_conv_timescale,
        min_k_for_dt_div_min_dr_div_cs_limit,
        min_q_for_dt_div_min_dr_div_cs_limit,
        max_q_for_dt_div_min_dr_div_cs_limit,
        min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit,
        min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit,
        warn_when_large_rel_run_e_err,
        warn_when_large_virial_thm_rel_err,
        report_ierr,
        report_dt_hard_limit_retries,
        report_min_dr_div_cs,
        warn_rates_for_high_temp,
        max_safe_logt_for_rates,
    } = val;
    rec.isize(&format!("{prefix}.terminal_interval"), *terminal_interval);
    rec.str(&format!("{prefix}.photo_directory"), photo_directory);
    rec.isize(&format!("{prefix}.photo_interval"), *photo_interval);
    rec.usize(&format!("{prefix}.photo_digits"), *photo_digits);
    rec.str(&format!("{prefix}.log_directory"), log_directory);
    rec.bool(&format!("{prefix}.do_history_file"), *do_history_file);
    rec.usize(&format!("{prefix}.history_interval"), *history_interval);
    rec.str(&format!("{prefix}.star_history_name"), star_history_name);
    rec.isize(
        &format!("{prefix}.num_trace_history_values"),
        *num_trace_history_values,
    );
    rec.slice_str(
        &format!("{prefix}.trace_history_value_name"),
        trace_history_value_name,
    );
    rec.i64(
        &format!("{prefix}.write_header_frequency"),
        *write_header_frequency,
    );
    rec.str(
        &format!("{prefix}.extra_terminal_output_file"),
        extra_terminal_output_file,
    );
    rec.str(
        &format!("{prefix}.terminal_show_age_units"),
        terminal_show_age_units,
    );
    rec.str(
        &format!("{prefix}.terminal_show_timestep_units"),
        terminal_show_timestep_units,
    );
    rec.bool(
        &format!("{prefix}.terminal_show_log_dt"),
        *terminal_show_log_dt,
    );
    rec.bool(
        &format!("{prefix}.terminal_show_log_age"),
        *terminal_show_log_age,
    );
    rec.bool(
        &format!("{prefix}.need_to_set_history_names_etc"),
        *need_to_set_history_names_etc,
    );
    rec.str(
        &format!("{prefix}.star_history_header_name"),
        star_history_header_name,
    );
    rec.bool(
        &format!("{prefix}.write_profiles_flag"),
        *write_profiles_flag,
    );
    rec.usize(&format!("{prefix}.profile_interval"), *profile_interval);
    rec.isize(
        &format!("{prefix}.priority_profile_interval"),
        *priority_profile_interval,
    );
    rec.str(
        &format!("{prefix}.profiles_index_name"),
        profiles_index_name,
    );
    rec.str(
        &format!("{prefix}.profile_data_prefix"),
        profile_data_prefix,
    );
    rec.str(
        &format!("{prefix}.profile_data_suffix"),
        profile_data_suffix,
    );
    rec.str(
        &format!("{prefix}.profile_data_header_suffix"),
        profile_data_header_suffix,
    );
    rec.bool(
        &format!("{prefix}.write_model_with_profile"),
        *write_model_with_profile,
    );
    rec.bool(
        &format!("{prefix}.write_controls_info_with_profile"),
        *write_controls_info_with_profile,
    );
    rec.bool(
        &format!("{prefix}.keep_surface_point_for_pulse_data"),
        *keep_surface_point_for_pulse_data,
    );
    rec.str(&format!("{prefix}.model_data_prefix"), model_data_prefix);
    rec.str(&format!("{prefix}.model_data_suffix"), model_data_suffix);
    rec.str(
        &format!("{prefix}.controls_data_prefix"),
        controls_data_prefix,
    );
    rec.str(
        &format!("{prefix}.controls_data_suffix"),
        controls_data_suffix,
    );
    rec.isize(
        &format!("{prefix}.max_num_profile_zones"),
        *max_num_profile_zones,
    );
    rec.isize(
        &format!("{prefix}.max_num_profile_models"),
        *max_num_profile_models,
    );
    rec.isize(&format!("{prefix}.profile_model"), *profile_model);
    rec.bool(
        &format!("{prefix}.profile_header_include_sys_details"),
        *profile_header_include_sys_details,
    );
    rec.f64(
        &format!("{prefix}.mixing_d_limit_for_log"),
        *mixing_d_limit_for_log,
    );
    rec.f64(&format!("{prefix}.burn_min1"), *burn_min1);
    rec.f64(&format!("{prefix}.burn_min2"), *burn_min2);
    rec.f64(
        &format!("{prefix}.center_avg_value_dq"),
        *center_avg_value_dq,
    );
    rec.f64(
        &format!("{prefix}.surface_avg_abundance_dq"),
        *surface_avg_abundance_dq,
    );
    rec.f64(&format!("{prefix}.surf_avg_tau_min"), *surf_avg_tau_min);
    rec.f64(&format!("{prefix}.surf_avg_tau"), *surf_avg_tau);
    rec.f64(&format!("{prefix}.nu_max_sun"), *nu_max_sun);
    rec.f64(&format!("{prefix}.delta_nu_sun"), *delta_nu_sun);
    rec.f64(&format!("{prefix}.astero_teff_sun"), *astero_teff_sun);
    rec.bool(
        &format!("{prefix}.get_delta_nu_from_scaled_solar"),
        *get_delta_nu_from_scaled_solar,
    );
    rec.bool(
        &format!("{prefix}.delta_pg_traditional"),
        *delta_pg_traditional,
    );
    rec.f64(&format!("{prefix}.delta_pg_mode_freq"), *delta_pg_mode_freq);
    rec.f64(
        &format!("{prefix}.max_conv_vel_div_csound_maxq"),
        *max_conv_vel_div_csound_maxq,
    );
    rec.bool(
        &format!("{prefix}.report_max_infall_inside_fe_core"),
        *report_max_infall_inside_fe_core,
    );
    rec.f64(&format!("{prefix}.gamma1_limit_max_q"), *gamma1_limit_max_q);
    rec.f64(
        &format!("{prefix}.gamma1_limit_max_v_div_vesc"),
        *gamma1_limit_max_v_div_vesc,
    );
    rec.f64(
        &format!("{prefix}.max_x_for_conv_timescale"),
        *max_x_for_conv_timescale,
    );
    rec.f64(
        &format!("{prefix}.min_x_for_conv_timescale"),
        *min_x_for_conv_timescale,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_conv_timescale"),
        *max_q_for_conv_timescale,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_conv_timescale"),
        *min_q_for_conv_timescale,
    );
    rec.usize(
        &format!("{prefix}.min_k_for_dt_div_min_dr_div_cs_limit"),
        *min_k_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_dt_div_min_dr_div_cs_limit"),
        *min_q_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_dt_div_min_dr_div_cs_limit"),
        *max_q_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit"),
        *min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit"),
        *min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.warn_when_large_rel_run_e_err"),
        *warn_when_large_rel_run_e_err,
    );
    rec.f64(
        &format!("{prefix}.warn_when_large_virial_thm_rel_err"),
        *warn_when_large_virial_thm_rel_err,
    );
    rec.bool(&format!("{prefix}.report_ierr"), *report_ierr);
    rec.bool(
        &format!("{prefix}.report_dt_hard_limit_retries"),
        *report_dt_hard_limit_retries,
    );
    rec.bool(
        &format!("{prefix}.report_min_dr_div_cs"),
        *report_min_dr_div_cs,
    );
    rec.bool(
        &format!("{prefix}.warn_rates_for_high_temp"),
        *warn_rates_for_high_temp,
    );
    rec.f64(
        &format!("{prefix}.max_safe_logt_for_rates"),
        *max_safe_logt_for_rates,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_timestep_stop_controls(
    val: &TimestepStopControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let TimestepStopControls {
        he_core_boundary_h1_fraction,
        co_core_boundary_he4_fraction,
        one_core_boundary_he4_c12_fraction,
        fe_core_boundary_si28_fraction,
        neutron_rich_core_boundary_ye_max,
        min_boundary_fraction,
        eta_center_limit,
        fe_core_infall_mass,
        check_mass_sum_for_infall,
        non_fe_core_infall_limit,
        non_fe_core_infall_mass,
        power_h_burn_upper_limit,
        power_h_burn_lower_limit,
        power_he_burn_lower_limit,
        power_z_burn_upper_limit,
        power_z_burn_lower_limit,
        time_delta_coeff,
        max_timestep,
        max_timestep_hi_t_limit,
        hi_t_max_years_for_timestep,
        min_timestep_factor,
        max_timestep_factor,
        max_timestep_factor_at_high_t,
        min_logt_for_max_timestep_factor_at_high_t,
        force_timestep,
        force_timestep_years,
        force_timestep_min,
        force_timestep_min_years,
        force_timestep_min_factor,
        timestep_factor_for_retries,
        retry_hold,
        neg_mass_fraction_hold,
        retry_limit,
        redo_limit,
        timestep_dt_factor,
        use_dt_low_pass_controller,
        min_allowed_varcontrol_target,
        varcontrol_dt_limit_ratio_hard_max,
        never_skip_hard_limits,
        relax_hard_limits_after_retry,
        solver_iters_timestep_limit,
        gold_solver_iters_timestep_limit,
        gold2_solver_iters_timestep_limit,
        burn_steps_limit,
        diffusion_steps_limit,
        diffusion_steps_hard_limit,
        diffusion_iters_limit,
        diffusion_iters_hard_limit,
        dx_mix_dist_limit,
        dx_limit_species,
        dx_limit_min_x,
        dx_limit,
        dx_hard_limit,
        dx_decreases_only,
        dx_div_x_limit_min_x,
        dx_div_x_limit,
        dx_div_x_hard_limit,
        dx_div_x_at_high_t_limit,
        dx_div_x_at_high_t_hard_limit,
        dx_div_x_at_high_t_limit_lgt_min,
        dx_nuc_drop_min_x_limit,
        dx_nuc_drop_max_a_limit,
        dx_nuc_drop_limit_at_high_t,
        dx_nuc_drop_limit,
        dx_nuc_drop_hard_limit,
        dx_nuc_drop_min_yrs_for_dt,
        dl_div_l_limit,
        dl_div_l_hard_limit,
        dl_div_l_limit_min_l,
        delta_lgp_limit,
        delta_lgp_hard_limit,
        delta_lgp_limit_min_lgp,
        delta_lgrho_limit,
        delta_lgrho_hard_limit,
        delta_lgrho_limit_min_lgrho,
        delta_lgt_limit,
        delta_lgt_hard_limit,
        delta_lgt_limit_min_lgt,
        delta_lge_limit,
        delta_lge_hard_limit,
        delta_lge_limit_min_lge,
        delta_lgr_limit,
        delta_lgr_hard_limit,
        delta_lgr_limit_min_lgr,
        delta_lgl_h_limit,
        delta_lgl_h_hard_limit,
        lgl_h_burn_min,
        lgl_h_drop_factor,
        delta_lgl_he_limit,
        delta_lgl_he_hard_limit,
        lgl_he_burn_min,
        lgl_he_drop_factor,
        delta_lgl_z_limit,
        delta_lgl_z_hard_limit,
        lgl_z_burn_min,
        lgl_z_drop_factor,
        delta_lgl_nuc_limit,
        delta_lgl_nuc_hard_limit,
        lgl_nuc_burn_min,
        lgl_nuc_drop_factor,
        delta_lgl_power_photo_limit,
        delta_lgl_power_photo_hard_limit,
        min_lgt_for_lgl_power_photo_limit,
        lgl_power_photo_burn_min,
        lgl_power_photo_drop_factor,
        delta_lgteff_limit,
        delta_lgteff_hard_limit,
        delta_lgl_limit_l_min,
        delta_lgl_limit,
        delta_lgl_hard_limit,
        delta_lgt_cntr_limit,
        delta_lgt_cntr_hard_limit,
        delta_lgrho_cntr_limit,
        delta_lgrho_cntr_hard_limit,
        delta_lgp_cntr_limit,
        delta_lgp_cntr_hard_limit,
        delta_lgt_max_limit,
        delta_lgt_max_hard_limit,
        delta_lg_xh_cntr_min,
        delta_lg_xh_cntr_max,
        delta_lg_xh_cntr_limit,
        delta_lg_xh_cntr_hard_limit,
        delta_lg_xh_drop_only,
        delta_lg_xhe_cntr_min,
        delta_lg_xhe_cntr_max,
        delta_lg_xhe_cntr_limit,
        delta_lg_xhe_cntr_hard_limit,
        delta_lg_xhe_drop_only,
        delta_lg_xc_cntr_min,
        delta_lg_xc_cntr_max,
        delta_lg_xc_cntr_limit,
        delta_lg_xc_cntr_hard_limit,
        delta_lg_xc_drop_only,
        delta_hr_ds_l,
        delta_hr_ds_teff,
        delta_hr_limit,
        delta_hr_hard_limit,
        delta_lg_star_mass_limit,
        delta_lg_star_mass_hard_limit,
        limit_for_rel_error_in_energy_conservation,
        hard_limit_for_rel_error_in_energy_conservation,
        dt_div_min_dr_div_cs_limit,
        dt_div_min_dr_div_cs_hard_limit,
        dt_div_dt_cell_collapse_limit,
        dt_div_dt_cell_collapse_hard_limit,
        check_remnant_only_for_dt_div_min_dr_div_cs_limit,
        delta_ye_hight_limit,
        delta_ye_hight_hard_limit,
        mint_for_hight_ye_limit,
        delta_log_eps_nuc_limit,
        delta_log_eps_nuc_hard_limit,
        delta_lgl_nuc_cat_limit,
        delta_lgl_nuc_cat_hard_limit,
        lgl_nuc_cat_burn_min,
        lgl_nuc_mix_dist_limit,
        lgl_h_burn_relative_limit,
        lgl_he_burn_relative_limit,
        lgl_z_burn_relative_limit,
        delta_lgl_nuc_at_high_t_limit,
        delta_lgl_nuc_at_high_t_hard_limit,
        delta_lgl_nuc_at_high_t_limit_lgt_min,
        max_lgt_for_lgl_nuc_limit,
        delta_lgt_max_limit_lgt_min,
        delta_lgt_max_at_high_t_limit,
        delta_lgt_max_at_high_t_hard_limit,
        delta_lgt_max_at_high_t_limit_lgt_min,
        delta_lgt_max_limit_only_after_near_zams,
        delta_lgt_cntr_limit_only_after_near_zams,
        delta_dx_div_x_cntr_min,
        delta_dx_div_x_cntr_max,
        delta_dx_div_x_cntr_limit,
        delta_dx_div_x_cntr_hard_limit,
        delta_dx_div_x_drop_only,
        delta_lg_xne_cntr_min,
        delta_lg_xne_cntr_max,
        delta_lg_xne_cntr_limit,
        delta_lg_xne_cntr_hard_limit,
        delta_lg_xne_drop_only,
        delta_lg_xo_cntr_min,
        delta_lg_xo_cntr_max,
        delta_lg_xo_cntr_limit,
        delta_lg_xo_cntr_hard_limit,
        delta_lg_xo_drop_only,
        delta_lg_xsi_cntr_min,
        delta_lg_xsi_cntr_max,
        delta_lg_xsi_cntr_limit,
        delta_lg_xsi_cntr_hard_limit,
        delta_lg_xsi_drop_only,
        delta_xh_cntr_limit,
        delta_xh_cntr_hard_limit,
        delta_xh_drop_only,
        delta_xhe_cntr_limit,
        delta_xhe_cntr_hard_limit,
        delta_xhe_drop_only,
        delta_xc_cntr_limit,
        delta_xc_cntr_hard_limit,
        delta_xc_drop_only,
        delta_xne_cntr_limit,
        delta_xne_cntr_hard_limit,
        delta_xne_drop_only,
        delta_xo_cntr_limit,
        delta_xo_cntr_hard_limit,
        delta_xo_drop_only,
        delta_xsi_cntr_limit,
        delta_xsi_cntr_hard_limit,
        delta_xsi_drop_only,
        adjust_j_q_limit,
        adjust_j_q_hard_limit,
        use_other_timestep_limit,
        when_to_stop_rtol,
        when_to_stop_atol,
        max_age_in_days,
        num_adjusted_dt_steps_before_max_age,
        dt_years_for_steps_before_max_age,
        reduction_factor_for_max_timestep,
        max_abs_rel_run_e_err,
        retry_for_v_above_clight,
        omega_div_omega_crit_limit,
        peak_burn_vconv_div_cs_limit,
        max_entropy_upper_limit,
        max_entropy_lower_limit,
        center_entropy_upper_limit,
        center_entropy_lower_limit,
        log_max_temp_lower_limit,
        hb_limit,
        ejecta_mass_max_limit,
        xmstar_min_limit,
        xmstar_max_limit,
        envelope_fraction_left_limit,
        fe_core_mass_limit,
        neutron_rich_core_mass_limit,
        abs_diff_lg_lh_lg_ls_limit,
        delta_nu_lower_limit,
        delta_nu_upper_limit,
        delta_pg_lower_limit,
        delta_pg_upper_limit,
        photosphere_m_lower_limit,
        photosphere_m_upper_limit,
        photosphere_r_lower_limit,
        photosphere_r_upper_limit,
        photosphere_m_sub_m_center_limit,
        log_tsurf_lower_limit,
        log_tsurf_upper_limit,
        log_psurf_lower_limit,
        log_dsurf_lower_limit,
        log_dsurf_upper_limit,
        log_rsurf_lower_limit,
        center_ye_lower_limit,
        non_fe_core_rebound_limit,
        v_div_csound_surf_limit,
        v_div_csound_max_limit,
        gamma1_limit,
        pgas_div_p_limit,
        pgas_div_p_limit_max_q,
        lnuc_div_l_lower_limit,
        lnuc_div_l_upper_limit,
        v_surf_div_v_kh_lower_limit,
        v_surf_kms_limit,
        stop_when_reach_this_cumulative_extra_heating,
        shock_mass_upper_limit,
        xa_surface_lower_limit_species,
        xa_surface_lower_limit,
        xa_surface_upper_limit_species,
        xa_surface_upper_limit,
        xa_average_lower_limit_species,
        xa_average_lower_limit,
        xa_average_upper_limit_species,
        xa_average_upper_limit,
        stop_at_phase_prems,
        stop_at_phase_zams,
        stop_at_phase_iams,
        stop_at_phase_tams,
        stop_at_phase_he_burn,
        stop_at_phase_zacheb,
        stop_at_phase_tacheb,
        stop_at_phase_si_burn,
        stop_at_phase_wdcs,
    } = val;
    rec.f64(
        &format!("{prefix}.he_core_boundary_h1_fraction"),
        *he_core_boundary_h1_fraction,
    );
    rec.f64(
        &format!("{prefix}.co_core_boundary_he4_fraction"),
        *co_core_boundary_he4_fraction,
    );
    rec.f64(
        &format!("{prefix}.one_core_boundary_he4_c12_fraction"),
        *one_core_boundary_he4_c12_fraction,
    );
    rec.f64(
        &format!("{prefix}.fe_core_boundary_si28_fraction"),
        *fe_core_boundary_si28_fraction,
    );
    rec.f64(
        &format!("{prefix}.neutron_rich_core_boundary_ye_max"),
        *neutron_rich_core_boundary_ye_max,
    );
    rec.f64(
        &format!("{prefix}.min_boundary_fraction"),
        *min_boundary_fraction,
    );
    rec.opt_f64(&format!("{prefix}.eta_center_limit"), *eta_center_limit);
    rec.f64(
        &format!("{prefix}.fe_core_infall_mass"),
        *fe_core_infall_mass,
    );
    rec.bool(
        &format!("{prefix}.check_mass_sum_for_infall"),
        *check_mass_sum_for_infall,
    );
    rec.opt_f64(
        &format!("{prefix}.non_fe_core_infall_limit"),
        *non_fe_core_infall_limit,
    );
    rec.f64(
        &format!("{prefix}.non_fe_core_infall_mass"),
        *non_fe_core_infall_mass,
    );
    rec.opt_f64(
        &format!("{prefix}.power_h_burn_upper_limit"),
        *power_h_burn_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_h_burn_lower_limit"),
        *power_h_burn_lower_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_he_burn_lower_limit"),
        *power_he_burn_lower_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_z_burn_upper_limit"),
        *power_z_burn_upper_limit,
    );
    rec.opt_f64(
        &format!("{prefix}.power_z_burn_lower_limit"),
        *power_z_burn_lower_limit,
    );
    rec.f64(&format!("{prefix}.time_delta_coeff"), *time_delta_coeff);
    rec.f64(&format!("{prefix}.max_timestep"), *max_timestep);
    rec.f64(
        &format!("{prefix}.max_timestep_hi_t_limit"),
        *max_timestep_hi_t_limit,
    );
    rec.f64(
        &format!("{prefix}.hi_t_max_years_for_timestep"),
        *hi_t_max_years_for_timestep,
    );
    rec.f64(
        &format!("{prefix}.min_timestep_factor"),
        *min_timestep_factor,
    );
    rec.f64(
        &format!("{prefix}.max_timestep_factor"),
        *max_timestep_factor,
    );
    rec.f64(
        &format!("{prefix}.max_timestep_factor_at_high_t"),
        *max_timestep_factor_at_high_t,
    );
    rec.f64(
        &format!("{prefix}.min_logt_for_max_timestep_factor_at_high_t"),
        *min_logt_for_max_timestep_factor_at_high_t,
    );
    rec.f64(&format!("{prefix}.force_timestep"), *force_timestep);
    rec.f64(
        &format!("{prefix}.force_timestep_years"),
        *force_timestep_years,
    );
    rec.f64(&format!("{prefix}.force_timestep_min"), *force_timestep_min);
    rec.f64(
        &format!("{prefix}.force_timestep_min_years"),
        *force_timestep_min_years,
    );
    rec.f64(
        &format!("{prefix}.force_timestep_min_factor"),
        *force_timestep_min_factor,
    );
    rec.f64(
        &format!("{prefix}.timestep_factor_for_retries"),
        *timestep_factor_for_retries,
    );
    rec.usize(&format!("{prefix}.retry_hold"), *retry_hold);
    rec.usize(
        &format!("{prefix}.neg_mass_fraction_hold"),
        *neg_mass_fraction_hold,
    );
    rec.usize(&format!("{prefix}.retry_limit"), *retry_limit);
    rec.usize(&format!("{prefix}.redo_limit"), *redo_limit);
    rec.f64(&format!("{prefix}.timestep_dt_factor"), *timestep_dt_factor);
    rec.bool(
        &format!("{prefix}.use_dt_low_pass_controller"),
        *use_dt_low_pass_controller,
    );
    rec.f64(
        &format!("{prefix}.min_allowed_varcontrol_target"),
        *min_allowed_varcontrol_target,
    );
    rec.f64(
        &format!("{prefix}.varcontrol_dt_limit_ratio_hard_max"),
        *varcontrol_dt_limit_ratio_hard_max,
    );
    rec.bool(
        &format!("{prefix}.never_skip_hard_limits"),
        *never_skip_hard_limits,
    );
    rec.bool(
        &format!("{prefix}.relax_hard_limits_after_retry"),
        *relax_hard_limits_after_retry,
    );
    rec.isize(
        &format!("{prefix}.solver_iters_timestep_limit"),
        *solver_iters_timestep_limit,
    );
    rec.isize(
        &format!("{prefix}.gold_solver_iters_timestep_limit"),
        *gold_solver_iters_timestep_limit,
    );
    rec.isize(
        &format!("{prefix}.gold2_solver_iters_timestep_limit"),
        *gold2_solver_iters_timestep_limit,
    );
    rec.isize(&format!("{prefix}.burn_steps_limit"), *burn_steps_limit);
    rec.isize(
        &format!("{prefix}.diffusion_steps_limit"),
        *diffusion_steps_limit,
    );
    rec.isize(
        &format!("{prefix}.diffusion_steps_hard_limit"),
        *diffusion_steps_hard_limit,
    );
    rec.isize(
        &format!("{prefix}.diffusion_iters_limit"),
        *diffusion_iters_limit,
    );
    rec.isize(
        &format!("{prefix}.diffusion_iters_hard_limit"),
        *diffusion_iters_hard_limit,
    );
    rec.f64(&format!("{prefix}.dx_mix_dist_limit"), *dx_mix_dist_limit);
    rec.slice_str(&format!("{prefix}.dx_limit_species"), dx_limit_species);
    rec.slice_f64(&format!("{prefix}.dx_limit_min_x"), dx_limit_min_x);
    rec.slice_f64(&format!("{prefix}.dx_limit"), dx_limit);
    rec.slice_f64(&format!("{prefix}.dx_hard_limit"), dx_hard_limit);
    rec.slice_bool(&format!("{prefix}.dx_decreases_only"), dx_decreases_only);
    rec.slice_f64(
        &format!("{prefix}.dx_div_x_limit_min_x"),
        dx_div_x_limit_min_x,
    );
    rec.slice_f64(&format!("{prefix}.dx_div_x_limit"), dx_div_x_limit);
    rec.slice_f64(
        &format!("{prefix}.dx_div_x_hard_limit"),
        dx_div_x_hard_limit,
    );
    rec.slice_f64(
        &format!("{prefix}.dx_div_x_at_high_t_limit"),
        dx_div_x_at_high_t_limit,
    );
    rec.slice_f64(
        &format!("{prefix}.dx_div_x_at_high_t_hard_limit"),
        dx_div_x_at_high_t_hard_limit,
    );
    rec.slice_f64(
        &format!("{prefix}.dx_div_x_at_high_t_limit_lgt_min"),
        dx_div_x_at_high_t_limit_lgt_min,
    );
    rec.f64(
        &format!("{prefix}.dx_nuc_drop_min_x_limit"),
        *dx_nuc_drop_min_x_limit,
    );
    rec.f64(
        &format!("{prefix}.dx_nuc_drop_max_a_limit"),
        *dx_nuc_drop_max_a_limit,
    );
    rec.f64(
        &format!("{prefix}.dx_nuc_drop_limit_at_high_t"),
        *dx_nuc_drop_limit_at_high_t,
    );
    rec.f64(&format!("{prefix}.dx_nuc_drop_limit"), *dx_nuc_drop_limit);
    rec.f64(
        &format!("{prefix}.dx_nuc_drop_hard_limit"),
        *dx_nuc_drop_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.dx_nuc_drop_min_yrs_for_dt"),
        *dx_nuc_drop_min_yrs_for_dt,
    );
    rec.f64(&format!("{prefix}.dl_div_l_limit"), *dl_div_l_limit);
    rec.f64(
        &format!("{prefix}.dl_div_l_hard_limit"),
        *dl_div_l_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.dl_div_l_limit_min_l"),
        *dl_div_l_limit_min_l,
    );
    rec.f64(&format!("{prefix}.delta_lgp_limit"), *delta_lgp_limit);
    rec.f64(
        &format!("{prefix}.delta_lgp_hard_limit"),
        *delta_lgp_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgp_limit_min_lgp"),
        *delta_lgp_limit_min_lgp,
    );
    rec.f64(&format!("{prefix}.delta_lgrho_limit"), *delta_lgrho_limit);
    rec.f64(
        &format!("{prefix}.delta_lgrho_hard_limit"),
        *delta_lgrho_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgrho_limit_min_lgrho"),
        *delta_lgrho_limit_min_lgrho,
    );
    rec.f64(&format!("{prefix}.delta_lgt_limit"), *delta_lgt_limit);
    rec.f64(
        &format!("{prefix}.delta_lgt_hard_limit"),
        *delta_lgt_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_limit_min_lgt"),
        *delta_lgt_limit_min_lgt,
    );
    rec.f64(&format!("{prefix}.delta_lge_limit"), *delta_lge_limit);
    rec.f64(
        &format!("{prefix}.delta_lge_hard_limit"),
        *delta_lge_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lge_limit_min_lge"),
        *delta_lge_limit_min_lge,
    );
    rec.f64(&format!("{prefix}.delta_lgr_limit"), *delta_lgr_limit);
    rec.f64(
        &format!("{prefix}.delta_lgr_hard_limit"),
        *delta_lgr_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgr_limit_min_lgr"),
        *delta_lgr_limit_min_lgr,
    );
    rec.f64(&format!("{prefix}.delta_lgl_h_limit"), *delta_lgl_h_limit);
    rec.f64(
        &format!("{prefix}.delta_lgl_h_hard_limit"),
        *delta_lgl_h_hard_limit,
    );
    rec.f64(&format!("{prefix}.lgl_h_burn_min"), *lgl_h_burn_min);
    rec.f64(&format!("{prefix}.lgl_h_drop_factor"), *lgl_h_drop_factor);
    rec.f64(&format!("{prefix}.delta_lgl_he_limit"), *delta_lgl_he_limit);
    rec.f64(
        &format!("{prefix}.delta_lgl_he_hard_limit"),
        *delta_lgl_he_hard_limit,
    );
    rec.f64(&format!("{prefix}.lgl_he_burn_min"), *lgl_he_burn_min);
    rec.f64(&format!("{prefix}.lgl_he_drop_factor"), *lgl_he_drop_factor);
    rec.f64(&format!("{prefix}.delta_lgl_z_limit"), *delta_lgl_z_limit);
    rec.f64(
        &format!("{prefix}.delta_lgl_z_hard_limit"),
        *delta_lgl_z_hard_limit,
    );
    rec.f64(&format!("{prefix}.lgl_z_burn_min"), *lgl_z_burn_min);
    rec.f64(&format!("{prefix}.lgl_z_drop_factor"), *lgl_z_drop_factor);
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_limit"),
        *delta_lgl_nuc_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_hard_limit"),
        *delta_lgl_nuc_hard_limit,
    );
    rec.f64(&format!("{prefix}.lgl_nuc_burn_min"), *lgl_nuc_burn_min);
    rec.f64(
        &format!("{prefix}.lgl_nuc_drop_factor"),
        *lgl_nuc_drop_factor,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_power_photo_limit"),
        *delta_lgl_power_photo_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_power_photo_hard_limit"),
        *delta_lgl_power_photo_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.min_lgt_for_lgl_power_photo_limit"),
        *min_lgt_for_lgl_power_photo_limit,
    );
    rec.f64(
        &format!("{prefix}.lgl_power_photo_burn_min"),
        *lgl_power_photo_burn_min,
    );
    rec.f64(
        &format!("{prefix}.lgl_power_photo_drop_factor"),
        *lgl_power_photo_drop_factor,
    );
    rec.f64(&format!("{prefix}.delta_lgteff_limit"), *delta_lgteff_limit);
    rec.f64(
        &format!("{prefix}.delta_lgteff_hard_limit"),
        *delta_lgteff_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_limit_l_min"),
        *delta_lgl_limit_l_min,
    );
    rec.f64(&format!("{prefix}.delta_lgl_limit"), *delta_lgl_limit);
    rec.f64(
        &format!("{prefix}.delta_lgl_hard_limit"),
        *delta_lgl_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_cntr_limit"),
        *delta_lgt_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_cntr_hard_limit"),
        *delta_lgt_cntr_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgrho_cntr_limit"),
        *delta_lgrho_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgrho_cntr_hard_limit"),
        *delta_lgrho_cntr_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgp_cntr_limit"),
        *delta_lgp_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgp_cntr_hard_limit"),
        *delta_lgp_cntr_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_limit"),
        *delta_lgt_max_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_hard_limit"),
        *delta_lgt_max_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xh_cntr_min"),
        *delta_lg_xh_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xh_cntr_max"),
        *delta_lg_xh_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xh_cntr_limit"),
        *delta_lg_xh_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xh_cntr_hard_limit"),
        *delta_lg_xh_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xh_drop_only"),
        *delta_lg_xh_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xhe_cntr_min"),
        *delta_lg_xhe_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xhe_cntr_max"),
        *delta_lg_xhe_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xhe_cntr_limit"),
        *delta_lg_xhe_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xhe_cntr_hard_limit"),
        *delta_lg_xhe_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xhe_drop_only"),
        *delta_lg_xhe_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xc_cntr_min"),
        *delta_lg_xc_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xc_cntr_max"),
        *delta_lg_xc_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xc_cntr_limit"),
        *delta_lg_xc_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xc_cntr_hard_limit"),
        *delta_lg_xc_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xc_drop_only"),
        *delta_lg_xc_drop_only,
    );
    rec.f64(&format!("{prefix}.delta_hr_ds_l"), *delta_hr_ds_l);
    rec.f64(&format!("{prefix}.delta_hr_ds_teff"), *delta_hr_ds_teff);
    rec.f64(&format!("{prefix}.delta_hr_limit"), *delta_hr_limit);
    rec.f64(
        &format!("{prefix}.delta_hr_hard_limit"),
        *delta_hr_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_star_mass_limit"),
        *delta_lg_star_mass_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_star_mass_hard_limit"),
        *delta_lg_star_mass_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.limit_for_rel_error_in_energy_conservation"),
        *limit_for_rel_error_in_energy_conservation,
    );
    rec.f64(
        &format!("{prefix}.hard_limit_for_rel_error_in_energy_conservation"),
        *hard_limit_for_rel_error_in_energy_conservation,
    );
    rec.f64(
        &format!("{prefix}.dt_div_min_dr_div_cs_limit"),
        *dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.dt_div_min_dr_div_cs_hard_limit"),
        *dt_div_min_dr_div_cs_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.dt_div_dt_cell_collapse_limit"),
        *dt_div_dt_cell_collapse_limit,
    );
    rec.f64(
        &format!("{prefix}.dt_div_dt_cell_collapse_hard_limit"),
        *dt_div_dt_cell_collapse_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.check_remnant_only_for_dt_div_min_dr_div_cs_limit"),
        *check_remnant_only_for_dt_div_min_dr_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_ye_hight_limit"),
        *delta_ye_hight_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_ye_hight_hard_limit"),
        *delta_ye_hight_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.mint_for_hight_ye_limit"),
        *mint_for_hight_ye_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_log_eps_nuc_limit"),
        *delta_log_eps_nuc_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_log_eps_nuc_hard_limit"),
        *delta_log_eps_nuc_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_cat_limit"),
        *delta_lgl_nuc_cat_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_cat_hard_limit"),
        *delta_lgl_nuc_cat_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.lgl_nuc_cat_burn_min"),
        *lgl_nuc_cat_burn_min,
    );
    rec.f64(
        &format!("{prefix}.lgl_nuc_mix_dist_limit"),
        *lgl_nuc_mix_dist_limit,
    );
    rec.f64(
        &format!("{prefix}.lgl_h_burn_relative_limit"),
        *lgl_h_burn_relative_limit,
    );
    rec.f64(
        &format!("{prefix}.lgl_he_burn_relative_limit"),
        *lgl_he_burn_relative_limit,
    );
    rec.f64(
        &format!("{prefix}.lgl_z_burn_relative_limit"),
        *lgl_z_burn_relative_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_at_high_t_limit"),
        *delta_lgl_nuc_at_high_t_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_at_high_t_hard_limit"),
        *delta_lgl_nuc_at_high_t_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgl_nuc_at_high_t_limit_lgt_min"),
        *delta_lgl_nuc_at_high_t_limit_lgt_min,
    );
    rec.f64(
        &format!("{prefix}.max_lgt_for_lgl_nuc_limit"),
        *max_lgt_for_lgl_nuc_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_limit_lgt_min"),
        *delta_lgt_max_limit_lgt_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_at_high_t_limit"),
        *delta_lgt_max_at_high_t_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_at_high_t_hard_limit"),
        *delta_lgt_max_at_high_t_hard_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lgt_max_at_high_t_limit_lgt_min"),
        *delta_lgt_max_at_high_t_limit_lgt_min,
    );
    rec.bool(
        &format!("{prefix}.delta_lgt_max_limit_only_after_near_zams"),
        *delta_lgt_max_limit_only_after_near_zams,
    );
    rec.bool(
        &format!("{prefix}.delta_lgt_cntr_limit_only_after_near_zams"),
        *delta_lgt_cntr_limit_only_after_near_zams,
    );
    rec.f64(
        &format!("{prefix}.delta_dx_div_x_cntr_min"),
        *delta_dx_div_x_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_dx_div_x_cntr_max"),
        *delta_dx_div_x_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_dx_div_x_cntr_limit"),
        *delta_dx_div_x_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_dx_div_x_cntr_hard_limit"),
        *delta_dx_div_x_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_dx_div_x_drop_only"),
        *delta_dx_div_x_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xne_cntr_min"),
        *delta_lg_xne_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xne_cntr_max"),
        *delta_lg_xne_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xne_cntr_limit"),
        *delta_lg_xne_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xne_cntr_hard_limit"),
        *delta_lg_xne_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xne_drop_only"),
        *delta_lg_xne_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xo_cntr_min"),
        *delta_lg_xo_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xo_cntr_max"),
        *delta_lg_xo_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xo_cntr_limit"),
        *delta_lg_xo_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xo_cntr_hard_limit"),
        *delta_lg_xo_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xo_drop_only"),
        *delta_lg_xo_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xsi_cntr_min"),
        *delta_lg_xsi_cntr_min,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xsi_cntr_max"),
        *delta_lg_xsi_cntr_max,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xsi_cntr_limit"),
        *delta_lg_xsi_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_lg_xsi_cntr_hard_limit"),
        *delta_lg_xsi_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_lg_xsi_drop_only"),
        *delta_lg_xsi_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_xh_cntr_limit"),
        *delta_xh_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xh_cntr_hard_limit"),
        *delta_xh_cntr_hard_limit,
    );
    rec.bool(&format!("{prefix}.delta_xh_drop_only"), *delta_xh_drop_only);
    rec.f64(
        &format!("{prefix}.delta_xhe_cntr_limit"),
        *delta_xhe_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xhe_cntr_hard_limit"),
        *delta_xhe_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_xhe_drop_only"),
        *delta_xhe_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_xc_cntr_limit"),
        *delta_xc_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xc_cntr_hard_limit"),
        *delta_xc_cntr_hard_limit,
    );
    rec.bool(&format!("{prefix}.delta_xc_drop_only"), *delta_xc_drop_only);
    rec.f64(
        &format!("{prefix}.delta_xne_cntr_limit"),
        *delta_xne_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xne_cntr_hard_limit"),
        *delta_xne_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_xne_drop_only"),
        *delta_xne_drop_only,
    );
    rec.f64(
        &format!("{prefix}.delta_xo_cntr_limit"),
        *delta_xo_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xo_cntr_hard_limit"),
        *delta_xo_cntr_hard_limit,
    );
    rec.bool(&format!("{prefix}.delta_xo_drop_only"), *delta_xo_drop_only);
    rec.f64(
        &format!("{prefix}.delta_xsi_cntr_limit"),
        *delta_xsi_cntr_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_xsi_cntr_hard_limit"),
        *delta_xsi_cntr_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.delta_xsi_drop_only"),
        *delta_xsi_drop_only,
    );
    rec.f64(&format!("{prefix}.adjust_j_q_limit"), *adjust_j_q_limit);
    rec.f64(
        &format!("{prefix}.adjust_j_q_hard_limit"),
        *adjust_j_q_hard_limit,
    );
    rec.bool(
        &format!("{prefix}.use_other_timestep_limit"),
        *use_other_timestep_limit,
    );
    rec.f64(&format!("{prefix}.when_to_stop_rtol"), *when_to_stop_rtol);
    rec.f64(&format!("{prefix}.when_to_stop_atol"), *when_to_stop_atol);
    rec.f64(&format!("{prefix}.max_age_in_days"), *max_age_in_days);
    rec.usize(
        &format!("{prefix}.num_adjusted_dt_steps_before_max_age"),
        *num_adjusted_dt_steps_before_max_age,
    );
    rec.f64(
        &format!("{prefix}.dt_years_for_steps_before_max_age"),
        *dt_years_for_steps_before_max_age,
    );
    rec.f64(
        &format!("{prefix}.reduction_factor_for_max_timestep"),
        *reduction_factor_for_max_timestep,
    );
    rec.f64(
        &format!("{prefix}.max_abs_rel_run_e_err"),
        *max_abs_rel_run_e_err,
    );
    rec.bool(
        &format!("{prefix}.retry_for_v_above_clight"),
        *retry_for_v_above_clight,
    );
    rec.f64(
        &format!("{prefix}.omega_div_omega_crit_limit"),
        *omega_div_omega_crit_limit,
    );
    rec.f64(
        &format!("{prefix}.peak_burn_vconv_div_cs_limit"),
        *peak_burn_vconv_div_cs_limit,
    );
    rec.f64(
        &format!("{prefix}.max_entropy_upper_limit"),
        *max_entropy_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.max_entropy_lower_limit"),
        *max_entropy_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.center_entropy_upper_limit"),
        *center_entropy_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.center_entropy_lower_limit"),
        *center_entropy_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_max_temp_lower_limit"),
        *log_max_temp_lower_limit,
    );
    rec.f64(&format!("{prefix}.hb_limit"), *hb_limit);
    rec.f64(
        &format!("{prefix}.ejecta_mass_max_limit"),
        *ejecta_mass_max_limit,
    );
    rec.f64(&format!("{prefix}.xmstar_min_limit"), *xmstar_min_limit);
    rec.f64(&format!("{prefix}.xmstar_max_limit"), *xmstar_max_limit);
    rec.f64(
        &format!("{prefix}.envelope_fraction_left_limit"),
        *envelope_fraction_left_limit,
    );
    rec.f64(&format!("{prefix}.fe_core_mass_limit"), *fe_core_mass_limit);
    rec.f64(
        &format!("{prefix}.neutron_rich_core_mass_limit"),
        *neutron_rich_core_mass_limit,
    );
    rec.f64(
        &format!("{prefix}.abs_diff_lg_lh_lg_ls_limit"),
        *abs_diff_lg_lh_lg_ls_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_nu_lower_limit"),
        *delta_nu_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_nu_upper_limit"),
        *delta_nu_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_pg_lower_limit"),
        *delta_pg_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.delta_pg_upper_limit"),
        *delta_pg_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.photosphere_m_lower_limit"),
        *photosphere_m_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.photosphere_m_upper_limit"),
        *photosphere_m_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.photosphere_r_lower_limit"),
        *photosphere_r_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.photosphere_r_upper_limit"),
        *photosphere_r_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.photosphere_m_sub_m_center_limit"),
        *photosphere_m_sub_m_center_limit,
    );
    rec.f64(
        &format!("{prefix}.log_tsurf_lower_limit"),
        *log_tsurf_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_tsurf_upper_limit"),
        *log_tsurf_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.log_psurf_lower_limit"),
        *log_psurf_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_dsurf_lower_limit"),
        *log_dsurf_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.log_dsurf_upper_limit"),
        *log_dsurf_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.log_rsurf_lower_limit"),
        *log_rsurf_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.center_ye_lower_limit"),
        *center_ye_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.non_fe_core_rebound_limit"),
        *non_fe_core_rebound_limit,
    );
    rec.f64(
        &format!("{prefix}.v_div_csound_surf_limit"),
        *v_div_csound_surf_limit,
    );
    rec.f64(
        &format!("{prefix}.v_div_csound_max_limit"),
        *v_div_csound_max_limit,
    );
    rec.f64(&format!("{prefix}.gamma1_limit"), *gamma1_limit);
    rec.f64(&format!("{prefix}.pgas_div_p_limit"), *pgas_div_p_limit);
    rec.f64(
        &format!("{prefix}.pgas_div_p_limit_max_q"),
        *pgas_div_p_limit_max_q,
    );
    rec.f64(
        &format!("{prefix}.lnuc_div_l_lower_limit"),
        *lnuc_div_l_lower_limit,
    );
    rec.f64(
        &format!("{prefix}.lnuc_div_l_upper_limit"),
        *lnuc_div_l_upper_limit,
    );
    rec.f64(
        &format!("{prefix}.v_surf_div_v_kh_lower_limit"),
        *v_surf_div_v_kh_lower_limit,
    );
    rec.f64(&format!("{prefix}.v_surf_kms_limit"), *v_surf_kms_limit);
    rec.f64(
        &format!("{prefix}.stop_when_reach_this_cumulative_extra_heating"),
        *stop_when_reach_this_cumulative_extra_heating,
    );
    rec.f64(
        &format!("{prefix}.shock_mass_upper_limit"),
        *shock_mass_upper_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_surface_lower_limit_species"),
        xa_surface_lower_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_surface_lower_limit"),
        xa_surface_lower_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_surface_upper_limit_species"),
        xa_surface_upper_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_surface_upper_limit"),
        xa_surface_upper_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_average_lower_limit_species"),
        xa_average_lower_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_average_lower_limit"),
        xa_average_lower_limit,
    );
    rec.slice_str(
        &format!("{prefix}.xa_average_upper_limit_species"),
        xa_average_upper_limit_species,
    );
    rec.slice_f64(
        &format!("{prefix}.xa_average_upper_limit"),
        xa_average_upper_limit,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_prems"),
        *stop_at_phase_prems,
    );
    rec.bool(&format!("{prefix}.stop_at_phase_zams"), *stop_at_phase_zams);
    rec.bool(&format!("{prefix}.stop_at_phase_iams"), *stop_at_phase_iams);
    rec.bool(&format!("{prefix}.stop_at_phase_tams"), *stop_at_phase_tams);
    rec.bool(
        &format!("{prefix}.stop_at_phase_he_burn"),
        *stop_at_phase_he_burn,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_zacheb"),
        *stop_at_phase_zacheb,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_tacheb"),
        *stop_at_phase_tacheb,
    );
    rec.bool(
        &format!("{prefix}.stop_at_phase_si_burn"),
        *stop_at_phase_si_burn,
    );
    rec.bool(&format!("{prefix}.stop_at_phase_wdcs"), *stop_at_phase_wdcs);
}
#[allow(clippy::too_many_lines)]
fn rec_rsp_config(
    val: &RspConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let RspConfig {
        alfa,
        alfac,
        alfas,
        alfad,
        alfap,
        alfat,
        alfam,
        gammar,
        cq,
        zsh,
        qvisc_linear,
        qvisc_quadratic,
        efl0,
        theta,
        thetat,
        thetae,
        thetaq,
        thetau,
        wtr,
        wtc,
        wtt,
        gam,
        nz,
        nz_outer,
        t_anchor,
        t_inner,
        dq_1_factor,
        max_outer_dm_tries,
        max_inner_scale_tries,
        t_anchor_tolerance,
        t_inner_tolerance,
        relax_initial_model,
        relax_alfap_before_alfat,
        relax_max_tries,
        relax_dm_tolerance,
        relax_adjust_inner_mass_distribution,
        kick_vsurf_km_per_sec,
        fraction_1st_overtone,
        fraction_2nd_overtone,
        avel,
        arnd,
        nmodes,
        mode_for_setting_periodlin,
        default_periodlin,
        min_max_r_for_periods,
        min_deltar_for_periods,
        min_period_div_periodlin,
        grekm_avg_abs_frac_new,
        grekm_avg_abs_limit,
        initial_dt_factor,
        v_div_cs_threshold_for_dt_limit,
        max_dt_times_min_dr_div_cs,
        max_dt_times_min_rad_diff_time,
        max_dt,
        use_prad_for_psurf,
        use_atm_grey_with_kap_for_psurf,
        tau_surf_for_atm_grey_with_kap,
        fixed_psurf,
        psurf,
        set_psurf_to_multiple_of_initial_p1,
        surface_tau,
        tol_max_corr,
        tol_max_resid,
        max_iters_per_try,
        max_retries_per_step,
        report_undercorrections,
        report_limit_dt,
        trace_rsp_build_model,
        testing,
        nz_div_ibotom,
        min_tau_for_turbulent_flux,
        kap_density_factor,
        work_period,
        work_filename,
        write_map,
        map_columns_filename,
        map_filename,
        map_first_period,
        map_last_period,
        map_zone_interval,
        map_history_filename,
        use_other_rsp_linear_analysis,
        use_other_rsp_build_model,
        use_rsp_new_start_scheme,
        do_check_omega,
        hydro_only,
        initial_dump_missing_heaviest,
        min_logt_for_opacity_factor_off,
        min_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_off,
        max_timestep_factor,
        max_timestep,
        force_timestep,
        force_timestep_min,
    } = val;
    rec.f64(&format!("{prefix}.alfa"), *alfa);
    rec.f64(&format!("{prefix}.alfac"), *alfac);
    rec.f64(&format!("{prefix}.alfas"), *alfas);
    rec.f64(&format!("{prefix}.alfad"), *alfad);
    rec.f64(&format!("{prefix}.alfap"), *alfap);
    rec.f64(&format!("{prefix}.alfat"), *alfat);
    rec.f64(&format!("{prefix}.alfam"), *alfam);
    rec.f64(&format!("{prefix}.gammar"), *gammar);
    rec.f64(&format!("{prefix}.cq"), *cq);
    rec.f64(&format!("{prefix}.zsh"), *zsh);
    rec.f64(&format!("{prefix}.qvisc_linear"), *qvisc_linear);
    rec.f64(&format!("{prefix}.qvisc_quadratic"), *qvisc_quadratic);
    rec.f64(&format!("{prefix}.efl0"), *efl0);
    rec.f64(&format!("{prefix}.theta"), *theta);
    rec.f64(&format!("{prefix}.thetat"), *thetat);
    rec.f64(&format!("{prefix}.thetae"), *thetae);
    rec.f64(&format!("{prefix}.thetaq"), *thetaq);
    rec.f64(&format!("{prefix}.thetau"), *thetau);
    rec.f64(&format!("{prefix}.wtr"), *wtr);
    rec.f64(&format!("{prefix}.wtc"), *wtc);
    rec.f64(&format!("{prefix}.wtt"), *wtt);
    rec.f64(&format!("{prefix}.gam"), *gam);
    rec.usize(&format!("{prefix}.nz"), *nz);
    rec.usize(&format!("{prefix}.nz_outer"), *nz_outer);
    rec.f64(&format!("{prefix}.t_anchor"), *t_anchor);
    rec.f64(&format!("{prefix}.t_inner"), *t_inner);
    rec.f64(&format!("{prefix}.dq_1_factor"), *dq_1_factor);
    rec.usize(&format!("{prefix}.max_outer_dm_tries"), *max_outer_dm_tries);
    rec.usize(
        &format!("{prefix}.max_inner_scale_tries"),
        *max_inner_scale_tries,
    );
    rec.f64(&format!("{prefix}.t_anchor_tolerance"), *t_anchor_tolerance);
    rec.f64(&format!("{prefix}.t_inner_tolerance"), *t_inner_tolerance);
    rec.bool(
        &format!("{prefix}.relax_initial_model"),
        *relax_initial_model,
    );
    rec.bool(
        &format!("{prefix}.relax_alfap_before_alfat"),
        *relax_alfap_before_alfat,
    );
    rec.usize(&format!("{prefix}.relax_max_tries"), *relax_max_tries);
    rec.f64(&format!("{prefix}.relax_dm_tolerance"), *relax_dm_tolerance);
    rec.bool(
        &format!("{prefix}.relax_adjust_inner_mass_distribution"),
        *relax_adjust_inner_mass_distribution,
    );
    rec.f64(
        &format!("{prefix}.kick_vsurf_km_per_sec"),
        *kick_vsurf_km_per_sec,
    );
    rec.f64(
        &format!("{prefix}.fraction_1st_overtone"),
        *fraction_1st_overtone,
    );
    rec.f64(
        &format!("{prefix}.fraction_2nd_overtone"),
        *fraction_2nd_overtone,
    );
    rec.f64(&format!("{prefix}.avel"), *avel);
    rec.f64(&format!("{prefix}.arnd"), *arnd);
    rec.usize(&format!("{prefix}.nmodes"), *nmodes);
    rec.usize(
        &format!("{prefix}.mode_for_setting_periodlin"),
        *mode_for_setting_periodlin,
    );
    rec.f64(&format!("{prefix}.default_periodlin"), *default_periodlin);
    rec.f64(
        &format!("{prefix}.min_max_r_for_periods"),
        *min_max_r_for_periods,
    );
    rec.f64(
        &format!("{prefix}.min_deltar_for_periods"),
        *min_deltar_for_periods,
    );
    rec.f64(
        &format!("{prefix}.min_period_div_periodlin"),
        *min_period_div_periodlin,
    );
    rec.f64(
        &format!("{prefix}.grekm_avg_abs_frac_new"),
        *grekm_avg_abs_frac_new,
    );
    rec.f64(
        &format!("{prefix}.grekm_avg_abs_limit"),
        *grekm_avg_abs_limit,
    );
    rec.f64(&format!("{prefix}.initial_dt_factor"), *initial_dt_factor);
    rec.f64(
        &format!("{prefix}.v_div_cs_threshold_for_dt_limit"),
        *v_div_cs_threshold_for_dt_limit,
    );
    rec.f64(
        &format!("{prefix}.max_dt_times_min_dr_div_cs"),
        *max_dt_times_min_dr_div_cs,
    );
    rec.f64(
        &format!("{prefix}.max_dt_times_min_rad_diff_time"),
        *max_dt_times_min_rad_diff_time,
    );
    rec.f64(&format!("{prefix}.max_dt"), *max_dt);
    rec.bool(&format!("{prefix}.use_prad_for_psurf"), *use_prad_for_psurf);
    rec.bool(
        &format!("{prefix}.use_atm_grey_with_kap_for_psurf"),
        *use_atm_grey_with_kap_for_psurf,
    );
    rec.f64(
        &format!("{prefix}.tau_surf_for_atm_grey_with_kap"),
        *tau_surf_for_atm_grey_with_kap,
    );
    rec.bool(&format!("{prefix}.fixed_psurf"), *fixed_psurf);
    rec.f64(&format!("{prefix}.psurf"), *psurf);
    rec.f64(
        &format!("{prefix}.set_psurf_to_multiple_of_initial_p1"),
        *set_psurf_to_multiple_of_initial_p1,
    );
    rec.f64(&format!("{prefix}.surface_tau"), *surface_tau);
    rec.f64(&format!("{prefix}.tol_max_corr"), *tol_max_corr);
    rec.f64(&format!("{prefix}.tol_max_resid"), *tol_max_resid);
    rec.usize(&format!("{prefix}.max_iters_per_try"), *max_iters_per_try);
    rec.usize(
        &format!("{prefix}.max_retries_per_step"),
        *max_retries_per_step,
    );
    rec.bool(
        &format!("{prefix}.report_undercorrections"),
        *report_undercorrections,
    );
    rec.bool(&format!("{prefix}.report_limit_dt"), *report_limit_dt);
    rec.bool(
        &format!("{prefix}.trace_rsp_build_model"),
        *trace_rsp_build_model,
    );
    rec.bool(&format!("{prefix}.testing"), *testing);
    rec.f64(&format!("{prefix}.nz_div_ibotom"), *nz_div_ibotom);
    rec.f64(
        &format!("{prefix}.min_tau_for_turbulent_flux"),
        *min_tau_for_turbulent_flux,
    );
    rec.f64(&format!("{prefix}.kap_density_factor"), *kap_density_factor);
    rec.isize(&format!("{prefix}.work_period"), *work_period);
    rec.str(&format!("{prefix}.work_filename"), work_filename);
    rec.bool(&format!("{prefix}.write_map"), *write_map);
    rec.str(
        &format!("{prefix}.map_columns_filename"),
        map_columns_filename,
    );
    rec.str(&format!("{prefix}.map_filename"), map_filename);
    rec.isize(&format!("{prefix}.map_first_period"), *map_first_period);
    rec.isize(&format!("{prefix}.map_last_period"), *map_last_period);
    rec.usize(&format!("{prefix}.map_zone_interval"), *map_zone_interval);
    rec.str(
        &format!("{prefix}.map_history_filename"),
        map_history_filename,
    );
    rec.bool(
        &format!("{prefix}.use_other_rsp_linear_analysis"),
        *use_other_rsp_linear_analysis,
    );
    rec.bool(
        &format!("{prefix}.use_other_rsp_build_model"),
        *use_other_rsp_build_model,
    );
    rec.bool(
        &format!("{prefix}.use_rsp_new_start_scheme"),
        *use_rsp_new_start_scheme,
    );
    rec.bool(&format!("{prefix}.do_check_omega"), *do_check_omega);
    rec.bool(&format!("{prefix}.hydro_only"), *hydro_only);
    rec.bool(
        &format!("{prefix}.initial_dump_missing_heaviest"),
        *initial_dump_missing_heaviest,
    );
    rec.f64(
        &format!("{prefix}.min_logt_for_opacity_factor_off"),
        *min_logt_for_opacity_factor_off,
    );
    rec.f64(
        &format!("{prefix}.min_logt_for_opacity_factor_on"),
        *min_logt_for_opacity_factor_on,
    );
    rec.f64(
        &format!("{prefix}.max_logt_for_opacity_factor_on"),
        *max_logt_for_opacity_factor_on,
    );
    rec.f64(
        &format!("{prefix}.max_logt_for_opacity_factor_off"),
        *max_logt_for_opacity_factor_off,
    );
    rec.f64(
        &format!("{prefix}.max_timestep_factor"),
        *max_timestep_factor,
    );
    rec.f64(&format!("{prefix}.max_timestep"), *max_timestep);
    rec.f64(&format!("{prefix}.force_timestep"), *force_timestep);
    rec.f64(&format!("{prefix}.force_timestep_min"), *force_timestep_min);
}
#[allow(clippy::too_many_lines)]
fn rec_rsp2_controls(
    val: &Rsp2Controls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let Rsp2Controls {
        alfad,
        alfap,
        alfat,
        alfam,
        alfar,
        lsurf_factor,
        use_l_eqn_at_surface,
        assume_hse,
        use_rsp_eqn_for_y_face,
        use_mass_interp_face_values,
        use_stellingwerf_lr,
        num_outermost_cells_forced_nonturbulent,
        num_innermost_cells_forced_nonturbulent,
        w_fix_if_neg,
        w_min_for_damping,
        source_seed,
        remesh_when_load,
        nz,
        nz_outer,
        t_anchor,
        dq_1_factor,
        nz_div_ibotom,
        target_steps_per_cycle,
        max_num_periods,
        work_period,
        work_filename,
        change_rsp_flag,
        new_rsp_flag,
        change_initial_rsp_flag,
        change_rsp2_flag,
        change_initial_rsp2_flag,
        change_rsp2_flag_at_model_number,
        new_rsp2_flag,
        create_rsp2_model,
        use_tdc_enthalpy_flux_limiter,
    } = val;
    rec.f64(&format!("{prefix}.alfad"), *alfad);
    rec.f64(&format!("{prefix}.alfap"), *alfap);
    rec.f64(&format!("{prefix}.alfat"), *alfat);
    rec.f64(&format!("{prefix}.alfam"), *alfam);
    rec.f64(&format!("{prefix}.alfar"), *alfar);
    rec.f64(&format!("{prefix}.lsurf_factor"), *lsurf_factor);
    rec.bool(
        &format!("{prefix}.use_l_eqn_at_surface"),
        *use_l_eqn_at_surface,
    );
    rec.bool(&format!("{prefix}.assume_hse"), *assume_hse);
    rec.bool(
        &format!("{prefix}.use_rsp_eqn_for_y_face"),
        *use_rsp_eqn_for_y_face,
    );
    rec.bool(
        &format!("{prefix}.use_mass_interp_face_values"),
        *use_mass_interp_face_values,
    );
    rec.bool(
        &format!("{prefix}.use_stellingwerf_lr"),
        *use_stellingwerf_lr,
    );
    rec.usize(
        &format!("{prefix}.num_outermost_cells_forced_nonturbulent"),
        *num_outermost_cells_forced_nonturbulent,
    );
    rec.usize(
        &format!("{prefix}.num_innermost_cells_forced_nonturbulent"),
        *num_innermost_cells_forced_nonturbulent,
    );
    rec.f64(&format!("{prefix}.w_fix_if_neg"), *w_fix_if_neg);
    rec.f64(&format!("{prefix}.w_min_for_damping"), *w_min_for_damping);
    rec.f64(&format!("{prefix}.source_seed"), *source_seed);
    rec.bool(&format!("{prefix}.remesh_when_load"), *remesh_when_load);
    rec.usize(&format!("{prefix}.nz"), *nz);
    rec.usize(&format!("{prefix}.nz_outer"), *nz_outer);
    rec.f64(&format!("{prefix}.t_anchor"), *t_anchor);
    rec.f64(&format!("{prefix}.dq_1_factor"), *dq_1_factor);
    rec.f64(&format!("{prefix}.nz_div_ibotom"), *nz_div_ibotom);
    rec.usize(
        &format!("{prefix}.target_steps_per_cycle"),
        *target_steps_per_cycle,
    );
    rec.isize(&format!("{prefix}.max_num_periods"), *max_num_periods);
    rec.isize(&format!("{prefix}.work_period"), *work_period);
    rec.str(&format!("{prefix}.work_filename"), work_filename);
    rec.bool(&format!("{prefix}.change_rsp_flag"), *change_rsp_flag);
    rec.bool(&format!("{prefix}.new_rsp_flag"), *new_rsp_flag);
    rec.bool(
        &format!("{prefix}.change_initial_rsp_flag"),
        *change_initial_rsp_flag,
    );
    rec.bool(&format!("{prefix}.change_rsp2_flag"), *change_rsp2_flag);
    rec.bool(
        &format!("{prefix}.change_initial_rsp2_flag"),
        *change_initial_rsp2_flag,
    );
    rec.isize(
        &format!("{prefix}.change_rsp2_flag_at_model_number"),
        *change_rsp2_flag_at_model_number,
    );
    rec.bool(&format!("{prefix}.new_rsp2_flag"), *new_rsp2_flag);
    rec.bool(&format!("{prefix}.create_rsp2_model"), *create_rsp2_model);
    rec.bool(
        &format!("{prefix}.use_tdc_enthalpy_flux_limiter"),
        *use_tdc_enthalpy_flux_limiter,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_star_job_controls(
    val: &StarJobControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let StarJobControls {
        create_pre_ms_model,
        pre_ms_t_c,
        pre_ms_guess_rho_c,
        pre_ms_d_log10_p,
        pre_ms_log_p_surf_limit,
        pre_ms_log_t_surf_limit,
        pre_ms_log_lum_factor,
        pre_ms_relax_num_steps,
        pre_ms_relax_to_start_radiative_core,
        pre_ms_min_steps_before_check_radiative_core,
        pre_ms_check_radiative_core_start,
        pre_ms_check_radiative_core_stop,
        pre_ms_check_radiative_core_lnuc_div_l_limit,
        pre_ms_check_radiative_core_min_mass,
        create_initial_model,
        radius_in_cm_for_create_initial_model,
        mass_in_gm_for_create_initial_model,
        center_log_p_1st_try_for_create_initial_model,
        entropy_1st_try_for_create_initial_model,
        max_tries_for_create_initial_model,
        abs_e01_tolerance_for_create_initial_model,
        abs_e02_tolerance_for_create_initial_model,
        initial_model_relax_num_steps,
        initial_model_eps,
        dump_missing_metals_into_heaviest,
        use_other_build_initial_model,
        create_rsp_model,
        load_saved_model,
        saved_model_name,
        save_model_when_terminate,
        astero_just_call_my_extras_check_model,
        save_model_filename,
        save_model_number,
        save_photo_when_terminate,
        save_photo_filename,
        save_photo_number,
        save_pulse_data_when_terminate,
        show_retry_counts_when_terminate,
        show_timestep_limit_counts_when_terminate,
        show_log_description_at_start,
        pause_before_terminate,
        save_pulse_data_filename,
        pulse_data_format,
        save_stella_data_when_terminate,
        save_stella_data_filename,
        net_name,
        change_net,
        change_initial_net,
        new_net_name,
        auto_extend_net,
        adjust_abundances_for_new_isos,
        enable_adaptive_network,
        min_x_for_keep,
        min_x_for_n,
        min_x_for_add,
        max_z_for_add,
        max_n_for_add,
        max_a_for_add,
        h_he_net,
        co_net,
        adv_net,
        num_special_rate_factors,
        reaction_for_special_factor,
        special_rate_factor,
        filename_of_special_rate,
        use_3a_fl87,
        use_suzuki_weak_rates,
        use_special_weak_rates,
        special_weak_states_file,
        special_weak_transitions_file,
        ion_coulomb_corrections,
        electron_coulomb_corrections,
        rate_tables_dir,
        rate_cache_suffix,
        change_v_flag,
        change_initial_v_flag,
        new_v_flag,
        change_u_flag,
        change_initial_u_flag,
        new_u_flag,
        change_rotation_flag,
        change_initial_rotation_flag,
        new_rotation_flag,
        change_d_omega_flag,
        change_initial_d_omega_flag,
        new_d_omega_flag,
        change_am_nu_rot_flag,
        change_initial_am_nu_rot_flag,
        new_am_nu_rot_flag,
        use_d_omega_for_am_nu_rot,
        set_omega,
        set_initial_omega,
        new_omega,
        set_omega_div_omega_crit,
        set_initial_omega_div_omega_crit,
        new_omega_div_omega_crit,
        set_surface_rotation_v,
        set_initial_surface_rotation_v,
        new_surface_rotation_v,
        relax_omega,
        relax_initial_omega,
        relax_omega_div_omega_crit,
        relax_initial_omega_div_omega_crit,
        relax_surface_rotation_v,
        relax_initial_surface_rotation_v,
        num_steps_to_relax_rotation,
        relax_omega_max_yrs_dt,
        set_near_zams_omega_steps,
        set_near_zams_omega_div_omega_crit_steps,
        set_near_zams_surface_rotation_v_steps,
        set_omega_step_limit,
        set_omega_div_omega_crit_step_limit,
        set_surf_rotation_v_step_limit,
        near_zams_relax_omega,
        near_zams_relax_omega_div_omega_crit,
        near_zams_relax_initial_surface_rotation_v,
        adjust_tau_factor_to_surf_density,
        base_for_adjust_tau_factor_to_surf_density,
        set_tau_factor_after_core_he_burn,
        set_tau_factor_after_core_c_burn,
        relax_tau_factor_after_core_he_burn,
        relax_tau_factor_after_core_c_burn,
        set_initial_age,
        initial_age,
        set_initial_model_number,
        initial_model_number,
        set_initial_number_retries,
        initial_number_retries,
        set_initial_dt,
        limit_initial_dt,
        years_for_initial_dt,
        seconds_for_initial_dt,
        set_initial_cumulative_energy_error,
        set_cumulative_energy_error,
        set_cumulative_energy_error_at_step,
        set_cumulative_energy_error_each_step_if_age_less_than,
        new_cumulative_energy_error,
        set_cumulative_energy_error_each_relax,
        set_uniform_initial_composition,
        initial_h1,
        initial_h2,
        initial_he3,
        initial_he4,
        initial_zfracs,
        relax_mass,
        relax_initial_mass,
        relax_mass_scale,
        relax_initial_mass_scale,
        new_mass,
        lg_max_abs_mdot,
        dlgm_per_step,
        change_mass_years_for_dt,
        relax_z,
        relax_initial_z,
        change_z,
        change_initial_z,
        relax_z_minq,
        relax_z_maxq,
        new_z,
        relax_y,
        relax_initial_y,
        change_y,
        change_initial_y,
        relax_y_minq,
        relax_y_maxq,
        new_y,
        relax_initial_composition,
        num_steps_to_relax_composition,
        relax_composition_filename,
        timescale_for_relax_composition,
        set_tau_factor,
        set_initial_tau_factor,
        set_to_this_tau_factor,
        relax_tau_factor,
        relax_initial_tau_factor,
        relax_to_this_tau_factor,
        dlogtau_factor,
        relax_core,
        relax_initial_core,
        relax_m_center,
        relax_initial_m_center,
        new_core_mass,
        dlg_core_mass_per_step,
        relax_core_years_for_dt,
        relax_m_center_dt,
        core_avg_rho,
        core_avg_eps,
        relax_r_center,
        new_r_center,
        relax_l_center,
        new_l_center,
        relax_irradiation,
        relax_initial_irradiation,
        relax_irradiation_min_steps,
        relax_irradiation_max_yrs_dt,
        new_irradiation_flux,
        column_depth_for_irradiation,
        relax_initial_to_xaccrete,
        relax_initial_mass_to_remove_h_env,
        relax_mass_to_remove_h_env,
        extra_mass_retained_by_remove_h_env,
        remove_surface_by_relax_to_star_cut,
        remove_surface_do_jrot,
        remove_surface_do_entropy,
        remove_surface_turn_off_energy_sources_and_sinks,
        set_v_center,
        set_initial_v_center,
        new_v_center,
        set_l_center,
        set_initial_l_center,
        set_irradiation,
        set_initial_irradiation,
        set_to_this_irrad_flux,
        relax_initial_angular_momentum,
        relax_initial_entropy,
        relax_entropy_filename,
        get_entropy_for_relax_from_eos,
        max_steps_to_relax_entropy,
        timescale_for_relax_entropy,
        max_dt_for_relax_entropy,
        num_timescales_for_relax_entropy,
        max_steps_to_relax_angular_momentum,
        timescale_for_relax_angular_momentum,
        max_dt_for_relax_angular_momentum,
        num_timescales_for_relax_angular_momentum,
        relax_angular_momentum_constant_omega_center,
        change_rti_flag,
        change_initial_rti_flag,
        new_rti_flag,
        change_w_div_wc_flag,
        change_initial_w_div_wc_flag,
        new_w_div_wc_flag,
        change_j_rot_flag,
        change_initial_j_rot_flag,
        new_j_rot_flag,
        use_w_div_wc_flag_with_rotation,
        use_j_rot_flag_with_rotation,
        required_termination_code_string,
        steps_to_take_before_terminate,
        remove_initial_center_by_temperature,
        remove_initial_center_by_entropy,
        remove_center_by_entropy,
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
        remove_center_at_cell_k,
        remove_initial_center_at_cell_k,
        remove_center_at_inner_max_abs_v,
        remove_initial_center_at_inner_max_abs_v,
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
        set_to_xa_for_accretion,
        set_initial_to_xa_for_accretion,
        set_nzlo,
        set_nzhi,
        set_uniform_xa_from_file,
        set_uniform_initial_xa_from_file,
        file_for_uniform_xa,
        mix_section,
        mix_initial_section,
        mix_section_nzlo,
        mix_section_nzhi,
        mix_envelope_down_to_t,
        mix_initial_envelope_down_to_t,
        zero_alpha_rti,
        zero_initial_alpha_rti,
        set_abundance,
        set_initial_abundance,
        chem_name,
        new_frac,
        set_abundance_nzlo,
        set_abundance_nzhi,
        replace_element,
        replace_initial_element,
        chem_name1,
        chem_name2,
        replace_element_nzlo,
        replace_element_nzhi,
        echo_at_start,
        echo_at_end,
        limit_center_logp_at_each_step,
        remove_center_logrho_limit,
        center_ye_limit_for_v_flag,
        report_mass_not_fe56,
        report_cell_for_xm,
        relax_dxdt_nuc_factor,
        relax_initial_dxdt_nuc_factor,
        new_dxdt_nuc_factor,
        dxdt_nuc_factor_multiplier,
        relax_eps_nuc_factor,
        relax_initial_eps_nuc_factor,
        new_eps_nuc_factor,
        eps_nuc_factor_multiplier,
        relax_opacity_max,
        relax_initial_opacity_max,
        new_opacity_max,
        opacity_max_multiplier,
        relax_max_surf_dq,
        relax_initial_max_surf_dq,
        new_max_surf_dq,
        max_surf_dq_multiplier,
        relax_mass_change,
        relax_initial_mass_change,
        relax_mass_change_min_steps,
        relax_mass_change_max_yrs_dt,
        relax_mass_change_init_mdot,
        relax_mass_change_final_mdot,
        relax_initial_r_center,
        dlgr_per_step,
        relax_r_center_dt,
        relax_v_center,
        relax_initial_v_center,
        dv_per_step,
        relax_v_center_dt,
        relax_initial_l_center,
        dlgl_per_step,
        relax_l_center_dt,
        relax_opacity_factor,
        relax_initial_opacity_factor,
        relax_to_this_opacity_factor,
        d_opacity_factor,
        save_pulse_data_for_model_number,
        profile_model_number,
        stop_if_this_file_exists,
        min_q_for_remove_surface_by_v_surf_div_v_escape,
        max_q_for_remove_surface_by_v_surf_div_v_escape,
        remove_surface_at_cell_k,
        remove_initial_surface_at_cell_k,
        remove_center_set_zero_v_center,
        remove_center_adjust_l_center,
        remove_fallback_at_each_step,
        fallback_check_total_energy,
        remove_fallback_speed_limit,
        pgstar_flag,
        mesa_dir,
        history_columns_file,
        profile_columns_file,
        write_profile_when_terminate,
        filename_for_profile_when_terminate,
        profile_starting_model,
        misc,
        set_tsurf_factor,
        set_initial_tsurf_factor,
        set_to_this_tsurf_factor,
        relax_tsurf_factor,
        relax_initial_tsurf_factor,
        relax_to_this_tsurf_factor,
        dlogtsurf_factor,
        t9_weaklib_full_off,
        t9_weaklib_full_on,
        weaklib_blend_hi_z,
        t9_weaklib_full_off_hi_z,
        t9_weaklib_full_on_hi_z,
        set_max_dt_to_frac_lifetime,
        max_frac_of_lifetime_per_step,
        report_retries,
        first_model_for_timing,
        steps_before_start_timing,
        num_steps_for_garbage_collection,
        report_garbage_collection,
        list_net_reactions,
        show_net_reactions_info,
        show_net_species_info,
        show_eqns_and_vars_names,
        do_special_test,
        relax_angular_momentum_filename,
        remove_fe_core,
        remove_initial_fe_core,
        change_small_net,
        change_initial_small_net,
        new_small_net_name,
    } = val;
    rec.bool(
        &format!("{prefix}.create_pre_ms_model"),
        *create_pre_ms_model,
    );
    rec.f64(&format!("{prefix}.pre_ms_t_c"), *pre_ms_t_c);
    rec.f64(&format!("{prefix}.pre_ms_guess_rho_c"), *pre_ms_guess_rho_c);
    rec.f64(&format!("{prefix}.pre_ms_d_log10_p"), *pre_ms_d_log10_p);
    rec.f64(
        &format!("{prefix}.pre_ms_log_p_surf_limit"),
        *pre_ms_log_p_surf_limit,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_log_t_surf_limit"),
        *pre_ms_log_t_surf_limit,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_log_lum_factor"),
        *pre_ms_log_lum_factor,
    );
    rec.isize(
        &format!("{prefix}.pre_ms_relax_num_steps"),
        *pre_ms_relax_num_steps,
    );
    rec.bool(
        &format!("{prefix}.pre_ms_relax_to_start_radiative_core"),
        *pre_ms_relax_to_start_radiative_core,
    );
    rec.isize(
        &format!("{prefix}.pre_ms_min_steps_before_check_radiative_core"),
        *pre_ms_min_steps_before_check_radiative_core,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_check_radiative_core_start"),
        *pre_ms_check_radiative_core_start,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_check_radiative_core_stop"),
        *pre_ms_check_radiative_core_stop,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_check_radiative_core_lnuc_div_l_limit"),
        *pre_ms_check_radiative_core_lnuc_div_l_limit,
    );
    rec.f64(
        &format!("{prefix}.pre_ms_check_radiative_core_min_mass"),
        *pre_ms_check_radiative_core_min_mass,
    );
    rec.bool(
        &format!("{prefix}.create_initial_model"),
        *create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.radius_in_cm_for_create_initial_model"),
        *radius_in_cm_for_create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.mass_in_gm_for_create_initial_model"),
        *mass_in_gm_for_create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.center_log_p_1st_try_for_create_initial_model"),
        *center_log_p_1st_try_for_create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.entropy_1st_try_for_create_initial_model"),
        *entropy_1st_try_for_create_initial_model,
    );
    rec.isize(
        &format!("{prefix}.max_tries_for_create_initial_model"),
        *max_tries_for_create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.abs_e01_tolerance_for_create_initial_model"),
        *abs_e01_tolerance_for_create_initial_model,
    );
    rec.f64(
        &format!("{prefix}.abs_e02_tolerance_for_create_initial_model"),
        *abs_e02_tolerance_for_create_initial_model,
    );
    rec.isize(
        &format!("{prefix}.initial_model_relax_num_steps"),
        *initial_model_relax_num_steps,
    );
    rec.f64(&format!("{prefix}.initial_model_eps"), *initial_model_eps);
    rec.bool(
        &format!("{prefix}.dump_missing_metals_into_heaviest"),
        *dump_missing_metals_into_heaviest,
    );
    rec.bool(
        &format!("{prefix}.use_other_build_initial_model"),
        *use_other_build_initial_model,
    );
    rec.bool(&format!("{prefix}.create_rsp_model"), *create_rsp_model);
    rec.bool(&format!("{prefix}.load_saved_model"), *load_saved_model);
    rec.str(&format!("{prefix}.saved_model_name"), saved_model_name);
    rec.bool(
        &format!("{prefix}.save_model_when_terminate"),
        *save_model_when_terminate,
    );
    rec.bool(
        &format!("{prefix}.astero_just_call_my_extras_check_model"),
        *astero_just_call_my_extras_check_model,
    );
    rec.str(
        &format!("{prefix}.save_model_filename"),
        save_model_filename,
    );
    rec.isize(&format!("{prefix}.save_model_number"), *save_model_number);
    rec.bool(
        &format!("{prefix}.save_photo_when_terminate"),
        *save_photo_when_terminate,
    );
    rec.str(
        &format!("{prefix}.save_photo_filename"),
        save_photo_filename,
    );
    rec.isize(&format!("{prefix}.save_photo_number"), *save_photo_number);
    rec.bool(
        &format!("{prefix}.save_pulse_data_when_terminate"),
        *save_pulse_data_when_terminate,
    );
    rec.bool(
        &format!("{prefix}.show_retry_counts_when_terminate"),
        *show_retry_counts_when_terminate,
    );
    rec.bool(
        &format!("{prefix}.show_timestep_limit_counts_when_terminate"),
        *show_timestep_limit_counts_when_terminate,
    );
    rec.bool(
        &format!("{prefix}.show_log_description_at_start"),
        *show_log_description_at_start,
    );
    rec.bool(
        &format!("{prefix}.pause_before_terminate"),
        *pause_before_terminate,
    );
    rec.str(
        &format!("{prefix}.save_pulse_data_filename"),
        save_pulse_data_filename,
    );
    rec.str(&format!("{prefix}.pulse_data_format"), pulse_data_format);
    rec.bool(
        &format!("{prefix}.save_stella_data_when_terminate"),
        *save_stella_data_when_terminate,
    );
    rec.str(
        &format!("{prefix}.save_stella_data_filename"),
        save_stella_data_filename,
    );
    rec.str(&format!("{prefix}.net_name"), net_name);
    rec.bool(&format!("{prefix}.change_net"), *change_net);
    rec.bool(&format!("{prefix}.change_initial_net"), *change_initial_net);
    rec.str(&format!("{prefix}.new_net_name"), new_net_name);
    rec.bool(&format!("{prefix}.auto_extend_net"), *auto_extend_net);
    rec.bool(
        &format!("{prefix}.adjust_abundances_for_new_isos"),
        *adjust_abundances_for_new_isos,
    );
    rec.bool(
        &format!("{prefix}.enable_adaptive_network"),
        *enable_adaptive_network,
    );
    rec.f64(&format!("{prefix}.min_x_for_keep"), *min_x_for_keep);
    rec.f64(&format!("{prefix}.min_x_for_n"), *min_x_for_n);
    rec.f64(&format!("{prefix}.min_x_for_add"), *min_x_for_add);
    rec.f64(&format!("{prefix}.max_z_for_add"), *max_z_for_add);
    rec.f64(&format!("{prefix}.max_n_for_add"), *max_n_for_add);
    rec.f64(&format!("{prefix}.max_a_for_add"), *max_a_for_add);
    rec.str(&format!("{prefix}.h_he_net"), h_he_net);
    rec.str(&format!("{prefix}.co_net"), co_net);
    rec.str(&format!("{prefix}.adv_net"), adv_net);
    rec.usize(
        &format!("{prefix}.num_special_rate_factors"),
        *num_special_rate_factors,
    );
    rec.slice_str(
        &format!("{prefix}.reaction_for_special_factor"),
        reaction_for_special_factor,
    );
    rec.slice_f64(
        &format!("{prefix}.special_rate_factor"),
        special_rate_factor,
    );
    rec.slice_str(
        &format!("{prefix}.filename_of_special_rate"),
        filename_of_special_rate,
    );
    rec.bool(&format!("{prefix}.use_3a_fl87"), *use_3a_fl87);
    rec.bool(
        &format!("{prefix}.use_suzuki_weak_rates"),
        *use_suzuki_weak_rates,
    );
    rec.bool(
        &format!("{prefix}.use_special_weak_rates"),
        *use_special_weak_rates,
    );
    rec.str(
        &format!("{prefix}.special_weak_states_file"),
        special_weak_states_file,
    );
    rec.str(
        &format!("{prefix}.special_weak_transitions_file"),
        special_weak_transitions_file,
    );
    rec.str(
        &format!("{prefix}.ion_coulomb_corrections"),
        ion_coulomb_corrections,
    );
    rec.str(
        &format!("{prefix}.electron_coulomb_corrections"),
        electron_coulomb_corrections,
    );
    rec.str(&format!("{prefix}.rate_tables_dir"), rate_tables_dir);
    rec.str(&format!("{prefix}.rate_cache_suffix"), rate_cache_suffix);
    rec.bool(&format!("{prefix}.change_v_flag"), *change_v_flag);
    rec.bool(
        &format!("{prefix}.change_initial_v_flag"),
        *change_initial_v_flag,
    );
    rec.bool(&format!("{prefix}.new_v_flag"), *new_v_flag);
    rec.bool(&format!("{prefix}.change_u_flag"), *change_u_flag);
    rec.bool(
        &format!("{prefix}.change_initial_u_flag"),
        *change_initial_u_flag,
    );
    rec.bool(&format!("{prefix}.new_u_flag"), *new_u_flag);
    rec.bool(
        &format!("{prefix}.change_rotation_flag"),
        *change_rotation_flag,
    );
    rec.bool(
        &format!("{prefix}.change_initial_rotation_flag"),
        *change_initial_rotation_flag,
    );
    rec.bool(&format!("{prefix}.new_rotation_flag"), *new_rotation_flag);
    rec.bool(
        &format!("{prefix}.change_d_omega_flag"),
        *change_d_omega_flag,
    );
    rec.bool(
        &format!("{prefix}.change_initial_d_omega_flag"),
        *change_initial_d_omega_flag,
    );
    rec.bool(&format!("{prefix}.new_d_omega_flag"), *new_d_omega_flag);
    rec.bool(
        &format!("{prefix}.change_am_nu_rot_flag"),
        *change_am_nu_rot_flag,
    );
    rec.bool(
        &format!("{prefix}.change_initial_am_nu_rot_flag"),
        *change_initial_am_nu_rot_flag,
    );
    rec.bool(&format!("{prefix}.new_am_nu_rot_flag"), *new_am_nu_rot_flag);
    rec.bool(
        &format!("{prefix}.use_d_omega_for_am_nu_rot"),
        *use_d_omega_for_am_nu_rot,
    );
    rec.bool(&format!("{prefix}.set_omega"), *set_omega);
    rec.bool(&format!("{prefix}.set_initial_omega"), *set_initial_omega);
    rec.f64(&format!("{prefix}.new_omega"), *new_omega);
    rec.bool(
        &format!("{prefix}.set_omega_div_omega_crit"),
        *set_omega_div_omega_crit,
    );
    rec.bool(
        &format!("{prefix}.set_initial_omega_div_omega_crit"),
        *set_initial_omega_div_omega_crit,
    );
    rec.f64(
        &format!("{prefix}.new_omega_div_omega_crit"),
        *new_omega_div_omega_crit,
    );
    rec.bool(
        &format!("{prefix}.set_surface_rotation_v"),
        *set_surface_rotation_v,
    );
    rec.bool(
        &format!("{prefix}.set_initial_surface_rotation_v"),
        *set_initial_surface_rotation_v,
    );
    rec.f64(
        &format!("{prefix}.new_surface_rotation_v"),
        *new_surface_rotation_v,
    );
    rec.bool(&format!("{prefix}.relax_omega"), *relax_omega);
    rec.bool(
        &format!("{prefix}.relax_initial_omega"),
        *relax_initial_omega,
    );
    rec.bool(
        &format!("{prefix}.relax_omega_div_omega_crit"),
        *relax_omega_div_omega_crit,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_omega_div_omega_crit"),
        *relax_initial_omega_div_omega_crit,
    );
    rec.bool(
        &format!("{prefix}.relax_surface_rotation_v"),
        *relax_surface_rotation_v,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_surface_rotation_v"),
        *relax_initial_surface_rotation_v,
    );
    rec.isize(
        &format!("{prefix}.num_steps_to_relax_rotation"),
        *num_steps_to_relax_rotation,
    );
    rec.f64(
        &format!("{prefix}.relax_omega_max_yrs_dt"),
        *relax_omega_max_yrs_dt,
    );
    rec.isize(
        &format!("{prefix}.set_near_zams_omega_steps"),
        *set_near_zams_omega_steps,
    );
    rec.isize(
        &format!("{prefix}.set_near_zams_omega_div_omega_crit_steps"),
        *set_near_zams_omega_div_omega_crit_steps,
    );
    rec.isize(
        &format!("{prefix}.set_near_zams_surface_rotation_v_steps"),
        *set_near_zams_surface_rotation_v_steps,
    );
    rec.isize(
        &format!("{prefix}.set_omega_step_limit"),
        *set_omega_step_limit,
    );
    rec.isize(
        &format!("{prefix}.set_omega_div_omega_crit_step_limit"),
        *set_omega_div_omega_crit_step_limit,
    );
    rec.isize(
        &format!("{prefix}.set_surf_rotation_v_step_limit"),
        *set_surf_rotation_v_step_limit,
    );
    rec.bool(
        &format!("{prefix}.near_zams_relax_omega"),
        *near_zams_relax_omega,
    );
    rec.bool(
        &format!("{prefix}.near_zams_relax_omega_div_omega_crit"),
        *near_zams_relax_omega_div_omega_crit,
    );
    rec.bool(
        &format!("{prefix}.near_zams_relax_initial_surface_rotation_v"),
        *near_zams_relax_initial_surface_rotation_v,
    );
    rec.bool(
        &format!("{prefix}.adjust_tau_factor_to_surf_density"),
        *adjust_tau_factor_to_surf_density,
    );
    rec.f64(
        &format!("{prefix}.base_for_adjust_tau_factor_to_surf_density"),
        *base_for_adjust_tau_factor_to_surf_density,
    );
    rec.f64(
        &format!("{prefix}.set_tau_factor_after_core_he_burn"),
        *set_tau_factor_after_core_he_burn,
    );
    rec.f64(
        &format!("{prefix}.set_tau_factor_after_core_c_burn"),
        *set_tau_factor_after_core_c_burn,
    );
    rec.f64(
        &format!("{prefix}.relax_tau_factor_after_core_he_burn"),
        *relax_tau_factor_after_core_he_burn,
    );
    rec.f64(
        &format!("{prefix}.relax_tau_factor_after_core_c_burn"),
        *relax_tau_factor_after_core_c_burn,
    );
    rec.bool(&format!("{prefix}.set_initial_age"), *set_initial_age);
    rec.f64(&format!("{prefix}.initial_age"), *initial_age);
    rec.bool(
        &format!("{prefix}.set_initial_model_number"),
        *set_initial_model_number,
    );
    rec.usize(
        &format!("{prefix}.initial_model_number"),
        *initial_model_number,
    );
    rec.bool(
        &format!("{prefix}.set_initial_number_retries"),
        *set_initial_number_retries,
    );
    rec.usize(
        &format!("{prefix}.initial_number_retries"),
        *initial_number_retries,
    );
    rec.bool(&format!("{prefix}.set_initial_dt"), *set_initial_dt);
    rec.bool(&format!("{prefix}.limit_initial_dt"), *limit_initial_dt);
    rec.f64(
        &format!("{prefix}.years_for_initial_dt"),
        *years_for_initial_dt,
    );
    rec.f64(
        &format!("{prefix}.seconds_for_initial_dt"),
        *seconds_for_initial_dt,
    );
    rec.bool(
        &format!("{prefix}.set_initial_cumulative_energy_error"),
        *set_initial_cumulative_energy_error,
    );
    rec.bool(
        &format!("{prefix}.set_cumulative_energy_error"),
        *set_cumulative_energy_error,
    );
    rec.i64(
        &format!("{prefix}.set_cumulative_energy_error_at_step"),
        *set_cumulative_energy_error_at_step,
    );
    rec.f64(
        &format!(
            "{prefix}.set_cumulative_energy_error_each_step_if_age_less_than"
        ),
        *set_cumulative_energy_error_each_step_if_age_less_than,
    );
    rec.f64(
        &format!("{prefix}.new_cumulative_energy_error"),
        *new_cumulative_energy_error,
    );
    rec.bool(
        &format!("{prefix}.set_cumulative_energy_error_each_relax"),
        *set_cumulative_energy_error_each_relax,
    );
    rec.bool(
        &format!("{prefix}.set_uniform_initial_composition"),
        *set_uniform_initial_composition,
    );
    rec.f64(&format!("{prefix}.initial_h1"), *initial_h1);
    rec.f64(&format!("{prefix}.initial_h2"), *initial_h2);
    rec.f64(&format!("{prefix}.initial_he3"), *initial_he3);
    rec.f64(&format!("{prefix}.initial_he4"), *initial_he4);
    rec.i64(
        &format!("{prefix}.initial_zfracs"),
        i64::from(*initial_zfracs),
    );
    rec.bool(&format!("{prefix}.relax_mass"), *relax_mass);
    rec.bool(&format!("{prefix}.relax_initial_mass"), *relax_initial_mass);
    rec.bool(&format!("{prefix}.relax_mass_scale"), *relax_mass_scale);
    rec.bool(
        &format!("{prefix}.relax_initial_mass_scale"),
        *relax_initial_mass_scale,
    );
    rec.f64(&format!("{prefix}.new_mass"), *new_mass);
    rec.f64(&format!("{prefix}.lg_max_abs_mdot"), *lg_max_abs_mdot);
    rec.f64(&format!("{prefix}.dlgm_per_step"), *dlgm_per_step);
    rec.f64(
        &format!("{prefix}.change_mass_years_for_dt"),
        *change_mass_years_for_dt,
    );
    rec.bool(&format!("{prefix}.relax_z"), *relax_z);
    rec.bool(&format!("{prefix}.relax_initial_z"), *relax_initial_z);
    rec.bool(&format!("{prefix}.change_z"), *change_z);
    rec.bool(&format!("{prefix}.change_initial_z"), *change_initial_z);
    rec.f64(&format!("{prefix}.relax_z_minq"), *relax_z_minq);
    rec.f64(&format!("{prefix}.relax_z_maxq"), *relax_z_maxq);
    rec.f64(&format!("{prefix}.new_z"), *new_z);
    rec.bool(&format!("{prefix}.relax_y"), *relax_y);
    rec.bool(&format!("{prefix}.relax_initial_y"), *relax_initial_y);
    rec.bool(&format!("{prefix}.change_y"), *change_y);
    rec.bool(&format!("{prefix}.change_initial_y"), *change_initial_y);
    rec.f64(&format!("{prefix}.relax_y_minq"), *relax_y_minq);
    rec.f64(&format!("{prefix}.relax_y_maxq"), *relax_y_maxq);
    rec.f64(&format!("{prefix}.new_y"), *new_y);
    rec.bool(
        &format!("{prefix}.relax_initial_composition"),
        *relax_initial_composition,
    );
    rec.usize(
        &format!("{prefix}.num_steps_to_relax_composition"),
        *num_steps_to_relax_composition,
    );
    rec.str(
        &format!("{prefix}.relax_composition_filename"),
        relax_composition_filename,
    );
    rec.f64(
        &format!("{prefix}.timescale_for_relax_composition"),
        *timescale_for_relax_composition,
    );
    rec.bool(&format!("{prefix}.set_tau_factor"), *set_tau_factor);
    rec.bool(
        &format!("{prefix}.set_initial_tau_factor"),
        *set_initial_tau_factor,
    );
    rec.f64(
        &format!("{prefix}.set_to_this_tau_factor"),
        *set_to_this_tau_factor,
    );
    rec.bool(&format!("{prefix}.relax_tau_factor"), *relax_tau_factor);
    rec.bool(
        &format!("{prefix}.relax_initial_tau_factor"),
        *relax_initial_tau_factor,
    );
    rec.f64(
        &format!("{prefix}.relax_to_this_tau_factor"),
        *relax_to_this_tau_factor,
    );
    rec.f64(&format!("{prefix}.dlogtau_factor"), *dlogtau_factor);
    rec.bool(&format!("{prefix}.relax_core"), *relax_core);
    rec.bool(&format!("{prefix}.relax_initial_core"), *relax_initial_core);
    rec.bool(&format!("{prefix}.relax_m_center"), *relax_m_center);
    rec.bool(
        &format!("{prefix}.relax_initial_m_center"),
        *relax_initial_m_center,
    );
    rec.f64(&format!("{prefix}.new_core_mass"), *new_core_mass);
    rec.f64(
        &format!("{prefix}.dlg_core_mass_per_step"),
        *dlg_core_mass_per_step,
    );
    rec.f64(
        &format!("{prefix}.relax_core_years_for_dt"),
        *relax_core_years_for_dt,
    );
    rec.f64(&format!("{prefix}.relax_m_center_dt"), *relax_m_center_dt);
    rec.f64(&format!("{prefix}.core_avg_rho"), *core_avg_rho);
    rec.f64(&format!("{prefix}.core_avg_eps"), *core_avg_eps);
    rec.bool(&format!("{prefix}.relax_r_center"), *relax_r_center);
    rec.f64(&format!("{prefix}.new_r_center"), *new_r_center);
    rec.bool(&format!("{prefix}.relax_l_center"), *relax_l_center);
    rec.f64(&format!("{prefix}.new_l_center"), *new_l_center);
    rec.bool(&format!("{prefix}.relax_irradiation"), *relax_irradiation);
    rec.bool(
        &format!("{prefix}.relax_initial_irradiation"),
        *relax_initial_irradiation,
    );
    rec.i64(
        &format!("{prefix}.relax_irradiation_min_steps"),
        *relax_irradiation_min_steps,
    );
    rec.f64(
        &format!("{prefix}.relax_irradiation_max_yrs_dt"),
        *relax_irradiation_max_yrs_dt,
    );
    rec.f64(
        &format!("{prefix}.new_irradiation_flux"),
        *new_irradiation_flux,
    );
    rec.f64(
        &format!("{prefix}.column_depth_for_irradiation"),
        *column_depth_for_irradiation,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_to_xaccrete"),
        *relax_initial_to_xaccrete,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_mass_to_remove_h_env"),
        *relax_initial_mass_to_remove_h_env,
    );
    rec.bool(
        &format!("{prefix}.relax_mass_to_remove_h_env"),
        *relax_mass_to_remove_h_env,
    );
    rec.f64(
        &format!("{prefix}.extra_mass_retained_by_remove_h_env"),
        *extra_mass_retained_by_remove_h_env,
    );
    rec.bool(
        &format!("{prefix}.remove_surface_by_relax_to_star_cut"),
        *remove_surface_by_relax_to_star_cut,
    );
    rec.bool(
        &format!("{prefix}.remove_surface_do_jrot"),
        *remove_surface_do_jrot,
    );
    rec.bool(
        &format!("{prefix}.remove_surface_do_entropy"),
        *remove_surface_do_entropy,
    );
    rec.bool(
        &format!("{prefix}.remove_surface_turn_off_energy_sources_and_sinks"),
        *remove_surface_turn_off_energy_sources_and_sinks,
    );
    rec.bool(&format!("{prefix}.set_v_center"), *set_v_center);
    rec.bool(
        &format!("{prefix}.set_initial_v_center"),
        *set_initial_v_center,
    );
    rec.f64(&format!("{prefix}.new_v_center"), *new_v_center);
    rec.bool(&format!("{prefix}.set_l_center"), *set_l_center);
    rec.bool(
        &format!("{prefix}.set_initial_l_center"),
        *set_initial_l_center,
    );
    rec.bool(&format!("{prefix}.set_irradiation"), *set_irradiation);
    rec.bool(
        &format!("{prefix}.set_initial_irradiation"),
        *set_initial_irradiation,
    );
    rec.f64(
        &format!("{prefix}.set_to_this_irrad_flux"),
        *set_to_this_irrad_flux,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_angular_momentum"),
        *relax_initial_angular_momentum,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_entropy"),
        *relax_initial_entropy,
    );
    rec.str(
        &format!("{prefix}.relax_entropy_filename"),
        relax_entropy_filename,
    );
    rec.str(
        &format!("{prefix}.get_entropy_for_relax_from_eos"),
        get_entropy_for_relax_from_eos,
    );
    rec.usize(
        &format!("{prefix}.max_steps_to_relax_entropy"),
        *max_steps_to_relax_entropy,
    );
    rec.f64(
        &format!("{prefix}.timescale_for_relax_entropy"),
        *timescale_for_relax_entropy,
    );
    rec.f64(
        &format!("{prefix}.max_dt_for_relax_entropy"),
        *max_dt_for_relax_entropy,
    );
    rec.f64(
        &format!("{prefix}.num_timescales_for_relax_entropy"),
        *num_timescales_for_relax_entropy,
    );
    rec.usize(
        &format!("{prefix}.max_steps_to_relax_angular_momentum"),
        *max_steps_to_relax_angular_momentum,
    );
    rec.f64(
        &format!("{prefix}.timescale_for_relax_angular_momentum"),
        *timescale_for_relax_angular_momentum,
    );
    rec.f64(
        &format!("{prefix}.max_dt_for_relax_angular_momentum"),
        *max_dt_for_relax_angular_momentum,
    );
    rec.f64(
        &format!("{prefix}.num_timescales_for_relax_angular_momentum"),
        *num_timescales_for_relax_angular_momentum,
    );
    rec.bool(
        &format!("{prefix}.relax_angular_momentum_constant_omega_center"),
        *relax_angular_momentum_constant_omega_center,
    );
    rec.bool(&format!("{prefix}.change_rti_flag"), *change_rti_flag);
    rec.bool(
        &format!("{prefix}.change_initial_rti_flag"),
        *change_initial_rti_flag,
    );
    rec.bool(&format!("{prefix}.new_rti_flag"), *new_rti_flag);
    rec.bool(
        &format!("{prefix}.change_w_div_wc_flag"),
        *change_w_div_wc_flag,
    );
    rec.bool(
        &format!("{prefix}.change_initial_w_div_wc_flag"),
        *change_initial_w_div_wc_flag,
    );
    rec.bool(&format!("{prefix}.new_w_div_wc_flag"), *new_w_div_wc_flag);
    rec.bool(&format!("{prefix}.change_j_rot_flag"), *change_j_rot_flag);
    rec.bool(
        &format!("{prefix}.change_initial_j_rot_flag"),
        *change_initial_j_rot_flag,
    );
    rec.bool(&format!("{prefix}.new_j_rot_flag"), *new_j_rot_flag);
    rec.bool(
        &format!("{prefix}.use_w_div_wc_flag_with_rotation"),
        *use_w_div_wc_flag_with_rotation,
    );
    rec.bool(
        &format!("{prefix}.use_j_rot_flag_with_rotation"),
        *use_j_rot_flag_with_rotation,
    );
    rec.slice_str(
        &format!("{prefix}.required_termination_code_string"),
        required_termination_code_string,
    );
    rec.isize(
        &format!("{prefix}.steps_to_take_before_terminate"),
        *steps_to_take_before_terminate,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_temperature"),
        *remove_initial_center_by_temperature,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_entropy"),
        *remove_initial_center_by_entropy,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_entropy"),
        *remove_center_by_entropy,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_temperature"),
        *remove_center_by_temperature,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_mass_fraction_q"),
        *remove_center_by_mass_fraction_q,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_delta_mass_gm"),
        *remove_center_by_delta_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_delta_mass_msun"),
        *remove_center_by_delta_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_mass_gm"),
        *remove_center_by_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_mass_msun"),
        *remove_center_by_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_radius_cm"),
        *remove_center_by_radius_cm,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_radius_rsun"),
        *remove_center_by_radius_rsun,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_he4"),
        *remove_center_by_he4,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_c12_o16"),
        *remove_center_by_c12_o16,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_si28"),
        *remove_center_by_si28,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_ye"),
        *remove_center_by_ye,
    );
    rec.f64(
        &format!("{prefix}.remove_center_by_infall_kms"),
        *remove_center_by_infall_kms,
    );
    rec.f64(
        &format!("{prefix}.remove_center_to_reduce_co56_ni56"),
        *remove_center_to_reduce_co56_ni56,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_mass_fraction_q"),
        *remove_initial_center_by_mass_fraction_q,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_delta_mass_gm"),
        *remove_initial_center_by_delta_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_delta_mass_msun"),
        *remove_initial_center_by_delta_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_mass_gm"),
        *remove_initial_center_by_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_mass_msun"),
        *remove_initial_center_by_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_radius_cm"),
        *remove_initial_center_by_radius_cm,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_radius_rsun"),
        *remove_initial_center_by_radius_rsun,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_he4"),
        *remove_initial_center_by_he4,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_c12_o16"),
        *remove_initial_center_by_c12_o16,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_si28"),
        *remove_initial_center_by_si28,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_ye"),
        *remove_initial_center_by_ye,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_by_infall_kms"),
        *remove_initial_center_by_infall_kms,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_center_to_reduce_co56_ni56"),
        *remove_initial_center_to_reduce_co56_ni56,
    );
    rec.i64(
        &format!("{prefix}.remove_center_at_cell_k"),
        *remove_center_at_cell_k,
    );
    rec.i64(
        &format!("{prefix}.remove_initial_center_at_cell_k"),
        *remove_initial_center_at_cell_k,
    );
    rec.bool(
        &format!("{prefix}.remove_center_at_inner_max_abs_v"),
        *remove_center_at_inner_max_abs_v,
    );
    rec.bool(
        &format!("{prefix}.remove_initial_center_at_inner_max_abs_v"),
        *remove_initial_center_at_inner_max_abs_v,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_at_he_core_boundary"),
        *remove_surface_at_he_core_boundary,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_optical_depth"),
        *remove_surface_by_optical_depth,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_density"),
        *remove_surface_by_density,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_pressure"),
        *remove_surface_by_pressure,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_mass_fraction_q"),
        *remove_surface_by_mass_fraction_q,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_mass_gm"),
        *remove_surface_by_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_mass_msun"),
        *remove_surface_by_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_radius_cm"),
        *remove_surface_by_radius_cm,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_radius_rsun"),
        *remove_surface_by_radius_rsun,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_v_surf_km_s"),
        *remove_surface_by_v_surf_km_s,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_v_surf_div_cs"),
        *remove_surface_by_v_surf_div_cs,
    );
    rec.f64(
        &format!("{prefix}.remove_surface_by_v_surf_div_v_escape"),
        *remove_surface_by_v_surf_div_v_escape,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_at_he_core_boundary"),
        *remove_initial_surface_at_he_core_boundary,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_optical_depth"),
        *remove_initial_surface_by_optical_depth,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_density"),
        *remove_initial_surface_by_density,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_pressure"),
        *remove_initial_surface_by_pressure,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_mass_fraction_q"),
        *remove_initial_surface_by_mass_fraction_q,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_mass_gm"),
        *remove_initial_surface_by_mass_gm,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_mass_msun"),
        *remove_initial_surface_by_mass_msun,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_radius_cm"),
        *remove_initial_surface_by_radius_cm,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_radius_rsun"),
        *remove_initial_surface_by_radius_rsun,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_v_surf_km_s"),
        *remove_initial_surface_by_v_surf_km_s,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_v_surf_div_cs"),
        *remove_initial_surface_by_v_surf_div_cs,
    );
    rec.f64(
        &format!("{prefix}.remove_initial_surface_by_v_surf_div_v_escape"),
        *remove_initial_surface_by_v_surf_div_v_escape,
    );
    rec.bool(
        &format!("{prefix}.set_to_xa_for_accretion"),
        *set_to_xa_for_accretion,
    );
    rec.bool(
        &format!("{prefix}.set_initial_to_xa_for_accretion"),
        *set_initial_to_xa_for_accretion,
    );
    rec.i64(&format!("{prefix}.set_nzlo"), *set_nzlo);
    rec.i64(&format!("{prefix}.set_nzhi"), *set_nzhi);
    rec.bool(
        &format!("{prefix}.set_uniform_xa_from_file"),
        *set_uniform_xa_from_file,
    );
    rec.bool(
        &format!("{prefix}.set_uniform_initial_xa_from_file"),
        *set_uniform_initial_xa_from_file,
    );
    rec.str(
        &format!("{prefix}.file_for_uniform_xa"),
        file_for_uniform_xa,
    );
    rec.bool(&format!("{prefix}.mix_section"), *mix_section);
    rec.bool(
        &format!("{prefix}.mix_initial_section"),
        *mix_initial_section,
    );
    rec.i64(&format!("{prefix}.mix_section_nzlo"), *mix_section_nzlo);
    rec.i64(&format!("{prefix}.mix_section_nzhi"), *mix_section_nzhi);
    rec.f64(
        &format!("{prefix}.mix_envelope_down_to_t"),
        *mix_envelope_down_to_t,
    );
    rec.f64(
        &format!("{prefix}.mix_initial_envelope_down_to_t"),
        *mix_initial_envelope_down_to_t,
    );
    rec.bool(&format!("{prefix}.zero_alpha_rti"), *zero_alpha_rti);
    rec.bool(
        &format!("{prefix}.zero_initial_alpha_rti"),
        *zero_initial_alpha_rti,
    );
    rec.bool(&format!("{prefix}.set_abundance"), *set_abundance);
    rec.bool(
        &format!("{prefix}.set_initial_abundance"),
        *set_initial_abundance,
    );
    rec.str(&format!("{prefix}.chem_name"), chem_name);
    rec.f64(&format!("{prefix}.new_frac"), *new_frac);
    rec.i64(&format!("{prefix}.set_abundance_nzlo"), *set_abundance_nzlo);
    rec.i64(&format!("{prefix}.set_abundance_nzhi"), *set_abundance_nzhi);
    rec.bool(&format!("{prefix}.replace_element"), *replace_element);
    rec.bool(
        &format!("{prefix}.replace_initial_element"),
        *replace_initial_element,
    );
    rec.str(&format!("{prefix}.chem_name1"), chem_name1);
    rec.str(&format!("{prefix}.chem_name2"), chem_name2);
    rec.i64(
        &format!("{prefix}.replace_element_nzlo"),
        *replace_element_nzlo,
    );
    rec.i64(
        &format!("{prefix}.replace_element_nzhi"),
        *replace_element_nzhi,
    );
    rec.str(&format!("{prefix}.echo_at_start"), echo_at_start);
    rec.str(&format!("{prefix}.echo_at_end"), echo_at_end);
    rec.f64(
        &format!("{prefix}.limit_center_logp_at_each_step"),
        *limit_center_logp_at_each_step,
    );
    rec.f64(
        &format!("{prefix}.remove_center_logrho_limit"),
        *remove_center_logrho_limit,
    );
    rec.f64(
        &format!("{prefix}.center_ye_limit_for_v_flag"),
        *center_ye_limit_for_v_flag,
    );
    rec.bool(
        &format!("{prefix}.report_mass_not_fe56"),
        *report_mass_not_fe56,
    );
    rec.f64(&format!("{prefix}.report_cell_for_xm"), *report_cell_for_xm);
    rec.bool(
        &format!("{prefix}.relax_dxdt_nuc_factor"),
        *relax_dxdt_nuc_factor,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_dxdt_nuc_factor"),
        *relax_initial_dxdt_nuc_factor,
    );
    rec.f64(
        &format!("{prefix}.new_dxdt_nuc_factor"),
        *new_dxdt_nuc_factor,
    );
    rec.f64(
        &format!("{prefix}.dxdt_nuc_factor_multiplier"),
        *dxdt_nuc_factor_multiplier,
    );
    rec.bool(
        &format!("{prefix}.relax_eps_nuc_factor"),
        *relax_eps_nuc_factor,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_eps_nuc_factor"),
        *relax_initial_eps_nuc_factor,
    );
    rec.f64(&format!("{prefix}.new_eps_nuc_factor"), *new_eps_nuc_factor);
    rec.f64(
        &format!("{prefix}.eps_nuc_factor_multiplier"),
        *eps_nuc_factor_multiplier,
    );
    rec.bool(&format!("{prefix}.relax_opacity_max"), *relax_opacity_max);
    rec.bool(
        &format!("{prefix}.relax_initial_opacity_max"),
        *relax_initial_opacity_max,
    );
    rec.f64(&format!("{prefix}.new_opacity_max"), *new_opacity_max);
    rec.f64(
        &format!("{prefix}.opacity_max_multiplier"),
        *opacity_max_multiplier,
    );
    rec.bool(&format!("{prefix}.relax_max_surf_dq"), *relax_max_surf_dq);
    rec.bool(
        &format!("{prefix}.relax_initial_max_surf_dq"),
        *relax_initial_max_surf_dq,
    );
    rec.f64(&format!("{prefix}.new_max_surf_dq"), *new_max_surf_dq);
    rec.f64(
        &format!("{prefix}.max_surf_dq_multiplier"),
        *max_surf_dq_multiplier,
    );
    rec.bool(&format!("{prefix}.relax_mass_change"), *relax_mass_change);
    rec.bool(
        &format!("{prefix}.relax_initial_mass_change"),
        *relax_initial_mass_change,
    );
    rec.i64(
        &format!("{prefix}.relax_mass_change_min_steps"),
        *relax_mass_change_min_steps,
    );
    rec.f64(
        &format!("{prefix}.relax_mass_change_max_yrs_dt"),
        *relax_mass_change_max_yrs_dt,
    );
    rec.f64(
        &format!("{prefix}.relax_mass_change_init_mdot"),
        *relax_mass_change_init_mdot,
    );
    rec.f64(
        &format!("{prefix}.relax_mass_change_final_mdot"),
        *relax_mass_change_final_mdot,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_r_center"),
        *relax_initial_r_center,
    );
    rec.f64(&format!("{prefix}.dlgr_per_step"), *dlgr_per_step);
    rec.f64(&format!("{prefix}.relax_r_center_dt"), *relax_r_center_dt);
    rec.bool(&format!("{prefix}.relax_v_center"), *relax_v_center);
    rec.bool(
        &format!("{prefix}.relax_initial_v_center"),
        *relax_initial_v_center,
    );
    rec.f64(&format!("{prefix}.dv_per_step"), *dv_per_step);
    rec.f64(&format!("{prefix}.relax_v_center_dt"), *relax_v_center_dt);
    rec.bool(
        &format!("{prefix}.relax_initial_l_center"),
        *relax_initial_l_center,
    );
    rec.f64(&format!("{prefix}.dlgl_per_step"), *dlgl_per_step);
    rec.f64(&format!("{prefix}.relax_l_center_dt"), *relax_l_center_dt);
    rec.bool(
        &format!("{prefix}.relax_opacity_factor"),
        *relax_opacity_factor,
    );
    rec.bool(
        &format!("{prefix}.relax_initial_opacity_factor"),
        *relax_initial_opacity_factor,
    );
    rec.f64(
        &format!("{prefix}.relax_to_this_opacity_factor"),
        *relax_to_this_opacity_factor,
    );
    rec.f64(&format!("{prefix}.d_opacity_factor"), *d_opacity_factor);
    rec.i64(
        &format!("{prefix}.save_pulse_data_for_model_number"),
        *save_pulse_data_for_model_number,
    );
    rec.i64(
        &format!("{prefix}.profile_model_number"),
        *profile_model_number,
    );
    rec.str(
        &format!("{prefix}.stop_if_this_file_exists"),
        stop_if_this_file_exists,
    );
    rec.f64(
        &format!("{prefix}.min_q_for_remove_surface_by_v_surf_div_v_escape"),
        *min_q_for_remove_surface_by_v_surf_div_v_escape,
    );
    rec.f64(
        &format!("{prefix}.max_q_for_remove_surface_by_v_surf_div_v_escape"),
        *max_q_for_remove_surface_by_v_surf_div_v_escape,
    );
    rec.i64(
        &format!("{prefix}.remove_surface_at_cell_k"),
        *remove_surface_at_cell_k,
    );
    rec.i64(
        &format!("{prefix}.remove_initial_surface_at_cell_k"),
        *remove_initial_surface_at_cell_k,
    );
    rec.bool(
        &format!("{prefix}.remove_center_set_zero_v_center"),
        *remove_center_set_zero_v_center,
    );
    rec.bool(
        &format!("{prefix}.remove_center_adjust_l_center"),
        *remove_center_adjust_l_center,
    );
    rec.bool(
        &format!("{prefix}.remove_fallback_at_each_step"),
        *remove_fallback_at_each_step,
    );
    rec.bool(
        &format!("{prefix}.fallback_check_total_energy"),
        *fallback_check_total_energy,
    );
    rec.f64(
        &format!("{prefix}.remove_fallback_speed_limit"),
        *remove_fallback_speed_limit,
    );
    rec.bool(&format!("{prefix}.pgstar_flag"), *pgstar_flag);
    rec.str(&format!("{prefix}.mesa_dir"), mesa_dir);
    rec.str(
        &format!("{prefix}.history_columns_file"),
        history_columns_file,
    );
    rec.str(
        &format!("{prefix}.profile_columns_file"),
        profile_columns_file,
    );
    rec.bool(
        &format!("{prefix}.write_profile_when_terminate"),
        *write_profile_when_terminate,
    );
    rec.str(
        &format!("{prefix}.filename_for_profile_when_terminate"),
        filename_for_profile_when_terminate,
    );
    rec.bool(
        &format!("{prefix}.profile_starting_model"),
        *profile_starting_model,
    );
    rec_star_job_misc(misc, &format!("{prefix}.misc"), rec);
    rec.bool(&format!("{prefix}.set_tsurf_factor"), *set_tsurf_factor);
    rec.bool(
        &format!("{prefix}.set_initial_tsurf_factor"),
        *set_initial_tsurf_factor,
    );
    rec.f64(
        &format!("{prefix}.set_to_this_tsurf_factor"),
        *set_to_this_tsurf_factor,
    );
    rec.bool(&format!("{prefix}.relax_tsurf_factor"), *relax_tsurf_factor);
    rec.bool(
        &format!("{prefix}.relax_initial_tsurf_factor"),
        *relax_initial_tsurf_factor,
    );
    rec.f64(
        &format!("{prefix}.relax_to_this_tsurf_factor"),
        *relax_to_this_tsurf_factor,
    );
    rec.f64(&format!("{prefix}.dlogtsurf_factor"), *dlogtsurf_factor);
    rec.f64(
        &format!("{prefix}.t9_weaklib_full_off"),
        *t9_weaklib_full_off,
    );
    rec.f64(&format!("{prefix}.t9_weaklib_full_on"), *t9_weaklib_full_on);
    rec.i64(&format!("{prefix}.weaklib_blend_hi_z"), *weaklib_blend_hi_z);
    rec.f64(
        &format!("{prefix}.t9_weaklib_full_off_hi_z"),
        *t9_weaklib_full_off_hi_z,
    );
    rec.f64(
        &format!("{prefix}.t9_weaklib_full_on_hi_z"),
        *t9_weaklib_full_on_hi_z,
    );
    rec.bool(
        &format!("{prefix}.set_max_dt_to_frac_lifetime"),
        *set_max_dt_to_frac_lifetime,
    );
    rec.f64(
        &format!("{prefix}.max_frac_of_lifetime_per_step"),
        *max_frac_of_lifetime_per_step,
    );
    rec.bool(&format!("{prefix}.report_retries"), *report_retries);
    rec.i64(
        &format!("{prefix}.first_model_for_timing"),
        *first_model_for_timing,
    );
    rec.i64(
        &format!("{prefix}.steps_before_start_timing"),
        *steps_before_start_timing,
    );
    rec.i64(
        &format!("{prefix}.num_steps_for_garbage_collection"),
        *num_steps_for_garbage_collection,
    );
    rec.bool(
        &format!("{prefix}.report_garbage_collection"),
        *report_garbage_collection,
    );
    rec.bool(&format!("{prefix}.list_net_reactions"), *list_net_reactions);
    rec.bool(
        &format!("{prefix}.show_net_reactions_info"),
        *show_net_reactions_info,
    );
    rec.bool(
        &format!("{prefix}.show_net_species_info"),
        *show_net_species_info,
    );
    rec.bool(
        &format!("{prefix}.show_eqns_and_vars_names"),
        *show_eqns_and_vars_names,
    );
    rec.bool(&format!("{prefix}.do_special_test"), *do_special_test);
    rec.str(
        &format!("{prefix}.relax_angular_momentum_filename"),
        relax_angular_momentum_filename,
    );
    rec.bool(&format!("{prefix}.remove_fe_core"), *remove_fe_core);
    rec.bool(
        &format!("{prefix}.remove_initial_fe_core"),
        *remove_initial_fe_core,
    );
    rec.bool(&format!("{prefix}.change_small_net"), *change_small_net);
    rec.bool(
        &format!("{prefix}.change_initial_small_net"),
        *change_initial_small_net,
    );
    rec.str(&format!("{prefix}.new_small_net_name"), new_small_net_name);
}
#[allow(clippy::too_many_lines)]
fn rec_star_job_misc(
    val: &StarJobMisc,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let StarJobMisc {
        eosdt_cache_dir,
        ionization_cache_dir,
        kap_cache_dir,
        rates_cache_dir,
        chem_isotopes_filename,
        net_reaction_filename,
        jina_reaclib_filename,
        jina_reaclib_min_t9,
        ionization_file_prefix,
        ionization_z1_suffix,
        save_star_job_namelist,
        star_job_namelist_name,
        load_saved_photo,
        saved_photo_name,
        create_merger_model,
        saved_model_for_merger_1,
        saved_model_for_merger_2,
    } = val;
    rec.str(&format!("{prefix}.eosdt_cache_dir"), eosdt_cache_dir);
    rec.str(
        &format!("{prefix}.ionization_cache_dir"),
        ionization_cache_dir,
    );
    rec.str(&format!("{prefix}.kap_cache_dir"), kap_cache_dir);
    rec.str(&format!("{prefix}.rates_cache_dir"), rates_cache_dir);
    rec.str(
        &format!("{prefix}.chem_isotopes_filename"),
        chem_isotopes_filename,
    );
    rec.str(
        &format!("{prefix}.net_reaction_filename"),
        net_reaction_filename,
    );
    rec.str(
        &format!("{prefix}.jina_reaclib_filename"),
        jina_reaclib_filename,
    );
    rec.f64(
        &format!("{prefix}.jina_reaclib_min_t9"),
        *jina_reaclib_min_t9,
    );
    rec.str(
        &format!("{prefix}.ionization_file_prefix"),
        ionization_file_prefix,
    );
    rec.str(
        &format!("{prefix}.ionization_z1_suffix"),
        ionization_z1_suffix,
    );
    rec.bool(
        &format!("{prefix}.save_star_job_namelist"),
        *save_star_job_namelist,
    );
    rec.str(
        &format!("{prefix}.star_job_namelist_name"),
        star_job_namelist_name,
    );
    rec.bool(&format!("{prefix}.load_saved_photo"), *load_saved_photo);
    rec.str(&format!("{prefix}.saved_photo_name"), saved_photo_name);
    rec.bool(
        &format!("{prefix}.create_merger_model"),
        *create_merger_model,
    );
    rec.str(
        &format!("{prefix}.saved_model_for_merger_1"),
        saved_model_for_merger_1,
    );
    rec.str(
        &format!("{prefix}.saved_model_for_merger_2"),
        saved_model_for_merger_2,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_eos_config(
    val: &EosConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let EosConfig {
        cms,
        skye,
        pc,
        free_eos,
        opal_scvh,
        helm,
        use_cms,
        use_skye,
        use_pc,
        use_free_eos,
        use_opal_scvh,
        okay_to_convert_ierr_to_skip,
        helm_blend_width,
        linear_blend,
        eosdt_use_linear_interp_to_helm,
        eos_ctrl,
        eos_integer_ctrl,
        eos_logical_ctrl,
    } = val;
    rec_cms_config(cms, &format!("{prefix}.cms"), rec);
    rec_skye_config(skye, &format!("{prefix}.skye"), rec);
    rec_pc_config(pc, &format!("{prefix}.pc"), rec);
    rec_free_eos_config(free_eos, &format!("{prefix}.free_eos"), rec);
    rec_opal_scvh_config(opal_scvh, &format!("{prefix}.opal_scvh"), rec);
    rec_helm_config(helm, &format!("{prefix}.helm"), rec);
    rec.bool(&format!("{prefix}.use_cms"), *use_cms);
    rec.bool(&format!("{prefix}.use_skye"), *use_skye);
    rec.bool(&format!("{prefix}.use_pc"), *use_pc);
    rec.bool(&format!("{prefix}.use_free_eos"), *use_free_eos);
    rec.bool(&format!("{prefix}.use_opal_scvh"), *use_opal_scvh);
    rec.bool(
        &format!("{prefix}.okay_to_convert_ierr_to_skip"),
        *okay_to_convert_ierr_to_skip,
    );
    rec.f64(&format!("{prefix}.helm_blend_width"), *helm_blend_width);
    rec.bool(&format!("{prefix}.linear_blend"), *linear_blend);
    rec.bool(
        &format!("{prefix}.eosdt_use_linear_interp_to_helm"),
        *eosdt_use_linear_interp_to_helm,
    );
    rec.slice_f64(&format!("{prefix}.eos_ctrl"), eos_ctrl);
    rec.slice_i64(&format!("{prefix}.eos_integer_ctrl"), eos_integer_ctrl);
    rec.slice_bool(&format!("{prefix}.eos_logical_ctrl"), eos_logical_ctrl);
}
#[allow(clippy::too_many_lines)]
fn rec_cms_config(
    val: &CmsConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let CmsConfig {
        use_fixed_composition,
        fixed_composition_index,
        cubic_in_x,
        include_radiation,
        max_z_for_any_cms,
        max_z_for_all_cms,
        logq_min_for_any_cms,
        logq_min_for_all_cms,
        logq_max_for_all_cms,
        logq_max_for_any_cms,
        logrho_min_for_any_cms,
        logrho_min_for_all_cms,
        logrho_max_for_all_cms,
        logrho_max_for_any_cms,
        logt_min_for_any_cms,
        logt_min_for_all_cms,
        logt_max_for_all_cms,
        logt_max_for_any_cms,
        logt_max_for_all_cms_pure_he,
        logt_max_for_any_cms_pure_he,
        logt_low_max_for_all_cms,
        logt_low_max_for_any_cms,
        logrho_high_min_for_all_cms,
        logrho_high_min_for_any_cms,
    } = val;
    rec.bool(
        &format!("{prefix}.use_fixed_composition"),
        *use_fixed_composition,
    );
    rec.isize(
        &format!("{prefix}.fixed_composition_index"),
        *fixed_composition_index,
    );
    rec.bool(&format!("{prefix}.cubic_in_x"), *cubic_in_x);
    rec.bool(&format!("{prefix}.include_radiation"), *include_radiation);
    rec.f64(&format!("{prefix}.max_z_for_any_cms"), *max_z_for_any_cms);
    rec.f64(&format!("{prefix}.max_z_for_all_cms"), *max_z_for_all_cms);
    rec.f64(
        &format!("{prefix}.logq_min_for_any_cms"),
        *logq_min_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logq_min_for_all_cms"),
        *logq_min_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logq_max_for_all_cms"),
        *logq_max_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logq_max_for_any_cms"),
        *logq_max_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_min_for_any_cms"),
        *logrho_min_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_min_for_all_cms"),
        *logrho_min_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_max_for_all_cms"),
        *logrho_max_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_max_for_any_cms"),
        *logrho_max_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_min_for_any_cms"),
        *logt_min_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_min_for_all_cms"),
        *logt_min_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_all_cms"),
        *logt_max_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_any_cms"),
        *logt_max_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_all_cms_pure_he"),
        *logt_max_for_all_cms_pure_he,
    );
    rec.f64(
        &format!("{prefix}.logt_max_for_any_cms_pure_he"),
        *logt_max_for_any_cms_pure_he,
    );
    rec.f64(
        &format!("{prefix}.logt_low_max_for_all_cms"),
        *logt_low_max_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logt_low_max_for_any_cms"),
        *logt_low_max_for_any_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_high_min_for_all_cms"),
        *logrho_high_min_for_all_cms,
    );
    rec.f64(
        &format!("{prefix}.logrho_high_min_for_any_cms"),
        *logrho_high_min_for_any_cms,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_helm_config(
    val: &HelmConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let HelmConfig {
        coulomb_temp_cut,
        coulomb_den_cut,
        include_radiation,
        include_elec_pos,
        clip_to_table_boundaries,
    } = val;
    rec.f64(&format!("{prefix}.coulomb_temp_cut"), *coulomb_temp_cut);
    rec.f64(&format!("{prefix}.coulomb_den_cut"), *coulomb_den_cut);
    rec.bool(&format!("{prefix}.include_radiation"), *include_radiation);
    rec.bool(&format!("{prefix}.include_elec_pos"), *include_elec_pos);
    rec.bool(
        &format!("{prefix}.clip_to_table_boundaries"),
        *clip_to_table_boundaries,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_pc_config(
    val: &PcConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let PcConfig {
        mass_fraction_limit_for_pc,
        log_rho1_pc_limit,
        log_rho2_pc_limit,
        log_t1_pc_limit,
        log_t2_pc_limit,
        pc_use_gamma_limit_instead_of_t,
        log_gamma_e_all_helm,
        log_gamma_e_all_pc,
        pc_gamma_start_crystal,
        pc_gamma_full_crystal,
        include_radiation,
    } = val;
    rec.f64(
        &format!("{prefix}.mass_fraction_limit_for_pc"),
        *mass_fraction_limit_for_pc,
    );
    rec.f64(&format!("{prefix}.log_rho1_pc_limit"), *log_rho1_pc_limit);
    rec.f64(&format!("{prefix}.log_rho2_pc_limit"), *log_rho2_pc_limit);
    rec.f64(&format!("{prefix}.log_t1_pc_limit"), *log_t1_pc_limit);
    rec.f64(&format!("{prefix}.log_t2_pc_limit"), *log_t2_pc_limit);
    rec.bool(
        &format!("{prefix}.pc_use_gamma_limit_instead_of_t"),
        *pc_use_gamma_limit_instead_of_t,
    );
    rec.f64(
        &format!("{prefix}.log_gamma_e_all_helm"),
        *log_gamma_e_all_helm,
    );
    rec.f64(&format!("{prefix}.log_gamma_e_all_pc"), *log_gamma_e_all_pc);
    rec.f64(
        &format!("{prefix}.pc_gamma_start_crystal"),
        *pc_gamma_start_crystal,
    );
    rec.f64(
        &format!("{prefix}.pc_gamma_full_crystal"),
        *pc_gamma_full_crystal,
    );
    rec.bool(&format!("{prefix}.include_radiation"), *include_radiation);
}
#[allow(clippy::too_many_lines)]
fn rec_skye_config(
    val: &SkyeConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let SkyeConfig {
        mass_fraction_limit_for_skye,
        skye_use_ion_offsets,
        skye_min_gamma_for_solid,
        skye_max_gamma_for_liquid,
        skye_solid_mixing_rule,
        use_simple_skye_blends,
        log_rho_min_for_any_skye,
        log_rho_min_for_all_skye,
        log_t_min_for_any_skye,
        log_t_min_for_all_skye,
    } = val;
    rec.f64(
        &format!("{prefix}.mass_fraction_limit_for_skye"),
        *mass_fraction_limit_for_skye,
    );
    rec.bool(
        &format!("{prefix}.skye_use_ion_offsets"),
        *skye_use_ion_offsets,
    );
    rec.f64(
        &format!("{prefix}.skye_min_gamma_for_solid"),
        *skye_min_gamma_for_solid,
    );
    rec.f64(
        &format!("{prefix}.skye_max_gamma_for_liquid"),
        *skye_max_gamma_for_liquid,
    );
    rec.debug(
        &format!("{prefix}.skye_solid_mixing_rule"),
        skye_solid_mixing_rule,
    );
    rec.bool(
        &format!("{prefix}.use_simple_skye_blends"),
        *use_simple_skye_blends,
    );
    rec.f64(
        &format!("{prefix}.log_rho_min_for_any_skye"),
        *log_rho_min_for_any_skye,
    );
    rec.f64(
        &format!("{prefix}.log_rho_min_for_all_skye"),
        *log_rho_min_for_all_skye,
    );
    rec.f64(
        &format!("{prefix}.log_t_min_for_any_skye"),
        *log_t_min_for_any_skye,
    );
    rec.f64(
        &format!("{prefix}.log_t_min_for_all_skye"),
        *log_t_min_for_all_skye,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_free_eos_config(
    val: &FreeEosConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let FreeEosConfig {
        log_q_max_hi,
        log_q_max_lo,
        log_q_min_hi,
        log_q_min_lo,
        log_rho_min_hi,
        log_rho_min_lo,
        log_rho_max_hi,
        log_rho_max_lo,
        log_t_min_hi,
        log_t_min_lo,
        log_t_max_hi,
        log_t_max_lo,
        log_q_cut_lo_z_max,
        log_q_cut_lo_z_hi,
        log_q_cut_lo_z_lo,
        log_q_cut_hi_z_hi,
        log_q_cut_hi_z_lo,
        log_rho_cut_hi,
        log_rho_cut_lo,
        log_t_cut_hi,
        log_t_cut_lo,
        use_linear_interp_for_x,
        tiny_fuzz,
    } = val;
    rec.f64(&format!("{prefix}.log_q_max_hi"), *log_q_max_hi);
    rec.f64(&format!("{prefix}.log_q_max_lo"), *log_q_max_lo);
    rec.f64(&format!("{prefix}.log_q_min_hi"), *log_q_min_hi);
    rec.f64(&format!("{prefix}.log_q_min_lo"), *log_q_min_lo);
    rec.f64(&format!("{prefix}.log_rho_min_hi"), *log_rho_min_hi);
    rec.f64(&format!("{prefix}.log_rho_min_lo"), *log_rho_min_lo);
    rec.f64(&format!("{prefix}.log_rho_max_hi"), *log_rho_max_hi);
    rec.f64(&format!("{prefix}.log_rho_max_lo"), *log_rho_max_lo);
    rec.f64(&format!("{prefix}.log_t_min_hi"), *log_t_min_hi);
    rec.f64(&format!("{prefix}.log_t_min_lo"), *log_t_min_lo);
    rec.f64(&format!("{prefix}.log_t_max_hi"), *log_t_max_hi);
    rec.f64(&format!("{prefix}.log_t_max_lo"), *log_t_max_lo);
    rec.f64(&format!("{prefix}.log_q_cut_lo_z_max"), *log_q_cut_lo_z_max);
    rec.f64(&format!("{prefix}.log_q_cut_lo_z_hi"), *log_q_cut_lo_z_hi);
    rec.f64(&format!("{prefix}.log_q_cut_lo_z_lo"), *log_q_cut_lo_z_lo);
    rec.f64(&format!("{prefix}.log_q_cut_hi_z_hi"), *log_q_cut_hi_z_hi);
    rec.f64(&format!("{prefix}.log_q_cut_hi_z_lo"), *log_q_cut_hi_z_lo);
    rec.f64(&format!("{prefix}.log_rho_cut_hi"), *log_rho_cut_hi);
    rec.f64(&format!("{prefix}.log_rho_cut_lo"), *log_rho_cut_lo);
    rec.f64(&format!("{prefix}.log_t_cut_hi"), *log_t_cut_hi);
    rec.f64(&format!("{prefix}.log_t_cut_lo"), *log_t_cut_lo);
    rec.bool(
        &format!("{prefix}.use_linear_interp_for_x"),
        *use_linear_interp_for_x,
    );
    rec.f64(&format!("{prefix}.tiny_fuzz"), *tiny_fuzz);
}
#[allow(clippy::too_many_lines)]
fn rec_opal_scvh_config(
    val: &OpalScvhConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let OpalScvhConfig {
        log_t_low_all_helm,
        log_t_low_all_scvh,
        log_t_all_opal,
        log_t_all_helm,
        log_rho1_opal_scvh_limit,
        log_rho2_opal_scvh_limit,
        log_rho_min_opal_scvh_limit,
        log_q_max_opal_scvh,
        log_q_min_opal_scvh,
        z_all_opal,
        z_all_helm,
        use_linear_interp_for_x,
        tiny_fuzz,
    } = val;
    rec.f64(&format!("{prefix}.log_t_low_all_helm"), *log_t_low_all_helm);
    rec.f64(&format!("{prefix}.log_t_low_all_scvh"), *log_t_low_all_scvh);
    rec.f64(&format!("{prefix}.log_t_all_opal"), *log_t_all_opal);
    rec.f64(&format!("{prefix}.log_t_all_helm"), *log_t_all_helm);
    rec.f64(
        &format!("{prefix}.log_rho1_opal_scvh_limit"),
        *log_rho1_opal_scvh_limit,
    );
    rec.f64(
        &format!("{prefix}.log_rho2_opal_scvh_limit"),
        *log_rho2_opal_scvh_limit,
    );
    rec.f64(
        &format!("{prefix}.log_rho_min_opal_scvh_limit"),
        *log_rho_min_opal_scvh_limit,
    );
    rec.f64(
        &format!("{prefix}.log_q_max_opal_scvh"),
        *log_q_max_opal_scvh,
    );
    rec.f64(
        &format!("{prefix}.log_q_min_opal_scvh"),
        *log_q_min_opal_scvh,
    );
    rec.f64(&format!("{prefix}.z_all_opal"), *z_all_opal);
    rec.f64(&format!("{prefix}.z_all_helm"), *z_all_helm);
    rec.bool(
        &format!("{prefix}.use_linear_interp_for_x"),
        *use_linear_interp_for_x,
    );
    rec.f64(&format!("{prefix}.tiny_fuzz"), *tiny_fuzz);
}
#[allow(clippy::too_many_lines)]
fn rec_kap_config(
    val: &KapConfig,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let KapConfig {
        zbase,
        kap_option,
        kap_co_option,
        kap_low_t_option,
        aesopus_filename,
        kap_blend_log_t_lower_bdy,
        kap_blend_log_t_upper_bdy,
        cubic_interpolation_in_x,
        cubic_interpolation_in_z,
        include_electron_conduction,
        use_blouin_conductive_opacities,
        use_zbase_for_type1,
        use_type2_opacities,
        kap_type2_full_on_x,
        kap_type2_full_off_x,
        kap_type2_full_off_dz,
        kap_type2_full_on_dz,
        kap_ctrl,
        kap_integer_ctrl,
        kap_logical_ctrl,
        kap_character_ctrl,
    } = val;
    rec.f64(&format!("{prefix}.zbase"), *zbase);
    rec.debug(&format!("{prefix}.kap_option"), kap_option);
    rec.debug(&format!("{prefix}.kap_co_option"), kap_co_option);
    rec.debug(&format!("{prefix}.kap_low_t_option"), kap_low_t_option);
    rec.str(&format!("{prefix}.aesopus_filename"), aesopus_filename);
    rec.f64(
        &format!("{prefix}.kap_blend_log_t_lower_bdy"),
        *kap_blend_log_t_lower_bdy,
    );
    rec.f64(
        &format!("{prefix}.kap_blend_log_t_upper_bdy"),
        *kap_blend_log_t_upper_bdy,
    );
    rec.bool(
        &format!("{prefix}.cubic_interpolation_in_x"),
        *cubic_interpolation_in_x,
    );
    rec.bool(
        &format!("{prefix}.cubic_interpolation_in_z"),
        *cubic_interpolation_in_z,
    );
    rec.bool(
        &format!("{prefix}.include_electron_conduction"),
        *include_electron_conduction,
    );
    rec.bool(
        &format!("{prefix}.use_blouin_conductive_opacities"),
        *use_blouin_conductive_opacities,
    );
    rec.bool(
        &format!("{prefix}.use_zbase_for_type1"),
        *use_zbase_for_type1,
    );
    rec.bool(
        &format!("{prefix}.use_type2_opacities"),
        *use_type2_opacities,
    );
    rec.f64(
        &format!("{prefix}.kap_type2_full_on_x"),
        *kap_type2_full_on_x,
    );
    rec.f64(
        &format!("{prefix}.kap_type2_full_off_x"),
        *kap_type2_full_off_x,
    );
    rec.f64(
        &format!("{prefix}.kap_type2_full_off_dz"),
        *kap_type2_full_off_dz,
    );
    rec.f64(
        &format!("{prefix}.kap_type2_full_on_dz"),
        *kap_type2_full_on_dz,
    );
    rec.slice_f64(&format!("{prefix}.kap_ctrl"), kap_ctrl);
    rec.slice_i64(&format!("{prefix}.kap_integer_ctrl"), kap_integer_ctrl);
    rec.slice_bool(&format!("{prefix}.kap_logical_ctrl"), kap_logical_ctrl);
    rec.slice_str(&format!("{prefix}.kap_character_ctrl"), kap_character_ctrl);
}

/// Records all four star control structs into `rec`.
pub fn record_star_bundle_controls(
    job: &StarJobControls,
    controls: &StarControls,
    eos_config: &EosConfig,
    kap_config: &KapConfig,
    rec: &mut ControlDigestRecorder,
) {
    rec_star_job_controls(job, "star_job", rec);
    rec_eos_config(eos_config, "eos", rec);
    rec_kap_config(kap_config, "kap", rec);
    rec_star_controls(controls, "controls", rec);
}

/// Returns the SHA-256 hex digest of all four star control structs.
#[must_use]
pub fn digest_star_bundle_controls(
    job: &StarJobControls,
    controls: &StarControls,
    eos_config: &EosConfig,
    kap_config: &KapConfig,
) -> String {
    let mut rec = ControlDigestRecorder::new();
    record_star_bundle_controls(
        job, controls, eos_config, kap_config, &mut rec,
    );
    rec.sha256_hex()
}

/// Returns exact per-field mismatches between two sets of star control structs.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn diff_star_bundle_controls(
    job_a: &StarJobControls,
    controls_a: &StarControls,
    eos_a: &EosConfig,
    kap_a: &KapConfig,
    job_b: &StarJobControls,
    controls_b: &StarControls,
    eos_b: &EosConfig,
    kap_b: &KapConfig,
) -> Vec<(String, String, String)> {
    let mut ra = ControlDigestRecorder::new();
    record_star_bundle_controls(job_a, controls_a, eos_a, kap_a, &mut ra);
    let mut rb = ControlDigestRecorder::new();
    record_star_bundle_controls(job_b, controls_b, eos_b, kap_b, &mut rb);
    diff_recorded_entries(&ra.into_entries(), &rb.into_entries())
}
