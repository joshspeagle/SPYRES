// SPDX-License-Identifier: GPL-3.0-or-later
//! Audited post-load override, extras-hook, star-job action, internal-write,
//! and pre-freeze replacement helpers for [`StarModel`] control structs
//! (`#1815`).
//!
//! Exhaustive struct destructuring (zero `..` wildcards) ensures adding a
//! field to [`StarControls`], [`StarJobControls`], [`EosConfig`],
//! [`KapConfig`], or any nested sub-struct fails compilation until diffing is
//! updated here.

use spyres_eos::{
    CmsConfig, EosConfig, FreeEosConfig, HelmConfig, OpalScvhConfig, PcConfig,
    SkyeConfig,
};
use spyres_kap::KapConfig;
use spyres_schema::namelist::NamelistAssignment;
use spyres_schema::provenance::{
    ControlWriteLog, FrozenControls, OverrideError, ProvenanceValue,
    SourceLocation, WriteKind, WriteRecord,
};
use spyres_schema::ControlValue;

use crate::controls::ctrls_io::{
    apply_control_assignment, set_controls_for_writing, ControlsNamelistBuffer,
    ControlsUnwiredState,
};
use crate::controls::diffusion::DiffusionControls;
use crate::controls::misc::MiscControls;
use crate::controls::mix_wind::{
    MixWindControls, OvershootParamSet, PredictiveParamSet,
};
use crate::controls::op_mono::OpMonoControls;
use crate::controls::output::OutputControls;
use crate::controls::star_job::StarJobControls;
use crate::controls::star_job_ctrls_io::{
    apply_star_job_assignment, set_star_job_controls_for_writing,
    StarJobNamelistBuffer, StarJobUnwiredState,
};
use crate::controls::star_job_misc::StarJobMisc;
use crate::controls::timestep_stop::TimestepStopControls;
use crate::controls::{ColorsControls, StarControls};
use crate::rsp::config::{Rsp2Controls, RspConfig};
use crate::state::model::StarModel;

struct FieldDiff {
    namelist: &'static str,
    key: &'static str,
    subscript: Option<String>,
    old_value: Option<ProvenanceValue>,
    value: ProvenanceValue,
}

fn push_diff(
    namelist: &'static str,
    key: &'static str,
    subscript: Option<String>,
    old_value: Option<ProvenanceValue>,
    value: ProvenanceValue,
    out: &mut Vec<FieldDiff>,
) {
    out.push(FieldDiff {
        namelist,
        key,
        subscript,
        old_value,
        value,
    });
}

fn diff_f64(
    old: f64,
    new: f64,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    if old.to_bits() != new.to_bits() {
        push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::float(old)),
            ProvenanceValue::float(new),
            out,
        );
    }
}

fn diff_bool(
    old: bool,
    new: bool,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    if old != new {
        push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::Bool(old)),
            ProvenanceValue::Bool(new),
            out,
        );
    }
}

fn diff_i64(
    old: i64,
    new: i64,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    if old != new {
        push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::Int(old)),
            ProvenanceValue::Int(new),
            out,
        );
    }
}

fn diff_i32(
    old: i32,
    new: i32,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    diff_i64(i64::from(old), i64::from(new), namelist, key, sub, out);
}

fn diff_isize(
    old: isize,
    new: isize,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    diff_i64(
        i64::try_from(old).unwrap_or(i64::MAX),
        i64::try_from(new).unwrap_or(i64::MAX),
        namelist,
        key,
        sub,
        out,
    );
}

fn diff_usize(
    old: usize,
    new: usize,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    diff_i64(
        i64::try_from(old).unwrap_or(i64::MAX),
        i64::try_from(new).unwrap_or(i64::MAX),
        namelist,
        key,
        sub,
        out,
    );
}

fn diff_string(
    old: &str,
    new: &str,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    if old != new {
        push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::String(old.to_owned())),
            ProvenanceValue::String(new.to_owned()),
            out,
        );
    }
}

fn diff_opt_f64(
    old: Option<f64>,
    new: Option<f64>,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    match (old, new) {
        (None, None) => {}
        (Some(a), Some(b)) if a.to_bits() == b.to_bits() => {}
        (ov, Some(b)) => push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            ov.map(ProvenanceValue::float),
            ProvenanceValue::float(b),
            out,
        ),
        (Some(a), None) => push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::float(a)),
            ProvenanceValue::String(String::from("<none>")),
            out,
        ),
    }
}

fn diff_opt_usize(
    old: Option<usize>,
    new: Option<usize>,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    match (old, new) {
        (None, None) => {}
        (Some(a), Some(b)) if a == b => {}
        (ov, Some(b)) => push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            ov.map(|v| ProvenanceValue::Int(i64::try_from(v).unwrap_or(i64::MAX))),
            ProvenanceValue::Int(i64::try_from(b).unwrap_or(i64::MAX)),
            out,
        ),
        (Some(a), None) => push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::Int(i64::try_from(a).unwrap_or(i64::MAX))),
            ProvenanceValue::String(String::from("<none>")),
            out,
        ),
    }
}

fn diff_debug_eq<T: PartialEq + std::fmt::Debug>(
    old: &T,
    new: &T,
    namelist: &'static str,
    key: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    if old != new {
        push_diff(
            namelist,
            key,
            sub.map(str::to_owned),
            Some(ProvenanceValue::String(format!("{old:?}"))),
            ProvenanceValue::String(format!("{new:?}")),
            out,
        );
    }
}

fn diff_slice_f64(
    old: &[f64],
    new: &[f64],
    namelist: &'static str,
    key: &'static str,
    out: &mut Vec<FieldDiff>,
) {
    let n = old.len().max(new.len());
    for i in 0..n {
        let sub = (i + 1).to_string();
        match (old.get(i).copied(), new.get(i).copied()) {
            (Some(a), Some(b)) if a.to_bits() == b.to_bits() => {}
            (ov, Some(b)) => push_diff(
                namelist,
                key,
                Some(sub),
                ov.map(ProvenanceValue::float),
                ProvenanceValue::float(b),
                out,
            ),
            (Some(a), None) => push_diff(
                namelist,
                key,
                Some(sub),
                Some(ProvenanceValue::float(a)),
                ProvenanceValue::String(String::from("<removed>")),
                out,
            ),
            (None, None) => {}
        }
    }
}

fn diff_slice_i64(
    old: &[i64],
    new: &[i64],
    namelist: &'static str,
    key: &'static str,
    out: &mut Vec<FieldDiff>,
) {
    let n = old.len().max(new.len());
    for i in 0..n {
        let sub = (i + 1).to_string();
        match (old.get(i).copied(), new.get(i).copied()) {
            (Some(a), Some(b)) if a == b => {}
            (ov, Some(b)) => push_diff(
                namelist,
                key,
                Some(sub),
                ov.map(ProvenanceValue::Int),
                ProvenanceValue::Int(b),
                out,
            ),
            (Some(a), None) => push_diff(
                namelist,
                key,
                Some(sub),
                Some(ProvenanceValue::Int(a)),
                ProvenanceValue::String(String::from("<removed>")),
                out,
            ),
            (None, None) => {}
        }
    }
}

fn diff_slice_bool(
    old: &[bool],
    new: &[bool],
    namelist: &'static str,
    key: &'static str,
    out: &mut Vec<FieldDiff>,
) {
    let n = old.len().max(new.len());
    for i in 0..n {
        let sub = (i + 1).to_string();
        match (old.get(i).copied(), new.get(i).copied()) {
            (Some(a), Some(b)) if a == b => {}
            (ov, Some(b)) => push_diff(
                namelist,
                key,
                Some(sub),
                ov.map(ProvenanceValue::Bool),
                ProvenanceValue::Bool(b),
                out,
            ),
            (Some(a), None) => push_diff(
                namelist,
                key,
                Some(sub),
                Some(ProvenanceValue::Bool(a)),
                ProvenanceValue::String(String::from("<removed>")),
                out,
            ),
            (None, None) => {}
        }
    }
}

fn diff_slice_string(
    old: &[String],
    new: &[String],
    namelist: &'static str,
    key: &'static str,
    out: &mut Vec<FieldDiff>,
) {
    let n = old.len().max(new.len());
    for i in 0..n {
        let sub = (i + 1).to_string();
        match (old.get(i), new.get(i)) {
            (Some(a), Some(b)) if a == b => {}
            (ov, Some(b)) => push_diff(
                namelist,
                key,
                Some(sub),
                ov.map(|s| ProvenanceValue::String(s.clone())),
                ProvenanceValue::String(b.clone()),
                out,
            ),
            (Some(a), None) => push_diff(
                namelist,
                key,
                Some(sub),
                Some(ProvenanceValue::String(a.clone())),
                ProvenanceValue::String(String::from("<removed>")),
                out,
            ),
            (None, None) => {}
        }
    }
}

#[allow(clippy::too_many_lines)]
fn diff_star_controls(
    old: &StarControls,
    new: &StarControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let StarControls {
        initial_mass: old_initial_mass,
        initial_z: old_initial_z,
        initial_y: old_initial_y,
        initial_he3: old_initial_he3,
        zbase: old_zbase,
        zams_filename: old_zams_filename,
        max_model_number: old_max_model_number,
        max_age: old_max_age,
        max_age_in_seconds: old_max_age_in_seconds,
        max_number_retries: old_max_number_retries,
        relax_max_number_retries: old_relax_max_number_retries,
        relax_dy: old_relax_dy,
        relax_dlnz: old_relax_dlnz,
        max_years_for_timestep: old_max_years_for_timestep,
        min_timestep_limit: old_min_timestep_limit,
        mixing_length_alpha: old_mixing_length_alpha,
        mlt_option: old_mlt_option,
        use_ledoux_criterion: old_use_ledoux_criterion,
        alpha_semiconvection: old_alpha_semiconvection,
        semiconvection_option: old_semiconvection_option,
        thermohaline_coeff: old_thermohaline_coeff,
        thermohaline_option: old_thermohaline_option,
        pextra_factor: old_pextra_factor,
        do_starspots: old_do_starspots,
        fspot: old_fspot,
        xspot: old_xspot,
        min_d_mix: old_min_d_mix,
        remove_mixing_glitches: old_remove_mixing_glitches,
        redo_conv_for_dr_lt_mixing_length: old_redo_conv_for_dr_lt_mixing_length,
        atm_option: old_atm_option,
        atm_table: old_atm_table,
        atm_off_table_option: old_atm_off_table_option,
        atm_t_tau_relation: old_atm_t_tau_relation,
        atm_t_tau_opacity: old_atm_t_tau_opacity,
        atm_t_tau_errtol: old_atm_t_tau_errtol,
        atm_t_tau_max_iters: old_atm_t_tau_max_iters,
        atm_t_tau_max_steps: old_atm_t_tau_max_steps,
        atm_build_tau_outer: old_atm_build_tau_outer,
        atm_build_dlogtau: old_atm_build_dlogtau,
        atm_build_errtol: old_atm_build_errtol,
        atm_irradiated_opacity: old_atm_irradiated_opacity,
        atm_irradiated_errtol: old_atm_irradiated_errtol,
        atm_irradiated_max_iters: old_atm_irradiated_max_iters,
        atm_irradiated_t_eq: old_atm_irradiated_t_eq,
        atm_irradiated_kap_v_div_kap_th: old_atm_irradiated_kap_v_div_kap_th,
        atm_irradiated_kap_v: old_atm_irradiated_kap_v,
        atm_irradiated_p_surf: old_atm_irradiated_p_surf,
        tau_factor: old_tau_factor,
        opacity_factor: old_opacity_factor,
        use_simple_es_for_kap: old_use_simple_es_for_kap,
        use_starting_composition_for_kap: old_use_starting_composition_for_kap,
        opacity_max: old_opacity_max,
        opacity_min: old_opacity_min,
        non_nuc_neu_factor: old_non_nuc_neu_factor,
        max_logt_for_net: old_max_logt_for_net,
        net_logtcut_lo: old_net_logtcut_lo,
        net_logtcut_lim: old_net_logtcut_lim,
        max_abar_for_burning: old_max_abar_for_burning,
        op_split_burn: old_op_split_burn,
        eps_nuc_factor: old_eps_nuc_factor,
        dxdt_nuc_factor: old_dxdt_nuc_factor,
        weak_rate_factor: old_weak_rate_factor,
        reaction_neuqs_factor: old_reaction_neuqs_factor,
        max_abs_eps_nuc: old_max_abs_eps_nuc,
        screening_mode: old_screening_mode,
        screening_mode_name: old_screening_mode_name,
        calculate_brunt_b: old_calculate_brunt_b,
        calculate_brunt_n2: old_calculate_brunt_n2,
        add_atmosphere_to_pulse_data: old_add_atmosphere_to_pulse_data,
        write_pulse_data_with_profile: old_write_pulse_data_with_profile,
        add_center_point_to_pulse_data: old_add_center_point_to_pulse_data,
        add_double_points_to_pulse_data: old_add_double_points_to_pulse_data,
        interpolate_rho_for_pulse_data: old_interpolate_rho_for_pulse_data,
        threshold_grad_mu_for_double_point: old_threshold_grad_mu_for_double_point,
        max_number_of_double_points: old_max_number_of_double_points,
        gyre_data_schema: old_gyre_data_schema,
        fgong_ivers: old_fgong_ivers,
        format_for_osc_data: old_format_for_osc_data,
        fgong_zero_a_inside_r: old_fgong_zero_a_inside_r,
        energy_eqn_option: old_energy_eqn_option,
        no_dedt_form_during_relax: old_no_dedt_form_during_relax,
        okay_to_remesh: old_okay_to_remesh,
        mesh_delta_coeff: old_mesh_delta_coeff,
        varcontrol_target: old_varcontrol_target,
        solver_max_tries_before_reject: old_solver_max_tries_before_reject,
        max_tries1: old_max_tries1,
        max_tries_for_retry: old_max_tries_for_retry,
        max_tries_after_5_retries: old_max_tries_after_5_retries,
        max_tries_after_10_retries: old_max_tries_after_10_retries,
        max_tries_after_20_retries: old_max_tries_after_20_retries,
        tol_correction_norm: old_tol_correction_norm,
        tol_max_correction: old_tol_max_correction,
        v_flag: old_v_flag,
        u_flag: old_u_flag,
        rotation_flag: old_rotation_flag,
        w_div_wc_flag: old_w_div_wc_flag,
        j_rot_flag: old_j_rot_flag,
        d_omega_flag: old_d_omega_flag,
        am_nu_rot_flag: old_am_nu_rot_flag,
        rsp_flag: old_rsp_flag,
        set_rho_to_dm_div_dv: old_set_rho_to_dm_div_dv,
        rsp2_flag: old_rsp2_flag,
        do_element_diffusion: old_do_element_diffusion,
        do_conv_premix: old_do_conv_premix,
        do_phase_separation: old_do_phase_separation,
        do_phase_separation_heating: old_do_phase_separation_heating,
        phase_separation_option: old_phase_separation_option,
        irradiation_flux: old_irradiation_flux,
        column_depth_for_irradiation: old_column_depth_for_irradiation,
        use_momentum_outer_bc: old_use_momentum_outer_bc,
        use_zero_pgas_outer_bc: old_use_zero_pgas_outer_bc,
        use_compression_outer_bc: old_use_compression_outer_bc,
        use_fixed_psurf_outer_bc: old_use_fixed_psurf_outer_bc,
        fixed_psurf: old_fixed_psurf,
        use_fixed_vsurf_outer_bc: old_use_fixed_vsurf_outer_bc,
        fixed_vsurf: old_fixed_vsurf,
        mass_change: old_mass_change,
        accrete_same_as_surface: old_accrete_same_as_surface,
        accrete_given_mass_fractions: old_accrete_given_mass_fractions,
        accretion_h1: old_accretion_h1,
        accretion_he4: old_accretion_he4,
        accretion_species_id: old_accretion_species_id,
        accretion_species_xa: old_accretion_species_xa,
        super_eddington_scaling_factor: old_super_eddington_scaling_factor,
        hot_wind_full_on_t: old_hot_wind_full_on_t,
        cool_wind_full_on_t: old_cool_wind_full_on_t,
        reimers_scaling_factor: old_reimers_scaling_factor,
        blocker_scaling_factor: old_blocker_scaling_factor,
        vink_scaling_factor: old_vink_scaling_factor,
        dutch_scaling_factor: old_dutch_scaling_factor,
        cool_wind_rgb_scheme: old_cool_wind_rgb_scheme,
        cool_wind_agb_scheme: old_cool_wind_agb_scheme,
        stop_near_zams: old_stop_near_zams,
        lnuc_div_l_zams_limit: old_lnuc_div_l_zams_limit,
        xa_central_lower_limit_species: old_xa_central_lower_limit_species,
        xa_central_lower_limit: old_xa_central_lower_limit,
        xa_central_upper_limit_species: old_xa_central_upper_limit_species,
        xa_central_upper_limit: old_xa_central_upper_limit,
        log_l_upper_limit: old_log_l_upper_limit,
        log_l_lower_limit: old_log_l_lower_limit,
        teff_upper_limit: old_teff_upper_limit,
        teff_lower_limit: old_teff_lower_limit,
        log_teff_upper_limit: old_log_teff_upper_limit,
        log_teff_lower_limit: old_log_teff_lower_limit,
        log_center_temp_upper_limit: old_log_center_temp_upper_limit,
        log_center_temp_lower_limit: old_log_center_temp_lower_limit,
        log_center_density_upper_limit: old_log_center_density_upper_limit,
        log_center_density_lower_limit: old_log_center_density_lower_limit,
        log_max_temp_upper_limit: old_log_max_temp_upper_limit,
        log_g_upper_limit: old_log_g_upper_limit,
        log_g_lower_limit: old_log_g_lower_limit,
        log_psurf_upper_limit: old_log_psurf_upper_limit,
        log_rsurf_upper_limit: old_log_rsurf_upper_limit,
        center_r_lower_limit: old_center_r_lower_limit,
        he_core_mass_limit: old_he_core_mass_limit,
        co_core_mass_limit: old_co_core_mass_limit,
        one_core_mass_limit: old_one_core_mass_limit,
        envelope_mass_limit: old_envelope_mass_limit,
        he_layer_mass_lower_limit: old_he_layer_mass_lower_limit,
        power_nuc_burn_upper_limit: old_power_nuc_burn_upper_limit,
        power_nuc_burn_lower_limit: old_power_nuc_burn_lower_limit,
        power_he_burn_upper_limit: old_power_he_burn_upper_limit,
        star_mass_max_limit: old_star_mass_max_limit,
        star_mass_min_limit: old_star_mass_min_limit,
        remnant_mass_min_limit: old_remnant_mass_min_limit,
        star_species_mass_min_limit: old_star_species_mass_min_limit,
        star_species_mass_min_limit_iso: old_star_species_mass_min_limit_iso,
        star_species_mass_max_limit: old_star_species_mass_max_limit,
        star_species_mass_max_limit_iso: old_star_species_mass_max_limit_iso,
        fe_core_infall_limit: old_fe_core_infall_limit,
        v_surf_div_v_kh_upper_limit: old_v_surf_div_v_kh_upper_limit,
        gamma_center_limit: old_gamma_center_limit,
        v_surf_div_v_esc_limit: old_v_surf_div_v_esc_limit,
        surf_omega_div_omega_crit_limit: old_surf_omega_div_omega_crit_limit,
        conv_core_gap_dq_limit: old_conv_core_gap_dq_limit,
        stop_at_phase_tp_agb: old_stop_at_phase_tp_agb,
        stop_at_phase_c_burn: old_stop_at_phase_c_burn,
        stop_at_phase_ne_burn: old_stop_at_phase_ne_burn,
        stop_at_phase_o_burn: old_stop_at_phase_o_burn,
        rsp_max_num_periods: old_rsp_max_num_periods,
        rsp_target_steps_per_cycle: old_rsp_target_steps_per_cycle,
        rsp_mass: old_rsp_mass,
        rsp_teff: old_rsp_teff,
        rsp_l: old_rsp_l,
        rsp_x: old_rsp_x,
        rsp_z: old_rsp_z,
        rsp: old_rsp,
        rsp2: old_rsp2,
        use_other_cgrav: old_use_other_cgrav,
        use_other_alpha_mlt: old_use_other_alpha_mlt,
        use_other_opacity_factor: old_use_other_opacity_factor,
        use_other_before_struct_burn_mix: old_use_other_before_struct_burn_mix,
        use_other_solver_monitor: old_use_other_solver_monitor,
        use_other_wind: old_use_other_wind,
        use_other_adjust_mdot: old_use_other_adjust_mdot,
        use_other_j_for_adjust_j_lost: old_use_other_j_for_adjust_j_lost,
        use_other_torque: old_use_other_torque,
        use_other_torque_implicit: old_use_other_torque_implicit,
        use_other_energy: old_use_other_energy,
        use_other_eps_grav: old_use_other_eps_grav,
        use_other_neu: old_use_other_neu,
        use_other_kap: old_use_other_kap,
        report_solver_progress: old_report_solver_progress,
        solver_show_correction_info: old_solver_show_correction_info,
        solver_check_everything: old_solver_check_everything,
        trace_solver_damping: old_trace_solver_damping,
        use_other_split_burn: old_use_other_split_burn,
        use_other_after_struct_burn_mix: old_use_other_after_struct_burn_mix,
        use_other_am_mixing: old_use_other_am_mixing,
        use_other_eval_fp_ft: old_use_other_eval_fp_ft,
        use_other_eval_i_rot: old_use_other_eval_i_rot,
        use_other_remove_surface: old_use_other_remove_surface,
        tdc_hydro_use_mass_interp_face_values: old_tdc_hydro_use_mass_interp_face_values,
        tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation: old_tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation,
        tdc_use_density_form_for_eddy_viscosity: old_tdc_use_density_form_for_eddy_viscosity,
        use_other_mlt_results: old_use_other_mlt_results,
        use_other_accreting_state: old_use_other_accreting_state,
        use_other_close_gaps: old_use_other_close_gaps,
        use_other_d_mix: old_use_other_d_mix,
        use_other_brunt_smoothing: old_use_other_brunt_smoothing,
        use_other_brunt: old_use_other_brunt,
        use_other_screening: old_use_other_screening,
        use_other_rate_get: old_use_other_rate_get,
        use_other_surface_pt: old_use_other_surface_pt,
        use_other_pressure: old_use_other_pressure,
        use_other_overshooting_scheme: old_use_other_overshooting_scheme,
        use_other_momentum: old_use_other_momentum,
        use_other_momentum_implicit: old_use_other_momentum_implicit,
        x_ctrl: old_x_ctrl,
        x_integer_ctrl: old_x_integer_ctrl,
        x_logical_ctrl: old_x_logical_ctrl,
        x_character_ctrl: old_x_character_ctrl,
        using_velocity_time_centering: old_using_velocity_time_centering,
        steps_before_use_velocity_time_centering: old_steps_before_use_velocity_time_centering,
        include_l_in_velocity_time_centering: old_include_l_in_velocity_time_centering,
        include_p_in_velocity_time_centering: old_include_p_in_velocity_time_centering,
        l_theta_for_velocity_time_centering: old_l_theta_for_velocity_time_centering,
        p_theta_for_velocity_time_centering: old_p_theta_for_velocity_time_centering,
        max_logt_for_include_p_and_l_in_velocity_time_centering: old_max_logt_for_include_p_and_l_in_velocity_time_centering,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: old_use_p_d_1_div_rho_form_of_work_when_time_centering_velocity,
        include_mlt_pturb_in_thermodynamic_gradients: old_include_mlt_pturb_in_thermodynamic_gradients,
        include_mlt_in_velocity_time_centering: old_include_mlt_in_velocity_time_centering,
        use_rsp_form_of_scale_height: old_use_rsp_form_of_scale_height,
        do_normalize_dqs_as_part_of_set_qs: old_do_normalize_dqs_as_part_of_set_qs,
        op_split_burn_min_t: old_op_split_burn_min_t,
        op_split_burn_eps: old_op_split_burn_eps,
        op_split_burn_odescal: old_op_split_burn_odescal,
        op_split_burn_eps_nuc_infall_limit: old_op_split_burn_eps_nuc_infall_limit,
        op_split_burn_min_t_for_variable_t_solver: old_op_split_burn_min_t_for_variable_t_solver,
        burn_steps_hard_limit: old_burn_steps_hard_limit,
        nonlocal_nico_decay_heat: old_nonlocal_nico_decay_heat,
        nonlocal_nico_kap_gamma: old_nonlocal_nico_kap_gamma,
        dtau_gamma_nico_decay_heat: old_dtau_gamma_nico_decay_heat,
        do_premix_heating: old_do_premix_heating,
        sig_term_limit: old_sig_term_limit,
        fe56ec_fake_factor: old_fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor: old_min_t_for_fe56ec_fake_factor,
        max_conv_vel_div_csound: old_max_conv_vel_div_csound,
        henyey_mlt_y_param: old_henyey_mlt_y_param,
        henyey_mlt_nu_param: old_henyey_mlt_nu_param,
        steps_before_use_tdc: old_steps_before_use_tdc,
        tdc_alpha_d: old_tdc_alpha_d,
        tdc_alpha_r: old_tdc_alpha_r,
        tdc_alpha_pt: old_tdc_alpha_pt,
        tdc_alpha_c: old_tdc_alpha_c,
        tdc_alpha_s: old_tdc_alpha_s,
        tdc_alpha_m: old_tdc_alpha_m,
        include_mlt_corr_to_tdc: old_include_mlt_corr_to_tdc,
        tdc_include_eturb_in_energy_equation: old_tdc_include_eturb_in_energy_equation,
        rti_flag: old_rti_flag,
        alpha_rti_diffusion_factor: old_alpha_rti_diffusion_factor,
        dedt_rti_diffusion_factor: old_dedt_rti_diffusion_factor,
        dudt_rti_diffusion_factor: old_dudt_rti_diffusion_factor,
        dlnddt_rti_diffusion_factor: old_dlnddt_rti_diffusion_factor,
        composition_rti_diffusion_factor: old_composition_rti_diffusion_factor,
        alpha_rti_src_min_v_div_cs: old_alpha_rti_src_min_v_div_cs,
        alpha_rti_src_min_q: old_alpha_rti_src_min_q,
        alpha_rti_src_max_q: old_alpha_rti_src_max_q,
        rti_a: old_rti_a,
        rti_b: old_rti_b,
        rti_c: old_rti_c,
        rti_d: old_rti_d,
        rti_max_alpha: old_rti_max_alpha,
        rti_smooth_mass: old_rti_smooth_mass,
        rti_smooth_iterations: old_rti_smooth_iterations,
        rti_smooth_fraction: old_rti_smooth_fraction,
        rti_min_dm_behind_shock_for_full_on: old_rti_min_dm_behind_shock_for_full_on,
        rti_m_no_boost: old_rti_m_no_boost,
        rti_m_full_boost: old_rti_m_full_boost,
        rti_log_max_boost: old_rti_log_max_boost,
        rti_dm_for_center_eta_nondecreasing: old_rti_dm_for_center_eta_nondecreasing,
        rti_d_mix_floor: old_rti_d_mix_floor,
        warning_limit_for_max_residual: old_warning_limit_for_max_residual,
        rti_min_m_for_d_mix_floor: old_rti_min_m_for_d_mix_floor,
        min_m_rti_factors_full_off: old_min_m_rti_factors_full_off,
        max_m_rti_factors_full_on: old_max_m_rti_factors_full_on,
        rti_c_x_factor: old_rti_c_x_factor,
        rti_c_x0_frac: old_rti_c_x0_frac,
        use_drag_energy: old_use_drag_energy,
        drag_coefficient: old_drag_coefficient,
        min_q_for_drag: old_min_q_for_drag,
        mlt_pturb_factor: old_mlt_pturb_factor,
        use_pvsc_art_visc: old_use_pvsc_art_visc,
        pvsc_cq: old_pvsc_cq,
        pvsc_zshock: old_pvsc_zshock,
        use_time_centered_eps_grav: old_use_time_centered_eps_grav,
        include_composition_in_eps_grav: old_include_composition_in_eps_grav,
        eps_grav_factor: old_eps_grav_factor,
        gamma_ln_s_eps_grav_full_on: old_gamma_ln_s_eps_grav_full_on,
        gamma_ln_s_eps_grav_full_off: old_gamma_ln_s_eps_grav_full_off,
        use_gravity_rotation_correction: old_use_gravity_rotation_correction,
        use_mass_corrections: old_use_mass_corrections,
        use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn: old_use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn,
        use_dprad_dm_form_of_t_gradient_eqn: old_use_dprad_dm_form_of_t_gradient_eqn,
        use_flux_limiting_with_dprad_dm_form: old_use_flux_limiting_with_dprad_dm_form,
        min_kap_for_dprad_dm_eqn: old_min_kap_for_dprad_dm_eqn,
        use_rsp_l_eqn_outer_bc: old_use_rsp_l_eqn_outer_bc,
        velocity_q_upper_bound: old_velocity_q_upper_bound,
        velocity_tau_lower_bound: old_velocity_tau_lower_bound,
        velocity_logt_lower_bound: old_velocity_logt_lower_bound,
        max_dt_yrs_for_velocity_logt_lower_bound: old_max_dt_yrs_for_velocity_logt_lower_bound,
        do_burn: old_do_burn,
        do_mix: old_do_mix,
        mix_factor: old_mix_factor,
        include_l_in_correction_limits: old_include_l_in_correction_limits,
        include_v_in_correction_limits: old_include_v_in_correction_limits,
        include_u_in_correction_limits: old_include_u_in_correction_limits,
        include_w_in_correction_limits: old_include_w_in_correction_limits,
        correction_xa_limit: old_correction_xa_limit,
        ignore_species_in_max_correction: old_ignore_species_in_max_correction,
        xa_scale: old_xa_scale,
        min_chem_eqn_scale: old_min_chem_eqn_scale,
        dedt_eqn_r_scale: old_dedt_eqn_r_scale,
        convergence_ignore_equl_residuals: old_convergence_ignore_equl_residuals,
        convergence_ignore_alpha_rti_residuals: old_convergence_ignore_alpha_rti_residuals,
        tol_residual_norm1: old_tol_residual_norm1,
        tol_max_residual1: old_tol_max_residual1,
        iter_for_resid_tol2: old_iter_for_resid_tol2,
        tol_residual_norm2: old_tol_residual_norm2,
        tol_max_residual2: old_tol_max_residual2,
        iter_for_resid_tol3: old_iter_for_resid_tol3,
        tol_residual_norm3: old_tol_residual_norm3,
        tol_max_residual3: old_tol_max_residual3,
        use_gold_tolerances: old_use_gold_tolerances,
        steps_before_use_gold_tolerances: old_steps_before_use_gold_tolerances,
        max_t_for_gold_tolerances: old_max_t_for_gold_tolerances,
        gold_tol_residual_norm1: old_gold_tol_residual_norm1,
        gold_tol_max_residual1: old_gold_tol_max_residual1,
        gold_iter_for_resid_tol2: old_gold_iter_for_resid_tol2,
        gold_tol_residual_norm2: old_gold_tol_residual_norm2,
        gold_tol_max_residual2: old_gold_tol_max_residual2,
        gold_iter_for_resid_tol3: old_gold_iter_for_resid_tol3,
        gold_tol_residual_norm3: old_gold_tol_residual_norm3,
        gold_tol_max_residual3: old_gold_tol_max_residual3,
        use_gold2_tolerances: old_use_gold2_tolerances,
        steps_before_use_gold2_tolerances: old_steps_before_use_gold2_tolerances,
        gold2_tol_residual_norm1: old_gold2_tol_residual_norm1,
        gold2_tol_max_residual1: old_gold2_tol_max_residual1,
        gold2_iter_for_resid_tol2: old_gold2_iter_for_resid_tol2,
        gold2_tol_residual_norm2: old_gold2_tol_residual_norm2,
        gold2_tol_max_residual2: old_gold2_tol_max_residual2,
        gold2_iter_for_resid_tol3: old_gold2_iter_for_resid_tol3,
        gold2_tol_residual_norm3: old_gold2_tol_residual_norm3,
        gold2_tol_max_residual3: old_gold2_tol_max_residual3,
        solver_itermin: old_solver_itermin,
        solver_test_partials_dx_0: old_solver_test_partials_dx_0,
        solver_test_partials_k: old_solver_test_partials_k,
        solver_test_partials_k_low: old_solver_test_partials_k_low,
        solver_test_partials_k_high: old_solver_test_partials_k_high,
        solver_test_partials_call_number: old_solver_test_partials_call_number,
        solver_test_partials_iter_number: old_solver_test_partials_iter_number,
        solver_test_partials_var_name: old_solver_test_partials_var_name,
        solver_test_partials_show_dx_var_name: old_solver_test_partials_show_dx_var_name,
        solver_test_partials_sink_name: old_solver_test_partials_sink_name,
        solver_test_partials_equ_name: old_solver_test_partials_equ_name,
        solver_test_eos_partials: old_solver_test_eos_partials,
        solver_test_kap_partials: old_solver_test_kap_partials,
        solver_test_net_partials: old_solver_test_net_partials,
        solver_test_atm_partials: old_solver_test_atm_partials,
        solver_test_partials_write_eos_call_info: old_solver_test_partials_write_eos_call_info,
        solver_itermin_until_reduce_min_corr_coeff: old_solver_itermin_until_reduce_min_corr_coeff,
        solver_reduced_min_corr_coeff: old_solver_reduced_min_corr_coeff,
        tiny_corr_coeff_limit: old_tiny_corr_coeff_limit,
        scale_correction_norm: old_scale_correction_norm,
        corr_param_factor: old_corr_param_factor,
        scale_max_correction: old_scale_max_correction,
        ignore_too_large_correction: old_ignore_too_large_correction,
        corr_coeff_limit: old_corr_coeff_limit,
        tiny_corr_factor: old_tiny_corr_factor,
        ignore_min_corr_coeff_for_scale_max_correction: old_ignore_min_corr_coeff_for_scale_max_correction,
        corr_norm_jump_limit: old_corr_norm_jump_limit,
        max_corr_jump_limit: old_max_corr_jump_limit,
        resid_norm_jump_limit: old_resid_norm_jump_limit,
        max_resid_jump_limit: old_max_resid_jump_limit,
        tol_correction_high_t_limit: old_tol_correction_high_t_limit,
        tol_correction_norm_high_t: old_tol_correction_norm_high_t,
        tol_max_correction_high_t: old_tol_max_correction_high_t,
        tol_correction_extreme_t_limit: old_tol_correction_extreme_t_limit,
        tol_correction_norm_extreme_t: old_tol_correction_norm_extreme_t,
        tol_max_correction_extreme_t: old_tol_max_correction_extreme_t,
        tol_bad_max_correction: old_tol_bad_max_correction,
        bad_max_correction_series_limit: old_bad_max_correction_series_limit,
        relax_use_gold_tolerances: old_relax_use_gold_tolerances,
        relax_solver_iters_timestep_limit: old_relax_solver_iters_timestep_limit,
        relax_tol_correction_norm: old_relax_tol_correction_norm,
        relax_tol_max_correction: old_relax_tol_max_correction,
        relax_tol_residual_norm1: old_relax_tol_residual_norm1,
        relax_tol_max_residual1: old_relax_tol_max_residual1,
        relax_iter_for_resid_tol2: old_relax_iter_for_resid_tol2,
        relax_tol_residual_norm2: old_relax_tol_residual_norm2,
        relax_tol_max_residual2: old_relax_tol_max_residual2,
        relax_iter_for_resid_tol3: old_relax_iter_for_resid_tol3,
        relax_tol_residual_norm3: old_relax_tol_residual_norm3,
        relax_tol_max_residual3: old_relax_tol_max_residual3,
        relax_maxt_for_gold_tolerances: old_relax_maxt_for_gold_tolerances,
        min_xa_hard_limit: old_min_xa_hard_limit,
        min_xa_hard_limit_for_hight: old_min_xa_hard_limit_for_hight,
        logt_max_for_min_xa_hard_limit: old_logt_max_for_min_xa_hard_limit,
        logt_min_for_min_xa_hard_limit_for_hight: old_logt_min_for_min_xa_hard_limit_for_hight,
        sum_xa_hard_limit: old_sum_xa_hard_limit,
        sum_xa_hard_limit_for_hight: old_sum_xa_hard_limit_for_hight,
        logt_max_for_sum_xa_hard_limit: old_logt_max_for_sum_xa_hard_limit,
        logt_min_for_sum_xa_hard_limit_for_hight: old_logt_min_for_sum_xa_hard_limit_for_hight,
        do_solver_damping_for_neg_xa: old_do_solver_damping_for_neg_xa,
        scale_max_correction_for_negative_surf_lum: old_scale_max_correction_for_negative_surf_lum,
        max_frac_for_negative_surf_lum: old_max_frac_for_negative_surf_lum,
        hydro_mtx_max_allowed_abs_dlogt: old_hydro_mtx_max_allowed_abs_dlogt,
        hydro_mtx_max_allowed_abs_dlogrho: old_hydro_mtx_max_allowed_abs_dlogrho,
        min_logt_for_hydro_mtx_max_allowed: old_min_logt_for_hydro_mtx_max_allowed,
        hydro_mtx_max_allowed_logt: old_hydro_mtx_max_allowed_logt,
        hydro_mtx_max_allowed_logrho: old_hydro_mtx_max_allowed_logrho,
        hydro_mtx_min_allowed_logt: old_hydro_mtx_min_allowed_logt,
        hydro_mtx_min_allowed_logrho: old_hydro_mtx_min_allowed_logrho,
        xa_clip_limit: old_xa_clip_limit,
        rti_energy_floor: old_rti_energy_floor,
        max_num_surf_revisions: old_max_num_surf_revisions,
        max_abs_rel_change_surf_lns: old_max_abs_rel_change_surf_lns,
        max_tries_for_implicit_wind: old_max_tries_for_implicit_wind,
        iwind_tolerance: old_iwind_tolerance,
        iwind_lambda: old_iwind_lambda,
        include_rotation_in_total_energy: old_include_rotation_in_total_energy,
        absolute_cumulative_energy_err: old_absolute_cumulative_energy_err,
        stop_for_bad_nums: old_stop_for_bad_nums,
        use_dgesvx_in_bcyclic: old_use_dgesvx_in_bcyclic,
        use_equilibration_in_dgesvx: old_use_equilibration_in_dgesvx,
        report_min_rcond_from_dgesxv: old_report_min_rcond_from_dgesxv,
        mix_wind: old_mix_wind,
        ts_stop: old_ts_stop,
        output: old_output,
        misc: old_misc,
        diffusion: old_diffusion,
        op_mono: old_op_mono,
        colors: old_colors,
    } = old;
    let StarControls {
        initial_mass: new_initial_mass,
        initial_z: new_initial_z,
        initial_y: new_initial_y,
        initial_he3: new_initial_he3,
        zbase: new_zbase,
        zams_filename: new_zams_filename,
        max_model_number: new_max_model_number,
        max_age: new_max_age,
        max_age_in_seconds: new_max_age_in_seconds,
        max_number_retries: new_max_number_retries,
        relax_max_number_retries: new_relax_max_number_retries,
        relax_dy: new_relax_dy,
        relax_dlnz: new_relax_dlnz,
        max_years_for_timestep: new_max_years_for_timestep,
        min_timestep_limit: new_min_timestep_limit,
        mixing_length_alpha: new_mixing_length_alpha,
        mlt_option: new_mlt_option,
        use_ledoux_criterion: new_use_ledoux_criterion,
        alpha_semiconvection: new_alpha_semiconvection,
        semiconvection_option: new_semiconvection_option,
        thermohaline_coeff: new_thermohaline_coeff,
        thermohaline_option: new_thermohaline_option,
        pextra_factor: new_pextra_factor,
        do_starspots: new_do_starspots,
        fspot: new_fspot,
        xspot: new_xspot,
        min_d_mix: new_min_d_mix,
        remove_mixing_glitches: new_remove_mixing_glitches,
        redo_conv_for_dr_lt_mixing_length: new_redo_conv_for_dr_lt_mixing_length,
        atm_option: new_atm_option,
        atm_table: new_atm_table,
        atm_off_table_option: new_atm_off_table_option,
        atm_t_tau_relation: new_atm_t_tau_relation,
        atm_t_tau_opacity: new_atm_t_tau_opacity,
        atm_t_tau_errtol: new_atm_t_tau_errtol,
        atm_t_tau_max_iters: new_atm_t_tau_max_iters,
        atm_t_tau_max_steps: new_atm_t_tau_max_steps,
        atm_build_tau_outer: new_atm_build_tau_outer,
        atm_build_dlogtau: new_atm_build_dlogtau,
        atm_build_errtol: new_atm_build_errtol,
        atm_irradiated_opacity: new_atm_irradiated_opacity,
        atm_irradiated_errtol: new_atm_irradiated_errtol,
        atm_irradiated_max_iters: new_atm_irradiated_max_iters,
        atm_irradiated_t_eq: new_atm_irradiated_t_eq,
        atm_irradiated_kap_v_div_kap_th: new_atm_irradiated_kap_v_div_kap_th,
        atm_irradiated_kap_v: new_atm_irradiated_kap_v,
        atm_irradiated_p_surf: new_atm_irradiated_p_surf,
        tau_factor: new_tau_factor,
        opacity_factor: new_opacity_factor,
        use_simple_es_for_kap: new_use_simple_es_for_kap,
        use_starting_composition_for_kap: new_use_starting_composition_for_kap,
        opacity_max: new_opacity_max,
        opacity_min: new_opacity_min,
        non_nuc_neu_factor: new_non_nuc_neu_factor,
        max_logt_for_net: new_max_logt_for_net,
        net_logtcut_lo: new_net_logtcut_lo,
        net_logtcut_lim: new_net_logtcut_lim,
        max_abar_for_burning: new_max_abar_for_burning,
        op_split_burn: new_op_split_burn,
        eps_nuc_factor: new_eps_nuc_factor,
        dxdt_nuc_factor: new_dxdt_nuc_factor,
        weak_rate_factor: new_weak_rate_factor,
        reaction_neuqs_factor: new_reaction_neuqs_factor,
        max_abs_eps_nuc: new_max_abs_eps_nuc,
        screening_mode: new_screening_mode,
        screening_mode_name: new_screening_mode_name,
        calculate_brunt_b: new_calculate_brunt_b,
        calculate_brunt_n2: new_calculate_brunt_n2,
        add_atmosphere_to_pulse_data: new_add_atmosphere_to_pulse_data,
        write_pulse_data_with_profile: new_write_pulse_data_with_profile,
        add_center_point_to_pulse_data: new_add_center_point_to_pulse_data,
        add_double_points_to_pulse_data: new_add_double_points_to_pulse_data,
        interpolate_rho_for_pulse_data: new_interpolate_rho_for_pulse_data,
        threshold_grad_mu_for_double_point: new_threshold_grad_mu_for_double_point,
        max_number_of_double_points: new_max_number_of_double_points,
        gyre_data_schema: new_gyre_data_schema,
        fgong_ivers: new_fgong_ivers,
        format_for_osc_data: new_format_for_osc_data,
        fgong_zero_a_inside_r: new_fgong_zero_a_inside_r,
        energy_eqn_option: new_energy_eqn_option,
        no_dedt_form_during_relax: new_no_dedt_form_during_relax,
        okay_to_remesh: new_okay_to_remesh,
        mesh_delta_coeff: new_mesh_delta_coeff,
        varcontrol_target: new_varcontrol_target,
        solver_max_tries_before_reject: new_solver_max_tries_before_reject,
        max_tries1: new_max_tries1,
        max_tries_for_retry: new_max_tries_for_retry,
        max_tries_after_5_retries: new_max_tries_after_5_retries,
        max_tries_after_10_retries: new_max_tries_after_10_retries,
        max_tries_after_20_retries: new_max_tries_after_20_retries,
        tol_correction_norm: new_tol_correction_norm,
        tol_max_correction: new_tol_max_correction,
        v_flag: new_v_flag,
        u_flag: new_u_flag,
        rotation_flag: new_rotation_flag,
        w_div_wc_flag: new_w_div_wc_flag,
        j_rot_flag: new_j_rot_flag,
        d_omega_flag: new_d_omega_flag,
        am_nu_rot_flag: new_am_nu_rot_flag,
        rsp_flag: new_rsp_flag,
        set_rho_to_dm_div_dv: new_set_rho_to_dm_div_dv,
        rsp2_flag: new_rsp2_flag,
        do_element_diffusion: new_do_element_diffusion,
        do_conv_premix: new_do_conv_premix,
        do_phase_separation: new_do_phase_separation,
        do_phase_separation_heating: new_do_phase_separation_heating,
        phase_separation_option: new_phase_separation_option,
        irradiation_flux: new_irradiation_flux,
        column_depth_for_irradiation: new_column_depth_for_irradiation,
        use_momentum_outer_bc: new_use_momentum_outer_bc,
        use_zero_pgas_outer_bc: new_use_zero_pgas_outer_bc,
        use_compression_outer_bc: new_use_compression_outer_bc,
        use_fixed_psurf_outer_bc: new_use_fixed_psurf_outer_bc,
        fixed_psurf: new_fixed_psurf,
        use_fixed_vsurf_outer_bc: new_use_fixed_vsurf_outer_bc,
        fixed_vsurf: new_fixed_vsurf,
        mass_change: new_mass_change,
        accrete_same_as_surface: new_accrete_same_as_surface,
        accrete_given_mass_fractions: new_accrete_given_mass_fractions,
        accretion_h1: new_accretion_h1,
        accretion_he4: new_accretion_he4,
        accretion_species_id: new_accretion_species_id,
        accretion_species_xa: new_accretion_species_xa,
        super_eddington_scaling_factor: new_super_eddington_scaling_factor,
        hot_wind_full_on_t: new_hot_wind_full_on_t,
        cool_wind_full_on_t: new_cool_wind_full_on_t,
        reimers_scaling_factor: new_reimers_scaling_factor,
        blocker_scaling_factor: new_blocker_scaling_factor,
        vink_scaling_factor: new_vink_scaling_factor,
        dutch_scaling_factor: new_dutch_scaling_factor,
        cool_wind_rgb_scheme: new_cool_wind_rgb_scheme,
        cool_wind_agb_scheme: new_cool_wind_agb_scheme,
        stop_near_zams: new_stop_near_zams,
        lnuc_div_l_zams_limit: new_lnuc_div_l_zams_limit,
        xa_central_lower_limit_species: new_xa_central_lower_limit_species,
        xa_central_lower_limit: new_xa_central_lower_limit,
        xa_central_upper_limit_species: new_xa_central_upper_limit_species,
        xa_central_upper_limit: new_xa_central_upper_limit,
        log_l_upper_limit: new_log_l_upper_limit,
        log_l_lower_limit: new_log_l_lower_limit,
        teff_upper_limit: new_teff_upper_limit,
        teff_lower_limit: new_teff_lower_limit,
        log_teff_upper_limit: new_log_teff_upper_limit,
        log_teff_lower_limit: new_log_teff_lower_limit,
        log_center_temp_upper_limit: new_log_center_temp_upper_limit,
        log_center_temp_lower_limit: new_log_center_temp_lower_limit,
        log_center_density_upper_limit: new_log_center_density_upper_limit,
        log_center_density_lower_limit: new_log_center_density_lower_limit,
        log_max_temp_upper_limit: new_log_max_temp_upper_limit,
        log_g_upper_limit: new_log_g_upper_limit,
        log_g_lower_limit: new_log_g_lower_limit,
        log_psurf_upper_limit: new_log_psurf_upper_limit,
        log_rsurf_upper_limit: new_log_rsurf_upper_limit,
        center_r_lower_limit: new_center_r_lower_limit,
        he_core_mass_limit: new_he_core_mass_limit,
        co_core_mass_limit: new_co_core_mass_limit,
        one_core_mass_limit: new_one_core_mass_limit,
        envelope_mass_limit: new_envelope_mass_limit,
        he_layer_mass_lower_limit: new_he_layer_mass_lower_limit,
        power_nuc_burn_upper_limit: new_power_nuc_burn_upper_limit,
        power_nuc_burn_lower_limit: new_power_nuc_burn_lower_limit,
        power_he_burn_upper_limit: new_power_he_burn_upper_limit,
        star_mass_max_limit: new_star_mass_max_limit,
        star_mass_min_limit: new_star_mass_min_limit,
        remnant_mass_min_limit: new_remnant_mass_min_limit,
        star_species_mass_min_limit: new_star_species_mass_min_limit,
        star_species_mass_min_limit_iso: new_star_species_mass_min_limit_iso,
        star_species_mass_max_limit: new_star_species_mass_max_limit,
        star_species_mass_max_limit_iso: new_star_species_mass_max_limit_iso,
        fe_core_infall_limit: new_fe_core_infall_limit,
        v_surf_div_v_kh_upper_limit: new_v_surf_div_v_kh_upper_limit,
        gamma_center_limit: new_gamma_center_limit,
        v_surf_div_v_esc_limit: new_v_surf_div_v_esc_limit,
        surf_omega_div_omega_crit_limit: new_surf_omega_div_omega_crit_limit,
        conv_core_gap_dq_limit: new_conv_core_gap_dq_limit,
        stop_at_phase_tp_agb: new_stop_at_phase_tp_agb,
        stop_at_phase_c_burn: new_stop_at_phase_c_burn,
        stop_at_phase_ne_burn: new_stop_at_phase_ne_burn,
        stop_at_phase_o_burn: new_stop_at_phase_o_burn,
        rsp_max_num_periods: new_rsp_max_num_periods,
        rsp_target_steps_per_cycle: new_rsp_target_steps_per_cycle,
        rsp_mass: new_rsp_mass,
        rsp_teff: new_rsp_teff,
        rsp_l: new_rsp_l,
        rsp_x: new_rsp_x,
        rsp_z: new_rsp_z,
        rsp: new_rsp,
        rsp2: new_rsp2,
        use_other_cgrav: new_use_other_cgrav,
        use_other_alpha_mlt: new_use_other_alpha_mlt,
        use_other_opacity_factor: new_use_other_opacity_factor,
        use_other_before_struct_burn_mix: new_use_other_before_struct_burn_mix,
        use_other_solver_monitor: new_use_other_solver_monitor,
        use_other_wind: new_use_other_wind,
        use_other_adjust_mdot: new_use_other_adjust_mdot,
        use_other_j_for_adjust_j_lost: new_use_other_j_for_adjust_j_lost,
        use_other_torque: new_use_other_torque,
        use_other_torque_implicit: new_use_other_torque_implicit,
        use_other_energy: new_use_other_energy,
        use_other_eps_grav: new_use_other_eps_grav,
        use_other_neu: new_use_other_neu,
        use_other_kap: new_use_other_kap,
        report_solver_progress: new_report_solver_progress,
        solver_show_correction_info: new_solver_show_correction_info,
        solver_check_everything: new_solver_check_everything,
        trace_solver_damping: new_trace_solver_damping,
        use_other_split_burn: new_use_other_split_burn,
        use_other_after_struct_burn_mix: new_use_other_after_struct_burn_mix,
        use_other_am_mixing: new_use_other_am_mixing,
        use_other_eval_fp_ft: new_use_other_eval_fp_ft,
        use_other_eval_i_rot: new_use_other_eval_i_rot,
        use_other_remove_surface: new_use_other_remove_surface,
        tdc_hydro_use_mass_interp_face_values: new_tdc_hydro_use_mass_interp_face_values,
        tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation: new_tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation,
        tdc_use_density_form_for_eddy_viscosity: new_tdc_use_density_form_for_eddy_viscosity,
        use_other_mlt_results: new_use_other_mlt_results,
        use_other_accreting_state: new_use_other_accreting_state,
        use_other_close_gaps: new_use_other_close_gaps,
        use_other_d_mix: new_use_other_d_mix,
        use_other_brunt_smoothing: new_use_other_brunt_smoothing,
        use_other_brunt: new_use_other_brunt,
        use_other_screening: new_use_other_screening,
        use_other_rate_get: new_use_other_rate_get,
        use_other_surface_pt: new_use_other_surface_pt,
        use_other_pressure: new_use_other_pressure,
        use_other_overshooting_scheme: new_use_other_overshooting_scheme,
        use_other_momentum: new_use_other_momentum,
        use_other_momentum_implicit: new_use_other_momentum_implicit,
        x_ctrl: new_x_ctrl,
        x_integer_ctrl: new_x_integer_ctrl,
        x_logical_ctrl: new_x_logical_ctrl,
        x_character_ctrl: new_x_character_ctrl,
        using_velocity_time_centering: new_using_velocity_time_centering,
        steps_before_use_velocity_time_centering: new_steps_before_use_velocity_time_centering,
        include_l_in_velocity_time_centering: new_include_l_in_velocity_time_centering,
        include_p_in_velocity_time_centering: new_include_p_in_velocity_time_centering,
        l_theta_for_velocity_time_centering: new_l_theta_for_velocity_time_centering,
        p_theta_for_velocity_time_centering: new_p_theta_for_velocity_time_centering,
        max_logt_for_include_p_and_l_in_velocity_time_centering: new_max_logt_for_include_p_and_l_in_velocity_time_centering,
        use_p_d_1_div_rho_form_of_work_when_time_centering_velocity: new_use_p_d_1_div_rho_form_of_work_when_time_centering_velocity,
        include_mlt_pturb_in_thermodynamic_gradients: new_include_mlt_pturb_in_thermodynamic_gradients,
        include_mlt_in_velocity_time_centering: new_include_mlt_in_velocity_time_centering,
        use_rsp_form_of_scale_height: new_use_rsp_form_of_scale_height,
        do_normalize_dqs_as_part_of_set_qs: new_do_normalize_dqs_as_part_of_set_qs,
        op_split_burn_min_t: new_op_split_burn_min_t,
        op_split_burn_eps: new_op_split_burn_eps,
        op_split_burn_odescal: new_op_split_burn_odescal,
        op_split_burn_eps_nuc_infall_limit: new_op_split_burn_eps_nuc_infall_limit,
        op_split_burn_min_t_for_variable_t_solver: new_op_split_burn_min_t_for_variable_t_solver,
        burn_steps_hard_limit: new_burn_steps_hard_limit,
        nonlocal_nico_decay_heat: new_nonlocal_nico_decay_heat,
        nonlocal_nico_kap_gamma: new_nonlocal_nico_kap_gamma,
        dtau_gamma_nico_decay_heat: new_dtau_gamma_nico_decay_heat,
        do_premix_heating: new_do_premix_heating,
        sig_term_limit: new_sig_term_limit,
        fe56ec_fake_factor: new_fe56ec_fake_factor,
        min_t_for_fe56ec_fake_factor: new_min_t_for_fe56ec_fake_factor,
        max_conv_vel_div_csound: new_max_conv_vel_div_csound,
        henyey_mlt_y_param: new_henyey_mlt_y_param,
        henyey_mlt_nu_param: new_henyey_mlt_nu_param,
        steps_before_use_tdc: new_steps_before_use_tdc,
        tdc_alpha_d: new_tdc_alpha_d,
        tdc_alpha_r: new_tdc_alpha_r,
        tdc_alpha_pt: new_tdc_alpha_pt,
        tdc_alpha_c: new_tdc_alpha_c,
        tdc_alpha_s: new_tdc_alpha_s,
        tdc_alpha_m: new_tdc_alpha_m,
        include_mlt_corr_to_tdc: new_include_mlt_corr_to_tdc,
        tdc_include_eturb_in_energy_equation: new_tdc_include_eturb_in_energy_equation,
        rti_flag: new_rti_flag,
        alpha_rti_diffusion_factor: new_alpha_rti_diffusion_factor,
        dedt_rti_diffusion_factor: new_dedt_rti_diffusion_factor,
        dudt_rti_diffusion_factor: new_dudt_rti_diffusion_factor,
        dlnddt_rti_diffusion_factor: new_dlnddt_rti_diffusion_factor,
        composition_rti_diffusion_factor: new_composition_rti_diffusion_factor,
        alpha_rti_src_min_v_div_cs: new_alpha_rti_src_min_v_div_cs,
        alpha_rti_src_min_q: new_alpha_rti_src_min_q,
        alpha_rti_src_max_q: new_alpha_rti_src_max_q,
        rti_a: new_rti_a,
        rti_b: new_rti_b,
        rti_c: new_rti_c,
        rti_d: new_rti_d,
        rti_max_alpha: new_rti_max_alpha,
        rti_smooth_mass: new_rti_smooth_mass,
        rti_smooth_iterations: new_rti_smooth_iterations,
        rti_smooth_fraction: new_rti_smooth_fraction,
        rti_min_dm_behind_shock_for_full_on: new_rti_min_dm_behind_shock_for_full_on,
        rti_m_no_boost: new_rti_m_no_boost,
        rti_m_full_boost: new_rti_m_full_boost,
        rti_log_max_boost: new_rti_log_max_boost,
        rti_dm_for_center_eta_nondecreasing: new_rti_dm_for_center_eta_nondecreasing,
        rti_d_mix_floor: new_rti_d_mix_floor,
        warning_limit_for_max_residual: new_warning_limit_for_max_residual,
        rti_min_m_for_d_mix_floor: new_rti_min_m_for_d_mix_floor,
        min_m_rti_factors_full_off: new_min_m_rti_factors_full_off,
        max_m_rti_factors_full_on: new_max_m_rti_factors_full_on,
        rti_c_x_factor: new_rti_c_x_factor,
        rti_c_x0_frac: new_rti_c_x0_frac,
        use_drag_energy: new_use_drag_energy,
        drag_coefficient: new_drag_coefficient,
        min_q_for_drag: new_min_q_for_drag,
        mlt_pturb_factor: new_mlt_pturb_factor,
        use_pvsc_art_visc: new_use_pvsc_art_visc,
        pvsc_cq: new_pvsc_cq,
        pvsc_zshock: new_pvsc_zshock,
        use_time_centered_eps_grav: new_use_time_centered_eps_grav,
        include_composition_in_eps_grav: new_include_composition_in_eps_grav,
        eps_grav_factor: new_eps_grav_factor,
        gamma_ln_s_eps_grav_full_on: new_gamma_ln_s_eps_grav_full_on,
        gamma_ln_s_eps_grav_full_off: new_gamma_ln_s_eps_grav_full_off,
        use_gravity_rotation_correction: new_use_gravity_rotation_correction,
        use_mass_corrections: new_use_mass_corrections,
        use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn: new_use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn,
        use_dprad_dm_form_of_t_gradient_eqn: new_use_dprad_dm_form_of_t_gradient_eqn,
        use_flux_limiting_with_dprad_dm_form: new_use_flux_limiting_with_dprad_dm_form,
        min_kap_for_dprad_dm_eqn: new_min_kap_for_dprad_dm_eqn,
        use_rsp_l_eqn_outer_bc: new_use_rsp_l_eqn_outer_bc,
        velocity_q_upper_bound: new_velocity_q_upper_bound,
        velocity_tau_lower_bound: new_velocity_tau_lower_bound,
        velocity_logt_lower_bound: new_velocity_logt_lower_bound,
        max_dt_yrs_for_velocity_logt_lower_bound: new_max_dt_yrs_for_velocity_logt_lower_bound,
        do_burn: new_do_burn,
        do_mix: new_do_mix,
        mix_factor: new_mix_factor,
        include_l_in_correction_limits: new_include_l_in_correction_limits,
        include_v_in_correction_limits: new_include_v_in_correction_limits,
        include_u_in_correction_limits: new_include_u_in_correction_limits,
        include_w_in_correction_limits: new_include_w_in_correction_limits,
        correction_xa_limit: new_correction_xa_limit,
        ignore_species_in_max_correction: new_ignore_species_in_max_correction,
        xa_scale: new_xa_scale,
        min_chem_eqn_scale: new_min_chem_eqn_scale,
        dedt_eqn_r_scale: new_dedt_eqn_r_scale,
        convergence_ignore_equl_residuals: new_convergence_ignore_equl_residuals,
        convergence_ignore_alpha_rti_residuals: new_convergence_ignore_alpha_rti_residuals,
        tol_residual_norm1: new_tol_residual_norm1,
        tol_max_residual1: new_tol_max_residual1,
        iter_for_resid_tol2: new_iter_for_resid_tol2,
        tol_residual_norm2: new_tol_residual_norm2,
        tol_max_residual2: new_tol_max_residual2,
        iter_for_resid_tol3: new_iter_for_resid_tol3,
        tol_residual_norm3: new_tol_residual_norm3,
        tol_max_residual3: new_tol_max_residual3,
        use_gold_tolerances: new_use_gold_tolerances,
        steps_before_use_gold_tolerances: new_steps_before_use_gold_tolerances,
        max_t_for_gold_tolerances: new_max_t_for_gold_tolerances,
        gold_tol_residual_norm1: new_gold_tol_residual_norm1,
        gold_tol_max_residual1: new_gold_tol_max_residual1,
        gold_iter_for_resid_tol2: new_gold_iter_for_resid_tol2,
        gold_tol_residual_norm2: new_gold_tol_residual_norm2,
        gold_tol_max_residual2: new_gold_tol_max_residual2,
        gold_iter_for_resid_tol3: new_gold_iter_for_resid_tol3,
        gold_tol_residual_norm3: new_gold_tol_residual_norm3,
        gold_tol_max_residual3: new_gold_tol_max_residual3,
        use_gold2_tolerances: new_use_gold2_tolerances,
        steps_before_use_gold2_tolerances: new_steps_before_use_gold2_tolerances,
        gold2_tol_residual_norm1: new_gold2_tol_residual_norm1,
        gold2_tol_max_residual1: new_gold2_tol_max_residual1,
        gold2_iter_for_resid_tol2: new_gold2_iter_for_resid_tol2,
        gold2_tol_residual_norm2: new_gold2_tol_residual_norm2,
        gold2_tol_max_residual2: new_gold2_tol_max_residual2,
        gold2_iter_for_resid_tol3: new_gold2_iter_for_resid_tol3,
        gold2_tol_residual_norm3: new_gold2_tol_residual_norm3,
        gold2_tol_max_residual3: new_gold2_tol_max_residual3,
        solver_itermin: new_solver_itermin,
        solver_test_partials_dx_0: new_solver_test_partials_dx_0,
        solver_test_partials_k: new_solver_test_partials_k,
        solver_test_partials_k_low: new_solver_test_partials_k_low,
        solver_test_partials_k_high: new_solver_test_partials_k_high,
        solver_test_partials_call_number: new_solver_test_partials_call_number,
        solver_test_partials_iter_number: new_solver_test_partials_iter_number,
        solver_test_partials_var_name: new_solver_test_partials_var_name,
        solver_test_partials_show_dx_var_name: new_solver_test_partials_show_dx_var_name,
        solver_test_partials_sink_name: new_solver_test_partials_sink_name,
        solver_test_partials_equ_name: new_solver_test_partials_equ_name,
        solver_test_eos_partials: new_solver_test_eos_partials,
        solver_test_kap_partials: new_solver_test_kap_partials,
        solver_test_net_partials: new_solver_test_net_partials,
        solver_test_atm_partials: new_solver_test_atm_partials,
        solver_test_partials_write_eos_call_info: new_solver_test_partials_write_eos_call_info,
        solver_itermin_until_reduce_min_corr_coeff: new_solver_itermin_until_reduce_min_corr_coeff,
        solver_reduced_min_corr_coeff: new_solver_reduced_min_corr_coeff,
        tiny_corr_coeff_limit: new_tiny_corr_coeff_limit,
        scale_correction_norm: new_scale_correction_norm,
        corr_param_factor: new_corr_param_factor,
        scale_max_correction: new_scale_max_correction,
        ignore_too_large_correction: new_ignore_too_large_correction,
        corr_coeff_limit: new_corr_coeff_limit,
        tiny_corr_factor: new_tiny_corr_factor,
        ignore_min_corr_coeff_for_scale_max_correction: new_ignore_min_corr_coeff_for_scale_max_correction,
        corr_norm_jump_limit: new_corr_norm_jump_limit,
        max_corr_jump_limit: new_max_corr_jump_limit,
        resid_norm_jump_limit: new_resid_norm_jump_limit,
        max_resid_jump_limit: new_max_resid_jump_limit,
        tol_correction_high_t_limit: new_tol_correction_high_t_limit,
        tol_correction_norm_high_t: new_tol_correction_norm_high_t,
        tol_max_correction_high_t: new_tol_max_correction_high_t,
        tol_correction_extreme_t_limit: new_tol_correction_extreme_t_limit,
        tol_correction_norm_extreme_t: new_tol_correction_norm_extreme_t,
        tol_max_correction_extreme_t: new_tol_max_correction_extreme_t,
        tol_bad_max_correction: new_tol_bad_max_correction,
        bad_max_correction_series_limit: new_bad_max_correction_series_limit,
        relax_use_gold_tolerances: new_relax_use_gold_tolerances,
        relax_solver_iters_timestep_limit: new_relax_solver_iters_timestep_limit,
        relax_tol_correction_norm: new_relax_tol_correction_norm,
        relax_tol_max_correction: new_relax_tol_max_correction,
        relax_tol_residual_norm1: new_relax_tol_residual_norm1,
        relax_tol_max_residual1: new_relax_tol_max_residual1,
        relax_iter_for_resid_tol2: new_relax_iter_for_resid_tol2,
        relax_tol_residual_norm2: new_relax_tol_residual_norm2,
        relax_tol_max_residual2: new_relax_tol_max_residual2,
        relax_iter_for_resid_tol3: new_relax_iter_for_resid_tol3,
        relax_tol_residual_norm3: new_relax_tol_residual_norm3,
        relax_tol_max_residual3: new_relax_tol_max_residual3,
        relax_maxt_for_gold_tolerances: new_relax_maxt_for_gold_tolerances,
        min_xa_hard_limit: new_min_xa_hard_limit,
        min_xa_hard_limit_for_hight: new_min_xa_hard_limit_for_hight,
        logt_max_for_min_xa_hard_limit: new_logt_max_for_min_xa_hard_limit,
        logt_min_for_min_xa_hard_limit_for_hight: new_logt_min_for_min_xa_hard_limit_for_hight,
        sum_xa_hard_limit: new_sum_xa_hard_limit,
        sum_xa_hard_limit_for_hight: new_sum_xa_hard_limit_for_hight,
        logt_max_for_sum_xa_hard_limit: new_logt_max_for_sum_xa_hard_limit,
        logt_min_for_sum_xa_hard_limit_for_hight: new_logt_min_for_sum_xa_hard_limit_for_hight,
        do_solver_damping_for_neg_xa: new_do_solver_damping_for_neg_xa,
        scale_max_correction_for_negative_surf_lum: new_scale_max_correction_for_negative_surf_lum,
        max_frac_for_negative_surf_lum: new_max_frac_for_negative_surf_lum,
        hydro_mtx_max_allowed_abs_dlogt: new_hydro_mtx_max_allowed_abs_dlogt,
        hydro_mtx_max_allowed_abs_dlogrho: new_hydro_mtx_max_allowed_abs_dlogrho,
        min_logt_for_hydro_mtx_max_allowed: new_min_logt_for_hydro_mtx_max_allowed,
        hydro_mtx_max_allowed_logt: new_hydro_mtx_max_allowed_logt,
        hydro_mtx_max_allowed_logrho: new_hydro_mtx_max_allowed_logrho,
        hydro_mtx_min_allowed_logt: new_hydro_mtx_min_allowed_logt,
        hydro_mtx_min_allowed_logrho: new_hydro_mtx_min_allowed_logrho,
        xa_clip_limit: new_xa_clip_limit,
        rti_energy_floor: new_rti_energy_floor,
        max_num_surf_revisions: new_max_num_surf_revisions,
        max_abs_rel_change_surf_lns: new_max_abs_rel_change_surf_lns,
        max_tries_for_implicit_wind: new_max_tries_for_implicit_wind,
        iwind_tolerance: new_iwind_tolerance,
        iwind_lambda: new_iwind_lambda,
        include_rotation_in_total_energy: new_include_rotation_in_total_energy,
        absolute_cumulative_energy_err: new_absolute_cumulative_energy_err,
        stop_for_bad_nums: new_stop_for_bad_nums,
        use_dgesvx_in_bcyclic: new_use_dgesvx_in_bcyclic,
        use_equilibration_in_dgesvx: new_use_equilibration_in_dgesvx,
        report_min_rcond_from_dgesxv: new_report_min_rcond_from_dgesxv,
        mix_wind: new_mix_wind,
        ts_stop: new_ts_stop,
        output: new_output,
        misc: new_misc,
        diffusion: new_diffusion,
        op_mono: new_op_mono,
        colors: new_colors,
    } = new;
    diff_f64(*old_initial_mass, *new_initial_mass, namelist, "initial_mass", sub, out);
    diff_f64(*old_initial_z, *new_initial_z, namelist, "initial_z", sub, out);
    diff_f64(*old_initial_y, *new_initial_y, namelist, "initial_y", sub, out);
    diff_f64(*old_initial_he3, *new_initial_he3, namelist, "initial_he3", sub, out);
    diff_f64(*old_zbase, *new_zbase, namelist, "zbase", sub, out);
    diff_string(old_zams_filename, new_zams_filename, namelist, "zams_filename", sub, out);
    diff_opt_usize(*old_max_model_number, *new_max_model_number, namelist, "max_model_number", sub, out);
    diff_f64(*old_max_age, *new_max_age, namelist, "max_age", sub, out);
    diff_opt_f64(*old_max_age_in_seconds, *new_max_age_in_seconds, namelist, "max_age_in_seconds", sub, out);
    diff_isize(*old_max_number_retries, *new_max_number_retries, namelist, "max_number_retries", sub, out);
    diff_isize(*old_relax_max_number_retries, *new_relax_max_number_retries, namelist, "relax_max_number_retries", sub, out);
    diff_f64(*old_relax_dy, *new_relax_dy, namelist, "relax_dy", sub, out);
    diff_f64(*old_relax_dlnz, *new_relax_dlnz, namelist, "relax_dlnz", sub, out);
    diff_f64(*old_max_years_for_timestep, *new_max_years_for_timestep, namelist, "max_years_for_timestep", sub, out);
    diff_f64(*old_min_timestep_limit, *new_min_timestep_limit, namelist, "min_timestep_limit", sub, out);
    diff_f64(*old_mixing_length_alpha, *new_mixing_length_alpha, namelist, "mixing_length_alpha", sub, out);
    diff_debug_eq(old_mlt_option, new_mlt_option, namelist, "mlt_option", sub, out);
    diff_bool(*old_use_ledoux_criterion, *new_use_ledoux_criterion, namelist, "use_ledoux_criterion", sub, out);
    diff_f64(*old_alpha_semiconvection, *new_alpha_semiconvection, namelist, "alpha_semiconvection", sub, out);
    diff_debug_eq(old_semiconvection_option, new_semiconvection_option, namelist, "semiconvection_option", sub, out);
    diff_f64(*old_thermohaline_coeff, *new_thermohaline_coeff, namelist, "thermohaline_coeff", sub, out);
    diff_debug_eq(old_thermohaline_option, new_thermohaline_option, namelist, "thermohaline_option", sub, out);
    diff_f64(*old_pextra_factor, *new_pextra_factor, namelist, "pextra_factor", sub, out);
    diff_bool(*old_do_starspots, *new_do_starspots, namelist, "do_starspots", sub, out);
    diff_f64(*old_fspot, *new_fspot, namelist, "fspot", sub, out);
    diff_f64(*old_xspot, *new_xspot, namelist, "xspot", sub, out);
    diff_f64(*old_min_d_mix, *new_min_d_mix, namelist, "min_d_mix", sub, out);
    diff_bool(*old_remove_mixing_glitches, *new_remove_mixing_glitches, namelist, "remove_mixing_glitches", sub, out);
    diff_bool(*old_redo_conv_for_dr_lt_mixing_length, *new_redo_conv_for_dr_lt_mixing_length, namelist, "redo_conv_for_dr_lt_mixing_length", sub, out);
    diff_debug_eq(old_atm_option, new_atm_option, namelist, "atm_option", sub, out);
    diff_string(old_atm_table, new_atm_table, namelist, "atm_table", sub, out);
    diff_string(old_atm_off_table_option, new_atm_off_table_option, namelist, "atm_off_table_option", sub, out);
    diff_debug_eq(old_atm_t_tau_relation, new_atm_t_tau_relation, namelist, "atm_t_tau_relation", sub, out);
    diff_debug_eq(old_atm_t_tau_opacity, new_atm_t_tau_opacity, namelist, "atm_t_tau_opacity", sub, out);
    diff_f64(*old_atm_t_tau_errtol, *new_atm_t_tau_errtol, namelist, "atm_t_tau_errtol", sub, out);
    diff_usize(*old_atm_t_tau_max_iters, *new_atm_t_tau_max_iters, namelist, "atm_t_tau_max_iters", sub, out);
    diff_usize(*old_atm_t_tau_max_steps, *new_atm_t_tau_max_steps, namelist, "atm_t_tau_max_steps", sub, out);
    diff_f64(*old_atm_build_tau_outer, *new_atm_build_tau_outer, namelist, "atm_build_tau_outer", sub, out);
    diff_f64(*old_atm_build_dlogtau, *new_atm_build_dlogtau, namelist, "atm_build_dlogtau", sub, out);
    diff_f64(*old_atm_build_errtol, *new_atm_build_errtol, namelist, "atm_build_errtol", sub, out);
    diff_debug_eq(old_atm_irradiated_opacity, new_atm_irradiated_opacity, namelist, "atm_irradiated_opacity", sub, out);
    diff_f64(*old_atm_irradiated_errtol, *new_atm_irradiated_errtol, namelist, "atm_irradiated_errtol", sub, out);
    diff_usize(*old_atm_irradiated_max_iters, *new_atm_irradiated_max_iters, namelist, "atm_irradiated_max_iters", sub, out);
    diff_f64(*old_atm_irradiated_t_eq, *new_atm_irradiated_t_eq, namelist, "atm_irradiated_t_eq", sub, out);
    diff_f64(*old_atm_irradiated_kap_v_div_kap_th, *new_atm_irradiated_kap_v_div_kap_th, namelist, "atm_irradiated_kap_v_div_kap_th", sub, out);
    diff_f64(*old_atm_irradiated_kap_v, *new_atm_irradiated_kap_v, namelist, "atm_irradiated_kap_v", sub, out);
    diff_f64(*old_atm_irradiated_p_surf, *new_atm_irradiated_p_surf, namelist, "atm_irradiated_p_surf", sub, out);
    diff_f64(*old_tau_factor, *new_tau_factor, namelist, "tau_factor", sub, out);
    diff_f64(*old_opacity_factor, *new_opacity_factor, namelist, "opacity_factor", sub, out);
    diff_bool(*old_use_simple_es_for_kap, *new_use_simple_es_for_kap, namelist, "use_simple_es_for_kap", sub, out);
    diff_bool(*old_use_starting_composition_for_kap, *new_use_starting_composition_for_kap, namelist, "use_starting_composition_for_kap", sub, out);
    diff_f64(*old_opacity_max, *new_opacity_max, namelist, "opacity_max", sub, out);
    diff_f64(*old_opacity_min, *new_opacity_min, namelist, "opacity_min", sub, out);
    diff_f64(*old_non_nuc_neu_factor, *new_non_nuc_neu_factor, namelist, "non_nuc_neu_factor", sub, out);
    diff_f64(*old_max_logt_for_net, *new_max_logt_for_net, namelist, "max_logt_for_net", sub, out);
    diff_f64(*old_net_logtcut_lo, *new_net_logtcut_lo, namelist, "net_logtcut_lo", sub, out);
    diff_f64(*old_net_logtcut_lim, *new_net_logtcut_lim, namelist, "net_logtcut_lim", sub, out);
    diff_f64(*old_max_abar_for_burning, *new_max_abar_for_burning, namelist, "max_abar_for_burning", sub, out);
    diff_bool(*old_op_split_burn, *new_op_split_burn, namelist, "op_split_burn", sub, out);
    diff_f64(*old_eps_nuc_factor, *new_eps_nuc_factor, namelist, "eps_nuc_factor", sub, out);
    diff_f64(*old_dxdt_nuc_factor, *new_dxdt_nuc_factor, namelist, "dxdt_nuc_factor", sub, out);
    diff_f64(*old_weak_rate_factor, *new_weak_rate_factor, namelist, "weak_rate_factor", sub, out);
    diff_f64(*old_reaction_neuqs_factor, *new_reaction_neuqs_factor, namelist, "reaction_neuqs_factor", sub, out);
    diff_f64(*old_max_abs_eps_nuc, *new_max_abs_eps_nuc, namelist, "max_abs_eps_nuc", sub, out);
    diff_debug_eq(old_screening_mode, new_screening_mode, namelist, "screening_mode", sub, out);
    diff_string(old_screening_mode_name, new_screening_mode_name, namelist, "screening_mode_name", sub, out);
    diff_bool(*old_calculate_brunt_b, *new_calculate_brunt_b, namelist, "calculate_brunt_b", sub, out);
    diff_bool(*old_calculate_brunt_n2, *new_calculate_brunt_n2, namelist, "calculate_brunt_n2", sub, out);
    diff_bool(*old_add_atmosphere_to_pulse_data, *new_add_atmosphere_to_pulse_data, namelist, "add_atmosphere_to_pulse_data", sub, out);
    diff_bool(*old_write_pulse_data_with_profile, *new_write_pulse_data_with_profile, namelist, "write_pulse_data_with_profile", sub, out);
    diff_bool(*old_add_center_point_to_pulse_data, *new_add_center_point_to_pulse_data, namelist, "add_center_point_to_pulse_data", sub, out);
    diff_bool(*old_add_double_points_to_pulse_data, *new_add_double_points_to_pulse_data, namelist, "add_double_points_to_pulse_data", sub, out);
    diff_bool(*old_interpolate_rho_for_pulse_data, *new_interpolate_rho_for_pulse_data, namelist, "interpolate_rho_for_pulse_data", sub, out);
    diff_f64(*old_threshold_grad_mu_for_double_point, *new_threshold_grad_mu_for_double_point, namelist, "threshold_grad_mu_for_double_point", sub, out);
    diff_i32(*old_max_number_of_double_points, *new_max_number_of_double_points, namelist, "max_number_of_double_points", sub, out);
    diff_i32(*old_gyre_data_schema, *new_gyre_data_schema, namelist, "gyre_data_schema", sub, out);
    diff_i32(*old_fgong_ivers, *new_fgong_ivers, namelist, "fgong_ivers", sub, out);
    diff_string(old_format_for_osc_data, new_format_for_osc_data, namelist, "format_for_osc_data", sub, out);
    diff_f64(*old_fgong_zero_a_inside_r, *new_fgong_zero_a_inside_r, namelist, "fgong_zero_a_inside_r", sub, out);
    diff_debug_eq(old_energy_eqn_option, new_energy_eqn_option, namelist, "energy_eqn_option", sub, out);
    diff_bool(*old_no_dedt_form_during_relax, *new_no_dedt_form_during_relax, namelist, "no_dedt_form_during_relax", sub, out);
    diff_bool(*old_okay_to_remesh, *new_okay_to_remesh, namelist, "okay_to_remesh", sub, out);
    diff_f64(*old_mesh_delta_coeff, *new_mesh_delta_coeff, namelist, "mesh_delta_coeff", sub, out);
    diff_f64(*old_varcontrol_target, *new_varcontrol_target, namelist, "varcontrol_target", sub, out);
    diff_usize(*old_solver_max_tries_before_reject, *new_solver_max_tries_before_reject, namelist, "solver_max_tries_before_reject", sub, out);
    diff_usize(*old_max_tries1, *new_max_tries1, namelist, "max_tries1", sub, out);
    diff_usize(*old_max_tries_for_retry, *new_max_tries_for_retry, namelist, "max_tries_for_retry", sub, out);
    diff_usize(*old_max_tries_after_5_retries, *new_max_tries_after_5_retries, namelist, "max_tries_after_5_retries", sub, out);
    diff_usize(*old_max_tries_after_10_retries, *new_max_tries_after_10_retries, namelist, "max_tries_after_10_retries", sub, out);
    diff_usize(*old_max_tries_after_20_retries, *new_max_tries_after_20_retries, namelist, "max_tries_after_20_retries", sub, out);
    diff_f64(*old_tol_correction_norm, *new_tol_correction_norm, namelist, "tol_correction_norm", sub, out);
    diff_f64(*old_tol_max_correction, *new_tol_max_correction, namelist, "tol_max_correction", sub, out);
    diff_bool(*old_v_flag, *new_v_flag, namelist, "v_flag", sub, out);
    diff_bool(*old_u_flag, *new_u_flag, namelist, "u_flag", sub, out);
    diff_bool(*old_rotation_flag, *new_rotation_flag, namelist, "rotation_flag", sub, out);
    diff_bool(*old_w_div_wc_flag, *new_w_div_wc_flag, namelist, "w_div_wc_flag", sub, out);
    diff_bool(*old_j_rot_flag, *new_j_rot_flag, namelist, "j_rot_flag", sub, out);
    diff_bool(*old_d_omega_flag, *new_d_omega_flag, namelist, "d_omega_flag", sub, out);
    diff_bool(*old_am_nu_rot_flag, *new_am_nu_rot_flag, namelist, "am_nu_rot_flag", sub, out);
    diff_bool(*old_rsp_flag, *new_rsp_flag, namelist, "rsp_flag", sub, out);
    diff_bool(*old_set_rho_to_dm_div_dv, *new_set_rho_to_dm_div_dv, namelist, "set_rho_to_dm_div_dv", sub, out);
    diff_bool(*old_rsp2_flag, *new_rsp2_flag, namelist, "rsp2_flag", sub, out);
    diff_bool(*old_do_element_diffusion, *new_do_element_diffusion, namelist, "do_element_diffusion", sub, out);
    diff_bool(*old_do_conv_premix, *new_do_conv_premix, namelist, "do_conv_premix", sub, out);
    diff_bool(*old_do_phase_separation, *new_do_phase_separation, namelist, "do_phase_separation", sub, out);
    diff_bool(*old_do_phase_separation_heating, *new_do_phase_separation_heating, namelist, "do_phase_separation_heating", sub, out);
    diff_string(old_phase_separation_option, new_phase_separation_option, namelist, "phase_separation_option", sub, out);
    diff_f64(*old_irradiation_flux, *new_irradiation_flux, namelist, "irradiation_flux", sub, out);
    diff_f64(*old_column_depth_for_irradiation, *new_column_depth_for_irradiation, namelist, "column_depth_for_irradiation", sub, out);
    diff_bool(*old_use_momentum_outer_bc, *new_use_momentum_outer_bc, namelist, "use_momentum_outer_bc", sub, out);
    diff_bool(*old_use_zero_pgas_outer_bc, *new_use_zero_pgas_outer_bc, namelist, "use_zero_pgas_outer_bc", sub, out);
    diff_bool(*old_use_compression_outer_bc, *new_use_compression_outer_bc, namelist, "use_compression_outer_bc", sub, out);
    diff_bool(*old_use_fixed_psurf_outer_bc, *new_use_fixed_psurf_outer_bc, namelist, "use_fixed_psurf_outer_bc", sub, out);
    diff_f64(*old_fixed_psurf, *new_fixed_psurf, namelist, "fixed_psurf", sub, out);
    diff_bool(*old_use_fixed_vsurf_outer_bc, *new_use_fixed_vsurf_outer_bc, namelist, "use_fixed_vsurf_outer_bc", sub, out);
    diff_f64(*old_fixed_vsurf, *new_fixed_vsurf, namelist, "fixed_vsurf", sub, out);
    diff_f64(*old_mass_change, *new_mass_change, namelist, "mass_change", sub, out);
    diff_bool(*old_accrete_same_as_surface, *new_accrete_same_as_surface, namelist, "accrete_same_as_surface", sub, out);
    diff_bool(*old_accrete_given_mass_fractions, *new_accrete_given_mass_fractions, namelist, "accrete_given_mass_fractions", sub, out);
    diff_f64(*old_accretion_h1, *new_accretion_h1, namelist, "accretion_h1", sub, out);
    diff_f64(*old_accretion_he4, *new_accretion_he4, namelist, "accretion_he4", sub, out);
    diff_slice_string(old_accretion_species_id.as_slice(), new_accretion_species_id.as_slice(), namelist, "accretion_species_id", out);
    diff_slice_f64(old_accretion_species_xa.as_slice(), new_accretion_species_xa.as_slice(), namelist, "accretion_species_xa", out);
    diff_f64(*old_super_eddington_scaling_factor, *new_super_eddington_scaling_factor, namelist, "super_eddington_scaling_factor", sub, out);
    diff_f64(*old_hot_wind_full_on_t, *new_hot_wind_full_on_t, namelist, "hot_wind_full_on_t", sub, out);
    diff_f64(*old_cool_wind_full_on_t, *new_cool_wind_full_on_t, namelist, "cool_wind_full_on_t", sub, out);
    diff_f64(*old_reimers_scaling_factor, *new_reimers_scaling_factor, namelist, "reimers_scaling_factor", sub, out);
    diff_f64(*old_blocker_scaling_factor, *new_blocker_scaling_factor, namelist, "blocker_scaling_factor", sub, out);
    diff_f64(*old_vink_scaling_factor, *new_vink_scaling_factor, namelist, "vink_scaling_factor", sub, out);
    diff_f64(*old_dutch_scaling_factor, *new_dutch_scaling_factor, namelist, "dutch_scaling_factor", sub, out);
    diff_string(old_cool_wind_rgb_scheme, new_cool_wind_rgb_scheme, namelist, "cool_wind_rgb_scheme", sub, out);
    diff_string(old_cool_wind_agb_scheme, new_cool_wind_agb_scheme, namelist, "cool_wind_agb_scheme", sub, out);
    diff_bool(*old_stop_near_zams, *new_stop_near_zams, namelist, "stop_near_zams", sub, out);
    diff_f64(*old_lnuc_div_l_zams_limit, *new_lnuc_div_l_zams_limit, namelist, "lnuc_div_l_zams_limit", sub, out);
    diff_slice_string(old_xa_central_lower_limit_species.as_slice(), new_xa_central_lower_limit_species.as_slice(), namelist, "xa_central_lower_limit_species", out);
    diff_slice_f64(old_xa_central_lower_limit.as_slice(), new_xa_central_lower_limit.as_slice(), namelist, "xa_central_lower_limit", out);
    diff_slice_string(old_xa_central_upper_limit_species.as_slice(), new_xa_central_upper_limit_species.as_slice(), namelist, "xa_central_upper_limit_species", out);
    diff_slice_f64(old_xa_central_upper_limit.as_slice(), new_xa_central_upper_limit.as_slice(), namelist, "xa_central_upper_limit", out);
    diff_opt_f64(*old_log_l_upper_limit, *new_log_l_upper_limit, namelist, "log_l_upper_limit", sub, out);
    diff_opt_f64(*old_log_l_lower_limit, *new_log_l_lower_limit, namelist, "log_l_lower_limit", sub, out);
    diff_opt_f64(*old_teff_upper_limit, *new_teff_upper_limit, namelist, "teff_upper_limit", sub, out);
    diff_opt_f64(*old_teff_lower_limit, *new_teff_lower_limit, namelist, "teff_lower_limit", sub, out);
    diff_opt_f64(*old_log_teff_upper_limit, *new_log_teff_upper_limit, namelist, "log_teff_upper_limit", sub, out);
    diff_opt_f64(*old_log_teff_lower_limit, *new_log_teff_lower_limit, namelist, "log_teff_lower_limit", sub, out);
    diff_f64(*old_log_center_temp_upper_limit, *new_log_center_temp_upper_limit, namelist, "log_center_temp_upper_limit", sub, out);
    diff_opt_f64(*old_log_center_temp_lower_limit, *new_log_center_temp_lower_limit, namelist, "log_center_temp_lower_limit", sub, out);
    diff_f64(*old_log_center_density_upper_limit, *new_log_center_density_upper_limit, namelist, "log_center_density_upper_limit", sub, out);
    diff_opt_f64(*old_log_center_density_lower_limit, *new_log_center_density_lower_limit, namelist, "log_center_density_lower_limit", sub, out);
    diff_f64(*old_log_max_temp_upper_limit, *new_log_max_temp_upper_limit, namelist, "log_max_temp_upper_limit", sub, out);
    diff_opt_f64(*old_log_g_upper_limit, *new_log_g_upper_limit, namelist, "log_g_upper_limit", sub, out);
    diff_opt_f64(*old_log_g_lower_limit, *new_log_g_lower_limit, namelist, "log_g_lower_limit", sub, out);
    diff_opt_f64(*old_log_psurf_upper_limit, *new_log_psurf_upper_limit, namelist, "log_psurf_upper_limit", sub, out);
    diff_opt_f64(*old_log_rsurf_upper_limit, *new_log_rsurf_upper_limit, namelist, "log_rsurf_upper_limit", sub, out);
    diff_opt_f64(*old_center_r_lower_limit, *new_center_r_lower_limit, namelist, "center_r_lower_limit", sub, out);
    diff_opt_f64(*old_he_core_mass_limit, *new_he_core_mass_limit, namelist, "he_core_mass_limit", sub, out);
    diff_opt_f64(*old_co_core_mass_limit, *new_co_core_mass_limit, namelist, "co_core_mass_limit", sub, out);
    diff_opt_f64(*old_one_core_mass_limit, *new_one_core_mass_limit, namelist, "one_core_mass_limit", sub, out);
    diff_f64(*old_envelope_mass_limit, *new_envelope_mass_limit, namelist, "envelope_mass_limit", sub, out);
    diff_f64(*old_he_layer_mass_lower_limit, *new_he_layer_mass_lower_limit, namelist, "he_layer_mass_lower_limit", sub, out);
    diff_opt_f64(*old_power_nuc_burn_upper_limit, *new_power_nuc_burn_upper_limit, namelist, "power_nuc_burn_upper_limit", sub, out);
    diff_opt_f64(*old_power_nuc_burn_lower_limit, *new_power_nuc_burn_lower_limit, namelist, "power_nuc_burn_lower_limit", sub, out);
    diff_opt_f64(*old_power_he_burn_upper_limit, *new_power_he_burn_upper_limit, namelist, "power_he_burn_upper_limit", sub, out);
    diff_f64(*old_star_mass_max_limit, *new_star_mass_max_limit, namelist, "star_mass_max_limit", sub, out);
    diff_f64(*old_star_mass_min_limit, *new_star_mass_min_limit, namelist, "star_mass_min_limit", sub, out);
    diff_f64(*old_remnant_mass_min_limit, *new_remnant_mass_min_limit, namelist, "remnant_mass_min_limit", sub, out);
    diff_f64(*old_star_species_mass_min_limit, *new_star_species_mass_min_limit, namelist, "star_species_mass_min_limit", sub, out);
    diff_string(old_star_species_mass_min_limit_iso, new_star_species_mass_min_limit_iso, namelist, "star_species_mass_min_limit_iso", sub, out);
    diff_f64(*old_star_species_mass_max_limit, *new_star_species_mass_max_limit, namelist, "star_species_mass_max_limit", sub, out);
    diff_string(old_star_species_mass_max_limit_iso, new_star_species_mass_max_limit_iso, namelist, "star_species_mass_max_limit_iso", sub, out);
    diff_f64(*old_fe_core_infall_limit, *new_fe_core_infall_limit, namelist, "fe_core_infall_limit", sub, out);
    diff_opt_f64(*old_v_surf_div_v_kh_upper_limit, *new_v_surf_div_v_kh_upper_limit, namelist, "v_surf_div_v_kh_upper_limit", sub, out);
    diff_opt_f64(*old_gamma_center_limit, *new_gamma_center_limit, namelist, "gamma_center_limit", sub, out);
    diff_opt_f64(*old_v_surf_div_v_esc_limit, *new_v_surf_div_v_esc_limit, namelist, "v_surf_div_v_esc_limit", sub, out);
    diff_f64(*old_surf_omega_div_omega_crit_limit, *new_surf_omega_div_omega_crit_limit, namelist, "surf_omega_div_omega_crit_limit", sub, out);
    diff_f64(*old_conv_core_gap_dq_limit, *new_conv_core_gap_dq_limit, namelist, "conv_core_gap_dq_limit", sub, out);
    diff_bool(*old_stop_at_phase_tp_agb, *new_stop_at_phase_tp_agb, namelist, "stop_at_phase_tp_agb", sub, out);
    diff_bool(*old_stop_at_phase_c_burn, *new_stop_at_phase_c_burn, namelist, "stop_at_phase_c_burn", sub, out);
    diff_bool(*old_stop_at_phase_ne_burn, *new_stop_at_phase_ne_burn, namelist, "stop_at_phase_ne_burn", sub, out);
    diff_bool(*old_stop_at_phase_o_burn, *new_stop_at_phase_o_burn, namelist, "stop_at_phase_o_burn", sub, out);
    diff_isize(*old_rsp_max_num_periods, *new_rsp_max_num_periods, namelist, "rsp_max_num_periods", sub, out);
    diff_usize(*old_rsp_target_steps_per_cycle, *new_rsp_target_steps_per_cycle, namelist, "rsp_target_steps_per_cycle", sub, out);
    diff_f64(*old_rsp_mass, *new_rsp_mass, namelist, "rsp_mass", sub, out);
    diff_f64(*old_rsp_teff, *new_rsp_teff, namelist, "rsp_teff", sub, out);
    diff_f64(*old_rsp_l, *new_rsp_l, namelist, "rsp_l", sub, out);
    diff_f64(*old_rsp_x, *new_rsp_x, namelist, "rsp_x", sub, out);
    diff_f64(*old_rsp_z, *new_rsp_z, namelist, "rsp_z", sub, out);
    diff_rsp_config(old_rsp, new_rsp, namelist, sub, out);
    diff_rsp2_controls(old_rsp2, new_rsp2, namelist, sub, out);
    diff_bool(*old_use_other_cgrav, *new_use_other_cgrav, namelist, "use_other_cgrav", sub, out);
    diff_bool(*old_use_other_alpha_mlt, *new_use_other_alpha_mlt, namelist, "use_other_alpha_mlt", sub, out);
    diff_bool(*old_use_other_opacity_factor, *new_use_other_opacity_factor, namelist, "use_other_opacity_factor", sub, out);
    diff_bool(*old_use_other_before_struct_burn_mix, *new_use_other_before_struct_burn_mix, namelist, "use_other_before_struct_burn_mix", sub, out);
    diff_bool(*old_use_other_solver_monitor, *new_use_other_solver_monitor, namelist, "use_other_solver_monitor", sub, out);
    diff_bool(*old_use_other_wind, *new_use_other_wind, namelist, "use_other_wind", sub, out);
    diff_bool(*old_use_other_adjust_mdot, *new_use_other_adjust_mdot, namelist, "use_other_adjust_mdot", sub, out);
    diff_bool(*old_use_other_j_for_adjust_j_lost, *new_use_other_j_for_adjust_j_lost, namelist, "use_other_j_for_adjust_j_lost", sub, out);
    diff_bool(*old_use_other_torque, *new_use_other_torque, namelist, "use_other_torque", sub, out);
    diff_bool(*old_use_other_torque_implicit, *new_use_other_torque_implicit, namelist, "use_other_torque_implicit", sub, out);
    diff_bool(*old_use_other_energy, *new_use_other_energy, namelist, "use_other_energy", sub, out);
    diff_bool(*old_use_other_eps_grav, *new_use_other_eps_grav, namelist, "use_other_eps_grav", sub, out);
    diff_bool(*old_use_other_neu, *new_use_other_neu, namelist, "use_other_neu", sub, out);
    diff_bool(*old_use_other_kap, *new_use_other_kap, namelist, "use_other_kap", sub, out);
    diff_bool(*old_report_solver_progress, *new_report_solver_progress, namelist, "report_solver_progress", sub, out);
    diff_bool(*old_solver_show_correction_info, *new_solver_show_correction_info, namelist, "solver_show_correction_info", sub, out);
    diff_bool(*old_solver_check_everything, *new_solver_check_everything, namelist, "solver_check_everything", sub, out);
    diff_bool(*old_trace_solver_damping, *new_trace_solver_damping, namelist, "trace_solver_damping", sub, out);
    diff_bool(*old_use_other_split_burn, *new_use_other_split_burn, namelist, "use_other_split_burn", sub, out);
    diff_bool(*old_use_other_after_struct_burn_mix, *new_use_other_after_struct_burn_mix, namelist, "use_other_after_struct_burn_mix", sub, out);
    diff_bool(*old_use_other_am_mixing, *new_use_other_am_mixing, namelist, "use_other_am_mixing", sub, out);
    diff_bool(*old_use_other_eval_fp_ft, *new_use_other_eval_fp_ft, namelist, "use_other_eval_fp_ft", sub, out);
    diff_bool(*old_use_other_eval_i_rot, *new_use_other_eval_i_rot, namelist, "use_other_eval_i_rot", sub, out);
    diff_bool(*old_use_other_remove_surface, *new_use_other_remove_surface, namelist, "use_other_remove_surface", sub, out);
    diff_bool(*old_tdc_hydro_use_mass_interp_face_values, *new_tdc_hydro_use_mass_interp_face_values, namelist, "tdc_hydro_use_mass_interp_face_values", sub, out);
    diff_bool(*old_tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation, *new_tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation, namelist, "tdc_alpha_m_use_explicit_mlt_vc_in_momentum_equation", sub, out);
    diff_bool(*old_tdc_use_density_form_for_eddy_viscosity, *new_tdc_use_density_form_for_eddy_viscosity, namelist, "tdc_use_density_form_for_eddy_viscosity", sub, out);
    diff_bool(*old_use_other_mlt_results, *new_use_other_mlt_results, namelist, "use_other_mlt_results", sub, out);
    diff_bool(*old_use_other_accreting_state, *new_use_other_accreting_state, namelist, "use_other_accreting_state", sub, out);
    diff_bool(*old_use_other_close_gaps, *new_use_other_close_gaps, namelist, "use_other_close_gaps", sub, out);
    diff_bool(*old_use_other_d_mix, *new_use_other_d_mix, namelist, "use_other_d_mix", sub, out);
    diff_bool(*old_use_other_brunt_smoothing, *new_use_other_brunt_smoothing, namelist, "use_other_brunt_smoothing", sub, out);
    diff_bool(*old_use_other_brunt, *new_use_other_brunt, namelist, "use_other_brunt", sub, out);
    diff_bool(*old_use_other_screening, *new_use_other_screening, namelist, "use_other_screening", sub, out);
    diff_bool(*old_use_other_rate_get, *new_use_other_rate_get, namelist, "use_other_rate_get", sub, out);
    diff_bool(*old_use_other_surface_pt, *new_use_other_surface_pt, namelist, "use_other_surface_pt", sub, out);
    diff_bool(*old_use_other_pressure, *new_use_other_pressure, namelist, "use_other_pressure", sub, out);
    diff_bool(*old_use_other_overshooting_scheme, *new_use_other_overshooting_scheme, namelist, "use_other_overshooting_scheme", sub, out);
    diff_bool(*old_use_other_momentum, *new_use_other_momentum, namelist, "use_other_momentum", sub, out);
    diff_bool(*old_use_other_momentum_implicit, *new_use_other_momentum_implicit, namelist, "use_other_momentum_implicit", sub, out);
    diff_slice_f64(old_x_ctrl.as_slice(), new_x_ctrl.as_slice(), namelist, "x_ctrl", out);
    diff_slice_i64(old_x_integer_ctrl.as_slice(), new_x_integer_ctrl.as_slice(), namelist, "x_integer_ctrl", out);
    diff_slice_bool(old_x_logical_ctrl.as_slice(), new_x_logical_ctrl.as_slice(), namelist, "x_logical_ctrl", out);
    diff_slice_string(old_x_character_ctrl.as_slice(), new_x_character_ctrl.as_slice(), namelist, "x_character_ctrl", out);
    diff_bool(*old_using_velocity_time_centering, *new_using_velocity_time_centering, namelist, "using_velocity_time_centering", sub, out);
    diff_isize(*old_steps_before_use_velocity_time_centering, *new_steps_before_use_velocity_time_centering, namelist, "steps_before_use_velocity_time_centering", sub, out);
    diff_bool(*old_include_l_in_velocity_time_centering, *new_include_l_in_velocity_time_centering, namelist, "include_l_in_velocity_time_centering", sub, out);
    diff_bool(*old_include_p_in_velocity_time_centering, *new_include_p_in_velocity_time_centering, namelist, "include_p_in_velocity_time_centering", sub, out);
    diff_f64(*old_l_theta_for_velocity_time_centering, *new_l_theta_for_velocity_time_centering, namelist, "l_theta_for_velocity_time_centering", sub, out);
    diff_f64(*old_p_theta_for_velocity_time_centering, *new_p_theta_for_velocity_time_centering, namelist, "p_theta_for_velocity_time_centering", sub, out);
    diff_f64(*old_max_logt_for_include_p_and_l_in_velocity_time_centering, *new_max_logt_for_include_p_and_l_in_velocity_time_centering, namelist, "max_logt_for_include_p_and_l_in_velocity_time_centering", sub, out);
    diff_bool(*old_use_p_d_1_div_rho_form_of_work_when_time_centering_velocity, *new_use_p_d_1_div_rho_form_of_work_when_time_centering_velocity, namelist, "use_p_d_1_div_rho_form_of_work_when_time_centering_velocity", sub, out);
    diff_bool(*old_include_mlt_pturb_in_thermodynamic_gradients, *new_include_mlt_pturb_in_thermodynamic_gradients, namelist, "include_mlt_pturb_in_thermodynamic_gradients", sub, out);
    diff_bool(*old_include_mlt_in_velocity_time_centering, *new_include_mlt_in_velocity_time_centering, namelist, "include_mlt_in_velocity_time_centering", sub, out);
    diff_bool(*old_use_rsp_form_of_scale_height, *new_use_rsp_form_of_scale_height, namelist, "use_rsp_form_of_scale_height", sub, out);
    diff_bool(*old_do_normalize_dqs_as_part_of_set_qs, *new_do_normalize_dqs_as_part_of_set_qs, namelist, "do_normalize_dqs_as_part_of_set_qs", sub, out);
    diff_f64(*old_op_split_burn_min_t, *new_op_split_burn_min_t, namelist, "op_split_burn_min_t", sub, out);
    diff_f64(*old_op_split_burn_eps, *new_op_split_burn_eps, namelist, "op_split_burn_eps", sub, out);
    diff_f64(*old_op_split_burn_odescal, *new_op_split_burn_odescal, namelist, "op_split_burn_odescal", sub, out);
    diff_f64(*old_op_split_burn_eps_nuc_infall_limit, *new_op_split_burn_eps_nuc_infall_limit, namelist, "op_split_burn_eps_nuc_infall_limit", sub, out);
    diff_f64(*old_op_split_burn_min_t_for_variable_t_solver, *new_op_split_burn_min_t_for_variable_t_solver, namelist, "op_split_burn_min_t_for_variable_t_solver", sub, out);
    diff_usize(*old_burn_steps_hard_limit, *new_burn_steps_hard_limit, namelist, "burn_steps_hard_limit", sub, out);
    diff_bool(*old_nonlocal_nico_decay_heat, *new_nonlocal_nico_decay_heat, namelist, "nonlocal_nico_decay_heat", sub, out);
    diff_f64(*old_nonlocal_nico_kap_gamma, *new_nonlocal_nico_kap_gamma, namelist, "nonlocal_nico_kap_gamma", sub, out);
    diff_f64(*old_dtau_gamma_nico_decay_heat, *new_dtau_gamma_nico_decay_heat, namelist, "dtau_gamma_nico_decay_heat", sub, out);
    diff_bool(*old_do_premix_heating, *new_do_premix_heating, namelist, "do_premix_heating", sub, out);
    diff_f64(*old_sig_term_limit, *new_sig_term_limit, namelist, "sig_term_limit", sub, out);
    diff_f64(*old_fe56ec_fake_factor, *new_fe56ec_fake_factor, namelist, "fe56ec_fake_factor", sub, out);
    diff_f64(*old_min_t_for_fe56ec_fake_factor, *new_min_t_for_fe56ec_fake_factor, namelist, "min_t_for_fe56ec_fake_factor", sub, out);
    diff_f64(*old_max_conv_vel_div_csound, *new_max_conv_vel_div_csound, namelist, "max_conv_vel_div_csound", sub, out);
    diff_f64(*old_henyey_mlt_y_param, *new_henyey_mlt_y_param, namelist, "henyey_mlt_y_param", sub, out);
    diff_f64(*old_henyey_mlt_nu_param, *new_henyey_mlt_nu_param, namelist, "henyey_mlt_nu_param", sub, out);
    diff_isize(*old_steps_before_use_tdc, *new_steps_before_use_tdc, namelist, "steps_before_use_tdc", sub, out);
    diff_f64(*old_tdc_alpha_d, *new_tdc_alpha_d, namelist, "tdc_alpha_d", sub, out);
    diff_f64(*old_tdc_alpha_r, *new_tdc_alpha_r, namelist, "tdc_alpha_r", sub, out);
    diff_f64(*old_tdc_alpha_pt, *new_tdc_alpha_pt, namelist, "tdc_alpha_pt", sub, out);
    diff_f64(*old_tdc_alpha_c, *new_tdc_alpha_c, namelist, "tdc_alpha_c", sub, out);
    diff_f64(*old_tdc_alpha_s, *new_tdc_alpha_s, namelist, "tdc_alpha_s", sub, out);
    diff_f64(*old_tdc_alpha_m, *new_tdc_alpha_m, namelist, "tdc_alpha_m", sub, out);
    diff_bool(*old_include_mlt_corr_to_tdc, *new_include_mlt_corr_to_tdc, namelist, "include_mlt_corr_to_tdc", sub, out);
    diff_bool(*old_tdc_include_eturb_in_energy_equation, *new_tdc_include_eturb_in_energy_equation, namelist, "tdc_include_eturb_in_energy_equation", sub, out);
    diff_bool(*old_rti_flag, *new_rti_flag, namelist, "rti_flag", sub, out);
    diff_f64(*old_alpha_rti_diffusion_factor, *new_alpha_rti_diffusion_factor, namelist, "alpha_rti_diffusion_factor", sub, out);
    diff_f64(*old_dedt_rti_diffusion_factor, *new_dedt_rti_diffusion_factor, namelist, "dedt_rti_diffusion_factor", sub, out);
    diff_f64(*old_dudt_rti_diffusion_factor, *new_dudt_rti_diffusion_factor, namelist, "dudt_rti_diffusion_factor", sub, out);
    diff_f64(*old_dlnddt_rti_diffusion_factor, *new_dlnddt_rti_diffusion_factor, namelist, "dlnddt_rti_diffusion_factor", sub, out);
    diff_f64(*old_composition_rti_diffusion_factor, *new_composition_rti_diffusion_factor, namelist, "composition_rti_diffusion_factor", sub, out);
    diff_f64(*old_alpha_rti_src_min_v_div_cs, *new_alpha_rti_src_min_v_div_cs, namelist, "alpha_rti_src_min_v_div_cs", sub, out);
    diff_f64(*old_alpha_rti_src_min_q, *new_alpha_rti_src_min_q, namelist, "alpha_rti_src_min_q", sub, out);
    diff_f64(*old_alpha_rti_src_max_q, *new_alpha_rti_src_max_q, namelist, "alpha_rti_src_max_q", sub, out);
    diff_f64(*old_rti_a, *new_rti_a, namelist, "rti_a", sub, out);
    diff_f64(*old_rti_b, *new_rti_b, namelist, "rti_b", sub, out);
    diff_f64(*old_rti_c, *new_rti_c, namelist, "rti_c", sub, out);
    diff_f64(*old_rti_d, *new_rti_d, namelist, "rti_d", sub, out);
    diff_f64(*old_rti_max_alpha, *new_rti_max_alpha, namelist, "rti_max_alpha", sub, out);
    diff_f64(*old_rti_smooth_mass, *new_rti_smooth_mass, namelist, "rti_smooth_mass", sub, out);
    diff_i64(*old_rti_smooth_iterations, *new_rti_smooth_iterations, namelist, "rti_smooth_iterations", sub, out);
    diff_f64(*old_rti_smooth_fraction, *new_rti_smooth_fraction, namelist, "rti_smooth_fraction", sub, out);
    diff_f64(*old_rti_min_dm_behind_shock_for_full_on, *new_rti_min_dm_behind_shock_for_full_on, namelist, "rti_min_dm_behind_shock_for_full_on", sub, out);
    diff_f64(*old_rti_m_no_boost, *new_rti_m_no_boost, namelist, "rti_m_no_boost", sub, out);
    diff_f64(*old_rti_m_full_boost, *new_rti_m_full_boost, namelist, "rti_m_full_boost", sub, out);
    diff_f64(*old_rti_log_max_boost, *new_rti_log_max_boost, namelist, "rti_log_max_boost", sub, out);
    diff_f64(*old_rti_dm_for_center_eta_nondecreasing, *new_rti_dm_for_center_eta_nondecreasing, namelist, "rti_dm_for_center_eta_nondecreasing", sub, out);
    diff_f64(*old_rti_d_mix_floor, *new_rti_d_mix_floor, namelist, "rti_d_mix_floor", sub, out);
    diff_f64(*old_warning_limit_for_max_residual, *new_warning_limit_for_max_residual, namelist, "warning_limit_for_max_residual", sub, out);
    diff_f64(*old_rti_min_m_for_d_mix_floor, *new_rti_min_m_for_d_mix_floor, namelist, "rti_min_m_for_d_mix_floor", sub, out);
    diff_f64(*old_min_m_rti_factors_full_off, *new_min_m_rti_factors_full_off, namelist, "min_m_rti_factors_full_off", sub, out);
    diff_f64(*old_max_m_rti_factors_full_on, *new_max_m_rti_factors_full_on, namelist, "max_m_rti_factors_full_on", sub, out);
    diff_f64(*old_rti_c_x_factor, *new_rti_c_x_factor, namelist, "rti_c_x_factor", sub, out);
    diff_f64(*old_rti_c_x0_frac, *new_rti_c_x0_frac, namelist, "rti_c_x0_frac", sub, out);
    diff_bool(*old_use_drag_energy, *new_use_drag_energy, namelist, "use_drag_energy", sub, out);
    diff_f64(*old_drag_coefficient, *new_drag_coefficient, namelist, "drag_coefficient", sub, out);
    diff_f64(*old_min_q_for_drag, *new_min_q_for_drag, namelist, "min_q_for_drag", sub, out);
    diff_f64(*old_mlt_pturb_factor, *new_mlt_pturb_factor, namelist, "mlt_pturb_factor", sub, out);
    diff_bool(*old_use_pvsc_art_visc, *new_use_pvsc_art_visc, namelist, "use_pvsc_art_visc", sub, out);
    diff_f64(*old_pvsc_cq, *new_pvsc_cq, namelist, "pvsc_cq", sub, out);
    diff_f64(*old_pvsc_zshock, *new_pvsc_zshock, namelist, "pvsc_zshock", sub, out);
    diff_bool(*old_use_time_centered_eps_grav, *new_use_time_centered_eps_grav, namelist, "use_time_centered_eps_grav", sub, out);
    diff_bool(*old_include_composition_in_eps_grav, *new_include_composition_in_eps_grav, namelist, "include_composition_in_eps_grav", sub, out);
    diff_f64(*old_eps_grav_factor, *new_eps_grav_factor, namelist, "eps_grav_factor", sub, out);
    diff_f64(*old_gamma_ln_s_eps_grav_full_on, *new_gamma_ln_s_eps_grav_full_on, namelist, "gamma_ln_s_eps_grav_full_on", sub, out);
    diff_f64(*old_gamma_ln_s_eps_grav_full_off, *new_gamma_ln_s_eps_grav_full_off, namelist, "gamma_ln_s_eps_grav_full_off", sub, out);
    diff_bool(*old_use_gravity_rotation_correction, *new_use_gravity_rotation_correction, namelist, "use_gravity_rotation_correction", sub, out);
    diff_bool(*old_use_mass_corrections, *new_use_mass_corrections, namelist, "use_mass_corrections", sub, out);
    diff_bool(*old_use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn, *new_use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn, namelist, "use_gradt_actual_vs_gradt_mlt_for_t_gradient_eqn", sub, out);
    diff_bool(*old_use_dprad_dm_form_of_t_gradient_eqn, *new_use_dprad_dm_form_of_t_gradient_eqn, namelist, "use_dprad_dm_form_of_t_gradient_eqn", sub, out);
    diff_bool(*old_use_flux_limiting_with_dprad_dm_form, *new_use_flux_limiting_with_dprad_dm_form, namelist, "use_flux_limiting_with_dprad_dm_form", sub, out);
    diff_f64(*old_min_kap_for_dprad_dm_eqn, *new_min_kap_for_dprad_dm_eqn, namelist, "min_kap_for_dprad_dm_eqn", sub, out);
    diff_bool(*old_use_rsp_l_eqn_outer_bc, *new_use_rsp_l_eqn_outer_bc, namelist, "use_rsp_l_eqn_outer_bc", sub, out);
    diff_f64(*old_velocity_q_upper_bound, *new_velocity_q_upper_bound, namelist, "velocity_q_upper_bound", sub, out);
    diff_f64(*old_velocity_tau_lower_bound, *new_velocity_tau_lower_bound, namelist, "velocity_tau_lower_bound", sub, out);
    diff_f64(*old_velocity_logt_lower_bound, *new_velocity_logt_lower_bound, namelist, "velocity_logt_lower_bound", sub, out);
    diff_f64(*old_max_dt_yrs_for_velocity_logt_lower_bound, *new_max_dt_yrs_for_velocity_logt_lower_bound, namelist, "max_dt_yrs_for_velocity_logt_lower_bound", sub, out);
    diff_bool(*old_do_burn, *new_do_burn, namelist, "do_burn", sub, out);
    diff_bool(*old_do_mix, *new_do_mix, namelist, "do_mix", sub, out);
    diff_f64(*old_mix_factor, *new_mix_factor, namelist, "mix_factor", sub, out);
    diff_bool(*old_include_l_in_correction_limits, *new_include_l_in_correction_limits, namelist, "include_l_in_correction_limits", sub, out);
    diff_bool(*old_include_v_in_correction_limits, *new_include_v_in_correction_limits, namelist, "include_v_in_correction_limits", sub, out);
    diff_bool(*old_include_u_in_correction_limits, *new_include_u_in_correction_limits, namelist, "include_u_in_correction_limits", sub, out);
    diff_bool(*old_include_w_in_correction_limits, *new_include_w_in_correction_limits, namelist, "include_w_in_correction_limits", sub, out);
    diff_f64(*old_correction_xa_limit, *new_correction_xa_limit, namelist, "correction_xa_limit", sub, out);
    diff_bool(*old_ignore_species_in_max_correction, *new_ignore_species_in_max_correction, namelist, "ignore_species_in_max_correction", sub, out);
    diff_f64(*old_xa_scale, *new_xa_scale, namelist, "xa_scale", sub, out);
    diff_f64(*old_min_chem_eqn_scale, *new_min_chem_eqn_scale, namelist, "min_chem_eqn_scale", sub, out);
    diff_f64(*old_dedt_eqn_r_scale, *new_dedt_eqn_r_scale, namelist, "dedt_eqn_r_scale", sub, out);
    diff_bool(*old_convergence_ignore_equl_residuals, *new_convergence_ignore_equl_residuals, namelist, "convergence_ignore_equl_residuals", sub, out);
    diff_bool(*old_convergence_ignore_alpha_rti_residuals, *new_convergence_ignore_alpha_rti_residuals, namelist, "convergence_ignore_alpha_rti_residuals", sub, out);
    diff_f64(*old_tol_residual_norm1, *new_tol_residual_norm1, namelist, "tol_residual_norm1", sub, out);
    diff_f64(*old_tol_max_residual1, *new_tol_max_residual1, namelist, "tol_max_residual1", sub, out);
    diff_usize(*old_iter_for_resid_tol2, *new_iter_for_resid_tol2, namelist, "iter_for_resid_tol2", sub, out);
    diff_f64(*old_tol_residual_norm2, *new_tol_residual_norm2, namelist, "tol_residual_norm2", sub, out);
    diff_f64(*old_tol_max_residual2, *new_tol_max_residual2, namelist, "tol_max_residual2", sub, out);
    diff_usize(*old_iter_for_resid_tol3, *new_iter_for_resid_tol3, namelist, "iter_for_resid_tol3", sub, out);
    diff_f64(*old_tol_residual_norm3, *new_tol_residual_norm3, namelist, "tol_residual_norm3", sub, out);
    diff_f64(*old_tol_max_residual3, *new_tol_max_residual3, namelist, "tol_max_residual3", sub, out);
    diff_bool(*old_use_gold_tolerances, *new_use_gold_tolerances, namelist, "use_gold_tolerances", sub, out);
    diff_isize(*old_steps_before_use_gold_tolerances, *new_steps_before_use_gold_tolerances, namelist, "steps_before_use_gold_tolerances", sub, out);
    diff_f64(*old_max_t_for_gold_tolerances, *new_max_t_for_gold_tolerances, namelist, "max_t_for_gold_tolerances", sub, out);
    diff_f64(*old_gold_tol_residual_norm1, *new_gold_tol_residual_norm1, namelist, "gold_tol_residual_norm1", sub, out);
    diff_f64(*old_gold_tol_max_residual1, *new_gold_tol_max_residual1, namelist, "gold_tol_max_residual1", sub, out);
    diff_usize(*old_gold_iter_for_resid_tol2, *new_gold_iter_for_resid_tol2, namelist, "gold_iter_for_resid_tol2", sub, out);
    diff_f64(*old_gold_tol_residual_norm2, *new_gold_tol_residual_norm2, namelist, "gold_tol_residual_norm2", sub, out);
    diff_f64(*old_gold_tol_max_residual2, *new_gold_tol_max_residual2, namelist, "gold_tol_max_residual2", sub, out);
    diff_usize(*old_gold_iter_for_resid_tol3, *new_gold_iter_for_resid_tol3, namelist, "gold_iter_for_resid_tol3", sub, out);
    diff_f64(*old_gold_tol_residual_norm3, *new_gold_tol_residual_norm3, namelist, "gold_tol_residual_norm3", sub, out);
    diff_f64(*old_gold_tol_max_residual3, *new_gold_tol_max_residual3, namelist, "gold_tol_max_residual3", sub, out);
    diff_bool(*old_use_gold2_tolerances, *new_use_gold2_tolerances, namelist, "use_gold2_tolerances", sub, out);
    diff_isize(*old_steps_before_use_gold2_tolerances, *new_steps_before_use_gold2_tolerances, namelist, "steps_before_use_gold2_tolerances", sub, out);
    diff_f64(*old_gold2_tol_residual_norm1, *new_gold2_tol_residual_norm1, namelist, "gold2_tol_residual_norm1", sub, out);
    diff_f64(*old_gold2_tol_max_residual1, *new_gold2_tol_max_residual1, namelist, "gold2_tol_max_residual1", sub, out);
    diff_usize(*old_gold2_iter_for_resid_tol2, *new_gold2_iter_for_resid_tol2, namelist, "gold2_iter_for_resid_tol2", sub, out);
    diff_f64(*old_gold2_tol_residual_norm2, *new_gold2_tol_residual_norm2, namelist, "gold2_tol_residual_norm2", sub, out);
    diff_f64(*old_gold2_tol_max_residual2, *new_gold2_tol_max_residual2, namelist, "gold2_tol_max_residual2", sub, out);
    diff_usize(*old_gold2_iter_for_resid_tol3, *new_gold2_iter_for_resid_tol3, namelist, "gold2_iter_for_resid_tol3", sub, out);
    diff_f64(*old_gold2_tol_residual_norm3, *new_gold2_tol_residual_norm3, namelist, "gold2_tol_residual_norm3", sub, out);
    diff_f64(*old_gold2_tol_max_residual3, *new_gold2_tol_max_residual3, namelist, "gold2_tol_max_residual3", sub, out);
    diff_usize(*old_solver_itermin, *new_solver_itermin, namelist, "solver_itermin", sub, out);
    diff_f64(*old_solver_test_partials_dx_0, *new_solver_test_partials_dx_0, namelist, "solver_test_partials_dx_0", sub, out);
    diff_i64(*old_solver_test_partials_k, *new_solver_test_partials_k, namelist, "solver_test_partials_k", sub, out);
    diff_i64(*old_solver_test_partials_k_low, *new_solver_test_partials_k_low, namelist, "solver_test_partials_k_low", sub, out);
    diff_i64(*old_solver_test_partials_k_high, *new_solver_test_partials_k_high, namelist, "solver_test_partials_k_high", sub, out);
    diff_i64(*old_solver_test_partials_call_number, *new_solver_test_partials_call_number, namelist, "solver_test_partials_call_number", sub, out);
    diff_i64(*old_solver_test_partials_iter_number, *new_solver_test_partials_iter_number, namelist, "solver_test_partials_iter_number", sub, out);
    diff_string(old_solver_test_partials_var_name, new_solver_test_partials_var_name, namelist, "solver_test_partials_var_name", sub, out);
    diff_string(old_solver_test_partials_show_dx_var_name, new_solver_test_partials_show_dx_var_name, namelist, "solver_test_partials_show_dx_var_name", sub, out);
    diff_string(old_solver_test_partials_sink_name, new_solver_test_partials_sink_name, namelist, "solver_test_partials_sink_name", sub, out);
    diff_string(old_solver_test_partials_equ_name, new_solver_test_partials_equ_name, namelist, "solver_test_partials_equ_name", sub, out);
    diff_bool(*old_solver_test_eos_partials, *new_solver_test_eos_partials, namelist, "solver_test_eos_partials", sub, out);
    diff_bool(*old_solver_test_kap_partials, *new_solver_test_kap_partials, namelist, "solver_test_kap_partials", sub, out);
    diff_bool(*old_solver_test_net_partials, *new_solver_test_net_partials, namelist, "solver_test_net_partials", sub, out);
    diff_bool(*old_solver_test_atm_partials, *new_solver_test_atm_partials, namelist, "solver_test_atm_partials", sub, out);
    diff_bool(*old_solver_test_partials_write_eos_call_info, *new_solver_test_partials_write_eos_call_info, namelist, "solver_test_partials_write_eos_call_info", sub, out);
    diff_usize(*old_solver_itermin_until_reduce_min_corr_coeff, *new_solver_itermin_until_reduce_min_corr_coeff, namelist, "solver_itermin_until_reduce_min_corr_coeff", sub, out);
    diff_f64(*old_solver_reduced_min_corr_coeff, *new_solver_reduced_min_corr_coeff, namelist, "solver_reduced_min_corr_coeff", sub, out);
    diff_usize(*old_tiny_corr_coeff_limit, *new_tiny_corr_coeff_limit, namelist, "tiny_corr_coeff_limit", sub, out);
    diff_f64(*old_scale_correction_norm, *new_scale_correction_norm, namelist, "scale_correction_norm", sub, out);
    diff_f64(*old_corr_param_factor, *new_corr_param_factor, namelist, "corr_param_factor", sub, out);
    diff_f64(*old_scale_max_correction, *new_scale_max_correction, namelist, "scale_max_correction", sub, out);
    diff_bool(*old_ignore_too_large_correction, *new_ignore_too_large_correction, namelist, "ignore_too_large_correction", sub, out);
    diff_f64(*old_corr_coeff_limit, *new_corr_coeff_limit, namelist, "corr_coeff_limit", sub, out);
    diff_f64(*old_tiny_corr_factor, *new_tiny_corr_factor, namelist, "tiny_corr_factor", sub, out);
    diff_bool(*old_ignore_min_corr_coeff_for_scale_max_correction, *new_ignore_min_corr_coeff_for_scale_max_correction, namelist, "ignore_min_corr_coeff_for_scale_max_correction", sub, out);
    diff_f64(*old_corr_norm_jump_limit, *new_corr_norm_jump_limit, namelist, "corr_norm_jump_limit", sub, out);
    diff_f64(*old_max_corr_jump_limit, *new_max_corr_jump_limit, namelist, "max_corr_jump_limit", sub, out);
    diff_f64(*old_resid_norm_jump_limit, *new_resid_norm_jump_limit, namelist, "resid_norm_jump_limit", sub, out);
    diff_f64(*old_max_resid_jump_limit, *new_max_resid_jump_limit, namelist, "max_resid_jump_limit", sub, out);
    diff_f64(*old_tol_correction_high_t_limit, *new_tol_correction_high_t_limit, namelist, "tol_correction_high_t_limit", sub, out);
    diff_f64(*old_tol_correction_norm_high_t, *new_tol_correction_norm_high_t, namelist, "tol_correction_norm_high_t", sub, out);
    diff_f64(*old_tol_max_correction_high_t, *new_tol_max_correction_high_t, namelist, "tol_max_correction_high_t", sub, out);
    diff_f64(*old_tol_correction_extreme_t_limit, *new_tol_correction_extreme_t_limit, namelist, "tol_correction_extreme_t_limit", sub, out);
    diff_f64(*old_tol_correction_norm_extreme_t, *new_tol_correction_norm_extreme_t, namelist, "tol_correction_norm_extreme_t", sub, out);
    diff_f64(*old_tol_max_correction_extreme_t, *new_tol_max_correction_extreme_t, namelist, "tol_max_correction_extreme_t", sub, out);
    diff_f64(*old_tol_bad_max_correction, *new_tol_bad_max_correction, namelist, "tol_bad_max_correction", sub, out);
    diff_usize(*old_bad_max_correction_series_limit, *new_bad_max_correction_series_limit, namelist, "bad_max_correction_series_limit", sub, out);
    diff_bool(*old_relax_use_gold_tolerances, *new_relax_use_gold_tolerances, namelist, "relax_use_gold_tolerances", sub, out);
    diff_isize(*old_relax_solver_iters_timestep_limit, *new_relax_solver_iters_timestep_limit, namelist, "relax_solver_iters_timestep_limit", sub, out);
    diff_f64(*old_relax_tol_correction_norm, *new_relax_tol_correction_norm, namelist, "relax_tol_correction_norm", sub, out);
    diff_f64(*old_relax_tol_max_correction, *new_relax_tol_max_correction, namelist, "relax_tol_max_correction", sub, out);
    diff_f64(*old_relax_tol_residual_norm1, *new_relax_tol_residual_norm1, namelist, "relax_tol_residual_norm1", sub, out);
    diff_f64(*old_relax_tol_max_residual1, *new_relax_tol_max_residual1, namelist, "relax_tol_max_residual1", sub, out);
    diff_usize(*old_relax_iter_for_resid_tol2, *new_relax_iter_for_resid_tol2, namelist, "relax_iter_for_resid_tol2", sub, out);
    diff_f64(*old_relax_tol_residual_norm2, *new_relax_tol_residual_norm2, namelist, "relax_tol_residual_norm2", sub, out);
    diff_f64(*old_relax_tol_max_residual2, *new_relax_tol_max_residual2, namelist, "relax_tol_max_residual2", sub, out);
    diff_usize(*old_relax_iter_for_resid_tol3, *new_relax_iter_for_resid_tol3, namelist, "relax_iter_for_resid_tol3", sub, out);
    diff_f64(*old_relax_tol_residual_norm3, *new_relax_tol_residual_norm3, namelist, "relax_tol_residual_norm3", sub, out);
    diff_f64(*old_relax_tol_max_residual3, *new_relax_tol_max_residual3, namelist, "relax_tol_max_residual3", sub, out);
    diff_f64(*old_relax_maxt_for_gold_tolerances, *new_relax_maxt_for_gold_tolerances, namelist, "relax_maxt_for_gold_tolerances", sub, out);
    diff_f64(*old_min_xa_hard_limit, *new_min_xa_hard_limit, namelist, "min_xa_hard_limit", sub, out);
    diff_f64(*old_min_xa_hard_limit_for_hight, *new_min_xa_hard_limit_for_hight, namelist, "min_xa_hard_limit_for_hight", sub, out);
    diff_f64(*old_logt_max_for_min_xa_hard_limit, *new_logt_max_for_min_xa_hard_limit, namelist, "logt_max_for_min_xa_hard_limit", sub, out);
    diff_f64(*old_logt_min_for_min_xa_hard_limit_for_hight, *new_logt_min_for_min_xa_hard_limit_for_hight, namelist, "logt_min_for_min_xa_hard_limit_for_hight", sub, out);
    diff_f64(*old_sum_xa_hard_limit, *new_sum_xa_hard_limit, namelist, "sum_xa_hard_limit", sub, out);
    diff_f64(*old_sum_xa_hard_limit_for_hight, *new_sum_xa_hard_limit_for_hight, namelist, "sum_xa_hard_limit_for_hight", sub, out);
    diff_f64(*old_logt_max_for_sum_xa_hard_limit, *new_logt_max_for_sum_xa_hard_limit, namelist, "logt_max_for_sum_xa_hard_limit", sub, out);
    diff_f64(*old_logt_min_for_sum_xa_hard_limit_for_hight, *new_logt_min_for_sum_xa_hard_limit_for_hight, namelist, "logt_min_for_sum_xa_hard_limit_for_hight", sub, out);
    diff_bool(*old_do_solver_damping_for_neg_xa, *new_do_solver_damping_for_neg_xa, namelist, "do_solver_damping_for_neg_xa", sub, out);
    diff_bool(*old_scale_max_correction_for_negative_surf_lum, *new_scale_max_correction_for_negative_surf_lum, namelist, "scale_max_correction_for_negative_surf_lum", sub, out);
    diff_f64(*old_max_frac_for_negative_surf_lum, *new_max_frac_for_negative_surf_lum, namelist, "max_frac_for_negative_surf_lum", sub, out);
    diff_f64(*old_hydro_mtx_max_allowed_abs_dlogt, *new_hydro_mtx_max_allowed_abs_dlogt, namelist, "hydro_mtx_max_allowed_abs_dlogt", sub, out);
    diff_f64(*old_hydro_mtx_max_allowed_abs_dlogrho, *new_hydro_mtx_max_allowed_abs_dlogrho, namelist, "hydro_mtx_max_allowed_abs_dlogrho", sub, out);
    diff_f64(*old_min_logt_for_hydro_mtx_max_allowed, *new_min_logt_for_hydro_mtx_max_allowed, namelist, "min_logt_for_hydro_mtx_max_allowed", sub, out);
    diff_f64(*old_hydro_mtx_max_allowed_logt, *new_hydro_mtx_max_allowed_logt, namelist, "hydro_mtx_max_allowed_logt", sub, out);
    diff_f64(*old_hydro_mtx_max_allowed_logrho, *new_hydro_mtx_max_allowed_logrho, namelist, "hydro_mtx_max_allowed_logrho", sub, out);
    diff_f64(*old_hydro_mtx_min_allowed_logt, *new_hydro_mtx_min_allowed_logt, namelist, "hydro_mtx_min_allowed_logt", sub, out);
    diff_f64(*old_hydro_mtx_min_allowed_logrho, *new_hydro_mtx_min_allowed_logrho, namelist, "hydro_mtx_min_allowed_logrho", sub, out);
    diff_f64(*old_xa_clip_limit, *new_xa_clip_limit, namelist, "xa_clip_limit", sub, out);
    diff_f64(*old_rti_energy_floor, *new_rti_energy_floor, namelist, "rti_energy_floor", sub, out);
    diff_usize(*old_max_num_surf_revisions, *new_max_num_surf_revisions, namelist, "max_num_surf_revisions", sub, out);
    diff_f64(*old_max_abs_rel_change_surf_lns, *new_max_abs_rel_change_surf_lns, namelist, "max_abs_rel_change_surf_lns", sub, out);
    diff_usize(*old_max_tries_for_implicit_wind, *new_max_tries_for_implicit_wind, namelist, "max_tries_for_implicit_wind", sub, out);
    diff_f64(*old_iwind_tolerance, *new_iwind_tolerance, namelist, "iwind_tolerance", sub, out);
    diff_f64(*old_iwind_lambda, *new_iwind_lambda, namelist, "iwind_lambda", sub, out);
    diff_bool(*old_include_rotation_in_total_energy, *new_include_rotation_in_total_energy, namelist, "include_rotation_in_total_energy", sub, out);
    diff_bool(*old_absolute_cumulative_energy_err, *new_absolute_cumulative_energy_err, namelist, "absolute_cumulative_energy_err", sub, out);
    diff_bool(*old_stop_for_bad_nums, *new_stop_for_bad_nums, namelist, "stop_for_bad_nums", sub, out);
    diff_bool(*old_use_dgesvx_in_bcyclic, *new_use_dgesvx_in_bcyclic, namelist, "use_dgesvx_in_bcyclic", sub, out);
    diff_bool(*old_use_equilibration_in_dgesvx, *new_use_equilibration_in_dgesvx, namelist, "use_equilibration_in_dgesvx", sub, out);
    diff_bool(*old_report_min_rcond_from_dgesxv, *new_report_min_rcond_from_dgesxv, namelist, "report_min_rcond_from_dgesxv", sub, out);
    diff_mix_wind_controls(old_mix_wind, new_mix_wind, namelist, sub, out);
    diff_timestep_stop_controls(old_ts_stop, new_ts_stop, namelist, sub, out);
    diff_output_controls(old_output, new_output, namelist, sub, out);
    diff_misc_controls(old_misc, new_misc, namelist, sub, out);
    diff_diffusion_controls(old_diffusion, new_diffusion, namelist, sub, out);
    diff_op_mono_controls(old_op_mono, new_op_mono, namelist, sub, out);
    diff_colors_controls(old_colors, new_colors, namelist, sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_colors_controls(
    old: &ColorsControls,
    new: &ColorsControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let ColorsControls {
        use_colors: old_use_colors,
        instrument: old_instrument,
        stellar_atm: old_stellar_atm,
        vega_sed: old_vega_sed,
        distance: old_distance,
        make_csv: old_make_csv,
        colors_results_directory: old_colors_results_directory,
        mag_system: old_mag_system,
        sed_per_model: old_sed_per_model,
        z_over_x_ref: old_z_over_x_ref,
    } = old;
    let ColorsControls {
        use_colors: new_use_colors,
        instrument: new_instrument,
        stellar_atm: new_stellar_atm,
        vega_sed: new_vega_sed,
        distance: new_distance,
        make_csv: new_make_csv,
        colors_results_directory: new_colors_results_directory,
        mag_system: new_mag_system,
        sed_per_model: new_sed_per_model,
        z_over_x_ref: new_z_over_x_ref,
    } = new;
    diff_bool(*old_use_colors, *new_use_colors, namelist, "use_colors", sub, out);
    diff_string(old_instrument, new_instrument, namelist, "instrument", sub, out);
    diff_string(old_stellar_atm, new_stellar_atm, namelist, "stellar_atm", sub, out);
    diff_string(old_vega_sed, new_vega_sed, namelist, "vega_sed", sub, out);
    diff_f64(*old_distance, *new_distance, namelist, "distance", sub, out);
    diff_bool(*old_make_csv, *new_make_csv, namelist, "make_csv", sub, out);
    diff_string(old_colors_results_directory, new_colors_results_directory, namelist, "colors_results_directory", sub, out);
    diff_string(old_mag_system, new_mag_system, namelist, "mag_system", sub, out);
    diff_bool(*old_sed_per_model, *new_sed_per_model, namelist, "sed_per_model", sub, out);
    diff_f64(*old_z_over_x_ref, *new_z_over_x_ref, namelist, "z_over_x_ref", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_diffusion_controls(
    old: &DiffusionControls,
    new: &DiffusionControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let DiffusionControls {
        show_diffusion_info: old_show_diffusion_info,
        show_diffusion_substep_info: old_show_diffusion_substep_info,
        show_diffusion_timing: old_show_diffusion_timing,
        diffusion_dt_limit: old_diffusion_dt_limit,
        diffusion_use_paquette: old_diffusion_use_paquette,
        diffusion_use_caplan: old_diffusion_use_caplan,
        diffusion_use_iben_macdonald: old_diffusion_use_iben_macdonald,
        diffusion_use_cgs_solver: old_diffusion_use_cgs_solver,
        cgs_thermal_diffusion_eta_full_on: old_cgs_thermal_diffusion_eta_full_on,
        cgs_thermal_diffusion_eta_full_off: old_cgs_thermal_diffusion_eta_full_off,
        do_wd_sedimentation_heating: old_do_wd_sedimentation_heating,
        min_xa_for_wd_sedimentation_heating: old_min_xa_for_wd_sedimentation_heating,
        do_diffusion_heating: old_do_diffusion_heating,
        diffusion_min_dq_at_surface: old_diffusion_min_dq_at_surface,
        diffusion_min_t_at_surface: old_diffusion_min_t_at_surface,
        diffusion_min_dq_ratio_at_surface: old_diffusion_min_dq_ratio_at_surface,
        diffusion_dt_div_timescale: old_diffusion_dt_div_timescale,
        diffusion_min_num_substeps: old_diffusion_min_num_substeps,
        diffusion_max_iters_per_substep: old_diffusion_max_iters_per_substep,
        diffusion_max_retries_per_substep: old_diffusion_max_retries_per_substep,
        diffusion_tol_correction_max: old_diffusion_tol_correction_max,
        diffusion_tol_correction_norm: old_diffusion_tol_correction_norm,
        diffusion_min_x_hard_limit: old_diffusion_min_x_hard_limit,
        diffusion_x_total_atol: old_diffusion_x_total_atol,
        diffusion_x_total_rtol: old_diffusion_x_total_rtol,
        diffusion_upwind_abs_v_limit: old_diffusion_upwind_abs_v_limit,
        diffusion_v_max: old_diffusion_v_max,
        d_mix_ignore_diffusion: old_d_mix_ignore_diffusion,
        diffusion_gamma_full_off: old_diffusion_gamma_full_off,
        diffusion_gamma_full_on: old_diffusion_gamma_full_on,
        diffusion_t_full_on: old_diffusion_t_full_on,
        diffusion_t_full_off: old_diffusion_t_full_off,
        diffusion_calculates_ionization: old_diffusion_calculates_ionization,
        diffusion_nsmooth_typical_charge: old_diffusion_nsmooth_typical_charge,
        diffusion_sig_factor: old_diffusion_sig_factor,
        diffusion_gt_factor: old_diffusion_gt_factor,
        diffusion_ad_dm_full_on: old_diffusion_ad_dm_full_on,
        diffusion_ad_dm_full_off: old_diffusion_ad_dm_full_off,
        diffusion_ad_boost_factor: old_diffusion_ad_boost_factor,
        diffusion_vlimit_dm_full_on: old_diffusion_vlimit_dm_full_on,
        diffusion_vlimit_dm_full_off: old_diffusion_vlimit_dm_full_off,
        diffusion_vlimit: old_diffusion_vlimit,
        diffusion_min_t_for_radaccel: old_diffusion_min_t_for_radaccel,
        diffusion_max_t_for_radaccel: old_diffusion_max_t_for_radaccel,
        diffusion_min_z_for_radaccel: old_diffusion_min_z_for_radaccel,
        diffusion_max_z_for_radaccel: old_diffusion_max_z_for_radaccel,
        diffusion_screening_for_radaccel: old_diffusion_screening_for_radaccel,
        diffusion_use_full_net: old_diffusion_use_full_net,
        diffusion_num_classes: old_diffusion_num_classes,
        diffusion_class_representative: old_diffusion_class_representative,
        diffusion_class_a_max: old_diffusion_class_a_max,
        diffusion_class_typical_charge: old_diffusion_class_typical_charge,
        diffusion_class_factor: old_diffusion_class_factor,
        diffusion_use_isolve: old_diffusion_use_isolve,
        diffusion_rtol_for_isolve: old_diffusion_rtol_for_isolve,
        diffusion_atol_for_isolve: old_diffusion_atol_for_isolve,
        diffusion_maxsteps_for_isolve: old_diffusion_maxsteps_for_isolve,
        diffusion_isolve_solver: old_diffusion_isolve_solver,
        diffusion_dump_call_number: old_diffusion_dump_call_number,
        phase_separation_mixing_use_brunt: old_phase_separation_mixing_use_brunt,
        phase_separation_no_diffusion: old_phase_separation_no_diffusion,
        use_other_diffusion: old_use_other_diffusion,
        use_other_diffusion_factor: old_use_other_diffusion_factor,
        use_other_diffusion_coefficients: old_use_other_diffusion_coefficients,
    } = old;
    let DiffusionControls {
        show_diffusion_info: new_show_diffusion_info,
        show_diffusion_substep_info: new_show_diffusion_substep_info,
        show_diffusion_timing: new_show_diffusion_timing,
        diffusion_dt_limit: new_diffusion_dt_limit,
        diffusion_use_paquette: new_diffusion_use_paquette,
        diffusion_use_caplan: new_diffusion_use_caplan,
        diffusion_use_iben_macdonald: new_diffusion_use_iben_macdonald,
        diffusion_use_cgs_solver: new_diffusion_use_cgs_solver,
        cgs_thermal_diffusion_eta_full_on: new_cgs_thermal_diffusion_eta_full_on,
        cgs_thermal_diffusion_eta_full_off: new_cgs_thermal_diffusion_eta_full_off,
        do_wd_sedimentation_heating: new_do_wd_sedimentation_heating,
        min_xa_for_wd_sedimentation_heating: new_min_xa_for_wd_sedimentation_heating,
        do_diffusion_heating: new_do_diffusion_heating,
        diffusion_min_dq_at_surface: new_diffusion_min_dq_at_surface,
        diffusion_min_t_at_surface: new_diffusion_min_t_at_surface,
        diffusion_min_dq_ratio_at_surface: new_diffusion_min_dq_ratio_at_surface,
        diffusion_dt_div_timescale: new_diffusion_dt_div_timescale,
        diffusion_min_num_substeps: new_diffusion_min_num_substeps,
        diffusion_max_iters_per_substep: new_diffusion_max_iters_per_substep,
        diffusion_max_retries_per_substep: new_diffusion_max_retries_per_substep,
        diffusion_tol_correction_max: new_diffusion_tol_correction_max,
        diffusion_tol_correction_norm: new_diffusion_tol_correction_norm,
        diffusion_min_x_hard_limit: new_diffusion_min_x_hard_limit,
        diffusion_x_total_atol: new_diffusion_x_total_atol,
        diffusion_x_total_rtol: new_diffusion_x_total_rtol,
        diffusion_upwind_abs_v_limit: new_diffusion_upwind_abs_v_limit,
        diffusion_v_max: new_diffusion_v_max,
        d_mix_ignore_diffusion: new_d_mix_ignore_diffusion,
        diffusion_gamma_full_off: new_diffusion_gamma_full_off,
        diffusion_gamma_full_on: new_diffusion_gamma_full_on,
        diffusion_t_full_on: new_diffusion_t_full_on,
        diffusion_t_full_off: new_diffusion_t_full_off,
        diffusion_calculates_ionization: new_diffusion_calculates_ionization,
        diffusion_nsmooth_typical_charge: new_diffusion_nsmooth_typical_charge,
        diffusion_sig_factor: new_diffusion_sig_factor,
        diffusion_gt_factor: new_diffusion_gt_factor,
        diffusion_ad_dm_full_on: new_diffusion_ad_dm_full_on,
        diffusion_ad_dm_full_off: new_diffusion_ad_dm_full_off,
        diffusion_ad_boost_factor: new_diffusion_ad_boost_factor,
        diffusion_vlimit_dm_full_on: new_diffusion_vlimit_dm_full_on,
        diffusion_vlimit_dm_full_off: new_diffusion_vlimit_dm_full_off,
        diffusion_vlimit: new_diffusion_vlimit,
        diffusion_min_t_for_radaccel: new_diffusion_min_t_for_radaccel,
        diffusion_max_t_for_radaccel: new_diffusion_max_t_for_radaccel,
        diffusion_min_z_for_radaccel: new_diffusion_min_z_for_radaccel,
        diffusion_max_z_for_radaccel: new_diffusion_max_z_for_radaccel,
        diffusion_screening_for_radaccel: new_diffusion_screening_for_radaccel,
        diffusion_use_full_net: new_diffusion_use_full_net,
        diffusion_num_classes: new_diffusion_num_classes,
        diffusion_class_representative: new_diffusion_class_representative,
        diffusion_class_a_max: new_diffusion_class_a_max,
        diffusion_class_typical_charge: new_diffusion_class_typical_charge,
        diffusion_class_factor: new_diffusion_class_factor,
        diffusion_use_isolve: new_diffusion_use_isolve,
        diffusion_rtol_for_isolve: new_diffusion_rtol_for_isolve,
        diffusion_atol_for_isolve: new_diffusion_atol_for_isolve,
        diffusion_maxsteps_for_isolve: new_diffusion_maxsteps_for_isolve,
        diffusion_isolve_solver: new_diffusion_isolve_solver,
        diffusion_dump_call_number: new_diffusion_dump_call_number,
        phase_separation_mixing_use_brunt: new_phase_separation_mixing_use_brunt,
        phase_separation_no_diffusion: new_phase_separation_no_diffusion,
        use_other_diffusion: new_use_other_diffusion,
        use_other_diffusion_factor: new_use_other_diffusion_factor,
        use_other_diffusion_coefficients: new_use_other_diffusion_coefficients,
    } = new;
    diff_bool(*old_show_diffusion_info, *new_show_diffusion_info, namelist, "show_diffusion_info", sub, out);
    diff_bool(*old_show_diffusion_substep_info, *new_show_diffusion_substep_info, namelist, "show_diffusion_substep_info", sub, out);
    diff_bool(*old_show_diffusion_timing, *new_show_diffusion_timing, namelist, "show_diffusion_timing", sub, out);
    diff_f64(*old_diffusion_dt_limit, *new_diffusion_dt_limit, namelist, "diffusion_dt_limit", sub, out);
    diff_bool(*old_diffusion_use_paquette, *new_diffusion_use_paquette, namelist, "diffusion_use_paquette", sub, out);
    diff_bool(*old_diffusion_use_caplan, *new_diffusion_use_caplan, namelist, "diffusion_use_caplan", sub, out);
    diff_bool(*old_diffusion_use_iben_macdonald, *new_diffusion_use_iben_macdonald, namelist, "diffusion_use_iben_macdonald", sub, out);
    diff_bool(*old_diffusion_use_cgs_solver, *new_diffusion_use_cgs_solver, namelist, "diffusion_use_cgs_solver", sub, out);
    diff_f64(*old_cgs_thermal_diffusion_eta_full_on, *new_cgs_thermal_diffusion_eta_full_on, namelist, "cgs_thermal_diffusion_eta_full_on", sub, out);
    diff_f64(*old_cgs_thermal_diffusion_eta_full_off, *new_cgs_thermal_diffusion_eta_full_off, namelist, "cgs_thermal_diffusion_eta_full_off", sub, out);
    diff_bool(*old_do_wd_sedimentation_heating, *new_do_wd_sedimentation_heating, namelist, "do_wd_sedimentation_heating", sub, out);
    diff_f64(*old_min_xa_for_wd_sedimentation_heating, *new_min_xa_for_wd_sedimentation_heating, namelist, "min_xa_for_wd_sedimentation_heating", sub, out);
    diff_bool(*old_do_diffusion_heating, *new_do_diffusion_heating, namelist, "do_diffusion_heating", sub, out);
    diff_f64(*old_diffusion_min_dq_at_surface, *new_diffusion_min_dq_at_surface, namelist, "diffusion_min_dq_at_surface", sub, out);
    diff_f64(*old_diffusion_min_t_at_surface, *new_diffusion_min_t_at_surface, namelist, "diffusion_min_t_at_surface", sub, out);
    diff_f64(*old_diffusion_min_dq_ratio_at_surface, *new_diffusion_min_dq_ratio_at_surface, namelist, "diffusion_min_dq_ratio_at_surface", sub, out);
    diff_f64(*old_diffusion_dt_div_timescale, *new_diffusion_dt_div_timescale, namelist, "diffusion_dt_div_timescale", sub, out);
    diff_usize(*old_diffusion_min_num_substeps, *new_diffusion_min_num_substeps, namelist, "diffusion_min_num_substeps", sub, out);
    diff_usize(*old_diffusion_max_iters_per_substep, *new_diffusion_max_iters_per_substep, namelist, "diffusion_max_iters_per_substep", sub, out);
    diff_usize(*old_diffusion_max_retries_per_substep, *new_diffusion_max_retries_per_substep, namelist, "diffusion_max_retries_per_substep", sub, out);
    diff_f64(*old_diffusion_tol_correction_max, *new_diffusion_tol_correction_max, namelist, "diffusion_tol_correction_max", sub, out);
    diff_f64(*old_diffusion_tol_correction_norm, *new_diffusion_tol_correction_norm, namelist, "diffusion_tol_correction_norm", sub, out);
    diff_f64(*old_diffusion_min_x_hard_limit, *new_diffusion_min_x_hard_limit, namelist, "diffusion_min_x_hard_limit", sub, out);
    diff_f64(*old_diffusion_x_total_atol, *new_diffusion_x_total_atol, namelist, "diffusion_x_total_atol", sub, out);
    diff_f64(*old_diffusion_x_total_rtol, *new_diffusion_x_total_rtol, namelist, "diffusion_x_total_rtol", sub, out);
    diff_f64(*old_diffusion_upwind_abs_v_limit, *new_diffusion_upwind_abs_v_limit, namelist, "diffusion_upwind_abs_v_limit", sub, out);
    diff_f64(*old_diffusion_v_max, *new_diffusion_v_max, namelist, "diffusion_v_max", sub, out);
    diff_f64(*old_d_mix_ignore_diffusion, *new_d_mix_ignore_diffusion, namelist, "d_mix_ignore_diffusion", sub, out);
    diff_f64(*old_diffusion_gamma_full_off, *new_diffusion_gamma_full_off, namelist, "diffusion_gamma_full_off", sub, out);
    diff_f64(*old_diffusion_gamma_full_on, *new_diffusion_gamma_full_on, namelist, "diffusion_gamma_full_on", sub, out);
    diff_f64(*old_diffusion_t_full_on, *new_diffusion_t_full_on, namelist, "diffusion_t_full_on", sub, out);
    diff_f64(*old_diffusion_t_full_off, *new_diffusion_t_full_off, namelist, "diffusion_t_full_off", sub, out);
    diff_bool(*old_diffusion_calculates_ionization, *new_diffusion_calculates_ionization, namelist, "diffusion_calculates_ionization", sub, out);
    diff_usize(*old_diffusion_nsmooth_typical_charge, *new_diffusion_nsmooth_typical_charge, namelist, "diffusion_nsmooth_typical_charge", sub, out);
    diff_f64(*old_diffusion_sig_factor, *new_diffusion_sig_factor, namelist, "diffusion_sig_factor", sub, out);
    diff_f64(*old_diffusion_gt_factor, *new_diffusion_gt_factor, namelist, "diffusion_gt_factor", sub, out);
    diff_f64(*old_diffusion_ad_dm_full_on, *new_diffusion_ad_dm_full_on, namelist, "diffusion_ad_dm_full_on", sub, out);
    diff_f64(*old_diffusion_ad_dm_full_off, *new_diffusion_ad_dm_full_off, namelist, "diffusion_ad_dm_full_off", sub, out);
    diff_f64(*old_diffusion_ad_boost_factor, *new_diffusion_ad_boost_factor, namelist, "diffusion_ad_boost_factor", sub, out);
    diff_f64(*old_diffusion_vlimit_dm_full_on, *new_diffusion_vlimit_dm_full_on, namelist, "diffusion_vlimit_dm_full_on", sub, out);
    diff_f64(*old_diffusion_vlimit_dm_full_off, *new_diffusion_vlimit_dm_full_off, namelist, "diffusion_vlimit_dm_full_off", sub, out);
    diff_f64(*old_diffusion_vlimit, *new_diffusion_vlimit, namelist, "diffusion_vlimit", sub, out);
    diff_f64(*old_diffusion_min_t_for_radaccel, *new_diffusion_min_t_for_radaccel, namelist, "diffusion_min_t_for_radaccel", sub, out);
    diff_f64(*old_diffusion_max_t_for_radaccel, *new_diffusion_max_t_for_radaccel, namelist, "diffusion_max_t_for_radaccel", sub, out);
    diff_isize(*old_diffusion_min_z_for_radaccel, *new_diffusion_min_z_for_radaccel, namelist, "diffusion_min_z_for_radaccel", sub, out);
    diff_isize(*old_diffusion_max_z_for_radaccel, *new_diffusion_max_z_for_radaccel, namelist, "diffusion_max_z_for_radaccel", sub, out);
    diff_bool(*old_diffusion_screening_for_radaccel, *new_diffusion_screening_for_radaccel, namelist, "diffusion_screening_for_radaccel", sub, out);
    diff_bool(*old_diffusion_use_full_net, *new_diffusion_use_full_net, namelist, "diffusion_use_full_net", sub, out);
    diff_usize(*old_diffusion_num_classes, *new_diffusion_num_classes, namelist, "diffusion_num_classes", sub, out);
    diff_slice_string(old_diffusion_class_representative.as_slice(), new_diffusion_class_representative.as_slice(), namelist, "diffusion_class_representative", out);
    diff_slice_f64(old_diffusion_class_a_max.as_slice(), new_diffusion_class_a_max.as_slice(), namelist, "diffusion_class_a_max", out);
    diff_slice_f64(old_diffusion_class_typical_charge.as_slice(), new_diffusion_class_typical_charge.as_slice(), namelist, "diffusion_class_typical_charge", out);
    diff_slice_f64(old_diffusion_class_factor.as_slice(), new_diffusion_class_factor.as_slice(), namelist, "diffusion_class_factor", out);
    diff_bool(*old_diffusion_use_isolve, *new_diffusion_use_isolve, namelist, "diffusion_use_isolve", sub, out);
    diff_f64(*old_diffusion_rtol_for_isolve, *new_diffusion_rtol_for_isolve, namelist, "diffusion_rtol_for_isolve", sub, out);
    diff_f64(*old_diffusion_atol_for_isolve, *new_diffusion_atol_for_isolve, namelist, "diffusion_atol_for_isolve", sub, out);
    diff_usize(*old_diffusion_maxsteps_for_isolve, *new_diffusion_maxsteps_for_isolve, namelist, "diffusion_maxsteps_for_isolve", sub, out);
    diff_string(old_diffusion_isolve_solver, new_diffusion_isolve_solver, namelist, "diffusion_isolve_solver", sub, out);
    diff_isize(*old_diffusion_dump_call_number, *new_diffusion_dump_call_number, namelist, "diffusion_dump_call_number", sub, out);
    diff_bool(*old_phase_separation_mixing_use_brunt, *new_phase_separation_mixing_use_brunt, namelist, "phase_separation_mixing_use_brunt", sub, out);
    diff_bool(*old_phase_separation_no_diffusion, *new_phase_separation_no_diffusion, namelist, "phase_separation_no_diffusion", sub, out);
    diff_bool(*old_use_other_diffusion, *new_use_other_diffusion, namelist, "use_other_diffusion", sub, out);
    diff_bool(*old_use_other_diffusion_factor, *new_use_other_diffusion_factor, namelist, "use_other_diffusion_factor", sub, out);
    diff_bool(*old_use_other_diffusion_coefficients, *new_use_other_diffusion_coefficients, namelist, "use_other_diffusion_coefficients", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_misc_controls(
    old: &MiscControls,
    new: &MiscControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let MiscControls {
        v_drag_factor: old_v_drag_factor,
        v_drag: old_v_drag,
        q_for_v_drag_full_off: old_q_for_v_drag_full_off,
        q_for_v_drag_full_on: old_q_for_v_drag_full_on,
        fix_d_eos_dxa_partials: old_fix_d_eos_dxa_partials,
        lgt_lo_for_set_new_abundances: old_lgt_lo_for_set_new_abundances,
        lgt_hi_for_set_new_abundances: old_lgt_hi_for_set_new_abundances,
        rsp2_min_lt_div_l_for_overshooting_mixing_type: old_rsp2_min_lt_div_l_for_overshooting_mixing_type,
        rsp2_min_lc_div_l_for_convective_mixing_type: old_rsp2_min_lc_div_l_for_convective_mixing_type,
        default_net_name: old_default_net_name,
        use_other_gradr_factor: old_use_other_gradr_factor,
        use_other_energy_implicit: old_use_other_energy_implicit,
        tdc_hydro_nz: old_tdc_hydro_nz,
        tdc_hydro_nz_outer: old_tdc_hydro_nz_outer,
        tdc_hydro_t_anchor: old_tdc_hydro_t_anchor,
        tdc_hydro_dq_1_factor: old_tdc_hydro_dq_1_factor,
        remesh_for_tdc_pulsations_log_core_zoning: old_remesh_for_tdc_pulsations_log_core_zoning,
        fgong_header: old_fgong_header,
        energy_conservation_dump_model_number: old_energy_conservation_dump_model_number,
        solver_save_photo_call_number: old_solver_save_photo_call_number,
        use_other_pgstar_plots: old_use_other_pgstar_plots,
        use_other_set_pgstar_controls: old_use_other_set_pgstar_controls,
        use_other_export_pulse_data: old_use_other_export_pulse_data,
        use_other_get_pulse_data: old_use_other_get_pulse_data,
        use_other_edit_pulse_data: old_use_other_edit_pulse_data,
        save_controls_namelist: old_save_controls_namelist,
        controls_namelist_name: old_controls_namelist_name,
        atm_fixed_teff: old_atm_fixed_teff,
        atm_fixed_tsurf: old_atm_fixed_tsurf,
        atm_fixed_psurf: old_atm_fixed_psurf,
        use_other_net_get: old_use_other_net_get,
        use_other_net_derivs: old_use_other_net_derivs,
        star_history_dbl_format: old_star_history_dbl_format,
        star_history_int_format: old_star_history_int_format,
        star_history_txt_format: old_star_history_txt_format,
        profile_dbl_format: old_profile_dbl_format,
        profile_int_format: old_profile_int_format,
        profile_txt_format: old_profile_txt_format,
        tsurf_factor: old_tsurf_factor,
        use_other_astero_freq_corr: old_use_other_astero_freq_corr,
    } = old;
    let MiscControls {
        v_drag_factor: new_v_drag_factor,
        v_drag: new_v_drag,
        q_for_v_drag_full_off: new_q_for_v_drag_full_off,
        q_for_v_drag_full_on: new_q_for_v_drag_full_on,
        fix_d_eos_dxa_partials: new_fix_d_eos_dxa_partials,
        lgt_lo_for_set_new_abundances: new_lgt_lo_for_set_new_abundances,
        lgt_hi_for_set_new_abundances: new_lgt_hi_for_set_new_abundances,
        rsp2_min_lt_div_l_for_overshooting_mixing_type: new_rsp2_min_lt_div_l_for_overshooting_mixing_type,
        rsp2_min_lc_div_l_for_convective_mixing_type: new_rsp2_min_lc_div_l_for_convective_mixing_type,
        default_net_name: new_default_net_name,
        use_other_gradr_factor: new_use_other_gradr_factor,
        use_other_energy_implicit: new_use_other_energy_implicit,
        tdc_hydro_nz: new_tdc_hydro_nz,
        tdc_hydro_nz_outer: new_tdc_hydro_nz_outer,
        tdc_hydro_t_anchor: new_tdc_hydro_t_anchor,
        tdc_hydro_dq_1_factor: new_tdc_hydro_dq_1_factor,
        remesh_for_tdc_pulsations_log_core_zoning: new_remesh_for_tdc_pulsations_log_core_zoning,
        fgong_header: new_fgong_header,
        energy_conservation_dump_model_number: new_energy_conservation_dump_model_number,
        solver_save_photo_call_number: new_solver_save_photo_call_number,
        use_other_pgstar_plots: new_use_other_pgstar_plots,
        use_other_set_pgstar_controls: new_use_other_set_pgstar_controls,
        use_other_export_pulse_data: new_use_other_export_pulse_data,
        use_other_get_pulse_data: new_use_other_get_pulse_data,
        use_other_edit_pulse_data: new_use_other_edit_pulse_data,
        save_controls_namelist: new_save_controls_namelist,
        controls_namelist_name: new_controls_namelist_name,
        atm_fixed_teff: new_atm_fixed_teff,
        atm_fixed_tsurf: new_atm_fixed_tsurf,
        atm_fixed_psurf: new_atm_fixed_psurf,
        use_other_net_get: new_use_other_net_get,
        use_other_net_derivs: new_use_other_net_derivs,
        star_history_dbl_format: new_star_history_dbl_format,
        star_history_int_format: new_star_history_int_format,
        star_history_txt_format: new_star_history_txt_format,
        profile_dbl_format: new_profile_dbl_format,
        profile_int_format: new_profile_int_format,
        profile_txt_format: new_profile_txt_format,
        tsurf_factor: new_tsurf_factor,
        use_other_astero_freq_corr: new_use_other_astero_freq_corr,
    } = new;
    diff_f64(*old_v_drag_factor, *new_v_drag_factor, namelist, "v_drag_factor", sub, out);
    diff_f64(*old_v_drag, *new_v_drag, namelist, "v_drag", sub, out);
    diff_f64(*old_q_for_v_drag_full_off, *new_q_for_v_drag_full_off, namelist, "q_for_v_drag_full_off", sub, out);
    diff_f64(*old_q_for_v_drag_full_on, *new_q_for_v_drag_full_on, namelist, "q_for_v_drag_full_on", sub, out);
    diff_bool(*old_fix_d_eos_dxa_partials, *new_fix_d_eos_dxa_partials, namelist, "fix_d_eos_dxa_partials", sub, out);
    diff_f64(*old_lgt_lo_for_set_new_abundances, *new_lgt_lo_for_set_new_abundances, namelist, "lgt_lo_for_set_new_abundances", sub, out);
    diff_f64(*old_lgt_hi_for_set_new_abundances, *new_lgt_hi_for_set_new_abundances, namelist, "lgt_hi_for_set_new_abundances", sub, out);
    diff_f64(*old_rsp2_min_lt_div_l_for_overshooting_mixing_type, *new_rsp2_min_lt_div_l_for_overshooting_mixing_type, namelist, "rsp2_min_lt_div_l_for_overshooting_mixing_type", sub, out);
    diff_f64(*old_rsp2_min_lc_div_l_for_convective_mixing_type, *new_rsp2_min_lc_div_l_for_convective_mixing_type, namelist, "rsp2_min_lc_div_l_for_convective_mixing_type", sub, out);
    diff_string(old_default_net_name, new_default_net_name, namelist, "default_net_name", sub, out);
    diff_bool(*old_use_other_gradr_factor, *new_use_other_gradr_factor, namelist, "use_other_gradr_factor", sub, out);
    diff_bool(*old_use_other_energy_implicit, *new_use_other_energy_implicit, namelist, "use_other_energy_implicit", sub, out);
    diff_i64(*old_tdc_hydro_nz, *new_tdc_hydro_nz, namelist, "tdc_hydro_nz", sub, out);
    diff_i64(*old_tdc_hydro_nz_outer, *new_tdc_hydro_nz_outer, namelist, "tdc_hydro_nz_outer", sub, out);
    diff_f64(*old_tdc_hydro_t_anchor, *new_tdc_hydro_t_anchor, namelist, "tdc_hydro_t_anchor", sub, out);
    diff_f64(*old_tdc_hydro_dq_1_factor, *new_tdc_hydro_dq_1_factor, namelist, "tdc_hydro_dq_1_factor", sub, out);
    diff_bool(*old_remesh_for_tdc_pulsations_log_core_zoning, *new_remesh_for_tdc_pulsations_log_core_zoning, namelist, "remesh_for_tdc_pulsations_log_core_zoning", sub, out);
    diff_slice_string(old_fgong_header.as_slice(), new_fgong_header.as_slice(), namelist, "fgong_header", out);
    diff_i64(*old_energy_conservation_dump_model_number, *new_energy_conservation_dump_model_number, namelist, "energy_conservation_dump_model_number", sub, out);
    diff_i64(*old_solver_save_photo_call_number, *new_solver_save_photo_call_number, namelist, "solver_save_photo_call_number", sub, out);
    diff_bool(*old_use_other_pgstar_plots, *new_use_other_pgstar_plots, namelist, "use_other_pgstar_plots", sub, out);
    diff_bool(*old_use_other_set_pgstar_controls, *new_use_other_set_pgstar_controls, namelist, "use_other_set_pgstar_controls", sub, out);
    diff_bool(*old_use_other_export_pulse_data, *new_use_other_export_pulse_data, namelist, "use_other_export_pulse_data", sub, out);
    diff_bool(*old_use_other_get_pulse_data, *new_use_other_get_pulse_data, namelist, "use_other_get_pulse_data", sub, out);
    diff_bool(*old_use_other_edit_pulse_data, *new_use_other_edit_pulse_data, namelist, "use_other_edit_pulse_data", sub, out);
    diff_bool(*old_save_controls_namelist, *new_save_controls_namelist, namelist, "save_controls_namelist", sub, out);
    diff_string(old_controls_namelist_name, new_controls_namelist_name, namelist, "controls_namelist_name", sub, out);
    diff_f64(*old_atm_fixed_teff, *new_atm_fixed_teff, namelist, "atm_fixed_teff", sub, out);
    diff_f64(*old_atm_fixed_tsurf, *new_atm_fixed_tsurf, namelist, "atm_fixed_tsurf", sub, out);
    diff_f64(*old_atm_fixed_psurf, *new_atm_fixed_psurf, namelist, "atm_fixed_psurf", sub, out);
    diff_bool(*old_use_other_net_get, *new_use_other_net_get, namelist, "use_other_net_get", sub, out);
    diff_bool(*old_use_other_net_derivs, *new_use_other_net_derivs, namelist, "use_other_net_derivs", sub, out);
    diff_string(old_star_history_dbl_format, new_star_history_dbl_format, namelist, "star_history_dbl_format", sub, out);
    diff_string(old_star_history_int_format, new_star_history_int_format, namelist, "star_history_int_format", sub, out);
    diff_string(old_star_history_txt_format, new_star_history_txt_format, namelist, "star_history_txt_format", sub, out);
    diff_string(old_profile_dbl_format, new_profile_dbl_format, namelist, "profile_dbl_format", sub, out);
    diff_string(old_profile_int_format, new_profile_int_format, namelist, "profile_int_format", sub, out);
    diff_string(old_profile_txt_format, new_profile_txt_format, namelist, "profile_txt_format", sub, out);
    diff_f64(*old_tsurf_factor, *new_tsurf_factor, namelist, "tsurf_factor", sub, out);
    diff_bool(*old_use_other_astero_freq_corr, *new_use_other_astero_freq_corr, namelist, "use_other_astero_freq_corr", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_overshoot_param_set(
    old: &OvershootParamSet,
    new: &OvershootParamSet,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let OvershootParamSet {
        scheme: old_scheme,
        zone_type: old_zone_type,
        zone_loc: old_zone_loc,
        bdy_loc: old_bdy_loc,
        f: old_f,
        f0: old_f0,
        d0: old_d0,
        delta0: old_delta0,
        mass_full_on: old_mass_full_on,
        mass_full_off: old_mass_full_off,
    } = old;
    let OvershootParamSet {
        scheme: new_scheme,
        zone_type: new_zone_type,
        zone_loc: new_zone_loc,
        bdy_loc: new_bdy_loc,
        f: new_f,
        f0: new_f0,
        d0: new_d0,
        delta0: new_delta0,
        mass_full_on: new_mass_full_on,
        mass_full_off: new_mass_full_off,
    } = new;
    diff_string(old_scheme, new_scheme, namelist, "scheme", sub, out);
    diff_string(old_zone_type, new_zone_type, namelist, "zone_type", sub, out);
    diff_string(old_zone_loc, new_zone_loc, namelist, "zone_loc", sub, out);
    diff_string(old_bdy_loc, new_bdy_loc, namelist, "bdy_loc", sub, out);
    diff_f64(*old_f, *new_f, namelist, "f", sub, out);
    diff_f64(*old_f0, *new_f0, namelist, "f0", sub, out);
    diff_f64(*old_d0, *new_d0, namelist, "d0", sub, out);
    diff_f64(*old_delta0, *new_delta0, namelist, "delta0", sub, out);
    diff_f64(*old_mass_full_on, *new_mass_full_on, namelist, "mass_full_on", sub, out);
    diff_f64(*old_mass_full_off, *new_mass_full_off, namelist, "mass_full_off", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_predictive_param_set(
    old: &PredictiveParamSet,
    new: &PredictiveParamSet,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let PredictiveParamSet {
        predictive_mix: old_predictive_mix,
        zone_type: old_zone_type,
        zone_loc: old_zone_loc,
        bdy_loc: old_bdy_loc,
        bdy_q_min: old_bdy_q_min,
        bdy_q_max: old_bdy_q_max,
        superad_thresh: old_superad_thresh,
        avoid_reversal: old_avoid_reversal,
        limit_ingestion: old_limit_ingestion,
        ingestion_factor: old_ingestion_factor,
    } = old;
    let PredictiveParamSet {
        predictive_mix: new_predictive_mix,
        zone_type: new_zone_type,
        zone_loc: new_zone_loc,
        bdy_loc: new_bdy_loc,
        bdy_q_min: new_bdy_q_min,
        bdy_q_max: new_bdy_q_max,
        superad_thresh: new_superad_thresh,
        avoid_reversal: new_avoid_reversal,
        limit_ingestion: new_limit_ingestion,
        ingestion_factor: new_ingestion_factor,
    } = new;
    diff_bool(*old_predictive_mix, *new_predictive_mix, namelist, "predictive_mix", sub, out);
    diff_string(old_zone_type, new_zone_type, namelist, "zone_type", sub, out);
    diff_string(old_zone_loc, new_zone_loc, namelist, "zone_loc", sub, out);
    diff_string(old_bdy_loc, new_bdy_loc, namelist, "bdy_loc", sub, out);
    diff_f64(*old_bdy_q_min, *new_bdy_q_min, namelist, "bdy_q_min", sub, out);
    diff_f64(*old_bdy_q_max, *new_bdy_q_max, namelist, "bdy_q_max", sub, out);
    diff_f64(*old_superad_thresh, *new_superad_thresh, namelist, "superad_thresh", sub, out);
    diff_string(old_avoid_reversal, new_avoid_reversal, namelist, "avoid_reversal", sub, out);
    diff_string(old_limit_ingestion, new_limit_ingestion, namelist, "limit_ingestion", sub, out);
    diff_f64(*old_ingestion_factor, *new_ingestion_factor, namelist, "ingestion_factor", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_mix_wind_controls(
    old: &MixWindControls,
    new: &MixWindControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let MixWindControls {
        overshoot_sets: old_overshoot_sets,
        overshoot_d_min: old_overshoot_d_min,
        overshoot_brunt_b_max: old_overshoot_brunt_b_max,
        min_overshoot_q: old_min_overshoot_q,
        overshoot_alpha: old_overshoot_alpha,
        limit_overshoot_hp_using_size_of_convection_zone: old_limit_overshoot_hp_using_size_of_convection_zone,
        burn_z_mix_region_logt: old_burn_z_mix_region_logt,
        burn_he_mix_region_logt: old_burn_he_mix_region_logt,
        burn_h_mix_region_logt: old_burn_h_mix_region_logt,
        max_y_for_burn_z_mix_region: old_max_y_for_burn_z_mix_region,
        max_x_for_burn_he_mix_region: old_max_x_for_burn_he_mix_region,
        predictive_sets: old_predictive_sets,
        conv_premix_avoid_increase: old_conv_premix_avoid_increase,
        conv_premix_time_factor: old_conv_premix_time_factor,
        conv_premix_fix_pgas: old_conv_premix_fix_pgas,
        make_gradr_sticky_in_solver_iters: old_make_gradr_sticky_in_solver_iters,
        zero_when_allocate: old_zero_when_allocate,
        min_logt_for_make_gradr_sticky_in_solver_iters: old_min_logt_for_make_gradr_sticky_in_solver_iters,
        set_min_d_mix: old_set_min_d_mix,
        mass_lower_limit_for_min_d_mix: old_mass_lower_limit_for_min_d_mix,
        mass_upper_limit_for_min_d_mix: old_mass_upper_limit_for_min_d_mix,
        min_center_ye_for_min_d_mix: old_min_center_ye_for_min_d_mix,
        okay_to_remove_mixing_singleton: old_okay_to_remove_mixing_singleton,
        clip_d_limit: old_clip_d_limit,
        min_convective_gap: old_min_convective_gap,
        min_thermohaline_gap: old_min_thermohaline_gap,
        min_thermohaline_dropout: old_min_thermohaline_dropout,
        max_dropout_gradl_sub_grada: old_max_dropout_gradl_sub_grada,
        min_semiconvection_gap: old_min_semiconvection_gap,
        remove_embedded_semiconvection: old_remove_embedded_semiconvection,
        hot_wind_scheme: old_hot_wind_scheme,
        rgb_to_agb_wind_switch: old_rgb_to_agb_wind_switch,
        dutch_wind_lowt_scheme: old_dutch_wind_lowt_scheme,
        bjorklund_scaling_factor: old_bjorklund_scaling_factor,
        de_jager_scaling_factor: old_de_jager_scaling_factor,
        van_loon_scaling_factor: old_van_loon_scaling_factor,
        nieuwenhuijzen_scaling_factor: old_nieuwenhuijzen_scaling_factor,
        min_wind: old_min_wind,
        max_wind: old_max_wind,
        mdot_omega_power: old_mdot_omega_power,
        max_rotational_mdot_boost: old_max_rotational_mdot_boost,
        max_mdot_jump_for_rotation: old_max_mdot_jump_for_rotation,
        rotational_mdot_boost_fac: old_rotational_mdot_boost_fac,
        rotational_mdot_kh_fac: old_rotational_mdot_kh_fac,
        max_mdot_redo_cnt: old_max_mdot_redo_cnt,
        min_years_dt_for_redo_mdot: old_min_years_dt_for_redo_mdot,
        surf_omega_div_omega_crit_tol: old_surf_omega_div_omega_crit_tol,
        mdot_revise_factor: old_mdot_revise_factor,
        implicit_mdot_boost: old_implicit_mdot_boost,
        surf_avg_tau_min: old_surf_avg_tau_min,
        surf_avg_tau: old_surf_avg_tau,
        am_d_mix_factor: old_am_d_mix_factor,
        no_wind_if_no_rotation: old_no_wind_if_no_rotation,
        super_eddington_wind_ledd_factor: old_super_eddington_wind_ledd_factor,
        wind_boost_full_off_l_div_ledd: old_wind_boost_full_off_l_div_ledd,
        wind_boost_full_on_l_div_ledd: old_wind_boost_full_on_l_div_ledd,
        super_eddington_wind_max_boost: old_super_eddington_wind_max_boost,
        max_star_mass_for_gain: old_max_star_mass_for_gain,
        min_star_mass_for_loss: old_min_star_mass_for_loss,
        use_accreted_material_j: old_use_accreted_material_j,
        accreted_material_j: old_accreted_material_j,
        min_q_for_k_below_const_q: old_min_q_for_k_below_const_q,
        max_q_for_k_below_const_q: old_max_q_for_k_below_const_q,
        max_logt_for_k_below_const_q: old_max_logt_for_k_below_const_q,
        min_q_for_k_const_mass: old_min_q_for_k_const_mass,
        max_q_for_k_const_mass: old_max_q_for_k_const_mass,
        max_logt_for_k_const_mass: old_max_logt_for_k_const_mass,
        eps_mdot_factor: old_eps_mdot_factor,
        eps_mdot_leak_frac_factor: old_eps_mdot_leak_frac_factor,
        eps_wd_sedimentation_factor: old_eps_wd_sedimentation_factor,
        extra_power_source: old_extra_power_source,
        inject_uniform_extra_heat: old_inject_uniform_extra_heat,
        min_q_for_uniform_extra_heat: old_min_q_for_uniform_extra_heat,
        max_q_for_uniform_extra_heat: old_max_q_for_uniform_extra_heat,
        inject_extra_ergs_sec: old_inject_extra_ergs_sec,
        base_of_inject_extra_ergs_sec: old_base_of_inject_extra_ergs_sec,
        total_mass_for_inject_extra_ergs_sec: old_total_mass_for_inject_extra_ergs_sec,
        start_time_for_inject_extra_ergs_sec: old_start_time_for_inject_extra_ergs_sec,
        duration_for_inject_extra_ergs_sec: old_duration_for_inject_extra_ergs_sec,
        inject_until_reach_model_with_total_energy: old_inject_until_reach_model_with_total_energy,
        max_allowed_nz: old_max_allowed_nz,
        remesh_max_allowed_logt: old_remesh_max_allowed_logt,
        mesh_pgas_div_p_exponent: old_mesh_pgas_div_p_exponent,
        mesh_delta_coeff_for_hight: old_mesh_delta_coeff_for_hight,
        logt_max_for_standard_mesh_delta_coeff: old_logt_max_for_standard_mesh_delta_coeff,
        logt_min_for_hight_mesh_delta_coeff: old_logt_min_for_hight_mesh_delta_coeff,
        max_dq: old_max_dq,
        min_dq: old_min_dq,
        min_dq_for_split: old_min_dq_for_split,
        min_dq_for_xa: old_min_dq_for_xa,
        min_dq_for_xa_convective: old_min_dq_for_xa_convective,
        min_dq_for_logt: old_min_dq_for_logt,
        mesh_min_dlnr: old_mesh_min_dlnr,
        merge_if_dlnr_too_small: old_merge_if_dlnr_too_small,
        mesh_min_dr_div_drstar: old_mesh_min_dr_div_drstar,
        merge_if_dr_div_drstar_too_small: old_merge_if_dr_div_drstar_too_small,
        mesh_min_dr_div_cs: old_mesh_min_dr_div_cs,
        merge_if_dr_div_cs_too_small: old_merge_if_dr_div_cs_too_small,
        mesh_max_allowed_ratio: old_mesh_max_allowed_ratio,
        max_delta_x_for_merge: old_max_delta_x_for_merge,
        max_surface_cell_dq: old_max_surface_cell_dq,
        min_surface_cell_dq: old_min_surface_cell_dq,
        max_center_cell_dq: old_max_center_cell_dq,
        max_num_subcells: old_max_num_subcells,
        max_num_merge_cells: old_max_num_merge_cells,
        max_num_merge_surface_cells: old_max_num_merge_surface_cells,
        mesh_adjust_get_t_from_e: old_mesh_adjust_get_t_from_e,
        mesh_ok_to_merge: old_mesh_ok_to_merge,
        mesh_max_k_old_for_split: old_mesh_max_k_old_for_split,
        mesh_min_k_old_for_split: old_mesh_min_k_old_for_split,
        e_function_weight: old_e_function_weight,
        e_function_param: old_e_function_param,
        p_function_weight: old_p_function_weight,
        t_function1_weight: old_t_function1_weight,
        t_function2_weight: old_t_function2_weight,
        t_function2_param: old_t_function2_param,
        r_function_weight: old_r_function_weight,
        r_function_param: old_r_function_param,
        r_function2_weight: old_r_function2_weight,
        r_function2_param1: old_r_function2_param1,
        r_function2_param2: old_r_function2_param2,
        r_function3_weight: old_r_function3_weight,
        m_function_weight: old_m_function_weight,
        m_function_param: old_m_function_param,
        gradt_function_weight: old_gradt_function_weight,
        log_tau_function_weight: old_log_tau_function_weight,
        log_kap_function_weight: old_log_kap_function_weight,
        omega_function_weight: old_omega_function_weight,
        gam_function_weight: old_gam_function_weight,
        gam_function_param1: old_gam_function_param1,
        gam_function_param2: old_gam_function_param2,
        xa_function_species: old_xa_function_species,
        xa_function_weight: old_xa_function_weight,
        xa_function_param: old_xa_function_param,
        xa_mesh_delta_coeff: old_xa_mesh_delta_coeff,
        mesh_delta_coeff_factor_smooth_iters: old_mesh_delta_coeff_factor_smooth_iters,
        mesh_logx_species: old_mesh_logx_species,
        mesh_logx_min_for_extra: old_mesh_logx_min_for_extra,
        mesh_dlogx_dlogp_extra: old_mesh_dlogx_dlogp_extra,
        mesh_dlogx_dlogp_full_on: old_mesh_dlogx_dlogp_full_on,
        mesh_dlogx_dlogp_full_off: old_mesh_dlogx_dlogp_full_off,
        mesh_dlog_eps_min_for_extra: old_mesh_dlog_eps_min_for_extra,
        mesh_dlog_eps_dlogp_full_on: old_mesh_dlog_eps_dlogp_full_on,
        mesh_dlog_eps_dlogp_full_off: old_mesh_dlog_eps_dlogp_full_off,
        mesh_dlog_pp_dlogp_extra: old_mesh_dlog_pp_dlogp_extra,
        mesh_dlog_cno_dlogp_extra: old_mesh_dlog_cno_dlogp_extra,
        mesh_dlog_3alf_dlogp_extra: old_mesh_dlog_3alf_dlogp_extra,
        mesh_dlog_burn_c_dlogp_extra: old_mesh_dlog_burn_c_dlogp_extra,
        mesh_dlog_burn_n_dlogp_extra: old_mesh_dlog_burn_n_dlogp_extra,
        mesh_dlog_burn_o_dlogp_extra: old_mesh_dlog_burn_o_dlogp_extra,
        mesh_dlog_burn_ne_dlogp_extra: old_mesh_dlog_burn_ne_dlogp_extra,
        mesh_dlog_burn_na_dlogp_extra: old_mesh_dlog_burn_na_dlogp_extra,
        mesh_dlog_burn_mg_dlogp_extra: old_mesh_dlog_burn_mg_dlogp_extra,
        mesh_dlog_cc_dlogp_extra: old_mesh_dlog_cc_dlogp_extra,
        mesh_dlog_co_dlogp_extra: old_mesh_dlog_co_dlogp_extra,
        mesh_dlog_oo_dlogp_extra: old_mesh_dlog_oo_dlogp_extra,
        mesh_dlog_burn_si_dlogp_extra: old_mesh_dlog_burn_si_dlogp_extra,
        mesh_dlog_burn_s_dlogp_extra: old_mesh_dlog_burn_s_dlogp_extra,
        mesh_dlog_burn_ar_dlogp_extra: old_mesh_dlog_burn_ar_dlogp_extra,
        mesh_dlog_burn_ca_dlogp_extra: old_mesh_dlog_burn_ca_dlogp_extra,
        mesh_dlog_burn_ti_dlogp_extra: old_mesh_dlog_burn_ti_dlogp_extra,
        mesh_dlog_burn_cr_dlogp_extra: old_mesh_dlog_burn_cr_dlogp_extra,
        mesh_dlog_burn_fe_dlogp_extra: old_mesh_dlog_burn_fe_dlogp_extra,
        mesh_dlog_pnhe4_dlogp_extra: old_mesh_dlog_pnhe4_dlogp_extra,
        mesh_dlog_other_dlogp_extra: old_mesh_dlog_other_dlogp_extra,
        mesh_dlog_photo_dlogp_extra: old_mesh_dlog_photo_dlogp_extra,
        convective_bdy_weight: old_convective_bdy_weight,
        convective_bdy_dq_limit: old_convective_bdy_dq_limit,
        convective_bdy_min_dt_yrs: old_convective_bdy_min_dt_yrs,
        max_rel_delta_ie_for_mesh_total_energy_balance: old_max_rel_delta_ie_for_mesh_total_energy_balance,
        trace_mesh_adjust_error_in_conservation: old_trace_mesh_adjust_error_in_conservation,
        restore_mesh_on_retry: old_restore_mesh_on_retry,
        num_steps_to_hold_mesh_after_retry: old_num_steps_to_hold_mesh_after_retry,
        remesh_dt_limit: old_remesh_dt_limit,
        use_other_mesh_functions: old_use_other_mesh_functions,
        use_other_mesh_delta_coeff_factor: old_use_other_mesh_delta_coeff_factor,
        use_hydro_merge_limits_in_mesh_plan: old_use_hydro_merge_limits_in_mesh_plan,
        use_split_merge_amr: old_use_split_merge_amr,
        split_merge_amr_logtau_zoning: old_split_merge_amr_logtau_zoning,
        split_merge_amr_log_zoning: old_split_merge_amr_log_zoning,
        split_merge_amr_hybrid_zoning: old_split_merge_amr_hybrid_zoning,
        split_merge_amr_flipped_hybrid_zoning: old_split_merge_amr_flipped_hybrid_zoning,
        split_merge_amr_nz_baseline: old_split_merge_amr_nz_baseline,
        split_merge_amr_nz_r_core: old_split_merge_amr_nz_r_core,
        split_merge_amr_nz_r_core_fraction: old_split_merge_amr_nz_r_core_fraction,
        split_merge_amr_mesh_delta_coeff: old_split_merge_amr_mesh_delta_coeff,
        split_merge_amr_maxlong: old_split_merge_amr_maxlong,
        split_merge_amr_maxshort: old_split_merge_amr_maxshort,
        merge_amr_max_abs_du_div_cs: old_merge_amr_max_abs_du_div_cs,
        merge_amr_du_div_cs_limit_only_for_compression: old_merge_amr_du_div_cs_limit_only_for_compression,
        merge_amr_inhibit_at_jumps: old_merge_amr_inhibit_at_jumps,
        merge_amr_ignore_surface_cells: old_merge_amr_ignore_surface_cells,
        merge_amr_k_for_ignore_surface_cells: old_merge_amr_k_for_ignore_surface_cells,
        merge_amr_ignore_core_cells: old_merge_amr_ignore_core_cells,
        merge_amr_logt_for_ignore_core_cells: old_merge_amr_logt_for_ignore_core_cells,
        split_amr_ignore_core_cells: old_split_amr_ignore_core_cells,
        split_amr_logt_for_ignore_core_cells: old_split_amr_logt_for_ignore_core_cells,
        split_merge_amr_avoid_repeated_remesh: old_split_merge_amr_avoid_repeated_remesh,
        split_merge_amr_dq_min: old_split_merge_amr_dq_min,
        split_merge_amr_dq_max: old_split_merge_amr_dq_max,
        split_merge_amr_r_core_cm: old_split_merge_amr_r_core_cm,
        split_merge_amr_max_iters: old_split_merge_amr_max_iters,
        split_merge_amr_okay_to_split_1: old_split_merge_amr_okay_to_split_1,
        split_merge_amr_okay_to_split_nz: old_split_merge_amr_okay_to_split_nz,
        equal_split_density_amr: old_equal_split_density_amr,
        delta_mdot_atol: old_delta_mdot_atol,
        delta_mdot_rtol: old_delta_mdot_rtol,
        delta_mdot_limit: old_delta_mdot_limit,
        delta_mdot_hard_limit: old_delta_mdot_hard_limit,
        w_div_wcrit_max: old_w_div_wcrit_max,
        w_div_wcrit_max2: old_w_div_wcrit_max2,
        simple_i_rot_flag: old_simple_i_rot_flag,
        am_gradmu_factor: old_am_gradmu_factor,
        d_dsi_factor: old_d_dsi_factor,
        d_sh_factor: old_d_sh_factor,
        d_ssi_factor: old_d_ssi_factor,
        d_es_factor: old_d_es_factor,
        d_gsf_factor: old_d_gsf_factor,
        d_st_factor: old_d_st_factor,
        d_visc_factor: old_d_visc_factor,
        am_nu_factor: old_am_nu_factor,
        am_nu_non_rotation_factor: old_am_nu_non_rotation_factor,
        am_nu_dsi_factor: old_am_nu_dsi_factor,
        am_nu_sh_factor: old_am_nu_sh_factor,
        am_nu_ssi_factor: old_am_nu_ssi_factor,
        am_nu_es_factor: old_am_nu_es_factor,
        am_nu_gsf_factor: old_am_nu_gsf_factor,
        am_nu_st_factor: old_am_nu_st_factor,
        am_nu_visc_factor: old_am_nu_visc_factor,
        am_nu_omega_rot_factor: old_am_nu_omega_rot_factor,
        am_nu_omega_non_rot_factor: old_am_nu_omega_non_rot_factor,
        am_nu_j_rot_factor: old_am_nu_j_rot_factor,
        am_nu_j_non_rot_factor: old_am_nu_j_non_rot_factor,
        smooth_d_dsi: old_smooth_d_dsi,
        smooth_d_sh: old_smooth_d_sh,
        smooth_d_ssi: old_smooth_d_ssi,
        smooth_d_es: old_smooth_d_es,
        smooth_d_gsf: old_smooth_d_gsf,
        smooth_d_st: old_smooth_d_st,
        smooth_nu_st: old_smooth_nu_st,
        d_mix_rotation_max_logt_full_on: old_d_mix_rotation_max_logt_full_on,
        d_mix_rotation_min_logt_full_off: old_d_mix_rotation_min_logt_full_off,
        d_mix_rotation_min_tau_full_on: old_d_mix_rotation_min_tau_full_on,
        d_mix_rotation_min_tau_full_off: old_d_mix_rotation_min_tau_full_off,
        set_uniform_am_nu_non_rot: old_set_uniform_am_nu_non_rot,
        uniform_am_nu_non_rot: old_uniform_am_nu_non_rot,
        set_min_am_nu_non_rot: old_set_min_am_nu_non_rot,
        min_am_nu_non_rot: old_min_am_nu_non_rot,
        min_center_ye_for_min_am_nu_non_rot: old_min_center_ye_for_min_am_nu_non_rot,
        smooth_d_omega: old_smooth_d_omega,
        smooth_am_nu_rot: old_smooth_am_nu_rot,
        d_omega_mixing_rate: old_d_omega_mixing_rate,
        d_omega_mixing_across_convection_boundary: old_d_omega_mixing_across_convection_boundary,
        max_q_for_d_omega_zero_in_convection_region: old_max_q_for_d_omega_zero_in_convection_region,
        nu_omega_mixing_rate: old_nu_omega_mixing_rate,
        nu_omega_mixing_across_convection_boundary: old_nu_omega_mixing_across_convection_boundary,
        max_q_for_nu_omega_zero_in_convection_region: old_max_q_for_nu_omega_zero_in_convection_region,
        st_angsmt: old_st_angsmt,
        st_angsml: old_st_angsml,
        am_sig_term_limit: old_am_sig_term_limit,
        angular_momentum_error_warn: old_angular_momentum_error_warn,
        angular_momentum_error_retry: old_angular_momentum_error_retry,
        recalc_mixing_info_each_substep: old_recalc_mixing_info_each_substep,
        premix_omega: old_premix_omega,
        do_adjust_j_lost: old_do_adjust_j_lost,
        adjust_j_fraction: old_adjust_j_fraction,
        min_q_for_adjust_j_lost: old_min_q_for_adjust_j_lost,
        min_j_div_delta_j: old_min_j_div_delta_j,
        skip_rotation_in_convection_zones: old_skip_rotation_in_convection_zones,
        num_cells_for_smooth_gradl_composition_term: old_num_cells_for_smooth_gradl_composition_term,
        threshold_for_smooth_gradl_composition_term: old_threshold_for_smooth_gradl_composition_term,
        num_cells_for_smooth_brunt_b: old_num_cells_for_smooth_brunt_b,
        threshold_for_smooth_brunt_b: old_threshold_for_smooth_brunt_b,
        min_magnitude_brunt_b: old_min_magnitude_brunt_b,
        brunt_n2_coefficient: old_brunt_n2_coefficient,
        recalc_mix_info_after_evolve: old_recalc_mix_info_after_evolve,
        t_mix_limit: old_t_mix_limit,
        set_min_d_mix_below_tmax: old_set_min_d_mix_below_tmax,
        min_d_mix_below_tmax: old_min_d_mix_below_tmax,
        set_min_d_mix_in_h_he: old_set_min_d_mix_in_h_he,
        min_d_mix_in_h_he: old_min_d_mix_in_h_he,
        d_mix_zero_region_bottom_q: old_d_mix_zero_region_bottom_q,
        d_mix_zero_region_top_q: old_d_mix_zero_region_top_q,
        dq_d_mix_zero_at_h_he_crossover: old_dq_d_mix_zero_at_h_he_crossover,
        dq_d_mix_zero_at_h_c_crossover: old_dq_d_mix_zero_at_h_c_crossover,
        prune_bad_cz_min_hp_height: old_prune_bad_cz_min_hp_height,
        prune_bad_cz_min_log_eps_nuc: old_prune_bad_cz_min_log_eps_nuc,
        sig_min_factor_for_high_tcenter: old_sig_min_factor_for_high_tcenter,
        tcenter_min_for_sig_min_factor_full_on: old_tcenter_min_for_sig_min_factor_full_on,
        tcenter_max_for_sig_min_factor_full_off: old_tcenter_max_for_sig_min_factor_full_off,
        max_delta_m_to_bdy_for_sig_min_factor: old_max_delta_m_to_bdy_for_sig_min_factor,
        delta_m_upper_for_sig_min_factor: old_delta_m_upper_for_sig_min_factor,
        delta_m_lower_for_sig_min_factor: old_delta_m_lower_for_sig_min_factor,
        use_t_tau_gradr_factor: old_use_t_tau_gradr_factor,
        alt_scale_height_flag: old_alt_scale_height_flag,
        mlt_use_rotation_correction: old_mlt_use_rotation_correction,
        remove_small_d_limit: old_remove_small_d_limit,
        mlt_make_surface_no_mixing: old_mlt_make_surface_no_mixing,
        max_logt_for_mlt: old_max_logt_for_mlt,
        no_mlt_below_shock: old_no_mlt_below_shock,
        max_v_for_convection: old_max_v_for_convection,
        max_q_for_convection_with_hydro_on: old_max_q_for_convection_with_hydro_on,
        max_v_div_cs_for_convection: old_max_v_div_cs_for_convection,
        max_abs_du_div_cs_for_convection: old_max_abs_du_div_cs_for_convection,
        mlt_gradt_fraction: old_mlt_gradt_fraction,
        use_superad_reduction: old_use_superad_reduction,
        superad_reduction_gamma_limit: old_superad_reduction_gamma_limit,
        superad_reduction_gamma_limit_scale: old_superad_reduction_gamma_limit_scale,
        superad_reduction_gamma_inv_scale: old_superad_reduction_gamma_inv_scale,
        superad_reduction_diff_grads_limit: old_superad_reduction_diff_grads_limit,
        superad_reduction_limit: old_superad_reduction_limit,
        okay_to_reduce_gradt_excess: old_okay_to_reduce_gradt_excess,
        gradt_excess_f1: old_gradt_excess_f1,
        gradt_excess_f2: old_gradt_excess_f2,
        gradt_excess_age_fraction: old_gradt_excess_age_fraction,
        gradt_excess_max_change: old_gradt_excess_max_change,
        gradt_excess_lambda1: old_gradt_excess_lambda1,
        gradt_excess_beta1: old_gradt_excess_beta1,
        gradt_excess_lambda2: old_gradt_excess_lambda2,
        gradt_excess_beta2: old_gradt_excess_beta2,
        gradt_excess_dlambda: old_gradt_excess_dlambda,
        gradt_excess_dbeta: old_gradt_excess_dbeta,
        gradt_excess_max_center_h1: old_gradt_excess_max_center_h1,
        gradt_excess_min_center_he4: old_gradt_excess_min_center_he4,
        gradt_excess_max_logt: old_gradt_excess_max_logt,
        gradt_excess_min_log_tau_full_on: old_gradt_excess_min_log_tau_full_on,
        gradt_excess_max_log_tau_full_off: old_gradt_excess_max_log_tau_full_off,
        tdc_num_innermost_cells_forced_nonturbulent: old_tdc_num_innermost_cells_forced_nonturbulent,
        tdc_num_outermost_cells_forced_nonturbulent: old_tdc_num_outermost_cells_forced_nonturbulent,
        conv_premix_dump_snapshots: old_conv_premix_dump_snapshots,
        mass_change_full_on_dt: old_mass_change_full_on_dt,
        mass_change_full_off_dt: old_mass_change_full_off_dt,
        max_t_center_for_any_mass_loss: old_max_t_center_for_any_mass_loss,
        max_t_center_for_full_mass_loss: old_max_t_center_for_full_mass_loss,
        wind_h_envelope_limit: old_wind_h_envelope_limit,
        wind_h_he_envelope_limit: old_wind_h_he_envelope_limit,
        wind_he_layer_limit: old_wind_he_layer_limit,
        rlo_scaling_factor: old_rlo_scaling_factor,
        rlo_wind_min_l: old_rlo_wind_min_l,
        rlo_wind_max_teff: old_rlo_wind_max_teff,
        rlo_wind_roche_lobe_radius: old_rlo_wind_roche_lobe_radius,
        rlo_wind_base_mdot: old_rlo_wind_base_mdot,
        rlo_wind_scale_height: old_rlo_wind_scale_height,
        roche_lobe_xfer_full_on: old_roche_lobe_xfer_full_on,
        roche_lobe_xfer_full_off: old_roche_lobe_xfer_full_off,
        num_accretion_species: old_num_accretion_species,
        accretion_h2: old_accretion_h2,
        accretion_he3: old_accretion_he3,
        accretion_zfracs: old_accretion_zfracs,
        accretion_dump_missing_metals_into_heaviest: old_accretion_dump_missing_metals_into_heaviest,
        z_fraction_li: old_z_fraction_li,
        z_fraction_be: old_z_fraction_be,
        z_fraction_b: old_z_fraction_b,
        z_fraction_c: old_z_fraction_c,
        z_fraction_n: old_z_fraction_n,
        z_fraction_o: old_z_fraction_o,
        z_fraction_f: old_z_fraction_f,
        z_fraction_ne: old_z_fraction_ne,
        z_fraction_na: old_z_fraction_na,
        z_fraction_mg: old_z_fraction_mg,
        z_fraction_al: old_z_fraction_al,
        z_fraction_si: old_z_fraction_si,
        z_fraction_p: old_z_fraction_p,
        z_fraction_s: old_z_fraction_s,
        z_fraction_cl: old_z_fraction_cl,
        z_fraction_ar: old_z_fraction_ar,
        z_fraction_k: old_z_fraction_k,
        z_fraction_ca: old_z_fraction_ca,
        z_fraction_sc: old_z_fraction_sc,
        z_fraction_ti: old_z_fraction_ti,
        z_fraction_v: old_z_fraction_v,
        z_fraction_cr: old_z_fraction_cr,
        z_fraction_mn: old_z_fraction_mn,
        z_fraction_fe: old_z_fraction_fe,
        z_fraction_co: old_z_fraction_co,
        z_fraction_ni: old_z_fraction_ni,
        z_fraction_cu: old_z_fraction_cu,
        z_fraction_zn: old_z_fraction_zn,
        smooth_outer_xa_big: old_smooth_outer_xa_big,
        smooth_outer_xa_small: old_smooth_outer_xa_small,
    } = old;
    let MixWindControls {
        overshoot_sets: new_overshoot_sets,
        overshoot_d_min: new_overshoot_d_min,
        overshoot_brunt_b_max: new_overshoot_brunt_b_max,
        min_overshoot_q: new_min_overshoot_q,
        overshoot_alpha: new_overshoot_alpha,
        limit_overshoot_hp_using_size_of_convection_zone: new_limit_overshoot_hp_using_size_of_convection_zone,
        burn_z_mix_region_logt: new_burn_z_mix_region_logt,
        burn_he_mix_region_logt: new_burn_he_mix_region_logt,
        burn_h_mix_region_logt: new_burn_h_mix_region_logt,
        max_y_for_burn_z_mix_region: new_max_y_for_burn_z_mix_region,
        max_x_for_burn_he_mix_region: new_max_x_for_burn_he_mix_region,
        predictive_sets: new_predictive_sets,
        conv_premix_avoid_increase: new_conv_premix_avoid_increase,
        conv_premix_time_factor: new_conv_premix_time_factor,
        conv_premix_fix_pgas: new_conv_premix_fix_pgas,
        make_gradr_sticky_in_solver_iters: new_make_gradr_sticky_in_solver_iters,
        zero_when_allocate: new_zero_when_allocate,
        min_logt_for_make_gradr_sticky_in_solver_iters: new_min_logt_for_make_gradr_sticky_in_solver_iters,
        set_min_d_mix: new_set_min_d_mix,
        mass_lower_limit_for_min_d_mix: new_mass_lower_limit_for_min_d_mix,
        mass_upper_limit_for_min_d_mix: new_mass_upper_limit_for_min_d_mix,
        min_center_ye_for_min_d_mix: new_min_center_ye_for_min_d_mix,
        okay_to_remove_mixing_singleton: new_okay_to_remove_mixing_singleton,
        clip_d_limit: new_clip_d_limit,
        min_convective_gap: new_min_convective_gap,
        min_thermohaline_gap: new_min_thermohaline_gap,
        min_thermohaline_dropout: new_min_thermohaline_dropout,
        max_dropout_gradl_sub_grada: new_max_dropout_gradl_sub_grada,
        min_semiconvection_gap: new_min_semiconvection_gap,
        remove_embedded_semiconvection: new_remove_embedded_semiconvection,
        hot_wind_scheme: new_hot_wind_scheme,
        rgb_to_agb_wind_switch: new_rgb_to_agb_wind_switch,
        dutch_wind_lowt_scheme: new_dutch_wind_lowt_scheme,
        bjorklund_scaling_factor: new_bjorklund_scaling_factor,
        de_jager_scaling_factor: new_de_jager_scaling_factor,
        van_loon_scaling_factor: new_van_loon_scaling_factor,
        nieuwenhuijzen_scaling_factor: new_nieuwenhuijzen_scaling_factor,
        min_wind: new_min_wind,
        max_wind: new_max_wind,
        mdot_omega_power: new_mdot_omega_power,
        max_rotational_mdot_boost: new_max_rotational_mdot_boost,
        max_mdot_jump_for_rotation: new_max_mdot_jump_for_rotation,
        rotational_mdot_boost_fac: new_rotational_mdot_boost_fac,
        rotational_mdot_kh_fac: new_rotational_mdot_kh_fac,
        max_mdot_redo_cnt: new_max_mdot_redo_cnt,
        min_years_dt_for_redo_mdot: new_min_years_dt_for_redo_mdot,
        surf_omega_div_omega_crit_tol: new_surf_omega_div_omega_crit_tol,
        mdot_revise_factor: new_mdot_revise_factor,
        implicit_mdot_boost: new_implicit_mdot_boost,
        surf_avg_tau_min: new_surf_avg_tau_min,
        surf_avg_tau: new_surf_avg_tau,
        am_d_mix_factor: new_am_d_mix_factor,
        no_wind_if_no_rotation: new_no_wind_if_no_rotation,
        super_eddington_wind_ledd_factor: new_super_eddington_wind_ledd_factor,
        wind_boost_full_off_l_div_ledd: new_wind_boost_full_off_l_div_ledd,
        wind_boost_full_on_l_div_ledd: new_wind_boost_full_on_l_div_ledd,
        super_eddington_wind_max_boost: new_super_eddington_wind_max_boost,
        max_star_mass_for_gain: new_max_star_mass_for_gain,
        min_star_mass_for_loss: new_min_star_mass_for_loss,
        use_accreted_material_j: new_use_accreted_material_j,
        accreted_material_j: new_accreted_material_j,
        min_q_for_k_below_const_q: new_min_q_for_k_below_const_q,
        max_q_for_k_below_const_q: new_max_q_for_k_below_const_q,
        max_logt_for_k_below_const_q: new_max_logt_for_k_below_const_q,
        min_q_for_k_const_mass: new_min_q_for_k_const_mass,
        max_q_for_k_const_mass: new_max_q_for_k_const_mass,
        max_logt_for_k_const_mass: new_max_logt_for_k_const_mass,
        eps_mdot_factor: new_eps_mdot_factor,
        eps_mdot_leak_frac_factor: new_eps_mdot_leak_frac_factor,
        eps_wd_sedimentation_factor: new_eps_wd_sedimentation_factor,
        extra_power_source: new_extra_power_source,
        inject_uniform_extra_heat: new_inject_uniform_extra_heat,
        min_q_for_uniform_extra_heat: new_min_q_for_uniform_extra_heat,
        max_q_for_uniform_extra_heat: new_max_q_for_uniform_extra_heat,
        inject_extra_ergs_sec: new_inject_extra_ergs_sec,
        base_of_inject_extra_ergs_sec: new_base_of_inject_extra_ergs_sec,
        total_mass_for_inject_extra_ergs_sec: new_total_mass_for_inject_extra_ergs_sec,
        start_time_for_inject_extra_ergs_sec: new_start_time_for_inject_extra_ergs_sec,
        duration_for_inject_extra_ergs_sec: new_duration_for_inject_extra_ergs_sec,
        inject_until_reach_model_with_total_energy: new_inject_until_reach_model_with_total_energy,
        max_allowed_nz: new_max_allowed_nz,
        remesh_max_allowed_logt: new_remesh_max_allowed_logt,
        mesh_pgas_div_p_exponent: new_mesh_pgas_div_p_exponent,
        mesh_delta_coeff_for_hight: new_mesh_delta_coeff_for_hight,
        logt_max_for_standard_mesh_delta_coeff: new_logt_max_for_standard_mesh_delta_coeff,
        logt_min_for_hight_mesh_delta_coeff: new_logt_min_for_hight_mesh_delta_coeff,
        max_dq: new_max_dq,
        min_dq: new_min_dq,
        min_dq_for_split: new_min_dq_for_split,
        min_dq_for_xa: new_min_dq_for_xa,
        min_dq_for_xa_convective: new_min_dq_for_xa_convective,
        min_dq_for_logt: new_min_dq_for_logt,
        mesh_min_dlnr: new_mesh_min_dlnr,
        merge_if_dlnr_too_small: new_merge_if_dlnr_too_small,
        mesh_min_dr_div_drstar: new_mesh_min_dr_div_drstar,
        merge_if_dr_div_drstar_too_small: new_merge_if_dr_div_drstar_too_small,
        mesh_min_dr_div_cs: new_mesh_min_dr_div_cs,
        merge_if_dr_div_cs_too_small: new_merge_if_dr_div_cs_too_small,
        mesh_max_allowed_ratio: new_mesh_max_allowed_ratio,
        max_delta_x_for_merge: new_max_delta_x_for_merge,
        max_surface_cell_dq: new_max_surface_cell_dq,
        min_surface_cell_dq: new_min_surface_cell_dq,
        max_center_cell_dq: new_max_center_cell_dq,
        max_num_subcells: new_max_num_subcells,
        max_num_merge_cells: new_max_num_merge_cells,
        max_num_merge_surface_cells: new_max_num_merge_surface_cells,
        mesh_adjust_get_t_from_e: new_mesh_adjust_get_t_from_e,
        mesh_ok_to_merge: new_mesh_ok_to_merge,
        mesh_max_k_old_for_split: new_mesh_max_k_old_for_split,
        mesh_min_k_old_for_split: new_mesh_min_k_old_for_split,
        e_function_weight: new_e_function_weight,
        e_function_param: new_e_function_param,
        p_function_weight: new_p_function_weight,
        t_function1_weight: new_t_function1_weight,
        t_function2_weight: new_t_function2_weight,
        t_function2_param: new_t_function2_param,
        r_function_weight: new_r_function_weight,
        r_function_param: new_r_function_param,
        r_function2_weight: new_r_function2_weight,
        r_function2_param1: new_r_function2_param1,
        r_function2_param2: new_r_function2_param2,
        r_function3_weight: new_r_function3_weight,
        m_function_weight: new_m_function_weight,
        m_function_param: new_m_function_param,
        gradt_function_weight: new_gradt_function_weight,
        log_tau_function_weight: new_log_tau_function_weight,
        log_kap_function_weight: new_log_kap_function_weight,
        omega_function_weight: new_omega_function_weight,
        gam_function_weight: new_gam_function_weight,
        gam_function_param1: new_gam_function_param1,
        gam_function_param2: new_gam_function_param2,
        xa_function_species: new_xa_function_species,
        xa_function_weight: new_xa_function_weight,
        xa_function_param: new_xa_function_param,
        xa_mesh_delta_coeff: new_xa_mesh_delta_coeff,
        mesh_delta_coeff_factor_smooth_iters: new_mesh_delta_coeff_factor_smooth_iters,
        mesh_logx_species: new_mesh_logx_species,
        mesh_logx_min_for_extra: new_mesh_logx_min_for_extra,
        mesh_dlogx_dlogp_extra: new_mesh_dlogx_dlogp_extra,
        mesh_dlogx_dlogp_full_on: new_mesh_dlogx_dlogp_full_on,
        mesh_dlogx_dlogp_full_off: new_mesh_dlogx_dlogp_full_off,
        mesh_dlog_eps_min_for_extra: new_mesh_dlog_eps_min_for_extra,
        mesh_dlog_eps_dlogp_full_on: new_mesh_dlog_eps_dlogp_full_on,
        mesh_dlog_eps_dlogp_full_off: new_mesh_dlog_eps_dlogp_full_off,
        mesh_dlog_pp_dlogp_extra: new_mesh_dlog_pp_dlogp_extra,
        mesh_dlog_cno_dlogp_extra: new_mesh_dlog_cno_dlogp_extra,
        mesh_dlog_3alf_dlogp_extra: new_mesh_dlog_3alf_dlogp_extra,
        mesh_dlog_burn_c_dlogp_extra: new_mesh_dlog_burn_c_dlogp_extra,
        mesh_dlog_burn_n_dlogp_extra: new_mesh_dlog_burn_n_dlogp_extra,
        mesh_dlog_burn_o_dlogp_extra: new_mesh_dlog_burn_o_dlogp_extra,
        mesh_dlog_burn_ne_dlogp_extra: new_mesh_dlog_burn_ne_dlogp_extra,
        mesh_dlog_burn_na_dlogp_extra: new_mesh_dlog_burn_na_dlogp_extra,
        mesh_dlog_burn_mg_dlogp_extra: new_mesh_dlog_burn_mg_dlogp_extra,
        mesh_dlog_cc_dlogp_extra: new_mesh_dlog_cc_dlogp_extra,
        mesh_dlog_co_dlogp_extra: new_mesh_dlog_co_dlogp_extra,
        mesh_dlog_oo_dlogp_extra: new_mesh_dlog_oo_dlogp_extra,
        mesh_dlog_burn_si_dlogp_extra: new_mesh_dlog_burn_si_dlogp_extra,
        mesh_dlog_burn_s_dlogp_extra: new_mesh_dlog_burn_s_dlogp_extra,
        mesh_dlog_burn_ar_dlogp_extra: new_mesh_dlog_burn_ar_dlogp_extra,
        mesh_dlog_burn_ca_dlogp_extra: new_mesh_dlog_burn_ca_dlogp_extra,
        mesh_dlog_burn_ti_dlogp_extra: new_mesh_dlog_burn_ti_dlogp_extra,
        mesh_dlog_burn_cr_dlogp_extra: new_mesh_dlog_burn_cr_dlogp_extra,
        mesh_dlog_burn_fe_dlogp_extra: new_mesh_dlog_burn_fe_dlogp_extra,
        mesh_dlog_pnhe4_dlogp_extra: new_mesh_dlog_pnhe4_dlogp_extra,
        mesh_dlog_other_dlogp_extra: new_mesh_dlog_other_dlogp_extra,
        mesh_dlog_photo_dlogp_extra: new_mesh_dlog_photo_dlogp_extra,
        convective_bdy_weight: new_convective_bdy_weight,
        convective_bdy_dq_limit: new_convective_bdy_dq_limit,
        convective_bdy_min_dt_yrs: new_convective_bdy_min_dt_yrs,
        max_rel_delta_ie_for_mesh_total_energy_balance: new_max_rel_delta_ie_for_mesh_total_energy_balance,
        trace_mesh_adjust_error_in_conservation: new_trace_mesh_adjust_error_in_conservation,
        restore_mesh_on_retry: new_restore_mesh_on_retry,
        num_steps_to_hold_mesh_after_retry: new_num_steps_to_hold_mesh_after_retry,
        remesh_dt_limit: new_remesh_dt_limit,
        use_other_mesh_functions: new_use_other_mesh_functions,
        use_other_mesh_delta_coeff_factor: new_use_other_mesh_delta_coeff_factor,
        use_hydro_merge_limits_in_mesh_plan: new_use_hydro_merge_limits_in_mesh_plan,
        use_split_merge_amr: new_use_split_merge_amr,
        split_merge_amr_logtau_zoning: new_split_merge_amr_logtau_zoning,
        split_merge_amr_log_zoning: new_split_merge_amr_log_zoning,
        split_merge_amr_hybrid_zoning: new_split_merge_amr_hybrid_zoning,
        split_merge_amr_flipped_hybrid_zoning: new_split_merge_amr_flipped_hybrid_zoning,
        split_merge_amr_nz_baseline: new_split_merge_amr_nz_baseline,
        split_merge_amr_nz_r_core: new_split_merge_amr_nz_r_core,
        split_merge_amr_nz_r_core_fraction: new_split_merge_amr_nz_r_core_fraction,
        split_merge_amr_mesh_delta_coeff: new_split_merge_amr_mesh_delta_coeff,
        split_merge_amr_maxlong: new_split_merge_amr_maxlong,
        split_merge_amr_maxshort: new_split_merge_amr_maxshort,
        merge_amr_max_abs_du_div_cs: new_merge_amr_max_abs_du_div_cs,
        merge_amr_du_div_cs_limit_only_for_compression: new_merge_amr_du_div_cs_limit_only_for_compression,
        merge_amr_inhibit_at_jumps: new_merge_amr_inhibit_at_jumps,
        merge_amr_ignore_surface_cells: new_merge_amr_ignore_surface_cells,
        merge_amr_k_for_ignore_surface_cells: new_merge_amr_k_for_ignore_surface_cells,
        merge_amr_ignore_core_cells: new_merge_amr_ignore_core_cells,
        merge_amr_logt_for_ignore_core_cells: new_merge_amr_logt_for_ignore_core_cells,
        split_amr_ignore_core_cells: new_split_amr_ignore_core_cells,
        split_amr_logt_for_ignore_core_cells: new_split_amr_logt_for_ignore_core_cells,
        split_merge_amr_avoid_repeated_remesh: new_split_merge_amr_avoid_repeated_remesh,
        split_merge_amr_dq_min: new_split_merge_amr_dq_min,
        split_merge_amr_dq_max: new_split_merge_amr_dq_max,
        split_merge_amr_r_core_cm: new_split_merge_amr_r_core_cm,
        split_merge_amr_max_iters: new_split_merge_amr_max_iters,
        split_merge_amr_okay_to_split_1: new_split_merge_amr_okay_to_split_1,
        split_merge_amr_okay_to_split_nz: new_split_merge_amr_okay_to_split_nz,
        equal_split_density_amr: new_equal_split_density_amr,
        delta_mdot_atol: new_delta_mdot_atol,
        delta_mdot_rtol: new_delta_mdot_rtol,
        delta_mdot_limit: new_delta_mdot_limit,
        delta_mdot_hard_limit: new_delta_mdot_hard_limit,
        w_div_wcrit_max: new_w_div_wcrit_max,
        w_div_wcrit_max2: new_w_div_wcrit_max2,
        simple_i_rot_flag: new_simple_i_rot_flag,
        am_gradmu_factor: new_am_gradmu_factor,
        d_dsi_factor: new_d_dsi_factor,
        d_sh_factor: new_d_sh_factor,
        d_ssi_factor: new_d_ssi_factor,
        d_es_factor: new_d_es_factor,
        d_gsf_factor: new_d_gsf_factor,
        d_st_factor: new_d_st_factor,
        d_visc_factor: new_d_visc_factor,
        am_nu_factor: new_am_nu_factor,
        am_nu_non_rotation_factor: new_am_nu_non_rotation_factor,
        am_nu_dsi_factor: new_am_nu_dsi_factor,
        am_nu_sh_factor: new_am_nu_sh_factor,
        am_nu_ssi_factor: new_am_nu_ssi_factor,
        am_nu_es_factor: new_am_nu_es_factor,
        am_nu_gsf_factor: new_am_nu_gsf_factor,
        am_nu_st_factor: new_am_nu_st_factor,
        am_nu_visc_factor: new_am_nu_visc_factor,
        am_nu_omega_rot_factor: new_am_nu_omega_rot_factor,
        am_nu_omega_non_rot_factor: new_am_nu_omega_non_rot_factor,
        am_nu_j_rot_factor: new_am_nu_j_rot_factor,
        am_nu_j_non_rot_factor: new_am_nu_j_non_rot_factor,
        smooth_d_dsi: new_smooth_d_dsi,
        smooth_d_sh: new_smooth_d_sh,
        smooth_d_ssi: new_smooth_d_ssi,
        smooth_d_es: new_smooth_d_es,
        smooth_d_gsf: new_smooth_d_gsf,
        smooth_d_st: new_smooth_d_st,
        smooth_nu_st: new_smooth_nu_st,
        d_mix_rotation_max_logt_full_on: new_d_mix_rotation_max_logt_full_on,
        d_mix_rotation_min_logt_full_off: new_d_mix_rotation_min_logt_full_off,
        d_mix_rotation_min_tau_full_on: new_d_mix_rotation_min_tau_full_on,
        d_mix_rotation_min_tau_full_off: new_d_mix_rotation_min_tau_full_off,
        set_uniform_am_nu_non_rot: new_set_uniform_am_nu_non_rot,
        uniform_am_nu_non_rot: new_uniform_am_nu_non_rot,
        set_min_am_nu_non_rot: new_set_min_am_nu_non_rot,
        min_am_nu_non_rot: new_min_am_nu_non_rot,
        min_center_ye_for_min_am_nu_non_rot: new_min_center_ye_for_min_am_nu_non_rot,
        smooth_d_omega: new_smooth_d_omega,
        smooth_am_nu_rot: new_smooth_am_nu_rot,
        d_omega_mixing_rate: new_d_omega_mixing_rate,
        d_omega_mixing_across_convection_boundary: new_d_omega_mixing_across_convection_boundary,
        max_q_for_d_omega_zero_in_convection_region: new_max_q_for_d_omega_zero_in_convection_region,
        nu_omega_mixing_rate: new_nu_omega_mixing_rate,
        nu_omega_mixing_across_convection_boundary: new_nu_omega_mixing_across_convection_boundary,
        max_q_for_nu_omega_zero_in_convection_region: new_max_q_for_nu_omega_zero_in_convection_region,
        st_angsmt: new_st_angsmt,
        st_angsml: new_st_angsml,
        am_sig_term_limit: new_am_sig_term_limit,
        angular_momentum_error_warn: new_angular_momentum_error_warn,
        angular_momentum_error_retry: new_angular_momentum_error_retry,
        recalc_mixing_info_each_substep: new_recalc_mixing_info_each_substep,
        premix_omega: new_premix_omega,
        do_adjust_j_lost: new_do_adjust_j_lost,
        adjust_j_fraction: new_adjust_j_fraction,
        min_q_for_adjust_j_lost: new_min_q_for_adjust_j_lost,
        min_j_div_delta_j: new_min_j_div_delta_j,
        skip_rotation_in_convection_zones: new_skip_rotation_in_convection_zones,
        num_cells_for_smooth_gradl_composition_term: new_num_cells_for_smooth_gradl_composition_term,
        threshold_for_smooth_gradl_composition_term: new_threshold_for_smooth_gradl_composition_term,
        num_cells_for_smooth_brunt_b: new_num_cells_for_smooth_brunt_b,
        threshold_for_smooth_brunt_b: new_threshold_for_smooth_brunt_b,
        min_magnitude_brunt_b: new_min_magnitude_brunt_b,
        brunt_n2_coefficient: new_brunt_n2_coefficient,
        recalc_mix_info_after_evolve: new_recalc_mix_info_after_evolve,
        t_mix_limit: new_t_mix_limit,
        set_min_d_mix_below_tmax: new_set_min_d_mix_below_tmax,
        min_d_mix_below_tmax: new_min_d_mix_below_tmax,
        set_min_d_mix_in_h_he: new_set_min_d_mix_in_h_he,
        min_d_mix_in_h_he: new_min_d_mix_in_h_he,
        d_mix_zero_region_bottom_q: new_d_mix_zero_region_bottom_q,
        d_mix_zero_region_top_q: new_d_mix_zero_region_top_q,
        dq_d_mix_zero_at_h_he_crossover: new_dq_d_mix_zero_at_h_he_crossover,
        dq_d_mix_zero_at_h_c_crossover: new_dq_d_mix_zero_at_h_c_crossover,
        prune_bad_cz_min_hp_height: new_prune_bad_cz_min_hp_height,
        prune_bad_cz_min_log_eps_nuc: new_prune_bad_cz_min_log_eps_nuc,
        sig_min_factor_for_high_tcenter: new_sig_min_factor_for_high_tcenter,
        tcenter_min_for_sig_min_factor_full_on: new_tcenter_min_for_sig_min_factor_full_on,
        tcenter_max_for_sig_min_factor_full_off: new_tcenter_max_for_sig_min_factor_full_off,
        max_delta_m_to_bdy_for_sig_min_factor: new_max_delta_m_to_bdy_for_sig_min_factor,
        delta_m_upper_for_sig_min_factor: new_delta_m_upper_for_sig_min_factor,
        delta_m_lower_for_sig_min_factor: new_delta_m_lower_for_sig_min_factor,
        use_t_tau_gradr_factor: new_use_t_tau_gradr_factor,
        alt_scale_height_flag: new_alt_scale_height_flag,
        mlt_use_rotation_correction: new_mlt_use_rotation_correction,
        remove_small_d_limit: new_remove_small_d_limit,
        mlt_make_surface_no_mixing: new_mlt_make_surface_no_mixing,
        max_logt_for_mlt: new_max_logt_for_mlt,
        no_mlt_below_shock: new_no_mlt_below_shock,
        max_v_for_convection: new_max_v_for_convection,
        max_q_for_convection_with_hydro_on: new_max_q_for_convection_with_hydro_on,
        max_v_div_cs_for_convection: new_max_v_div_cs_for_convection,
        max_abs_du_div_cs_for_convection: new_max_abs_du_div_cs_for_convection,
        mlt_gradt_fraction: new_mlt_gradt_fraction,
        use_superad_reduction: new_use_superad_reduction,
        superad_reduction_gamma_limit: new_superad_reduction_gamma_limit,
        superad_reduction_gamma_limit_scale: new_superad_reduction_gamma_limit_scale,
        superad_reduction_gamma_inv_scale: new_superad_reduction_gamma_inv_scale,
        superad_reduction_diff_grads_limit: new_superad_reduction_diff_grads_limit,
        superad_reduction_limit: new_superad_reduction_limit,
        okay_to_reduce_gradt_excess: new_okay_to_reduce_gradt_excess,
        gradt_excess_f1: new_gradt_excess_f1,
        gradt_excess_f2: new_gradt_excess_f2,
        gradt_excess_age_fraction: new_gradt_excess_age_fraction,
        gradt_excess_max_change: new_gradt_excess_max_change,
        gradt_excess_lambda1: new_gradt_excess_lambda1,
        gradt_excess_beta1: new_gradt_excess_beta1,
        gradt_excess_lambda2: new_gradt_excess_lambda2,
        gradt_excess_beta2: new_gradt_excess_beta2,
        gradt_excess_dlambda: new_gradt_excess_dlambda,
        gradt_excess_dbeta: new_gradt_excess_dbeta,
        gradt_excess_max_center_h1: new_gradt_excess_max_center_h1,
        gradt_excess_min_center_he4: new_gradt_excess_min_center_he4,
        gradt_excess_max_logt: new_gradt_excess_max_logt,
        gradt_excess_min_log_tau_full_on: new_gradt_excess_min_log_tau_full_on,
        gradt_excess_max_log_tau_full_off: new_gradt_excess_max_log_tau_full_off,
        tdc_num_innermost_cells_forced_nonturbulent: new_tdc_num_innermost_cells_forced_nonturbulent,
        tdc_num_outermost_cells_forced_nonturbulent: new_tdc_num_outermost_cells_forced_nonturbulent,
        conv_premix_dump_snapshots: new_conv_premix_dump_snapshots,
        mass_change_full_on_dt: new_mass_change_full_on_dt,
        mass_change_full_off_dt: new_mass_change_full_off_dt,
        max_t_center_for_any_mass_loss: new_max_t_center_for_any_mass_loss,
        max_t_center_for_full_mass_loss: new_max_t_center_for_full_mass_loss,
        wind_h_envelope_limit: new_wind_h_envelope_limit,
        wind_h_he_envelope_limit: new_wind_h_he_envelope_limit,
        wind_he_layer_limit: new_wind_he_layer_limit,
        rlo_scaling_factor: new_rlo_scaling_factor,
        rlo_wind_min_l: new_rlo_wind_min_l,
        rlo_wind_max_teff: new_rlo_wind_max_teff,
        rlo_wind_roche_lobe_radius: new_rlo_wind_roche_lobe_radius,
        rlo_wind_base_mdot: new_rlo_wind_base_mdot,
        rlo_wind_scale_height: new_rlo_wind_scale_height,
        roche_lobe_xfer_full_on: new_roche_lobe_xfer_full_on,
        roche_lobe_xfer_full_off: new_roche_lobe_xfer_full_off,
        num_accretion_species: new_num_accretion_species,
        accretion_h2: new_accretion_h2,
        accretion_he3: new_accretion_he3,
        accretion_zfracs: new_accretion_zfracs,
        accretion_dump_missing_metals_into_heaviest: new_accretion_dump_missing_metals_into_heaviest,
        z_fraction_li: new_z_fraction_li,
        z_fraction_be: new_z_fraction_be,
        z_fraction_b: new_z_fraction_b,
        z_fraction_c: new_z_fraction_c,
        z_fraction_n: new_z_fraction_n,
        z_fraction_o: new_z_fraction_o,
        z_fraction_f: new_z_fraction_f,
        z_fraction_ne: new_z_fraction_ne,
        z_fraction_na: new_z_fraction_na,
        z_fraction_mg: new_z_fraction_mg,
        z_fraction_al: new_z_fraction_al,
        z_fraction_si: new_z_fraction_si,
        z_fraction_p: new_z_fraction_p,
        z_fraction_s: new_z_fraction_s,
        z_fraction_cl: new_z_fraction_cl,
        z_fraction_ar: new_z_fraction_ar,
        z_fraction_k: new_z_fraction_k,
        z_fraction_ca: new_z_fraction_ca,
        z_fraction_sc: new_z_fraction_sc,
        z_fraction_ti: new_z_fraction_ti,
        z_fraction_v: new_z_fraction_v,
        z_fraction_cr: new_z_fraction_cr,
        z_fraction_mn: new_z_fraction_mn,
        z_fraction_fe: new_z_fraction_fe,
        z_fraction_co: new_z_fraction_co,
        z_fraction_ni: new_z_fraction_ni,
        z_fraction_cu: new_z_fraction_cu,
        z_fraction_zn: new_z_fraction_zn,
        smooth_outer_xa_big: new_smooth_outer_xa_big,
        smooth_outer_xa_small: new_smooth_outer_xa_small,
    } = new;
    for (idx, (ov, nv)) in old_overshoot_sets.iter().zip(new_overshoot_sets.iter()).enumerate() {
        let elem_sub = (idx + 1).to_string();
        diff_overshoot_param_set(ov, nv, namelist, Some(&elem_sub), out);
    }
    diff_f64(*old_overshoot_d_min, *new_overshoot_d_min, namelist, "overshoot_d_min", sub, out);
    diff_f64(*old_overshoot_brunt_b_max, *new_overshoot_brunt_b_max, namelist, "overshoot_brunt_b_max", sub, out);
    diff_f64(*old_min_overshoot_q, *new_min_overshoot_q, namelist, "min_overshoot_q", sub, out);
    diff_f64(*old_overshoot_alpha, *new_overshoot_alpha, namelist, "overshoot_alpha", sub, out);
    diff_bool(*old_limit_overshoot_hp_using_size_of_convection_zone, *new_limit_overshoot_hp_using_size_of_convection_zone, namelist, "limit_overshoot_hp_using_size_of_convection_zone", sub, out);
    diff_f64(*old_burn_z_mix_region_logt, *new_burn_z_mix_region_logt, namelist, "burn_z_mix_region_logt", sub, out);
    diff_f64(*old_burn_he_mix_region_logt, *new_burn_he_mix_region_logt, namelist, "burn_he_mix_region_logt", sub, out);
    diff_f64(*old_burn_h_mix_region_logt, *new_burn_h_mix_region_logt, namelist, "burn_h_mix_region_logt", sub, out);
    diff_f64(*old_max_y_for_burn_z_mix_region, *new_max_y_for_burn_z_mix_region, namelist, "max_y_for_burn_z_mix_region", sub, out);
    diff_f64(*old_max_x_for_burn_he_mix_region, *new_max_x_for_burn_he_mix_region, namelist, "max_x_for_burn_he_mix_region", sub, out);
    for (idx, (ov, nv)) in old_predictive_sets.iter().zip(new_predictive_sets.iter()).enumerate() {
        let elem_sub = (idx + 1).to_string();
        diff_predictive_param_set(ov, nv, namelist, Some(&elem_sub), out);
    }
    diff_bool(*old_conv_premix_avoid_increase, *new_conv_premix_avoid_increase, namelist, "conv_premix_avoid_increase", sub, out);
    diff_f64(*old_conv_premix_time_factor, *new_conv_premix_time_factor, namelist, "conv_premix_time_factor", sub, out);
    diff_bool(*old_conv_premix_fix_pgas, *new_conv_premix_fix_pgas, namelist, "conv_premix_fix_pgas", sub, out);
    diff_bool(*old_make_gradr_sticky_in_solver_iters, *new_make_gradr_sticky_in_solver_iters, namelist, "make_gradr_sticky_in_solver_iters", sub, out);
    diff_bool(*old_zero_when_allocate, *new_zero_when_allocate, namelist, "zero_when_allocate", sub, out);
    diff_f64(*old_min_logt_for_make_gradr_sticky_in_solver_iters, *new_min_logt_for_make_gradr_sticky_in_solver_iters, namelist, "min_logt_for_make_gradr_sticky_in_solver_iters", sub, out);
    diff_bool(*old_set_min_d_mix, *new_set_min_d_mix, namelist, "set_min_d_mix", sub, out);
    diff_f64(*old_mass_lower_limit_for_min_d_mix, *new_mass_lower_limit_for_min_d_mix, namelist, "mass_lower_limit_for_min_d_mix", sub, out);
    diff_f64(*old_mass_upper_limit_for_min_d_mix, *new_mass_upper_limit_for_min_d_mix, namelist, "mass_upper_limit_for_min_d_mix", sub, out);
    diff_f64(*old_min_center_ye_for_min_d_mix, *new_min_center_ye_for_min_d_mix, namelist, "min_center_ye_for_min_d_mix", sub, out);
    diff_bool(*old_okay_to_remove_mixing_singleton, *new_okay_to_remove_mixing_singleton, namelist, "okay_to_remove_mixing_singleton", sub, out);
    diff_f64(*old_clip_d_limit, *new_clip_d_limit, namelist, "clip_d_limit", sub, out);
    diff_f64(*old_min_convective_gap, *new_min_convective_gap, namelist, "min_convective_gap", sub, out);
    diff_f64(*old_min_thermohaline_gap, *new_min_thermohaline_gap, namelist, "min_thermohaline_gap", sub, out);
    diff_f64(*old_min_thermohaline_dropout, *new_min_thermohaline_dropout, namelist, "min_thermohaline_dropout", sub, out);
    diff_f64(*old_max_dropout_gradl_sub_grada, *new_max_dropout_gradl_sub_grada, namelist, "max_dropout_gradl_sub_grada", sub, out);
    diff_f64(*old_min_semiconvection_gap, *new_min_semiconvection_gap, namelist, "min_semiconvection_gap", sub, out);
    diff_bool(*old_remove_embedded_semiconvection, *new_remove_embedded_semiconvection, namelist, "remove_embedded_semiconvection", sub, out);
    diff_string(old_hot_wind_scheme, new_hot_wind_scheme, namelist, "hot_wind_scheme", sub, out);
    diff_f64(*old_rgb_to_agb_wind_switch, *new_rgb_to_agb_wind_switch, namelist, "rgb_to_agb_wind_switch", sub, out);
    diff_string(old_dutch_wind_lowt_scheme, new_dutch_wind_lowt_scheme, namelist, "dutch_wind_lowt_scheme", sub, out);
    diff_f64(*old_bjorklund_scaling_factor, *new_bjorklund_scaling_factor, namelist, "bjorklund_scaling_factor", sub, out);
    diff_f64(*old_de_jager_scaling_factor, *new_de_jager_scaling_factor, namelist, "de_jager_scaling_factor", sub, out);
    diff_f64(*old_van_loon_scaling_factor, *new_van_loon_scaling_factor, namelist, "van_loon_scaling_factor", sub, out);
    diff_f64(*old_nieuwenhuijzen_scaling_factor, *new_nieuwenhuijzen_scaling_factor, namelist, "nieuwenhuijzen_scaling_factor", sub, out);
    diff_f64(*old_min_wind, *new_min_wind, namelist, "min_wind", sub, out);
    diff_f64(*old_max_wind, *new_max_wind, namelist, "max_wind", sub, out);
    diff_f64(*old_mdot_omega_power, *new_mdot_omega_power, namelist, "mdot_omega_power", sub, out);
    diff_f64(*old_max_rotational_mdot_boost, *new_max_rotational_mdot_boost, namelist, "max_rotational_mdot_boost", sub, out);
    diff_f64(*old_max_mdot_jump_for_rotation, *new_max_mdot_jump_for_rotation, namelist, "max_mdot_jump_for_rotation", sub, out);
    diff_f64(*old_rotational_mdot_boost_fac, *new_rotational_mdot_boost_fac, namelist, "rotational_mdot_boost_fac", sub, out);
    diff_f64(*old_rotational_mdot_kh_fac, *new_rotational_mdot_kh_fac, namelist, "rotational_mdot_kh_fac", sub, out);
    diff_usize(*old_max_mdot_redo_cnt, *new_max_mdot_redo_cnt, namelist, "max_mdot_redo_cnt", sub, out);
    diff_f64(*old_min_years_dt_for_redo_mdot, *new_min_years_dt_for_redo_mdot, namelist, "min_years_dt_for_redo_mdot", sub, out);
    diff_f64(*old_surf_omega_div_omega_crit_tol, *new_surf_omega_div_omega_crit_tol, namelist, "surf_omega_div_omega_crit_tol", sub, out);
    diff_f64(*old_mdot_revise_factor, *new_mdot_revise_factor, namelist, "mdot_revise_factor", sub, out);
    diff_f64(*old_implicit_mdot_boost, *new_implicit_mdot_boost, namelist, "implicit_mdot_boost", sub, out);
    diff_f64(*old_surf_avg_tau_min, *new_surf_avg_tau_min, namelist, "surf_avg_tau_min", sub, out);
    diff_f64(*old_surf_avg_tau, *new_surf_avg_tau, namelist, "surf_avg_tau", sub, out);
    diff_f64(*old_am_d_mix_factor, *new_am_d_mix_factor, namelist, "am_d_mix_factor", sub, out);
    diff_bool(*old_no_wind_if_no_rotation, *new_no_wind_if_no_rotation, namelist, "no_wind_if_no_rotation", sub, out);
    diff_f64(*old_super_eddington_wind_ledd_factor, *new_super_eddington_wind_ledd_factor, namelist, "super_eddington_wind_ledd_factor", sub, out);
    diff_f64(*old_wind_boost_full_off_l_div_ledd, *new_wind_boost_full_off_l_div_ledd, namelist, "wind_boost_full_off_l_div_ledd", sub, out);
    diff_f64(*old_wind_boost_full_on_l_div_ledd, *new_wind_boost_full_on_l_div_ledd, namelist, "wind_boost_full_on_l_div_ledd", sub, out);
    diff_f64(*old_super_eddington_wind_max_boost, *new_super_eddington_wind_max_boost, namelist, "super_eddington_wind_max_boost", sub, out);
    diff_f64(*old_max_star_mass_for_gain, *new_max_star_mass_for_gain, namelist, "max_star_mass_for_gain", sub, out);
    diff_f64(*old_min_star_mass_for_loss, *new_min_star_mass_for_loss, namelist, "min_star_mass_for_loss", sub, out);
    diff_bool(*old_use_accreted_material_j, *new_use_accreted_material_j, namelist, "use_accreted_material_j", sub, out);
    diff_f64(*old_accreted_material_j, *new_accreted_material_j, namelist, "accreted_material_j", sub, out);
    diff_f64(*old_min_q_for_k_below_const_q, *new_min_q_for_k_below_const_q, namelist, "min_q_for_k_below_const_q", sub, out);
    diff_f64(*old_max_q_for_k_below_const_q, *new_max_q_for_k_below_const_q, namelist, "max_q_for_k_below_const_q", sub, out);
    diff_f64(*old_max_logt_for_k_below_const_q, *new_max_logt_for_k_below_const_q, namelist, "max_logt_for_k_below_const_q", sub, out);
    diff_f64(*old_min_q_for_k_const_mass, *new_min_q_for_k_const_mass, namelist, "min_q_for_k_const_mass", sub, out);
    diff_f64(*old_max_q_for_k_const_mass, *new_max_q_for_k_const_mass, namelist, "max_q_for_k_const_mass", sub, out);
    diff_f64(*old_max_logt_for_k_const_mass, *new_max_logt_for_k_const_mass, namelist, "max_logt_for_k_const_mass", sub, out);
    diff_f64(*old_eps_mdot_factor, *new_eps_mdot_factor, namelist, "eps_mdot_factor", sub, out);
    diff_f64(*old_eps_mdot_leak_frac_factor, *new_eps_mdot_leak_frac_factor, namelist, "eps_mdot_leak_frac_factor", sub, out);
    diff_f64(*old_eps_wd_sedimentation_factor, *new_eps_wd_sedimentation_factor, namelist, "eps_wd_sedimentation_factor", sub, out);
    diff_f64(*old_extra_power_source, *new_extra_power_source, namelist, "extra_power_source", sub, out);
    diff_f64(*old_inject_uniform_extra_heat, *new_inject_uniform_extra_heat, namelist, "inject_uniform_extra_heat", sub, out);
    diff_f64(*old_min_q_for_uniform_extra_heat, *new_min_q_for_uniform_extra_heat, namelist, "min_q_for_uniform_extra_heat", sub, out);
    diff_f64(*old_max_q_for_uniform_extra_heat, *new_max_q_for_uniform_extra_heat, namelist, "max_q_for_uniform_extra_heat", sub, out);
    diff_f64(*old_inject_extra_ergs_sec, *new_inject_extra_ergs_sec, namelist, "inject_extra_ergs_sec", sub, out);
    diff_f64(*old_base_of_inject_extra_ergs_sec, *new_base_of_inject_extra_ergs_sec, namelist, "base_of_inject_extra_ergs_sec", sub, out);
    diff_f64(*old_total_mass_for_inject_extra_ergs_sec, *new_total_mass_for_inject_extra_ergs_sec, namelist, "total_mass_for_inject_extra_ergs_sec", sub, out);
    diff_f64(*old_start_time_for_inject_extra_ergs_sec, *new_start_time_for_inject_extra_ergs_sec, namelist, "start_time_for_inject_extra_ergs_sec", sub, out);
    diff_f64(*old_duration_for_inject_extra_ergs_sec, *new_duration_for_inject_extra_ergs_sec, namelist, "duration_for_inject_extra_ergs_sec", sub, out);
    diff_f64(*old_inject_until_reach_model_with_total_energy, *new_inject_until_reach_model_with_total_energy, namelist, "inject_until_reach_model_with_total_energy", sub, out);
    diff_isize(*old_max_allowed_nz, *new_max_allowed_nz, namelist, "max_allowed_nz", sub, out);
    diff_f64(*old_remesh_max_allowed_logt, *new_remesh_max_allowed_logt, namelist, "remesh_max_allowed_logt", sub, out);
    diff_f64(*old_mesh_pgas_div_p_exponent, *new_mesh_pgas_div_p_exponent, namelist, "mesh_pgas_div_p_exponent", sub, out);
    diff_f64(*old_mesh_delta_coeff_for_hight, *new_mesh_delta_coeff_for_hight, namelist, "mesh_delta_coeff_for_hight", sub, out);
    diff_f64(*old_logt_max_for_standard_mesh_delta_coeff, *new_logt_max_for_standard_mesh_delta_coeff, namelist, "logt_max_for_standard_mesh_delta_coeff", sub, out);
    diff_f64(*old_logt_min_for_hight_mesh_delta_coeff, *new_logt_min_for_hight_mesh_delta_coeff, namelist, "logt_min_for_hight_mesh_delta_coeff", sub, out);
    diff_f64(*old_max_dq, *new_max_dq, namelist, "max_dq", sub, out);
    diff_f64(*old_min_dq, *new_min_dq, namelist, "min_dq", sub, out);
    diff_f64(*old_min_dq_for_split, *new_min_dq_for_split, namelist, "min_dq_for_split", sub, out);
    diff_f64(*old_min_dq_for_xa, *new_min_dq_for_xa, namelist, "min_dq_for_xa", sub, out);
    diff_f64(*old_min_dq_for_xa_convective, *new_min_dq_for_xa_convective, namelist, "min_dq_for_xa_convective", sub, out);
    diff_f64(*old_min_dq_for_logt, *new_min_dq_for_logt, namelist, "min_dq_for_logt", sub, out);
    diff_f64(*old_mesh_min_dlnr, *new_mesh_min_dlnr, namelist, "mesh_min_dlnr", sub, out);
    diff_bool(*old_merge_if_dlnr_too_small, *new_merge_if_dlnr_too_small, namelist, "merge_if_dlnr_too_small", sub, out);
    diff_f64(*old_mesh_min_dr_div_drstar, *new_mesh_min_dr_div_drstar, namelist, "mesh_min_dr_div_drstar", sub, out);
    diff_bool(*old_merge_if_dr_div_drstar_too_small, *new_merge_if_dr_div_drstar_too_small, namelist, "merge_if_dr_div_drstar_too_small", sub, out);
    diff_f64(*old_mesh_min_dr_div_cs, *new_mesh_min_dr_div_cs, namelist, "mesh_min_dr_div_cs", sub, out);
    diff_bool(*old_merge_if_dr_div_cs_too_small, *new_merge_if_dr_div_cs_too_small, namelist, "merge_if_dr_div_cs_too_small", sub, out);
    diff_f64(*old_mesh_max_allowed_ratio, *new_mesh_max_allowed_ratio, namelist, "mesh_max_allowed_ratio", sub, out);
    diff_f64(*old_max_delta_x_for_merge, *new_max_delta_x_for_merge, namelist, "max_delta_x_for_merge", sub, out);
    diff_f64(*old_max_surface_cell_dq, *new_max_surface_cell_dq, namelist, "max_surface_cell_dq", sub, out);
    diff_f64(*old_min_surface_cell_dq, *new_min_surface_cell_dq, namelist, "min_surface_cell_dq", sub, out);
    diff_f64(*old_max_center_cell_dq, *new_max_center_cell_dq, namelist, "max_center_cell_dq", sub, out);
    diff_usize(*old_max_num_subcells, *new_max_num_subcells, namelist, "max_num_subcells", sub, out);
    diff_usize(*old_max_num_merge_cells, *new_max_num_merge_cells, namelist, "max_num_merge_cells", sub, out);
    diff_usize(*old_max_num_merge_surface_cells, *new_max_num_merge_surface_cells, namelist, "max_num_merge_surface_cells", sub, out);
    diff_bool(*old_mesh_adjust_get_t_from_e, *new_mesh_adjust_get_t_from_e, namelist, "mesh_adjust_get_t_from_e", sub, out);
    diff_bool(*old_mesh_ok_to_merge, *new_mesh_ok_to_merge, namelist, "mesh_ok_to_merge", sub, out);
    diff_isize(*old_mesh_max_k_old_for_split, *new_mesh_max_k_old_for_split, namelist, "mesh_max_k_old_for_split", sub, out);
    diff_isize(*old_mesh_min_k_old_for_split, *new_mesh_min_k_old_for_split, namelist, "mesh_min_k_old_for_split", sub, out);
    diff_f64(*old_e_function_weight, *new_e_function_weight, namelist, "e_function_weight", sub, out);
    diff_f64(*old_e_function_param, *new_e_function_param, namelist, "e_function_param", sub, out);
    diff_f64(*old_p_function_weight, *new_p_function_weight, namelist, "p_function_weight", sub, out);
    diff_f64(*old_t_function1_weight, *new_t_function1_weight, namelist, "t_function1_weight", sub, out);
    diff_f64(*old_t_function2_weight, *new_t_function2_weight, namelist, "t_function2_weight", sub, out);
    diff_f64(*old_t_function2_param, *new_t_function2_param, namelist, "t_function2_param", sub, out);
    diff_f64(*old_r_function_weight, *new_r_function_weight, namelist, "r_function_weight", sub, out);
    diff_f64(*old_r_function_param, *new_r_function_param, namelist, "r_function_param", sub, out);
    diff_f64(*old_r_function2_weight, *new_r_function2_weight, namelist, "r_function2_weight", sub, out);
    diff_f64(*old_r_function2_param1, *new_r_function2_param1, namelist, "r_function2_param1", sub, out);
    diff_f64(*old_r_function2_param2, *new_r_function2_param2, namelist, "r_function2_param2", sub, out);
    diff_f64(*old_r_function3_weight, *new_r_function3_weight, namelist, "r_function3_weight", sub, out);
    diff_f64(*old_m_function_weight, *new_m_function_weight, namelist, "m_function_weight", sub, out);
    diff_f64(*old_m_function_param, *new_m_function_param, namelist, "m_function_param", sub, out);
    diff_f64(*old_gradt_function_weight, *new_gradt_function_weight, namelist, "gradt_function_weight", sub, out);
    diff_f64(*old_log_tau_function_weight, *new_log_tau_function_weight, namelist, "log_tau_function_weight", sub, out);
    diff_f64(*old_log_kap_function_weight, *new_log_kap_function_weight, namelist, "log_kap_function_weight", sub, out);
    diff_f64(*old_omega_function_weight, *new_omega_function_weight, namelist, "omega_function_weight", sub, out);
    diff_f64(*old_gam_function_weight, *new_gam_function_weight, namelist, "gam_function_weight", sub, out);
    diff_f64(*old_gam_function_param1, *new_gam_function_param1, namelist, "gam_function_param1", sub, out);
    diff_f64(*old_gam_function_param2, *new_gam_function_param2, namelist, "gam_function_param2", sub, out);
    diff_slice_string(old_xa_function_species.as_slice(), new_xa_function_species.as_slice(), namelist, "xa_function_species", out);
    diff_slice_f64(old_xa_function_weight.as_slice(), new_xa_function_weight.as_slice(), namelist, "xa_function_weight", out);
    diff_slice_f64(old_xa_function_param.as_slice(), new_xa_function_param.as_slice(), namelist, "xa_function_param", out);
    diff_slice_f64(old_xa_mesh_delta_coeff.as_slice(), new_xa_mesh_delta_coeff.as_slice(), namelist, "xa_mesh_delta_coeff", out);
    diff_isize(*old_mesh_delta_coeff_factor_smooth_iters, *new_mesh_delta_coeff_factor_smooth_iters, namelist, "mesh_delta_coeff_factor_smooth_iters", sub, out);
    diff_slice_string(old_mesh_logx_species.as_slice(), new_mesh_logx_species.as_slice(), namelist, "mesh_logx_species", out);
    diff_slice_f64(old_mesh_logx_min_for_extra.as_slice(), new_mesh_logx_min_for_extra.as_slice(), namelist, "mesh_logx_min_for_extra", out);
    diff_slice_f64(old_mesh_dlogx_dlogp_extra.as_slice(), new_mesh_dlogx_dlogp_extra.as_slice(), namelist, "mesh_dlogx_dlogp_extra", out);
    diff_slice_f64(old_mesh_dlogx_dlogp_full_on.as_slice(), new_mesh_dlogx_dlogp_full_on.as_slice(), namelist, "mesh_dlogx_dlogp_full_on", out);
    diff_slice_f64(old_mesh_dlogx_dlogp_full_off.as_slice(), new_mesh_dlogx_dlogp_full_off.as_slice(), namelist, "mesh_dlogx_dlogp_full_off", out);
    diff_f64(*old_mesh_dlog_eps_min_for_extra, *new_mesh_dlog_eps_min_for_extra, namelist, "mesh_dlog_eps_min_for_extra", sub, out);
    diff_f64(*old_mesh_dlog_eps_dlogp_full_on, *new_mesh_dlog_eps_dlogp_full_on, namelist, "mesh_dlog_eps_dlogp_full_on", sub, out);
    diff_f64(*old_mesh_dlog_eps_dlogp_full_off, *new_mesh_dlog_eps_dlogp_full_off, namelist, "mesh_dlog_eps_dlogp_full_off", sub, out);
    diff_f64(*old_mesh_dlog_pp_dlogp_extra, *new_mesh_dlog_pp_dlogp_extra, namelist, "mesh_dlog_pp_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_cno_dlogp_extra, *new_mesh_dlog_cno_dlogp_extra, namelist, "mesh_dlog_cno_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_3alf_dlogp_extra, *new_mesh_dlog_3alf_dlogp_extra, namelist, "mesh_dlog_3alf_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_c_dlogp_extra, *new_mesh_dlog_burn_c_dlogp_extra, namelist, "mesh_dlog_burn_c_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_n_dlogp_extra, *new_mesh_dlog_burn_n_dlogp_extra, namelist, "mesh_dlog_burn_n_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_o_dlogp_extra, *new_mesh_dlog_burn_o_dlogp_extra, namelist, "mesh_dlog_burn_o_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_ne_dlogp_extra, *new_mesh_dlog_burn_ne_dlogp_extra, namelist, "mesh_dlog_burn_ne_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_na_dlogp_extra, *new_mesh_dlog_burn_na_dlogp_extra, namelist, "mesh_dlog_burn_na_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_mg_dlogp_extra, *new_mesh_dlog_burn_mg_dlogp_extra, namelist, "mesh_dlog_burn_mg_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_cc_dlogp_extra, *new_mesh_dlog_cc_dlogp_extra, namelist, "mesh_dlog_cc_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_co_dlogp_extra, *new_mesh_dlog_co_dlogp_extra, namelist, "mesh_dlog_co_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_oo_dlogp_extra, *new_mesh_dlog_oo_dlogp_extra, namelist, "mesh_dlog_oo_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_si_dlogp_extra, *new_mesh_dlog_burn_si_dlogp_extra, namelist, "mesh_dlog_burn_si_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_s_dlogp_extra, *new_mesh_dlog_burn_s_dlogp_extra, namelist, "mesh_dlog_burn_s_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_ar_dlogp_extra, *new_mesh_dlog_burn_ar_dlogp_extra, namelist, "mesh_dlog_burn_ar_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_ca_dlogp_extra, *new_mesh_dlog_burn_ca_dlogp_extra, namelist, "mesh_dlog_burn_ca_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_ti_dlogp_extra, *new_mesh_dlog_burn_ti_dlogp_extra, namelist, "mesh_dlog_burn_ti_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_cr_dlogp_extra, *new_mesh_dlog_burn_cr_dlogp_extra, namelist, "mesh_dlog_burn_cr_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_burn_fe_dlogp_extra, *new_mesh_dlog_burn_fe_dlogp_extra, namelist, "mesh_dlog_burn_fe_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_pnhe4_dlogp_extra, *new_mesh_dlog_pnhe4_dlogp_extra, namelist, "mesh_dlog_pnhe4_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_other_dlogp_extra, *new_mesh_dlog_other_dlogp_extra, namelist, "mesh_dlog_other_dlogp_extra", sub, out);
    diff_f64(*old_mesh_dlog_photo_dlogp_extra, *new_mesh_dlog_photo_dlogp_extra, namelist, "mesh_dlog_photo_dlogp_extra", sub, out);
    diff_f64(*old_convective_bdy_weight, *new_convective_bdy_weight, namelist, "convective_bdy_weight", sub, out);
    diff_f64(*old_convective_bdy_dq_limit, *new_convective_bdy_dq_limit, namelist, "convective_bdy_dq_limit", sub, out);
    diff_f64(*old_convective_bdy_min_dt_yrs, *new_convective_bdy_min_dt_yrs, namelist, "convective_bdy_min_dt_yrs", sub, out);
    diff_f64(*old_max_rel_delta_ie_for_mesh_total_energy_balance, *new_max_rel_delta_ie_for_mesh_total_energy_balance, namelist, "max_rel_delta_ie_for_mesh_total_energy_balance", sub, out);
    diff_bool(*old_trace_mesh_adjust_error_in_conservation, *new_trace_mesh_adjust_error_in_conservation, namelist, "trace_mesh_adjust_error_in_conservation", sub, out);
    diff_bool(*old_restore_mesh_on_retry, *new_restore_mesh_on_retry, namelist, "restore_mesh_on_retry", sub, out);
    diff_isize(*old_num_steps_to_hold_mesh_after_retry, *new_num_steps_to_hold_mesh_after_retry, namelist, "num_steps_to_hold_mesh_after_retry", sub, out);
    diff_f64(*old_remesh_dt_limit, *new_remesh_dt_limit, namelist, "remesh_dt_limit", sub, out);
    diff_bool(*old_use_other_mesh_functions, *new_use_other_mesh_functions, namelist, "use_other_mesh_functions", sub, out);
    diff_bool(*old_use_other_mesh_delta_coeff_factor, *new_use_other_mesh_delta_coeff_factor, namelist, "use_other_mesh_delta_coeff_factor", sub, out);
    diff_bool(*old_use_hydro_merge_limits_in_mesh_plan, *new_use_hydro_merge_limits_in_mesh_plan, namelist, "use_hydro_merge_limits_in_mesh_plan", sub, out);
    diff_bool(*old_use_split_merge_amr, *new_use_split_merge_amr, namelist, "use_split_merge_amr", sub, out);
    diff_bool(*old_split_merge_amr_logtau_zoning, *new_split_merge_amr_logtau_zoning, namelist, "split_merge_amr_logtau_zoning", sub, out);
    diff_bool(*old_split_merge_amr_log_zoning, *new_split_merge_amr_log_zoning, namelist, "split_merge_amr_log_zoning", sub, out);
    diff_bool(*old_split_merge_amr_hybrid_zoning, *new_split_merge_amr_hybrid_zoning, namelist, "split_merge_amr_hybrid_zoning", sub, out);
    diff_bool(*old_split_merge_amr_flipped_hybrid_zoning, *new_split_merge_amr_flipped_hybrid_zoning, namelist, "split_merge_amr_flipped_hybrid_zoning", sub, out);
    diff_isize(*old_split_merge_amr_nz_baseline, *new_split_merge_amr_nz_baseline, namelist, "split_merge_amr_nz_baseline", sub, out);
    diff_isize(*old_split_merge_amr_nz_r_core, *new_split_merge_amr_nz_r_core, namelist, "split_merge_amr_nz_r_core", sub, out);
    diff_f64(*old_split_merge_amr_nz_r_core_fraction, *new_split_merge_amr_nz_r_core_fraction, namelist, "split_merge_amr_nz_r_core_fraction", sub, out);
    diff_f64(*old_split_merge_amr_mesh_delta_coeff, *new_split_merge_amr_mesh_delta_coeff, namelist, "split_merge_amr_mesh_delta_coeff", sub, out);
    diff_f64(*old_split_merge_amr_maxlong, *new_split_merge_amr_maxlong, namelist, "split_merge_amr_maxlong", sub, out);
    diff_f64(*old_split_merge_amr_maxshort, *new_split_merge_amr_maxshort, namelist, "split_merge_amr_maxshort", sub, out);
    diff_f64(*old_merge_amr_max_abs_du_div_cs, *new_merge_amr_max_abs_du_div_cs, namelist, "merge_amr_max_abs_du_div_cs", sub, out);
    diff_bool(*old_merge_amr_du_div_cs_limit_only_for_compression, *new_merge_amr_du_div_cs_limit_only_for_compression, namelist, "merge_amr_du_div_cs_limit_only_for_compression", sub, out);
    diff_bool(*old_merge_amr_inhibit_at_jumps, *new_merge_amr_inhibit_at_jumps, namelist, "merge_amr_inhibit_at_jumps", sub, out);
    diff_bool(*old_merge_amr_ignore_surface_cells, *new_merge_amr_ignore_surface_cells, namelist, "merge_amr_ignore_surface_cells", sub, out);
    diff_isize(*old_merge_amr_k_for_ignore_surface_cells, *new_merge_amr_k_for_ignore_surface_cells, namelist, "merge_amr_k_for_ignore_surface_cells", sub, out);
    diff_bool(*old_merge_amr_ignore_core_cells, *new_merge_amr_ignore_core_cells, namelist, "merge_amr_ignore_core_cells", sub, out);
    diff_f64(*old_merge_amr_logt_for_ignore_core_cells, *new_merge_amr_logt_for_ignore_core_cells, namelist, "merge_amr_logt_for_ignore_core_cells", sub, out);
    diff_bool(*old_split_amr_ignore_core_cells, *new_split_amr_ignore_core_cells, namelist, "split_amr_ignore_core_cells", sub, out);
    diff_f64(*old_split_amr_logt_for_ignore_core_cells, *new_split_amr_logt_for_ignore_core_cells, namelist, "split_amr_logt_for_ignore_core_cells", sub, out);
    diff_bool(*old_split_merge_amr_avoid_repeated_remesh, *new_split_merge_amr_avoid_repeated_remesh, namelist, "split_merge_amr_avoid_repeated_remesh", sub, out);
    diff_f64(*old_split_merge_amr_dq_min, *new_split_merge_amr_dq_min, namelist, "split_merge_amr_dq_min", sub, out);
    diff_f64(*old_split_merge_amr_dq_max, *new_split_merge_amr_dq_max, namelist, "split_merge_amr_dq_max", sub, out);
    diff_f64(*old_split_merge_amr_r_core_cm, *new_split_merge_amr_r_core_cm, namelist, "split_merge_amr_r_core_cm", sub, out);
    diff_usize(*old_split_merge_amr_max_iters, *new_split_merge_amr_max_iters, namelist, "split_merge_amr_max_iters", sub, out);
    diff_bool(*old_split_merge_amr_okay_to_split_1, *new_split_merge_amr_okay_to_split_1, namelist, "split_merge_amr_okay_to_split_1", sub, out);
    diff_bool(*old_split_merge_amr_okay_to_split_nz, *new_split_merge_amr_okay_to_split_nz, namelist, "split_merge_amr_okay_to_split_nz", sub, out);
    diff_bool(*old_equal_split_density_amr, *new_equal_split_density_amr, namelist, "equal_split_density_amr", sub, out);
    diff_f64(*old_delta_mdot_atol, *new_delta_mdot_atol, namelist, "delta_mdot_atol", sub, out);
    diff_f64(*old_delta_mdot_rtol, *new_delta_mdot_rtol, namelist, "delta_mdot_rtol", sub, out);
    diff_f64(*old_delta_mdot_limit, *new_delta_mdot_limit, namelist, "delta_mdot_limit", sub, out);
    diff_f64(*old_delta_mdot_hard_limit, *new_delta_mdot_hard_limit, namelist, "delta_mdot_hard_limit", sub, out);
    diff_f64(*old_w_div_wcrit_max, *new_w_div_wcrit_max, namelist, "w_div_wcrit_max", sub, out);
    diff_f64(*old_w_div_wcrit_max2, *new_w_div_wcrit_max2, namelist, "w_div_wcrit_max2", sub, out);
    diff_bool(*old_simple_i_rot_flag, *new_simple_i_rot_flag, namelist, "simple_i_rot_flag", sub, out);
    diff_f64(*old_am_gradmu_factor, *new_am_gradmu_factor, namelist, "am_gradmu_factor", sub, out);
    diff_f64(*old_d_dsi_factor, *new_d_dsi_factor, namelist, "d_dsi_factor", sub, out);
    diff_f64(*old_d_sh_factor, *new_d_sh_factor, namelist, "d_sh_factor", sub, out);
    diff_f64(*old_d_ssi_factor, *new_d_ssi_factor, namelist, "d_ssi_factor", sub, out);
    diff_f64(*old_d_es_factor, *new_d_es_factor, namelist, "d_es_factor", sub, out);
    diff_f64(*old_d_gsf_factor, *new_d_gsf_factor, namelist, "d_gsf_factor", sub, out);
    diff_f64(*old_d_st_factor, *new_d_st_factor, namelist, "d_st_factor", sub, out);
    diff_f64(*old_d_visc_factor, *new_d_visc_factor, namelist, "d_visc_factor", sub, out);
    diff_f64(*old_am_nu_factor, *new_am_nu_factor, namelist, "am_nu_factor", sub, out);
    diff_f64(*old_am_nu_non_rotation_factor, *new_am_nu_non_rotation_factor, namelist, "am_nu_non_rotation_factor", sub, out);
    diff_f64(*old_am_nu_dsi_factor, *new_am_nu_dsi_factor, namelist, "am_nu_dsi_factor", sub, out);
    diff_f64(*old_am_nu_sh_factor, *new_am_nu_sh_factor, namelist, "am_nu_sh_factor", sub, out);
    diff_f64(*old_am_nu_ssi_factor, *new_am_nu_ssi_factor, namelist, "am_nu_ssi_factor", sub, out);
    diff_f64(*old_am_nu_es_factor, *new_am_nu_es_factor, namelist, "am_nu_es_factor", sub, out);
    diff_f64(*old_am_nu_gsf_factor, *new_am_nu_gsf_factor, namelist, "am_nu_gsf_factor", sub, out);
    diff_f64(*old_am_nu_st_factor, *new_am_nu_st_factor, namelist, "am_nu_st_factor", sub, out);
    diff_f64(*old_am_nu_visc_factor, *new_am_nu_visc_factor, namelist, "am_nu_visc_factor", sub, out);
    diff_f64(*old_am_nu_omega_rot_factor, *new_am_nu_omega_rot_factor, namelist, "am_nu_omega_rot_factor", sub, out);
    diff_f64(*old_am_nu_omega_non_rot_factor, *new_am_nu_omega_non_rot_factor, namelist, "am_nu_omega_non_rot_factor", sub, out);
    diff_f64(*old_am_nu_j_rot_factor, *new_am_nu_j_rot_factor, namelist, "am_nu_j_rot_factor", sub, out);
    diff_f64(*old_am_nu_j_non_rot_factor, *new_am_nu_j_non_rot_factor, namelist, "am_nu_j_non_rot_factor", sub, out);
    diff_i64(*old_smooth_d_dsi, *new_smooth_d_dsi, namelist, "smooth_d_dsi", sub, out);
    diff_i64(*old_smooth_d_sh, *new_smooth_d_sh, namelist, "smooth_d_sh", sub, out);
    diff_i64(*old_smooth_d_ssi, *new_smooth_d_ssi, namelist, "smooth_d_ssi", sub, out);
    diff_i64(*old_smooth_d_es, *new_smooth_d_es, namelist, "smooth_d_es", sub, out);
    diff_i64(*old_smooth_d_gsf, *new_smooth_d_gsf, namelist, "smooth_d_gsf", sub, out);
    diff_i64(*old_smooth_d_st, *new_smooth_d_st, namelist, "smooth_d_st", sub, out);
    diff_i64(*old_smooth_nu_st, *new_smooth_nu_st, namelist, "smooth_nu_st", sub, out);
    diff_f64(*old_d_mix_rotation_max_logt_full_on, *new_d_mix_rotation_max_logt_full_on, namelist, "d_mix_rotation_max_logt_full_on", sub, out);
    diff_f64(*old_d_mix_rotation_min_logt_full_off, *new_d_mix_rotation_min_logt_full_off, namelist, "d_mix_rotation_min_logt_full_off", sub, out);
    diff_f64(*old_d_mix_rotation_min_tau_full_on, *new_d_mix_rotation_min_tau_full_on, namelist, "d_mix_rotation_min_tau_full_on", sub, out);
    diff_f64(*old_d_mix_rotation_min_tau_full_off, *new_d_mix_rotation_min_tau_full_off, namelist, "d_mix_rotation_min_tau_full_off", sub, out);
    diff_bool(*old_set_uniform_am_nu_non_rot, *new_set_uniform_am_nu_non_rot, namelist, "set_uniform_am_nu_non_rot", sub, out);
    diff_f64(*old_uniform_am_nu_non_rot, *new_uniform_am_nu_non_rot, namelist, "uniform_am_nu_non_rot", sub, out);
    diff_bool(*old_set_min_am_nu_non_rot, *new_set_min_am_nu_non_rot, namelist, "set_min_am_nu_non_rot", sub, out);
    diff_f64(*old_min_am_nu_non_rot, *new_min_am_nu_non_rot, namelist, "min_am_nu_non_rot", sub, out);
    diff_f64(*old_min_center_ye_for_min_am_nu_non_rot, *new_min_center_ye_for_min_am_nu_non_rot, namelist, "min_center_ye_for_min_am_nu_non_rot", sub, out);
    diff_i64(*old_smooth_d_omega, *new_smooth_d_omega, namelist, "smooth_d_omega", sub, out);
    diff_i64(*old_smooth_am_nu_rot, *new_smooth_am_nu_rot, namelist, "smooth_am_nu_rot", sub, out);
    diff_f64(*old_d_omega_mixing_rate, *new_d_omega_mixing_rate, namelist, "d_omega_mixing_rate", sub, out);
    diff_bool(*old_d_omega_mixing_across_convection_boundary, *new_d_omega_mixing_across_convection_boundary, namelist, "d_omega_mixing_across_convection_boundary", sub, out);
    diff_f64(*old_max_q_for_d_omega_zero_in_convection_region, *new_max_q_for_d_omega_zero_in_convection_region, namelist, "max_q_for_d_omega_zero_in_convection_region", sub, out);
    diff_f64(*old_nu_omega_mixing_rate, *new_nu_omega_mixing_rate, namelist, "nu_omega_mixing_rate", sub, out);
    diff_bool(*old_nu_omega_mixing_across_convection_boundary, *new_nu_omega_mixing_across_convection_boundary, namelist, "nu_omega_mixing_across_convection_boundary", sub, out);
    diff_f64(*old_max_q_for_nu_omega_zero_in_convection_region, *new_max_q_for_nu_omega_zero_in_convection_region, namelist, "max_q_for_nu_omega_zero_in_convection_region", sub, out);
    diff_f64(*old_st_angsmt, *new_st_angsmt, namelist, "st_angsmt", sub, out);
    diff_f64(*old_st_angsml, *new_st_angsml, namelist, "st_angsml", sub, out);
    diff_f64(*old_am_sig_term_limit, *new_am_sig_term_limit, namelist, "am_sig_term_limit", sub, out);
    diff_f64(*old_angular_momentum_error_warn, *new_angular_momentum_error_warn, namelist, "angular_momentum_error_warn", sub, out);
    diff_f64(*old_angular_momentum_error_retry, *new_angular_momentum_error_retry, namelist, "angular_momentum_error_retry", sub, out);
    diff_bool(*old_recalc_mixing_info_each_substep, *new_recalc_mixing_info_each_substep, namelist, "recalc_mixing_info_each_substep", sub, out);
    diff_bool(*old_premix_omega, *new_premix_omega, namelist, "premix_omega", sub, out);
    diff_bool(*old_do_adjust_j_lost, *new_do_adjust_j_lost, namelist, "do_adjust_j_lost", sub, out);
    diff_f64(*old_adjust_j_fraction, *new_adjust_j_fraction, namelist, "adjust_j_fraction", sub, out);
    diff_f64(*old_min_q_for_adjust_j_lost, *new_min_q_for_adjust_j_lost, namelist, "min_q_for_adjust_j_lost", sub, out);
    diff_f64(*old_min_j_div_delta_j, *new_min_j_div_delta_j, namelist, "min_j_div_delta_j", sub, out);
    diff_bool(*old_skip_rotation_in_convection_zones, *new_skip_rotation_in_convection_zones, namelist, "skip_rotation_in_convection_zones", sub, out);
    diff_usize(*old_num_cells_for_smooth_gradl_composition_term, *new_num_cells_for_smooth_gradl_composition_term, namelist, "num_cells_for_smooth_gradl_composition_term", sub, out);
    diff_f64(*old_threshold_for_smooth_gradl_composition_term, *new_threshold_for_smooth_gradl_composition_term, namelist, "threshold_for_smooth_gradl_composition_term", sub, out);
    diff_usize(*old_num_cells_for_smooth_brunt_b, *new_num_cells_for_smooth_brunt_b, namelist, "num_cells_for_smooth_brunt_b", sub, out);
    diff_f64(*old_threshold_for_smooth_brunt_b, *new_threshold_for_smooth_brunt_b, namelist, "threshold_for_smooth_brunt_b", sub, out);
    diff_f64(*old_min_magnitude_brunt_b, *new_min_magnitude_brunt_b, namelist, "min_magnitude_brunt_b", sub, out);
    diff_f64(*old_brunt_n2_coefficient, *new_brunt_n2_coefficient, namelist, "brunt_n2_coefficient", sub, out);
    diff_bool(*old_recalc_mix_info_after_evolve, *new_recalc_mix_info_after_evolve, namelist, "recalc_mix_info_after_evolve", sub, out);
    diff_f64(*old_t_mix_limit, *new_t_mix_limit, namelist, "t_mix_limit", sub, out);
    diff_bool(*old_set_min_d_mix_below_tmax, *new_set_min_d_mix_below_tmax, namelist, "set_min_d_mix_below_tmax", sub, out);
    diff_f64(*old_min_d_mix_below_tmax, *new_min_d_mix_below_tmax, namelist, "min_d_mix_below_tmax", sub, out);
    diff_bool(*old_set_min_d_mix_in_h_he, *new_set_min_d_mix_in_h_he, namelist, "set_min_d_mix_in_h_he", sub, out);
    diff_f64(*old_min_d_mix_in_h_he, *new_min_d_mix_in_h_he, namelist, "min_d_mix_in_h_he", sub, out);
    diff_f64(*old_d_mix_zero_region_bottom_q, *new_d_mix_zero_region_bottom_q, namelist, "d_mix_zero_region_bottom_q", sub, out);
    diff_f64(*old_d_mix_zero_region_top_q, *new_d_mix_zero_region_top_q, namelist, "d_mix_zero_region_top_q", sub, out);
    diff_f64(*old_dq_d_mix_zero_at_h_he_crossover, *new_dq_d_mix_zero_at_h_he_crossover, namelist, "dq_d_mix_zero_at_h_he_crossover", sub, out);
    diff_f64(*old_dq_d_mix_zero_at_h_c_crossover, *new_dq_d_mix_zero_at_h_c_crossover, namelist, "dq_d_mix_zero_at_h_c_crossover", sub, out);
    diff_f64(*old_prune_bad_cz_min_hp_height, *new_prune_bad_cz_min_hp_height, namelist, "prune_bad_cz_min_hp_height", sub, out);
    diff_f64(*old_prune_bad_cz_min_log_eps_nuc, *new_prune_bad_cz_min_log_eps_nuc, namelist, "prune_bad_cz_min_log_eps_nuc", sub, out);
    diff_f64(*old_sig_min_factor_for_high_tcenter, *new_sig_min_factor_for_high_tcenter, namelist, "sig_min_factor_for_high_tcenter", sub, out);
    diff_f64(*old_tcenter_min_for_sig_min_factor_full_on, *new_tcenter_min_for_sig_min_factor_full_on, namelist, "tcenter_min_for_sig_min_factor_full_on", sub, out);
    diff_f64(*old_tcenter_max_for_sig_min_factor_full_off, *new_tcenter_max_for_sig_min_factor_full_off, namelist, "tcenter_max_for_sig_min_factor_full_off", sub, out);
    diff_f64(*old_max_delta_m_to_bdy_for_sig_min_factor, *new_max_delta_m_to_bdy_for_sig_min_factor, namelist, "max_delta_m_to_bdy_for_sig_min_factor", sub, out);
    diff_f64(*old_delta_m_upper_for_sig_min_factor, *new_delta_m_upper_for_sig_min_factor, namelist, "delta_m_upper_for_sig_min_factor", sub, out);
    diff_f64(*old_delta_m_lower_for_sig_min_factor, *new_delta_m_lower_for_sig_min_factor, namelist, "delta_m_lower_for_sig_min_factor", sub, out);
    diff_bool(*old_use_t_tau_gradr_factor, *new_use_t_tau_gradr_factor, namelist, "use_t_tau_gradr_factor", sub, out);
    diff_bool(*old_alt_scale_height_flag, *new_alt_scale_height_flag, namelist, "alt_scale_height_flag", sub, out);
    diff_bool(*old_mlt_use_rotation_correction, *new_mlt_use_rotation_correction, namelist, "mlt_use_rotation_correction", sub, out);
    diff_f64(*old_remove_small_d_limit, *new_remove_small_d_limit, namelist, "remove_small_d_limit", sub, out);
    diff_bool(*old_mlt_make_surface_no_mixing, *new_mlt_make_surface_no_mixing, namelist, "mlt_make_surface_no_mixing", sub, out);
    diff_f64(*old_max_logt_for_mlt, *new_max_logt_for_mlt, namelist, "max_logt_for_mlt", sub, out);
    diff_bool(*old_no_mlt_below_shock, *new_no_mlt_below_shock, namelist, "no_mlt_below_shock", sub, out);
    diff_f64(*old_max_v_for_convection, *new_max_v_for_convection, namelist, "max_v_for_convection", sub, out);
    diff_f64(*old_max_q_for_convection_with_hydro_on, *new_max_q_for_convection_with_hydro_on, namelist, "max_q_for_convection_with_hydro_on", sub, out);
    diff_f64(*old_max_v_div_cs_for_convection, *new_max_v_div_cs_for_convection, namelist, "max_v_div_cs_for_convection", sub, out);
    diff_f64(*old_max_abs_du_div_cs_for_convection, *new_max_abs_du_div_cs_for_convection, namelist, "max_abs_du_div_cs_for_convection", sub, out);
    diff_f64(*old_mlt_gradt_fraction, *new_mlt_gradt_fraction, namelist, "mlt_gradt_fraction", sub, out);
    diff_bool(*old_use_superad_reduction, *new_use_superad_reduction, namelist, "use_superad_reduction", sub, out);
    diff_f64(*old_superad_reduction_gamma_limit, *new_superad_reduction_gamma_limit, namelist, "superad_reduction_gamma_limit", sub, out);
    diff_f64(*old_superad_reduction_gamma_limit_scale, *new_superad_reduction_gamma_limit_scale, namelist, "superad_reduction_gamma_limit_scale", sub, out);
    diff_f64(*old_superad_reduction_gamma_inv_scale, *new_superad_reduction_gamma_inv_scale, namelist, "superad_reduction_gamma_inv_scale", sub, out);
    diff_f64(*old_superad_reduction_diff_grads_limit, *new_superad_reduction_diff_grads_limit, namelist, "superad_reduction_diff_grads_limit", sub, out);
    diff_f64(*old_superad_reduction_limit, *new_superad_reduction_limit, namelist, "superad_reduction_limit", sub, out);
    diff_bool(*old_okay_to_reduce_gradt_excess, *new_okay_to_reduce_gradt_excess, namelist, "okay_to_reduce_gradt_excess", sub, out);
    diff_f64(*old_gradt_excess_f1, *new_gradt_excess_f1, namelist, "gradt_excess_f1", sub, out);
    diff_f64(*old_gradt_excess_f2, *new_gradt_excess_f2, namelist, "gradt_excess_f2", sub, out);
    diff_f64(*old_gradt_excess_age_fraction, *new_gradt_excess_age_fraction, namelist, "gradt_excess_age_fraction", sub, out);
    diff_f64(*old_gradt_excess_max_change, *new_gradt_excess_max_change, namelist, "gradt_excess_max_change", sub, out);
    diff_f64(*old_gradt_excess_lambda1, *new_gradt_excess_lambda1, namelist, "gradt_excess_lambda1", sub, out);
    diff_f64(*old_gradt_excess_beta1, *new_gradt_excess_beta1, namelist, "gradt_excess_beta1", sub, out);
    diff_f64(*old_gradt_excess_lambda2, *new_gradt_excess_lambda2, namelist, "gradt_excess_lambda2", sub, out);
    diff_f64(*old_gradt_excess_beta2, *new_gradt_excess_beta2, namelist, "gradt_excess_beta2", sub, out);
    diff_f64(*old_gradt_excess_dlambda, *new_gradt_excess_dlambda, namelist, "gradt_excess_dlambda", sub, out);
    diff_f64(*old_gradt_excess_dbeta, *new_gradt_excess_dbeta, namelist, "gradt_excess_dbeta", sub, out);
    diff_f64(*old_gradt_excess_max_center_h1, *new_gradt_excess_max_center_h1, namelist, "gradt_excess_max_center_h1", sub, out);
    diff_f64(*old_gradt_excess_min_center_he4, *new_gradt_excess_min_center_he4, namelist, "gradt_excess_min_center_he4", sub, out);
    diff_f64(*old_gradt_excess_max_logt, *new_gradt_excess_max_logt, namelist, "gradt_excess_max_logt", sub, out);
    diff_f64(*old_gradt_excess_min_log_tau_full_on, *new_gradt_excess_min_log_tau_full_on, namelist, "gradt_excess_min_log_tau_full_on", sub, out);
    diff_f64(*old_gradt_excess_max_log_tau_full_off, *new_gradt_excess_max_log_tau_full_off, namelist, "gradt_excess_max_log_tau_full_off", sub, out);
    diff_usize(*old_tdc_num_innermost_cells_forced_nonturbulent, *new_tdc_num_innermost_cells_forced_nonturbulent, namelist, "tdc_num_innermost_cells_forced_nonturbulent", sub, out);
    diff_usize(*old_tdc_num_outermost_cells_forced_nonturbulent, *new_tdc_num_outermost_cells_forced_nonturbulent, namelist, "tdc_num_outermost_cells_forced_nonturbulent", sub, out);
    diff_bool(*old_conv_premix_dump_snapshots, *new_conv_premix_dump_snapshots, namelist, "conv_premix_dump_snapshots", sub, out);
    diff_f64(*old_mass_change_full_on_dt, *new_mass_change_full_on_dt, namelist, "mass_change_full_on_dt", sub, out);
    diff_f64(*old_mass_change_full_off_dt, *new_mass_change_full_off_dt, namelist, "mass_change_full_off_dt", sub, out);
    diff_f64(*old_max_t_center_for_any_mass_loss, *new_max_t_center_for_any_mass_loss, namelist, "max_t_center_for_any_mass_loss", sub, out);
    diff_f64(*old_max_t_center_for_full_mass_loss, *new_max_t_center_for_full_mass_loss, namelist, "max_t_center_for_full_mass_loss", sub, out);
    diff_f64(*old_wind_h_envelope_limit, *new_wind_h_envelope_limit, namelist, "wind_h_envelope_limit", sub, out);
    diff_f64(*old_wind_h_he_envelope_limit, *new_wind_h_he_envelope_limit, namelist, "wind_h_he_envelope_limit", sub, out);
    diff_f64(*old_wind_he_layer_limit, *new_wind_he_layer_limit, namelist, "wind_he_layer_limit", sub, out);
    diff_f64(*old_rlo_scaling_factor, *new_rlo_scaling_factor, namelist, "rlo_scaling_factor", sub, out);
    diff_f64(*old_rlo_wind_min_l, *new_rlo_wind_min_l, namelist, "rlo_wind_min_l", sub, out);
    diff_f64(*old_rlo_wind_max_teff, *new_rlo_wind_max_teff, namelist, "rlo_wind_max_teff", sub, out);
    diff_f64(*old_rlo_wind_roche_lobe_radius, *new_rlo_wind_roche_lobe_radius, namelist, "rlo_wind_roche_lobe_radius", sub, out);
    diff_f64(*old_rlo_wind_base_mdot, *new_rlo_wind_base_mdot, namelist, "rlo_wind_base_mdot", sub, out);
    diff_f64(*old_rlo_wind_scale_height, *new_rlo_wind_scale_height, namelist, "rlo_wind_scale_height", sub, out);
    diff_f64(*old_roche_lobe_xfer_full_on, *new_roche_lobe_xfer_full_on, namelist, "roche_lobe_xfer_full_on", sub, out);
    diff_f64(*old_roche_lobe_xfer_full_off, *new_roche_lobe_xfer_full_off, namelist, "roche_lobe_xfer_full_off", sub, out);
    diff_usize(*old_num_accretion_species, *new_num_accretion_species, namelist, "num_accretion_species", sub, out);
    diff_f64(*old_accretion_h2, *new_accretion_h2, namelist, "accretion_h2", sub, out);
    diff_f64(*old_accretion_he3, *new_accretion_he3, namelist, "accretion_he3", sub, out);
    diff_i32(*old_accretion_zfracs, *new_accretion_zfracs, namelist, "accretion_zfracs", sub, out);
    diff_bool(*old_accretion_dump_missing_metals_into_heaviest, *new_accretion_dump_missing_metals_into_heaviest, namelist, "accretion_dump_missing_metals_into_heaviest", sub, out);
    diff_f64(*old_z_fraction_li, *new_z_fraction_li, namelist, "z_fraction_li", sub, out);
    diff_f64(*old_z_fraction_be, *new_z_fraction_be, namelist, "z_fraction_be", sub, out);
    diff_f64(*old_z_fraction_b, *new_z_fraction_b, namelist, "z_fraction_b", sub, out);
    diff_f64(*old_z_fraction_c, *new_z_fraction_c, namelist, "z_fraction_c", sub, out);
    diff_f64(*old_z_fraction_n, *new_z_fraction_n, namelist, "z_fraction_n", sub, out);
    diff_f64(*old_z_fraction_o, *new_z_fraction_o, namelist, "z_fraction_o", sub, out);
    diff_f64(*old_z_fraction_f, *new_z_fraction_f, namelist, "z_fraction_f", sub, out);
    diff_f64(*old_z_fraction_ne, *new_z_fraction_ne, namelist, "z_fraction_ne", sub, out);
    diff_f64(*old_z_fraction_na, *new_z_fraction_na, namelist, "z_fraction_na", sub, out);
    diff_f64(*old_z_fraction_mg, *new_z_fraction_mg, namelist, "z_fraction_mg", sub, out);
    diff_f64(*old_z_fraction_al, *new_z_fraction_al, namelist, "z_fraction_al", sub, out);
    diff_f64(*old_z_fraction_si, *new_z_fraction_si, namelist, "z_fraction_si", sub, out);
    diff_f64(*old_z_fraction_p, *new_z_fraction_p, namelist, "z_fraction_p", sub, out);
    diff_f64(*old_z_fraction_s, *new_z_fraction_s, namelist, "z_fraction_s", sub, out);
    diff_f64(*old_z_fraction_cl, *new_z_fraction_cl, namelist, "z_fraction_cl", sub, out);
    diff_f64(*old_z_fraction_ar, *new_z_fraction_ar, namelist, "z_fraction_ar", sub, out);
    diff_f64(*old_z_fraction_k, *new_z_fraction_k, namelist, "z_fraction_k", sub, out);
    diff_f64(*old_z_fraction_ca, *new_z_fraction_ca, namelist, "z_fraction_ca", sub, out);
    diff_f64(*old_z_fraction_sc, *new_z_fraction_sc, namelist, "z_fraction_sc", sub, out);
    diff_f64(*old_z_fraction_ti, *new_z_fraction_ti, namelist, "z_fraction_ti", sub, out);
    diff_f64(*old_z_fraction_v, *new_z_fraction_v, namelist, "z_fraction_v", sub, out);
    diff_f64(*old_z_fraction_cr, *new_z_fraction_cr, namelist, "z_fraction_cr", sub, out);
    diff_f64(*old_z_fraction_mn, *new_z_fraction_mn, namelist, "z_fraction_mn", sub, out);
    diff_f64(*old_z_fraction_fe, *new_z_fraction_fe, namelist, "z_fraction_fe", sub, out);
    diff_f64(*old_z_fraction_co, *new_z_fraction_co, namelist, "z_fraction_co", sub, out);
    diff_f64(*old_z_fraction_ni, *new_z_fraction_ni, namelist, "z_fraction_ni", sub, out);
    diff_f64(*old_z_fraction_cu, *new_z_fraction_cu, namelist, "z_fraction_cu", sub, out);
    diff_f64(*old_z_fraction_zn, *new_z_fraction_zn, namelist, "z_fraction_zn", sub, out);
    diff_f64(*old_smooth_outer_xa_big, *new_smooth_outer_xa_big, namelist, "smooth_outer_xa_big", sub, out);
    diff_f64(*old_smooth_outer_xa_small, *new_smooth_outer_xa_small, namelist, "smooth_outer_xa_small", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_op_mono_controls(
    old: &OpMonoControls,
    new: &OpMonoControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let OpMonoControls {
        op_mono_data_path: old_op_mono_data_path,
        op_mono_data_cache_filename: old_op_mono_data_cache_filename,
        op_mono_method: old_op_mono_method,
        emesh_data_for_op_mono_path: old_emesh_data_for_op_mono_path,
        high_logt_op_mono_full_off: old_high_logt_op_mono_full_off,
        high_logt_op_mono_full_on: old_high_logt_op_mono_full_on,
        low_logt_op_mono_full_off: old_low_logt_op_mono_full_off,
        low_logt_op_mono_full_on: old_low_logt_op_mono_full_on,
        op_mono_min_x_to_include: old_op_mono_min_x_to_include,
        use_op_mono_alt_get_kap: old_use_op_mono_alt_get_kap,
    } = old;
    let OpMonoControls {
        op_mono_data_path: new_op_mono_data_path,
        op_mono_data_cache_filename: new_op_mono_data_cache_filename,
        op_mono_method: new_op_mono_method,
        emesh_data_for_op_mono_path: new_emesh_data_for_op_mono_path,
        high_logt_op_mono_full_off: new_high_logt_op_mono_full_off,
        high_logt_op_mono_full_on: new_high_logt_op_mono_full_on,
        low_logt_op_mono_full_off: new_low_logt_op_mono_full_off,
        low_logt_op_mono_full_on: new_low_logt_op_mono_full_on,
        op_mono_min_x_to_include: new_op_mono_min_x_to_include,
        use_op_mono_alt_get_kap: new_use_op_mono_alt_get_kap,
    } = new;
    diff_string(old_op_mono_data_path, new_op_mono_data_path, namelist, "op_mono_data_path", sub, out);
    diff_string(old_op_mono_data_cache_filename, new_op_mono_data_cache_filename, namelist, "op_mono_data_cache_filename", sub, out);
    diff_string(old_op_mono_method, new_op_mono_method, namelist, "op_mono_method", sub, out);
    diff_string(old_emesh_data_for_op_mono_path, new_emesh_data_for_op_mono_path, namelist, "emesh_data_for_op_mono_path", sub, out);
    diff_f64(*old_high_logt_op_mono_full_off, *new_high_logt_op_mono_full_off, namelist, "high_logt_op_mono_full_off", sub, out);
    diff_f64(*old_high_logt_op_mono_full_on, *new_high_logt_op_mono_full_on, namelist, "high_logt_op_mono_full_on", sub, out);
    diff_f64(*old_low_logt_op_mono_full_off, *new_low_logt_op_mono_full_off, namelist, "low_logt_op_mono_full_off", sub, out);
    diff_f64(*old_low_logt_op_mono_full_on, *new_low_logt_op_mono_full_on, namelist, "low_logt_op_mono_full_on", sub, out);
    diff_f64(*old_op_mono_min_x_to_include, *new_op_mono_min_x_to_include, namelist, "op_mono_min_x_to_include", sub, out);
    diff_bool(*old_use_op_mono_alt_get_kap, *new_use_op_mono_alt_get_kap, namelist, "use_op_mono_alt_get_kap", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_output_controls(
    old: &OutputControls,
    new: &OutputControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let OutputControls {
        terminal_interval: old_terminal_interval,
        photo_directory: old_photo_directory,
        photo_interval: old_photo_interval,
        photo_digits: old_photo_digits,
        log_directory: old_log_directory,
        do_history_file: old_do_history_file,
        history_interval: old_history_interval,
        star_history_name: old_star_history_name,
        num_trace_history_values: old_num_trace_history_values,
        trace_history_value_name: old_trace_history_value_name,
        write_header_frequency: old_write_header_frequency,
        extra_terminal_output_file: old_extra_terminal_output_file,
        terminal_show_age_units: old_terminal_show_age_units,
        terminal_show_timestep_units: old_terminal_show_timestep_units,
        terminal_show_log_dt: old_terminal_show_log_dt,
        terminal_show_log_age: old_terminal_show_log_age,
        need_to_set_history_names_etc: old_need_to_set_history_names_etc,
        star_history_header_name: old_star_history_header_name,
        write_profiles_flag: old_write_profiles_flag,
        profile_interval: old_profile_interval,
        priority_profile_interval: old_priority_profile_interval,
        profiles_index_name: old_profiles_index_name,
        profile_data_prefix: old_profile_data_prefix,
        profile_data_suffix: old_profile_data_suffix,
        profile_data_header_suffix: old_profile_data_header_suffix,
        write_model_with_profile: old_write_model_with_profile,
        write_controls_info_with_profile: old_write_controls_info_with_profile,
        keep_surface_point_for_pulse_data: old_keep_surface_point_for_pulse_data,
        model_data_prefix: old_model_data_prefix,
        model_data_suffix: old_model_data_suffix,
        controls_data_prefix: old_controls_data_prefix,
        controls_data_suffix: old_controls_data_suffix,
        max_num_profile_zones: old_max_num_profile_zones,
        max_num_profile_models: old_max_num_profile_models,
        profile_model: old_profile_model,
        profile_header_include_sys_details: old_profile_header_include_sys_details,
        mixing_d_limit_for_log: old_mixing_d_limit_for_log,
        burn_min1: old_burn_min1,
        burn_min2: old_burn_min2,
        center_avg_value_dq: old_center_avg_value_dq,
        surface_avg_abundance_dq: old_surface_avg_abundance_dq,
        surf_avg_tau_min: old_surf_avg_tau_min,
        surf_avg_tau: old_surf_avg_tau,
        nu_max_sun: old_nu_max_sun,
        delta_nu_sun: old_delta_nu_sun,
        astero_teff_sun: old_astero_teff_sun,
        get_delta_nu_from_scaled_solar: old_get_delta_nu_from_scaled_solar,
        delta_pg_traditional: old_delta_pg_traditional,
        delta_pg_mode_freq: old_delta_pg_mode_freq,
        max_conv_vel_div_csound_maxq: old_max_conv_vel_div_csound_maxq,
        report_max_infall_inside_fe_core: old_report_max_infall_inside_fe_core,
        gamma1_limit_max_q: old_gamma1_limit_max_q,
        gamma1_limit_max_v_div_vesc: old_gamma1_limit_max_v_div_vesc,
        max_x_for_conv_timescale: old_max_x_for_conv_timescale,
        min_x_for_conv_timescale: old_min_x_for_conv_timescale,
        max_q_for_conv_timescale: old_max_q_for_conv_timescale,
        min_q_for_conv_timescale: old_min_q_for_conv_timescale,
        min_k_for_dt_div_min_dr_div_cs_limit: old_min_k_for_dt_div_min_dr_div_cs_limit,
        min_q_for_dt_div_min_dr_div_cs_limit: old_min_q_for_dt_div_min_dr_div_cs_limit,
        max_q_for_dt_div_min_dr_div_cs_limit: old_max_q_for_dt_div_min_dr_div_cs_limit,
        min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit: old_min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit,
        min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit: old_min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit,
        warn_when_large_rel_run_e_err: old_warn_when_large_rel_run_e_err,
        warn_when_large_virial_thm_rel_err: old_warn_when_large_virial_thm_rel_err,
        report_ierr: old_report_ierr,
        report_dt_hard_limit_retries: old_report_dt_hard_limit_retries,
        report_min_dr_div_cs: old_report_min_dr_div_cs,
        warn_rates_for_high_temp: old_warn_rates_for_high_temp,
        max_safe_logt_for_rates: old_max_safe_logt_for_rates,
    } = old;
    let OutputControls {
        terminal_interval: new_terminal_interval,
        photo_directory: new_photo_directory,
        photo_interval: new_photo_interval,
        photo_digits: new_photo_digits,
        log_directory: new_log_directory,
        do_history_file: new_do_history_file,
        history_interval: new_history_interval,
        star_history_name: new_star_history_name,
        num_trace_history_values: new_num_trace_history_values,
        trace_history_value_name: new_trace_history_value_name,
        write_header_frequency: new_write_header_frequency,
        extra_terminal_output_file: new_extra_terminal_output_file,
        terminal_show_age_units: new_terminal_show_age_units,
        terminal_show_timestep_units: new_terminal_show_timestep_units,
        terminal_show_log_dt: new_terminal_show_log_dt,
        terminal_show_log_age: new_terminal_show_log_age,
        need_to_set_history_names_etc: new_need_to_set_history_names_etc,
        star_history_header_name: new_star_history_header_name,
        write_profiles_flag: new_write_profiles_flag,
        profile_interval: new_profile_interval,
        priority_profile_interval: new_priority_profile_interval,
        profiles_index_name: new_profiles_index_name,
        profile_data_prefix: new_profile_data_prefix,
        profile_data_suffix: new_profile_data_suffix,
        profile_data_header_suffix: new_profile_data_header_suffix,
        write_model_with_profile: new_write_model_with_profile,
        write_controls_info_with_profile: new_write_controls_info_with_profile,
        keep_surface_point_for_pulse_data: new_keep_surface_point_for_pulse_data,
        model_data_prefix: new_model_data_prefix,
        model_data_suffix: new_model_data_suffix,
        controls_data_prefix: new_controls_data_prefix,
        controls_data_suffix: new_controls_data_suffix,
        max_num_profile_zones: new_max_num_profile_zones,
        max_num_profile_models: new_max_num_profile_models,
        profile_model: new_profile_model,
        profile_header_include_sys_details: new_profile_header_include_sys_details,
        mixing_d_limit_for_log: new_mixing_d_limit_for_log,
        burn_min1: new_burn_min1,
        burn_min2: new_burn_min2,
        center_avg_value_dq: new_center_avg_value_dq,
        surface_avg_abundance_dq: new_surface_avg_abundance_dq,
        surf_avg_tau_min: new_surf_avg_tau_min,
        surf_avg_tau: new_surf_avg_tau,
        nu_max_sun: new_nu_max_sun,
        delta_nu_sun: new_delta_nu_sun,
        astero_teff_sun: new_astero_teff_sun,
        get_delta_nu_from_scaled_solar: new_get_delta_nu_from_scaled_solar,
        delta_pg_traditional: new_delta_pg_traditional,
        delta_pg_mode_freq: new_delta_pg_mode_freq,
        max_conv_vel_div_csound_maxq: new_max_conv_vel_div_csound_maxq,
        report_max_infall_inside_fe_core: new_report_max_infall_inside_fe_core,
        gamma1_limit_max_q: new_gamma1_limit_max_q,
        gamma1_limit_max_v_div_vesc: new_gamma1_limit_max_v_div_vesc,
        max_x_for_conv_timescale: new_max_x_for_conv_timescale,
        min_x_for_conv_timescale: new_min_x_for_conv_timescale,
        max_q_for_conv_timescale: new_max_q_for_conv_timescale,
        min_q_for_conv_timescale: new_min_q_for_conv_timescale,
        min_k_for_dt_div_min_dr_div_cs_limit: new_min_k_for_dt_div_min_dr_div_cs_limit,
        min_q_for_dt_div_min_dr_div_cs_limit: new_min_q_for_dt_div_min_dr_div_cs_limit,
        max_q_for_dt_div_min_dr_div_cs_limit: new_max_q_for_dt_div_min_dr_div_cs_limit,
        min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit: new_min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit,
        min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit: new_min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit,
        warn_when_large_rel_run_e_err: new_warn_when_large_rel_run_e_err,
        warn_when_large_virial_thm_rel_err: new_warn_when_large_virial_thm_rel_err,
        report_ierr: new_report_ierr,
        report_dt_hard_limit_retries: new_report_dt_hard_limit_retries,
        report_min_dr_div_cs: new_report_min_dr_div_cs,
        warn_rates_for_high_temp: new_warn_rates_for_high_temp,
        max_safe_logt_for_rates: new_max_safe_logt_for_rates,
    } = new;
    diff_isize(*old_terminal_interval, *new_terminal_interval, namelist, "terminal_interval", sub, out);
    diff_string(old_photo_directory, new_photo_directory, namelist, "photo_directory", sub, out);
    diff_isize(*old_photo_interval, *new_photo_interval, namelist, "photo_interval", sub, out);
    diff_usize(*old_photo_digits, *new_photo_digits, namelist, "photo_digits", sub, out);
    diff_string(old_log_directory, new_log_directory, namelist, "log_directory", sub, out);
    diff_bool(*old_do_history_file, *new_do_history_file, namelist, "do_history_file", sub, out);
    diff_usize(*old_history_interval, *new_history_interval, namelist, "history_interval", sub, out);
    diff_string(old_star_history_name, new_star_history_name, namelist, "star_history_name", sub, out);
    diff_isize(*old_num_trace_history_values, *new_num_trace_history_values, namelist, "num_trace_history_values", sub, out);
    diff_slice_string(old_trace_history_value_name.as_slice(), new_trace_history_value_name.as_slice(), namelist, "trace_history_value_name", out);
    diff_i64(*old_write_header_frequency, *new_write_header_frequency, namelist, "write_header_frequency", sub, out);
    diff_string(old_extra_terminal_output_file, new_extra_terminal_output_file, namelist, "extra_terminal_output_file", sub, out);
    diff_string(old_terminal_show_age_units, new_terminal_show_age_units, namelist, "terminal_show_age_units", sub, out);
    diff_string(old_terminal_show_timestep_units, new_terminal_show_timestep_units, namelist, "terminal_show_timestep_units", sub, out);
    diff_bool(*old_terminal_show_log_dt, *new_terminal_show_log_dt, namelist, "terminal_show_log_dt", sub, out);
    diff_bool(*old_terminal_show_log_age, *new_terminal_show_log_age, namelist, "terminal_show_log_age", sub, out);
    diff_bool(*old_need_to_set_history_names_etc, *new_need_to_set_history_names_etc, namelist, "need_to_set_history_names_etc", sub, out);
    diff_string(old_star_history_header_name, new_star_history_header_name, namelist, "star_history_header_name", sub, out);
    diff_bool(*old_write_profiles_flag, *new_write_profiles_flag, namelist, "write_profiles_flag", sub, out);
    diff_usize(*old_profile_interval, *new_profile_interval, namelist, "profile_interval", sub, out);
    diff_isize(*old_priority_profile_interval, *new_priority_profile_interval, namelist, "priority_profile_interval", sub, out);
    diff_string(old_profiles_index_name, new_profiles_index_name, namelist, "profiles_index_name", sub, out);
    diff_string(old_profile_data_prefix, new_profile_data_prefix, namelist, "profile_data_prefix", sub, out);
    diff_string(old_profile_data_suffix, new_profile_data_suffix, namelist, "profile_data_suffix", sub, out);
    diff_string(old_profile_data_header_suffix, new_profile_data_header_suffix, namelist, "profile_data_header_suffix", sub, out);
    diff_bool(*old_write_model_with_profile, *new_write_model_with_profile, namelist, "write_model_with_profile", sub, out);
    diff_bool(*old_write_controls_info_with_profile, *new_write_controls_info_with_profile, namelist, "write_controls_info_with_profile", sub, out);
    diff_bool(*old_keep_surface_point_for_pulse_data, *new_keep_surface_point_for_pulse_data, namelist, "keep_surface_point_for_pulse_data", sub, out);
    diff_string(old_model_data_prefix, new_model_data_prefix, namelist, "model_data_prefix", sub, out);
    diff_string(old_model_data_suffix, new_model_data_suffix, namelist, "model_data_suffix", sub, out);
    diff_string(old_controls_data_prefix, new_controls_data_prefix, namelist, "controls_data_prefix", sub, out);
    diff_string(old_controls_data_suffix, new_controls_data_suffix, namelist, "controls_data_suffix", sub, out);
    diff_isize(*old_max_num_profile_zones, *new_max_num_profile_zones, namelist, "max_num_profile_zones", sub, out);
    diff_isize(*old_max_num_profile_models, *new_max_num_profile_models, namelist, "max_num_profile_models", sub, out);
    diff_isize(*old_profile_model, *new_profile_model, namelist, "profile_model", sub, out);
    diff_bool(*old_profile_header_include_sys_details, *new_profile_header_include_sys_details, namelist, "profile_header_include_sys_details", sub, out);
    diff_f64(*old_mixing_d_limit_for_log, *new_mixing_d_limit_for_log, namelist, "mixing_d_limit_for_log", sub, out);
    diff_f64(*old_burn_min1, *new_burn_min1, namelist, "burn_min1", sub, out);
    diff_f64(*old_burn_min2, *new_burn_min2, namelist, "burn_min2", sub, out);
    diff_f64(*old_center_avg_value_dq, *new_center_avg_value_dq, namelist, "center_avg_value_dq", sub, out);
    diff_f64(*old_surface_avg_abundance_dq, *new_surface_avg_abundance_dq, namelist, "surface_avg_abundance_dq", sub, out);
    diff_f64(*old_surf_avg_tau_min, *new_surf_avg_tau_min, namelist, "surf_avg_tau_min", sub, out);
    diff_f64(*old_surf_avg_tau, *new_surf_avg_tau, namelist, "surf_avg_tau", sub, out);
    diff_f64(*old_nu_max_sun, *new_nu_max_sun, namelist, "nu_max_sun", sub, out);
    diff_f64(*old_delta_nu_sun, *new_delta_nu_sun, namelist, "delta_nu_sun", sub, out);
    diff_f64(*old_astero_teff_sun, *new_astero_teff_sun, namelist, "astero_teff_sun", sub, out);
    diff_bool(*old_get_delta_nu_from_scaled_solar, *new_get_delta_nu_from_scaled_solar, namelist, "get_delta_nu_from_scaled_solar", sub, out);
    diff_bool(*old_delta_pg_traditional, *new_delta_pg_traditional, namelist, "delta_pg_traditional", sub, out);
    diff_f64(*old_delta_pg_mode_freq, *new_delta_pg_mode_freq, namelist, "delta_pg_mode_freq", sub, out);
    diff_f64(*old_max_conv_vel_div_csound_maxq, *new_max_conv_vel_div_csound_maxq, namelist, "max_conv_vel_div_csound_maxq", sub, out);
    diff_bool(*old_report_max_infall_inside_fe_core, *new_report_max_infall_inside_fe_core, namelist, "report_max_infall_inside_fe_core", sub, out);
    diff_f64(*old_gamma1_limit_max_q, *new_gamma1_limit_max_q, namelist, "gamma1_limit_max_q", sub, out);
    diff_f64(*old_gamma1_limit_max_v_div_vesc, *new_gamma1_limit_max_v_div_vesc, namelist, "gamma1_limit_max_v_div_vesc", sub, out);
    diff_f64(*old_max_x_for_conv_timescale, *new_max_x_for_conv_timescale, namelist, "max_x_for_conv_timescale", sub, out);
    diff_f64(*old_min_x_for_conv_timescale, *new_min_x_for_conv_timescale, namelist, "min_x_for_conv_timescale", sub, out);
    diff_f64(*old_max_q_for_conv_timescale, *new_max_q_for_conv_timescale, namelist, "max_q_for_conv_timescale", sub, out);
    diff_f64(*old_min_q_for_conv_timescale, *new_min_q_for_conv_timescale, namelist, "min_q_for_conv_timescale", sub, out);
    diff_usize(*old_min_k_for_dt_div_min_dr_div_cs_limit, *new_min_k_for_dt_div_min_dr_div_cs_limit, namelist, "min_k_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_min_q_for_dt_div_min_dr_div_cs_limit, *new_min_q_for_dt_div_min_dr_div_cs_limit, namelist, "min_q_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_max_q_for_dt_div_min_dr_div_cs_limit, *new_max_q_for_dt_div_min_dr_div_cs_limit, namelist, "max_q_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit, *new_min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit, namelist, "min_abs_u_div_cs_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit, *new_min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit, namelist, "min_abs_du_div_cs_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_warn_when_large_rel_run_e_err, *new_warn_when_large_rel_run_e_err, namelist, "warn_when_large_rel_run_e_err", sub, out);
    diff_f64(*old_warn_when_large_virial_thm_rel_err, *new_warn_when_large_virial_thm_rel_err, namelist, "warn_when_large_virial_thm_rel_err", sub, out);
    diff_bool(*old_report_ierr, *new_report_ierr, namelist, "report_ierr", sub, out);
    diff_bool(*old_report_dt_hard_limit_retries, *new_report_dt_hard_limit_retries, namelist, "report_dt_hard_limit_retries", sub, out);
    diff_bool(*old_report_min_dr_div_cs, *new_report_min_dr_div_cs, namelist, "report_min_dr_div_cs", sub, out);
    diff_bool(*old_warn_rates_for_high_temp, *new_warn_rates_for_high_temp, namelist, "warn_rates_for_high_temp", sub, out);
    diff_f64(*old_max_safe_logt_for_rates, *new_max_safe_logt_for_rates, namelist, "max_safe_logt_for_rates", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_timestep_stop_controls(
    old: &TimestepStopControls,
    new: &TimestepStopControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let TimestepStopControls {
        he_core_boundary_h1_fraction: old_he_core_boundary_h1_fraction,
        co_core_boundary_he4_fraction: old_co_core_boundary_he4_fraction,
        one_core_boundary_he4_c12_fraction: old_one_core_boundary_he4_c12_fraction,
        fe_core_boundary_si28_fraction: old_fe_core_boundary_si28_fraction,
        neutron_rich_core_boundary_ye_max: old_neutron_rich_core_boundary_ye_max,
        min_boundary_fraction: old_min_boundary_fraction,
        eta_center_limit: old_eta_center_limit,
        fe_core_infall_mass: old_fe_core_infall_mass,
        check_mass_sum_for_infall: old_check_mass_sum_for_infall,
        non_fe_core_infall_limit: old_non_fe_core_infall_limit,
        non_fe_core_infall_mass: old_non_fe_core_infall_mass,
        power_h_burn_upper_limit: old_power_h_burn_upper_limit,
        power_h_burn_lower_limit: old_power_h_burn_lower_limit,
        power_he_burn_lower_limit: old_power_he_burn_lower_limit,
        power_z_burn_upper_limit: old_power_z_burn_upper_limit,
        power_z_burn_lower_limit: old_power_z_burn_lower_limit,
        time_delta_coeff: old_time_delta_coeff,
        max_timestep: old_max_timestep,
        max_timestep_hi_t_limit: old_max_timestep_hi_t_limit,
        hi_t_max_years_for_timestep: old_hi_t_max_years_for_timestep,
        min_timestep_factor: old_min_timestep_factor,
        max_timestep_factor: old_max_timestep_factor,
        max_timestep_factor_at_high_t: old_max_timestep_factor_at_high_t,
        min_logt_for_max_timestep_factor_at_high_t: old_min_logt_for_max_timestep_factor_at_high_t,
        force_timestep: old_force_timestep,
        force_timestep_years: old_force_timestep_years,
        force_timestep_min: old_force_timestep_min,
        force_timestep_min_years: old_force_timestep_min_years,
        force_timestep_min_factor: old_force_timestep_min_factor,
        timestep_factor_for_retries: old_timestep_factor_for_retries,
        retry_hold: old_retry_hold,
        neg_mass_fraction_hold: old_neg_mass_fraction_hold,
        retry_limit: old_retry_limit,
        redo_limit: old_redo_limit,
        timestep_dt_factor: old_timestep_dt_factor,
        use_dt_low_pass_controller: old_use_dt_low_pass_controller,
        min_allowed_varcontrol_target: old_min_allowed_varcontrol_target,
        varcontrol_dt_limit_ratio_hard_max: old_varcontrol_dt_limit_ratio_hard_max,
        never_skip_hard_limits: old_never_skip_hard_limits,
        relax_hard_limits_after_retry: old_relax_hard_limits_after_retry,
        solver_iters_timestep_limit: old_solver_iters_timestep_limit,
        gold_solver_iters_timestep_limit: old_gold_solver_iters_timestep_limit,
        gold2_solver_iters_timestep_limit: old_gold2_solver_iters_timestep_limit,
        burn_steps_limit: old_burn_steps_limit,
        diffusion_steps_limit: old_diffusion_steps_limit,
        diffusion_steps_hard_limit: old_diffusion_steps_hard_limit,
        diffusion_iters_limit: old_diffusion_iters_limit,
        diffusion_iters_hard_limit: old_diffusion_iters_hard_limit,
        dx_mix_dist_limit: old_dx_mix_dist_limit,
        dx_limit_species: old_dx_limit_species,
        dx_limit_min_x: old_dx_limit_min_x,
        dx_limit: old_dx_limit,
        dx_hard_limit: old_dx_hard_limit,
        dx_decreases_only: old_dx_decreases_only,
        dx_div_x_limit_min_x: old_dx_div_x_limit_min_x,
        dx_div_x_limit: old_dx_div_x_limit,
        dx_div_x_hard_limit: old_dx_div_x_hard_limit,
        dx_div_x_at_high_t_limit: old_dx_div_x_at_high_t_limit,
        dx_div_x_at_high_t_hard_limit: old_dx_div_x_at_high_t_hard_limit,
        dx_div_x_at_high_t_limit_lgt_min: old_dx_div_x_at_high_t_limit_lgt_min,
        dx_nuc_drop_min_x_limit: old_dx_nuc_drop_min_x_limit,
        dx_nuc_drop_max_a_limit: old_dx_nuc_drop_max_a_limit,
        dx_nuc_drop_limit_at_high_t: old_dx_nuc_drop_limit_at_high_t,
        dx_nuc_drop_limit: old_dx_nuc_drop_limit,
        dx_nuc_drop_hard_limit: old_dx_nuc_drop_hard_limit,
        dx_nuc_drop_min_yrs_for_dt: old_dx_nuc_drop_min_yrs_for_dt,
        dl_div_l_limit: old_dl_div_l_limit,
        dl_div_l_hard_limit: old_dl_div_l_hard_limit,
        dl_div_l_limit_min_l: old_dl_div_l_limit_min_l,
        delta_lgp_limit: old_delta_lgp_limit,
        delta_lgp_hard_limit: old_delta_lgp_hard_limit,
        delta_lgp_limit_min_lgp: old_delta_lgp_limit_min_lgp,
        delta_lgrho_limit: old_delta_lgrho_limit,
        delta_lgrho_hard_limit: old_delta_lgrho_hard_limit,
        delta_lgrho_limit_min_lgrho: old_delta_lgrho_limit_min_lgrho,
        delta_lgt_limit: old_delta_lgt_limit,
        delta_lgt_hard_limit: old_delta_lgt_hard_limit,
        delta_lgt_limit_min_lgt: old_delta_lgt_limit_min_lgt,
        delta_lge_limit: old_delta_lge_limit,
        delta_lge_hard_limit: old_delta_lge_hard_limit,
        delta_lge_limit_min_lge: old_delta_lge_limit_min_lge,
        delta_lgr_limit: old_delta_lgr_limit,
        delta_lgr_hard_limit: old_delta_lgr_hard_limit,
        delta_lgr_limit_min_lgr: old_delta_lgr_limit_min_lgr,
        delta_lgl_h_limit: old_delta_lgl_h_limit,
        delta_lgl_h_hard_limit: old_delta_lgl_h_hard_limit,
        lgl_h_burn_min: old_lgl_h_burn_min,
        lgl_h_drop_factor: old_lgl_h_drop_factor,
        delta_lgl_he_limit: old_delta_lgl_he_limit,
        delta_lgl_he_hard_limit: old_delta_lgl_he_hard_limit,
        lgl_he_burn_min: old_lgl_he_burn_min,
        lgl_he_drop_factor: old_lgl_he_drop_factor,
        delta_lgl_z_limit: old_delta_lgl_z_limit,
        delta_lgl_z_hard_limit: old_delta_lgl_z_hard_limit,
        lgl_z_burn_min: old_lgl_z_burn_min,
        lgl_z_drop_factor: old_lgl_z_drop_factor,
        delta_lgl_nuc_limit: old_delta_lgl_nuc_limit,
        delta_lgl_nuc_hard_limit: old_delta_lgl_nuc_hard_limit,
        lgl_nuc_burn_min: old_lgl_nuc_burn_min,
        lgl_nuc_drop_factor: old_lgl_nuc_drop_factor,
        delta_lgl_power_photo_limit: old_delta_lgl_power_photo_limit,
        delta_lgl_power_photo_hard_limit: old_delta_lgl_power_photo_hard_limit,
        min_lgt_for_lgl_power_photo_limit: old_min_lgt_for_lgl_power_photo_limit,
        lgl_power_photo_burn_min: old_lgl_power_photo_burn_min,
        lgl_power_photo_drop_factor: old_lgl_power_photo_drop_factor,
        delta_lgteff_limit: old_delta_lgteff_limit,
        delta_lgteff_hard_limit: old_delta_lgteff_hard_limit,
        delta_lgl_limit_l_min: old_delta_lgl_limit_l_min,
        delta_lgl_limit: old_delta_lgl_limit,
        delta_lgl_hard_limit: old_delta_lgl_hard_limit,
        delta_lgt_cntr_limit: old_delta_lgt_cntr_limit,
        delta_lgt_cntr_hard_limit: old_delta_lgt_cntr_hard_limit,
        delta_lgrho_cntr_limit: old_delta_lgrho_cntr_limit,
        delta_lgrho_cntr_hard_limit: old_delta_lgrho_cntr_hard_limit,
        delta_lgp_cntr_limit: old_delta_lgp_cntr_limit,
        delta_lgp_cntr_hard_limit: old_delta_lgp_cntr_hard_limit,
        delta_lgt_max_limit: old_delta_lgt_max_limit,
        delta_lgt_max_hard_limit: old_delta_lgt_max_hard_limit,
        delta_lg_xh_cntr_min: old_delta_lg_xh_cntr_min,
        delta_lg_xh_cntr_max: old_delta_lg_xh_cntr_max,
        delta_lg_xh_cntr_limit: old_delta_lg_xh_cntr_limit,
        delta_lg_xh_cntr_hard_limit: old_delta_lg_xh_cntr_hard_limit,
        delta_lg_xh_drop_only: old_delta_lg_xh_drop_only,
        delta_lg_xhe_cntr_min: old_delta_lg_xhe_cntr_min,
        delta_lg_xhe_cntr_max: old_delta_lg_xhe_cntr_max,
        delta_lg_xhe_cntr_limit: old_delta_lg_xhe_cntr_limit,
        delta_lg_xhe_cntr_hard_limit: old_delta_lg_xhe_cntr_hard_limit,
        delta_lg_xhe_drop_only: old_delta_lg_xhe_drop_only,
        delta_lg_xc_cntr_min: old_delta_lg_xc_cntr_min,
        delta_lg_xc_cntr_max: old_delta_lg_xc_cntr_max,
        delta_lg_xc_cntr_limit: old_delta_lg_xc_cntr_limit,
        delta_lg_xc_cntr_hard_limit: old_delta_lg_xc_cntr_hard_limit,
        delta_lg_xc_drop_only: old_delta_lg_xc_drop_only,
        delta_hr_ds_l: old_delta_hr_ds_l,
        delta_hr_ds_teff: old_delta_hr_ds_teff,
        delta_hr_limit: old_delta_hr_limit,
        delta_hr_hard_limit: old_delta_hr_hard_limit,
        delta_lg_star_mass_limit: old_delta_lg_star_mass_limit,
        delta_lg_star_mass_hard_limit: old_delta_lg_star_mass_hard_limit,
        limit_for_rel_error_in_energy_conservation: old_limit_for_rel_error_in_energy_conservation,
        hard_limit_for_rel_error_in_energy_conservation: old_hard_limit_for_rel_error_in_energy_conservation,
        dt_div_min_dr_div_cs_limit: old_dt_div_min_dr_div_cs_limit,
        dt_div_min_dr_div_cs_hard_limit: old_dt_div_min_dr_div_cs_hard_limit,
        dt_div_dt_cell_collapse_limit: old_dt_div_dt_cell_collapse_limit,
        dt_div_dt_cell_collapse_hard_limit: old_dt_div_dt_cell_collapse_hard_limit,
        check_remnant_only_for_dt_div_min_dr_div_cs_limit: old_check_remnant_only_for_dt_div_min_dr_div_cs_limit,
        delta_ye_hight_limit: old_delta_ye_hight_limit,
        delta_ye_hight_hard_limit: old_delta_ye_hight_hard_limit,
        mint_for_hight_ye_limit: old_mint_for_hight_ye_limit,
        delta_log_eps_nuc_limit: old_delta_log_eps_nuc_limit,
        delta_log_eps_nuc_hard_limit: old_delta_log_eps_nuc_hard_limit,
        delta_lgl_nuc_cat_limit: old_delta_lgl_nuc_cat_limit,
        delta_lgl_nuc_cat_hard_limit: old_delta_lgl_nuc_cat_hard_limit,
        lgl_nuc_cat_burn_min: old_lgl_nuc_cat_burn_min,
        lgl_nuc_mix_dist_limit: old_lgl_nuc_mix_dist_limit,
        lgl_h_burn_relative_limit: old_lgl_h_burn_relative_limit,
        lgl_he_burn_relative_limit: old_lgl_he_burn_relative_limit,
        lgl_z_burn_relative_limit: old_lgl_z_burn_relative_limit,
        delta_lgl_nuc_at_high_t_limit: old_delta_lgl_nuc_at_high_t_limit,
        delta_lgl_nuc_at_high_t_hard_limit: old_delta_lgl_nuc_at_high_t_hard_limit,
        delta_lgl_nuc_at_high_t_limit_lgt_min: old_delta_lgl_nuc_at_high_t_limit_lgt_min,
        max_lgt_for_lgl_nuc_limit: old_max_lgt_for_lgl_nuc_limit,
        delta_lgt_max_limit_lgt_min: old_delta_lgt_max_limit_lgt_min,
        delta_lgt_max_at_high_t_limit: old_delta_lgt_max_at_high_t_limit,
        delta_lgt_max_at_high_t_hard_limit: old_delta_lgt_max_at_high_t_hard_limit,
        delta_lgt_max_at_high_t_limit_lgt_min: old_delta_lgt_max_at_high_t_limit_lgt_min,
        delta_lgt_max_limit_only_after_near_zams: old_delta_lgt_max_limit_only_after_near_zams,
        delta_lgt_cntr_limit_only_after_near_zams: old_delta_lgt_cntr_limit_only_after_near_zams,
        delta_dx_div_x_cntr_min: old_delta_dx_div_x_cntr_min,
        delta_dx_div_x_cntr_max: old_delta_dx_div_x_cntr_max,
        delta_dx_div_x_cntr_limit: old_delta_dx_div_x_cntr_limit,
        delta_dx_div_x_cntr_hard_limit: old_delta_dx_div_x_cntr_hard_limit,
        delta_dx_div_x_drop_only: old_delta_dx_div_x_drop_only,
        delta_lg_xne_cntr_min: old_delta_lg_xne_cntr_min,
        delta_lg_xne_cntr_max: old_delta_lg_xne_cntr_max,
        delta_lg_xne_cntr_limit: old_delta_lg_xne_cntr_limit,
        delta_lg_xne_cntr_hard_limit: old_delta_lg_xne_cntr_hard_limit,
        delta_lg_xne_drop_only: old_delta_lg_xne_drop_only,
        delta_lg_xo_cntr_min: old_delta_lg_xo_cntr_min,
        delta_lg_xo_cntr_max: old_delta_lg_xo_cntr_max,
        delta_lg_xo_cntr_limit: old_delta_lg_xo_cntr_limit,
        delta_lg_xo_cntr_hard_limit: old_delta_lg_xo_cntr_hard_limit,
        delta_lg_xo_drop_only: old_delta_lg_xo_drop_only,
        delta_lg_xsi_cntr_min: old_delta_lg_xsi_cntr_min,
        delta_lg_xsi_cntr_max: old_delta_lg_xsi_cntr_max,
        delta_lg_xsi_cntr_limit: old_delta_lg_xsi_cntr_limit,
        delta_lg_xsi_cntr_hard_limit: old_delta_lg_xsi_cntr_hard_limit,
        delta_lg_xsi_drop_only: old_delta_lg_xsi_drop_only,
        delta_xh_cntr_limit: old_delta_xh_cntr_limit,
        delta_xh_cntr_hard_limit: old_delta_xh_cntr_hard_limit,
        delta_xh_drop_only: old_delta_xh_drop_only,
        delta_xhe_cntr_limit: old_delta_xhe_cntr_limit,
        delta_xhe_cntr_hard_limit: old_delta_xhe_cntr_hard_limit,
        delta_xhe_drop_only: old_delta_xhe_drop_only,
        delta_xc_cntr_limit: old_delta_xc_cntr_limit,
        delta_xc_cntr_hard_limit: old_delta_xc_cntr_hard_limit,
        delta_xc_drop_only: old_delta_xc_drop_only,
        delta_xne_cntr_limit: old_delta_xne_cntr_limit,
        delta_xne_cntr_hard_limit: old_delta_xne_cntr_hard_limit,
        delta_xne_drop_only: old_delta_xne_drop_only,
        delta_xo_cntr_limit: old_delta_xo_cntr_limit,
        delta_xo_cntr_hard_limit: old_delta_xo_cntr_hard_limit,
        delta_xo_drop_only: old_delta_xo_drop_only,
        delta_xsi_cntr_limit: old_delta_xsi_cntr_limit,
        delta_xsi_cntr_hard_limit: old_delta_xsi_cntr_hard_limit,
        delta_xsi_drop_only: old_delta_xsi_drop_only,
        adjust_j_q_limit: old_adjust_j_q_limit,
        adjust_j_q_hard_limit: old_adjust_j_q_hard_limit,
        use_other_timestep_limit: old_use_other_timestep_limit,
        when_to_stop_rtol: old_when_to_stop_rtol,
        when_to_stop_atol: old_when_to_stop_atol,
        max_age_in_days: old_max_age_in_days,
        num_adjusted_dt_steps_before_max_age: old_num_adjusted_dt_steps_before_max_age,
        dt_years_for_steps_before_max_age: old_dt_years_for_steps_before_max_age,
        reduction_factor_for_max_timestep: old_reduction_factor_for_max_timestep,
        max_abs_rel_run_e_err: old_max_abs_rel_run_e_err,
        retry_for_v_above_clight: old_retry_for_v_above_clight,
        omega_div_omega_crit_limit: old_omega_div_omega_crit_limit,
        peak_burn_vconv_div_cs_limit: old_peak_burn_vconv_div_cs_limit,
        max_entropy_upper_limit: old_max_entropy_upper_limit,
        max_entropy_lower_limit: old_max_entropy_lower_limit,
        center_entropy_upper_limit: old_center_entropy_upper_limit,
        center_entropy_lower_limit: old_center_entropy_lower_limit,
        log_max_temp_lower_limit: old_log_max_temp_lower_limit,
        hb_limit: old_hb_limit,
        ejecta_mass_max_limit: old_ejecta_mass_max_limit,
        xmstar_min_limit: old_xmstar_min_limit,
        xmstar_max_limit: old_xmstar_max_limit,
        envelope_fraction_left_limit: old_envelope_fraction_left_limit,
        fe_core_mass_limit: old_fe_core_mass_limit,
        neutron_rich_core_mass_limit: old_neutron_rich_core_mass_limit,
        abs_diff_lg_lh_lg_ls_limit: old_abs_diff_lg_lh_lg_ls_limit,
        delta_nu_lower_limit: old_delta_nu_lower_limit,
        delta_nu_upper_limit: old_delta_nu_upper_limit,
        delta_pg_lower_limit: old_delta_pg_lower_limit,
        delta_pg_upper_limit: old_delta_pg_upper_limit,
        photosphere_m_lower_limit: old_photosphere_m_lower_limit,
        photosphere_m_upper_limit: old_photosphere_m_upper_limit,
        photosphere_r_lower_limit: old_photosphere_r_lower_limit,
        photosphere_r_upper_limit: old_photosphere_r_upper_limit,
        photosphere_m_sub_m_center_limit: old_photosphere_m_sub_m_center_limit,
        log_tsurf_lower_limit: old_log_tsurf_lower_limit,
        log_tsurf_upper_limit: old_log_tsurf_upper_limit,
        log_psurf_lower_limit: old_log_psurf_lower_limit,
        log_dsurf_lower_limit: old_log_dsurf_lower_limit,
        log_dsurf_upper_limit: old_log_dsurf_upper_limit,
        log_rsurf_lower_limit: old_log_rsurf_lower_limit,
        center_ye_lower_limit: old_center_ye_lower_limit,
        non_fe_core_rebound_limit: old_non_fe_core_rebound_limit,
        v_div_csound_surf_limit: old_v_div_csound_surf_limit,
        v_div_csound_max_limit: old_v_div_csound_max_limit,
        gamma1_limit: old_gamma1_limit,
        pgas_div_p_limit: old_pgas_div_p_limit,
        pgas_div_p_limit_max_q: old_pgas_div_p_limit_max_q,
        lnuc_div_l_lower_limit: old_lnuc_div_l_lower_limit,
        lnuc_div_l_upper_limit: old_lnuc_div_l_upper_limit,
        v_surf_div_v_kh_lower_limit: old_v_surf_div_v_kh_lower_limit,
        v_surf_kms_limit: old_v_surf_kms_limit,
        stop_when_reach_this_cumulative_extra_heating: old_stop_when_reach_this_cumulative_extra_heating,
        shock_mass_upper_limit: old_shock_mass_upper_limit,
        xa_surface_lower_limit_species: old_xa_surface_lower_limit_species,
        xa_surface_lower_limit: old_xa_surface_lower_limit,
        xa_surface_upper_limit_species: old_xa_surface_upper_limit_species,
        xa_surface_upper_limit: old_xa_surface_upper_limit,
        xa_average_lower_limit_species: old_xa_average_lower_limit_species,
        xa_average_lower_limit: old_xa_average_lower_limit,
        xa_average_upper_limit_species: old_xa_average_upper_limit_species,
        xa_average_upper_limit: old_xa_average_upper_limit,
        stop_at_phase_prems: old_stop_at_phase_prems,
        stop_at_phase_zams: old_stop_at_phase_zams,
        stop_at_phase_iams: old_stop_at_phase_iams,
        stop_at_phase_tams: old_stop_at_phase_tams,
        stop_at_phase_he_burn: old_stop_at_phase_he_burn,
        stop_at_phase_zacheb: old_stop_at_phase_zacheb,
        stop_at_phase_tacheb: old_stop_at_phase_tacheb,
        stop_at_phase_si_burn: old_stop_at_phase_si_burn,
        stop_at_phase_wdcs: old_stop_at_phase_wdcs,
    } = old;
    let TimestepStopControls {
        he_core_boundary_h1_fraction: new_he_core_boundary_h1_fraction,
        co_core_boundary_he4_fraction: new_co_core_boundary_he4_fraction,
        one_core_boundary_he4_c12_fraction: new_one_core_boundary_he4_c12_fraction,
        fe_core_boundary_si28_fraction: new_fe_core_boundary_si28_fraction,
        neutron_rich_core_boundary_ye_max: new_neutron_rich_core_boundary_ye_max,
        min_boundary_fraction: new_min_boundary_fraction,
        eta_center_limit: new_eta_center_limit,
        fe_core_infall_mass: new_fe_core_infall_mass,
        check_mass_sum_for_infall: new_check_mass_sum_for_infall,
        non_fe_core_infall_limit: new_non_fe_core_infall_limit,
        non_fe_core_infall_mass: new_non_fe_core_infall_mass,
        power_h_burn_upper_limit: new_power_h_burn_upper_limit,
        power_h_burn_lower_limit: new_power_h_burn_lower_limit,
        power_he_burn_lower_limit: new_power_he_burn_lower_limit,
        power_z_burn_upper_limit: new_power_z_burn_upper_limit,
        power_z_burn_lower_limit: new_power_z_burn_lower_limit,
        time_delta_coeff: new_time_delta_coeff,
        max_timestep: new_max_timestep,
        max_timestep_hi_t_limit: new_max_timestep_hi_t_limit,
        hi_t_max_years_for_timestep: new_hi_t_max_years_for_timestep,
        min_timestep_factor: new_min_timestep_factor,
        max_timestep_factor: new_max_timestep_factor,
        max_timestep_factor_at_high_t: new_max_timestep_factor_at_high_t,
        min_logt_for_max_timestep_factor_at_high_t: new_min_logt_for_max_timestep_factor_at_high_t,
        force_timestep: new_force_timestep,
        force_timestep_years: new_force_timestep_years,
        force_timestep_min: new_force_timestep_min,
        force_timestep_min_years: new_force_timestep_min_years,
        force_timestep_min_factor: new_force_timestep_min_factor,
        timestep_factor_for_retries: new_timestep_factor_for_retries,
        retry_hold: new_retry_hold,
        neg_mass_fraction_hold: new_neg_mass_fraction_hold,
        retry_limit: new_retry_limit,
        redo_limit: new_redo_limit,
        timestep_dt_factor: new_timestep_dt_factor,
        use_dt_low_pass_controller: new_use_dt_low_pass_controller,
        min_allowed_varcontrol_target: new_min_allowed_varcontrol_target,
        varcontrol_dt_limit_ratio_hard_max: new_varcontrol_dt_limit_ratio_hard_max,
        never_skip_hard_limits: new_never_skip_hard_limits,
        relax_hard_limits_after_retry: new_relax_hard_limits_after_retry,
        solver_iters_timestep_limit: new_solver_iters_timestep_limit,
        gold_solver_iters_timestep_limit: new_gold_solver_iters_timestep_limit,
        gold2_solver_iters_timestep_limit: new_gold2_solver_iters_timestep_limit,
        burn_steps_limit: new_burn_steps_limit,
        diffusion_steps_limit: new_diffusion_steps_limit,
        diffusion_steps_hard_limit: new_diffusion_steps_hard_limit,
        diffusion_iters_limit: new_diffusion_iters_limit,
        diffusion_iters_hard_limit: new_diffusion_iters_hard_limit,
        dx_mix_dist_limit: new_dx_mix_dist_limit,
        dx_limit_species: new_dx_limit_species,
        dx_limit_min_x: new_dx_limit_min_x,
        dx_limit: new_dx_limit,
        dx_hard_limit: new_dx_hard_limit,
        dx_decreases_only: new_dx_decreases_only,
        dx_div_x_limit_min_x: new_dx_div_x_limit_min_x,
        dx_div_x_limit: new_dx_div_x_limit,
        dx_div_x_hard_limit: new_dx_div_x_hard_limit,
        dx_div_x_at_high_t_limit: new_dx_div_x_at_high_t_limit,
        dx_div_x_at_high_t_hard_limit: new_dx_div_x_at_high_t_hard_limit,
        dx_div_x_at_high_t_limit_lgt_min: new_dx_div_x_at_high_t_limit_lgt_min,
        dx_nuc_drop_min_x_limit: new_dx_nuc_drop_min_x_limit,
        dx_nuc_drop_max_a_limit: new_dx_nuc_drop_max_a_limit,
        dx_nuc_drop_limit_at_high_t: new_dx_nuc_drop_limit_at_high_t,
        dx_nuc_drop_limit: new_dx_nuc_drop_limit,
        dx_nuc_drop_hard_limit: new_dx_nuc_drop_hard_limit,
        dx_nuc_drop_min_yrs_for_dt: new_dx_nuc_drop_min_yrs_for_dt,
        dl_div_l_limit: new_dl_div_l_limit,
        dl_div_l_hard_limit: new_dl_div_l_hard_limit,
        dl_div_l_limit_min_l: new_dl_div_l_limit_min_l,
        delta_lgp_limit: new_delta_lgp_limit,
        delta_lgp_hard_limit: new_delta_lgp_hard_limit,
        delta_lgp_limit_min_lgp: new_delta_lgp_limit_min_lgp,
        delta_lgrho_limit: new_delta_lgrho_limit,
        delta_lgrho_hard_limit: new_delta_lgrho_hard_limit,
        delta_lgrho_limit_min_lgrho: new_delta_lgrho_limit_min_lgrho,
        delta_lgt_limit: new_delta_lgt_limit,
        delta_lgt_hard_limit: new_delta_lgt_hard_limit,
        delta_lgt_limit_min_lgt: new_delta_lgt_limit_min_lgt,
        delta_lge_limit: new_delta_lge_limit,
        delta_lge_hard_limit: new_delta_lge_hard_limit,
        delta_lge_limit_min_lge: new_delta_lge_limit_min_lge,
        delta_lgr_limit: new_delta_lgr_limit,
        delta_lgr_hard_limit: new_delta_lgr_hard_limit,
        delta_lgr_limit_min_lgr: new_delta_lgr_limit_min_lgr,
        delta_lgl_h_limit: new_delta_lgl_h_limit,
        delta_lgl_h_hard_limit: new_delta_lgl_h_hard_limit,
        lgl_h_burn_min: new_lgl_h_burn_min,
        lgl_h_drop_factor: new_lgl_h_drop_factor,
        delta_lgl_he_limit: new_delta_lgl_he_limit,
        delta_lgl_he_hard_limit: new_delta_lgl_he_hard_limit,
        lgl_he_burn_min: new_lgl_he_burn_min,
        lgl_he_drop_factor: new_lgl_he_drop_factor,
        delta_lgl_z_limit: new_delta_lgl_z_limit,
        delta_lgl_z_hard_limit: new_delta_lgl_z_hard_limit,
        lgl_z_burn_min: new_lgl_z_burn_min,
        lgl_z_drop_factor: new_lgl_z_drop_factor,
        delta_lgl_nuc_limit: new_delta_lgl_nuc_limit,
        delta_lgl_nuc_hard_limit: new_delta_lgl_nuc_hard_limit,
        lgl_nuc_burn_min: new_lgl_nuc_burn_min,
        lgl_nuc_drop_factor: new_lgl_nuc_drop_factor,
        delta_lgl_power_photo_limit: new_delta_lgl_power_photo_limit,
        delta_lgl_power_photo_hard_limit: new_delta_lgl_power_photo_hard_limit,
        min_lgt_for_lgl_power_photo_limit: new_min_lgt_for_lgl_power_photo_limit,
        lgl_power_photo_burn_min: new_lgl_power_photo_burn_min,
        lgl_power_photo_drop_factor: new_lgl_power_photo_drop_factor,
        delta_lgteff_limit: new_delta_lgteff_limit,
        delta_lgteff_hard_limit: new_delta_lgteff_hard_limit,
        delta_lgl_limit_l_min: new_delta_lgl_limit_l_min,
        delta_lgl_limit: new_delta_lgl_limit,
        delta_lgl_hard_limit: new_delta_lgl_hard_limit,
        delta_lgt_cntr_limit: new_delta_lgt_cntr_limit,
        delta_lgt_cntr_hard_limit: new_delta_lgt_cntr_hard_limit,
        delta_lgrho_cntr_limit: new_delta_lgrho_cntr_limit,
        delta_lgrho_cntr_hard_limit: new_delta_lgrho_cntr_hard_limit,
        delta_lgp_cntr_limit: new_delta_lgp_cntr_limit,
        delta_lgp_cntr_hard_limit: new_delta_lgp_cntr_hard_limit,
        delta_lgt_max_limit: new_delta_lgt_max_limit,
        delta_lgt_max_hard_limit: new_delta_lgt_max_hard_limit,
        delta_lg_xh_cntr_min: new_delta_lg_xh_cntr_min,
        delta_lg_xh_cntr_max: new_delta_lg_xh_cntr_max,
        delta_lg_xh_cntr_limit: new_delta_lg_xh_cntr_limit,
        delta_lg_xh_cntr_hard_limit: new_delta_lg_xh_cntr_hard_limit,
        delta_lg_xh_drop_only: new_delta_lg_xh_drop_only,
        delta_lg_xhe_cntr_min: new_delta_lg_xhe_cntr_min,
        delta_lg_xhe_cntr_max: new_delta_lg_xhe_cntr_max,
        delta_lg_xhe_cntr_limit: new_delta_lg_xhe_cntr_limit,
        delta_lg_xhe_cntr_hard_limit: new_delta_lg_xhe_cntr_hard_limit,
        delta_lg_xhe_drop_only: new_delta_lg_xhe_drop_only,
        delta_lg_xc_cntr_min: new_delta_lg_xc_cntr_min,
        delta_lg_xc_cntr_max: new_delta_lg_xc_cntr_max,
        delta_lg_xc_cntr_limit: new_delta_lg_xc_cntr_limit,
        delta_lg_xc_cntr_hard_limit: new_delta_lg_xc_cntr_hard_limit,
        delta_lg_xc_drop_only: new_delta_lg_xc_drop_only,
        delta_hr_ds_l: new_delta_hr_ds_l,
        delta_hr_ds_teff: new_delta_hr_ds_teff,
        delta_hr_limit: new_delta_hr_limit,
        delta_hr_hard_limit: new_delta_hr_hard_limit,
        delta_lg_star_mass_limit: new_delta_lg_star_mass_limit,
        delta_lg_star_mass_hard_limit: new_delta_lg_star_mass_hard_limit,
        limit_for_rel_error_in_energy_conservation: new_limit_for_rel_error_in_energy_conservation,
        hard_limit_for_rel_error_in_energy_conservation: new_hard_limit_for_rel_error_in_energy_conservation,
        dt_div_min_dr_div_cs_limit: new_dt_div_min_dr_div_cs_limit,
        dt_div_min_dr_div_cs_hard_limit: new_dt_div_min_dr_div_cs_hard_limit,
        dt_div_dt_cell_collapse_limit: new_dt_div_dt_cell_collapse_limit,
        dt_div_dt_cell_collapse_hard_limit: new_dt_div_dt_cell_collapse_hard_limit,
        check_remnant_only_for_dt_div_min_dr_div_cs_limit: new_check_remnant_only_for_dt_div_min_dr_div_cs_limit,
        delta_ye_hight_limit: new_delta_ye_hight_limit,
        delta_ye_hight_hard_limit: new_delta_ye_hight_hard_limit,
        mint_for_hight_ye_limit: new_mint_for_hight_ye_limit,
        delta_log_eps_nuc_limit: new_delta_log_eps_nuc_limit,
        delta_log_eps_nuc_hard_limit: new_delta_log_eps_nuc_hard_limit,
        delta_lgl_nuc_cat_limit: new_delta_lgl_nuc_cat_limit,
        delta_lgl_nuc_cat_hard_limit: new_delta_lgl_nuc_cat_hard_limit,
        lgl_nuc_cat_burn_min: new_lgl_nuc_cat_burn_min,
        lgl_nuc_mix_dist_limit: new_lgl_nuc_mix_dist_limit,
        lgl_h_burn_relative_limit: new_lgl_h_burn_relative_limit,
        lgl_he_burn_relative_limit: new_lgl_he_burn_relative_limit,
        lgl_z_burn_relative_limit: new_lgl_z_burn_relative_limit,
        delta_lgl_nuc_at_high_t_limit: new_delta_lgl_nuc_at_high_t_limit,
        delta_lgl_nuc_at_high_t_hard_limit: new_delta_lgl_nuc_at_high_t_hard_limit,
        delta_lgl_nuc_at_high_t_limit_lgt_min: new_delta_lgl_nuc_at_high_t_limit_lgt_min,
        max_lgt_for_lgl_nuc_limit: new_max_lgt_for_lgl_nuc_limit,
        delta_lgt_max_limit_lgt_min: new_delta_lgt_max_limit_lgt_min,
        delta_lgt_max_at_high_t_limit: new_delta_lgt_max_at_high_t_limit,
        delta_lgt_max_at_high_t_hard_limit: new_delta_lgt_max_at_high_t_hard_limit,
        delta_lgt_max_at_high_t_limit_lgt_min: new_delta_lgt_max_at_high_t_limit_lgt_min,
        delta_lgt_max_limit_only_after_near_zams: new_delta_lgt_max_limit_only_after_near_zams,
        delta_lgt_cntr_limit_only_after_near_zams: new_delta_lgt_cntr_limit_only_after_near_zams,
        delta_dx_div_x_cntr_min: new_delta_dx_div_x_cntr_min,
        delta_dx_div_x_cntr_max: new_delta_dx_div_x_cntr_max,
        delta_dx_div_x_cntr_limit: new_delta_dx_div_x_cntr_limit,
        delta_dx_div_x_cntr_hard_limit: new_delta_dx_div_x_cntr_hard_limit,
        delta_dx_div_x_drop_only: new_delta_dx_div_x_drop_only,
        delta_lg_xne_cntr_min: new_delta_lg_xne_cntr_min,
        delta_lg_xne_cntr_max: new_delta_lg_xne_cntr_max,
        delta_lg_xne_cntr_limit: new_delta_lg_xne_cntr_limit,
        delta_lg_xne_cntr_hard_limit: new_delta_lg_xne_cntr_hard_limit,
        delta_lg_xne_drop_only: new_delta_lg_xne_drop_only,
        delta_lg_xo_cntr_min: new_delta_lg_xo_cntr_min,
        delta_lg_xo_cntr_max: new_delta_lg_xo_cntr_max,
        delta_lg_xo_cntr_limit: new_delta_lg_xo_cntr_limit,
        delta_lg_xo_cntr_hard_limit: new_delta_lg_xo_cntr_hard_limit,
        delta_lg_xo_drop_only: new_delta_lg_xo_drop_only,
        delta_lg_xsi_cntr_min: new_delta_lg_xsi_cntr_min,
        delta_lg_xsi_cntr_max: new_delta_lg_xsi_cntr_max,
        delta_lg_xsi_cntr_limit: new_delta_lg_xsi_cntr_limit,
        delta_lg_xsi_cntr_hard_limit: new_delta_lg_xsi_cntr_hard_limit,
        delta_lg_xsi_drop_only: new_delta_lg_xsi_drop_only,
        delta_xh_cntr_limit: new_delta_xh_cntr_limit,
        delta_xh_cntr_hard_limit: new_delta_xh_cntr_hard_limit,
        delta_xh_drop_only: new_delta_xh_drop_only,
        delta_xhe_cntr_limit: new_delta_xhe_cntr_limit,
        delta_xhe_cntr_hard_limit: new_delta_xhe_cntr_hard_limit,
        delta_xhe_drop_only: new_delta_xhe_drop_only,
        delta_xc_cntr_limit: new_delta_xc_cntr_limit,
        delta_xc_cntr_hard_limit: new_delta_xc_cntr_hard_limit,
        delta_xc_drop_only: new_delta_xc_drop_only,
        delta_xne_cntr_limit: new_delta_xne_cntr_limit,
        delta_xne_cntr_hard_limit: new_delta_xne_cntr_hard_limit,
        delta_xne_drop_only: new_delta_xne_drop_only,
        delta_xo_cntr_limit: new_delta_xo_cntr_limit,
        delta_xo_cntr_hard_limit: new_delta_xo_cntr_hard_limit,
        delta_xo_drop_only: new_delta_xo_drop_only,
        delta_xsi_cntr_limit: new_delta_xsi_cntr_limit,
        delta_xsi_cntr_hard_limit: new_delta_xsi_cntr_hard_limit,
        delta_xsi_drop_only: new_delta_xsi_drop_only,
        adjust_j_q_limit: new_adjust_j_q_limit,
        adjust_j_q_hard_limit: new_adjust_j_q_hard_limit,
        use_other_timestep_limit: new_use_other_timestep_limit,
        when_to_stop_rtol: new_when_to_stop_rtol,
        when_to_stop_atol: new_when_to_stop_atol,
        max_age_in_days: new_max_age_in_days,
        num_adjusted_dt_steps_before_max_age: new_num_adjusted_dt_steps_before_max_age,
        dt_years_for_steps_before_max_age: new_dt_years_for_steps_before_max_age,
        reduction_factor_for_max_timestep: new_reduction_factor_for_max_timestep,
        max_abs_rel_run_e_err: new_max_abs_rel_run_e_err,
        retry_for_v_above_clight: new_retry_for_v_above_clight,
        omega_div_omega_crit_limit: new_omega_div_omega_crit_limit,
        peak_burn_vconv_div_cs_limit: new_peak_burn_vconv_div_cs_limit,
        max_entropy_upper_limit: new_max_entropy_upper_limit,
        max_entropy_lower_limit: new_max_entropy_lower_limit,
        center_entropy_upper_limit: new_center_entropy_upper_limit,
        center_entropy_lower_limit: new_center_entropy_lower_limit,
        log_max_temp_lower_limit: new_log_max_temp_lower_limit,
        hb_limit: new_hb_limit,
        ejecta_mass_max_limit: new_ejecta_mass_max_limit,
        xmstar_min_limit: new_xmstar_min_limit,
        xmstar_max_limit: new_xmstar_max_limit,
        envelope_fraction_left_limit: new_envelope_fraction_left_limit,
        fe_core_mass_limit: new_fe_core_mass_limit,
        neutron_rich_core_mass_limit: new_neutron_rich_core_mass_limit,
        abs_diff_lg_lh_lg_ls_limit: new_abs_diff_lg_lh_lg_ls_limit,
        delta_nu_lower_limit: new_delta_nu_lower_limit,
        delta_nu_upper_limit: new_delta_nu_upper_limit,
        delta_pg_lower_limit: new_delta_pg_lower_limit,
        delta_pg_upper_limit: new_delta_pg_upper_limit,
        photosphere_m_lower_limit: new_photosphere_m_lower_limit,
        photosphere_m_upper_limit: new_photosphere_m_upper_limit,
        photosphere_r_lower_limit: new_photosphere_r_lower_limit,
        photosphere_r_upper_limit: new_photosphere_r_upper_limit,
        photosphere_m_sub_m_center_limit: new_photosphere_m_sub_m_center_limit,
        log_tsurf_lower_limit: new_log_tsurf_lower_limit,
        log_tsurf_upper_limit: new_log_tsurf_upper_limit,
        log_psurf_lower_limit: new_log_psurf_lower_limit,
        log_dsurf_lower_limit: new_log_dsurf_lower_limit,
        log_dsurf_upper_limit: new_log_dsurf_upper_limit,
        log_rsurf_lower_limit: new_log_rsurf_lower_limit,
        center_ye_lower_limit: new_center_ye_lower_limit,
        non_fe_core_rebound_limit: new_non_fe_core_rebound_limit,
        v_div_csound_surf_limit: new_v_div_csound_surf_limit,
        v_div_csound_max_limit: new_v_div_csound_max_limit,
        gamma1_limit: new_gamma1_limit,
        pgas_div_p_limit: new_pgas_div_p_limit,
        pgas_div_p_limit_max_q: new_pgas_div_p_limit_max_q,
        lnuc_div_l_lower_limit: new_lnuc_div_l_lower_limit,
        lnuc_div_l_upper_limit: new_lnuc_div_l_upper_limit,
        v_surf_div_v_kh_lower_limit: new_v_surf_div_v_kh_lower_limit,
        v_surf_kms_limit: new_v_surf_kms_limit,
        stop_when_reach_this_cumulative_extra_heating: new_stop_when_reach_this_cumulative_extra_heating,
        shock_mass_upper_limit: new_shock_mass_upper_limit,
        xa_surface_lower_limit_species: new_xa_surface_lower_limit_species,
        xa_surface_lower_limit: new_xa_surface_lower_limit,
        xa_surface_upper_limit_species: new_xa_surface_upper_limit_species,
        xa_surface_upper_limit: new_xa_surface_upper_limit,
        xa_average_lower_limit_species: new_xa_average_lower_limit_species,
        xa_average_lower_limit: new_xa_average_lower_limit,
        xa_average_upper_limit_species: new_xa_average_upper_limit_species,
        xa_average_upper_limit: new_xa_average_upper_limit,
        stop_at_phase_prems: new_stop_at_phase_prems,
        stop_at_phase_zams: new_stop_at_phase_zams,
        stop_at_phase_iams: new_stop_at_phase_iams,
        stop_at_phase_tams: new_stop_at_phase_tams,
        stop_at_phase_he_burn: new_stop_at_phase_he_burn,
        stop_at_phase_zacheb: new_stop_at_phase_zacheb,
        stop_at_phase_tacheb: new_stop_at_phase_tacheb,
        stop_at_phase_si_burn: new_stop_at_phase_si_burn,
        stop_at_phase_wdcs: new_stop_at_phase_wdcs,
    } = new;
    diff_f64(*old_he_core_boundary_h1_fraction, *new_he_core_boundary_h1_fraction, namelist, "he_core_boundary_h1_fraction", sub, out);
    diff_f64(*old_co_core_boundary_he4_fraction, *new_co_core_boundary_he4_fraction, namelist, "co_core_boundary_he4_fraction", sub, out);
    diff_f64(*old_one_core_boundary_he4_c12_fraction, *new_one_core_boundary_he4_c12_fraction, namelist, "one_core_boundary_he4_c12_fraction", sub, out);
    diff_f64(*old_fe_core_boundary_si28_fraction, *new_fe_core_boundary_si28_fraction, namelist, "fe_core_boundary_si28_fraction", sub, out);
    diff_f64(*old_neutron_rich_core_boundary_ye_max, *new_neutron_rich_core_boundary_ye_max, namelist, "neutron_rich_core_boundary_ye_max", sub, out);
    diff_f64(*old_min_boundary_fraction, *new_min_boundary_fraction, namelist, "min_boundary_fraction", sub, out);
    diff_opt_f64(*old_eta_center_limit, *new_eta_center_limit, namelist, "eta_center_limit", sub, out);
    diff_f64(*old_fe_core_infall_mass, *new_fe_core_infall_mass, namelist, "fe_core_infall_mass", sub, out);
    diff_bool(*old_check_mass_sum_for_infall, *new_check_mass_sum_for_infall, namelist, "check_mass_sum_for_infall", sub, out);
    diff_opt_f64(*old_non_fe_core_infall_limit, *new_non_fe_core_infall_limit, namelist, "non_fe_core_infall_limit", sub, out);
    diff_f64(*old_non_fe_core_infall_mass, *new_non_fe_core_infall_mass, namelist, "non_fe_core_infall_mass", sub, out);
    diff_opt_f64(*old_power_h_burn_upper_limit, *new_power_h_burn_upper_limit, namelist, "power_h_burn_upper_limit", sub, out);
    diff_opt_f64(*old_power_h_burn_lower_limit, *new_power_h_burn_lower_limit, namelist, "power_h_burn_lower_limit", sub, out);
    diff_opt_f64(*old_power_he_burn_lower_limit, *new_power_he_burn_lower_limit, namelist, "power_he_burn_lower_limit", sub, out);
    diff_opt_f64(*old_power_z_burn_upper_limit, *new_power_z_burn_upper_limit, namelist, "power_z_burn_upper_limit", sub, out);
    diff_opt_f64(*old_power_z_burn_lower_limit, *new_power_z_burn_lower_limit, namelist, "power_z_burn_lower_limit", sub, out);
    diff_f64(*old_time_delta_coeff, *new_time_delta_coeff, namelist, "time_delta_coeff", sub, out);
    diff_f64(*old_max_timestep, *new_max_timestep, namelist, "max_timestep", sub, out);
    diff_f64(*old_max_timestep_hi_t_limit, *new_max_timestep_hi_t_limit, namelist, "max_timestep_hi_t_limit", sub, out);
    diff_f64(*old_hi_t_max_years_for_timestep, *new_hi_t_max_years_for_timestep, namelist, "hi_t_max_years_for_timestep", sub, out);
    diff_f64(*old_min_timestep_factor, *new_min_timestep_factor, namelist, "min_timestep_factor", sub, out);
    diff_f64(*old_max_timestep_factor, *new_max_timestep_factor, namelist, "max_timestep_factor", sub, out);
    diff_f64(*old_max_timestep_factor_at_high_t, *new_max_timestep_factor_at_high_t, namelist, "max_timestep_factor_at_high_t", sub, out);
    diff_f64(*old_min_logt_for_max_timestep_factor_at_high_t, *new_min_logt_for_max_timestep_factor_at_high_t, namelist, "min_logt_for_max_timestep_factor_at_high_t", sub, out);
    diff_f64(*old_force_timestep, *new_force_timestep, namelist, "force_timestep", sub, out);
    diff_f64(*old_force_timestep_years, *new_force_timestep_years, namelist, "force_timestep_years", sub, out);
    diff_f64(*old_force_timestep_min, *new_force_timestep_min, namelist, "force_timestep_min", sub, out);
    diff_f64(*old_force_timestep_min_years, *new_force_timestep_min_years, namelist, "force_timestep_min_years", sub, out);
    diff_f64(*old_force_timestep_min_factor, *new_force_timestep_min_factor, namelist, "force_timestep_min_factor", sub, out);
    diff_f64(*old_timestep_factor_for_retries, *new_timestep_factor_for_retries, namelist, "timestep_factor_for_retries", sub, out);
    diff_usize(*old_retry_hold, *new_retry_hold, namelist, "retry_hold", sub, out);
    diff_usize(*old_neg_mass_fraction_hold, *new_neg_mass_fraction_hold, namelist, "neg_mass_fraction_hold", sub, out);
    diff_usize(*old_retry_limit, *new_retry_limit, namelist, "retry_limit", sub, out);
    diff_usize(*old_redo_limit, *new_redo_limit, namelist, "redo_limit", sub, out);
    diff_f64(*old_timestep_dt_factor, *new_timestep_dt_factor, namelist, "timestep_dt_factor", sub, out);
    diff_bool(*old_use_dt_low_pass_controller, *new_use_dt_low_pass_controller, namelist, "use_dt_low_pass_controller", sub, out);
    diff_f64(*old_min_allowed_varcontrol_target, *new_min_allowed_varcontrol_target, namelist, "min_allowed_varcontrol_target", sub, out);
    diff_f64(*old_varcontrol_dt_limit_ratio_hard_max, *new_varcontrol_dt_limit_ratio_hard_max, namelist, "varcontrol_dt_limit_ratio_hard_max", sub, out);
    diff_bool(*old_never_skip_hard_limits, *new_never_skip_hard_limits, namelist, "never_skip_hard_limits", sub, out);
    diff_bool(*old_relax_hard_limits_after_retry, *new_relax_hard_limits_after_retry, namelist, "relax_hard_limits_after_retry", sub, out);
    diff_isize(*old_solver_iters_timestep_limit, *new_solver_iters_timestep_limit, namelist, "solver_iters_timestep_limit", sub, out);
    diff_isize(*old_gold_solver_iters_timestep_limit, *new_gold_solver_iters_timestep_limit, namelist, "gold_solver_iters_timestep_limit", sub, out);
    diff_isize(*old_gold2_solver_iters_timestep_limit, *new_gold2_solver_iters_timestep_limit, namelist, "gold2_solver_iters_timestep_limit", sub, out);
    diff_isize(*old_burn_steps_limit, *new_burn_steps_limit, namelist, "burn_steps_limit", sub, out);
    diff_isize(*old_diffusion_steps_limit, *new_diffusion_steps_limit, namelist, "diffusion_steps_limit", sub, out);
    diff_isize(*old_diffusion_steps_hard_limit, *new_diffusion_steps_hard_limit, namelist, "diffusion_steps_hard_limit", sub, out);
    diff_isize(*old_diffusion_iters_limit, *new_diffusion_iters_limit, namelist, "diffusion_iters_limit", sub, out);
    diff_isize(*old_diffusion_iters_hard_limit, *new_diffusion_iters_hard_limit, namelist, "diffusion_iters_hard_limit", sub, out);
    diff_f64(*old_dx_mix_dist_limit, *new_dx_mix_dist_limit, namelist, "dx_mix_dist_limit", sub, out);
    diff_slice_string(old_dx_limit_species.as_slice(), new_dx_limit_species.as_slice(), namelist, "dx_limit_species", out);
    diff_slice_f64(old_dx_limit_min_x.as_slice(), new_dx_limit_min_x.as_slice(), namelist, "dx_limit_min_x", out);
    diff_slice_f64(old_dx_limit.as_slice(), new_dx_limit.as_slice(), namelist, "dx_limit", out);
    diff_slice_f64(old_dx_hard_limit.as_slice(), new_dx_hard_limit.as_slice(), namelist, "dx_hard_limit", out);
    diff_slice_bool(old_dx_decreases_only.as_slice(), new_dx_decreases_only.as_slice(), namelist, "dx_decreases_only", out);
    diff_slice_f64(old_dx_div_x_limit_min_x.as_slice(), new_dx_div_x_limit_min_x.as_slice(), namelist, "dx_div_x_limit_min_x", out);
    diff_slice_f64(old_dx_div_x_limit.as_slice(), new_dx_div_x_limit.as_slice(), namelist, "dx_div_x_limit", out);
    diff_slice_f64(old_dx_div_x_hard_limit.as_slice(), new_dx_div_x_hard_limit.as_slice(), namelist, "dx_div_x_hard_limit", out);
    diff_slice_f64(old_dx_div_x_at_high_t_limit.as_slice(), new_dx_div_x_at_high_t_limit.as_slice(), namelist, "dx_div_x_at_high_t_limit", out);
    diff_slice_f64(old_dx_div_x_at_high_t_hard_limit.as_slice(), new_dx_div_x_at_high_t_hard_limit.as_slice(), namelist, "dx_div_x_at_high_t_hard_limit", out);
    diff_slice_f64(old_dx_div_x_at_high_t_limit_lgt_min.as_slice(), new_dx_div_x_at_high_t_limit_lgt_min.as_slice(), namelist, "dx_div_x_at_high_t_limit_lgt_min", out);
    diff_f64(*old_dx_nuc_drop_min_x_limit, *new_dx_nuc_drop_min_x_limit, namelist, "dx_nuc_drop_min_x_limit", sub, out);
    diff_f64(*old_dx_nuc_drop_max_a_limit, *new_dx_nuc_drop_max_a_limit, namelist, "dx_nuc_drop_max_a_limit", sub, out);
    diff_f64(*old_dx_nuc_drop_limit_at_high_t, *new_dx_nuc_drop_limit_at_high_t, namelist, "dx_nuc_drop_limit_at_high_t", sub, out);
    diff_f64(*old_dx_nuc_drop_limit, *new_dx_nuc_drop_limit, namelist, "dx_nuc_drop_limit", sub, out);
    diff_f64(*old_dx_nuc_drop_hard_limit, *new_dx_nuc_drop_hard_limit, namelist, "dx_nuc_drop_hard_limit", sub, out);
    diff_f64(*old_dx_nuc_drop_min_yrs_for_dt, *new_dx_nuc_drop_min_yrs_for_dt, namelist, "dx_nuc_drop_min_yrs_for_dt", sub, out);
    diff_f64(*old_dl_div_l_limit, *new_dl_div_l_limit, namelist, "dl_div_l_limit", sub, out);
    diff_f64(*old_dl_div_l_hard_limit, *new_dl_div_l_hard_limit, namelist, "dl_div_l_hard_limit", sub, out);
    diff_f64(*old_dl_div_l_limit_min_l, *new_dl_div_l_limit_min_l, namelist, "dl_div_l_limit_min_l", sub, out);
    diff_f64(*old_delta_lgp_limit, *new_delta_lgp_limit, namelist, "delta_lgp_limit", sub, out);
    diff_f64(*old_delta_lgp_hard_limit, *new_delta_lgp_hard_limit, namelist, "delta_lgp_hard_limit", sub, out);
    diff_f64(*old_delta_lgp_limit_min_lgp, *new_delta_lgp_limit_min_lgp, namelist, "delta_lgp_limit_min_lgp", sub, out);
    diff_f64(*old_delta_lgrho_limit, *new_delta_lgrho_limit, namelist, "delta_lgrho_limit", sub, out);
    diff_f64(*old_delta_lgrho_hard_limit, *new_delta_lgrho_hard_limit, namelist, "delta_lgrho_hard_limit", sub, out);
    diff_f64(*old_delta_lgrho_limit_min_lgrho, *new_delta_lgrho_limit_min_lgrho, namelist, "delta_lgrho_limit_min_lgrho", sub, out);
    diff_f64(*old_delta_lgt_limit, *new_delta_lgt_limit, namelist, "delta_lgt_limit", sub, out);
    diff_f64(*old_delta_lgt_hard_limit, *new_delta_lgt_hard_limit, namelist, "delta_lgt_hard_limit", sub, out);
    diff_f64(*old_delta_lgt_limit_min_lgt, *new_delta_lgt_limit_min_lgt, namelist, "delta_lgt_limit_min_lgt", sub, out);
    diff_f64(*old_delta_lge_limit, *new_delta_lge_limit, namelist, "delta_lge_limit", sub, out);
    diff_f64(*old_delta_lge_hard_limit, *new_delta_lge_hard_limit, namelist, "delta_lge_hard_limit", sub, out);
    diff_f64(*old_delta_lge_limit_min_lge, *new_delta_lge_limit_min_lge, namelist, "delta_lge_limit_min_lge", sub, out);
    diff_f64(*old_delta_lgr_limit, *new_delta_lgr_limit, namelist, "delta_lgr_limit", sub, out);
    diff_f64(*old_delta_lgr_hard_limit, *new_delta_lgr_hard_limit, namelist, "delta_lgr_hard_limit", sub, out);
    diff_f64(*old_delta_lgr_limit_min_lgr, *new_delta_lgr_limit_min_lgr, namelist, "delta_lgr_limit_min_lgr", sub, out);
    diff_f64(*old_delta_lgl_h_limit, *new_delta_lgl_h_limit, namelist, "delta_lgl_h_limit", sub, out);
    diff_f64(*old_delta_lgl_h_hard_limit, *new_delta_lgl_h_hard_limit, namelist, "delta_lgl_h_hard_limit", sub, out);
    diff_f64(*old_lgl_h_burn_min, *new_lgl_h_burn_min, namelist, "lgl_h_burn_min", sub, out);
    diff_f64(*old_lgl_h_drop_factor, *new_lgl_h_drop_factor, namelist, "lgl_h_drop_factor", sub, out);
    diff_f64(*old_delta_lgl_he_limit, *new_delta_lgl_he_limit, namelist, "delta_lgl_he_limit", sub, out);
    diff_f64(*old_delta_lgl_he_hard_limit, *new_delta_lgl_he_hard_limit, namelist, "delta_lgl_he_hard_limit", sub, out);
    diff_f64(*old_lgl_he_burn_min, *new_lgl_he_burn_min, namelist, "lgl_he_burn_min", sub, out);
    diff_f64(*old_lgl_he_drop_factor, *new_lgl_he_drop_factor, namelist, "lgl_he_drop_factor", sub, out);
    diff_f64(*old_delta_lgl_z_limit, *new_delta_lgl_z_limit, namelist, "delta_lgl_z_limit", sub, out);
    diff_f64(*old_delta_lgl_z_hard_limit, *new_delta_lgl_z_hard_limit, namelist, "delta_lgl_z_hard_limit", sub, out);
    diff_f64(*old_lgl_z_burn_min, *new_lgl_z_burn_min, namelist, "lgl_z_burn_min", sub, out);
    diff_f64(*old_lgl_z_drop_factor, *new_lgl_z_drop_factor, namelist, "lgl_z_drop_factor", sub, out);
    diff_f64(*old_delta_lgl_nuc_limit, *new_delta_lgl_nuc_limit, namelist, "delta_lgl_nuc_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_hard_limit, *new_delta_lgl_nuc_hard_limit, namelist, "delta_lgl_nuc_hard_limit", sub, out);
    diff_f64(*old_lgl_nuc_burn_min, *new_lgl_nuc_burn_min, namelist, "lgl_nuc_burn_min", sub, out);
    diff_f64(*old_lgl_nuc_drop_factor, *new_lgl_nuc_drop_factor, namelist, "lgl_nuc_drop_factor", sub, out);
    diff_f64(*old_delta_lgl_power_photo_limit, *new_delta_lgl_power_photo_limit, namelist, "delta_lgl_power_photo_limit", sub, out);
    diff_f64(*old_delta_lgl_power_photo_hard_limit, *new_delta_lgl_power_photo_hard_limit, namelist, "delta_lgl_power_photo_hard_limit", sub, out);
    diff_f64(*old_min_lgt_for_lgl_power_photo_limit, *new_min_lgt_for_lgl_power_photo_limit, namelist, "min_lgt_for_lgl_power_photo_limit", sub, out);
    diff_f64(*old_lgl_power_photo_burn_min, *new_lgl_power_photo_burn_min, namelist, "lgl_power_photo_burn_min", sub, out);
    diff_f64(*old_lgl_power_photo_drop_factor, *new_lgl_power_photo_drop_factor, namelist, "lgl_power_photo_drop_factor", sub, out);
    diff_f64(*old_delta_lgteff_limit, *new_delta_lgteff_limit, namelist, "delta_lgteff_limit", sub, out);
    diff_f64(*old_delta_lgteff_hard_limit, *new_delta_lgteff_hard_limit, namelist, "delta_lgteff_hard_limit", sub, out);
    diff_f64(*old_delta_lgl_limit_l_min, *new_delta_lgl_limit_l_min, namelist, "delta_lgl_limit_l_min", sub, out);
    diff_f64(*old_delta_lgl_limit, *new_delta_lgl_limit, namelist, "delta_lgl_limit", sub, out);
    diff_f64(*old_delta_lgl_hard_limit, *new_delta_lgl_hard_limit, namelist, "delta_lgl_hard_limit", sub, out);
    diff_f64(*old_delta_lgt_cntr_limit, *new_delta_lgt_cntr_limit, namelist, "delta_lgt_cntr_limit", sub, out);
    diff_f64(*old_delta_lgt_cntr_hard_limit, *new_delta_lgt_cntr_hard_limit, namelist, "delta_lgt_cntr_hard_limit", sub, out);
    diff_f64(*old_delta_lgrho_cntr_limit, *new_delta_lgrho_cntr_limit, namelist, "delta_lgrho_cntr_limit", sub, out);
    diff_f64(*old_delta_lgrho_cntr_hard_limit, *new_delta_lgrho_cntr_hard_limit, namelist, "delta_lgrho_cntr_hard_limit", sub, out);
    diff_f64(*old_delta_lgp_cntr_limit, *new_delta_lgp_cntr_limit, namelist, "delta_lgp_cntr_limit", sub, out);
    diff_f64(*old_delta_lgp_cntr_hard_limit, *new_delta_lgp_cntr_hard_limit, namelist, "delta_lgp_cntr_hard_limit", sub, out);
    diff_f64(*old_delta_lgt_max_limit, *new_delta_lgt_max_limit, namelist, "delta_lgt_max_limit", sub, out);
    diff_f64(*old_delta_lgt_max_hard_limit, *new_delta_lgt_max_hard_limit, namelist, "delta_lgt_max_hard_limit", sub, out);
    diff_f64(*old_delta_lg_xh_cntr_min, *new_delta_lg_xh_cntr_min, namelist, "delta_lg_xh_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xh_cntr_max, *new_delta_lg_xh_cntr_max, namelist, "delta_lg_xh_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xh_cntr_limit, *new_delta_lg_xh_cntr_limit, namelist, "delta_lg_xh_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xh_cntr_hard_limit, *new_delta_lg_xh_cntr_hard_limit, namelist, "delta_lg_xh_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xh_drop_only, *new_delta_lg_xh_drop_only, namelist, "delta_lg_xh_drop_only", sub, out);
    diff_f64(*old_delta_lg_xhe_cntr_min, *new_delta_lg_xhe_cntr_min, namelist, "delta_lg_xhe_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xhe_cntr_max, *new_delta_lg_xhe_cntr_max, namelist, "delta_lg_xhe_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xhe_cntr_limit, *new_delta_lg_xhe_cntr_limit, namelist, "delta_lg_xhe_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xhe_cntr_hard_limit, *new_delta_lg_xhe_cntr_hard_limit, namelist, "delta_lg_xhe_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xhe_drop_only, *new_delta_lg_xhe_drop_only, namelist, "delta_lg_xhe_drop_only", sub, out);
    diff_f64(*old_delta_lg_xc_cntr_min, *new_delta_lg_xc_cntr_min, namelist, "delta_lg_xc_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xc_cntr_max, *new_delta_lg_xc_cntr_max, namelist, "delta_lg_xc_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xc_cntr_limit, *new_delta_lg_xc_cntr_limit, namelist, "delta_lg_xc_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xc_cntr_hard_limit, *new_delta_lg_xc_cntr_hard_limit, namelist, "delta_lg_xc_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xc_drop_only, *new_delta_lg_xc_drop_only, namelist, "delta_lg_xc_drop_only", sub, out);
    diff_f64(*old_delta_hr_ds_l, *new_delta_hr_ds_l, namelist, "delta_hr_ds_l", sub, out);
    diff_f64(*old_delta_hr_ds_teff, *new_delta_hr_ds_teff, namelist, "delta_hr_ds_teff", sub, out);
    diff_f64(*old_delta_hr_limit, *new_delta_hr_limit, namelist, "delta_hr_limit", sub, out);
    diff_f64(*old_delta_hr_hard_limit, *new_delta_hr_hard_limit, namelist, "delta_hr_hard_limit", sub, out);
    diff_f64(*old_delta_lg_star_mass_limit, *new_delta_lg_star_mass_limit, namelist, "delta_lg_star_mass_limit", sub, out);
    diff_f64(*old_delta_lg_star_mass_hard_limit, *new_delta_lg_star_mass_hard_limit, namelist, "delta_lg_star_mass_hard_limit", sub, out);
    diff_f64(*old_limit_for_rel_error_in_energy_conservation, *new_limit_for_rel_error_in_energy_conservation, namelist, "limit_for_rel_error_in_energy_conservation", sub, out);
    diff_f64(*old_hard_limit_for_rel_error_in_energy_conservation, *new_hard_limit_for_rel_error_in_energy_conservation, namelist, "hard_limit_for_rel_error_in_energy_conservation", sub, out);
    diff_f64(*old_dt_div_min_dr_div_cs_limit, *new_dt_div_min_dr_div_cs_limit, namelist, "dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_dt_div_min_dr_div_cs_hard_limit, *new_dt_div_min_dr_div_cs_hard_limit, namelist, "dt_div_min_dr_div_cs_hard_limit", sub, out);
    diff_f64(*old_dt_div_dt_cell_collapse_limit, *new_dt_div_dt_cell_collapse_limit, namelist, "dt_div_dt_cell_collapse_limit", sub, out);
    diff_f64(*old_dt_div_dt_cell_collapse_hard_limit, *new_dt_div_dt_cell_collapse_hard_limit, namelist, "dt_div_dt_cell_collapse_hard_limit", sub, out);
    diff_bool(*old_check_remnant_only_for_dt_div_min_dr_div_cs_limit, *new_check_remnant_only_for_dt_div_min_dr_div_cs_limit, namelist, "check_remnant_only_for_dt_div_min_dr_div_cs_limit", sub, out);
    diff_f64(*old_delta_ye_hight_limit, *new_delta_ye_hight_limit, namelist, "delta_ye_hight_limit", sub, out);
    diff_f64(*old_delta_ye_hight_hard_limit, *new_delta_ye_hight_hard_limit, namelist, "delta_ye_hight_hard_limit", sub, out);
    diff_f64(*old_mint_for_hight_ye_limit, *new_mint_for_hight_ye_limit, namelist, "mint_for_hight_ye_limit", sub, out);
    diff_f64(*old_delta_log_eps_nuc_limit, *new_delta_log_eps_nuc_limit, namelist, "delta_log_eps_nuc_limit", sub, out);
    diff_f64(*old_delta_log_eps_nuc_hard_limit, *new_delta_log_eps_nuc_hard_limit, namelist, "delta_log_eps_nuc_hard_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_cat_limit, *new_delta_lgl_nuc_cat_limit, namelist, "delta_lgl_nuc_cat_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_cat_hard_limit, *new_delta_lgl_nuc_cat_hard_limit, namelist, "delta_lgl_nuc_cat_hard_limit", sub, out);
    diff_f64(*old_lgl_nuc_cat_burn_min, *new_lgl_nuc_cat_burn_min, namelist, "lgl_nuc_cat_burn_min", sub, out);
    diff_f64(*old_lgl_nuc_mix_dist_limit, *new_lgl_nuc_mix_dist_limit, namelist, "lgl_nuc_mix_dist_limit", sub, out);
    diff_f64(*old_lgl_h_burn_relative_limit, *new_lgl_h_burn_relative_limit, namelist, "lgl_h_burn_relative_limit", sub, out);
    diff_f64(*old_lgl_he_burn_relative_limit, *new_lgl_he_burn_relative_limit, namelist, "lgl_he_burn_relative_limit", sub, out);
    diff_f64(*old_lgl_z_burn_relative_limit, *new_lgl_z_burn_relative_limit, namelist, "lgl_z_burn_relative_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_at_high_t_limit, *new_delta_lgl_nuc_at_high_t_limit, namelist, "delta_lgl_nuc_at_high_t_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_at_high_t_hard_limit, *new_delta_lgl_nuc_at_high_t_hard_limit, namelist, "delta_lgl_nuc_at_high_t_hard_limit", sub, out);
    diff_f64(*old_delta_lgl_nuc_at_high_t_limit_lgt_min, *new_delta_lgl_nuc_at_high_t_limit_lgt_min, namelist, "delta_lgl_nuc_at_high_t_limit_lgt_min", sub, out);
    diff_f64(*old_max_lgt_for_lgl_nuc_limit, *new_max_lgt_for_lgl_nuc_limit, namelist, "max_lgt_for_lgl_nuc_limit", sub, out);
    diff_f64(*old_delta_lgt_max_limit_lgt_min, *new_delta_lgt_max_limit_lgt_min, namelist, "delta_lgt_max_limit_lgt_min", sub, out);
    diff_f64(*old_delta_lgt_max_at_high_t_limit, *new_delta_lgt_max_at_high_t_limit, namelist, "delta_lgt_max_at_high_t_limit", sub, out);
    diff_f64(*old_delta_lgt_max_at_high_t_hard_limit, *new_delta_lgt_max_at_high_t_hard_limit, namelist, "delta_lgt_max_at_high_t_hard_limit", sub, out);
    diff_f64(*old_delta_lgt_max_at_high_t_limit_lgt_min, *new_delta_lgt_max_at_high_t_limit_lgt_min, namelist, "delta_lgt_max_at_high_t_limit_lgt_min", sub, out);
    diff_bool(*old_delta_lgt_max_limit_only_after_near_zams, *new_delta_lgt_max_limit_only_after_near_zams, namelist, "delta_lgt_max_limit_only_after_near_zams", sub, out);
    diff_bool(*old_delta_lgt_cntr_limit_only_after_near_zams, *new_delta_lgt_cntr_limit_only_after_near_zams, namelist, "delta_lgt_cntr_limit_only_after_near_zams", sub, out);
    diff_f64(*old_delta_dx_div_x_cntr_min, *new_delta_dx_div_x_cntr_min, namelist, "delta_dx_div_x_cntr_min", sub, out);
    diff_f64(*old_delta_dx_div_x_cntr_max, *new_delta_dx_div_x_cntr_max, namelist, "delta_dx_div_x_cntr_max", sub, out);
    diff_f64(*old_delta_dx_div_x_cntr_limit, *new_delta_dx_div_x_cntr_limit, namelist, "delta_dx_div_x_cntr_limit", sub, out);
    diff_f64(*old_delta_dx_div_x_cntr_hard_limit, *new_delta_dx_div_x_cntr_hard_limit, namelist, "delta_dx_div_x_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_dx_div_x_drop_only, *new_delta_dx_div_x_drop_only, namelist, "delta_dx_div_x_drop_only", sub, out);
    diff_f64(*old_delta_lg_xne_cntr_min, *new_delta_lg_xne_cntr_min, namelist, "delta_lg_xne_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xne_cntr_max, *new_delta_lg_xne_cntr_max, namelist, "delta_lg_xne_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xne_cntr_limit, *new_delta_lg_xne_cntr_limit, namelist, "delta_lg_xne_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xne_cntr_hard_limit, *new_delta_lg_xne_cntr_hard_limit, namelist, "delta_lg_xne_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xne_drop_only, *new_delta_lg_xne_drop_only, namelist, "delta_lg_xne_drop_only", sub, out);
    diff_f64(*old_delta_lg_xo_cntr_min, *new_delta_lg_xo_cntr_min, namelist, "delta_lg_xo_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xo_cntr_max, *new_delta_lg_xo_cntr_max, namelist, "delta_lg_xo_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xo_cntr_limit, *new_delta_lg_xo_cntr_limit, namelist, "delta_lg_xo_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xo_cntr_hard_limit, *new_delta_lg_xo_cntr_hard_limit, namelist, "delta_lg_xo_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xo_drop_only, *new_delta_lg_xo_drop_only, namelist, "delta_lg_xo_drop_only", sub, out);
    diff_f64(*old_delta_lg_xsi_cntr_min, *new_delta_lg_xsi_cntr_min, namelist, "delta_lg_xsi_cntr_min", sub, out);
    diff_f64(*old_delta_lg_xsi_cntr_max, *new_delta_lg_xsi_cntr_max, namelist, "delta_lg_xsi_cntr_max", sub, out);
    diff_f64(*old_delta_lg_xsi_cntr_limit, *new_delta_lg_xsi_cntr_limit, namelist, "delta_lg_xsi_cntr_limit", sub, out);
    diff_f64(*old_delta_lg_xsi_cntr_hard_limit, *new_delta_lg_xsi_cntr_hard_limit, namelist, "delta_lg_xsi_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_lg_xsi_drop_only, *new_delta_lg_xsi_drop_only, namelist, "delta_lg_xsi_drop_only", sub, out);
    diff_f64(*old_delta_xh_cntr_limit, *new_delta_xh_cntr_limit, namelist, "delta_xh_cntr_limit", sub, out);
    diff_f64(*old_delta_xh_cntr_hard_limit, *new_delta_xh_cntr_hard_limit, namelist, "delta_xh_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xh_drop_only, *new_delta_xh_drop_only, namelist, "delta_xh_drop_only", sub, out);
    diff_f64(*old_delta_xhe_cntr_limit, *new_delta_xhe_cntr_limit, namelist, "delta_xhe_cntr_limit", sub, out);
    diff_f64(*old_delta_xhe_cntr_hard_limit, *new_delta_xhe_cntr_hard_limit, namelist, "delta_xhe_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xhe_drop_only, *new_delta_xhe_drop_only, namelist, "delta_xhe_drop_only", sub, out);
    diff_f64(*old_delta_xc_cntr_limit, *new_delta_xc_cntr_limit, namelist, "delta_xc_cntr_limit", sub, out);
    diff_f64(*old_delta_xc_cntr_hard_limit, *new_delta_xc_cntr_hard_limit, namelist, "delta_xc_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xc_drop_only, *new_delta_xc_drop_only, namelist, "delta_xc_drop_only", sub, out);
    diff_f64(*old_delta_xne_cntr_limit, *new_delta_xne_cntr_limit, namelist, "delta_xne_cntr_limit", sub, out);
    diff_f64(*old_delta_xne_cntr_hard_limit, *new_delta_xne_cntr_hard_limit, namelist, "delta_xne_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xne_drop_only, *new_delta_xne_drop_only, namelist, "delta_xne_drop_only", sub, out);
    diff_f64(*old_delta_xo_cntr_limit, *new_delta_xo_cntr_limit, namelist, "delta_xo_cntr_limit", sub, out);
    diff_f64(*old_delta_xo_cntr_hard_limit, *new_delta_xo_cntr_hard_limit, namelist, "delta_xo_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xo_drop_only, *new_delta_xo_drop_only, namelist, "delta_xo_drop_only", sub, out);
    diff_f64(*old_delta_xsi_cntr_limit, *new_delta_xsi_cntr_limit, namelist, "delta_xsi_cntr_limit", sub, out);
    diff_f64(*old_delta_xsi_cntr_hard_limit, *new_delta_xsi_cntr_hard_limit, namelist, "delta_xsi_cntr_hard_limit", sub, out);
    diff_bool(*old_delta_xsi_drop_only, *new_delta_xsi_drop_only, namelist, "delta_xsi_drop_only", sub, out);
    diff_f64(*old_adjust_j_q_limit, *new_adjust_j_q_limit, namelist, "adjust_j_q_limit", sub, out);
    diff_f64(*old_adjust_j_q_hard_limit, *new_adjust_j_q_hard_limit, namelist, "adjust_j_q_hard_limit", sub, out);
    diff_bool(*old_use_other_timestep_limit, *new_use_other_timestep_limit, namelist, "use_other_timestep_limit", sub, out);
    diff_f64(*old_when_to_stop_rtol, *new_when_to_stop_rtol, namelist, "when_to_stop_rtol", sub, out);
    diff_f64(*old_when_to_stop_atol, *new_when_to_stop_atol, namelist, "when_to_stop_atol", sub, out);
    diff_f64(*old_max_age_in_days, *new_max_age_in_days, namelist, "max_age_in_days", sub, out);
    diff_usize(*old_num_adjusted_dt_steps_before_max_age, *new_num_adjusted_dt_steps_before_max_age, namelist, "num_adjusted_dt_steps_before_max_age", sub, out);
    diff_f64(*old_dt_years_for_steps_before_max_age, *new_dt_years_for_steps_before_max_age, namelist, "dt_years_for_steps_before_max_age", sub, out);
    diff_f64(*old_reduction_factor_for_max_timestep, *new_reduction_factor_for_max_timestep, namelist, "reduction_factor_for_max_timestep", sub, out);
    diff_f64(*old_max_abs_rel_run_e_err, *new_max_abs_rel_run_e_err, namelist, "max_abs_rel_run_e_err", sub, out);
    diff_bool(*old_retry_for_v_above_clight, *new_retry_for_v_above_clight, namelist, "retry_for_v_above_clight", sub, out);
    diff_f64(*old_omega_div_omega_crit_limit, *new_omega_div_omega_crit_limit, namelist, "omega_div_omega_crit_limit", sub, out);
    diff_f64(*old_peak_burn_vconv_div_cs_limit, *new_peak_burn_vconv_div_cs_limit, namelist, "peak_burn_vconv_div_cs_limit", sub, out);
    diff_f64(*old_max_entropy_upper_limit, *new_max_entropy_upper_limit, namelist, "max_entropy_upper_limit", sub, out);
    diff_f64(*old_max_entropy_lower_limit, *new_max_entropy_lower_limit, namelist, "max_entropy_lower_limit", sub, out);
    diff_f64(*old_center_entropy_upper_limit, *new_center_entropy_upper_limit, namelist, "center_entropy_upper_limit", sub, out);
    diff_f64(*old_center_entropy_lower_limit, *new_center_entropy_lower_limit, namelist, "center_entropy_lower_limit", sub, out);
    diff_f64(*old_log_max_temp_lower_limit, *new_log_max_temp_lower_limit, namelist, "log_max_temp_lower_limit", sub, out);
    diff_f64(*old_hb_limit, *new_hb_limit, namelist, "hb_limit", sub, out);
    diff_f64(*old_ejecta_mass_max_limit, *new_ejecta_mass_max_limit, namelist, "ejecta_mass_max_limit", sub, out);
    diff_f64(*old_xmstar_min_limit, *new_xmstar_min_limit, namelist, "xmstar_min_limit", sub, out);
    diff_f64(*old_xmstar_max_limit, *new_xmstar_max_limit, namelist, "xmstar_max_limit", sub, out);
    diff_f64(*old_envelope_fraction_left_limit, *new_envelope_fraction_left_limit, namelist, "envelope_fraction_left_limit", sub, out);
    diff_f64(*old_fe_core_mass_limit, *new_fe_core_mass_limit, namelist, "fe_core_mass_limit", sub, out);
    diff_f64(*old_neutron_rich_core_mass_limit, *new_neutron_rich_core_mass_limit, namelist, "neutron_rich_core_mass_limit", sub, out);
    diff_f64(*old_abs_diff_lg_lh_lg_ls_limit, *new_abs_diff_lg_lh_lg_ls_limit, namelist, "abs_diff_lg_lh_lg_ls_limit", sub, out);
    diff_f64(*old_delta_nu_lower_limit, *new_delta_nu_lower_limit, namelist, "delta_nu_lower_limit", sub, out);
    diff_f64(*old_delta_nu_upper_limit, *new_delta_nu_upper_limit, namelist, "delta_nu_upper_limit", sub, out);
    diff_f64(*old_delta_pg_lower_limit, *new_delta_pg_lower_limit, namelist, "delta_pg_lower_limit", sub, out);
    diff_f64(*old_delta_pg_upper_limit, *new_delta_pg_upper_limit, namelist, "delta_pg_upper_limit", sub, out);
    diff_f64(*old_photosphere_m_lower_limit, *new_photosphere_m_lower_limit, namelist, "photosphere_m_lower_limit", sub, out);
    diff_f64(*old_photosphere_m_upper_limit, *new_photosphere_m_upper_limit, namelist, "photosphere_m_upper_limit", sub, out);
    diff_f64(*old_photosphere_r_lower_limit, *new_photosphere_r_lower_limit, namelist, "photosphere_r_lower_limit", sub, out);
    diff_f64(*old_photosphere_r_upper_limit, *new_photosphere_r_upper_limit, namelist, "photosphere_r_upper_limit", sub, out);
    diff_f64(*old_photosphere_m_sub_m_center_limit, *new_photosphere_m_sub_m_center_limit, namelist, "photosphere_m_sub_m_center_limit", sub, out);
    diff_f64(*old_log_tsurf_lower_limit, *new_log_tsurf_lower_limit, namelist, "log_tsurf_lower_limit", sub, out);
    diff_f64(*old_log_tsurf_upper_limit, *new_log_tsurf_upper_limit, namelist, "log_tsurf_upper_limit", sub, out);
    diff_f64(*old_log_psurf_lower_limit, *new_log_psurf_lower_limit, namelist, "log_psurf_lower_limit", sub, out);
    diff_f64(*old_log_dsurf_lower_limit, *new_log_dsurf_lower_limit, namelist, "log_dsurf_lower_limit", sub, out);
    diff_f64(*old_log_dsurf_upper_limit, *new_log_dsurf_upper_limit, namelist, "log_dsurf_upper_limit", sub, out);
    diff_f64(*old_log_rsurf_lower_limit, *new_log_rsurf_lower_limit, namelist, "log_rsurf_lower_limit", sub, out);
    diff_f64(*old_center_ye_lower_limit, *new_center_ye_lower_limit, namelist, "center_ye_lower_limit", sub, out);
    diff_f64(*old_non_fe_core_rebound_limit, *new_non_fe_core_rebound_limit, namelist, "non_fe_core_rebound_limit", sub, out);
    diff_f64(*old_v_div_csound_surf_limit, *new_v_div_csound_surf_limit, namelist, "v_div_csound_surf_limit", sub, out);
    diff_f64(*old_v_div_csound_max_limit, *new_v_div_csound_max_limit, namelist, "v_div_csound_max_limit", sub, out);
    diff_f64(*old_gamma1_limit, *new_gamma1_limit, namelist, "gamma1_limit", sub, out);
    diff_f64(*old_pgas_div_p_limit, *new_pgas_div_p_limit, namelist, "pgas_div_p_limit", sub, out);
    diff_f64(*old_pgas_div_p_limit_max_q, *new_pgas_div_p_limit_max_q, namelist, "pgas_div_p_limit_max_q", sub, out);
    diff_f64(*old_lnuc_div_l_lower_limit, *new_lnuc_div_l_lower_limit, namelist, "lnuc_div_l_lower_limit", sub, out);
    diff_f64(*old_lnuc_div_l_upper_limit, *new_lnuc_div_l_upper_limit, namelist, "lnuc_div_l_upper_limit", sub, out);
    diff_f64(*old_v_surf_div_v_kh_lower_limit, *new_v_surf_div_v_kh_lower_limit, namelist, "v_surf_div_v_kh_lower_limit", sub, out);
    diff_f64(*old_v_surf_kms_limit, *new_v_surf_kms_limit, namelist, "v_surf_kms_limit", sub, out);
    diff_f64(*old_stop_when_reach_this_cumulative_extra_heating, *new_stop_when_reach_this_cumulative_extra_heating, namelist, "stop_when_reach_this_cumulative_extra_heating", sub, out);
    diff_f64(*old_shock_mass_upper_limit, *new_shock_mass_upper_limit, namelist, "shock_mass_upper_limit", sub, out);
    diff_slice_string(old_xa_surface_lower_limit_species.as_slice(), new_xa_surface_lower_limit_species.as_slice(), namelist, "xa_surface_lower_limit_species", out);
    diff_slice_f64(old_xa_surface_lower_limit.as_slice(), new_xa_surface_lower_limit.as_slice(), namelist, "xa_surface_lower_limit", out);
    diff_slice_string(old_xa_surface_upper_limit_species.as_slice(), new_xa_surface_upper_limit_species.as_slice(), namelist, "xa_surface_upper_limit_species", out);
    diff_slice_f64(old_xa_surface_upper_limit.as_slice(), new_xa_surface_upper_limit.as_slice(), namelist, "xa_surface_upper_limit", out);
    diff_slice_string(old_xa_average_lower_limit_species.as_slice(), new_xa_average_lower_limit_species.as_slice(), namelist, "xa_average_lower_limit_species", out);
    diff_slice_f64(old_xa_average_lower_limit.as_slice(), new_xa_average_lower_limit.as_slice(), namelist, "xa_average_lower_limit", out);
    diff_slice_string(old_xa_average_upper_limit_species.as_slice(), new_xa_average_upper_limit_species.as_slice(), namelist, "xa_average_upper_limit_species", out);
    diff_slice_f64(old_xa_average_upper_limit.as_slice(), new_xa_average_upper_limit.as_slice(), namelist, "xa_average_upper_limit", out);
    diff_bool(*old_stop_at_phase_prems, *new_stop_at_phase_prems, namelist, "stop_at_phase_prems", sub, out);
    diff_bool(*old_stop_at_phase_zams, *new_stop_at_phase_zams, namelist, "stop_at_phase_zams", sub, out);
    diff_bool(*old_stop_at_phase_iams, *new_stop_at_phase_iams, namelist, "stop_at_phase_iams", sub, out);
    diff_bool(*old_stop_at_phase_tams, *new_stop_at_phase_tams, namelist, "stop_at_phase_tams", sub, out);
    diff_bool(*old_stop_at_phase_he_burn, *new_stop_at_phase_he_burn, namelist, "stop_at_phase_he_burn", sub, out);
    diff_bool(*old_stop_at_phase_zacheb, *new_stop_at_phase_zacheb, namelist, "stop_at_phase_zacheb", sub, out);
    diff_bool(*old_stop_at_phase_tacheb, *new_stop_at_phase_tacheb, namelist, "stop_at_phase_tacheb", sub, out);
    diff_bool(*old_stop_at_phase_si_burn, *new_stop_at_phase_si_burn, namelist, "stop_at_phase_si_burn", sub, out);
    diff_bool(*old_stop_at_phase_wdcs, *new_stop_at_phase_wdcs, namelist, "stop_at_phase_wdcs", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_rsp_config(
    old: &RspConfig,
    new: &RspConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let RspConfig {
        alfa: old_alfa,
        alfac: old_alfac,
        alfas: old_alfas,
        alfad: old_alfad,
        alfap: old_alfap,
        alfat: old_alfat,
        alfam: old_alfam,
        gammar: old_gammar,
        cq: old_cq,
        zsh: old_zsh,
        qvisc_linear: old_qvisc_linear,
        qvisc_quadratic: old_qvisc_quadratic,
        efl0: old_efl0,
        theta: old_theta,
        thetat: old_thetat,
        thetae: old_thetae,
        thetaq: old_thetaq,
        thetau: old_thetau,
        wtr: old_wtr,
        wtc: old_wtc,
        wtt: old_wtt,
        gam: old_gam,
        nz: old_nz,
        nz_outer: old_nz_outer,
        t_anchor: old_t_anchor,
        t_inner: old_t_inner,
        dq_1_factor: old_dq_1_factor,
        max_outer_dm_tries: old_max_outer_dm_tries,
        max_inner_scale_tries: old_max_inner_scale_tries,
        t_anchor_tolerance: old_t_anchor_tolerance,
        t_inner_tolerance: old_t_inner_tolerance,
        relax_initial_model: old_relax_initial_model,
        relax_alfap_before_alfat: old_relax_alfap_before_alfat,
        relax_max_tries: old_relax_max_tries,
        relax_dm_tolerance: old_relax_dm_tolerance,
        relax_adjust_inner_mass_distribution: old_relax_adjust_inner_mass_distribution,
        kick_vsurf_km_per_sec: old_kick_vsurf_km_per_sec,
        fraction_1st_overtone: old_fraction_1st_overtone,
        fraction_2nd_overtone: old_fraction_2nd_overtone,
        avel: old_avel,
        arnd: old_arnd,
        nmodes: old_nmodes,
        mode_for_setting_periodlin: old_mode_for_setting_periodlin,
        default_periodlin: old_default_periodlin,
        min_max_r_for_periods: old_min_max_r_for_periods,
        min_deltar_for_periods: old_min_deltar_for_periods,
        min_period_div_periodlin: old_min_period_div_periodlin,
        grekm_avg_abs_frac_new: old_grekm_avg_abs_frac_new,
        grekm_avg_abs_limit: old_grekm_avg_abs_limit,
        initial_dt_factor: old_initial_dt_factor,
        v_div_cs_threshold_for_dt_limit: old_v_div_cs_threshold_for_dt_limit,
        max_dt_times_min_dr_div_cs: old_max_dt_times_min_dr_div_cs,
        max_dt_times_min_rad_diff_time: old_max_dt_times_min_rad_diff_time,
        max_dt: old_max_dt,
        use_prad_for_psurf: old_use_prad_for_psurf,
        use_atm_grey_with_kap_for_psurf: old_use_atm_grey_with_kap_for_psurf,
        tau_surf_for_atm_grey_with_kap: old_tau_surf_for_atm_grey_with_kap,
        fixed_psurf: old_fixed_psurf,
        psurf: old_psurf,
        set_psurf_to_multiple_of_initial_p1: old_set_psurf_to_multiple_of_initial_p1,
        surface_tau: old_surface_tau,
        tol_max_corr: old_tol_max_corr,
        tol_max_resid: old_tol_max_resid,
        max_iters_per_try: old_max_iters_per_try,
        max_retries_per_step: old_max_retries_per_step,
        report_undercorrections: old_report_undercorrections,
        report_limit_dt: old_report_limit_dt,
        trace_rsp_build_model: old_trace_rsp_build_model,
        testing: old_testing,
        nz_div_ibotom: old_nz_div_ibotom,
        min_tau_for_turbulent_flux: old_min_tau_for_turbulent_flux,
        kap_density_factor: old_kap_density_factor,
        work_period: old_work_period,
        work_filename: old_work_filename,
        write_map: old_write_map,
        map_columns_filename: old_map_columns_filename,
        map_filename: old_map_filename,
        map_first_period: old_map_first_period,
        map_last_period: old_map_last_period,
        map_zone_interval: old_map_zone_interval,
        map_history_filename: old_map_history_filename,
        use_other_rsp_linear_analysis: old_use_other_rsp_linear_analysis,
        use_other_rsp_build_model: old_use_other_rsp_build_model,
        use_rsp_new_start_scheme: old_use_rsp_new_start_scheme,
        do_check_omega: old_do_check_omega,
        hydro_only: old_hydro_only,
        initial_dump_missing_heaviest: old_initial_dump_missing_heaviest,
        min_logt_for_opacity_factor_off: old_min_logt_for_opacity_factor_off,
        min_logt_for_opacity_factor_on: old_min_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_on: old_max_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_off: old_max_logt_for_opacity_factor_off,
        max_timestep_factor: old_max_timestep_factor,
        max_timestep: old_max_timestep,
        force_timestep: old_force_timestep,
        force_timestep_min: old_force_timestep_min,
    } = old;
    let RspConfig {
        alfa: new_alfa,
        alfac: new_alfac,
        alfas: new_alfas,
        alfad: new_alfad,
        alfap: new_alfap,
        alfat: new_alfat,
        alfam: new_alfam,
        gammar: new_gammar,
        cq: new_cq,
        zsh: new_zsh,
        qvisc_linear: new_qvisc_linear,
        qvisc_quadratic: new_qvisc_quadratic,
        efl0: new_efl0,
        theta: new_theta,
        thetat: new_thetat,
        thetae: new_thetae,
        thetaq: new_thetaq,
        thetau: new_thetau,
        wtr: new_wtr,
        wtc: new_wtc,
        wtt: new_wtt,
        gam: new_gam,
        nz: new_nz,
        nz_outer: new_nz_outer,
        t_anchor: new_t_anchor,
        t_inner: new_t_inner,
        dq_1_factor: new_dq_1_factor,
        max_outer_dm_tries: new_max_outer_dm_tries,
        max_inner_scale_tries: new_max_inner_scale_tries,
        t_anchor_tolerance: new_t_anchor_tolerance,
        t_inner_tolerance: new_t_inner_tolerance,
        relax_initial_model: new_relax_initial_model,
        relax_alfap_before_alfat: new_relax_alfap_before_alfat,
        relax_max_tries: new_relax_max_tries,
        relax_dm_tolerance: new_relax_dm_tolerance,
        relax_adjust_inner_mass_distribution: new_relax_adjust_inner_mass_distribution,
        kick_vsurf_km_per_sec: new_kick_vsurf_km_per_sec,
        fraction_1st_overtone: new_fraction_1st_overtone,
        fraction_2nd_overtone: new_fraction_2nd_overtone,
        avel: new_avel,
        arnd: new_arnd,
        nmodes: new_nmodes,
        mode_for_setting_periodlin: new_mode_for_setting_periodlin,
        default_periodlin: new_default_periodlin,
        min_max_r_for_periods: new_min_max_r_for_periods,
        min_deltar_for_periods: new_min_deltar_for_periods,
        min_period_div_periodlin: new_min_period_div_periodlin,
        grekm_avg_abs_frac_new: new_grekm_avg_abs_frac_new,
        grekm_avg_abs_limit: new_grekm_avg_abs_limit,
        initial_dt_factor: new_initial_dt_factor,
        v_div_cs_threshold_for_dt_limit: new_v_div_cs_threshold_for_dt_limit,
        max_dt_times_min_dr_div_cs: new_max_dt_times_min_dr_div_cs,
        max_dt_times_min_rad_diff_time: new_max_dt_times_min_rad_diff_time,
        max_dt: new_max_dt,
        use_prad_for_psurf: new_use_prad_for_psurf,
        use_atm_grey_with_kap_for_psurf: new_use_atm_grey_with_kap_for_psurf,
        tau_surf_for_atm_grey_with_kap: new_tau_surf_for_atm_grey_with_kap,
        fixed_psurf: new_fixed_psurf,
        psurf: new_psurf,
        set_psurf_to_multiple_of_initial_p1: new_set_psurf_to_multiple_of_initial_p1,
        surface_tau: new_surface_tau,
        tol_max_corr: new_tol_max_corr,
        tol_max_resid: new_tol_max_resid,
        max_iters_per_try: new_max_iters_per_try,
        max_retries_per_step: new_max_retries_per_step,
        report_undercorrections: new_report_undercorrections,
        report_limit_dt: new_report_limit_dt,
        trace_rsp_build_model: new_trace_rsp_build_model,
        testing: new_testing,
        nz_div_ibotom: new_nz_div_ibotom,
        min_tau_for_turbulent_flux: new_min_tau_for_turbulent_flux,
        kap_density_factor: new_kap_density_factor,
        work_period: new_work_period,
        work_filename: new_work_filename,
        write_map: new_write_map,
        map_columns_filename: new_map_columns_filename,
        map_filename: new_map_filename,
        map_first_period: new_map_first_period,
        map_last_period: new_map_last_period,
        map_zone_interval: new_map_zone_interval,
        map_history_filename: new_map_history_filename,
        use_other_rsp_linear_analysis: new_use_other_rsp_linear_analysis,
        use_other_rsp_build_model: new_use_other_rsp_build_model,
        use_rsp_new_start_scheme: new_use_rsp_new_start_scheme,
        do_check_omega: new_do_check_omega,
        hydro_only: new_hydro_only,
        initial_dump_missing_heaviest: new_initial_dump_missing_heaviest,
        min_logt_for_opacity_factor_off: new_min_logt_for_opacity_factor_off,
        min_logt_for_opacity_factor_on: new_min_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_on: new_max_logt_for_opacity_factor_on,
        max_logt_for_opacity_factor_off: new_max_logt_for_opacity_factor_off,
        max_timestep_factor: new_max_timestep_factor,
        max_timestep: new_max_timestep,
        force_timestep: new_force_timestep,
        force_timestep_min: new_force_timestep_min,
    } = new;
    diff_f64(*old_alfa, *new_alfa, namelist, "alfa", sub, out);
    diff_f64(*old_alfac, *new_alfac, namelist, "alfac", sub, out);
    diff_f64(*old_alfas, *new_alfas, namelist, "alfas", sub, out);
    diff_f64(*old_alfad, *new_alfad, namelist, "alfad", sub, out);
    diff_f64(*old_alfap, *new_alfap, namelist, "alfap", sub, out);
    diff_f64(*old_alfat, *new_alfat, namelist, "alfat", sub, out);
    diff_f64(*old_alfam, *new_alfam, namelist, "alfam", sub, out);
    diff_f64(*old_gammar, *new_gammar, namelist, "gammar", sub, out);
    diff_f64(*old_cq, *new_cq, namelist, "cq", sub, out);
    diff_f64(*old_zsh, *new_zsh, namelist, "zsh", sub, out);
    diff_f64(*old_qvisc_linear, *new_qvisc_linear, namelist, "qvisc_linear", sub, out);
    diff_f64(*old_qvisc_quadratic, *new_qvisc_quadratic, namelist, "qvisc_quadratic", sub, out);
    diff_f64(*old_efl0, *new_efl0, namelist, "efl0", sub, out);
    diff_f64(*old_theta, *new_theta, namelist, "theta", sub, out);
    diff_f64(*old_thetat, *new_thetat, namelist, "thetat", sub, out);
    diff_f64(*old_thetae, *new_thetae, namelist, "thetae", sub, out);
    diff_f64(*old_thetaq, *new_thetaq, namelist, "thetaq", sub, out);
    diff_f64(*old_thetau, *new_thetau, namelist, "thetau", sub, out);
    diff_f64(*old_wtr, *new_wtr, namelist, "wtr", sub, out);
    diff_f64(*old_wtc, *new_wtc, namelist, "wtc", sub, out);
    diff_f64(*old_wtt, *new_wtt, namelist, "wtt", sub, out);
    diff_f64(*old_gam, *new_gam, namelist, "gam", sub, out);
    diff_usize(*old_nz, *new_nz, namelist, "nz", sub, out);
    diff_usize(*old_nz_outer, *new_nz_outer, namelist, "nz_outer", sub, out);
    diff_f64(*old_t_anchor, *new_t_anchor, namelist, "t_anchor", sub, out);
    diff_f64(*old_t_inner, *new_t_inner, namelist, "t_inner", sub, out);
    diff_f64(*old_dq_1_factor, *new_dq_1_factor, namelist, "dq_1_factor", sub, out);
    diff_usize(*old_max_outer_dm_tries, *new_max_outer_dm_tries, namelist, "max_outer_dm_tries", sub, out);
    diff_usize(*old_max_inner_scale_tries, *new_max_inner_scale_tries, namelist, "max_inner_scale_tries", sub, out);
    diff_f64(*old_t_anchor_tolerance, *new_t_anchor_tolerance, namelist, "t_anchor_tolerance", sub, out);
    diff_f64(*old_t_inner_tolerance, *new_t_inner_tolerance, namelist, "t_inner_tolerance", sub, out);
    diff_bool(*old_relax_initial_model, *new_relax_initial_model, namelist, "relax_initial_model", sub, out);
    diff_bool(*old_relax_alfap_before_alfat, *new_relax_alfap_before_alfat, namelist, "relax_alfap_before_alfat", sub, out);
    diff_usize(*old_relax_max_tries, *new_relax_max_tries, namelist, "relax_max_tries", sub, out);
    diff_f64(*old_relax_dm_tolerance, *new_relax_dm_tolerance, namelist, "relax_dm_tolerance", sub, out);
    diff_bool(*old_relax_adjust_inner_mass_distribution, *new_relax_adjust_inner_mass_distribution, namelist, "relax_adjust_inner_mass_distribution", sub, out);
    diff_f64(*old_kick_vsurf_km_per_sec, *new_kick_vsurf_km_per_sec, namelist, "kick_vsurf_km_per_sec", sub, out);
    diff_f64(*old_fraction_1st_overtone, *new_fraction_1st_overtone, namelist, "fraction_1st_overtone", sub, out);
    diff_f64(*old_fraction_2nd_overtone, *new_fraction_2nd_overtone, namelist, "fraction_2nd_overtone", sub, out);
    diff_f64(*old_avel, *new_avel, namelist, "avel", sub, out);
    diff_f64(*old_arnd, *new_arnd, namelist, "arnd", sub, out);
    diff_usize(*old_nmodes, *new_nmodes, namelist, "nmodes", sub, out);
    diff_usize(*old_mode_for_setting_periodlin, *new_mode_for_setting_periodlin, namelist, "mode_for_setting_periodlin", sub, out);
    diff_f64(*old_default_periodlin, *new_default_periodlin, namelist, "default_periodlin", sub, out);
    diff_f64(*old_min_max_r_for_periods, *new_min_max_r_for_periods, namelist, "min_max_r_for_periods", sub, out);
    diff_f64(*old_min_deltar_for_periods, *new_min_deltar_for_periods, namelist, "min_deltar_for_periods", sub, out);
    diff_f64(*old_min_period_div_periodlin, *new_min_period_div_periodlin, namelist, "min_period_div_periodlin", sub, out);
    diff_f64(*old_grekm_avg_abs_frac_new, *new_grekm_avg_abs_frac_new, namelist, "grekm_avg_abs_frac_new", sub, out);
    diff_f64(*old_grekm_avg_abs_limit, *new_grekm_avg_abs_limit, namelist, "grekm_avg_abs_limit", sub, out);
    diff_f64(*old_initial_dt_factor, *new_initial_dt_factor, namelist, "initial_dt_factor", sub, out);
    diff_f64(*old_v_div_cs_threshold_for_dt_limit, *new_v_div_cs_threshold_for_dt_limit, namelist, "v_div_cs_threshold_for_dt_limit", sub, out);
    diff_f64(*old_max_dt_times_min_dr_div_cs, *new_max_dt_times_min_dr_div_cs, namelist, "max_dt_times_min_dr_div_cs", sub, out);
    diff_f64(*old_max_dt_times_min_rad_diff_time, *new_max_dt_times_min_rad_diff_time, namelist, "max_dt_times_min_rad_diff_time", sub, out);
    diff_f64(*old_max_dt, *new_max_dt, namelist, "max_dt", sub, out);
    diff_bool(*old_use_prad_for_psurf, *new_use_prad_for_psurf, namelist, "use_prad_for_psurf", sub, out);
    diff_bool(*old_use_atm_grey_with_kap_for_psurf, *new_use_atm_grey_with_kap_for_psurf, namelist, "use_atm_grey_with_kap_for_psurf", sub, out);
    diff_f64(*old_tau_surf_for_atm_grey_with_kap, *new_tau_surf_for_atm_grey_with_kap, namelist, "tau_surf_for_atm_grey_with_kap", sub, out);
    diff_bool(*old_fixed_psurf, *new_fixed_psurf, namelist, "fixed_psurf", sub, out);
    diff_f64(*old_psurf, *new_psurf, namelist, "psurf", sub, out);
    diff_f64(*old_set_psurf_to_multiple_of_initial_p1, *new_set_psurf_to_multiple_of_initial_p1, namelist, "set_psurf_to_multiple_of_initial_p1", sub, out);
    diff_f64(*old_surface_tau, *new_surface_tau, namelist, "surface_tau", sub, out);
    diff_f64(*old_tol_max_corr, *new_tol_max_corr, namelist, "tol_max_corr", sub, out);
    diff_f64(*old_tol_max_resid, *new_tol_max_resid, namelist, "tol_max_resid", sub, out);
    diff_usize(*old_max_iters_per_try, *new_max_iters_per_try, namelist, "max_iters_per_try", sub, out);
    diff_usize(*old_max_retries_per_step, *new_max_retries_per_step, namelist, "max_retries_per_step", sub, out);
    diff_bool(*old_report_undercorrections, *new_report_undercorrections, namelist, "report_undercorrections", sub, out);
    diff_bool(*old_report_limit_dt, *new_report_limit_dt, namelist, "report_limit_dt", sub, out);
    diff_bool(*old_trace_rsp_build_model, *new_trace_rsp_build_model, namelist, "trace_rsp_build_model", sub, out);
    diff_bool(*old_testing, *new_testing, namelist, "testing", sub, out);
    diff_f64(*old_nz_div_ibotom, *new_nz_div_ibotom, namelist, "nz_div_ibotom", sub, out);
    diff_f64(*old_min_tau_for_turbulent_flux, *new_min_tau_for_turbulent_flux, namelist, "min_tau_for_turbulent_flux", sub, out);
    diff_f64(*old_kap_density_factor, *new_kap_density_factor, namelist, "kap_density_factor", sub, out);
    diff_isize(*old_work_period, *new_work_period, namelist, "work_period", sub, out);
    diff_string(old_work_filename, new_work_filename, namelist, "work_filename", sub, out);
    diff_bool(*old_write_map, *new_write_map, namelist, "write_map", sub, out);
    diff_string(old_map_columns_filename, new_map_columns_filename, namelist, "map_columns_filename", sub, out);
    diff_string(old_map_filename, new_map_filename, namelist, "map_filename", sub, out);
    diff_isize(*old_map_first_period, *new_map_first_period, namelist, "map_first_period", sub, out);
    diff_isize(*old_map_last_period, *new_map_last_period, namelist, "map_last_period", sub, out);
    diff_usize(*old_map_zone_interval, *new_map_zone_interval, namelist, "map_zone_interval", sub, out);
    diff_string(old_map_history_filename, new_map_history_filename, namelist, "map_history_filename", sub, out);
    diff_bool(*old_use_other_rsp_linear_analysis, *new_use_other_rsp_linear_analysis, namelist, "use_other_rsp_linear_analysis", sub, out);
    diff_bool(*old_use_other_rsp_build_model, *new_use_other_rsp_build_model, namelist, "use_other_rsp_build_model", sub, out);
    diff_bool(*old_use_rsp_new_start_scheme, *new_use_rsp_new_start_scheme, namelist, "use_rsp_new_start_scheme", sub, out);
    diff_bool(*old_do_check_omega, *new_do_check_omega, namelist, "do_check_omega", sub, out);
    diff_bool(*old_hydro_only, *new_hydro_only, namelist, "hydro_only", sub, out);
    diff_bool(*old_initial_dump_missing_heaviest, *new_initial_dump_missing_heaviest, namelist, "initial_dump_missing_heaviest", sub, out);
    diff_f64(*old_min_logt_for_opacity_factor_off, *new_min_logt_for_opacity_factor_off, namelist, "min_logt_for_opacity_factor_off", sub, out);
    diff_f64(*old_min_logt_for_opacity_factor_on, *new_min_logt_for_opacity_factor_on, namelist, "min_logt_for_opacity_factor_on", sub, out);
    diff_f64(*old_max_logt_for_opacity_factor_on, *new_max_logt_for_opacity_factor_on, namelist, "max_logt_for_opacity_factor_on", sub, out);
    diff_f64(*old_max_logt_for_opacity_factor_off, *new_max_logt_for_opacity_factor_off, namelist, "max_logt_for_opacity_factor_off", sub, out);
    diff_f64(*old_max_timestep_factor, *new_max_timestep_factor, namelist, "max_timestep_factor", sub, out);
    diff_f64(*old_max_timestep, *new_max_timestep, namelist, "max_timestep", sub, out);
    diff_f64(*old_force_timestep, *new_force_timestep, namelist, "force_timestep", sub, out);
    diff_f64(*old_force_timestep_min, *new_force_timestep_min, namelist, "force_timestep_min", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_rsp2_controls(
    old: &Rsp2Controls,
    new: &Rsp2Controls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let Rsp2Controls {
        alfad: old_alfad,
        alfap: old_alfap,
        alfat: old_alfat,
        alfam: old_alfam,
        alfar: old_alfar,
        lsurf_factor: old_lsurf_factor,
        use_l_eqn_at_surface: old_use_l_eqn_at_surface,
        assume_hse: old_assume_hse,
        use_rsp_eqn_for_y_face: old_use_rsp_eqn_for_y_face,
        use_mass_interp_face_values: old_use_mass_interp_face_values,
        use_stellingwerf_lr: old_use_stellingwerf_lr,
        num_outermost_cells_forced_nonturbulent: old_num_outermost_cells_forced_nonturbulent,
        num_innermost_cells_forced_nonturbulent: old_num_innermost_cells_forced_nonturbulent,
        w_fix_if_neg: old_w_fix_if_neg,
        w_min_for_damping: old_w_min_for_damping,
        source_seed: old_source_seed,
        remesh_when_load: old_remesh_when_load,
        nz: old_nz,
        nz_outer: old_nz_outer,
        t_anchor: old_t_anchor,
        dq_1_factor: old_dq_1_factor,
        nz_div_ibotom: old_nz_div_ibotom,
        target_steps_per_cycle: old_target_steps_per_cycle,
        max_num_periods: old_max_num_periods,
        work_period: old_work_period,
        work_filename: old_work_filename,
        change_rsp_flag: old_change_rsp_flag,
        new_rsp_flag: old_new_rsp_flag,
        change_initial_rsp_flag: old_change_initial_rsp_flag,
        change_rsp2_flag: old_change_rsp2_flag,
        change_initial_rsp2_flag: old_change_initial_rsp2_flag,
        change_rsp2_flag_at_model_number: old_change_rsp2_flag_at_model_number,
        new_rsp2_flag: old_new_rsp2_flag,
        create_rsp2_model: old_create_rsp2_model,
        use_tdc_enthalpy_flux_limiter: old_use_tdc_enthalpy_flux_limiter,
    } = old;
    let Rsp2Controls {
        alfad: new_alfad,
        alfap: new_alfap,
        alfat: new_alfat,
        alfam: new_alfam,
        alfar: new_alfar,
        lsurf_factor: new_lsurf_factor,
        use_l_eqn_at_surface: new_use_l_eqn_at_surface,
        assume_hse: new_assume_hse,
        use_rsp_eqn_for_y_face: new_use_rsp_eqn_for_y_face,
        use_mass_interp_face_values: new_use_mass_interp_face_values,
        use_stellingwerf_lr: new_use_stellingwerf_lr,
        num_outermost_cells_forced_nonturbulent: new_num_outermost_cells_forced_nonturbulent,
        num_innermost_cells_forced_nonturbulent: new_num_innermost_cells_forced_nonturbulent,
        w_fix_if_neg: new_w_fix_if_neg,
        w_min_for_damping: new_w_min_for_damping,
        source_seed: new_source_seed,
        remesh_when_load: new_remesh_when_load,
        nz: new_nz,
        nz_outer: new_nz_outer,
        t_anchor: new_t_anchor,
        dq_1_factor: new_dq_1_factor,
        nz_div_ibotom: new_nz_div_ibotom,
        target_steps_per_cycle: new_target_steps_per_cycle,
        max_num_periods: new_max_num_periods,
        work_period: new_work_period,
        work_filename: new_work_filename,
        change_rsp_flag: new_change_rsp_flag,
        new_rsp_flag: new_new_rsp_flag,
        change_initial_rsp_flag: new_change_initial_rsp_flag,
        change_rsp2_flag: new_change_rsp2_flag,
        change_initial_rsp2_flag: new_change_initial_rsp2_flag,
        change_rsp2_flag_at_model_number: new_change_rsp2_flag_at_model_number,
        new_rsp2_flag: new_new_rsp2_flag,
        create_rsp2_model: new_create_rsp2_model,
        use_tdc_enthalpy_flux_limiter: new_use_tdc_enthalpy_flux_limiter,
    } = new;
    diff_f64(*old_alfad, *new_alfad, namelist, "alfad", sub, out);
    diff_f64(*old_alfap, *new_alfap, namelist, "alfap", sub, out);
    diff_f64(*old_alfat, *new_alfat, namelist, "alfat", sub, out);
    diff_f64(*old_alfam, *new_alfam, namelist, "alfam", sub, out);
    diff_f64(*old_alfar, *new_alfar, namelist, "alfar", sub, out);
    diff_f64(*old_lsurf_factor, *new_lsurf_factor, namelist, "lsurf_factor", sub, out);
    diff_bool(*old_use_l_eqn_at_surface, *new_use_l_eqn_at_surface, namelist, "use_l_eqn_at_surface", sub, out);
    diff_bool(*old_assume_hse, *new_assume_hse, namelist, "assume_hse", sub, out);
    diff_bool(*old_use_rsp_eqn_for_y_face, *new_use_rsp_eqn_for_y_face, namelist, "use_rsp_eqn_for_y_face", sub, out);
    diff_bool(*old_use_mass_interp_face_values, *new_use_mass_interp_face_values, namelist, "use_mass_interp_face_values", sub, out);
    diff_bool(*old_use_stellingwerf_lr, *new_use_stellingwerf_lr, namelist, "use_stellingwerf_lr", sub, out);
    diff_usize(*old_num_outermost_cells_forced_nonturbulent, *new_num_outermost_cells_forced_nonturbulent, namelist, "num_outermost_cells_forced_nonturbulent", sub, out);
    diff_usize(*old_num_innermost_cells_forced_nonturbulent, *new_num_innermost_cells_forced_nonturbulent, namelist, "num_innermost_cells_forced_nonturbulent", sub, out);
    diff_f64(*old_w_fix_if_neg, *new_w_fix_if_neg, namelist, "w_fix_if_neg", sub, out);
    diff_f64(*old_w_min_for_damping, *new_w_min_for_damping, namelist, "w_min_for_damping", sub, out);
    diff_f64(*old_source_seed, *new_source_seed, namelist, "source_seed", sub, out);
    diff_bool(*old_remesh_when_load, *new_remesh_when_load, namelist, "remesh_when_load", sub, out);
    diff_usize(*old_nz, *new_nz, namelist, "nz", sub, out);
    diff_usize(*old_nz_outer, *new_nz_outer, namelist, "nz_outer", sub, out);
    diff_f64(*old_t_anchor, *new_t_anchor, namelist, "t_anchor", sub, out);
    diff_f64(*old_dq_1_factor, *new_dq_1_factor, namelist, "dq_1_factor", sub, out);
    diff_f64(*old_nz_div_ibotom, *new_nz_div_ibotom, namelist, "nz_div_ibotom", sub, out);
    diff_usize(*old_target_steps_per_cycle, *new_target_steps_per_cycle, namelist, "target_steps_per_cycle", sub, out);
    diff_isize(*old_max_num_periods, *new_max_num_periods, namelist, "max_num_periods", sub, out);
    diff_isize(*old_work_period, *new_work_period, namelist, "work_period", sub, out);
    diff_string(old_work_filename, new_work_filename, namelist, "work_filename", sub, out);
    diff_bool(*old_change_rsp_flag, *new_change_rsp_flag, namelist, "change_rsp_flag", sub, out);
    diff_bool(*old_new_rsp_flag, *new_new_rsp_flag, namelist, "new_rsp_flag", sub, out);
    diff_bool(*old_change_initial_rsp_flag, *new_change_initial_rsp_flag, namelist, "change_initial_rsp_flag", sub, out);
    diff_bool(*old_change_rsp2_flag, *new_change_rsp2_flag, namelist, "change_rsp2_flag", sub, out);
    diff_bool(*old_change_initial_rsp2_flag, *new_change_initial_rsp2_flag, namelist, "change_initial_rsp2_flag", sub, out);
    diff_isize(*old_change_rsp2_flag_at_model_number, *new_change_rsp2_flag_at_model_number, namelist, "change_rsp2_flag_at_model_number", sub, out);
    diff_bool(*old_new_rsp2_flag, *new_new_rsp2_flag, namelist, "new_rsp2_flag", sub, out);
    diff_bool(*old_create_rsp2_model, *new_create_rsp2_model, namelist, "create_rsp2_model", sub, out);
    diff_bool(*old_use_tdc_enthalpy_flux_limiter, *new_use_tdc_enthalpy_flux_limiter, namelist, "use_tdc_enthalpy_flux_limiter", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_star_job_controls(
    old: &StarJobControls,
    new: &StarJobControls,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let StarJobControls {
        create_pre_ms_model: old_create_pre_ms_model,
        pre_ms_t_c: old_pre_ms_t_c,
        pre_ms_guess_rho_c: old_pre_ms_guess_rho_c,
        pre_ms_d_log10_p: old_pre_ms_d_log10_p,
        pre_ms_log_p_surf_limit: old_pre_ms_log_p_surf_limit,
        pre_ms_log_t_surf_limit: old_pre_ms_log_t_surf_limit,
        pre_ms_log_lum_factor: old_pre_ms_log_lum_factor,
        pre_ms_relax_num_steps: old_pre_ms_relax_num_steps,
        pre_ms_relax_to_start_radiative_core: old_pre_ms_relax_to_start_radiative_core,
        pre_ms_min_steps_before_check_radiative_core: old_pre_ms_min_steps_before_check_radiative_core,
        pre_ms_check_radiative_core_start: old_pre_ms_check_radiative_core_start,
        pre_ms_check_radiative_core_stop: old_pre_ms_check_radiative_core_stop,
        pre_ms_check_radiative_core_lnuc_div_l_limit: old_pre_ms_check_radiative_core_lnuc_div_l_limit,
        pre_ms_check_radiative_core_min_mass: old_pre_ms_check_radiative_core_min_mass,
        create_initial_model: old_create_initial_model,
        radius_in_cm_for_create_initial_model: old_radius_in_cm_for_create_initial_model,
        mass_in_gm_for_create_initial_model: old_mass_in_gm_for_create_initial_model,
        center_log_p_1st_try_for_create_initial_model: old_center_log_p_1st_try_for_create_initial_model,
        entropy_1st_try_for_create_initial_model: old_entropy_1st_try_for_create_initial_model,
        max_tries_for_create_initial_model: old_max_tries_for_create_initial_model,
        abs_e01_tolerance_for_create_initial_model: old_abs_e01_tolerance_for_create_initial_model,
        abs_e02_tolerance_for_create_initial_model: old_abs_e02_tolerance_for_create_initial_model,
        initial_model_relax_num_steps: old_initial_model_relax_num_steps,
        initial_model_eps: old_initial_model_eps,
        dump_missing_metals_into_heaviest: old_dump_missing_metals_into_heaviest,
        use_other_build_initial_model: old_use_other_build_initial_model,
        create_rsp_model: old_create_rsp_model,
        load_saved_model: old_load_saved_model,
        saved_model_name: old_saved_model_name,
        save_model_when_terminate: old_save_model_when_terminate,
        astero_just_call_my_extras_check_model: old_astero_just_call_my_extras_check_model,
        save_model_filename: old_save_model_filename,
        save_model_number: old_save_model_number,
        save_photo_when_terminate: old_save_photo_when_terminate,
        save_photo_filename: old_save_photo_filename,
        save_photo_number: old_save_photo_number,
        save_pulse_data_when_terminate: old_save_pulse_data_when_terminate,
        show_retry_counts_when_terminate: old_show_retry_counts_when_terminate,
        show_timestep_limit_counts_when_terminate: old_show_timestep_limit_counts_when_terminate,
        show_log_description_at_start: old_show_log_description_at_start,
        pause_before_terminate: old_pause_before_terminate,
        save_pulse_data_filename: old_save_pulse_data_filename,
        pulse_data_format: old_pulse_data_format,
        save_stella_data_when_terminate: old_save_stella_data_when_terminate,
        save_stella_data_filename: old_save_stella_data_filename,
        net_name: old_net_name,
        change_net: old_change_net,
        change_initial_net: old_change_initial_net,
        new_net_name: old_new_net_name,
        auto_extend_net: old_auto_extend_net,
        adjust_abundances_for_new_isos: old_adjust_abundances_for_new_isos,
        enable_adaptive_network: old_enable_adaptive_network,
        min_x_for_keep: old_min_x_for_keep,
        min_x_for_n: old_min_x_for_n,
        min_x_for_add: old_min_x_for_add,
        max_z_for_add: old_max_z_for_add,
        max_n_for_add: old_max_n_for_add,
        max_a_for_add: old_max_a_for_add,
        h_he_net: old_h_he_net,
        co_net: old_co_net,
        adv_net: old_adv_net,
        num_special_rate_factors: old_num_special_rate_factors,
        reaction_for_special_factor: old_reaction_for_special_factor,
        special_rate_factor: old_special_rate_factor,
        filename_of_special_rate: old_filename_of_special_rate,
        use_3a_fl87: old_use_3a_fl87,
        use_suzuki_weak_rates: old_use_suzuki_weak_rates,
        use_special_weak_rates: old_use_special_weak_rates,
        special_weak_states_file: old_special_weak_states_file,
        special_weak_transitions_file: old_special_weak_transitions_file,
        ion_coulomb_corrections: old_ion_coulomb_corrections,
        electron_coulomb_corrections: old_electron_coulomb_corrections,
        rate_tables_dir: old_rate_tables_dir,
        rate_cache_suffix: old_rate_cache_suffix,
        change_v_flag: old_change_v_flag,
        change_initial_v_flag: old_change_initial_v_flag,
        new_v_flag: old_new_v_flag,
        change_u_flag: old_change_u_flag,
        change_initial_u_flag: old_change_initial_u_flag,
        new_u_flag: old_new_u_flag,
        change_rotation_flag: old_change_rotation_flag,
        change_initial_rotation_flag: old_change_initial_rotation_flag,
        new_rotation_flag: old_new_rotation_flag,
        change_d_omega_flag: old_change_d_omega_flag,
        change_initial_d_omega_flag: old_change_initial_d_omega_flag,
        new_d_omega_flag: old_new_d_omega_flag,
        change_am_nu_rot_flag: old_change_am_nu_rot_flag,
        change_initial_am_nu_rot_flag: old_change_initial_am_nu_rot_flag,
        new_am_nu_rot_flag: old_new_am_nu_rot_flag,
        use_d_omega_for_am_nu_rot: old_use_d_omega_for_am_nu_rot,
        set_omega: old_set_omega,
        set_initial_omega: old_set_initial_omega,
        new_omega: old_new_omega,
        set_omega_div_omega_crit: old_set_omega_div_omega_crit,
        set_initial_omega_div_omega_crit: old_set_initial_omega_div_omega_crit,
        new_omega_div_omega_crit: old_new_omega_div_omega_crit,
        set_surface_rotation_v: old_set_surface_rotation_v,
        set_initial_surface_rotation_v: old_set_initial_surface_rotation_v,
        new_surface_rotation_v: old_new_surface_rotation_v,
        relax_omega: old_relax_omega,
        relax_initial_omega: old_relax_initial_omega,
        relax_omega_div_omega_crit: old_relax_omega_div_omega_crit,
        relax_initial_omega_div_omega_crit: old_relax_initial_omega_div_omega_crit,
        relax_surface_rotation_v: old_relax_surface_rotation_v,
        relax_initial_surface_rotation_v: old_relax_initial_surface_rotation_v,
        num_steps_to_relax_rotation: old_num_steps_to_relax_rotation,
        relax_omega_max_yrs_dt: old_relax_omega_max_yrs_dt,
        set_near_zams_omega_steps: old_set_near_zams_omega_steps,
        set_near_zams_omega_div_omega_crit_steps: old_set_near_zams_omega_div_omega_crit_steps,
        set_near_zams_surface_rotation_v_steps: old_set_near_zams_surface_rotation_v_steps,
        set_omega_step_limit: old_set_omega_step_limit,
        set_omega_div_omega_crit_step_limit: old_set_omega_div_omega_crit_step_limit,
        set_surf_rotation_v_step_limit: old_set_surf_rotation_v_step_limit,
        near_zams_relax_omega: old_near_zams_relax_omega,
        near_zams_relax_omega_div_omega_crit: old_near_zams_relax_omega_div_omega_crit,
        near_zams_relax_initial_surface_rotation_v: old_near_zams_relax_initial_surface_rotation_v,
        adjust_tau_factor_to_surf_density: old_adjust_tau_factor_to_surf_density,
        base_for_adjust_tau_factor_to_surf_density: old_base_for_adjust_tau_factor_to_surf_density,
        set_tau_factor_after_core_he_burn: old_set_tau_factor_after_core_he_burn,
        set_tau_factor_after_core_c_burn: old_set_tau_factor_after_core_c_burn,
        relax_tau_factor_after_core_he_burn: old_relax_tau_factor_after_core_he_burn,
        relax_tau_factor_after_core_c_burn: old_relax_tau_factor_after_core_c_burn,
        set_initial_age: old_set_initial_age,
        initial_age: old_initial_age,
        set_initial_model_number: old_set_initial_model_number,
        initial_model_number: old_initial_model_number,
        set_initial_number_retries: old_set_initial_number_retries,
        initial_number_retries: old_initial_number_retries,
        set_initial_dt: old_set_initial_dt,
        limit_initial_dt: old_limit_initial_dt,
        years_for_initial_dt: old_years_for_initial_dt,
        seconds_for_initial_dt: old_seconds_for_initial_dt,
        set_initial_cumulative_energy_error: old_set_initial_cumulative_energy_error,
        set_cumulative_energy_error: old_set_cumulative_energy_error,
        set_cumulative_energy_error_at_step: old_set_cumulative_energy_error_at_step,
        set_cumulative_energy_error_each_step_if_age_less_than: old_set_cumulative_energy_error_each_step_if_age_less_than,
        new_cumulative_energy_error: old_new_cumulative_energy_error,
        set_cumulative_energy_error_each_relax: old_set_cumulative_energy_error_each_relax,
        set_uniform_initial_composition: old_set_uniform_initial_composition,
        initial_h1: old_initial_h1,
        initial_h2: old_initial_h2,
        initial_he3: old_initial_he3,
        initial_he4: old_initial_he4,
        initial_zfracs: old_initial_zfracs,
        relax_mass: old_relax_mass,
        relax_initial_mass: old_relax_initial_mass,
        relax_mass_scale: old_relax_mass_scale,
        relax_initial_mass_scale: old_relax_initial_mass_scale,
        new_mass: old_new_mass,
        lg_max_abs_mdot: old_lg_max_abs_mdot,
        dlgm_per_step: old_dlgm_per_step,
        change_mass_years_for_dt: old_change_mass_years_for_dt,
        relax_z: old_relax_z,
        relax_initial_z: old_relax_initial_z,
        change_z: old_change_z,
        change_initial_z: old_change_initial_z,
        relax_z_minq: old_relax_z_minq,
        relax_z_maxq: old_relax_z_maxq,
        new_z: old_new_z,
        relax_y: old_relax_y,
        relax_initial_y: old_relax_initial_y,
        change_y: old_change_y,
        change_initial_y: old_change_initial_y,
        relax_y_minq: old_relax_y_minq,
        relax_y_maxq: old_relax_y_maxq,
        new_y: old_new_y,
        relax_initial_composition: old_relax_initial_composition,
        num_steps_to_relax_composition: old_num_steps_to_relax_composition,
        relax_composition_filename: old_relax_composition_filename,
        timescale_for_relax_composition: old_timescale_for_relax_composition,
        set_tau_factor: old_set_tau_factor,
        set_initial_tau_factor: old_set_initial_tau_factor,
        set_to_this_tau_factor: old_set_to_this_tau_factor,
        relax_tau_factor: old_relax_tau_factor,
        relax_initial_tau_factor: old_relax_initial_tau_factor,
        relax_to_this_tau_factor: old_relax_to_this_tau_factor,
        dlogtau_factor: old_dlogtau_factor,
        relax_core: old_relax_core,
        relax_initial_core: old_relax_initial_core,
        relax_m_center: old_relax_m_center,
        relax_initial_m_center: old_relax_initial_m_center,
        new_core_mass: old_new_core_mass,
        dlg_core_mass_per_step: old_dlg_core_mass_per_step,
        relax_core_years_for_dt: old_relax_core_years_for_dt,
        relax_m_center_dt: old_relax_m_center_dt,
        core_avg_rho: old_core_avg_rho,
        core_avg_eps: old_core_avg_eps,
        relax_r_center: old_relax_r_center,
        new_r_center: old_new_r_center,
        relax_l_center: old_relax_l_center,
        new_l_center: old_new_l_center,
        relax_irradiation: old_relax_irradiation,
        relax_initial_irradiation: old_relax_initial_irradiation,
        relax_irradiation_min_steps: old_relax_irradiation_min_steps,
        relax_irradiation_max_yrs_dt: old_relax_irradiation_max_yrs_dt,
        new_irradiation_flux: old_new_irradiation_flux,
        column_depth_for_irradiation: old_column_depth_for_irradiation,
        relax_initial_to_xaccrete: old_relax_initial_to_xaccrete,
        relax_initial_mass_to_remove_h_env: old_relax_initial_mass_to_remove_h_env,
        relax_mass_to_remove_h_env: old_relax_mass_to_remove_h_env,
        extra_mass_retained_by_remove_h_env: old_extra_mass_retained_by_remove_h_env,
        remove_surface_by_relax_to_star_cut: old_remove_surface_by_relax_to_star_cut,
        remove_surface_do_jrot: old_remove_surface_do_jrot,
        remove_surface_do_entropy: old_remove_surface_do_entropy,
        remove_surface_turn_off_energy_sources_and_sinks: old_remove_surface_turn_off_energy_sources_and_sinks,
        set_v_center: old_set_v_center,
        set_initial_v_center: old_set_initial_v_center,
        new_v_center: old_new_v_center,
        set_l_center: old_set_l_center,
        set_initial_l_center: old_set_initial_l_center,
        set_irradiation: old_set_irradiation,
        set_initial_irradiation: old_set_initial_irradiation,
        set_to_this_irrad_flux: old_set_to_this_irrad_flux,
        relax_initial_angular_momentum: old_relax_initial_angular_momentum,
        relax_initial_entropy: old_relax_initial_entropy,
        relax_entropy_filename: old_relax_entropy_filename,
        get_entropy_for_relax_from_eos: old_get_entropy_for_relax_from_eos,
        max_steps_to_relax_entropy: old_max_steps_to_relax_entropy,
        timescale_for_relax_entropy: old_timescale_for_relax_entropy,
        max_dt_for_relax_entropy: old_max_dt_for_relax_entropy,
        num_timescales_for_relax_entropy: old_num_timescales_for_relax_entropy,
        max_steps_to_relax_angular_momentum: old_max_steps_to_relax_angular_momentum,
        timescale_for_relax_angular_momentum: old_timescale_for_relax_angular_momentum,
        max_dt_for_relax_angular_momentum: old_max_dt_for_relax_angular_momentum,
        num_timescales_for_relax_angular_momentum: old_num_timescales_for_relax_angular_momentum,
        relax_angular_momentum_constant_omega_center: old_relax_angular_momentum_constant_omega_center,
        change_rti_flag: old_change_rti_flag,
        change_initial_rti_flag: old_change_initial_rti_flag,
        new_rti_flag: old_new_rti_flag,
        change_w_div_wc_flag: old_change_w_div_wc_flag,
        change_initial_w_div_wc_flag: old_change_initial_w_div_wc_flag,
        new_w_div_wc_flag: old_new_w_div_wc_flag,
        change_j_rot_flag: old_change_j_rot_flag,
        change_initial_j_rot_flag: old_change_initial_j_rot_flag,
        new_j_rot_flag: old_new_j_rot_flag,
        use_w_div_wc_flag_with_rotation: old_use_w_div_wc_flag_with_rotation,
        use_j_rot_flag_with_rotation: old_use_j_rot_flag_with_rotation,
        required_termination_code_string: old_required_termination_code_string,
        steps_to_take_before_terminate: old_steps_to_take_before_terminate,
        remove_initial_center_by_temperature: old_remove_initial_center_by_temperature,
        remove_initial_center_by_entropy: old_remove_initial_center_by_entropy,
        remove_center_by_entropy: old_remove_center_by_entropy,
        remove_center_by_temperature: old_remove_center_by_temperature,
        remove_center_by_mass_fraction_q: old_remove_center_by_mass_fraction_q,
        remove_center_by_delta_mass_gm: old_remove_center_by_delta_mass_gm,
        remove_center_by_delta_mass_msun: old_remove_center_by_delta_mass_msun,
        remove_center_by_mass_gm: old_remove_center_by_mass_gm,
        remove_center_by_mass_msun: old_remove_center_by_mass_msun,
        remove_center_by_radius_cm: old_remove_center_by_radius_cm,
        remove_center_by_radius_rsun: old_remove_center_by_radius_rsun,
        remove_center_by_he4: old_remove_center_by_he4,
        remove_center_by_c12_o16: old_remove_center_by_c12_o16,
        remove_center_by_si28: old_remove_center_by_si28,
        remove_center_by_ye: old_remove_center_by_ye,
        remove_center_by_infall_kms: old_remove_center_by_infall_kms,
        remove_center_to_reduce_co56_ni56: old_remove_center_to_reduce_co56_ni56,
        remove_initial_center_by_mass_fraction_q: old_remove_initial_center_by_mass_fraction_q,
        remove_initial_center_by_delta_mass_gm: old_remove_initial_center_by_delta_mass_gm,
        remove_initial_center_by_delta_mass_msun: old_remove_initial_center_by_delta_mass_msun,
        remove_initial_center_by_mass_gm: old_remove_initial_center_by_mass_gm,
        remove_initial_center_by_mass_msun: old_remove_initial_center_by_mass_msun,
        remove_initial_center_by_radius_cm: old_remove_initial_center_by_radius_cm,
        remove_initial_center_by_radius_rsun: old_remove_initial_center_by_radius_rsun,
        remove_initial_center_by_he4: old_remove_initial_center_by_he4,
        remove_initial_center_by_c12_o16: old_remove_initial_center_by_c12_o16,
        remove_initial_center_by_si28: old_remove_initial_center_by_si28,
        remove_initial_center_by_ye: old_remove_initial_center_by_ye,
        remove_initial_center_by_infall_kms: old_remove_initial_center_by_infall_kms,
        remove_initial_center_to_reduce_co56_ni56: old_remove_initial_center_to_reduce_co56_ni56,
        remove_center_at_cell_k: old_remove_center_at_cell_k,
        remove_initial_center_at_cell_k: old_remove_initial_center_at_cell_k,
        remove_center_at_inner_max_abs_v: old_remove_center_at_inner_max_abs_v,
        remove_initial_center_at_inner_max_abs_v: old_remove_initial_center_at_inner_max_abs_v,
        remove_surface_at_he_core_boundary: old_remove_surface_at_he_core_boundary,
        remove_surface_by_optical_depth: old_remove_surface_by_optical_depth,
        remove_surface_by_density: old_remove_surface_by_density,
        remove_surface_by_pressure: old_remove_surface_by_pressure,
        remove_surface_by_mass_fraction_q: old_remove_surface_by_mass_fraction_q,
        remove_surface_by_mass_gm: old_remove_surface_by_mass_gm,
        remove_surface_by_mass_msun: old_remove_surface_by_mass_msun,
        remove_surface_by_radius_cm: old_remove_surface_by_radius_cm,
        remove_surface_by_radius_rsun: old_remove_surface_by_radius_rsun,
        remove_surface_by_v_surf_km_s: old_remove_surface_by_v_surf_km_s,
        remove_surface_by_v_surf_div_cs: old_remove_surface_by_v_surf_div_cs,
        remove_surface_by_v_surf_div_v_escape: old_remove_surface_by_v_surf_div_v_escape,
        remove_initial_surface_at_he_core_boundary: old_remove_initial_surface_at_he_core_boundary,
        remove_initial_surface_by_optical_depth: old_remove_initial_surface_by_optical_depth,
        remove_initial_surface_by_density: old_remove_initial_surface_by_density,
        remove_initial_surface_by_pressure: old_remove_initial_surface_by_pressure,
        remove_initial_surface_by_mass_fraction_q: old_remove_initial_surface_by_mass_fraction_q,
        remove_initial_surface_by_mass_gm: old_remove_initial_surface_by_mass_gm,
        remove_initial_surface_by_mass_msun: old_remove_initial_surface_by_mass_msun,
        remove_initial_surface_by_radius_cm: old_remove_initial_surface_by_radius_cm,
        remove_initial_surface_by_radius_rsun: old_remove_initial_surface_by_radius_rsun,
        remove_initial_surface_by_v_surf_km_s: old_remove_initial_surface_by_v_surf_km_s,
        remove_initial_surface_by_v_surf_div_cs: old_remove_initial_surface_by_v_surf_div_cs,
        remove_initial_surface_by_v_surf_div_v_escape: old_remove_initial_surface_by_v_surf_div_v_escape,
        set_to_xa_for_accretion: old_set_to_xa_for_accretion,
        set_initial_to_xa_for_accretion: old_set_initial_to_xa_for_accretion,
        set_nzlo: old_set_nzlo,
        set_nzhi: old_set_nzhi,
        set_uniform_xa_from_file: old_set_uniform_xa_from_file,
        set_uniform_initial_xa_from_file: old_set_uniform_initial_xa_from_file,
        file_for_uniform_xa: old_file_for_uniform_xa,
        mix_section: old_mix_section,
        mix_initial_section: old_mix_initial_section,
        mix_section_nzlo: old_mix_section_nzlo,
        mix_section_nzhi: old_mix_section_nzhi,
        mix_envelope_down_to_t: old_mix_envelope_down_to_t,
        mix_initial_envelope_down_to_t: old_mix_initial_envelope_down_to_t,
        zero_alpha_rti: old_zero_alpha_rti,
        zero_initial_alpha_rti: old_zero_initial_alpha_rti,
        set_abundance: old_set_abundance,
        set_initial_abundance: old_set_initial_abundance,
        chem_name: old_chem_name,
        new_frac: old_new_frac,
        set_abundance_nzlo: old_set_abundance_nzlo,
        set_abundance_nzhi: old_set_abundance_nzhi,
        replace_element: old_replace_element,
        replace_initial_element: old_replace_initial_element,
        chem_name1: old_chem_name1,
        chem_name2: old_chem_name2,
        replace_element_nzlo: old_replace_element_nzlo,
        replace_element_nzhi: old_replace_element_nzhi,
        echo_at_start: old_echo_at_start,
        echo_at_end: old_echo_at_end,
        limit_center_logp_at_each_step: old_limit_center_logp_at_each_step,
        remove_center_logrho_limit: old_remove_center_logrho_limit,
        center_ye_limit_for_v_flag: old_center_ye_limit_for_v_flag,
        report_mass_not_fe56: old_report_mass_not_fe56,
        report_cell_for_xm: old_report_cell_for_xm,
        relax_dxdt_nuc_factor: old_relax_dxdt_nuc_factor,
        relax_initial_dxdt_nuc_factor: old_relax_initial_dxdt_nuc_factor,
        new_dxdt_nuc_factor: old_new_dxdt_nuc_factor,
        dxdt_nuc_factor_multiplier: old_dxdt_nuc_factor_multiplier,
        relax_eps_nuc_factor: old_relax_eps_nuc_factor,
        relax_initial_eps_nuc_factor: old_relax_initial_eps_nuc_factor,
        new_eps_nuc_factor: old_new_eps_nuc_factor,
        eps_nuc_factor_multiplier: old_eps_nuc_factor_multiplier,
        relax_opacity_max: old_relax_opacity_max,
        relax_initial_opacity_max: old_relax_initial_opacity_max,
        new_opacity_max: old_new_opacity_max,
        opacity_max_multiplier: old_opacity_max_multiplier,
        relax_max_surf_dq: old_relax_max_surf_dq,
        relax_initial_max_surf_dq: old_relax_initial_max_surf_dq,
        new_max_surf_dq: old_new_max_surf_dq,
        max_surf_dq_multiplier: old_max_surf_dq_multiplier,
        relax_mass_change: old_relax_mass_change,
        relax_initial_mass_change: old_relax_initial_mass_change,
        relax_mass_change_min_steps: old_relax_mass_change_min_steps,
        relax_mass_change_max_yrs_dt: old_relax_mass_change_max_yrs_dt,
        relax_mass_change_init_mdot: old_relax_mass_change_init_mdot,
        relax_mass_change_final_mdot: old_relax_mass_change_final_mdot,
        relax_initial_r_center: old_relax_initial_r_center,
        dlgr_per_step: old_dlgr_per_step,
        relax_r_center_dt: old_relax_r_center_dt,
        relax_v_center: old_relax_v_center,
        relax_initial_v_center: old_relax_initial_v_center,
        dv_per_step: old_dv_per_step,
        relax_v_center_dt: old_relax_v_center_dt,
        relax_initial_l_center: old_relax_initial_l_center,
        dlgl_per_step: old_dlgl_per_step,
        relax_l_center_dt: old_relax_l_center_dt,
        relax_opacity_factor: old_relax_opacity_factor,
        relax_initial_opacity_factor: old_relax_initial_opacity_factor,
        relax_to_this_opacity_factor: old_relax_to_this_opacity_factor,
        d_opacity_factor: old_d_opacity_factor,
        save_pulse_data_for_model_number: old_save_pulse_data_for_model_number,
        profile_model_number: old_profile_model_number,
        stop_if_this_file_exists: old_stop_if_this_file_exists,
        min_q_for_remove_surface_by_v_surf_div_v_escape: old_min_q_for_remove_surface_by_v_surf_div_v_escape,
        max_q_for_remove_surface_by_v_surf_div_v_escape: old_max_q_for_remove_surface_by_v_surf_div_v_escape,
        remove_surface_at_cell_k: old_remove_surface_at_cell_k,
        remove_initial_surface_at_cell_k: old_remove_initial_surface_at_cell_k,
        remove_center_set_zero_v_center: old_remove_center_set_zero_v_center,
        remove_center_adjust_l_center: old_remove_center_adjust_l_center,
        remove_fallback_at_each_step: old_remove_fallback_at_each_step,
        fallback_check_total_energy: old_fallback_check_total_energy,
        remove_fallback_speed_limit: old_remove_fallback_speed_limit,
        pgstar_flag: old_pgstar_flag,
        mesa_dir: old_mesa_dir,
        history_columns_file: old_history_columns_file,
        profile_columns_file: old_profile_columns_file,
        write_profile_when_terminate: old_write_profile_when_terminate,
        filename_for_profile_when_terminate: old_filename_for_profile_when_terminate,
        profile_starting_model: old_profile_starting_model,
        misc: old_misc,
        set_tsurf_factor: old_set_tsurf_factor,
        set_initial_tsurf_factor: old_set_initial_tsurf_factor,
        set_to_this_tsurf_factor: old_set_to_this_tsurf_factor,
        relax_tsurf_factor: old_relax_tsurf_factor,
        relax_initial_tsurf_factor: old_relax_initial_tsurf_factor,
        relax_to_this_tsurf_factor: old_relax_to_this_tsurf_factor,
        dlogtsurf_factor: old_dlogtsurf_factor,
        t9_weaklib_full_off: old_t9_weaklib_full_off,
        t9_weaklib_full_on: old_t9_weaklib_full_on,
        weaklib_blend_hi_z: old_weaklib_blend_hi_z,
        t9_weaklib_full_off_hi_z: old_t9_weaklib_full_off_hi_z,
        t9_weaklib_full_on_hi_z: old_t9_weaklib_full_on_hi_z,
        set_max_dt_to_frac_lifetime: old_set_max_dt_to_frac_lifetime,
        max_frac_of_lifetime_per_step: old_max_frac_of_lifetime_per_step,
        report_retries: old_report_retries,
        first_model_for_timing: old_first_model_for_timing,
        steps_before_start_timing: old_steps_before_start_timing,
        num_steps_for_garbage_collection: old_num_steps_for_garbage_collection,
        report_garbage_collection: old_report_garbage_collection,
        list_net_reactions: old_list_net_reactions,
        show_net_reactions_info: old_show_net_reactions_info,
        show_net_species_info: old_show_net_species_info,
        show_eqns_and_vars_names: old_show_eqns_and_vars_names,
        do_special_test: old_do_special_test,
        relax_angular_momentum_filename: old_relax_angular_momentum_filename,
        remove_fe_core: old_remove_fe_core,
        remove_initial_fe_core: old_remove_initial_fe_core,
        change_small_net: old_change_small_net,
        change_initial_small_net: old_change_initial_small_net,
        new_small_net_name: old_new_small_net_name,
    } = old;
    let StarJobControls {
        create_pre_ms_model: new_create_pre_ms_model,
        pre_ms_t_c: new_pre_ms_t_c,
        pre_ms_guess_rho_c: new_pre_ms_guess_rho_c,
        pre_ms_d_log10_p: new_pre_ms_d_log10_p,
        pre_ms_log_p_surf_limit: new_pre_ms_log_p_surf_limit,
        pre_ms_log_t_surf_limit: new_pre_ms_log_t_surf_limit,
        pre_ms_log_lum_factor: new_pre_ms_log_lum_factor,
        pre_ms_relax_num_steps: new_pre_ms_relax_num_steps,
        pre_ms_relax_to_start_radiative_core: new_pre_ms_relax_to_start_radiative_core,
        pre_ms_min_steps_before_check_radiative_core: new_pre_ms_min_steps_before_check_radiative_core,
        pre_ms_check_radiative_core_start: new_pre_ms_check_radiative_core_start,
        pre_ms_check_radiative_core_stop: new_pre_ms_check_radiative_core_stop,
        pre_ms_check_radiative_core_lnuc_div_l_limit: new_pre_ms_check_radiative_core_lnuc_div_l_limit,
        pre_ms_check_radiative_core_min_mass: new_pre_ms_check_radiative_core_min_mass,
        create_initial_model: new_create_initial_model,
        radius_in_cm_for_create_initial_model: new_radius_in_cm_for_create_initial_model,
        mass_in_gm_for_create_initial_model: new_mass_in_gm_for_create_initial_model,
        center_log_p_1st_try_for_create_initial_model: new_center_log_p_1st_try_for_create_initial_model,
        entropy_1st_try_for_create_initial_model: new_entropy_1st_try_for_create_initial_model,
        max_tries_for_create_initial_model: new_max_tries_for_create_initial_model,
        abs_e01_tolerance_for_create_initial_model: new_abs_e01_tolerance_for_create_initial_model,
        abs_e02_tolerance_for_create_initial_model: new_abs_e02_tolerance_for_create_initial_model,
        initial_model_relax_num_steps: new_initial_model_relax_num_steps,
        initial_model_eps: new_initial_model_eps,
        dump_missing_metals_into_heaviest: new_dump_missing_metals_into_heaviest,
        use_other_build_initial_model: new_use_other_build_initial_model,
        create_rsp_model: new_create_rsp_model,
        load_saved_model: new_load_saved_model,
        saved_model_name: new_saved_model_name,
        save_model_when_terminate: new_save_model_when_terminate,
        astero_just_call_my_extras_check_model: new_astero_just_call_my_extras_check_model,
        save_model_filename: new_save_model_filename,
        save_model_number: new_save_model_number,
        save_photo_when_terminate: new_save_photo_when_terminate,
        save_photo_filename: new_save_photo_filename,
        save_photo_number: new_save_photo_number,
        save_pulse_data_when_terminate: new_save_pulse_data_when_terminate,
        show_retry_counts_when_terminate: new_show_retry_counts_when_terminate,
        show_timestep_limit_counts_when_terminate: new_show_timestep_limit_counts_when_terminate,
        show_log_description_at_start: new_show_log_description_at_start,
        pause_before_terminate: new_pause_before_terminate,
        save_pulse_data_filename: new_save_pulse_data_filename,
        pulse_data_format: new_pulse_data_format,
        save_stella_data_when_terminate: new_save_stella_data_when_terminate,
        save_stella_data_filename: new_save_stella_data_filename,
        net_name: new_net_name,
        change_net: new_change_net,
        change_initial_net: new_change_initial_net,
        new_net_name: new_new_net_name,
        auto_extend_net: new_auto_extend_net,
        adjust_abundances_for_new_isos: new_adjust_abundances_for_new_isos,
        enable_adaptive_network: new_enable_adaptive_network,
        min_x_for_keep: new_min_x_for_keep,
        min_x_for_n: new_min_x_for_n,
        min_x_for_add: new_min_x_for_add,
        max_z_for_add: new_max_z_for_add,
        max_n_for_add: new_max_n_for_add,
        max_a_for_add: new_max_a_for_add,
        h_he_net: new_h_he_net,
        co_net: new_co_net,
        adv_net: new_adv_net,
        num_special_rate_factors: new_num_special_rate_factors,
        reaction_for_special_factor: new_reaction_for_special_factor,
        special_rate_factor: new_special_rate_factor,
        filename_of_special_rate: new_filename_of_special_rate,
        use_3a_fl87: new_use_3a_fl87,
        use_suzuki_weak_rates: new_use_suzuki_weak_rates,
        use_special_weak_rates: new_use_special_weak_rates,
        special_weak_states_file: new_special_weak_states_file,
        special_weak_transitions_file: new_special_weak_transitions_file,
        ion_coulomb_corrections: new_ion_coulomb_corrections,
        electron_coulomb_corrections: new_electron_coulomb_corrections,
        rate_tables_dir: new_rate_tables_dir,
        rate_cache_suffix: new_rate_cache_suffix,
        change_v_flag: new_change_v_flag,
        change_initial_v_flag: new_change_initial_v_flag,
        new_v_flag: new_new_v_flag,
        change_u_flag: new_change_u_flag,
        change_initial_u_flag: new_change_initial_u_flag,
        new_u_flag: new_new_u_flag,
        change_rotation_flag: new_change_rotation_flag,
        change_initial_rotation_flag: new_change_initial_rotation_flag,
        new_rotation_flag: new_new_rotation_flag,
        change_d_omega_flag: new_change_d_omega_flag,
        change_initial_d_omega_flag: new_change_initial_d_omega_flag,
        new_d_omega_flag: new_new_d_omega_flag,
        change_am_nu_rot_flag: new_change_am_nu_rot_flag,
        change_initial_am_nu_rot_flag: new_change_initial_am_nu_rot_flag,
        new_am_nu_rot_flag: new_new_am_nu_rot_flag,
        use_d_omega_for_am_nu_rot: new_use_d_omega_for_am_nu_rot,
        set_omega: new_set_omega,
        set_initial_omega: new_set_initial_omega,
        new_omega: new_new_omega,
        set_omega_div_omega_crit: new_set_omega_div_omega_crit,
        set_initial_omega_div_omega_crit: new_set_initial_omega_div_omega_crit,
        new_omega_div_omega_crit: new_new_omega_div_omega_crit,
        set_surface_rotation_v: new_set_surface_rotation_v,
        set_initial_surface_rotation_v: new_set_initial_surface_rotation_v,
        new_surface_rotation_v: new_new_surface_rotation_v,
        relax_omega: new_relax_omega,
        relax_initial_omega: new_relax_initial_omega,
        relax_omega_div_omega_crit: new_relax_omega_div_omega_crit,
        relax_initial_omega_div_omega_crit: new_relax_initial_omega_div_omega_crit,
        relax_surface_rotation_v: new_relax_surface_rotation_v,
        relax_initial_surface_rotation_v: new_relax_initial_surface_rotation_v,
        num_steps_to_relax_rotation: new_num_steps_to_relax_rotation,
        relax_omega_max_yrs_dt: new_relax_omega_max_yrs_dt,
        set_near_zams_omega_steps: new_set_near_zams_omega_steps,
        set_near_zams_omega_div_omega_crit_steps: new_set_near_zams_omega_div_omega_crit_steps,
        set_near_zams_surface_rotation_v_steps: new_set_near_zams_surface_rotation_v_steps,
        set_omega_step_limit: new_set_omega_step_limit,
        set_omega_div_omega_crit_step_limit: new_set_omega_div_omega_crit_step_limit,
        set_surf_rotation_v_step_limit: new_set_surf_rotation_v_step_limit,
        near_zams_relax_omega: new_near_zams_relax_omega,
        near_zams_relax_omega_div_omega_crit: new_near_zams_relax_omega_div_omega_crit,
        near_zams_relax_initial_surface_rotation_v: new_near_zams_relax_initial_surface_rotation_v,
        adjust_tau_factor_to_surf_density: new_adjust_tau_factor_to_surf_density,
        base_for_adjust_tau_factor_to_surf_density: new_base_for_adjust_tau_factor_to_surf_density,
        set_tau_factor_after_core_he_burn: new_set_tau_factor_after_core_he_burn,
        set_tau_factor_after_core_c_burn: new_set_tau_factor_after_core_c_burn,
        relax_tau_factor_after_core_he_burn: new_relax_tau_factor_after_core_he_burn,
        relax_tau_factor_after_core_c_burn: new_relax_tau_factor_after_core_c_burn,
        set_initial_age: new_set_initial_age,
        initial_age: new_initial_age,
        set_initial_model_number: new_set_initial_model_number,
        initial_model_number: new_initial_model_number,
        set_initial_number_retries: new_set_initial_number_retries,
        initial_number_retries: new_initial_number_retries,
        set_initial_dt: new_set_initial_dt,
        limit_initial_dt: new_limit_initial_dt,
        years_for_initial_dt: new_years_for_initial_dt,
        seconds_for_initial_dt: new_seconds_for_initial_dt,
        set_initial_cumulative_energy_error: new_set_initial_cumulative_energy_error,
        set_cumulative_energy_error: new_set_cumulative_energy_error,
        set_cumulative_energy_error_at_step: new_set_cumulative_energy_error_at_step,
        set_cumulative_energy_error_each_step_if_age_less_than: new_set_cumulative_energy_error_each_step_if_age_less_than,
        new_cumulative_energy_error: new_new_cumulative_energy_error,
        set_cumulative_energy_error_each_relax: new_set_cumulative_energy_error_each_relax,
        set_uniform_initial_composition: new_set_uniform_initial_composition,
        initial_h1: new_initial_h1,
        initial_h2: new_initial_h2,
        initial_he3: new_initial_he3,
        initial_he4: new_initial_he4,
        initial_zfracs: new_initial_zfracs,
        relax_mass: new_relax_mass,
        relax_initial_mass: new_relax_initial_mass,
        relax_mass_scale: new_relax_mass_scale,
        relax_initial_mass_scale: new_relax_initial_mass_scale,
        new_mass: new_new_mass,
        lg_max_abs_mdot: new_lg_max_abs_mdot,
        dlgm_per_step: new_dlgm_per_step,
        change_mass_years_for_dt: new_change_mass_years_for_dt,
        relax_z: new_relax_z,
        relax_initial_z: new_relax_initial_z,
        change_z: new_change_z,
        change_initial_z: new_change_initial_z,
        relax_z_minq: new_relax_z_minq,
        relax_z_maxq: new_relax_z_maxq,
        new_z: new_new_z,
        relax_y: new_relax_y,
        relax_initial_y: new_relax_initial_y,
        change_y: new_change_y,
        change_initial_y: new_change_initial_y,
        relax_y_minq: new_relax_y_minq,
        relax_y_maxq: new_relax_y_maxq,
        new_y: new_new_y,
        relax_initial_composition: new_relax_initial_composition,
        num_steps_to_relax_composition: new_num_steps_to_relax_composition,
        relax_composition_filename: new_relax_composition_filename,
        timescale_for_relax_composition: new_timescale_for_relax_composition,
        set_tau_factor: new_set_tau_factor,
        set_initial_tau_factor: new_set_initial_tau_factor,
        set_to_this_tau_factor: new_set_to_this_tau_factor,
        relax_tau_factor: new_relax_tau_factor,
        relax_initial_tau_factor: new_relax_initial_tau_factor,
        relax_to_this_tau_factor: new_relax_to_this_tau_factor,
        dlogtau_factor: new_dlogtau_factor,
        relax_core: new_relax_core,
        relax_initial_core: new_relax_initial_core,
        relax_m_center: new_relax_m_center,
        relax_initial_m_center: new_relax_initial_m_center,
        new_core_mass: new_new_core_mass,
        dlg_core_mass_per_step: new_dlg_core_mass_per_step,
        relax_core_years_for_dt: new_relax_core_years_for_dt,
        relax_m_center_dt: new_relax_m_center_dt,
        core_avg_rho: new_core_avg_rho,
        core_avg_eps: new_core_avg_eps,
        relax_r_center: new_relax_r_center,
        new_r_center: new_new_r_center,
        relax_l_center: new_relax_l_center,
        new_l_center: new_new_l_center,
        relax_irradiation: new_relax_irradiation,
        relax_initial_irradiation: new_relax_initial_irradiation,
        relax_irradiation_min_steps: new_relax_irradiation_min_steps,
        relax_irradiation_max_yrs_dt: new_relax_irradiation_max_yrs_dt,
        new_irradiation_flux: new_new_irradiation_flux,
        column_depth_for_irradiation: new_column_depth_for_irradiation,
        relax_initial_to_xaccrete: new_relax_initial_to_xaccrete,
        relax_initial_mass_to_remove_h_env: new_relax_initial_mass_to_remove_h_env,
        relax_mass_to_remove_h_env: new_relax_mass_to_remove_h_env,
        extra_mass_retained_by_remove_h_env: new_extra_mass_retained_by_remove_h_env,
        remove_surface_by_relax_to_star_cut: new_remove_surface_by_relax_to_star_cut,
        remove_surface_do_jrot: new_remove_surface_do_jrot,
        remove_surface_do_entropy: new_remove_surface_do_entropy,
        remove_surface_turn_off_energy_sources_and_sinks: new_remove_surface_turn_off_energy_sources_and_sinks,
        set_v_center: new_set_v_center,
        set_initial_v_center: new_set_initial_v_center,
        new_v_center: new_new_v_center,
        set_l_center: new_set_l_center,
        set_initial_l_center: new_set_initial_l_center,
        set_irradiation: new_set_irradiation,
        set_initial_irradiation: new_set_initial_irradiation,
        set_to_this_irrad_flux: new_set_to_this_irrad_flux,
        relax_initial_angular_momentum: new_relax_initial_angular_momentum,
        relax_initial_entropy: new_relax_initial_entropy,
        relax_entropy_filename: new_relax_entropy_filename,
        get_entropy_for_relax_from_eos: new_get_entropy_for_relax_from_eos,
        max_steps_to_relax_entropy: new_max_steps_to_relax_entropy,
        timescale_for_relax_entropy: new_timescale_for_relax_entropy,
        max_dt_for_relax_entropy: new_max_dt_for_relax_entropy,
        num_timescales_for_relax_entropy: new_num_timescales_for_relax_entropy,
        max_steps_to_relax_angular_momentum: new_max_steps_to_relax_angular_momentum,
        timescale_for_relax_angular_momentum: new_timescale_for_relax_angular_momentum,
        max_dt_for_relax_angular_momentum: new_max_dt_for_relax_angular_momentum,
        num_timescales_for_relax_angular_momentum: new_num_timescales_for_relax_angular_momentum,
        relax_angular_momentum_constant_omega_center: new_relax_angular_momentum_constant_omega_center,
        change_rti_flag: new_change_rti_flag,
        change_initial_rti_flag: new_change_initial_rti_flag,
        new_rti_flag: new_new_rti_flag,
        change_w_div_wc_flag: new_change_w_div_wc_flag,
        change_initial_w_div_wc_flag: new_change_initial_w_div_wc_flag,
        new_w_div_wc_flag: new_new_w_div_wc_flag,
        change_j_rot_flag: new_change_j_rot_flag,
        change_initial_j_rot_flag: new_change_initial_j_rot_flag,
        new_j_rot_flag: new_new_j_rot_flag,
        use_w_div_wc_flag_with_rotation: new_use_w_div_wc_flag_with_rotation,
        use_j_rot_flag_with_rotation: new_use_j_rot_flag_with_rotation,
        required_termination_code_string: new_required_termination_code_string,
        steps_to_take_before_terminate: new_steps_to_take_before_terminate,
        remove_initial_center_by_temperature: new_remove_initial_center_by_temperature,
        remove_initial_center_by_entropy: new_remove_initial_center_by_entropy,
        remove_center_by_entropy: new_remove_center_by_entropy,
        remove_center_by_temperature: new_remove_center_by_temperature,
        remove_center_by_mass_fraction_q: new_remove_center_by_mass_fraction_q,
        remove_center_by_delta_mass_gm: new_remove_center_by_delta_mass_gm,
        remove_center_by_delta_mass_msun: new_remove_center_by_delta_mass_msun,
        remove_center_by_mass_gm: new_remove_center_by_mass_gm,
        remove_center_by_mass_msun: new_remove_center_by_mass_msun,
        remove_center_by_radius_cm: new_remove_center_by_radius_cm,
        remove_center_by_radius_rsun: new_remove_center_by_radius_rsun,
        remove_center_by_he4: new_remove_center_by_he4,
        remove_center_by_c12_o16: new_remove_center_by_c12_o16,
        remove_center_by_si28: new_remove_center_by_si28,
        remove_center_by_ye: new_remove_center_by_ye,
        remove_center_by_infall_kms: new_remove_center_by_infall_kms,
        remove_center_to_reduce_co56_ni56: new_remove_center_to_reduce_co56_ni56,
        remove_initial_center_by_mass_fraction_q: new_remove_initial_center_by_mass_fraction_q,
        remove_initial_center_by_delta_mass_gm: new_remove_initial_center_by_delta_mass_gm,
        remove_initial_center_by_delta_mass_msun: new_remove_initial_center_by_delta_mass_msun,
        remove_initial_center_by_mass_gm: new_remove_initial_center_by_mass_gm,
        remove_initial_center_by_mass_msun: new_remove_initial_center_by_mass_msun,
        remove_initial_center_by_radius_cm: new_remove_initial_center_by_radius_cm,
        remove_initial_center_by_radius_rsun: new_remove_initial_center_by_radius_rsun,
        remove_initial_center_by_he4: new_remove_initial_center_by_he4,
        remove_initial_center_by_c12_o16: new_remove_initial_center_by_c12_o16,
        remove_initial_center_by_si28: new_remove_initial_center_by_si28,
        remove_initial_center_by_ye: new_remove_initial_center_by_ye,
        remove_initial_center_by_infall_kms: new_remove_initial_center_by_infall_kms,
        remove_initial_center_to_reduce_co56_ni56: new_remove_initial_center_to_reduce_co56_ni56,
        remove_center_at_cell_k: new_remove_center_at_cell_k,
        remove_initial_center_at_cell_k: new_remove_initial_center_at_cell_k,
        remove_center_at_inner_max_abs_v: new_remove_center_at_inner_max_abs_v,
        remove_initial_center_at_inner_max_abs_v: new_remove_initial_center_at_inner_max_abs_v,
        remove_surface_at_he_core_boundary: new_remove_surface_at_he_core_boundary,
        remove_surface_by_optical_depth: new_remove_surface_by_optical_depth,
        remove_surface_by_density: new_remove_surface_by_density,
        remove_surface_by_pressure: new_remove_surface_by_pressure,
        remove_surface_by_mass_fraction_q: new_remove_surface_by_mass_fraction_q,
        remove_surface_by_mass_gm: new_remove_surface_by_mass_gm,
        remove_surface_by_mass_msun: new_remove_surface_by_mass_msun,
        remove_surface_by_radius_cm: new_remove_surface_by_radius_cm,
        remove_surface_by_radius_rsun: new_remove_surface_by_radius_rsun,
        remove_surface_by_v_surf_km_s: new_remove_surface_by_v_surf_km_s,
        remove_surface_by_v_surf_div_cs: new_remove_surface_by_v_surf_div_cs,
        remove_surface_by_v_surf_div_v_escape: new_remove_surface_by_v_surf_div_v_escape,
        remove_initial_surface_at_he_core_boundary: new_remove_initial_surface_at_he_core_boundary,
        remove_initial_surface_by_optical_depth: new_remove_initial_surface_by_optical_depth,
        remove_initial_surface_by_density: new_remove_initial_surface_by_density,
        remove_initial_surface_by_pressure: new_remove_initial_surface_by_pressure,
        remove_initial_surface_by_mass_fraction_q: new_remove_initial_surface_by_mass_fraction_q,
        remove_initial_surface_by_mass_gm: new_remove_initial_surface_by_mass_gm,
        remove_initial_surface_by_mass_msun: new_remove_initial_surface_by_mass_msun,
        remove_initial_surface_by_radius_cm: new_remove_initial_surface_by_radius_cm,
        remove_initial_surface_by_radius_rsun: new_remove_initial_surface_by_radius_rsun,
        remove_initial_surface_by_v_surf_km_s: new_remove_initial_surface_by_v_surf_km_s,
        remove_initial_surface_by_v_surf_div_cs: new_remove_initial_surface_by_v_surf_div_cs,
        remove_initial_surface_by_v_surf_div_v_escape: new_remove_initial_surface_by_v_surf_div_v_escape,
        set_to_xa_for_accretion: new_set_to_xa_for_accretion,
        set_initial_to_xa_for_accretion: new_set_initial_to_xa_for_accretion,
        set_nzlo: new_set_nzlo,
        set_nzhi: new_set_nzhi,
        set_uniform_xa_from_file: new_set_uniform_xa_from_file,
        set_uniform_initial_xa_from_file: new_set_uniform_initial_xa_from_file,
        file_for_uniform_xa: new_file_for_uniform_xa,
        mix_section: new_mix_section,
        mix_initial_section: new_mix_initial_section,
        mix_section_nzlo: new_mix_section_nzlo,
        mix_section_nzhi: new_mix_section_nzhi,
        mix_envelope_down_to_t: new_mix_envelope_down_to_t,
        mix_initial_envelope_down_to_t: new_mix_initial_envelope_down_to_t,
        zero_alpha_rti: new_zero_alpha_rti,
        zero_initial_alpha_rti: new_zero_initial_alpha_rti,
        set_abundance: new_set_abundance,
        set_initial_abundance: new_set_initial_abundance,
        chem_name: new_chem_name,
        new_frac: new_new_frac,
        set_abundance_nzlo: new_set_abundance_nzlo,
        set_abundance_nzhi: new_set_abundance_nzhi,
        replace_element: new_replace_element,
        replace_initial_element: new_replace_initial_element,
        chem_name1: new_chem_name1,
        chem_name2: new_chem_name2,
        replace_element_nzlo: new_replace_element_nzlo,
        replace_element_nzhi: new_replace_element_nzhi,
        echo_at_start: new_echo_at_start,
        echo_at_end: new_echo_at_end,
        limit_center_logp_at_each_step: new_limit_center_logp_at_each_step,
        remove_center_logrho_limit: new_remove_center_logrho_limit,
        center_ye_limit_for_v_flag: new_center_ye_limit_for_v_flag,
        report_mass_not_fe56: new_report_mass_not_fe56,
        report_cell_for_xm: new_report_cell_for_xm,
        relax_dxdt_nuc_factor: new_relax_dxdt_nuc_factor,
        relax_initial_dxdt_nuc_factor: new_relax_initial_dxdt_nuc_factor,
        new_dxdt_nuc_factor: new_new_dxdt_nuc_factor,
        dxdt_nuc_factor_multiplier: new_dxdt_nuc_factor_multiplier,
        relax_eps_nuc_factor: new_relax_eps_nuc_factor,
        relax_initial_eps_nuc_factor: new_relax_initial_eps_nuc_factor,
        new_eps_nuc_factor: new_new_eps_nuc_factor,
        eps_nuc_factor_multiplier: new_eps_nuc_factor_multiplier,
        relax_opacity_max: new_relax_opacity_max,
        relax_initial_opacity_max: new_relax_initial_opacity_max,
        new_opacity_max: new_new_opacity_max,
        opacity_max_multiplier: new_opacity_max_multiplier,
        relax_max_surf_dq: new_relax_max_surf_dq,
        relax_initial_max_surf_dq: new_relax_initial_max_surf_dq,
        new_max_surf_dq: new_new_max_surf_dq,
        max_surf_dq_multiplier: new_max_surf_dq_multiplier,
        relax_mass_change: new_relax_mass_change,
        relax_initial_mass_change: new_relax_initial_mass_change,
        relax_mass_change_min_steps: new_relax_mass_change_min_steps,
        relax_mass_change_max_yrs_dt: new_relax_mass_change_max_yrs_dt,
        relax_mass_change_init_mdot: new_relax_mass_change_init_mdot,
        relax_mass_change_final_mdot: new_relax_mass_change_final_mdot,
        relax_initial_r_center: new_relax_initial_r_center,
        dlgr_per_step: new_dlgr_per_step,
        relax_r_center_dt: new_relax_r_center_dt,
        relax_v_center: new_relax_v_center,
        relax_initial_v_center: new_relax_initial_v_center,
        dv_per_step: new_dv_per_step,
        relax_v_center_dt: new_relax_v_center_dt,
        relax_initial_l_center: new_relax_initial_l_center,
        dlgl_per_step: new_dlgl_per_step,
        relax_l_center_dt: new_relax_l_center_dt,
        relax_opacity_factor: new_relax_opacity_factor,
        relax_initial_opacity_factor: new_relax_initial_opacity_factor,
        relax_to_this_opacity_factor: new_relax_to_this_opacity_factor,
        d_opacity_factor: new_d_opacity_factor,
        save_pulse_data_for_model_number: new_save_pulse_data_for_model_number,
        profile_model_number: new_profile_model_number,
        stop_if_this_file_exists: new_stop_if_this_file_exists,
        min_q_for_remove_surface_by_v_surf_div_v_escape: new_min_q_for_remove_surface_by_v_surf_div_v_escape,
        max_q_for_remove_surface_by_v_surf_div_v_escape: new_max_q_for_remove_surface_by_v_surf_div_v_escape,
        remove_surface_at_cell_k: new_remove_surface_at_cell_k,
        remove_initial_surface_at_cell_k: new_remove_initial_surface_at_cell_k,
        remove_center_set_zero_v_center: new_remove_center_set_zero_v_center,
        remove_center_adjust_l_center: new_remove_center_adjust_l_center,
        remove_fallback_at_each_step: new_remove_fallback_at_each_step,
        fallback_check_total_energy: new_fallback_check_total_energy,
        remove_fallback_speed_limit: new_remove_fallback_speed_limit,
        pgstar_flag: new_pgstar_flag,
        mesa_dir: new_mesa_dir,
        history_columns_file: new_history_columns_file,
        profile_columns_file: new_profile_columns_file,
        write_profile_when_terminate: new_write_profile_when_terminate,
        filename_for_profile_when_terminate: new_filename_for_profile_when_terminate,
        profile_starting_model: new_profile_starting_model,
        misc: new_misc,
        set_tsurf_factor: new_set_tsurf_factor,
        set_initial_tsurf_factor: new_set_initial_tsurf_factor,
        set_to_this_tsurf_factor: new_set_to_this_tsurf_factor,
        relax_tsurf_factor: new_relax_tsurf_factor,
        relax_initial_tsurf_factor: new_relax_initial_tsurf_factor,
        relax_to_this_tsurf_factor: new_relax_to_this_tsurf_factor,
        dlogtsurf_factor: new_dlogtsurf_factor,
        t9_weaklib_full_off: new_t9_weaklib_full_off,
        t9_weaklib_full_on: new_t9_weaklib_full_on,
        weaklib_blend_hi_z: new_weaklib_blend_hi_z,
        t9_weaklib_full_off_hi_z: new_t9_weaklib_full_off_hi_z,
        t9_weaklib_full_on_hi_z: new_t9_weaklib_full_on_hi_z,
        set_max_dt_to_frac_lifetime: new_set_max_dt_to_frac_lifetime,
        max_frac_of_lifetime_per_step: new_max_frac_of_lifetime_per_step,
        report_retries: new_report_retries,
        first_model_for_timing: new_first_model_for_timing,
        steps_before_start_timing: new_steps_before_start_timing,
        num_steps_for_garbage_collection: new_num_steps_for_garbage_collection,
        report_garbage_collection: new_report_garbage_collection,
        list_net_reactions: new_list_net_reactions,
        show_net_reactions_info: new_show_net_reactions_info,
        show_net_species_info: new_show_net_species_info,
        show_eqns_and_vars_names: new_show_eqns_and_vars_names,
        do_special_test: new_do_special_test,
        relax_angular_momentum_filename: new_relax_angular_momentum_filename,
        remove_fe_core: new_remove_fe_core,
        remove_initial_fe_core: new_remove_initial_fe_core,
        change_small_net: new_change_small_net,
        change_initial_small_net: new_change_initial_small_net,
        new_small_net_name: new_new_small_net_name,
    } = new;
    diff_bool(*old_create_pre_ms_model, *new_create_pre_ms_model, namelist, "create_pre_ms_model", sub, out);
    diff_f64(*old_pre_ms_t_c, *new_pre_ms_t_c, namelist, "pre_ms_t_c", sub, out);
    diff_f64(*old_pre_ms_guess_rho_c, *new_pre_ms_guess_rho_c, namelist, "pre_ms_guess_rho_c", sub, out);
    diff_f64(*old_pre_ms_d_log10_p, *new_pre_ms_d_log10_p, namelist, "pre_ms_d_log10_p", sub, out);
    diff_f64(*old_pre_ms_log_p_surf_limit, *new_pre_ms_log_p_surf_limit, namelist, "pre_ms_log_p_surf_limit", sub, out);
    diff_f64(*old_pre_ms_log_t_surf_limit, *new_pre_ms_log_t_surf_limit, namelist, "pre_ms_log_t_surf_limit", sub, out);
    diff_f64(*old_pre_ms_log_lum_factor, *new_pre_ms_log_lum_factor, namelist, "pre_ms_log_lum_factor", sub, out);
    diff_isize(*old_pre_ms_relax_num_steps, *new_pre_ms_relax_num_steps, namelist, "pre_ms_relax_num_steps", sub, out);
    diff_bool(*old_pre_ms_relax_to_start_radiative_core, *new_pre_ms_relax_to_start_radiative_core, namelist, "pre_ms_relax_to_start_radiative_core", sub, out);
    diff_isize(*old_pre_ms_min_steps_before_check_radiative_core, *new_pre_ms_min_steps_before_check_radiative_core, namelist, "pre_ms_min_steps_before_check_radiative_core", sub, out);
    diff_f64(*old_pre_ms_check_radiative_core_start, *new_pre_ms_check_radiative_core_start, namelist, "pre_ms_check_radiative_core_start", sub, out);
    diff_f64(*old_pre_ms_check_radiative_core_stop, *new_pre_ms_check_radiative_core_stop, namelist, "pre_ms_check_radiative_core_stop", sub, out);
    diff_f64(*old_pre_ms_check_radiative_core_lnuc_div_l_limit, *new_pre_ms_check_radiative_core_lnuc_div_l_limit, namelist, "pre_ms_check_radiative_core_lnuc_div_l_limit", sub, out);
    diff_f64(*old_pre_ms_check_radiative_core_min_mass, *new_pre_ms_check_radiative_core_min_mass, namelist, "pre_ms_check_radiative_core_min_mass", sub, out);
    diff_bool(*old_create_initial_model, *new_create_initial_model, namelist, "create_initial_model", sub, out);
    diff_f64(*old_radius_in_cm_for_create_initial_model, *new_radius_in_cm_for_create_initial_model, namelist, "radius_in_cm_for_create_initial_model", sub, out);
    diff_f64(*old_mass_in_gm_for_create_initial_model, *new_mass_in_gm_for_create_initial_model, namelist, "mass_in_gm_for_create_initial_model", sub, out);
    diff_f64(*old_center_log_p_1st_try_for_create_initial_model, *new_center_log_p_1st_try_for_create_initial_model, namelist, "center_log_p_1st_try_for_create_initial_model", sub, out);
    diff_f64(*old_entropy_1st_try_for_create_initial_model, *new_entropy_1st_try_for_create_initial_model, namelist, "entropy_1st_try_for_create_initial_model", sub, out);
    diff_isize(*old_max_tries_for_create_initial_model, *new_max_tries_for_create_initial_model, namelist, "max_tries_for_create_initial_model", sub, out);
    diff_f64(*old_abs_e01_tolerance_for_create_initial_model, *new_abs_e01_tolerance_for_create_initial_model, namelist, "abs_e01_tolerance_for_create_initial_model", sub, out);
    diff_f64(*old_abs_e02_tolerance_for_create_initial_model, *new_abs_e02_tolerance_for_create_initial_model, namelist, "abs_e02_tolerance_for_create_initial_model", sub, out);
    diff_isize(*old_initial_model_relax_num_steps, *new_initial_model_relax_num_steps, namelist, "initial_model_relax_num_steps", sub, out);
    diff_f64(*old_initial_model_eps, *new_initial_model_eps, namelist, "initial_model_eps", sub, out);
    diff_bool(*old_dump_missing_metals_into_heaviest, *new_dump_missing_metals_into_heaviest, namelist, "dump_missing_metals_into_heaviest", sub, out);
    diff_bool(*old_use_other_build_initial_model, *new_use_other_build_initial_model, namelist, "use_other_build_initial_model", sub, out);
    diff_bool(*old_create_rsp_model, *new_create_rsp_model, namelist, "create_rsp_model", sub, out);
    diff_bool(*old_load_saved_model, *new_load_saved_model, namelist, "load_saved_model", sub, out);
    diff_string(old_saved_model_name, new_saved_model_name, namelist, "saved_model_name", sub, out);
    diff_bool(*old_save_model_when_terminate, *new_save_model_when_terminate, namelist, "save_model_when_terminate", sub, out);
    diff_bool(*old_astero_just_call_my_extras_check_model, *new_astero_just_call_my_extras_check_model, namelist, "astero_just_call_my_extras_check_model", sub, out);
    diff_string(old_save_model_filename, new_save_model_filename, namelist, "save_model_filename", sub, out);
    diff_isize(*old_save_model_number, *new_save_model_number, namelist, "save_model_number", sub, out);
    diff_bool(*old_save_photo_when_terminate, *new_save_photo_when_terminate, namelist, "save_photo_when_terminate", sub, out);
    diff_string(old_save_photo_filename, new_save_photo_filename, namelist, "save_photo_filename", sub, out);
    diff_isize(*old_save_photo_number, *new_save_photo_number, namelist, "save_photo_number", sub, out);
    diff_bool(*old_save_pulse_data_when_terminate, *new_save_pulse_data_when_terminate, namelist, "save_pulse_data_when_terminate", sub, out);
    diff_bool(*old_show_retry_counts_when_terminate, *new_show_retry_counts_when_terminate, namelist, "show_retry_counts_when_terminate", sub, out);
    diff_bool(*old_show_timestep_limit_counts_when_terminate, *new_show_timestep_limit_counts_when_terminate, namelist, "show_timestep_limit_counts_when_terminate", sub, out);
    diff_bool(*old_show_log_description_at_start, *new_show_log_description_at_start, namelist, "show_log_description_at_start", sub, out);
    diff_bool(*old_pause_before_terminate, *new_pause_before_terminate, namelist, "pause_before_terminate", sub, out);
    diff_string(old_save_pulse_data_filename, new_save_pulse_data_filename, namelist, "save_pulse_data_filename", sub, out);
    diff_string(old_pulse_data_format, new_pulse_data_format, namelist, "pulse_data_format", sub, out);
    diff_bool(*old_save_stella_data_when_terminate, *new_save_stella_data_when_terminate, namelist, "save_stella_data_when_terminate", sub, out);
    diff_string(old_save_stella_data_filename, new_save_stella_data_filename, namelist, "save_stella_data_filename", sub, out);
    diff_string(old_net_name, new_net_name, namelist, "net_name", sub, out);
    diff_bool(*old_change_net, *new_change_net, namelist, "change_net", sub, out);
    diff_bool(*old_change_initial_net, *new_change_initial_net, namelist, "change_initial_net", sub, out);
    diff_string(old_new_net_name, new_new_net_name, namelist, "new_net_name", sub, out);
    diff_bool(*old_auto_extend_net, *new_auto_extend_net, namelist, "auto_extend_net", sub, out);
    diff_bool(*old_adjust_abundances_for_new_isos, *new_adjust_abundances_for_new_isos, namelist, "adjust_abundances_for_new_isos", sub, out);
    diff_bool(*old_enable_adaptive_network, *new_enable_adaptive_network, namelist, "enable_adaptive_network", sub, out);
    diff_f64(*old_min_x_for_keep, *new_min_x_for_keep, namelist, "min_x_for_keep", sub, out);
    diff_f64(*old_min_x_for_n, *new_min_x_for_n, namelist, "min_x_for_n", sub, out);
    diff_f64(*old_min_x_for_add, *new_min_x_for_add, namelist, "min_x_for_add", sub, out);
    diff_f64(*old_max_z_for_add, *new_max_z_for_add, namelist, "max_z_for_add", sub, out);
    diff_f64(*old_max_n_for_add, *new_max_n_for_add, namelist, "max_n_for_add", sub, out);
    diff_f64(*old_max_a_for_add, *new_max_a_for_add, namelist, "max_a_for_add", sub, out);
    diff_string(old_h_he_net, new_h_he_net, namelist, "h_he_net", sub, out);
    diff_string(old_co_net, new_co_net, namelist, "co_net", sub, out);
    diff_string(old_adv_net, new_adv_net, namelist, "adv_net", sub, out);
    diff_usize(*old_num_special_rate_factors, *new_num_special_rate_factors, namelist, "num_special_rate_factors", sub, out);
    diff_slice_string(old_reaction_for_special_factor.as_slice(), new_reaction_for_special_factor.as_slice(), namelist, "reaction_for_special_factor", out);
    diff_slice_f64(old_special_rate_factor.as_slice(), new_special_rate_factor.as_slice(), namelist, "special_rate_factor", out);
    diff_slice_string(old_filename_of_special_rate.as_slice(), new_filename_of_special_rate.as_slice(), namelist, "filename_of_special_rate", out);
    diff_bool(*old_use_3a_fl87, *new_use_3a_fl87, namelist, "use_3a_fl87", sub, out);
    diff_bool(*old_use_suzuki_weak_rates, *new_use_suzuki_weak_rates, namelist, "use_suzuki_weak_rates", sub, out);
    diff_bool(*old_use_special_weak_rates, *new_use_special_weak_rates, namelist, "use_special_weak_rates", sub, out);
    diff_string(old_special_weak_states_file, new_special_weak_states_file, namelist, "special_weak_states_file", sub, out);
    diff_string(old_special_weak_transitions_file, new_special_weak_transitions_file, namelist, "special_weak_transitions_file", sub, out);
    diff_string(old_ion_coulomb_corrections, new_ion_coulomb_corrections, namelist, "ion_coulomb_corrections", sub, out);
    diff_string(old_electron_coulomb_corrections, new_electron_coulomb_corrections, namelist, "electron_coulomb_corrections", sub, out);
    diff_string(old_rate_tables_dir, new_rate_tables_dir, namelist, "rate_tables_dir", sub, out);
    diff_string(old_rate_cache_suffix, new_rate_cache_suffix, namelist, "rate_cache_suffix", sub, out);
    diff_bool(*old_change_v_flag, *new_change_v_flag, namelist, "change_v_flag", sub, out);
    diff_bool(*old_change_initial_v_flag, *new_change_initial_v_flag, namelist, "change_initial_v_flag", sub, out);
    diff_bool(*old_new_v_flag, *new_new_v_flag, namelist, "new_v_flag", sub, out);
    diff_bool(*old_change_u_flag, *new_change_u_flag, namelist, "change_u_flag", sub, out);
    diff_bool(*old_change_initial_u_flag, *new_change_initial_u_flag, namelist, "change_initial_u_flag", sub, out);
    diff_bool(*old_new_u_flag, *new_new_u_flag, namelist, "new_u_flag", sub, out);
    diff_bool(*old_change_rotation_flag, *new_change_rotation_flag, namelist, "change_rotation_flag", sub, out);
    diff_bool(*old_change_initial_rotation_flag, *new_change_initial_rotation_flag, namelist, "change_initial_rotation_flag", sub, out);
    diff_bool(*old_new_rotation_flag, *new_new_rotation_flag, namelist, "new_rotation_flag", sub, out);
    diff_bool(*old_change_d_omega_flag, *new_change_d_omega_flag, namelist, "change_d_omega_flag", sub, out);
    diff_bool(*old_change_initial_d_omega_flag, *new_change_initial_d_omega_flag, namelist, "change_initial_d_omega_flag", sub, out);
    diff_bool(*old_new_d_omega_flag, *new_new_d_omega_flag, namelist, "new_d_omega_flag", sub, out);
    diff_bool(*old_change_am_nu_rot_flag, *new_change_am_nu_rot_flag, namelist, "change_am_nu_rot_flag", sub, out);
    diff_bool(*old_change_initial_am_nu_rot_flag, *new_change_initial_am_nu_rot_flag, namelist, "change_initial_am_nu_rot_flag", sub, out);
    diff_bool(*old_new_am_nu_rot_flag, *new_new_am_nu_rot_flag, namelist, "new_am_nu_rot_flag", sub, out);
    diff_bool(*old_use_d_omega_for_am_nu_rot, *new_use_d_omega_for_am_nu_rot, namelist, "use_d_omega_for_am_nu_rot", sub, out);
    diff_bool(*old_set_omega, *new_set_omega, namelist, "set_omega", sub, out);
    diff_bool(*old_set_initial_omega, *new_set_initial_omega, namelist, "set_initial_omega", sub, out);
    diff_f64(*old_new_omega, *new_new_omega, namelist, "new_omega", sub, out);
    diff_bool(*old_set_omega_div_omega_crit, *new_set_omega_div_omega_crit, namelist, "set_omega_div_omega_crit", sub, out);
    diff_bool(*old_set_initial_omega_div_omega_crit, *new_set_initial_omega_div_omega_crit, namelist, "set_initial_omega_div_omega_crit", sub, out);
    diff_f64(*old_new_omega_div_omega_crit, *new_new_omega_div_omega_crit, namelist, "new_omega_div_omega_crit", sub, out);
    diff_bool(*old_set_surface_rotation_v, *new_set_surface_rotation_v, namelist, "set_surface_rotation_v", sub, out);
    diff_bool(*old_set_initial_surface_rotation_v, *new_set_initial_surface_rotation_v, namelist, "set_initial_surface_rotation_v", sub, out);
    diff_f64(*old_new_surface_rotation_v, *new_new_surface_rotation_v, namelist, "new_surface_rotation_v", sub, out);
    diff_bool(*old_relax_omega, *new_relax_omega, namelist, "relax_omega", sub, out);
    diff_bool(*old_relax_initial_omega, *new_relax_initial_omega, namelist, "relax_initial_omega", sub, out);
    diff_bool(*old_relax_omega_div_omega_crit, *new_relax_omega_div_omega_crit, namelist, "relax_omega_div_omega_crit", sub, out);
    diff_bool(*old_relax_initial_omega_div_omega_crit, *new_relax_initial_omega_div_omega_crit, namelist, "relax_initial_omega_div_omega_crit", sub, out);
    diff_bool(*old_relax_surface_rotation_v, *new_relax_surface_rotation_v, namelist, "relax_surface_rotation_v", sub, out);
    diff_bool(*old_relax_initial_surface_rotation_v, *new_relax_initial_surface_rotation_v, namelist, "relax_initial_surface_rotation_v", sub, out);
    diff_isize(*old_num_steps_to_relax_rotation, *new_num_steps_to_relax_rotation, namelist, "num_steps_to_relax_rotation", sub, out);
    diff_f64(*old_relax_omega_max_yrs_dt, *new_relax_omega_max_yrs_dt, namelist, "relax_omega_max_yrs_dt", sub, out);
    diff_isize(*old_set_near_zams_omega_steps, *new_set_near_zams_omega_steps, namelist, "set_near_zams_omega_steps", sub, out);
    diff_isize(*old_set_near_zams_omega_div_omega_crit_steps, *new_set_near_zams_omega_div_omega_crit_steps, namelist, "set_near_zams_omega_div_omega_crit_steps", sub, out);
    diff_isize(*old_set_near_zams_surface_rotation_v_steps, *new_set_near_zams_surface_rotation_v_steps, namelist, "set_near_zams_surface_rotation_v_steps", sub, out);
    diff_isize(*old_set_omega_step_limit, *new_set_omega_step_limit, namelist, "set_omega_step_limit", sub, out);
    diff_isize(*old_set_omega_div_omega_crit_step_limit, *new_set_omega_div_omega_crit_step_limit, namelist, "set_omega_div_omega_crit_step_limit", sub, out);
    diff_isize(*old_set_surf_rotation_v_step_limit, *new_set_surf_rotation_v_step_limit, namelist, "set_surf_rotation_v_step_limit", sub, out);
    diff_bool(*old_near_zams_relax_omega, *new_near_zams_relax_omega, namelist, "near_zams_relax_omega", sub, out);
    diff_bool(*old_near_zams_relax_omega_div_omega_crit, *new_near_zams_relax_omega_div_omega_crit, namelist, "near_zams_relax_omega_div_omega_crit", sub, out);
    diff_bool(*old_near_zams_relax_initial_surface_rotation_v, *new_near_zams_relax_initial_surface_rotation_v, namelist, "near_zams_relax_initial_surface_rotation_v", sub, out);
    diff_bool(*old_adjust_tau_factor_to_surf_density, *new_adjust_tau_factor_to_surf_density, namelist, "adjust_tau_factor_to_surf_density", sub, out);
    diff_f64(*old_base_for_adjust_tau_factor_to_surf_density, *new_base_for_adjust_tau_factor_to_surf_density, namelist, "base_for_adjust_tau_factor_to_surf_density", sub, out);
    diff_f64(*old_set_tau_factor_after_core_he_burn, *new_set_tau_factor_after_core_he_burn, namelist, "set_tau_factor_after_core_he_burn", sub, out);
    diff_f64(*old_set_tau_factor_after_core_c_burn, *new_set_tau_factor_after_core_c_burn, namelist, "set_tau_factor_after_core_c_burn", sub, out);
    diff_f64(*old_relax_tau_factor_after_core_he_burn, *new_relax_tau_factor_after_core_he_burn, namelist, "relax_tau_factor_after_core_he_burn", sub, out);
    diff_f64(*old_relax_tau_factor_after_core_c_burn, *new_relax_tau_factor_after_core_c_burn, namelist, "relax_tau_factor_after_core_c_burn", sub, out);
    diff_bool(*old_set_initial_age, *new_set_initial_age, namelist, "set_initial_age", sub, out);
    diff_f64(*old_initial_age, *new_initial_age, namelist, "initial_age", sub, out);
    diff_bool(*old_set_initial_model_number, *new_set_initial_model_number, namelist, "set_initial_model_number", sub, out);
    diff_usize(*old_initial_model_number, *new_initial_model_number, namelist, "initial_model_number", sub, out);
    diff_bool(*old_set_initial_number_retries, *new_set_initial_number_retries, namelist, "set_initial_number_retries", sub, out);
    diff_usize(*old_initial_number_retries, *new_initial_number_retries, namelist, "initial_number_retries", sub, out);
    diff_bool(*old_set_initial_dt, *new_set_initial_dt, namelist, "set_initial_dt", sub, out);
    diff_bool(*old_limit_initial_dt, *new_limit_initial_dt, namelist, "limit_initial_dt", sub, out);
    diff_f64(*old_years_for_initial_dt, *new_years_for_initial_dt, namelist, "years_for_initial_dt", sub, out);
    diff_f64(*old_seconds_for_initial_dt, *new_seconds_for_initial_dt, namelist, "seconds_for_initial_dt", sub, out);
    diff_bool(*old_set_initial_cumulative_energy_error, *new_set_initial_cumulative_energy_error, namelist, "set_initial_cumulative_energy_error", sub, out);
    diff_bool(*old_set_cumulative_energy_error, *new_set_cumulative_energy_error, namelist, "set_cumulative_energy_error", sub, out);
    diff_i64(*old_set_cumulative_energy_error_at_step, *new_set_cumulative_energy_error_at_step, namelist, "set_cumulative_energy_error_at_step", sub, out);
    diff_f64(*old_set_cumulative_energy_error_each_step_if_age_less_than, *new_set_cumulative_energy_error_each_step_if_age_less_than, namelist, "set_cumulative_energy_error_each_step_if_age_less_than", sub, out);
    diff_f64(*old_new_cumulative_energy_error, *new_new_cumulative_energy_error, namelist, "new_cumulative_energy_error", sub, out);
    diff_bool(*old_set_cumulative_energy_error_each_relax, *new_set_cumulative_energy_error_each_relax, namelist, "set_cumulative_energy_error_each_relax", sub, out);
    diff_bool(*old_set_uniform_initial_composition, *new_set_uniform_initial_composition, namelist, "set_uniform_initial_composition", sub, out);
    diff_f64(*old_initial_h1, *new_initial_h1, namelist, "initial_h1", sub, out);
    diff_f64(*old_initial_h2, *new_initial_h2, namelist, "initial_h2", sub, out);
    diff_f64(*old_initial_he3, *new_initial_he3, namelist, "initial_he3", sub, out);
    diff_f64(*old_initial_he4, *new_initial_he4, namelist, "initial_he4", sub, out);
    diff_i32(*old_initial_zfracs, *new_initial_zfracs, namelist, "initial_zfracs", sub, out);
    diff_bool(*old_relax_mass, *new_relax_mass, namelist, "relax_mass", sub, out);
    diff_bool(*old_relax_initial_mass, *new_relax_initial_mass, namelist, "relax_initial_mass", sub, out);
    diff_bool(*old_relax_mass_scale, *new_relax_mass_scale, namelist, "relax_mass_scale", sub, out);
    diff_bool(*old_relax_initial_mass_scale, *new_relax_initial_mass_scale, namelist, "relax_initial_mass_scale", sub, out);
    diff_f64(*old_new_mass, *new_new_mass, namelist, "new_mass", sub, out);
    diff_f64(*old_lg_max_abs_mdot, *new_lg_max_abs_mdot, namelist, "lg_max_abs_mdot", sub, out);
    diff_f64(*old_dlgm_per_step, *new_dlgm_per_step, namelist, "dlgm_per_step", sub, out);
    diff_f64(*old_change_mass_years_for_dt, *new_change_mass_years_for_dt, namelist, "change_mass_years_for_dt", sub, out);
    diff_bool(*old_relax_z, *new_relax_z, namelist, "relax_z", sub, out);
    diff_bool(*old_relax_initial_z, *new_relax_initial_z, namelist, "relax_initial_z", sub, out);
    diff_bool(*old_change_z, *new_change_z, namelist, "change_z", sub, out);
    diff_bool(*old_change_initial_z, *new_change_initial_z, namelist, "change_initial_z", sub, out);
    diff_f64(*old_relax_z_minq, *new_relax_z_minq, namelist, "relax_z_minq", sub, out);
    diff_f64(*old_relax_z_maxq, *new_relax_z_maxq, namelist, "relax_z_maxq", sub, out);
    diff_f64(*old_new_z, *new_new_z, namelist, "new_z", sub, out);
    diff_bool(*old_relax_y, *new_relax_y, namelist, "relax_y", sub, out);
    diff_bool(*old_relax_initial_y, *new_relax_initial_y, namelist, "relax_initial_y", sub, out);
    diff_bool(*old_change_y, *new_change_y, namelist, "change_y", sub, out);
    diff_bool(*old_change_initial_y, *new_change_initial_y, namelist, "change_initial_y", sub, out);
    diff_f64(*old_relax_y_minq, *new_relax_y_minq, namelist, "relax_y_minq", sub, out);
    diff_f64(*old_relax_y_maxq, *new_relax_y_maxq, namelist, "relax_y_maxq", sub, out);
    diff_f64(*old_new_y, *new_new_y, namelist, "new_y", sub, out);
    diff_bool(*old_relax_initial_composition, *new_relax_initial_composition, namelist, "relax_initial_composition", sub, out);
    diff_usize(*old_num_steps_to_relax_composition, *new_num_steps_to_relax_composition, namelist, "num_steps_to_relax_composition", sub, out);
    diff_string(old_relax_composition_filename, new_relax_composition_filename, namelist, "relax_composition_filename", sub, out);
    diff_f64(*old_timescale_for_relax_composition, *new_timescale_for_relax_composition, namelist, "timescale_for_relax_composition", sub, out);
    diff_bool(*old_set_tau_factor, *new_set_tau_factor, namelist, "set_tau_factor", sub, out);
    diff_bool(*old_set_initial_tau_factor, *new_set_initial_tau_factor, namelist, "set_initial_tau_factor", sub, out);
    diff_f64(*old_set_to_this_tau_factor, *new_set_to_this_tau_factor, namelist, "set_to_this_tau_factor", sub, out);
    diff_bool(*old_relax_tau_factor, *new_relax_tau_factor, namelist, "relax_tau_factor", sub, out);
    diff_bool(*old_relax_initial_tau_factor, *new_relax_initial_tau_factor, namelist, "relax_initial_tau_factor", sub, out);
    diff_f64(*old_relax_to_this_tau_factor, *new_relax_to_this_tau_factor, namelist, "relax_to_this_tau_factor", sub, out);
    diff_f64(*old_dlogtau_factor, *new_dlogtau_factor, namelist, "dlogtau_factor", sub, out);
    diff_bool(*old_relax_core, *new_relax_core, namelist, "relax_core", sub, out);
    diff_bool(*old_relax_initial_core, *new_relax_initial_core, namelist, "relax_initial_core", sub, out);
    diff_bool(*old_relax_m_center, *new_relax_m_center, namelist, "relax_m_center", sub, out);
    diff_bool(*old_relax_initial_m_center, *new_relax_initial_m_center, namelist, "relax_initial_m_center", sub, out);
    diff_f64(*old_new_core_mass, *new_new_core_mass, namelist, "new_core_mass", sub, out);
    diff_f64(*old_dlg_core_mass_per_step, *new_dlg_core_mass_per_step, namelist, "dlg_core_mass_per_step", sub, out);
    diff_f64(*old_relax_core_years_for_dt, *new_relax_core_years_for_dt, namelist, "relax_core_years_for_dt", sub, out);
    diff_f64(*old_relax_m_center_dt, *new_relax_m_center_dt, namelist, "relax_m_center_dt", sub, out);
    diff_f64(*old_core_avg_rho, *new_core_avg_rho, namelist, "core_avg_rho", sub, out);
    diff_f64(*old_core_avg_eps, *new_core_avg_eps, namelist, "core_avg_eps", sub, out);
    diff_bool(*old_relax_r_center, *new_relax_r_center, namelist, "relax_r_center", sub, out);
    diff_f64(*old_new_r_center, *new_new_r_center, namelist, "new_r_center", sub, out);
    diff_bool(*old_relax_l_center, *new_relax_l_center, namelist, "relax_l_center", sub, out);
    diff_f64(*old_new_l_center, *new_new_l_center, namelist, "new_l_center", sub, out);
    diff_bool(*old_relax_irradiation, *new_relax_irradiation, namelist, "relax_irradiation", sub, out);
    diff_bool(*old_relax_initial_irradiation, *new_relax_initial_irradiation, namelist, "relax_initial_irradiation", sub, out);
    diff_i64(*old_relax_irradiation_min_steps, *new_relax_irradiation_min_steps, namelist, "relax_irradiation_min_steps", sub, out);
    diff_f64(*old_relax_irradiation_max_yrs_dt, *new_relax_irradiation_max_yrs_dt, namelist, "relax_irradiation_max_yrs_dt", sub, out);
    diff_f64(*old_new_irradiation_flux, *new_new_irradiation_flux, namelist, "new_irradiation_flux", sub, out);
    diff_f64(*old_column_depth_for_irradiation, *new_column_depth_for_irradiation, namelist, "column_depth_for_irradiation", sub, out);
    diff_bool(*old_relax_initial_to_xaccrete, *new_relax_initial_to_xaccrete, namelist, "relax_initial_to_xaccrete", sub, out);
    diff_bool(*old_relax_initial_mass_to_remove_h_env, *new_relax_initial_mass_to_remove_h_env, namelist, "relax_initial_mass_to_remove_h_env", sub, out);
    diff_bool(*old_relax_mass_to_remove_h_env, *new_relax_mass_to_remove_h_env, namelist, "relax_mass_to_remove_h_env", sub, out);
    diff_f64(*old_extra_mass_retained_by_remove_h_env, *new_extra_mass_retained_by_remove_h_env, namelist, "extra_mass_retained_by_remove_h_env", sub, out);
    diff_bool(*old_remove_surface_by_relax_to_star_cut, *new_remove_surface_by_relax_to_star_cut, namelist, "remove_surface_by_relax_to_star_cut", sub, out);
    diff_bool(*old_remove_surface_do_jrot, *new_remove_surface_do_jrot, namelist, "remove_surface_do_jrot", sub, out);
    diff_bool(*old_remove_surface_do_entropy, *new_remove_surface_do_entropy, namelist, "remove_surface_do_entropy", sub, out);
    diff_bool(*old_remove_surface_turn_off_energy_sources_and_sinks, *new_remove_surface_turn_off_energy_sources_and_sinks, namelist, "remove_surface_turn_off_energy_sources_and_sinks", sub, out);
    diff_bool(*old_set_v_center, *new_set_v_center, namelist, "set_v_center", sub, out);
    diff_bool(*old_set_initial_v_center, *new_set_initial_v_center, namelist, "set_initial_v_center", sub, out);
    diff_f64(*old_new_v_center, *new_new_v_center, namelist, "new_v_center", sub, out);
    diff_bool(*old_set_l_center, *new_set_l_center, namelist, "set_l_center", sub, out);
    diff_bool(*old_set_initial_l_center, *new_set_initial_l_center, namelist, "set_initial_l_center", sub, out);
    diff_bool(*old_set_irradiation, *new_set_irradiation, namelist, "set_irradiation", sub, out);
    diff_bool(*old_set_initial_irradiation, *new_set_initial_irradiation, namelist, "set_initial_irradiation", sub, out);
    diff_f64(*old_set_to_this_irrad_flux, *new_set_to_this_irrad_flux, namelist, "set_to_this_irrad_flux", sub, out);
    diff_bool(*old_relax_initial_angular_momentum, *new_relax_initial_angular_momentum, namelist, "relax_initial_angular_momentum", sub, out);
    diff_bool(*old_relax_initial_entropy, *new_relax_initial_entropy, namelist, "relax_initial_entropy", sub, out);
    diff_string(old_relax_entropy_filename, new_relax_entropy_filename, namelist, "relax_entropy_filename", sub, out);
    diff_string(old_get_entropy_for_relax_from_eos, new_get_entropy_for_relax_from_eos, namelist, "get_entropy_for_relax_from_eos", sub, out);
    diff_usize(*old_max_steps_to_relax_entropy, *new_max_steps_to_relax_entropy, namelist, "max_steps_to_relax_entropy", sub, out);
    diff_f64(*old_timescale_for_relax_entropy, *new_timescale_for_relax_entropy, namelist, "timescale_for_relax_entropy", sub, out);
    diff_f64(*old_max_dt_for_relax_entropy, *new_max_dt_for_relax_entropy, namelist, "max_dt_for_relax_entropy", sub, out);
    diff_f64(*old_num_timescales_for_relax_entropy, *new_num_timescales_for_relax_entropy, namelist, "num_timescales_for_relax_entropy", sub, out);
    diff_usize(*old_max_steps_to_relax_angular_momentum, *new_max_steps_to_relax_angular_momentum, namelist, "max_steps_to_relax_angular_momentum", sub, out);
    diff_f64(*old_timescale_for_relax_angular_momentum, *new_timescale_for_relax_angular_momentum, namelist, "timescale_for_relax_angular_momentum", sub, out);
    diff_f64(*old_max_dt_for_relax_angular_momentum, *new_max_dt_for_relax_angular_momentum, namelist, "max_dt_for_relax_angular_momentum", sub, out);
    diff_f64(*old_num_timescales_for_relax_angular_momentum, *new_num_timescales_for_relax_angular_momentum, namelist, "num_timescales_for_relax_angular_momentum", sub, out);
    diff_bool(*old_relax_angular_momentum_constant_omega_center, *new_relax_angular_momentum_constant_omega_center, namelist, "relax_angular_momentum_constant_omega_center", sub, out);
    diff_bool(*old_change_rti_flag, *new_change_rti_flag, namelist, "change_rti_flag", sub, out);
    diff_bool(*old_change_initial_rti_flag, *new_change_initial_rti_flag, namelist, "change_initial_rti_flag", sub, out);
    diff_bool(*old_new_rti_flag, *new_new_rti_flag, namelist, "new_rti_flag", sub, out);
    diff_bool(*old_change_w_div_wc_flag, *new_change_w_div_wc_flag, namelist, "change_w_div_wc_flag", sub, out);
    diff_bool(*old_change_initial_w_div_wc_flag, *new_change_initial_w_div_wc_flag, namelist, "change_initial_w_div_wc_flag", sub, out);
    diff_bool(*old_new_w_div_wc_flag, *new_new_w_div_wc_flag, namelist, "new_w_div_wc_flag", sub, out);
    diff_bool(*old_change_j_rot_flag, *new_change_j_rot_flag, namelist, "change_j_rot_flag", sub, out);
    diff_bool(*old_change_initial_j_rot_flag, *new_change_initial_j_rot_flag, namelist, "change_initial_j_rot_flag", sub, out);
    diff_bool(*old_new_j_rot_flag, *new_new_j_rot_flag, namelist, "new_j_rot_flag", sub, out);
    diff_bool(*old_use_w_div_wc_flag_with_rotation, *new_use_w_div_wc_flag_with_rotation, namelist, "use_w_div_wc_flag_with_rotation", sub, out);
    diff_bool(*old_use_j_rot_flag_with_rotation, *new_use_j_rot_flag_with_rotation, namelist, "use_j_rot_flag_with_rotation", sub, out);
    diff_slice_string(old_required_termination_code_string.as_slice(), new_required_termination_code_string.as_slice(), namelist, "required_termination_code_string", out);
    diff_isize(*old_steps_to_take_before_terminate, *new_steps_to_take_before_terminate, namelist, "steps_to_take_before_terminate", sub, out);
    diff_f64(*old_remove_initial_center_by_temperature, *new_remove_initial_center_by_temperature, namelist, "remove_initial_center_by_temperature", sub, out);
    diff_f64(*old_remove_initial_center_by_entropy, *new_remove_initial_center_by_entropy, namelist, "remove_initial_center_by_entropy", sub, out);
    diff_f64(*old_remove_center_by_entropy, *new_remove_center_by_entropy, namelist, "remove_center_by_entropy", sub, out);
    diff_f64(*old_remove_center_by_temperature, *new_remove_center_by_temperature, namelist, "remove_center_by_temperature", sub, out);
    diff_f64(*old_remove_center_by_mass_fraction_q, *new_remove_center_by_mass_fraction_q, namelist, "remove_center_by_mass_fraction_q", sub, out);
    diff_f64(*old_remove_center_by_delta_mass_gm, *new_remove_center_by_delta_mass_gm, namelist, "remove_center_by_delta_mass_gm", sub, out);
    diff_f64(*old_remove_center_by_delta_mass_msun, *new_remove_center_by_delta_mass_msun, namelist, "remove_center_by_delta_mass_msun", sub, out);
    diff_f64(*old_remove_center_by_mass_gm, *new_remove_center_by_mass_gm, namelist, "remove_center_by_mass_gm", sub, out);
    diff_f64(*old_remove_center_by_mass_msun, *new_remove_center_by_mass_msun, namelist, "remove_center_by_mass_msun", sub, out);
    diff_f64(*old_remove_center_by_radius_cm, *new_remove_center_by_radius_cm, namelist, "remove_center_by_radius_cm", sub, out);
    diff_f64(*old_remove_center_by_radius_rsun, *new_remove_center_by_radius_rsun, namelist, "remove_center_by_radius_rsun", sub, out);
    diff_f64(*old_remove_center_by_he4, *new_remove_center_by_he4, namelist, "remove_center_by_he4", sub, out);
    diff_f64(*old_remove_center_by_c12_o16, *new_remove_center_by_c12_o16, namelist, "remove_center_by_c12_o16", sub, out);
    diff_f64(*old_remove_center_by_si28, *new_remove_center_by_si28, namelist, "remove_center_by_si28", sub, out);
    diff_f64(*old_remove_center_by_ye, *new_remove_center_by_ye, namelist, "remove_center_by_ye", sub, out);
    diff_f64(*old_remove_center_by_infall_kms, *new_remove_center_by_infall_kms, namelist, "remove_center_by_infall_kms", sub, out);
    diff_f64(*old_remove_center_to_reduce_co56_ni56, *new_remove_center_to_reduce_co56_ni56, namelist, "remove_center_to_reduce_co56_ni56", sub, out);
    diff_f64(*old_remove_initial_center_by_mass_fraction_q, *new_remove_initial_center_by_mass_fraction_q, namelist, "remove_initial_center_by_mass_fraction_q", sub, out);
    diff_f64(*old_remove_initial_center_by_delta_mass_gm, *new_remove_initial_center_by_delta_mass_gm, namelist, "remove_initial_center_by_delta_mass_gm", sub, out);
    diff_f64(*old_remove_initial_center_by_delta_mass_msun, *new_remove_initial_center_by_delta_mass_msun, namelist, "remove_initial_center_by_delta_mass_msun", sub, out);
    diff_f64(*old_remove_initial_center_by_mass_gm, *new_remove_initial_center_by_mass_gm, namelist, "remove_initial_center_by_mass_gm", sub, out);
    diff_f64(*old_remove_initial_center_by_mass_msun, *new_remove_initial_center_by_mass_msun, namelist, "remove_initial_center_by_mass_msun", sub, out);
    diff_f64(*old_remove_initial_center_by_radius_cm, *new_remove_initial_center_by_radius_cm, namelist, "remove_initial_center_by_radius_cm", sub, out);
    diff_f64(*old_remove_initial_center_by_radius_rsun, *new_remove_initial_center_by_radius_rsun, namelist, "remove_initial_center_by_radius_rsun", sub, out);
    diff_f64(*old_remove_initial_center_by_he4, *new_remove_initial_center_by_he4, namelist, "remove_initial_center_by_he4", sub, out);
    diff_f64(*old_remove_initial_center_by_c12_o16, *new_remove_initial_center_by_c12_o16, namelist, "remove_initial_center_by_c12_o16", sub, out);
    diff_f64(*old_remove_initial_center_by_si28, *new_remove_initial_center_by_si28, namelist, "remove_initial_center_by_si28", sub, out);
    diff_f64(*old_remove_initial_center_by_ye, *new_remove_initial_center_by_ye, namelist, "remove_initial_center_by_ye", sub, out);
    diff_f64(*old_remove_initial_center_by_infall_kms, *new_remove_initial_center_by_infall_kms, namelist, "remove_initial_center_by_infall_kms", sub, out);
    diff_f64(*old_remove_initial_center_to_reduce_co56_ni56, *new_remove_initial_center_to_reduce_co56_ni56, namelist, "remove_initial_center_to_reduce_co56_ni56", sub, out);
    diff_i64(*old_remove_center_at_cell_k, *new_remove_center_at_cell_k, namelist, "remove_center_at_cell_k", sub, out);
    diff_i64(*old_remove_initial_center_at_cell_k, *new_remove_initial_center_at_cell_k, namelist, "remove_initial_center_at_cell_k", sub, out);
    diff_bool(*old_remove_center_at_inner_max_abs_v, *new_remove_center_at_inner_max_abs_v, namelist, "remove_center_at_inner_max_abs_v", sub, out);
    diff_bool(*old_remove_initial_center_at_inner_max_abs_v, *new_remove_initial_center_at_inner_max_abs_v, namelist, "remove_initial_center_at_inner_max_abs_v", sub, out);
    diff_f64(*old_remove_surface_at_he_core_boundary, *new_remove_surface_at_he_core_boundary, namelist, "remove_surface_at_he_core_boundary", sub, out);
    diff_f64(*old_remove_surface_by_optical_depth, *new_remove_surface_by_optical_depth, namelist, "remove_surface_by_optical_depth", sub, out);
    diff_f64(*old_remove_surface_by_density, *new_remove_surface_by_density, namelist, "remove_surface_by_density", sub, out);
    diff_f64(*old_remove_surface_by_pressure, *new_remove_surface_by_pressure, namelist, "remove_surface_by_pressure", sub, out);
    diff_f64(*old_remove_surface_by_mass_fraction_q, *new_remove_surface_by_mass_fraction_q, namelist, "remove_surface_by_mass_fraction_q", sub, out);
    diff_f64(*old_remove_surface_by_mass_gm, *new_remove_surface_by_mass_gm, namelist, "remove_surface_by_mass_gm", sub, out);
    diff_f64(*old_remove_surface_by_mass_msun, *new_remove_surface_by_mass_msun, namelist, "remove_surface_by_mass_msun", sub, out);
    diff_f64(*old_remove_surface_by_radius_cm, *new_remove_surface_by_radius_cm, namelist, "remove_surface_by_radius_cm", sub, out);
    diff_f64(*old_remove_surface_by_radius_rsun, *new_remove_surface_by_radius_rsun, namelist, "remove_surface_by_radius_rsun", sub, out);
    diff_f64(*old_remove_surface_by_v_surf_km_s, *new_remove_surface_by_v_surf_km_s, namelist, "remove_surface_by_v_surf_km_s", sub, out);
    diff_f64(*old_remove_surface_by_v_surf_div_cs, *new_remove_surface_by_v_surf_div_cs, namelist, "remove_surface_by_v_surf_div_cs", sub, out);
    diff_f64(*old_remove_surface_by_v_surf_div_v_escape, *new_remove_surface_by_v_surf_div_v_escape, namelist, "remove_surface_by_v_surf_div_v_escape", sub, out);
    diff_f64(*old_remove_initial_surface_at_he_core_boundary, *new_remove_initial_surface_at_he_core_boundary, namelist, "remove_initial_surface_at_he_core_boundary", sub, out);
    diff_f64(*old_remove_initial_surface_by_optical_depth, *new_remove_initial_surface_by_optical_depth, namelist, "remove_initial_surface_by_optical_depth", sub, out);
    diff_f64(*old_remove_initial_surface_by_density, *new_remove_initial_surface_by_density, namelist, "remove_initial_surface_by_density", sub, out);
    diff_f64(*old_remove_initial_surface_by_pressure, *new_remove_initial_surface_by_pressure, namelist, "remove_initial_surface_by_pressure", sub, out);
    diff_f64(*old_remove_initial_surface_by_mass_fraction_q, *new_remove_initial_surface_by_mass_fraction_q, namelist, "remove_initial_surface_by_mass_fraction_q", sub, out);
    diff_f64(*old_remove_initial_surface_by_mass_gm, *new_remove_initial_surface_by_mass_gm, namelist, "remove_initial_surface_by_mass_gm", sub, out);
    diff_f64(*old_remove_initial_surface_by_mass_msun, *new_remove_initial_surface_by_mass_msun, namelist, "remove_initial_surface_by_mass_msun", sub, out);
    diff_f64(*old_remove_initial_surface_by_radius_cm, *new_remove_initial_surface_by_radius_cm, namelist, "remove_initial_surface_by_radius_cm", sub, out);
    diff_f64(*old_remove_initial_surface_by_radius_rsun, *new_remove_initial_surface_by_radius_rsun, namelist, "remove_initial_surface_by_radius_rsun", sub, out);
    diff_f64(*old_remove_initial_surface_by_v_surf_km_s, *new_remove_initial_surface_by_v_surf_km_s, namelist, "remove_initial_surface_by_v_surf_km_s", sub, out);
    diff_f64(*old_remove_initial_surface_by_v_surf_div_cs, *new_remove_initial_surface_by_v_surf_div_cs, namelist, "remove_initial_surface_by_v_surf_div_cs", sub, out);
    diff_f64(*old_remove_initial_surface_by_v_surf_div_v_escape, *new_remove_initial_surface_by_v_surf_div_v_escape, namelist, "remove_initial_surface_by_v_surf_div_v_escape", sub, out);
    diff_bool(*old_set_to_xa_for_accretion, *new_set_to_xa_for_accretion, namelist, "set_to_xa_for_accretion", sub, out);
    diff_bool(*old_set_initial_to_xa_for_accretion, *new_set_initial_to_xa_for_accretion, namelist, "set_initial_to_xa_for_accretion", sub, out);
    diff_i64(*old_set_nzlo, *new_set_nzlo, namelist, "set_nzlo", sub, out);
    diff_i64(*old_set_nzhi, *new_set_nzhi, namelist, "set_nzhi", sub, out);
    diff_bool(*old_set_uniform_xa_from_file, *new_set_uniform_xa_from_file, namelist, "set_uniform_xa_from_file", sub, out);
    diff_bool(*old_set_uniform_initial_xa_from_file, *new_set_uniform_initial_xa_from_file, namelist, "set_uniform_initial_xa_from_file", sub, out);
    diff_string(old_file_for_uniform_xa, new_file_for_uniform_xa, namelist, "file_for_uniform_xa", sub, out);
    diff_bool(*old_mix_section, *new_mix_section, namelist, "mix_section", sub, out);
    diff_bool(*old_mix_initial_section, *new_mix_initial_section, namelist, "mix_initial_section", sub, out);
    diff_i64(*old_mix_section_nzlo, *new_mix_section_nzlo, namelist, "mix_section_nzlo", sub, out);
    diff_i64(*old_mix_section_nzhi, *new_mix_section_nzhi, namelist, "mix_section_nzhi", sub, out);
    diff_f64(*old_mix_envelope_down_to_t, *new_mix_envelope_down_to_t, namelist, "mix_envelope_down_to_t", sub, out);
    diff_f64(*old_mix_initial_envelope_down_to_t, *new_mix_initial_envelope_down_to_t, namelist, "mix_initial_envelope_down_to_t", sub, out);
    diff_bool(*old_zero_alpha_rti, *new_zero_alpha_rti, namelist, "zero_alpha_rti", sub, out);
    diff_bool(*old_zero_initial_alpha_rti, *new_zero_initial_alpha_rti, namelist, "zero_initial_alpha_rti", sub, out);
    diff_bool(*old_set_abundance, *new_set_abundance, namelist, "set_abundance", sub, out);
    diff_bool(*old_set_initial_abundance, *new_set_initial_abundance, namelist, "set_initial_abundance", sub, out);
    diff_string(old_chem_name, new_chem_name, namelist, "chem_name", sub, out);
    diff_f64(*old_new_frac, *new_new_frac, namelist, "new_frac", sub, out);
    diff_i64(*old_set_abundance_nzlo, *new_set_abundance_nzlo, namelist, "set_abundance_nzlo", sub, out);
    diff_i64(*old_set_abundance_nzhi, *new_set_abundance_nzhi, namelist, "set_abundance_nzhi", sub, out);
    diff_bool(*old_replace_element, *new_replace_element, namelist, "replace_element", sub, out);
    diff_bool(*old_replace_initial_element, *new_replace_initial_element, namelist, "replace_initial_element", sub, out);
    diff_string(old_chem_name1, new_chem_name1, namelist, "chem_name1", sub, out);
    diff_string(old_chem_name2, new_chem_name2, namelist, "chem_name2", sub, out);
    diff_i64(*old_replace_element_nzlo, *new_replace_element_nzlo, namelist, "replace_element_nzlo", sub, out);
    diff_i64(*old_replace_element_nzhi, *new_replace_element_nzhi, namelist, "replace_element_nzhi", sub, out);
    diff_string(old_echo_at_start, new_echo_at_start, namelist, "echo_at_start", sub, out);
    diff_string(old_echo_at_end, new_echo_at_end, namelist, "echo_at_end", sub, out);
    diff_f64(*old_limit_center_logp_at_each_step, *new_limit_center_logp_at_each_step, namelist, "limit_center_logp_at_each_step", sub, out);
    diff_f64(*old_remove_center_logrho_limit, *new_remove_center_logrho_limit, namelist, "remove_center_logrho_limit", sub, out);
    diff_f64(*old_center_ye_limit_for_v_flag, *new_center_ye_limit_for_v_flag, namelist, "center_ye_limit_for_v_flag", sub, out);
    diff_bool(*old_report_mass_not_fe56, *new_report_mass_not_fe56, namelist, "report_mass_not_fe56", sub, out);
    diff_f64(*old_report_cell_for_xm, *new_report_cell_for_xm, namelist, "report_cell_for_xm", sub, out);
    diff_bool(*old_relax_dxdt_nuc_factor, *new_relax_dxdt_nuc_factor, namelist, "relax_dxdt_nuc_factor", sub, out);
    diff_bool(*old_relax_initial_dxdt_nuc_factor, *new_relax_initial_dxdt_nuc_factor, namelist, "relax_initial_dxdt_nuc_factor", sub, out);
    diff_f64(*old_new_dxdt_nuc_factor, *new_new_dxdt_nuc_factor, namelist, "new_dxdt_nuc_factor", sub, out);
    diff_f64(*old_dxdt_nuc_factor_multiplier, *new_dxdt_nuc_factor_multiplier, namelist, "dxdt_nuc_factor_multiplier", sub, out);
    diff_bool(*old_relax_eps_nuc_factor, *new_relax_eps_nuc_factor, namelist, "relax_eps_nuc_factor", sub, out);
    diff_bool(*old_relax_initial_eps_nuc_factor, *new_relax_initial_eps_nuc_factor, namelist, "relax_initial_eps_nuc_factor", sub, out);
    diff_f64(*old_new_eps_nuc_factor, *new_new_eps_nuc_factor, namelist, "new_eps_nuc_factor", sub, out);
    diff_f64(*old_eps_nuc_factor_multiplier, *new_eps_nuc_factor_multiplier, namelist, "eps_nuc_factor_multiplier", sub, out);
    diff_bool(*old_relax_opacity_max, *new_relax_opacity_max, namelist, "relax_opacity_max", sub, out);
    diff_bool(*old_relax_initial_opacity_max, *new_relax_initial_opacity_max, namelist, "relax_initial_opacity_max", sub, out);
    diff_f64(*old_new_opacity_max, *new_new_opacity_max, namelist, "new_opacity_max", sub, out);
    diff_f64(*old_opacity_max_multiplier, *new_opacity_max_multiplier, namelist, "opacity_max_multiplier", sub, out);
    diff_bool(*old_relax_max_surf_dq, *new_relax_max_surf_dq, namelist, "relax_max_surf_dq", sub, out);
    diff_bool(*old_relax_initial_max_surf_dq, *new_relax_initial_max_surf_dq, namelist, "relax_initial_max_surf_dq", sub, out);
    diff_f64(*old_new_max_surf_dq, *new_new_max_surf_dq, namelist, "new_max_surf_dq", sub, out);
    diff_f64(*old_max_surf_dq_multiplier, *new_max_surf_dq_multiplier, namelist, "max_surf_dq_multiplier", sub, out);
    diff_bool(*old_relax_mass_change, *new_relax_mass_change, namelist, "relax_mass_change", sub, out);
    diff_bool(*old_relax_initial_mass_change, *new_relax_initial_mass_change, namelist, "relax_initial_mass_change", sub, out);
    diff_i64(*old_relax_mass_change_min_steps, *new_relax_mass_change_min_steps, namelist, "relax_mass_change_min_steps", sub, out);
    diff_f64(*old_relax_mass_change_max_yrs_dt, *new_relax_mass_change_max_yrs_dt, namelist, "relax_mass_change_max_yrs_dt", sub, out);
    diff_f64(*old_relax_mass_change_init_mdot, *new_relax_mass_change_init_mdot, namelist, "relax_mass_change_init_mdot", sub, out);
    diff_f64(*old_relax_mass_change_final_mdot, *new_relax_mass_change_final_mdot, namelist, "relax_mass_change_final_mdot", sub, out);
    diff_bool(*old_relax_initial_r_center, *new_relax_initial_r_center, namelist, "relax_initial_r_center", sub, out);
    diff_f64(*old_dlgr_per_step, *new_dlgr_per_step, namelist, "dlgr_per_step", sub, out);
    diff_f64(*old_relax_r_center_dt, *new_relax_r_center_dt, namelist, "relax_r_center_dt", sub, out);
    diff_bool(*old_relax_v_center, *new_relax_v_center, namelist, "relax_v_center", sub, out);
    diff_bool(*old_relax_initial_v_center, *new_relax_initial_v_center, namelist, "relax_initial_v_center", sub, out);
    diff_f64(*old_dv_per_step, *new_dv_per_step, namelist, "dv_per_step", sub, out);
    diff_f64(*old_relax_v_center_dt, *new_relax_v_center_dt, namelist, "relax_v_center_dt", sub, out);
    diff_bool(*old_relax_initial_l_center, *new_relax_initial_l_center, namelist, "relax_initial_l_center", sub, out);
    diff_f64(*old_dlgl_per_step, *new_dlgl_per_step, namelist, "dlgl_per_step", sub, out);
    diff_f64(*old_relax_l_center_dt, *new_relax_l_center_dt, namelist, "relax_l_center_dt", sub, out);
    diff_bool(*old_relax_opacity_factor, *new_relax_opacity_factor, namelist, "relax_opacity_factor", sub, out);
    diff_bool(*old_relax_initial_opacity_factor, *new_relax_initial_opacity_factor, namelist, "relax_initial_opacity_factor", sub, out);
    diff_f64(*old_relax_to_this_opacity_factor, *new_relax_to_this_opacity_factor, namelist, "relax_to_this_opacity_factor", sub, out);
    diff_f64(*old_d_opacity_factor, *new_d_opacity_factor, namelist, "d_opacity_factor", sub, out);
    diff_i64(*old_save_pulse_data_for_model_number, *new_save_pulse_data_for_model_number, namelist, "save_pulse_data_for_model_number", sub, out);
    diff_i64(*old_profile_model_number, *new_profile_model_number, namelist, "profile_model_number", sub, out);
    diff_string(old_stop_if_this_file_exists, new_stop_if_this_file_exists, namelist, "stop_if_this_file_exists", sub, out);
    diff_f64(*old_min_q_for_remove_surface_by_v_surf_div_v_escape, *new_min_q_for_remove_surface_by_v_surf_div_v_escape, namelist, "min_q_for_remove_surface_by_v_surf_div_v_escape", sub, out);
    diff_f64(*old_max_q_for_remove_surface_by_v_surf_div_v_escape, *new_max_q_for_remove_surface_by_v_surf_div_v_escape, namelist, "max_q_for_remove_surface_by_v_surf_div_v_escape", sub, out);
    diff_i64(*old_remove_surface_at_cell_k, *new_remove_surface_at_cell_k, namelist, "remove_surface_at_cell_k", sub, out);
    diff_i64(*old_remove_initial_surface_at_cell_k, *new_remove_initial_surface_at_cell_k, namelist, "remove_initial_surface_at_cell_k", sub, out);
    diff_bool(*old_remove_center_set_zero_v_center, *new_remove_center_set_zero_v_center, namelist, "remove_center_set_zero_v_center", sub, out);
    diff_bool(*old_remove_center_adjust_l_center, *new_remove_center_adjust_l_center, namelist, "remove_center_adjust_l_center", sub, out);
    diff_bool(*old_remove_fallback_at_each_step, *new_remove_fallback_at_each_step, namelist, "remove_fallback_at_each_step", sub, out);
    diff_bool(*old_fallback_check_total_energy, *new_fallback_check_total_energy, namelist, "fallback_check_total_energy", sub, out);
    diff_f64(*old_remove_fallback_speed_limit, *new_remove_fallback_speed_limit, namelist, "remove_fallback_speed_limit", sub, out);
    diff_bool(*old_pgstar_flag, *new_pgstar_flag, namelist, "pgstar_flag", sub, out);
    diff_string(old_mesa_dir, new_mesa_dir, namelist, "mesa_dir", sub, out);
    diff_string(old_history_columns_file, new_history_columns_file, namelist, "history_columns_file", sub, out);
    diff_string(old_profile_columns_file, new_profile_columns_file, namelist, "profile_columns_file", sub, out);
    diff_bool(*old_write_profile_when_terminate, *new_write_profile_when_terminate, namelist, "write_profile_when_terminate", sub, out);
    diff_string(old_filename_for_profile_when_terminate, new_filename_for_profile_when_terminate, namelist, "filename_for_profile_when_terminate", sub, out);
    diff_bool(*old_profile_starting_model, *new_profile_starting_model, namelist, "profile_starting_model", sub, out);
    diff_star_job_misc(old_misc, new_misc, namelist, sub, out);
    diff_bool(*old_set_tsurf_factor, *new_set_tsurf_factor, namelist, "set_tsurf_factor", sub, out);
    diff_bool(*old_set_initial_tsurf_factor, *new_set_initial_tsurf_factor, namelist, "set_initial_tsurf_factor", sub, out);
    diff_f64(*old_set_to_this_tsurf_factor, *new_set_to_this_tsurf_factor, namelist, "set_to_this_tsurf_factor", sub, out);
    diff_bool(*old_relax_tsurf_factor, *new_relax_tsurf_factor, namelist, "relax_tsurf_factor", sub, out);
    diff_bool(*old_relax_initial_tsurf_factor, *new_relax_initial_tsurf_factor, namelist, "relax_initial_tsurf_factor", sub, out);
    diff_f64(*old_relax_to_this_tsurf_factor, *new_relax_to_this_tsurf_factor, namelist, "relax_to_this_tsurf_factor", sub, out);
    diff_f64(*old_dlogtsurf_factor, *new_dlogtsurf_factor, namelist, "dlogtsurf_factor", sub, out);
    diff_f64(*old_t9_weaklib_full_off, *new_t9_weaklib_full_off, namelist, "t9_weaklib_full_off", sub, out);
    diff_f64(*old_t9_weaklib_full_on, *new_t9_weaklib_full_on, namelist, "t9_weaklib_full_on", sub, out);
    diff_i64(*old_weaklib_blend_hi_z, *new_weaklib_blend_hi_z, namelist, "weaklib_blend_hi_z", sub, out);
    diff_f64(*old_t9_weaklib_full_off_hi_z, *new_t9_weaklib_full_off_hi_z, namelist, "t9_weaklib_full_off_hi_z", sub, out);
    diff_f64(*old_t9_weaklib_full_on_hi_z, *new_t9_weaklib_full_on_hi_z, namelist, "t9_weaklib_full_on_hi_z", sub, out);
    diff_bool(*old_set_max_dt_to_frac_lifetime, *new_set_max_dt_to_frac_lifetime, namelist, "set_max_dt_to_frac_lifetime", sub, out);
    diff_f64(*old_max_frac_of_lifetime_per_step, *new_max_frac_of_lifetime_per_step, namelist, "max_frac_of_lifetime_per_step", sub, out);
    diff_bool(*old_report_retries, *new_report_retries, namelist, "report_retries", sub, out);
    diff_i64(*old_first_model_for_timing, *new_first_model_for_timing, namelist, "first_model_for_timing", sub, out);
    diff_i64(*old_steps_before_start_timing, *new_steps_before_start_timing, namelist, "steps_before_start_timing", sub, out);
    diff_i64(*old_num_steps_for_garbage_collection, *new_num_steps_for_garbage_collection, namelist, "num_steps_for_garbage_collection", sub, out);
    diff_bool(*old_report_garbage_collection, *new_report_garbage_collection, namelist, "report_garbage_collection", sub, out);
    diff_bool(*old_list_net_reactions, *new_list_net_reactions, namelist, "list_net_reactions", sub, out);
    diff_bool(*old_show_net_reactions_info, *new_show_net_reactions_info, namelist, "show_net_reactions_info", sub, out);
    diff_bool(*old_show_net_species_info, *new_show_net_species_info, namelist, "show_net_species_info", sub, out);
    diff_bool(*old_show_eqns_and_vars_names, *new_show_eqns_and_vars_names, namelist, "show_eqns_and_vars_names", sub, out);
    diff_bool(*old_do_special_test, *new_do_special_test, namelist, "do_special_test", sub, out);
    diff_string(old_relax_angular_momentum_filename, new_relax_angular_momentum_filename, namelist, "relax_angular_momentum_filename", sub, out);
    diff_bool(*old_remove_fe_core, *new_remove_fe_core, namelist, "remove_fe_core", sub, out);
    diff_bool(*old_remove_initial_fe_core, *new_remove_initial_fe_core, namelist, "remove_initial_fe_core", sub, out);
    diff_bool(*old_change_small_net, *new_change_small_net, namelist, "change_small_net", sub, out);
    diff_bool(*old_change_initial_small_net, *new_change_initial_small_net, namelist, "change_initial_small_net", sub, out);
    diff_string(old_new_small_net_name, new_new_small_net_name, namelist, "new_small_net_name", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_star_job_misc(
    old: &StarJobMisc,
    new: &StarJobMisc,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let StarJobMisc {
        eosdt_cache_dir: old_eosdt_cache_dir,
        ionization_cache_dir: old_ionization_cache_dir,
        kap_cache_dir: old_kap_cache_dir,
        rates_cache_dir: old_rates_cache_dir,
        chem_isotopes_filename: old_chem_isotopes_filename,
        net_reaction_filename: old_net_reaction_filename,
        jina_reaclib_filename: old_jina_reaclib_filename,
        jina_reaclib_min_t9: old_jina_reaclib_min_t9,
        ionization_file_prefix: old_ionization_file_prefix,
        ionization_z1_suffix: old_ionization_z1_suffix,
        save_star_job_namelist: old_save_star_job_namelist,
        star_job_namelist_name: old_star_job_namelist_name,
        load_saved_photo: old_load_saved_photo,
        saved_photo_name: old_saved_photo_name,
        create_merger_model: old_create_merger_model,
        saved_model_for_merger_1: old_saved_model_for_merger_1,
        saved_model_for_merger_2: old_saved_model_for_merger_2,
    } = old;
    let StarJobMisc {
        eosdt_cache_dir: new_eosdt_cache_dir,
        ionization_cache_dir: new_ionization_cache_dir,
        kap_cache_dir: new_kap_cache_dir,
        rates_cache_dir: new_rates_cache_dir,
        chem_isotopes_filename: new_chem_isotopes_filename,
        net_reaction_filename: new_net_reaction_filename,
        jina_reaclib_filename: new_jina_reaclib_filename,
        jina_reaclib_min_t9: new_jina_reaclib_min_t9,
        ionization_file_prefix: new_ionization_file_prefix,
        ionization_z1_suffix: new_ionization_z1_suffix,
        save_star_job_namelist: new_save_star_job_namelist,
        star_job_namelist_name: new_star_job_namelist_name,
        load_saved_photo: new_load_saved_photo,
        saved_photo_name: new_saved_photo_name,
        create_merger_model: new_create_merger_model,
        saved_model_for_merger_1: new_saved_model_for_merger_1,
        saved_model_for_merger_2: new_saved_model_for_merger_2,
    } = new;
    diff_string(old_eosdt_cache_dir, new_eosdt_cache_dir, namelist, "eosdt_cache_dir", sub, out);
    diff_string(old_ionization_cache_dir, new_ionization_cache_dir, namelist, "ionization_cache_dir", sub, out);
    diff_string(old_kap_cache_dir, new_kap_cache_dir, namelist, "kap_cache_dir", sub, out);
    diff_string(old_rates_cache_dir, new_rates_cache_dir, namelist, "rates_cache_dir", sub, out);
    diff_string(old_chem_isotopes_filename, new_chem_isotopes_filename, namelist, "chem_isotopes_filename", sub, out);
    diff_string(old_net_reaction_filename, new_net_reaction_filename, namelist, "net_reaction_filename", sub, out);
    diff_string(old_jina_reaclib_filename, new_jina_reaclib_filename, namelist, "jina_reaclib_filename", sub, out);
    diff_f64(*old_jina_reaclib_min_t9, *new_jina_reaclib_min_t9, namelist, "jina_reaclib_min_t9", sub, out);
    diff_string(old_ionization_file_prefix, new_ionization_file_prefix, namelist, "ionization_file_prefix", sub, out);
    diff_string(old_ionization_z1_suffix, new_ionization_z1_suffix, namelist, "ionization_z1_suffix", sub, out);
    diff_bool(*old_save_star_job_namelist, *new_save_star_job_namelist, namelist, "save_star_job_namelist", sub, out);
    diff_string(old_star_job_namelist_name, new_star_job_namelist_name, namelist, "star_job_namelist_name", sub, out);
    diff_bool(*old_load_saved_photo, *new_load_saved_photo, namelist, "load_saved_photo", sub, out);
    diff_string(old_saved_photo_name, new_saved_photo_name, namelist, "saved_photo_name", sub, out);
    diff_bool(*old_create_merger_model, *new_create_merger_model, namelist, "create_merger_model", sub, out);
    diff_string(old_saved_model_for_merger_1, new_saved_model_for_merger_1, namelist, "saved_model_for_merger_1", sub, out);
    diff_string(old_saved_model_for_merger_2, new_saved_model_for_merger_2, namelist, "saved_model_for_merger_2", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_eos_config(
    old: &EosConfig,
    new: &EosConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let EosConfig {
        cms: old_cms,
        skye: old_skye,
        pc: old_pc,
        free_eos: old_free_eos,
        opal_scvh: old_opal_scvh,
        helm: old_helm,
        use_cms: old_use_cms,
        use_skye: old_use_skye,
        use_pc: old_use_pc,
        use_free_eos: old_use_free_eos,
        use_opal_scvh: old_use_opal_scvh,
        okay_to_convert_ierr_to_skip: old_okay_to_convert_ierr_to_skip,
        helm_blend_width: old_helm_blend_width,
        linear_blend: old_linear_blend,
        eosdt_use_linear_interp_to_helm: old_eosdt_use_linear_interp_to_helm,
        eos_ctrl: old_eos_ctrl,
        eos_integer_ctrl: old_eos_integer_ctrl,
        eos_logical_ctrl: old_eos_logical_ctrl,
    } = old;
    let EosConfig {
        cms: new_cms,
        skye: new_skye,
        pc: new_pc,
        free_eos: new_free_eos,
        opal_scvh: new_opal_scvh,
        helm: new_helm,
        use_cms: new_use_cms,
        use_skye: new_use_skye,
        use_pc: new_use_pc,
        use_free_eos: new_use_free_eos,
        use_opal_scvh: new_use_opal_scvh,
        okay_to_convert_ierr_to_skip: new_okay_to_convert_ierr_to_skip,
        helm_blend_width: new_helm_blend_width,
        linear_blend: new_linear_blend,
        eosdt_use_linear_interp_to_helm: new_eosdt_use_linear_interp_to_helm,
        eos_ctrl: new_eos_ctrl,
        eos_integer_ctrl: new_eos_integer_ctrl,
        eos_logical_ctrl: new_eos_logical_ctrl,
    } = new;
    diff_cms_config(old_cms, new_cms, namelist, sub, out);
    diff_skye_config(old_skye, new_skye, namelist, sub, out);
    diff_pc_config(old_pc, new_pc, namelist, sub, out);
    diff_free_eos_config(old_free_eos, new_free_eos, namelist, sub, out);
    diff_opal_scvh_config(old_opal_scvh, new_opal_scvh, namelist, sub, out);
    diff_helm_config(old_helm, new_helm, namelist, sub, out);
    diff_bool(*old_use_cms, *new_use_cms, namelist, "use_cms", sub, out);
    diff_bool(*old_use_skye, *new_use_skye, namelist, "use_skye", sub, out);
    diff_bool(*old_use_pc, *new_use_pc, namelist, "use_pc", sub, out);
    diff_bool(*old_use_free_eos, *new_use_free_eos, namelist, "use_free_eos", sub, out);
    diff_bool(*old_use_opal_scvh, *new_use_opal_scvh, namelist, "use_opal_scvh", sub, out);
    diff_bool(*old_okay_to_convert_ierr_to_skip, *new_okay_to_convert_ierr_to_skip, namelist, "okay_to_convert_ierr_to_skip", sub, out);
    diff_f64(*old_helm_blend_width, *new_helm_blend_width, namelist, "helm_blend_width", sub, out);
    diff_bool(*old_linear_blend, *new_linear_blend, namelist, "linear_blend", sub, out);
    diff_bool(*old_eosdt_use_linear_interp_to_helm, *new_eosdt_use_linear_interp_to_helm, namelist, "eosdt_use_linear_interp_to_helm", sub, out);
    diff_slice_f64(old_eos_ctrl.as_slice(), new_eos_ctrl.as_slice(), namelist, "eos_ctrl", out);
    diff_slice_i64(old_eos_integer_ctrl.as_slice(), new_eos_integer_ctrl.as_slice(), namelist, "eos_integer_ctrl", out);
    diff_slice_bool(old_eos_logical_ctrl.as_slice(), new_eos_logical_ctrl.as_slice(), namelist, "eos_logical_ctrl", out);
}

#[allow(clippy::too_many_lines)]
fn diff_cms_config(
    old: &CmsConfig,
    new: &CmsConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let CmsConfig {
        use_fixed_composition: old_use_fixed_composition,
        fixed_composition_index: old_fixed_composition_index,
        cubic_in_x: old_cubic_in_x,
        include_radiation: old_include_radiation,
        max_z_for_any_cms: old_max_z_for_any_cms,
        max_z_for_all_cms: old_max_z_for_all_cms,
        logq_min_for_any_cms: old_logq_min_for_any_cms,
        logq_min_for_all_cms: old_logq_min_for_all_cms,
        logq_max_for_all_cms: old_logq_max_for_all_cms,
        logq_max_for_any_cms: old_logq_max_for_any_cms,
        logrho_min_for_any_cms: old_logrho_min_for_any_cms,
        logrho_min_for_all_cms: old_logrho_min_for_all_cms,
        logrho_max_for_all_cms: old_logrho_max_for_all_cms,
        logrho_max_for_any_cms: old_logrho_max_for_any_cms,
        logt_min_for_any_cms: old_logt_min_for_any_cms,
        logt_min_for_all_cms: old_logt_min_for_all_cms,
        logt_max_for_all_cms: old_logt_max_for_all_cms,
        logt_max_for_any_cms: old_logt_max_for_any_cms,
        logt_max_for_all_cms_pure_he: old_logt_max_for_all_cms_pure_he,
        logt_max_for_any_cms_pure_he: old_logt_max_for_any_cms_pure_he,
        logt_low_max_for_all_cms: old_logt_low_max_for_all_cms,
        logt_low_max_for_any_cms: old_logt_low_max_for_any_cms,
        logrho_high_min_for_all_cms: old_logrho_high_min_for_all_cms,
        logrho_high_min_for_any_cms: old_logrho_high_min_for_any_cms,
    } = old;
    let CmsConfig {
        use_fixed_composition: new_use_fixed_composition,
        fixed_composition_index: new_fixed_composition_index,
        cubic_in_x: new_cubic_in_x,
        include_radiation: new_include_radiation,
        max_z_for_any_cms: new_max_z_for_any_cms,
        max_z_for_all_cms: new_max_z_for_all_cms,
        logq_min_for_any_cms: new_logq_min_for_any_cms,
        logq_min_for_all_cms: new_logq_min_for_all_cms,
        logq_max_for_all_cms: new_logq_max_for_all_cms,
        logq_max_for_any_cms: new_logq_max_for_any_cms,
        logrho_min_for_any_cms: new_logrho_min_for_any_cms,
        logrho_min_for_all_cms: new_logrho_min_for_all_cms,
        logrho_max_for_all_cms: new_logrho_max_for_all_cms,
        logrho_max_for_any_cms: new_logrho_max_for_any_cms,
        logt_min_for_any_cms: new_logt_min_for_any_cms,
        logt_min_for_all_cms: new_logt_min_for_all_cms,
        logt_max_for_all_cms: new_logt_max_for_all_cms,
        logt_max_for_any_cms: new_logt_max_for_any_cms,
        logt_max_for_all_cms_pure_he: new_logt_max_for_all_cms_pure_he,
        logt_max_for_any_cms_pure_he: new_logt_max_for_any_cms_pure_he,
        logt_low_max_for_all_cms: new_logt_low_max_for_all_cms,
        logt_low_max_for_any_cms: new_logt_low_max_for_any_cms,
        logrho_high_min_for_all_cms: new_logrho_high_min_for_all_cms,
        logrho_high_min_for_any_cms: new_logrho_high_min_for_any_cms,
    } = new;
    diff_bool(*old_use_fixed_composition, *new_use_fixed_composition, namelist, "use_fixed_composition", sub, out);
    diff_isize(*old_fixed_composition_index, *new_fixed_composition_index, namelist, "fixed_composition_index", sub, out);
    diff_bool(*old_cubic_in_x, *new_cubic_in_x, namelist, "cubic_in_x", sub, out);
    diff_bool(*old_include_radiation, *new_include_radiation, namelist, "include_radiation", sub, out);
    diff_f64(*old_max_z_for_any_cms, *new_max_z_for_any_cms, namelist, "max_z_for_any_cms", sub, out);
    diff_f64(*old_max_z_for_all_cms, *new_max_z_for_all_cms, namelist, "max_z_for_all_cms", sub, out);
    diff_f64(*old_logq_min_for_any_cms, *new_logq_min_for_any_cms, namelist, "logq_min_for_any_cms", sub, out);
    diff_f64(*old_logq_min_for_all_cms, *new_logq_min_for_all_cms, namelist, "logq_min_for_all_cms", sub, out);
    diff_f64(*old_logq_max_for_all_cms, *new_logq_max_for_all_cms, namelist, "logq_max_for_all_cms", sub, out);
    diff_f64(*old_logq_max_for_any_cms, *new_logq_max_for_any_cms, namelist, "logq_max_for_any_cms", sub, out);
    diff_f64(*old_logrho_min_for_any_cms, *new_logrho_min_for_any_cms, namelist, "logrho_min_for_any_cms", sub, out);
    diff_f64(*old_logrho_min_for_all_cms, *new_logrho_min_for_all_cms, namelist, "logrho_min_for_all_cms", sub, out);
    diff_f64(*old_logrho_max_for_all_cms, *new_logrho_max_for_all_cms, namelist, "logrho_max_for_all_cms", sub, out);
    diff_f64(*old_logrho_max_for_any_cms, *new_logrho_max_for_any_cms, namelist, "logrho_max_for_any_cms", sub, out);
    diff_f64(*old_logt_min_for_any_cms, *new_logt_min_for_any_cms, namelist, "logt_min_for_any_cms", sub, out);
    diff_f64(*old_logt_min_for_all_cms, *new_logt_min_for_all_cms, namelist, "logt_min_for_all_cms", sub, out);
    diff_f64(*old_logt_max_for_all_cms, *new_logt_max_for_all_cms, namelist, "logt_max_for_all_cms", sub, out);
    diff_f64(*old_logt_max_for_any_cms, *new_logt_max_for_any_cms, namelist, "logt_max_for_any_cms", sub, out);
    diff_f64(*old_logt_max_for_all_cms_pure_he, *new_logt_max_for_all_cms_pure_he, namelist, "logt_max_for_all_cms_pure_he", sub, out);
    diff_f64(*old_logt_max_for_any_cms_pure_he, *new_logt_max_for_any_cms_pure_he, namelist, "logt_max_for_any_cms_pure_he", sub, out);
    diff_f64(*old_logt_low_max_for_all_cms, *new_logt_low_max_for_all_cms, namelist, "logt_low_max_for_all_cms", sub, out);
    diff_f64(*old_logt_low_max_for_any_cms, *new_logt_low_max_for_any_cms, namelist, "logt_low_max_for_any_cms", sub, out);
    diff_f64(*old_logrho_high_min_for_all_cms, *new_logrho_high_min_for_all_cms, namelist, "logrho_high_min_for_all_cms", sub, out);
    diff_f64(*old_logrho_high_min_for_any_cms, *new_logrho_high_min_for_any_cms, namelist, "logrho_high_min_for_any_cms", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_helm_config(
    old: &HelmConfig,
    new: &HelmConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let HelmConfig {
        coulomb_temp_cut: old_coulomb_temp_cut,
        coulomb_den_cut: old_coulomb_den_cut,
        include_radiation: old_include_radiation,
        include_elec_pos: old_include_elec_pos,
        clip_to_table_boundaries: old_clip_to_table_boundaries,
    } = old;
    let HelmConfig {
        coulomb_temp_cut: new_coulomb_temp_cut,
        coulomb_den_cut: new_coulomb_den_cut,
        include_radiation: new_include_radiation,
        include_elec_pos: new_include_elec_pos,
        clip_to_table_boundaries: new_clip_to_table_boundaries,
    } = new;
    diff_f64(*old_coulomb_temp_cut, *new_coulomb_temp_cut, namelist, "coulomb_temp_cut", sub, out);
    diff_f64(*old_coulomb_den_cut, *new_coulomb_den_cut, namelist, "coulomb_den_cut", sub, out);
    diff_bool(*old_include_radiation, *new_include_radiation, namelist, "include_radiation", sub, out);
    diff_bool(*old_include_elec_pos, *new_include_elec_pos, namelist, "include_elec_pos", sub, out);
    diff_bool(*old_clip_to_table_boundaries, *new_clip_to_table_boundaries, namelist, "clip_to_table_boundaries", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_pc_config(
    old: &PcConfig,
    new: &PcConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let PcConfig {
        mass_fraction_limit_for_pc: old_mass_fraction_limit_for_pc,
        log_rho1_pc_limit: old_log_rho1_pc_limit,
        log_rho2_pc_limit: old_log_rho2_pc_limit,
        log_t1_pc_limit: old_log_t1_pc_limit,
        log_t2_pc_limit: old_log_t2_pc_limit,
        pc_use_gamma_limit_instead_of_t: old_pc_use_gamma_limit_instead_of_t,
        log_gamma_e_all_helm: old_log_gamma_e_all_helm,
        log_gamma_e_all_pc: old_log_gamma_e_all_pc,
        pc_gamma_start_crystal: old_pc_gamma_start_crystal,
        pc_gamma_full_crystal: old_pc_gamma_full_crystal,
        include_radiation: old_include_radiation,
    } = old;
    let PcConfig {
        mass_fraction_limit_for_pc: new_mass_fraction_limit_for_pc,
        log_rho1_pc_limit: new_log_rho1_pc_limit,
        log_rho2_pc_limit: new_log_rho2_pc_limit,
        log_t1_pc_limit: new_log_t1_pc_limit,
        log_t2_pc_limit: new_log_t2_pc_limit,
        pc_use_gamma_limit_instead_of_t: new_pc_use_gamma_limit_instead_of_t,
        log_gamma_e_all_helm: new_log_gamma_e_all_helm,
        log_gamma_e_all_pc: new_log_gamma_e_all_pc,
        pc_gamma_start_crystal: new_pc_gamma_start_crystal,
        pc_gamma_full_crystal: new_pc_gamma_full_crystal,
        include_radiation: new_include_radiation,
    } = new;
    diff_f64(*old_mass_fraction_limit_for_pc, *new_mass_fraction_limit_for_pc, namelist, "mass_fraction_limit_for_pc", sub, out);
    diff_f64(*old_log_rho1_pc_limit, *new_log_rho1_pc_limit, namelist, "log_rho1_pc_limit", sub, out);
    diff_f64(*old_log_rho2_pc_limit, *new_log_rho2_pc_limit, namelist, "log_rho2_pc_limit", sub, out);
    diff_f64(*old_log_t1_pc_limit, *new_log_t1_pc_limit, namelist, "log_t1_pc_limit", sub, out);
    diff_f64(*old_log_t2_pc_limit, *new_log_t2_pc_limit, namelist, "log_t2_pc_limit", sub, out);
    diff_bool(*old_pc_use_gamma_limit_instead_of_t, *new_pc_use_gamma_limit_instead_of_t, namelist, "pc_use_gamma_limit_instead_of_t", sub, out);
    diff_f64(*old_log_gamma_e_all_helm, *new_log_gamma_e_all_helm, namelist, "log_gamma_e_all_helm", sub, out);
    diff_f64(*old_log_gamma_e_all_pc, *new_log_gamma_e_all_pc, namelist, "log_gamma_e_all_pc", sub, out);
    diff_f64(*old_pc_gamma_start_crystal, *new_pc_gamma_start_crystal, namelist, "pc_gamma_start_crystal", sub, out);
    diff_f64(*old_pc_gamma_full_crystal, *new_pc_gamma_full_crystal, namelist, "pc_gamma_full_crystal", sub, out);
    diff_bool(*old_include_radiation, *new_include_radiation, namelist, "include_radiation", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_skye_config(
    old: &SkyeConfig,
    new: &SkyeConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let SkyeConfig {
        mass_fraction_limit_for_skye: old_mass_fraction_limit_for_skye,
        skye_use_ion_offsets: old_skye_use_ion_offsets,
        skye_min_gamma_for_solid: old_skye_min_gamma_for_solid,
        skye_max_gamma_for_liquid: old_skye_max_gamma_for_liquid,
        skye_solid_mixing_rule: old_skye_solid_mixing_rule,
        use_simple_skye_blends: old_use_simple_skye_blends,
        log_rho_min_for_any_skye: old_log_rho_min_for_any_skye,
        log_rho_min_for_all_skye: old_log_rho_min_for_all_skye,
        log_t_min_for_any_skye: old_log_t_min_for_any_skye,
        log_t_min_for_all_skye: old_log_t_min_for_all_skye,
    } = old;
    let SkyeConfig {
        mass_fraction_limit_for_skye: new_mass_fraction_limit_for_skye,
        skye_use_ion_offsets: new_skye_use_ion_offsets,
        skye_min_gamma_for_solid: new_skye_min_gamma_for_solid,
        skye_max_gamma_for_liquid: new_skye_max_gamma_for_liquid,
        skye_solid_mixing_rule: new_skye_solid_mixing_rule,
        use_simple_skye_blends: new_use_simple_skye_blends,
        log_rho_min_for_any_skye: new_log_rho_min_for_any_skye,
        log_rho_min_for_all_skye: new_log_rho_min_for_all_skye,
        log_t_min_for_any_skye: new_log_t_min_for_any_skye,
        log_t_min_for_all_skye: new_log_t_min_for_all_skye,
    } = new;
    diff_f64(*old_mass_fraction_limit_for_skye, *new_mass_fraction_limit_for_skye, namelist, "mass_fraction_limit_for_skye", sub, out);
    diff_bool(*old_skye_use_ion_offsets, *new_skye_use_ion_offsets, namelist, "skye_use_ion_offsets", sub, out);
    diff_f64(*old_skye_min_gamma_for_solid, *new_skye_min_gamma_for_solid, namelist, "skye_min_gamma_for_solid", sub, out);
    diff_f64(*old_skye_max_gamma_for_liquid, *new_skye_max_gamma_for_liquid, namelist, "skye_max_gamma_for_liquid", sub, out);
    diff_debug_eq(old_skye_solid_mixing_rule, new_skye_solid_mixing_rule, namelist, "skye_solid_mixing_rule", sub, out);
    diff_bool(*old_use_simple_skye_blends, *new_use_simple_skye_blends, namelist, "use_simple_skye_blends", sub, out);
    diff_f64(*old_log_rho_min_for_any_skye, *new_log_rho_min_for_any_skye, namelist, "log_rho_min_for_any_skye", sub, out);
    diff_f64(*old_log_rho_min_for_all_skye, *new_log_rho_min_for_all_skye, namelist, "log_rho_min_for_all_skye", sub, out);
    diff_f64(*old_log_t_min_for_any_skye, *new_log_t_min_for_any_skye, namelist, "log_t_min_for_any_skye", sub, out);
    diff_f64(*old_log_t_min_for_all_skye, *new_log_t_min_for_all_skye, namelist, "log_t_min_for_all_skye", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_free_eos_config(
    old: &FreeEosConfig,
    new: &FreeEosConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let FreeEosConfig {
        log_q_max_hi: old_log_q_max_hi,
        log_q_max_lo: old_log_q_max_lo,
        log_q_min_hi: old_log_q_min_hi,
        log_q_min_lo: old_log_q_min_lo,
        log_rho_min_hi: old_log_rho_min_hi,
        log_rho_min_lo: old_log_rho_min_lo,
        log_rho_max_hi: old_log_rho_max_hi,
        log_rho_max_lo: old_log_rho_max_lo,
        log_t_min_hi: old_log_t_min_hi,
        log_t_min_lo: old_log_t_min_lo,
        log_t_max_hi: old_log_t_max_hi,
        log_t_max_lo: old_log_t_max_lo,
        log_q_cut_lo_z_max: old_log_q_cut_lo_z_max,
        log_q_cut_lo_z_hi: old_log_q_cut_lo_z_hi,
        log_q_cut_lo_z_lo: old_log_q_cut_lo_z_lo,
        log_q_cut_hi_z_hi: old_log_q_cut_hi_z_hi,
        log_q_cut_hi_z_lo: old_log_q_cut_hi_z_lo,
        log_rho_cut_hi: old_log_rho_cut_hi,
        log_rho_cut_lo: old_log_rho_cut_lo,
        log_t_cut_hi: old_log_t_cut_hi,
        log_t_cut_lo: old_log_t_cut_lo,
        use_linear_interp_for_x: old_use_linear_interp_for_x,
        tiny_fuzz: old_tiny_fuzz,
    } = old;
    let FreeEosConfig {
        log_q_max_hi: new_log_q_max_hi,
        log_q_max_lo: new_log_q_max_lo,
        log_q_min_hi: new_log_q_min_hi,
        log_q_min_lo: new_log_q_min_lo,
        log_rho_min_hi: new_log_rho_min_hi,
        log_rho_min_lo: new_log_rho_min_lo,
        log_rho_max_hi: new_log_rho_max_hi,
        log_rho_max_lo: new_log_rho_max_lo,
        log_t_min_hi: new_log_t_min_hi,
        log_t_min_lo: new_log_t_min_lo,
        log_t_max_hi: new_log_t_max_hi,
        log_t_max_lo: new_log_t_max_lo,
        log_q_cut_lo_z_max: new_log_q_cut_lo_z_max,
        log_q_cut_lo_z_hi: new_log_q_cut_lo_z_hi,
        log_q_cut_lo_z_lo: new_log_q_cut_lo_z_lo,
        log_q_cut_hi_z_hi: new_log_q_cut_hi_z_hi,
        log_q_cut_hi_z_lo: new_log_q_cut_hi_z_lo,
        log_rho_cut_hi: new_log_rho_cut_hi,
        log_rho_cut_lo: new_log_rho_cut_lo,
        log_t_cut_hi: new_log_t_cut_hi,
        log_t_cut_lo: new_log_t_cut_lo,
        use_linear_interp_for_x: new_use_linear_interp_for_x,
        tiny_fuzz: new_tiny_fuzz,
    } = new;
    diff_f64(*old_log_q_max_hi, *new_log_q_max_hi, namelist, "log_q_max_hi", sub, out);
    diff_f64(*old_log_q_max_lo, *new_log_q_max_lo, namelist, "log_q_max_lo", sub, out);
    diff_f64(*old_log_q_min_hi, *new_log_q_min_hi, namelist, "log_q_min_hi", sub, out);
    diff_f64(*old_log_q_min_lo, *new_log_q_min_lo, namelist, "log_q_min_lo", sub, out);
    diff_f64(*old_log_rho_min_hi, *new_log_rho_min_hi, namelist, "log_rho_min_hi", sub, out);
    diff_f64(*old_log_rho_min_lo, *new_log_rho_min_lo, namelist, "log_rho_min_lo", sub, out);
    diff_f64(*old_log_rho_max_hi, *new_log_rho_max_hi, namelist, "log_rho_max_hi", sub, out);
    diff_f64(*old_log_rho_max_lo, *new_log_rho_max_lo, namelist, "log_rho_max_lo", sub, out);
    diff_f64(*old_log_t_min_hi, *new_log_t_min_hi, namelist, "log_t_min_hi", sub, out);
    diff_f64(*old_log_t_min_lo, *new_log_t_min_lo, namelist, "log_t_min_lo", sub, out);
    diff_f64(*old_log_t_max_hi, *new_log_t_max_hi, namelist, "log_t_max_hi", sub, out);
    diff_f64(*old_log_t_max_lo, *new_log_t_max_lo, namelist, "log_t_max_lo", sub, out);
    diff_f64(*old_log_q_cut_lo_z_max, *new_log_q_cut_lo_z_max, namelist, "log_q_cut_lo_z_max", sub, out);
    diff_f64(*old_log_q_cut_lo_z_hi, *new_log_q_cut_lo_z_hi, namelist, "log_q_cut_lo_z_hi", sub, out);
    diff_f64(*old_log_q_cut_lo_z_lo, *new_log_q_cut_lo_z_lo, namelist, "log_q_cut_lo_z_lo", sub, out);
    diff_f64(*old_log_q_cut_hi_z_hi, *new_log_q_cut_hi_z_hi, namelist, "log_q_cut_hi_z_hi", sub, out);
    diff_f64(*old_log_q_cut_hi_z_lo, *new_log_q_cut_hi_z_lo, namelist, "log_q_cut_hi_z_lo", sub, out);
    diff_f64(*old_log_rho_cut_hi, *new_log_rho_cut_hi, namelist, "log_rho_cut_hi", sub, out);
    diff_f64(*old_log_rho_cut_lo, *new_log_rho_cut_lo, namelist, "log_rho_cut_lo", sub, out);
    diff_f64(*old_log_t_cut_hi, *new_log_t_cut_hi, namelist, "log_t_cut_hi", sub, out);
    diff_f64(*old_log_t_cut_lo, *new_log_t_cut_lo, namelist, "log_t_cut_lo", sub, out);
    diff_bool(*old_use_linear_interp_for_x, *new_use_linear_interp_for_x, namelist, "use_linear_interp_for_x", sub, out);
    diff_f64(*old_tiny_fuzz, *new_tiny_fuzz, namelist, "tiny_fuzz", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_opal_scvh_config(
    old: &OpalScvhConfig,
    new: &OpalScvhConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let OpalScvhConfig {
        log_t_low_all_helm: old_log_t_low_all_helm,
        log_t_low_all_scvh: old_log_t_low_all_scvh,
        log_t_all_opal: old_log_t_all_opal,
        log_t_all_helm: old_log_t_all_helm,
        log_rho1_opal_scvh_limit: old_log_rho1_opal_scvh_limit,
        log_rho2_opal_scvh_limit: old_log_rho2_opal_scvh_limit,
        log_rho_min_opal_scvh_limit: old_log_rho_min_opal_scvh_limit,
        log_q_max_opal_scvh: old_log_q_max_opal_scvh,
        log_q_min_opal_scvh: old_log_q_min_opal_scvh,
        z_all_opal: old_z_all_opal,
        z_all_helm: old_z_all_helm,
        use_linear_interp_for_x: old_use_linear_interp_for_x,
        tiny_fuzz: old_tiny_fuzz,
    } = old;
    let OpalScvhConfig {
        log_t_low_all_helm: new_log_t_low_all_helm,
        log_t_low_all_scvh: new_log_t_low_all_scvh,
        log_t_all_opal: new_log_t_all_opal,
        log_t_all_helm: new_log_t_all_helm,
        log_rho1_opal_scvh_limit: new_log_rho1_opal_scvh_limit,
        log_rho2_opal_scvh_limit: new_log_rho2_opal_scvh_limit,
        log_rho_min_opal_scvh_limit: new_log_rho_min_opal_scvh_limit,
        log_q_max_opal_scvh: new_log_q_max_opal_scvh,
        log_q_min_opal_scvh: new_log_q_min_opal_scvh,
        z_all_opal: new_z_all_opal,
        z_all_helm: new_z_all_helm,
        use_linear_interp_for_x: new_use_linear_interp_for_x,
        tiny_fuzz: new_tiny_fuzz,
    } = new;
    diff_f64(*old_log_t_low_all_helm, *new_log_t_low_all_helm, namelist, "log_t_low_all_helm", sub, out);
    diff_f64(*old_log_t_low_all_scvh, *new_log_t_low_all_scvh, namelist, "log_t_low_all_scvh", sub, out);
    diff_f64(*old_log_t_all_opal, *new_log_t_all_opal, namelist, "log_t_all_opal", sub, out);
    diff_f64(*old_log_t_all_helm, *new_log_t_all_helm, namelist, "log_t_all_helm", sub, out);
    diff_f64(*old_log_rho1_opal_scvh_limit, *new_log_rho1_opal_scvh_limit, namelist, "log_rho1_opal_scvh_limit", sub, out);
    diff_f64(*old_log_rho2_opal_scvh_limit, *new_log_rho2_opal_scvh_limit, namelist, "log_rho2_opal_scvh_limit", sub, out);
    diff_f64(*old_log_rho_min_opal_scvh_limit, *new_log_rho_min_opal_scvh_limit, namelist, "log_rho_min_opal_scvh_limit", sub, out);
    diff_f64(*old_log_q_max_opal_scvh, *new_log_q_max_opal_scvh, namelist, "log_q_max_opal_scvh", sub, out);
    diff_f64(*old_log_q_min_opal_scvh, *new_log_q_min_opal_scvh, namelist, "log_q_min_opal_scvh", sub, out);
    diff_f64(*old_z_all_opal, *new_z_all_opal, namelist, "z_all_opal", sub, out);
    diff_f64(*old_z_all_helm, *new_z_all_helm, namelist, "z_all_helm", sub, out);
    diff_bool(*old_use_linear_interp_for_x, *new_use_linear_interp_for_x, namelist, "use_linear_interp_for_x", sub, out);
    diff_f64(*old_tiny_fuzz, *new_tiny_fuzz, namelist, "tiny_fuzz", sub, out);
}

#[allow(clippy::too_many_lines)]
fn diff_kap_config(
    old: &KapConfig,
    new: &KapConfig,
    namelist: &'static str,
    sub: Option<&str>,
    out: &mut Vec<FieldDiff>,
) {
    let KapConfig {
        zbase: old_zbase,
        kap_option: old_kap_option,
        kap_co_option: old_kap_co_option,
        kap_low_t_option: old_kap_low_t_option,
        aesopus_filename: old_aesopus_filename,
        kap_blend_log_t_lower_bdy: old_kap_blend_log_t_lower_bdy,
        kap_blend_log_t_upper_bdy: old_kap_blend_log_t_upper_bdy,
        cubic_interpolation_in_x: old_cubic_interpolation_in_x,
        cubic_interpolation_in_z: old_cubic_interpolation_in_z,
        include_electron_conduction: old_include_electron_conduction,
        use_blouin_conductive_opacities: old_use_blouin_conductive_opacities,
        use_zbase_for_type1: old_use_zbase_for_type1,
        use_type2_opacities: old_use_type2_opacities,
        kap_type2_full_on_x: old_kap_type2_full_on_x,
        kap_type2_full_off_x: old_kap_type2_full_off_x,
        kap_type2_full_off_dz: old_kap_type2_full_off_dz,
        kap_type2_full_on_dz: old_kap_type2_full_on_dz,
        kap_ctrl: old_kap_ctrl,
        kap_integer_ctrl: old_kap_integer_ctrl,
        kap_logical_ctrl: old_kap_logical_ctrl,
        kap_character_ctrl: old_kap_character_ctrl,
    } = old;
    let KapConfig {
        zbase: new_zbase,
        kap_option: new_kap_option,
        kap_co_option: new_kap_co_option,
        kap_low_t_option: new_kap_low_t_option,
        aesopus_filename: new_aesopus_filename,
        kap_blend_log_t_lower_bdy: new_kap_blend_log_t_lower_bdy,
        kap_blend_log_t_upper_bdy: new_kap_blend_log_t_upper_bdy,
        cubic_interpolation_in_x: new_cubic_interpolation_in_x,
        cubic_interpolation_in_z: new_cubic_interpolation_in_z,
        include_electron_conduction: new_include_electron_conduction,
        use_blouin_conductive_opacities: new_use_blouin_conductive_opacities,
        use_zbase_for_type1: new_use_zbase_for_type1,
        use_type2_opacities: new_use_type2_opacities,
        kap_type2_full_on_x: new_kap_type2_full_on_x,
        kap_type2_full_off_x: new_kap_type2_full_off_x,
        kap_type2_full_off_dz: new_kap_type2_full_off_dz,
        kap_type2_full_on_dz: new_kap_type2_full_on_dz,
        kap_ctrl: new_kap_ctrl,
        kap_integer_ctrl: new_kap_integer_ctrl,
        kap_logical_ctrl: new_kap_logical_ctrl,
        kap_character_ctrl: new_kap_character_ctrl,
    } = new;
    diff_f64(*old_zbase, *new_zbase, namelist, "zbase", sub, out);
    diff_debug_eq(old_kap_option, new_kap_option, namelist, "kap_option", sub, out);
    diff_debug_eq(old_kap_co_option, new_kap_co_option, namelist, "kap_co_option", sub, out);
    diff_debug_eq(old_kap_low_t_option, new_kap_low_t_option, namelist, "kap_low_t_option", sub, out);
    diff_string(old_aesopus_filename, new_aesopus_filename, namelist, "aesopus_filename", sub, out);
    diff_f64(*old_kap_blend_log_t_lower_bdy, *new_kap_blend_log_t_lower_bdy, namelist, "kap_blend_log_t_lower_bdy", sub, out);
    diff_f64(*old_kap_blend_log_t_upper_bdy, *new_kap_blend_log_t_upper_bdy, namelist, "kap_blend_log_t_upper_bdy", sub, out);
    diff_bool(*old_cubic_interpolation_in_x, *new_cubic_interpolation_in_x, namelist, "cubic_interpolation_in_x", sub, out);
    diff_bool(*old_cubic_interpolation_in_z, *new_cubic_interpolation_in_z, namelist, "cubic_interpolation_in_z", sub, out);
    diff_bool(*old_include_electron_conduction, *new_include_electron_conduction, namelist, "include_electron_conduction", sub, out);
    diff_bool(*old_use_blouin_conductive_opacities, *new_use_blouin_conductive_opacities, namelist, "use_blouin_conductive_opacities", sub, out);
    diff_bool(*old_use_zbase_for_type1, *new_use_zbase_for_type1, namelist, "use_zbase_for_type1", sub, out);
    diff_bool(*old_use_type2_opacities, *new_use_type2_opacities, namelist, "use_type2_opacities", sub, out);
    diff_f64(*old_kap_type2_full_on_x, *new_kap_type2_full_on_x, namelist, "kap_type2_full_on_x", sub, out);
    diff_f64(*old_kap_type2_full_off_x, *new_kap_type2_full_off_x, namelist, "kap_type2_full_off_x", sub, out);
    diff_f64(*old_kap_type2_full_off_dz, *new_kap_type2_full_off_dz, namelist, "kap_type2_full_off_dz", sub, out);
    diff_f64(*old_kap_type2_full_on_dz, *new_kap_type2_full_on_dz, namelist, "kap_type2_full_on_dz", sub, out);
    diff_slice_f64(old_kap_ctrl.as_slice(), new_kap_ctrl.as_slice(), namelist, "kap_ctrl", out);
    diff_slice_i64(old_kap_integer_ctrl.as_slice(), new_kap_integer_ctrl.as_slice(), namelist, "kap_integer_ctrl", out);
    diff_slice_bool(old_kap_logical_ctrl.as_slice(), new_kap_logical_ctrl.as_slice(), namelist, "kap_logical_ctrl", out);
    diff_slice_string(old_kap_character_ctrl.as_slice(), new_kap_character_ctrl.as_slice(), namelist, "kap_character_ctrl", out);
}

fn require_no_sub(
    namelist: &str,
    key: &str,
    subscript: Option<&str>,
) -> Result<(), OverrideError> {
    if let Some(sub) = subscript {
        return Err(OverrideError::InvalidSubscript {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            subscript: sub.to_owned(),
        });
    }
    Ok(())
}

fn parse_index_1based(
    namelist: &str,
    key: &str,
    subscript: Option<&str>,
    len: usize,
) -> Result<usize, OverrideError> {
    let raw = subscript.ok_or_else(|| OverrideError::InvalidSubscript {
        namelist: namelist.to_owned(),
        key: key.to_owned(),
        subscript: String::from("<missing>"),
    })?;
    let idx_1: usize =
        raw.trim().parse().map_err(|_| OverrideError::InvalidSubscript {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            subscript: raw.to_owned(),
        })?;
    if idx_1 == 0 || idx_1 > len {
        return Err(OverrideError::InvalidSubscript {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            subscript: raw.to_owned(),
        });
    }
    Ok(idx_1 - 1)
}

fn expect_bool(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<bool, OverrideError> {
    match val {
        ProvenanceValue::Bool(v) => Ok(*v),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "bool",
            got: other.type_name(),
        }),
    }
}

fn expect_f64(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<f64, OverrideError> {
    match val {
        ProvenanceValue::Float { value, .. } => Ok(*value),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "float",
            got: other.type_name(),
        }),
    }
}

fn expect_i64(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<i64, OverrideError> {
    match val {
        ProvenanceValue::Int(v) => Ok(*v),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "int",
            got: other.type_name(),
        }),
    }
}

fn expect_isize(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<isize, OverrideError> {
    let raw = expect_i64(namelist, key, val)?;
    isize::try_from(raw).map_err(|_| OverrideError::ValidationFailed {
        message: format!("control '{namelist}.{key}' out of isize range: {raw}"),
    })
}

fn expect_string(
    namelist: &str,
    key: &str,
    val: &ProvenanceValue,
) -> Result<String, OverrideError> {
    match val {
        ProvenanceValue::String(s) => Ok(s.clone()),
        other => Err(OverrideError::TypeMismatch {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            expected: "string",
            got: other.type_name(),
        }),
    }
}

fn to_control_value(value: &ProvenanceValue) -> ControlValue {
    match value {
        ProvenanceValue::Bool(v) => ControlValue::Logical(*v),
        ProvenanceValue::Int(v) => ControlValue::Integer(*v),
        ProvenanceValue::Float { value, .. } => ControlValue::Float(*value),
        ProvenanceValue::String(s) => ControlValue::String(s.clone()),
    }
}

#[allow(clippy::too_many_lines)]
fn apply_eos_field(
    cfg: &mut EosConfig,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<(), OverrideError> {
    let nl = "eos";
    match key_l {
        "use_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.use_cms = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.use_skye = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_pc" => { require_no_sub(nl, key_l, subscript)?; cfg.use_pc = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_free_eos" | "use_freeeos" => { require_no_sub(nl, key_l, subscript)?; cfg.use_free_eos = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_opal_scvh" => { require_no_sub(nl, key_l, subscript)?; cfg.use_opal_scvh = expect_bool(nl, key_l, value)?; Ok(()) }
        "okay_to_convert_ierr_to_skip" => { require_no_sub(nl, key_l, subscript)?; cfg.okay_to_convert_ierr_to_skip = expect_bool(nl, key_l, value)?; Ok(()) }
        "helm_blend_width" => { require_no_sub(nl, key_l, subscript)?; cfg.helm_blend_width = expect_f64(nl, key_l, value)?; Ok(()) }
        "linear_blend" => { require_no_sub(nl, key_l, subscript)?; cfg.linear_blend = expect_bool(nl, key_l, value)?; Ok(()) }
        "eosdt_use_linear_interp_to_helm" => { require_no_sub(nl, key_l, subscript)?; cfg.eosdt_use_linear_interp_to_helm = expect_bool(nl, key_l, value)?; Ok(()) }
        "eos_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.eos_ctrl[i] = expect_f64(nl, key_l, value)?; Ok(()) }
        "eos_integer_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.eos_integer_ctrl[i] = expect_i64(nl, key_l, value)?; Ok(()) }
        "eos_logical_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.eos_logical_ctrl[i] = expect_bool(nl, key_l, value)?; Ok(()) }
        "cms.use_fixed_composition" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.use_fixed_composition = expect_bool(nl, key_l, value)?; Ok(()) }
        "cms.fixed_composition_index" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.fixed_composition_index = expect_isize(nl, key_l, value)?; Ok(()) }
        "cms.cubic_in_x" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.cubic_in_x = expect_bool(nl, key_l, value)?; Ok(()) }
        "cms.include_radiation" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.include_radiation = expect_bool(nl, key_l, value)?; Ok(()) }
        "cms.max_z_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.max_z_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.max_z_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.max_z_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logq_min_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logq_min_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logq_min_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logq_min_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logq_max_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logq_max_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logq_max_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logq_max_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_min_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_min_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_min_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_min_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_max_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_max_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_max_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_max_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_min_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_min_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_min_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_min_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_max_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_max_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_max_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_max_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_max_for_all_cms_pure_he" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_max_for_all_cms_pure_he = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_max_for_any_cms_pure_he" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_max_for_any_cms_pure_he = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_low_max_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_low_max_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logt_low_max_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logt_low_max_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_high_min_for_all_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_high_min_for_all_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "cms.logrho_high_min_for_any_cms" => { require_no_sub(nl, key_l, subscript)?; cfg.cms.logrho_high_min_for_any_cms = expect_f64(nl, key_l, value)?; Ok(()) }
        "helm.coulomb_temp_cut" => { require_no_sub(nl, key_l, subscript)?; cfg.helm.coulomb_temp_cut = expect_f64(nl, key_l, value)?; Ok(()) }
        "helm.coulomb_den_cut" => { require_no_sub(nl, key_l, subscript)?; cfg.helm.coulomb_den_cut = expect_f64(nl, key_l, value)?; Ok(()) }
        "helm.include_radiation" => { require_no_sub(nl, key_l, subscript)?; cfg.helm.include_radiation = expect_bool(nl, key_l, value)?; Ok(()) }
        "helm.include_elec_pos" => { require_no_sub(nl, key_l, subscript)?; cfg.helm.include_elec_pos = expect_bool(nl, key_l, value)?; Ok(()) }
        "helm.clip_to_table_boundaries" => { require_no_sub(nl, key_l, subscript)?; cfg.helm.clip_to_table_boundaries = expect_bool(nl, key_l, value)?; Ok(()) }
        "pc.mass_fraction_limit_for_pc" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.mass_fraction_limit_for_pc = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.log_rho1_pc_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_rho1_pc_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.log_rho2_pc_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_rho2_pc_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.log_t1_pc_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_t1_pc_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.log_t2_pc_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_t2_pc_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.pc_use_gamma_limit_instead_of_t" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.pc_use_gamma_limit_instead_of_t = expect_bool(nl, key_l, value)?; Ok(()) }
        "pc.log_gamma_e_all_helm" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_gamma_e_all_helm = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.log_gamma_e_all_pc" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.log_gamma_e_all_pc = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.pc_gamma_start_crystal" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.pc_gamma_start_crystal = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.pc_gamma_full_crystal" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.pc_gamma_full_crystal = expect_f64(nl, key_l, value)?; Ok(()) }
        "pc.include_radiation" => { require_no_sub(nl, key_l, subscript)?; cfg.pc.include_radiation = expect_bool(nl, key_l, value)?; Ok(()) }
        "skye.mass_fraction_limit_for_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.mass_fraction_limit_for_skye = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.skye_use_ion_offsets" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.skye_use_ion_offsets = expect_bool(nl, key_l, value)?; Ok(()) }
        "skye.skye_min_gamma_for_solid" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.skye_min_gamma_for_solid = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.skye_max_gamma_for_liquid" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.skye_max_gamma_for_liquid = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.use_simple_skye_blends" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.use_simple_skye_blends = expect_bool(nl, key_l, value)?; Ok(()) }
        "skye.log_rho_min_for_any_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.log_rho_min_for_any_skye = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.log_rho_min_for_all_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.log_rho_min_for_all_skye = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.log_t_min_for_any_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.log_t_min_for_any_skye = expect_f64(nl, key_l, value)?; Ok(()) }
        "skye.log_t_min_for_all_skye" => { require_no_sub(nl, key_l, subscript)?; cfg.skye.log_t_min_for_all_skye = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_max_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_max_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_max_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_max_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_min_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_min_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_min_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_min_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_min_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_min_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_min_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_min_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_max_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_max_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_max_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_max_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_min_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_min_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_min_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_min_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_max_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_max_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_max_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_max_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_cut_lo_z_max" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_cut_lo_z_max = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_cut_lo_z_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_cut_lo_z_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_cut_lo_z_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_cut_lo_z_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_cut_hi_z_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_cut_hi_z_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_q_cut_hi_z_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_q_cut_hi_z_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_cut_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_cut_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_rho_cut_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_rho_cut_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_cut_hi" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_cut_hi = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.log_t_cut_lo" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.log_t_cut_lo = expect_f64(nl, key_l, value)?; Ok(()) }
        "free_eos.use_linear_interp_for_x" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.use_linear_interp_for_x = expect_bool(nl, key_l, value)?; Ok(()) }
        "free_eos.tiny_fuzz" => { require_no_sub(nl, key_l, subscript)?; cfg.free_eos.tiny_fuzz = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_t_low_all_helm" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_t_low_all_helm = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_t_low_all_scvh" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_t_low_all_scvh = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_t_all_opal" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_t_all_opal = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_t_all_helm" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_t_all_helm = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_rho1_opal_scvh_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_rho1_opal_scvh_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_rho2_opal_scvh_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_rho2_opal_scvh_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_rho_min_opal_scvh_limit" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_rho_min_opal_scvh_limit = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_q_max_opal_scvh" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_q_max_opal_scvh = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.log_q_min_opal_scvh" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.log_q_min_opal_scvh = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.z_all_opal" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.z_all_opal = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.z_all_helm" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.z_all_helm = expect_f64(nl, key_l, value)?; Ok(()) }
        "opal_scvh.use_linear_interp_for_x" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.use_linear_interp_for_x = expect_bool(nl, key_l, value)?; Ok(()) }
        "opal_scvh.tiny_fuzz" => { require_no_sub(nl, key_l, subscript)?; cfg.opal_scvh.tiny_fuzz = expect_f64(nl, key_l, value)?; Ok(()) }
        _ => Err(OverrideError::UnknownControl {
            namelist: String::from(nl),
            key: key_l.to_owned(),
        }),
    }
}

#[allow(clippy::too_many_lines)]
fn apply_kap_field(
    cfg: &mut KapConfig,
    key_l: &str,
    subscript: Option<&str>,
    value: &ProvenanceValue,
) -> Result<(), OverrideError> {
    let nl = "kap";
    match key_l {
        "zbase" => { require_no_sub(nl, key_l, subscript)?; cfg.zbase = expect_f64(nl, key_l, value)?; Ok(()) }
        "aesopus_filename" => { require_no_sub(nl, key_l, subscript)?; cfg.aesopus_filename = expect_string(nl, key_l, value)?; Ok(()) }
        "kap_blend_log_t_lower_bdy" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_blend_log_t_lower_bdy = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_blend_log_t_upper_bdy" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_blend_log_t_upper_bdy = expect_f64(nl, key_l, value)?; Ok(()) }
        "cubic_interpolation_in_x" => { require_no_sub(nl, key_l, subscript)?; cfg.cubic_interpolation_in_x = expect_bool(nl, key_l, value)?; Ok(()) }
        "cubic_interpolation_in_z" => { require_no_sub(nl, key_l, subscript)?; cfg.cubic_interpolation_in_z = expect_bool(nl, key_l, value)?; Ok(()) }
        "include_electron_conduction" => { require_no_sub(nl, key_l, subscript)?; cfg.include_electron_conduction = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_blouin_conductive_opacities" => { require_no_sub(nl, key_l, subscript)?; cfg.use_blouin_conductive_opacities = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_zbase_for_type1" => { require_no_sub(nl, key_l, subscript)?; cfg.use_zbase_for_type1 = expect_bool(nl, key_l, value)?; Ok(()) }
        "use_type2_opacities" => { require_no_sub(nl, key_l, subscript)?; cfg.use_type2_opacities = expect_bool(nl, key_l, value)?; Ok(()) }
        "kap_type2_full_on_x" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_type2_full_on_x = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_type2_full_off_x" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_type2_full_off_x = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_type2_full_off_dz" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_type2_full_off_dz = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_type2_full_on_dz" => { require_no_sub(nl, key_l, subscript)?; cfg.kap_type2_full_on_dz = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.kap_ctrl[i] = expect_f64(nl, key_l, value)?; Ok(()) }
        "kap_integer_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.kap_integer_ctrl[i] = expect_i64(nl, key_l, value)?; Ok(()) }
        "kap_logical_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.kap_logical_ctrl[i] = expect_bool(nl, key_l, value)?; Ok(()) }
        "kap_character_ctrl" => { let i = parse_index_1based(nl, key_l, subscript, 10)?; cfg.kap_character_ctrl[i] = expect_string(nl, key_l, value)?; Ok(()) }
        _ => Err(OverrideError::UnknownControl {
            namelist: String::from(nl),
            key: key_l.to_owned(),
        }),
    }
}

fn commit_diffs<T>(
    frozen: &mut FrozenControls<T>,
    mut next: Option<T>,
    diffs: Vec<FieldDiff>,
    kind: WriteKind,
    model_number: Option<i64>,
    source_file: &str,
    actor: Option<&str>,
    reason: Option<&str>,
    site_id: Option<&str>,
) -> usize {
    let count = diffs.len();
    for diff in diffs {
        let src = SourceLocation::new(source_file, None, diff.namelist);
        let rec = WriteRecord {
            kind,
            namelist: diff.namelist,
            key: diff.key,
            subscript: diff.subscript.as_deref(),
            old_value: diff.old_value,
            value: diff.value,
            model_number,
            source: src,
            reason,
            actor,
            site_id,
        };
        match kind {
            WriteKind::ExplicitOverride => {
                let _ = frozen.apply_override(rec, |slot| {
                    if let Some(val) = next.take() {
                        *slot = val;
                    }
                    Ok(())
                });
            }
            WriteKind::ExtrasHook => {
                frozen.apply_extras_write(rec, |slot| {
                    if let Some(val) = next.take() {
                        *slot = val;
                    }
                });
            }
            WriteKind::StarJobAction => {
                frozen.apply_star_job_action(rec, |slot| {
                    if let Some(val) = next.take() {
                        *slot = val;
                    }
                });
            }
            _ => {
                frozen.apply_internal_write(rec, |slot| {
                    if let Some(val) = next.take() {
                        *slot = val;
                    }
                });
            }
        }
    }
    count
}

impl StarModel {
    /// Return the append-only write log attached to `self.controls`.
    #[must_use]
    pub const fn controls_write_log(&self) -> &ControlWriteLog {
        self.controls.write_log()
    }

    /// Return the append-only write log attached to `self.job`.
    #[must_use]
    pub const fn job_write_log(&self) -> &ControlWriteLog {
        self.job.write_log()
    }

    /// Return the append-only write log attached to `self.eos_config`.
    #[must_use]
    pub const fn eos_write_log(&self) -> &ControlWriteLog {
        self.eos_config.write_log()
    }

    /// Return the append-only write log attached to `self.kap_config`.
    #[must_use]
    pub const fn kap_write_log(&self) -> &ControlWriteLog {
        self.kap_config.write_log()
    }

    /// Replace selected frozen control structs from a snapshot, photo, or
    /// replay source, recording a `"restore"` baseline event on each updated
    /// write log.
    pub fn restore_controls_snapshot(
        &mut self,
        stage_id: &str,
        snapshot_source: &str,
        controls: Option<StarControls>,
        job: Option<StarJobControls>,
        eos_config: Option<EosConfig>,
        kap_config: Option<KapConfig>,
    ) {
        if let Some(c) = controls {
            self.controls = FrozenControls::restore_snapshot(
                c,
                stage_id,
                "controls",
                snapshot_source,
            );
        }
        if let Some(j) = job {
            self.job = FrozenControls::restore_snapshot(
                j,
                stage_id,
                "star_job",
                snapshot_source,
            );
        }
        if let Some(e) = eos_config {
            self.eos_config = FrozenControls::restore_snapshot(
                e,
                stage_id,
                "eos",
                snapshot_source,
            );
        }
        if let Some(k) = kap_config {
            self.kap_config = FrozenControls::restore_snapshot(
                k,
                stage_id,
                "kap",
                snapshot_source,
            );
        }
    }

    /// Initialize `eos_config` and `kap_config` on a freshly built model from
    /// the active stage's input source.
    pub(crate) fn set_initial_eos_kap(
        &mut self,
        stage_id: &str,
        input_source: &str,
        eos_config: &EosConfig,
        kap_config: KapConfig,
    ) {
        self.eos_config = FrozenControls::freeze_initial(
            *eos_config,
            stage_id,
            "eos",
            input_source,
        );
        self.kap_config = FrozenControls::freeze_initial(
            kap_config,
            stage_id,
            "kap",
            input_source,
        );
    }

    /// Freeze a new stage's inlist-loaded baseline controls tagged with
    /// `stage_id` before applying carried or reconciled writes through the
    /// recorded `with_internal_*_diff` path.
    pub(crate) fn freeze_stage_baseline(
        &mut self,
        stage_id: &str,
        input_source: &str,
        controls: StarControls,
        job: StarJobControls,
        eos_config: &EosConfig,
        kap_config: KapConfig,
    ) {
        self.controls = FrozenControls::freeze_initial(
            controls,
            stage_id,
            "controls",
            input_source,
        );
        self.job = FrozenControls::freeze_initial(
            job,
            stage_id,
            "star_job",
            input_source,
        );
        self.eos_config = FrozenControls::freeze_initial(
            *eos_config,
            stage_id,
            "eos",
            input_source,
        );
        self.kap_config = FrozenControls::freeze_initial(
            kap_config,
            stage_id,
            "kap",
            input_source,
        );
    }

    fn apply_single_key_with_kind(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        value: &ProvenanceValue,
        kind: WriteKind,
        actor: &str,
        reason: Option<&str>,
    ) -> Result<(), OverrideError> {
        let nl_l = namelist.trim().to_ascii_lowercase();
        let key_l = key.trim().to_ascii_lowercase();
        let mn = i64::try_from(self.model_number).ok();
        match nl_l.as_str() {
            "controls" => {
                let mut ctrl_next = self.controls.get().clone();
                let mut job_next = self.job.get().clone();
                let mut unwired = ControlsUnwiredState::default();
                let mut nml = ControlsNamelistBuffer::default();
                set_controls_for_writing(
                    &ctrl_next,
                    &job_next,
                    &unwired,
                    &mut nml,
                );
                let assign = NamelistAssignment {
                    name: key_l.clone(),
                    subscript: subscript.map(str::to_owned),
                    value: to_control_value(value),
                    line_number: 0,
                };
                apply_control_assignment(
                    &mut ctrl_next,
                    &mut job_next,
                    &mut unwired,
                    &mut nml,
                    &assign,
                )
                .map_err(|e| map_assignment_err(&nl_l, &key_l, &e))?;
                let mut c_diffs = Vec::new();
                diff_star_controls(
                    self.controls.get(),
                    &ctrl_next,
                    "controls",
                    None,
                    &mut c_diffs,
                );
                let mut j_diffs = Vec::new();
                diff_star_job_controls(
                    self.job.get(),
                    &job_next,
                    "star_job",
                    None,
                    &mut j_diffs,
                );
                commit_diffs(
                    &mut self.controls,
                    Some(ctrl_next),
                    c_diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                commit_diffs(
                    &mut self.job,
                    Some(job_next),
                    j_diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                Ok(())
            }
            "star_job" => {
                let mut job_next = self.job.get().clone();
                let mut ctrl_next = self.controls.get().clone();
                let mut unwired = StarJobUnwiredState::default();
                let mut nml = StarJobNamelistBuffer::default();
                set_star_job_controls_for_writing(
                    &job_next,
                    &ctrl_next.rsp2,
                    &unwired,
                    &mut nml,
                );
                let assign = NamelistAssignment {
                    name: key_l.clone(),
                    subscript: subscript.map(str::to_owned),
                    value: to_control_value(value),
                    line_number: 0,
                };
                apply_star_job_assignment(
                    &mut job_next,
                    &mut ctrl_next.rsp2,
                    &mut unwired,
                    &mut nml,
                    &assign,
                )
                .map_err(|e| map_assignment_err(&nl_l, &key_l, &e))?;
                let mut j_diffs = Vec::new();
                diff_star_job_controls(
                    self.job.get(),
                    &job_next,
                    "star_job",
                    None,
                    &mut j_diffs,
                );
                let mut c_diffs = Vec::new();
                diff_star_controls(
                    self.controls.get(),
                    &ctrl_next,
                    "controls",
                    None,
                    &mut c_diffs,
                );
                commit_diffs(
                    &mut self.job,
                    Some(job_next),
                    j_diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                commit_diffs(
                    &mut self.controls,
                    Some(ctrl_next),
                    c_diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                Ok(())
            }
            "eos" => {
                let mut next = *self.eos_config.get();
                apply_eos_field(&mut next, &key_l, subscript, value)?;
                let mut diffs = Vec::new();
                diff_eos_config(
                    self.eos_config.get(),
                    &next,
                    "eos",
                    None,
                    &mut diffs,
                );
                commit_diffs(
                    &mut self.eos_config,
                    Some(next),
                    diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                Ok(())
            }
            "kap" => {
                let mut next = self.kap_config.get().clone();
                apply_kap_field(&mut next, &key_l, subscript, value)?;
                let mut diffs = Vec::new();
                diff_kap_config(
                    self.kap_config.get(),
                    &next,
                    "kap",
                    None,
                    &mut diffs,
                );
                commit_diffs(
                    &mut self.kap_config,
                    Some(next),
                    diffs,
                    kind,
                    mn,
                    actor,
                    Some(actor),
                    reason,
                    None,
                );
                Ok(())
            }
            _ => Err(OverrideError::UnknownControl {
                namelist: nl_l,
                key: key_l,
            }),
        }
    }

    /// Apply an audited `CFG-RTW-002` single-key explicit override across
    /// `controls`, `star_job`, `eos`, or `kap`, failing closed before mutation.
    ///
    /// # Errors
    /// Returns [`OverrideError`] on blank `actor`/`reason`, unknown namelist
    /// or key, invalid subscript, or type mismatch.
    pub fn override_control(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        value: &ProvenanceValue,
        actor: &str,
        reason: &str,
    ) -> Result<(), OverrideError> {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        self.apply_single_key_with_kind(
            namelist,
            key,
            subscript,
            value,
            WriteKind::ExplicitOverride,
            actor,
            Some(reason),
        )
    }

    /// Apply an audited batch `CFG-RTW-002` override to `self.controls`,
    /// recording every bit-exact field diff as `WriteKind::ExplicitOverride`.
    ///
    /// # Errors
    /// Returns [`OverrideError::EmptyActor`] or [`OverrideError::EmptyReason`]
    /// before invoking `f`.
    pub fn override_controls_with(
        &mut self,
        actor: &str,
        reason: &str,
        f: impl FnOnce(&mut StarControls),
    ) -> Result<usize, OverrideError> {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let mut next = self.controls.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_controls(self.controls.get(), &next, "controls", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        Ok(commit_diffs(
            &mut self.controls,
            Some(next),
            diffs,
            WriteKind::ExplicitOverride,
            mn,
            actor,
            Some(actor),
            Some(reason),
            None,
        ))
    }

    /// Apply an audited batch `CFG-RTW-002` override to `self.job`.
    ///
    /// # Errors
    /// Returns [`OverrideError::EmptyActor`] or [`OverrideError::EmptyReason`]
    /// before invoking `f`.
    pub fn override_job_with(
        &mut self,
        actor: &str,
        reason: &str,
        f: impl FnOnce(&mut StarJobControls),
    ) -> Result<usize, OverrideError> {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let mut next = self.job.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_job_controls(self.job.get(), &next, "star_job", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        Ok(commit_diffs(
            &mut self.job,
            Some(next),
            diffs,
            WriteKind::ExplicitOverride,
            mn,
            actor,
            Some(actor),
            Some(reason),
            None,
        ))
    }

    /// Apply an audited batch `CFG-RTW-002` override to `self.eos_config`.
    ///
    /// # Errors
    /// Returns [`OverrideError::EmptyActor`] or [`OverrideError::EmptyReason`]
    /// before invoking `f`.
    pub fn override_eos_config_with(
        &mut self,
        actor: &str,
        reason: &str,
        f: impl FnOnce(&mut EosConfig),
    ) -> Result<usize, OverrideError> {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let mut next = *self.eos_config.get();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_eos_config(self.eos_config.get(), &next, "eos", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        Ok(commit_diffs(
            &mut self.eos_config,
            Some(next),
            diffs,
            WriteKind::ExplicitOverride,
            mn,
            actor,
            Some(actor),
            Some(reason),
            None,
        ))
    }

    /// Apply an audited batch `CFG-RTW-002` override to `self.kap_config`.
    ///
    /// # Errors
    /// Returns [`OverrideError::EmptyActor`] or [`OverrideError::EmptyReason`]
    /// before invoking `f`.
    pub fn override_kap_config_with(
        &mut self,
        actor: &str,
        reason: &str,
        f: impl FnOnce(&mut KapConfig),
    ) -> Result<usize, OverrideError> {
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let mut next = self.kap_config.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_kap_config(self.kap_config.get(), &next, "kap", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        Ok(commit_diffs(
            &mut self.kap_config,
            Some(next),
            diffs,
            WriteKind::ExplicitOverride,
            mn,
            actor,
            Some(actor),
            Some(reason),
            None,
        ))
    }

    /// Apply an audited `CFG-RTW-002` `ExtrasHook` single-key write.
    ///
    /// # Errors
    /// Returns [`OverrideError`] on unknown namelist/key, bad subscript, or
    /// type mismatch before mutating state.
    pub fn apply_extras_control_write(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        value: &ProvenanceValue,
        actor: &str,
    ) -> Result<(), OverrideError> {
        self.apply_single_key_with_kind(
            namelist,
            key,
            subscript,
            value,
            WriteKind::ExtrasHook,
            actor,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-002` `ExtrasHook` batch diff to `self.controls`.
    pub fn apply_extras_controls_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut StarControls),
    ) -> usize {
        let mut next = self.controls.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_controls(self.controls.get(), &next, "controls", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.controls,
            Some(next),
            diffs,
            WriteKind::ExtrasHook,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-002` `ExtrasHook` batch diff to `self.job`.
    pub fn apply_extras_job_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut StarJobControls),
    ) -> usize {
        let mut next = self.job.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_job_controls(self.job.get(), &next, "star_job", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.job,
            Some(next),
            diffs,
            WriteKind::ExtrasHook,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-002` `ExtrasHook` batch diff to `self.eos_config`.
    pub fn apply_extras_eos_config_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut EosConfig),
    ) -> usize {
        let mut next = *self.eos_config.get();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_eos_config(self.eos_config.get(), &next, "eos", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.eos_config,
            Some(next),
            diffs,
            WriteKind::ExtrasHook,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-002` `ExtrasHook` batch diff to `self.kap_config`.
    pub fn apply_extras_kap_config_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut KapConfig),
    ) -> usize {
        let mut next = self.kap_config.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_kap_config(self.kap_config.get(), &next, "kap", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.kap_config,
            Some(next),
            diffs,
            WriteKind::ExtrasHook,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-001` `StarJobAction` single-key write.
    ///
    /// # Errors
    /// Returns [`OverrideError`] on unknown namelist/key, bad subscript, or
    /// type mismatch before mutating state.
    pub fn apply_star_job_control_write(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
        value: &ProvenanceValue,
        actor: &str,
    ) -> Result<(), OverrideError> {
        self.apply_single_key_with_kind(
            namelist,
            key,
            subscript,
            value,
            WriteKind::StarJobAction,
            actor,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-001` `StarJobAction` batch diff to `self.controls`.
    pub fn apply_star_job_controls_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut StarControls),
    ) -> usize {
        let mut next = self.controls.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_controls(self.controls.get(), &next, "controls", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.controls,
            Some(next),
            diffs,
            WriteKind::StarJobAction,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-001` `StarJobAction` batch diff to `self.job`.
    pub fn apply_star_job_job_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut StarJobControls),
    ) -> usize {
        let mut next = self.job.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_star_job_controls(self.job.get(), &next, "star_job", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.job,
            Some(next),
            diffs,
            WriteKind::StarJobAction,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-001` `StarJobAction` batch diff to `self.eos_config`.
    pub fn apply_star_job_eos_config_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut EosConfig),
    ) -> usize {
        let mut next = *self.eos_config.get();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_eos_config(self.eos_config.get(), &next, "eos", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.eos_config,
            Some(next),
            diffs,
            WriteKind::StarJobAction,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Apply an audited `CFG-RTW-001` `StarJobAction` batch diff to `self.kap_config`.
    pub fn apply_star_job_kap_config_diff(
        &mut self,
        actor: &str,
        f: impl FnOnce(&mut KapConfig),
    ) -> usize {
        let mut next = self.kap_config.get().clone();
        f(&mut next);
        let mut diffs = Vec::new();
        diff_kap_config(self.kap_config.get(), &next, "kap", None, &mut diffs);
        let mn = i64::try_from(self.model_number).ok();
        commit_diffs(
            &mut self.kap_config,
            Some(next),
            diffs,
            WriteKind::StarJobAction,
            mn,
            actor,
            Some(actor),
            None,
            None,
        )
    }

    /// Run `f` on a local clone of `self.controls`, recording every bit-exact
    /// change as `WriteKind::MesaInternalWrite` (`CFG-RTW-003`).
    pub fn with_internal_controls_diff<R>(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        f: impl FnOnce(&mut StarControls) -> R,
    ) -> R {
        let mut next = self.controls.get().clone();
        let out = f(&mut next);
        let mut diffs = Vec::new();
        diff_star_controls(self.controls.get(), &next, "controls", None, &mut diffs);
        if !diffs.is_empty() {
            let mn = i64::try_from(self.model_number).ok();
            commit_diffs(
                &mut self.controls,
                Some(next),
                diffs,
                WriteKind::MesaInternalWrite,
                mn,
                mesa_ref,
                None,
                None,
                Some(site_id),
            );
        }
        out
    }

    /// Run `f` on a local clone of `self.job`, recording every bit-exact change
    /// as `WriteKind::MesaInternalWrite` (`CFG-RTW-003`).
    pub fn with_internal_job_diff<R>(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        f: impl FnOnce(&mut StarJobControls) -> R,
    ) -> R {
        let mut next = self.job.get().clone();
        let out = f(&mut next);
        let mut diffs = Vec::new();
        diff_star_job_controls(self.job.get(), &next, "star_job", None, &mut diffs);
        if !diffs.is_empty() {
            let mn = i64::try_from(self.model_number).ok();
            commit_diffs(
                &mut self.job,
                Some(next),
                diffs,
                WriteKind::MesaInternalWrite,
                mn,
                mesa_ref,
                None,
                None,
                Some(site_id),
            );
        }
        out
    }

    /// Run `f` on a local clone of `self.eos_config`, recording every bit-exact
    /// change as `WriteKind::MesaInternalWrite` (`CFG-RTW-003`).
    pub fn with_internal_eos_config_diff<R>(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        f: impl FnOnce(&mut EosConfig) -> R,
    ) -> R {
        let mut next = *self.eos_config.get();
        let out = f(&mut next);
        let mut diffs = Vec::new();
        diff_eos_config(self.eos_config.get(), &next, "eos", None, &mut diffs);
        if !diffs.is_empty() {
            let mn = i64::try_from(self.model_number).ok();
            commit_diffs(
                &mut self.eos_config,
                Some(next),
                diffs,
                WriteKind::MesaInternalWrite,
                mn,
                mesa_ref,
                None,
                None,
                Some(site_id),
            );
        }
        out
    }

    /// Run `f` on a local clone of `self.kap_config`, recording every bit-exact
    /// change as `WriteKind::MesaInternalWrite` (`CFG-RTW-003`).
    pub fn with_internal_kap_config_diff<R>(
        &mut self,
        site_id: &str,
        mesa_ref: &str,
        f: impl FnOnce(&mut KapConfig) -> R,
    ) -> R {
        let mut next = self.kap_config.get().clone();
        let out = f(&mut next);
        let mut diffs = Vec::new();
        diff_kap_config(self.kap_config.get(), &next, "kap", None, &mut diffs);
        if !diffs.is_empty() {
            let mn = i64::try_from(self.model_number).ok();
            commit_diffs(
                &mut self.kap_config,
                Some(next),
                diffs,
                WriteKind::MesaInternalWrite,
                mn,
                mesa_ref,
                None,
                None,
                Some(site_id),
            );
        }
        out
    }
}

fn map_assignment_err(
    namelist: &str,
    key: &str,
    err: &crate::controls::StarError,
) -> OverrideError {
    let msg = err.to_string();
    if msg.contains("unknown &") {
        OverrideError::UnknownControl {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
        }
    } else if msg.contains("cannot be indexed") || msg.contains("subscript") {
        OverrideError::InvalidSubscript {
            namelist: namelist.to_owned(),
            key: key.to_owned(),
            subscript: msg,
        }
    } else {
        OverrideError::ValidationFailed { message: msg }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_model() -> StarModel {
        StarModel::new(
            2,
            Vec::new(),
            StarJobControls::default(),
            StarControls::default(),
        )
    }

    #[test]
    fn override_methods_fail_closed_on_blank_metadata_and_bad_keys() {
        let mut model = sample_model();
        let z0 = model.controls.initial_z.to_bits();

        assert_eq!(
            model.override_control(
                "controls",
                "initial_z",
                None,
                &ProvenanceValue::float(0.01),
                "   ",
                "reason",
            ),
            Err(OverrideError::EmptyActor)
        );
        assert_eq!(
            model.override_control(
                "controls",
                "initial_z",
                None,
                &ProvenanceValue::float(0.01),
                "test:actor",
                "\t",
            ),
            Err(OverrideError::EmptyReason)
        );
        assert_eq!(
            model.override_controls_with("", "reason", |c| c.initial_z = 0.01),
            Err(OverrideError::EmptyActor)
        );
        assert_eq!(
            model.override_job_with("actor", "", |j| j.show_log_description_at_start = false),
            Err(OverrideError::EmptyReason)
        );
        assert_eq!(
            model.override_eos_config_with(" ", "reason", |e| e.use_cms = true),
            Err(OverrideError::EmptyActor)
        );
        assert_eq!(
            model.override_kap_config_with("actor", " ", |k| k.zbase = 0.01),
            Err(OverrideError::EmptyReason)
        );
        assert!(matches!(
            model.override_control(
                "unknown",
                "initial_z",
                None,
                &ProvenanceValue::float(0.01),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            model.override_control(
                "eos",
                "no_such_eos_key",
                None,
                &ProvenanceValue::Bool(true),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::UnknownControl { .. })
        ));
        assert!(matches!(
            model.override_control(
                "kap",
                "kap_ctrl",
                Some("0"),
                &ProvenanceValue::float(1.0),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::InvalidSubscript { .. })
        ));
        assert!(matches!(
            model.override_control(
                "kap",
                "zbase",
                None,
                &ProvenanceValue::Bool(true),
                "test:actor",
                "reason",
            ),
            Err(OverrideError::TypeMismatch { .. })
        ));

        assert_eq!(model.controls.initial_z.to_bits(), z0);
        assert_eq!(model.controls_write_log().events().len(), 1);
        assert_eq!(model.job_write_log().events().len(), 1);
        assert_eq!(model.eos_write_log().events().len(), 1);
        assert_eq!(model.kap_write_log().events().len(), 1);
        assert_eq!(
            model.controls_write_log().events()[0].key,
            "__freeze_initial__"
        );
    }

    #[test]
    fn controls_diff_preserves_neg_zero_and_nan_payloads_and_skips_equal_bits() {
        let mut model = sample_model();
        let neg_zero = -0.0_f64;
        let pos_zero = 0.0_f64;
        let nan_a = f64::from_bits(0x7ff8_0000_0000_0001);
        let nan_b = f64::from_bits(0x7ff8_0000_0000_0002);

        let n0 = model
            .override_controls_with("test:bits", "seed -0.0", |c| {
                c.initial_z = neg_zero;
            })
            .expect("seed -0.0");
        assert_eq!(n0, 1);

        // Equal `-0.0` bits produce zero additional events.
        model.with_internal_controls_diff(
            "test:site:bits",
            "spyres:test_internal_write",
            |c| c.initial_z = neg_zero,
        );
        assert_eq!(model.controls_write_log().events().len(), 2);

        // `-0.0 -> +0.0` records a sign-bit change.
        model.with_internal_controls_diff(
            "test:site:bits",
            "spyres:test_internal_write",
            |c| c.initial_z = pos_zero,
        );
        // `nan_a` then identical `nan_a` (no-op) then distinct `nan_b`.
        model.with_internal_controls_diff(
            "test:site:bits",
            "spyres:test_internal_write",
            |c| c.initial_z = nan_a,
        );
        model.with_internal_controls_diff(
            "test:site:bits",
            "spyres:test_internal_write",
            |c| c.initial_z = nan_a,
        );
        model.with_internal_controls_diff(
            "test:site:bits",
            "spyres:test_internal_write",
            |c| c.initial_z = nan_b,
        );

        let ev = model.controls_write_log().events();
        assert_eq!(ev.len(), 5);
        assert_eq!(ev[0].kind, WriteKind::StageDefault);
        assert_eq!(ev[1].kind, WriteKind::ExplicitOverride);
        assert_eq!(ev[2].kind, WriteKind::MesaInternalWrite);
        assert_eq!(ev[2].old_value, Some(ProvenanceValue::float(neg_zero)));
        assert_eq!(ev[2].value, ProvenanceValue::float(pos_zero));
        assert_eq!(ev[3].value, ProvenanceValue::float(nan_a));
        assert_eq!(ev[4].value, ProvenanceValue::float(nan_b));

        let notes = model.controls_write_log().internal_write_notes();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].site_id, "test:site:bits");
        assert_eq!(notes[0].count, 3);
        assert_eq!(notes[0].last_new_value, ProvenanceValue::float(nan_b));
    }

    #[test]
    fn array_slots_and_write_kinds_record_one_based_subscripts() {
        let mut model = sample_model();
        model
            .override_control(
                "eos",
                "eos_ctrl",
                Some("3"),
                &ProvenanceValue::float(4.25),
                "test:eos",
                "set eos_ctrl slot 3",
            )
            .expect("override eos_ctrl(3)");
        let eos_ev = &model.eos_write_log().events()[1];
        assert_eq!(eos_ev.namelist, "eos");
        assert_eq!(eos_ev.key, "eos_ctrl");
        assert_eq!(eos_ev.subscript.as_deref(), Some("3"));
        assert_eq!(eos_ev.kind, WriteKind::ExplicitOverride);

        model
            .apply_extras_control_write(
                "kap",
                "kap_character_ctrl",
                Some("2"),
                &ProvenanceValue::String(String::from("tag")),
                "extras:kap_hook",
            )
            .expect("extras kap_character_ctrl(2)");
        let kap_ev = &model.kap_write_log().events()[1];
        assert_eq!(kap_ev.namelist, "kap");
        assert_eq!(kap_ev.key, "kap_character_ctrl");
        assert_eq!(kap_ev.subscript.as_deref(), Some("2"));
        assert_eq!(kap_ev.kind, WriteKind::ExtrasHook);

        let sj_n = model.apply_star_job_controls_diff("star_job:test", |c| {
            c.x_ctrl[0] = 7.5;
        });
        assert_eq!(sj_n, 1);
        let sj_ev = &model.controls_write_log().events()[1];
        assert_eq!(sj_ev.key, "x_ctrl");
        assert_eq!(sj_ev.subscript.as_deref(), Some("1"));
        assert_eq!(sj_ev.kind, WriteKind::StarJobAction);

        let j_n = model.apply_extras_job_diff("extras:job_hook", |j| {
            j.save_model_when_terminate = true;
        });
        assert_eq!(j_n, 1);
        let j_ev = &model.job_write_log().events()[1];
        assert_eq!(j_ev.namelist, "star_job");
        assert_eq!(j_ev.key, "save_model_when_terminate");
        assert_eq!(j_ev.kind, WriteKind::ExtrasHook);
    }
}
