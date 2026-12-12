// SPDX-License-Identifier: GPL-3.0-or-later
//! `&star_job` and `&controls` RSP / RSP2 namelist population (`ctrls_io.f90`).

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::inlist::parser::SectionControls;

/// Populates [`RspConfig`] and [`Rsp2Controls`] from `&star_job` and `&controls`.
pub(crate) fn populate_rsp_inlist(
    sj: Option<&SectionControls>,
    ctrl: Option<&SectionControls>,
    _job: &mut StarJobControls,
    c: &mut StarControls,
) -> Result<(), StarError> {
    if let Some(sj) = sj {
        // The flag changes apply to the loaded or built model in
        // `do_star_job_controls_after` (`star/job/run_star_support.f90:
        // 2094-2106`, `crate::init::job_flags::do_star_job_rsp_flags`), so
        // the reader leaves `RSP_flag` and `RSP2_flag` alone.
        if let Some(b) = sj.try_get_bool("star_job", "change_rsp_flag")? {
            c.rsp2.change_rsp_flag = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "change_initial_rsp_flag")? {
            c.rsp2.change_initial_rsp_flag = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "new_rsp_flag")? {
            c.rsp2.new_rsp_flag = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "change_rsp2_flag")? {
            c.rsp2.change_rsp2_flag = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "change_initial_rsp2_flag")? {
            c.rsp2.change_initial_rsp2_flag = b;
        }
        if let Some(v) =
            sj.try_get_i64("star_job", "change_rsp2_flag_at_model_number")?
        {
            c.rsp2.change_rsp2_flag_at_model_number = v as isize;
        }
        if let Some(b) = sj.try_get_bool("star_job", "new_rsp2_flag")? {
            c.rsp2.new_rsp2_flag = b;
        }
        if let Some(b) = sj.try_get_bool("star_job", "create_rsp2_model")? {
            c.rsp2.create_rsp2_model = b;
        }
    }
    let Some(ctrl) = ctrl else {
        return Ok(());
    };
    let r = &mut c.rsp;
    for (k, dst) in [
        ("rsp_alfa", &mut r.alfa),
        ("rsp_alfac", &mut r.alfac),
        ("rsp_alfas", &mut r.alfas),
        ("rsp_alfad", &mut r.alfad),
        ("rsp_alfap", &mut r.alfap),
        ("rsp_alfat", &mut r.alfat),
        ("rsp_alfam", &mut r.alfam),
        ("rsp_gammar", &mut r.gammar),
        ("rsp_cq", &mut r.cq),
        ("rsp_zsh", &mut r.zsh),
        ("rsp_qvisc_linear", &mut r.qvisc_linear),
        ("rsp_qvisc_quadratic", &mut r.qvisc_quadratic),
        ("rsp_efl0", &mut r.efl0),
        ("rsp_theta", &mut r.theta),
        ("rsp_thetat", &mut r.thetat),
        ("rsp_thetae", &mut r.thetae),
        ("rsp_thetaq", &mut r.thetaq),
        ("rsp_thetau", &mut r.thetau),
        ("rsp_wtr", &mut r.wtr),
        ("rsp_wtc", &mut r.wtc),
        ("rsp_wtt", &mut r.wtt),
        ("rsp_gam", &mut r.gam),
        ("rsp_t_anchor", &mut r.t_anchor),
        ("rsp_t_inner", &mut r.t_inner),
        ("rsp_dq_1_factor", &mut r.dq_1_factor),
        ("rsp_t_anchor_tolerance", &mut r.t_anchor_tolerance),
        ("rsp_t_inner_tolerance", &mut r.t_inner_tolerance),
        ("rsp_relax_dm_tolerance", &mut r.relax_dm_tolerance),
        ("rsp_kick_vsurf_km_per_sec", &mut r.kick_vsurf_km_per_sec),
        ("rsp_fraction_1st_overtone", &mut r.fraction_1st_overtone),
        ("rsp_fraction_2nd_overtone", &mut r.fraction_2nd_overtone),
        ("rsp_avel", &mut r.avel),
        ("rsp_arnd", &mut r.arnd),
        ("rsp_default_periodlin", &mut r.default_periodlin),
        ("rsp_min_max_r_for_periods", &mut r.min_max_r_for_periods),
        ("rsp_min_deltar_for_periods", &mut r.min_deltar_for_periods),
        (
            "rsp_min_period_div_periodlin",
            &mut r.min_period_div_periodlin,
        ),
        ("rsp_grekm_avg_abs_frac_new", &mut r.grekm_avg_abs_frac_new),
        ("rsp_grekm_avg_abs_limit", &mut r.grekm_avg_abs_limit),
        ("rsp_initial_dt_factor", &mut r.initial_dt_factor),
        (
            "rsp_v_div_cs_threshold_for_dt_limit",
            &mut r.v_div_cs_threshold_for_dt_limit,
        ),
        (
            "rsp_max_dt_times_min_dr_div_cs",
            &mut r.max_dt_times_min_dr_div_cs,
        ),
        (
            "rsp_max_dt_times_min_rad_diff_time",
            &mut r.max_dt_times_min_rad_diff_time,
        ),
        ("rsp_max_dt", &mut r.max_dt),
        (
            "rsp_tau_surf_for_atm_grey_with_kap",
            &mut r.tau_surf_for_atm_grey_with_kap,
        ),
        ("rsp_psurf", &mut r.psurf),
        (
            "set_rsp_psurf_to_multiple_of_initial_p1",
            &mut r.set_psurf_to_multiple_of_initial_p1,
        ),
        ("rsp_surface_tau", &mut r.surface_tau),
        ("rsp_tol_max_corr", &mut r.tol_max_corr),
        ("rsp_tol_max_resid", &mut r.tol_max_resid),
        ("rsp_nz_div_ibotom", &mut r.nz_div_ibotom),
        (
            "rsp_min_tau_for_turbulent_flux",
            &mut r.min_tau_for_turbulent_flux,
        ),
        ("rsp_kap_density_factor", &mut r.kap_density_factor),
        (
            "min_logt_for_opacity_factor_off",
            &mut r.min_logt_for_opacity_factor_off,
        ),
        (
            "min_logt_for_opacity_factor_on",
            &mut r.min_logt_for_opacity_factor_on,
        ),
        (
            "max_logt_for_opacity_factor_on",
            &mut r.max_logt_for_opacity_factor_on,
        ),
        (
            "max_logt_for_opacity_factor_off",
            &mut r.max_logt_for_opacity_factor_off,
        ),
        ("max_timestep_factor", &mut r.max_timestep_factor),
        ("max_timestep", &mut r.max_timestep),
        ("force_timestep", &mut r.force_timestep),
        ("force_timestep_min", &mut r.force_timestep_min),
    ] {
        ctrl.try_f64_into("controls", dst, k)?;
    }
    for (k, dst) in [
        ("rsp_relax_initial_model", &mut r.relax_initial_model),
        (
            "rsp_relax_alfap_before_alfat",
            &mut r.relax_alfap_before_alfat,
        ),
        (
            "rsp_relax_adjust_inner_mass_distribution",
            &mut r.relax_adjust_inner_mass_distribution,
        ),
        ("rsp_use_prad_for_psurf", &mut r.use_prad_for_psurf),
        (
            "rsp_use_atm_grey_with_kap_for_psurf",
            &mut r.use_atm_grey_with_kap_for_psurf,
        ),
        ("rsp_fixed_psurf", &mut r.fixed_psurf),
        ("rsp_write_map", &mut r.write_map),
        (
            "use_other_rsp_linear_analysis",
            &mut r.use_other_rsp_linear_analysis,
        ),
        (
            "use_other_rsp_build_model",
            &mut r.use_other_rsp_build_model,
        ),
        ("use_rsp_new_start_scheme", &mut r.use_rsp_new_start_scheme),
        ("rsp_do_check_omega", &mut r.do_check_omega),
        ("rsp_hydro_only", &mut r.hydro_only),
        ("rsp_report_limit_dt", &mut r.report_limit_dt),
        (
            "rsp_report_undercorrections",
            &mut r.report_undercorrections,
        ),
        ("rsp_trace_rsp_build_model", &mut r.trace_rsp_build_model),
        ("rsp_testing", &mut r.testing),
    ] {
        ctrl.try_bool_into("controls", dst, k)?;
    }
    for (k, dst) in [
        ("rsp_nz", &mut r.nz),
        ("rsp_nz_outer", &mut r.nz_outer),
        ("rsp_max_outer_dm_tries", &mut r.max_outer_dm_tries),
        ("rsp_max_inner_scale_tries", &mut r.max_inner_scale_tries),
        ("rsp_relax_max_tries", &mut r.relax_max_tries),
        ("rsp_nmodes", &mut r.nmodes),
        (
            "rsp_mode_for_setting_periodlin",
            &mut r.mode_for_setting_periodlin,
        ),
        ("rsp_max_iters_per_try", &mut r.max_iters_per_try),
        ("rsp_max_retries_per_step", &mut r.max_retries_per_step),
    ] {
        ctrl.try_usize_into("controls", dst, k, 0)?;
    }
    ctrl.try_usize_into(
        "controls",
        &mut r.map_zone_interval,
        "rsp_map_zone_interval",
        1,
    )?;
    for (k, dst) in [
        ("rsp_work_period", &mut r.work_period),
        ("rsp_map_first_period", &mut r.map_first_period),
        ("rsp_map_last_period", &mut r.map_last_period),
    ] {
        ctrl.try_isize_into("controls", dst, k)?;
    }
    for (k, dst) in [
        ("rsp_work_filename", &mut r.work_filename),
        ("rsp_map_columns_filename", &mut r.map_columns_filename),
        ("rsp_map_filename", &mut r.map_filename),
        ("rsp_map_history_filename", &mut r.map_history_filename),
    ] {
        ctrl.try_str_into("controls", dst, k)?;
    }

    let r2 = &mut c.rsp2;
    for (k, dst) in [
        ("rsp2_alfad", &mut r2.alfad),
        ("rsp2_alfap", &mut r2.alfap),
        ("rsp2_alfat", &mut r2.alfat),
        ("rsp2_alfam", &mut r2.alfam),
        ("rsp2_alfar", &mut r2.alfar),
        ("rsp2_lsurf_factor", &mut r2.lsurf_factor),
        ("rsp2_w_fix_if_neg", &mut r2.w_fix_if_neg),
        ("rsp2_w_min_for_damping", &mut r2.w_min_for_damping),
        ("rsp2_source_seed", &mut r2.source_seed),
        ("rsp2_t_anchor", &mut r2.t_anchor),
        ("rsp2_dq_1_factor", &mut r2.dq_1_factor),
        ("rsp2_nz_div_ibotom", &mut r2.nz_div_ibotom),
    ] {
        ctrl.try_f64_into("controls", dst, k)?;
    }
    for (k, dst) in [
        ("rsp2_use_l_eqn_at_surface", &mut r2.use_l_eqn_at_surface),
        ("rsp2_assume_hse", &mut r2.assume_hse),
        (
            "rsp2_use_rsp_eqn_for_y_face",
            &mut r2.use_rsp_eqn_for_y_face,
        ),
        (
            "rsp2_use_mass_interp_face_values",
            &mut r2.use_mass_interp_face_values,
        ),
        ("rsp2_use_stellingwerf_lr", &mut r2.use_stellingwerf_lr),
        ("rsp2_remesh_when_load", &mut r2.remesh_when_load),
        (
            "use_tdc_enthalpy_flux_limiter",
            &mut r2.use_tdc_enthalpy_flux_limiter,
        ),
    ] {
        ctrl.try_bool_into("controls", dst, k)?;
    }
    for (k, dst) in [
        (
            "rsp2_num_outermost_cells_forced_nonturbulent",
            &mut r2.num_outermost_cells_forced_nonturbulent,
        ),
        (
            "rsp2_num_innermost_cells_forced_nonturbulent",
            &mut r2.num_innermost_cells_forced_nonturbulent,
        ),
        ("rsp2_nz", &mut r2.nz),
        ("rsp2_nz_outer", &mut r2.nz_outer),
        (
            "rsp2_target_steps_per_cycle",
            &mut r2.target_steps_per_cycle,
        ),
    ] {
        ctrl.try_usize_into("controls", dst, k, 0)?;
    }
    for (k, dst) in [
        ("rsp2_max_num_periods", &mut r2.max_num_periods),
        ("rsp2_work_period", &mut r2.work_period),
    ] {
        ctrl.try_isize_into("controls", dst, k)?;
    }
    ctrl.try_str_into("controls", &mut r2.work_filename, "rsp2_work_filename")?;
    Ok(())
}
