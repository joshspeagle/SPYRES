// SPDX-License-Identifier: GPL-3.0-or-later
//! Exhaustive bit-exact SHA-256 digest for [`BinaryInlistControls`] (`#1827`).

use spyres_star::controls::digest::{
    diff_recorded_entries, ControlDigestRecorder,
};

use crate::inlist::controls::BinaryInlistControls;

#[allow(clippy::too_many_lines)]
fn rec_binary_controls(
    val: &BinaryInlistControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let BinaryInlistControls {
        inlist_names,
        binary_history_columns_file,
        evolve_both_stars,
        change_initial_ignore_rlof_flag,
        change_ignore_rlof_flag,
        new_ignore_rlof_flag,
        change_point_mass_i,
        change_initial_point_mass_i,
        new_point_mass_i,
        change_m1,
        change_initial_m1,
        new_m1,
        change_m2,
        change_initial_m2,
        new_m2,
        change_separation_eccentricity,
        change_initial_separation_eccentricity,
        change_period_eccentricity,
        change_initial_period_eccentricity,
        new_separation,
        new_period,
        new_eccentricity,
        log_directory,
        history_name,
        history_interval,
        append_to_star_history,
        m1_msun,
        m2_msun,
        initial_period_in_days,
        initial_separation_in_rsuns,
        initial_eccentricity,
        min_eccentricity,
        max_eccentricity,
        max_abs_edot_tidal,
        initial_bh_spin,
        keep_donor_fixed,
        mdot_limit_donor_switch,
        mdot_scheme,
        max_tries_to_achieve,
        solver_type,
        implicit_scheme_tolerance,
        implicit_scheme_tiny_factor,
        initial_change_factor,
        change_factor_fraction,
        implicit_lambda,
        max_change_factor,
        min_change_factor,
        num_tries_for_increase_change_factor,
        change_factor_increase,
        report_rlo_solver_progress,
        roche_min_mdot,
        min_mdot_for_implicit,
        max_implicit_abs_mdot,
        starting_mdot,
        cur_mdot_frac,
        max_explicit_abs_mdot,
        accretor_overflow_terminate,
        terminate_if_initial_overflow,
        terminate_if_l2_overflow,
        mass_transfer_alpha,
        mass_transfer_beta,
        mass_transfer_delta,
        mass_transfer_gamma,
        limit_retention_by_mdot_edd,
        use_es_opacity_for_mdot_edd,
        use_this_for_mdot_edd_eta,
        use_radiation_corrected_transfer_rate,
        use_this_for_mdot_edd,
        do_enhance_wind_1,
        do_enhance_wind_2,
        tout_b_wind_1,
        tout_b_wind_2,
        do_wind_mass_transfer_1,
        do_wind_mass_transfer_2,
        wind_bh_alpha_1,
        wind_bh_beta_1,
        max_wind_transfer_fraction_1,
        wind_bh_alpha_2,
        wind_bh_beta_2,
        max_wind_transfer_fraction_2,
        do_jdot_gr,
        do_jdot_ml,
        do_jdot_ls,
        do_jdot_missing_wind,
        do_jdot_mb,
        include_accretor_mb,
        magnetic_braking_gamma,
        keep_mb_on,
        jdot_mb_min_qconv_env,
        jdot_mb_max_qconv_env,
        jdot_mb_max_qconv_core,
        jdot_mb_qlim_for_check_rad_core,
        jdot_mb_qlim_for_check_conv_env,
        jdot_mb_scale_for_low_qconv_env,
        jdot_mb_mass_frac_for_scale,
        jdot_multiplier,
        do_j_accretion,
        do_tidal_sync,
        sync_type_1,
        sync_type_2,
        sync_mode_1,
        sync_mode_2,
        ftid_1,
        ftid_2,
        do_initial_orbit_sync_1,
        do_initial_orbit_sync_2,
        tidal_reduction,
        do_tidal_circ,
        circ_type_1,
        circ_type_2,
        use_eccentricity_enhancement,
        max_abs_edot_enhance,
        anomaly_steps,
        use_tidal_deformation,
        f_sync_switch_from_rot_defor,
        f_sync_switch_width,
        f_sync_switch_lim,
        use_other_tidal_deformation_switch_function,
        photo_interval,
        photo_digits,
        photo_directory,
        use_other_jdot_gr,
        use_other_jdot_ml,
        use_other_jdot_ls,
        use_other_jdot_missing_wind,
        use_other_jdot_mb,
        use_other_extra_jdot,
        time_delta_coeff,
        fm,
        fm_hard,
        fm_limit,
        fr,
        fr_hard,
        fr_limit,
        fr_dt_limit,
        fj,
        fj_hard,
        fa,
        fa_hard,
        fe,
        fe_hard,
        fe_limit,
        fdm,
        fdm_hard,
        dt_softening_factor,
        dt_reduction_factor_for_j,
        varcontrol_case_a,
        varcontrol_case_b,
        varcontrol_ms,
        varcontrol_post_ms,
        accretion_powered_irradiation,
        col_depth_for_eps_extra,
        use_accretor_luminosity_for_irrad,
        irrad_flux_at_std_distance,
        std_distance_for_irradiation,
        max_f_irr,
        show_binary_log_description_at_start,
        warn_binary_extra,
        relax_primary_to_th_eq,
        log_lnuc_div_l_for_relax_primary_to_th_eq,
        min_age_for_relax_primary_to_th_eq,
        max_steps_for_relax_primary_to_th_eq,
        no_history_during_relax_primary_to_th_eq,
        reset_age_for_relax_primary_to_th_eq,
        tsync_for_relax_primary_to_th_eq,
        change_model_twins_flag,
        change_initial_model_twins_flag,
        new_model_twins_flag,
        pgbinary_flag,
        history_dbl_format,
        history_int_format,
        history_txt_format,
        terminal_interval,
        write_header_frequency,
        extra_binary_terminal_output_file,
        ce_alpha,
        ce_alpha_th,
        ce_alpha_core,
        ce_mass_loss_rate_high,
        ce_mass_loss_rate_low,
        ce_rel_rlo_for_detachment,
        ce_years_detached_to_terminate,
        ce_begin_at_max_implicit_abs_mdot,
        ce_xa_diff_to_terminate,
        ce_terminate_when_core_overflows,
        ce_min_period_in_minutes,
        ce_energy_factor_hii_tohi,
        ce_energy_factor_heii_tohei,
        ce_energy_factor_heiii_toheii,
        ce_energy_factor_h2,
        ce_fixed_lambda,
        use_other_check_implicit_rlo,
        use_other_implicit_function_to_solve,
        use_other_rlo_mdot,
        use_other_adjust_mdots,
        use_other_mdot_edd,
        use_other_accreted_material_j,
        use_other_tsync,
        use_other_sync_spin_to_orbit,
        use_other_binary_wind_transfer,
        use_other_edot_tidal,
        use_other_edot_enhance,
        use_other_extra_edot,
        use_other_ce_init,
        use_other_ce_rlo_mdot,
        use_other_ce_binary_evolve_step,
        use_other_ce_binary_finish_step,
        x_ctrl,
        x_integer_ctrl,
        x_logical_ctrl,
        x_character_ctrl,
    } = val;
    rec.slice_str(&format!("{prefix}.inlist_names"), inlist_names);
    rec.str(
        &format!("{prefix}.binary_history_columns_file"),
        binary_history_columns_file,
    );
    rec.bool(&format!("{prefix}.evolve_both_stars"), *evolve_both_stars);
    rec.bool(
        &format!("{prefix}.change_initial_ignore_rlof_flag"),
        *change_initial_ignore_rlof_flag,
    );
    rec.bool(
        &format!("{prefix}.change_ignore_rlof_flag"),
        *change_ignore_rlof_flag,
    );
    rec.bool(
        &format!("{prefix}.new_ignore_rlof_flag"),
        *new_ignore_rlof_flag,
    );
    rec.bool(
        &format!("{prefix}.change_point_mass_i"),
        *change_point_mass_i,
    );
    rec.bool(
        &format!("{prefix}.change_initial_point_mass_i"),
        *change_initial_point_mass_i,
    );
    rec.i64(&format!("{prefix}.new_point_mass_i"), *new_point_mass_i);
    rec.bool(&format!("{prefix}.change_m1"), *change_m1);
    rec.bool(&format!("{prefix}.change_initial_m1"), *change_initial_m1);
    rec.f64(&format!("{prefix}.new_m1"), *new_m1);
    rec.bool(&format!("{prefix}.change_m2"), *change_m2);
    rec.bool(&format!("{prefix}.change_initial_m2"), *change_initial_m2);
    rec.f64(&format!("{prefix}.new_m2"), *new_m2);
    rec.bool(
        &format!("{prefix}.change_separation_eccentricity"),
        *change_separation_eccentricity,
    );
    rec.bool(
        &format!("{prefix}.change_initial_separation_eccentricity"),
        *change_initial_separation_eccentricity,
    );
    rec.bool(
        &format!("{prefix}.change_period_eccentricity"),
        *change_period_eccentricity,
    );
    rec.bool(
        &format!("{prefix}.change_initial_period_eccentricity"),
        *change_initial_period_eccentricity,
    );
    rec.f64(&format!("{prefix}.new_separation"), *new_separation);
    rec.f64(&format!("{prefix}.new_period"), *new_period);
    rec.f64(&format!("{prefix}.new_eccentricity"), *new_eccentricity);
    rec.str(&format!("{prefix}.log_directory"), log_directory);
    rec.str(&format!("{prefix}.history_name"), history_name);
    rec.usize(&format!("{prefix}.history_interval"), *history_interval);
    rec.bool(
        &format!("{prefix}.append_to_star_history"),
        *append_to_star_history,
    );
    rec.f64(&format!("{prefix}.m1_msun"), *m1_msun);
    rec.f64(&format!("{prefix}.m2_msun"), *m2_msun);
    rec.f64(
        &format!("{prefix}.initial_period_in_days"),
        *initial_period_in_days,
    );
    rec.f64(
        &format!("{prefix}.initial_separation_in_rsuns"),
        *initial_separation_in_rsuns,
    );
    rec.f64(
        &format!("{prefix}.initial_eccentricity"),
        *initial_eccentricity,
    );
    rec.f64(&format!("{prefix}.min_eccentricity"), *min_eccentricity);
    rec.f64(&format!("{prefix}.max_eccentricity"), *max_eccentricity);
    rec.f64(&format!("{prefix}.max_abs_edot_tidal"), *max_abs_edot_tidal);
    rec.f64(&format!("{prefix}.initial_bh_spin"), *initial_bh_spin);
    rec.bool(&format!("{prefix}.keep_donor_fixed"), *keep_donor_fixed);
    rec.f64(
        &format!("{prefix}.mdot_limit_donor_switch"),
        *mdot_limit_donor_switch,
    );
    rec.str(&format!("{prefix}.mdot_scheme"), mdot_scheme);
    rec.i64(
        &format!("{prefix}.max_tries_to_achieve"),
        *max_tries_to_achieve,
    );
    rec.str(&format!("{prefix}.solver_type"), solver_type);
    rec.f64(
        &format!("{prefix}.implicit_scheme_tolerance"),
        *implicit_scheme_tolerance,
    );
    rec.f64(
        &format!("{prefix}.implicit_scheme_tiny_factor"),
        *implicit_scheme_tiny_factor,
    );
    rec.f64(
        &format!("{prefix}.initial_change_factor"),
        *initial_change_factor,
    );
    rec.f64(
        &format!("{prefix}.change_factor_fraction"),
        *change_factor_fraction,
    );
    rec.f64(&format!("{prefix}.implicit_lambda"), *implicit_lambda);
    rec.f64(&format!("{prefix}.max_change_factor"), *max_change_factor);
    rec.f64(&format!("{prefix}.min_change_factor"), *min_change_factor);
    rec.i64(
        &format!("{prefix}.num_tries_for_increase_change_factor"),
        *num_tries_for_increase_change_factor,
    );
    rec.f64(
        &format!("{prefix}.change_factor_increase"),
        *change_factor_increase,
    );
    rec.bool(
        &format!("{prefix}.report_rlo_solver_progress"),
        *report_rlo_solver_progress,
    );
    rec.f64(&format!("{prefix}.roche_min_mdot"), *roche_min_mdot);
    rec.f64(
        &format!("{prefix}.min_mdot_for_implicit"),
        *min_mdot_for_implicit,
    );
    rec.f64(
        &format!("{prefix}.max_implicit_abs_mdot"),
        *max_implicit_abs_mdot,
    );
    rec.f64(&format!("{prefix}.starting_mdot"), *starting_mdot);
    rec.f64(&format!("{prefix}.cur_mdot_frac"), *cur_mdot_frac);
    rec.f64(
        &format!("{prefix}.max_explicit_abs_mdot"),
        *max_explicit_abs_mdot,
    );
    rec.f64(
        &format!("{prefix}.accretor_overflow_terminate"),
        *accretor_overflow_terminate,
    );
    rec.bool(
        &format!("{prefix}.terminate_if_initial_overflow"),
        *terminate_if_initial_overflow,
    );
    rec.bool(
        &format!("{prefix}.terminate_if_l2_overflow"),
        *terminate_if_l2_overflow,
    );
    rec.f64(
        &format!("{prefix}.mass_transfer_alpha"),
        *mass_transfer_alpha,
    );
    rec.f64(&format!("{prefix}.mass_transfer_beta"), *mass_transfer_beta);
    rec.f64(
        &format!("{prefix}.mass_transfer_delta"),
        *mass_transfer_delta,
    );
    rec.f64(
        &format!("{prefix}.mass_transfer_gamma"),
        *mass_transfer_gamma,
    );
    rec.bool(
        &format!("{prefix}.limit_retention_by_mdot_edd"),
        *limit_retention_by_mdot_edd,
    );
    rec.bool(
        &format!("{prefix}.use_es_opacity_for_mdot_edd"),
        *use_es_opacity_for_mdot_edd,
    );
    rec.f64(
        &format!("{prefix}.use_this_for_mdot_edd_eta"),
        *use_this_for_mdot_edd_eta,
    );
    rec.bool(
        &format!("{prefix}.use_radiation_corrected_transfer_rate"),
        *use_radiation_corrected_transfer_rate,
    );
    rec.f64(
        &format!("{prefix}.use_this_for_mdot_edd"),
        *use_this_for_mdot_edd,
    );
    rec.bool(&format!("{prefix}.do_enhance_wind_1"), *do_enhance_wind_1);
    rec.bool(&format!("{prefix}.do_enhance_wind_2"), *do_enhance_wind_2);
    rec.f64(&format!("{prefix}.tout_b_wind_1"), *tout_b_wind_1);
    rec.f64(&format!("{prefix}.tout_b_wind_2"), *tout_b_wind_2);
    rec.bool(
        &format!("{prefix}.do_wind_mass_transfer_1"),
        *do_wind_mass_transfer_1,
    );
    rec.bool(
        &format!("{prefix}.do_wind_mass_transfer_2"),
        *do_wind_mass_transfer_2,
    );
    rec.f64(&format!("{prefix}.wind_bh_alpha_1"), *wind_bh_alpha_1);
    rec.f64(&format!("{prefix}.wind_bh_beta_1"), *wind_bh_beta_1);
    rec.f64(
        &format!("{prefix}.max_wind_transfer_fraction_1"),
        *max_wind_transfer_fraction_1,
    );
    rec.f64(&format!("{prefix}.wind_bh_alpha_2"), *wind_bh_alpha_2);
    rec.f64(&format!("{prefix}.wind_bh_beta_2"), *wind_bh_beta_2);
    rec.f64(
        &format!("{prefix}.max_wind_transfer_fraction_2"),
        *max_wind_transfer_fraction_2,
    );
    rec.bool(&format!("{prefix}.do_jdot_gr"), *do_jdot_gr);
    rec.bool(&format!("{prefix}.do_jdot_ml"), *do_jdot_ml);
    rec.bool(&format!("{prefix}.do_jdot_ls"), *do_jdot_ls);
    rec.bool(
        &format!("{prefix}.do_jdot_missing_wind"),
        *do_jdot_missing_wind,
    );
    rec.bool(&format!("{prefix}.do_jdot_mb"), *do_jdot_mb);
    rec.bool(
        &format!("{prefix}.include_accretor_mb"),
        *include_accretor_mb,
    );
    rec.f64(
        &format!("{prefix}.magnetic_braking_gamma"),
        *magnetic_braking_gamma,
    );
    rec.bool(&format!("{prefix}.keep_mb_on"), *keep_mb_on);
    rec.f64(
        &format!("{prefix}.jdot_mb_min_qconv_env"),
        *jdot_mb_min_qconv_env,
    );
    rec.f64(
        &format!("{prefix}.jdot_mb_max_qconv_env"),
        *jdot_mb_max_qconv_env,
    );
    rec.f64(
        &format!("{prefix}.jdot_mb_max_qconv_core"),
        *jdot_mb_max_qconv_core,
    );
    rec.f64(
        &format!("{prefix}.jdot_mb_qlim_for_check_rad_core"),
        *jdot_mb_qlim_for_check_rad_core,
    );
    rec.f64(
        &format!("{prefix}.jdot_mb_qlim_for_check_conv_env"),
        *jdot_mb_qlim_for_check_conv_env,
    );
    rec.bool(
        &format!("{prefix}.jdot_mb_scale_for_low_qconv_env"),
        *jdot_mb_scale_for_low_qconv_env,
    );
    rec.f64(
        &format!("{prefix}.jdot_mb_mass_frac_for_scale"),
        *jdot_mb_mass_frac_for_scale,
    );
    rec.f64(&format!("{prefix}.jdot_multiplier"), *jdot_multiplier);
    rec.bool(&format!("{prefix}.do_j_accretion"), *do_j_accretion);
    rec.bool(&format!("{prefix}.do_tidal_sync"), *do_tidal_sync);
    rec.str(&format!("{prefix}.sync_type_1"), sync_type_1);
    rec.str(&format!("{prefix}.sync_type_2"), sync_type_2);
    rec.str(&format!("{prefix}.sync_mode_1"), sync_mode_1);
    rec.str(&format!("{prefix}.sync_mode_2"), sync_mode_2);
    rec.f64(&format!("{prefix}.ftid_1"), *ftid_1);
    rec.f64(&format!("{prefix}.ftid_2"), *ftid_2);
    rec.bool(
        &format!("{prefix}.do_initial_orbit_sync_1"),
        *do_initial_orbit_sync_1,
    );
    rec.bool(
        &format!("{prefix}.do_initial_orbit_sync_2"),
        *do_initial_orbit_sync_2,
    );
    rec.f64(&format!("{prefix}.tidal_reduction"), *tidal_reduction);
    rec.bool(&format!("{prefix}.do_tidal_circ"), *do_tidal_circ);
    rec.str(&format!("{prefix}.circ_type_1"), circ_type_1);
    rec.str(&format!("{prefix}.circ_type_2"), circ_type_2);
    rec.bool(
        &format!("{prefix}.use_eccentricity_enhancement"),
        *use_eccentricity_enhancement,
    );
    rec.f64(
        &format!("{prefix}.max_abs_edot_enhance"),
        *max_abs_edot_enhance,
    );
    rec.usize(&format!("{prefix}.anomaly_steps"), *anomaly_steps);
    rec.bool(
        &format!("{prefix}.use_tidal_deformation"),
        *use_tidal_deformation,
    );
    rec.f64(
        &format!("{prefix}.f_sync_switch_from_rot_defor"),
        *f_sync_switch_from_rot_defor,
    );
    rec.f64(
        &format!("{prefix}.f_sync_switch_width"),
        *f_sync_switch_width,
    );
    rec.f64(&format!("{prefix}.f_sync_switch_lim"), *f_sync_switch_lim);
    rec.bool(
        &format!("{prefix}.use_other_tidal_deformation_switch_function"),
        *use_other_tidal_deformation_switch_function,
    );
    rec.i64(&format!("{prefix}.photo_interval"), *photo_interval);
    rec.usize(&format!("{prefix}.photo_digits"), *photo_digits);
    rec.str(&format!("{prefix}.photo_directory"), photo_directory);
    rec.bool(&format!("{prefix}.use_other_jdot_gr"), *use_other_jdot_gr);
    rec.bool(&format!("{prefix}.use_other_jdot_ml"), *use_other_jdot_ml);
    rec.bool(&format!("{prefix}.use_other_jdot_ls"), *use_other_jdot_ls);
    rec.bool(
        &format!("{prefix}.use_other_jdot_missing_wind"),
        *use_other_jdot_missing_wind,
    );
    rec.bool(&format!("{prefix}.use_other_jdot_mb"), *use_other_jdot_mb);
    rec.bool(
        &format!("{prefix}.use_other_extra_jdot"),
        *use_other_extra_jdot,
    );
    rec.f64(&format!("{prefix}.time_delta_coeff"), *time_delta_coeff);
    rec.f64(&format!("{prefix}.fm"), *fm);
    rec.f64(&format!("{prefix}.fm_hard"), *fm_hard);
    rec.f64(&format!("{prefix}.fm_limit"), *fm_limit);
    rec.f64(&format!("{prefix}.fr"), *fr);
    rec.f64(&format!("{prefix}.fr_hard"), *fr_hard);
    rec.f64(&format!("{prefix}.fr_limit"), *fr_limit);
    rec.f64(&format!("{prefix}.fr_dt_limit"), *fr_dt_limit);
    rec.f64(&format!("{prefix}.fj"), *fj);
    rec.f64(&format!("{prefix}.fj_hard"), *fj_hard);
    rec.f64(&format!("{prefix}.fa"), *fa);
    rec.f64(&format!("{prefix}.fa_hard"), *fa_hard);
    rec.f64(&format!("{prefix}.fe"), *fe);
    rec.f64(&format!("{prefix}.fe_hard"), *fe_hard);
    rec.f64(&format!("{prefix}.fe_limit"), *fe_limit);
    rec.f64(&format!("{prefix}.fdm"), *fdm);
    rec.f64(&format!("{prefix}.fdm_hard"), *fdm_hard);
    rec.f64(
        &format!("{prefix}.dt_softening_factor"),
        *dt_softening_factor,
    );
    rec.f64(
        &format!("{prefix}.dt_reduction_factor_for_j"),
        *dt_reduction_factor_for_j,
    );
    rec.f64(&format!("{prefix}.varcontrol_case_a"), *varcontrol_case_a);
    rec.f64(&format!("{prefix}.varcontrol_case_b"), *varcontrol_case_b);
    rec.f64(&format!("{prefix}.varcontrol_ms"), *varcontrol_ms);
    rec.f64(&format!("{prefix}.varcontrol_post_ms"), *varcontrol_post_ms);
    rec.bool(
        &format!("{prefix}.accretion_powered_irradiation"),
        *accretion_powered_irradiation,
    );
    rec.f64(
        &format!("{prefix}.col_depth_for_eps_extra"),
        *col_depth_for_eps_extra,
    );
    rec.bool(
        &format!("{prefix}.use_accretor_luminosity_for_irrad"),
        *use_accretor_luminosity_for_irrad,
    );
    rec.f64(
        &format!("{prefix}.irrad_flux_at_std_distance"),
        *irrad_flux_at_std_distance,
    );
    rec.f64(
        &format!("{prefix}.std_distance_for_irradiation"),
        *std_distance_for_irradiation,
    );
    rec.f64(&format!("{prefix}.max_f_irr"), *max_f_irr);
    rec.bool(
        &format!("{prefix}.show_binary_log_description_at_start"),
        *show_binary_log_description_at_start,
    );
    rec.bool(&format!("{prefix}.warn_binary_extra"), *warn_binary_extra);
    rec.bool(
        &format!("{prefix}.relax_primary_to_th_eq"),
        *relax_primary_to_th_eq,
    );
    rec.f64(
        &format!("{prefix}.log_lnuc_div_l_for_relax_primary_to_th_eq"),
        *log_lnuc_div_l_for_relax_primary_to_th_eq,
    );
    rec.f64(
        &format!("{prefix}.min_age_for_relax_primary_to_th_eq"),
        *min_age_for_relax_primary_to_th_eq,
    );
    rec.i64(
        &format!("{prefix}.max_steps_for_relax_primary_to_th_eq"),
        *max_steps_for_relax_primary_to_th_eq,
    );
    rec.bool(
        &format!("{prefix}.no_history_during_relax_primary_to_th_eq"),
        *no_history_during_relax_primary_to_th_eq,
    );
    rec.bool(
        &format!("{prefix}.reset_age_for_relax_primary_to_th_eq"),
        *reset_age_for_relax_primary_to_th_eq,
    );
    rec.f64(
        &format!("{prefix}.tsync_for_relax_primary_to_th_eq"),
        *tsync_for_relax_primary_to_th_eq,
    );
    rec.bool(
        &format!("{prefix}.change_model_twins_flag"),
        *change_model_twins_flag,
    );
    rec.bool(
        &format!("{prefix}.change_initial_model_twins_flag"),
        *change_initial_model_twins_flag,
    );
    rec.bool(
        &format!("{prefix}.new_model_twins_flag"),
        *new_model_twins_flag,
    );
    rec.bool(&format!("{prefix}.pgbinary_flag"), *pgbinary_flag);
    rec.str(&format!("{prefix}.history_dbl_format"), history_dbl_format);
    rec.str(&format!("{prefix}.history_int_format"), history_int_format);
    rec.str(&format!("{prefix}.history_txt_format"), history_txt_format);
    rec.i64(&format!("{prefix}.terminal_interval"), *terminal_interval);
    rec.i64(
        &format!("{prefix}.write_header_frequency"),
        *write_header_frequency,
    );
    rec.str(
        &format!("{prefix}.extra_binary_terminal_output_file"),
        extra_binary_terminal_output_file,
    );
    rec.f64(&format!("{prefix}.ce_alpha"), *ce_alpha);
    rec.f64(&format!("{prefix}.ce_alpha_th"), *ce_alpha_th);
    rec.f64(&format!("{prefix}.ce_alpha_core"), *ce_alpha_core);
    rec.f64(
        &format!("{prefix}.ce_mass_loss_rate_high"),
        *ce_mass_loss_rate_high,
    );
    rec.f64(
        &format!("{prefix}.ce_mass_loss_rate_low"),
        *ce_mass_loss_rate_low,
    );
    rec.f64(
        &format!("{prefix}.ce_rel_rlo_for_detachment"),
        *ce_rel_rlo_for_detachment,
    );
    rec.f64(
        &format!("{prefix}.ce_years_detached_to_terminate"),
        *ce_years_detached_to_terminate,
    );
    rec.bool(
        &format!("{prefix}.ce_begin_at_max_implicit_abs_mdot"),
        *ce_begin_at_max_implicit_abs_mdot,
    );
    rec.f64(
        &format!("{prefix}.ce_xa_diff_to_terminate"),
        *ce_xa_diff_to_terminate,
    );
    rec.bool(
        &format!("{prefix}.ce_terminate_when_core_overflows"),
        *ce_terminate_when_core_overflows,
    );
    rec.f64(
        &format!("{prefix}.ce_min_period_in_minutes"),
        *ce_min_period_in_minutes,
    );
    rec.f64(
        &format!("{prefix}.ce_energy_factor_hii_tohi"),
        *ce_energy_factor_hii_tohi,
    );
    rec.f64(
        &format!("{prefix}.ce_energy_factor_heii_tohei"),
        *ce_energy_factor_heii_tohei,
    );
    rec.f64(
        &format!("{prefix}.ce_energy_factor_heiii_toheii"),
        *ce_energy_factor_heiii_toheii,
    );
    rec.f64(
        &format!("{prefix}.ce_energy_factor_h2"),
        *ce_energy_factor_h2,
    );
    rec.f64(&format!("{prefix}.ce_fixed_lambda"), *ce_fixed_lambda);
    rec.bool(
        &format!("{prefix}.use_other_check_implicit_rlo"),
        *use_other_check_implicit_rlo,
    );
    rec.bool(
        &format!("{prefix}.use_other_implicit_function_to_solve"),
        *use_other_implicit_function_to_solve,
    );
    rec.bool(&format!("{prefix}.use_other_rlo_mdot"), *use_other_rlo_mdot);
    rec.bool(
        &format!("{prefix}.use_other_adjust_mdots"),
        *use_other_adjust_mdots,
    );
    rec.bool(&format!("{prefix}.use_other_mdot_edd"), *use_other_mdot_edd);
    rec.bool(
        &format!("{prefix}.use_other_accreted_material_j"),
        *use_other_accreted_material_j,
    );
    rec.bool(&format!("{prefix}.use_other_tsync"), *use_other_tsync);
    rec.bool(
        &format!("{prefix}.use_other_sync_spin_to_orbit"),
        *use_other_sync_spin_to_orbit,
    );
    rec.bool(
        &format!("{prefix}.use_other_binary_wind_transfer"),
        *use_other_binary_wind_transfer,
    );
    rec.bool(
        &format!("{prefix}.use_other_edot_tidal"),
        *use_other_edot_tidal,
    );
    rec.bool(
        &format!("{prefix}.use_other_edot_enhance"),
        *use_other_edot_enhance,
    );
    rec.bool(
        &format!("{prefix}.use_other_extra_edot"),
        *use_other_extra_edot,
    );
    rec.bool(&format!("{prefix}.use_other_ce_init"), *use_other_ce_init);
    rec.bool(
        &format!("{prefix}.use_other_ce_rlo_mdot"),
        *use_other_ce_rlo_mdot,
    );
    rec.bool(
        &format!("{prefix}.use_other_ce_binary_evolve_step"),
        *use_other_ce_binary_evolve_step,
    );
    rec.bool(
        &format!("{prefix}.use_other_ce_binary_finish_step"),
        *use_other_ce_binary_finish_step,
    );
    rec.slice_f64(&format!("{prefix}.x_ctrl"), x_ctrl);
    rec.slice_i64(&format!("{prefix}.x_integer_ctrl"), x_integer_ctrl);
    rec.slice_bool(&format!("{prefix}.x_logical_ctrl"), x_logical_ctrl);
    rec.slice_str(&format!("{prefix}.x_character_ctrl"), x_character_ctrl);
}

/// Records all fields of [`BinaryInlistControls`] into `rec`.
pub fn record_binary_controls(
    controls: &BinaryInlistControls,
    rec: &mut ControlDigestRecorder,
) {
    rec_binary_controls(controls, "binary_controls", rec);
}

/// Returns the SHA-256 hex digest of [`BinaryInlistControls`].
#[must_use]
pub fn digest_binary_controls(controls: &BinaryInlistControls) -> String {
    let mut rec = ControlDigestRecorder::new();
    record_binary_controls(controls, &mut rec);
    rec.sha256_hex()
}

/// Returns exact per-field mismatches between two [`BinaryInlistControls`] values.
#[must_use]
pub fn diff_binary_controls(
    a: &BinaryInlistControls,
    b: &BinaryInlistControls,
) -> Vec<(String, String, String)> {
    let mut ra = ControlDigestRecorder::new();
    record_binary_controls(a, &mut ra);
    let mut rb = ControlDigestRecorder::new();
    record_binary_controls(b, &mut rb);
    diff_recorded_entries(&ra.into_entries(), &rb.into_entries())
}
