// SPDX-License-Identifier: GPL-3.0-or-later
//! Exhaustive bit-exact SHA-256 digest for [`AsteroSearchControls`] (`#1827`).

use spyres_star::controls::digest::{
    diff_recorded_entries, ControlDigestRecorder,
};

use crate::eval::ratios_chi2::AsteroChi2Weights;
use crate::inlist::controls::{
    AsteroSearchControls, AsteroSearchParam, SpectroConstraint,
};

#[allow(clippy::too_many_lines)]
fn rec_astero_chi2_weights(
    val: &AsteroChi2Weights,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let AsteroChi2Weights {
        chi2_seismo_fraction,
        chi2_seismo_freq_fraction,
        chi2_seismo_delta_nu_fraction,
        chi2_seismo_nu_max_fraction,
        chi2_seismo_r_010_fraction,
        chi2_seismo_r_02_fraction,
        normalize_chi2_seismo_frequencies,
        normalize_chi2_seismo_r_010,
        normalize_chi2_seismo_r_02,
        normalize_chi2_spectro,
    } = val;
    rec.f64(
        &format!("{prefix}.chi2_seismo_fraction"),
        *chi2_seismo_fraction,
    );
    rec.opt_f64(
        &format!("{prefix}.chi2_seismo_freq_fraction"),
        *chi2_seismo_freq_fraction,
    );
    rec.f64(
        &format!("{prefix}.chi2_seismo_delta_nu_fraction"),
        *chi2_seismo_delta_nu_fraction,
    );
    rec.f64(
        &format!("{prefix}.chi2_seismo_nu_max_fraction"),
        *chi2_seismo_nu_max_fraction,
    );
    rec.f64(
        &format!("{prefix}.chi2_seismo_r_010_fraction"),
        *chi2_seismo_r_010_fraction,
    );
    rec.f64(
        &format!("{prefix}.chi2_seismo_r_02_fraction"),
        *chi2_seismo_r_02_fraction,
    );
    rec.bool(
        &format!("{prefix}.normalize_chi2_seismo_frequencies"),
        *normalize_chi2_seismo_frequencies,
    );
    rec.bool(
        &format!("{prefix}.normalize_chi2_seismo_r_010"),
        *normalize_chi2_seismo_r_010,
    );
    rec.bool(
        &format!("{prefix}.normalize_chi2_seismo_r_02"),
        *normalize_chi2_seismo_r_02,
    );
    rec.bool(
        &format!("{prefix}.normalize_chi2_spectro"),
        *normalize_chi2_spectro,
    );
}
#[allow(clippy::too_many_lines)]
fn rec_astero_search_param(
    val: &AsteroSearchParam,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let AsteroSearchParam {
        vary,
        first,
        min,
        max,
        delta,
    } = val;
    rec.bool(&format!("{prefix}.vary"), *vary);
    rec.f64(&format!("{prefix}.first"), *first);
    rec.f64(&format!("{prefix}.min"), *min);
    rec.f64(&format!("{prefix}.max"), *max);
    rec.f64(&format!("{prefix}.delta"), *delta);
}
#[allow(clippy::too_many_lines)]
fn rec_spectro_constraint(
    val: &SpectroConstraint,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let SpectroConstraint {
        include,
        target,
        sigma,
        sigmas_coeff,
    } = val;
    rec.bool(&format!("{prefix}.include"), *include);
    rec.f64(&format!("{prefix}.target"), *target);
    rec.f64(&format!("{prefix}.sigma"), *sigma);
    rec.f64(&format!("{prefix}.sigmas_coeff"), *sigmas_coeff);
}
#[allow(clippy::too_many_lines)]
fn rec_astero_search_controls(
    val: &AsteroSearchControls,
    prefix: &str,
    rec: &mut ControlDigestRecorder,
) {
    let AsteroSearchControls {
        weights,
        trace_chi2_seismo_delta_nu_info,
        trace_chi2_seismo_nu_max_info,
        trace_chi2_seismo_ratios_info,
        trace_chi2_seismo_frequencies_info,
        trace_chi2_spectro_info,
        trace_time_in_oscillation_code,
        trace_limits,
        z_div_x_solar,
        nl,
        freq_target,
        freq_sigma,
        l0_n_obs,
        delta_nu,
        delta_nu_sigma,
        sigmas_coeff_for_delta_nu_limit,
        nu_max,
        nu_max_sigma,
        oscillation_code,
        nu_lower_factor,
        nu_upper_factor,
        iscan_factor,
        gyre_input_file,
        gyre_non_ad,
        add_atmosphere,
        keep_surface_point,
        add_center_point,
        do_redistribute_mesh,
        correction_scheme,
        correction_b,
        correction_factor,
        a_div_r,
        solar_nu_max,
        solar_delta_nu,
        search_type,
        include_age_in_chi2_spectro,
        eval_chi2_at_target_age_only,
        age_target,
        age_sigma,
        num_smaller_steps_before_age_target,
        dt_for_smaller_steps_before_age_target,
        min_age_for_chi2,
        max_age_for_chi2,
        min_age_limit,
        lnuc_div_l_limit,
        chi2_spectroscopic_limit,
        chi2_delta_nu_limit,
        chi2_radial_limit,
        chi2_search_limit1,
        chi2_search_limit2,
        chi2_relative_increase_limit,
        limit_num_chi2_too_big,
        y_depends_on_z,
        y0,
        dydz,
        mass,
        y,
        feh_param,
        alpha,
        f_ov,
        my_param,
        f0_ov_div_f_ov,
        y_frac_he3,
        simplex_itermax,
        simplex_fcn_calls_max,
        simplex_x_atol,
        simplex_x_rtol,
        simplex_chi2_tol,
        simplex_centroid_weight_power,
        simplex_enforce_bounds,
        simplex_adaptive_random_search,
        simplex_seed,
        simplex_alpha,
        simplex_beta,
        simplex_gamma,
        simplex_delta,
        restart_simplex_from_file,
        simplex_output_filename,
        restart_scan_grid_from_file,
        bobyqa_rho_beg,
        bobyqa_rho_end,
        bobyqa_max_fcn_calls,
        bobyqa_output_filename,
        newuoa_rho_beg,
        newuoa_rho_end,
        newuoa_max_fcn_calls,
        newuoa_output_filename,
        astero_results_directory,
        scan_grid_output_filename,
        filename_for_parameters,
        max_num_from_file,
        file_column_for_mass,
        file_column_for_y,
        file_column_for_feh,
        file_column_for_alpha,
        file_column_for_f_ov,
        file_column_for_my_param,
        from_file_output_filename,
        max_yrs_dt_when_cold,
        max_yrs_dt_when_warm,
        max_yrs_dt_when_hot,
        chi2_limit_for_small_timesteps,
        max_yrs_dt_chi2_small_limit,
        chi2_limit_for_smaller_timesteps,
        max_yrs_dt_chi2_smaller_limit,
        chi2_limit_for_smallest_timesteps,
        max_yrs_dt_chi2_smallest_limit,
        min_num_samples_for_avg,
        max_num_samples_for_avg,
        avg_age_sigma_limit,
        avg_model_number_sigma_limit,
        surf_coef1_name,
        surf_coef2_name,
        save_next_best_at_higher_frequency,
        save_next_best_at_lower_frequency,
        astero_results_dbl_format,
        astero_results_int_format,
        astero_results_txt_format,
        write_best_model_data_for_each_sample,
        num_digits,
        sample_results_prefix,
        sample_results_postfix,
        model_num_digits,
        write_fgong_for_each_model,
        fgong_prefix,
        fgong_postfix,
        write_fgong_for_best_model,
        best_model_fgong_filename,
        write_gyre_for_each_model,
        gyre_prefix,
        gyre_postfix,
        max_num_gyre_points,
        write_gyre_for_best_model,
        best_model_gyre_filename,
        write_profile_for_best_model,
        best_model_profile_filename,
        save_model_for_best_model,
        best_model_save_model_filename,
        save_info_for_last_model,
        last_model_save_info_filename,
        save_controls,
        save_controls_filename,
        save_mode_model_number,
        save_mode_filename,
        el_to_save,
        order_to_save,
        em_to_save,
        adipls_irotkr,
        adipls_nprtkr,
        adipls_igm1kr,
        adipls_npgmkr,
        read_extra_astero_search_inlist,
        extra_astero_search_inlist_name,
        constraint_names,
        indexed_constraints,
        param_names,
        indexed_params,
        indexed_file_cols,
        has_custom_param,
        mesa_dir,
    } = val;
    rec_astero_chi2_weights(weights, &format!("{prefix}.weights"), rec);
    rec.bool(
        &format!("{prefix}.trace_chi2_seismo_delta_nu_info"),
        *trace_chi2_seismo_delta_nu_info,
    );
    rec.bool(
        &format!("{prefix}.trace_chi2_seismo_nu_max_info"),
        *trace_chi2_seismo_nu_max_info,
    );
    rec.bool(
        &format!("{prefix}.trace_chi2_seismo_ratios_info"),
        *trace_chi2_seismo_ratios_info,
    );
    rec.bool(
        &format!("{prefix}.trace_chi2_seismo_frequencies_info"),
        *trace_chi2_seismo_frequencies_info,
    );
    rec.bool(
        &format!("{prefix}.trace_chi2_spectro_info"),
        *trace_chi2_spectro_info,
    );
    rec.bool(
        &format!("{prefix}.trace_time_in_oscillation_code"),
        *trace_time_in_oscillation_code,
    );
    rec.bool(&format!("{prefix}.trace_limits"), *trace_limits);
    rec.f64(&format!("{prefix}.z_div_x_solar"), *z_div_x_solar);
    rec.slice_usize(&format!("{prefix}.nl"), nl);
    for (idx, elem) in freq_target.iter().enumerate() {
        rec.slice_f64(&format!("{prefix}.freq_target[{idx}]"), elem);
    }
    for (idx, elem) in freq_sigma.iter().enumerate() {
        rec.slice_f64(&format!("{prefix}.freq_sigma[{idx}]"), elem);
    }
    rec.slice_f64(&format!("{prefix}.l0_n_obs"), l0_n_obs);
    rec.f64(&format!("{prefix}.delta_nu"), *delta_nu);
    rec.f64(&format!("{prefix}.delta_nu_sigma"), *delta_nu_sigma);
    rec.f64(
        &format!("{prefix}.sigmas_coeff_for_delta_nu_limit"),
        *sigmas_coeff_for_delta_nu_limit,
    );
    rec.f64(&format!("{prefix}.nu_max"), *nu_max);
    rec.f64(&format!("{prefix}.nu_max_sigma"), *nu_max_sigma);
    rec.str(&format!("{prefix}.oscillation_code"), oscillation_code);
    rec.f64(&format!("{prefix}.nu_lower_factor"), *nu_lower_factor);
    rec.f64(&format!("{prefix}.nu_upper_factor"), *nu_upper_factor);
    rec.slice_f64(&format!("{prefix}.iscan_factor"), iscan_factor);
    rec.str(&format!("{prefix}.gyre_input_file"), gyre_input_file);
    rec.bool(&format!("{prefix}.gyre_non_ad"), *gyre_non_ad);
    rec.bool(&format!("{prefix}.add_atmosphere"), *add_atmosphere);
    rec.bool(&format!("{prefix}.keep_surface_point"), *keep_surface_point);
    rec.bool(&format!("{prefix}.add_center_point"), *add_center_point);
    rec.bool(
        &format!("{prefix}.do_redistribute_mesh"),
        *do_redistribute_mesh,
    );
    rec.str(&format!("{prefix}.correction_scheme"), correction_scheme);
    rec.f64(&format!("{prefix}.correction_b"), *correction_b);
    rec.f64(&format!("{prefix}.correction_factor"), *correction_factor);
    rec.f64(&format!("{prefix}.a_div_r"), *a_div_r);
    rec.f64(&format!("{prefix}.solar_nu_max"), *solar_nu_max);
    rec.f64(&format!("{prefix}.solar_delta_nu"), *solar_delta_nu);
    rec.str(&format!("{prefix}.search_type"), search_type);
    rec.bool(
        &format!("{prefix}.include_age_in_chi2_spectro"),
        *include_age_in_chi2_spectro,
    );
    rec.bool(
        &format!("{prefix}.eval_chi2_at_target_age_only"),
        *eval_chi2_at_target_age_only,
    );
    rec.f64(&format!("{prefix}.age_target"), *age_target);
    rec.f64(&format!("{prefix}.age_sigma"), *age_sigma);
    rec.usize(
        &format!("{prefix}.num_smaller_steps_before_age_target"),
        *num_smaller_steps_before_age_target,
    );
    rec.f64(
        &format!("{prefix}.dt_for_smaller_steps_before_age_target"),
        *dt_for_smaller_steps_before_age_target,
    );
    rec.opt_f64(&format!("{prefix}.min_age_for_chi2"), *min_age_for_chi2);
    rec.opt_f64(&format!("{prefix}.max_age_for_chi2"), *max_age_for_chi2);
    rec.f64(&format!("{prefix}.min_age_limit"), *min_age_limit);
    rec.f64(&format!("{prefix}.lnuc_div_l_limit"), *lnuc_div_l_limit);
    rec.f64(
        &format!("{prefix}.chi2_spectroscopic_limit"),
        *chi2_spectroscopic_limit,
    );
    rec.f64(
        &format!("{prefix}.chi2_delta_nu_limit"),
        *chi2_delta_nu_limit,
    );
    rec.f64(&format!("{prefix}.chi2_radial_limit"), *chi2_radial_limit);
    rec.f64(&format!("{prefix}.chi2_search_limit1"), *chi2_search_limit1);
    rec.f64(&format!("{prefix}.chi2_search_limit2"), *chi2_search_limit2);
    rec.f64(
        &format!("{prefix}.chi2_relative_increase_limit"),
        *chi2_relative_increase_limit,
    );
    rec.usize(
        &format!("{prefix}.limit_num_chi2_too_big"),
        *limit_num_chi2_too_big,
    );
    rec.bool(&format!("{prefix}.y_depends_on_z"), *y_depends_on_z);
    rec.f64(&format!("{prefix}.y0"), *y0);
    rec.f64(&format!("{prefix}.dydz"), *dydz);
    rec_astero_search_param(mass, &format!("{prefix}.mass"), rec);
    rec_astero_search_param(y, &format!("{prefix}.y"), rec);
    rec_astero_search_param(feh_param, &format!("{prefix}.feh_param"), rec);
    rec_astero_search_param(alpha, &format!("{prefix}.alpha"), rec);
    rec_astero_search_param(f_ov, &format!("{prefix}.f_ov"), rec);
    for (idx, elem) in my_param.iter().enumerate() {
        rec_astero_search_param(
            elem,
            &format!("{prefix}.my_param[{idx}]"),
            rec,
        );
    }
    rec.f64(&format!("{prefix}.f0_ov_div_f_ov"), *f0_ov_div_f_ov);
    rec.f64(&format!("{prefix}.y_frac_he3"), *y_frac_he3);
    rec.usize(&format!("{prefix}.simplex_itermax"), *simplex_itermax);
    rec.usize(
        &format!("{prefix}.simplex_fcn_calls_max"),
        *simplex_fcn_calls_max,
    );
    rec.f64(&format!("{prefix}.simplex_x_atol"), *simplex_x_atol);
    rec.f64(&format!("{prefix}.simplex_x_rtol"), *simplex_x_rtol);
    rec.f64(&format!("{prefix}.simplex_chi2_tol"), *simplex_chi2_tol);
    rec.f64(
        &format!("{prefix}.simplex_centroid_weight_power"),
        *simplex_centroid_weight_power,
    );
    rec.bool(
        &format!("{prefix}.simplex_enforce_bounds"),
        *simplex_enforce_bounds,
    );
    rec.bool(
        &format!("{prefix}.simplex_adaptive_random_search"),
        *simplex_adaptive_random_search,
    );
    rec.i64(&format!("{prefix}.simplex_seed"), i64::from(*simplex_seed));
    rec.f64(&format!("{prefix}.simplex_alpha"), *simplex_alpha);
    rec.f64(&format!("{prefix}.simplex_beta"), *simplex_beta);
    rec.f64(&format!("{prefix}.simplex_gamma"), *simplex_gamma);
    rec.f64(&format!("{prefix}.simplex_delta"), *simplex_delta);
    rec.bool(
        &format!("{prefix}.restart_simplex_from_file"),
        *restart_simplex_from_file,
    );
    rec.str(
        &format!("{prefix}.simplex_output_filename"),
        simplex_output_filename,
    );
    rec.bool(
        &format!("{prefix}.restart_scan_grid_from_file"),
        *restart_scan_grid_from_file,
    );
    rec.f64(&format!("{prefix}.bobyqa_rho_beg"), *bobyqa_rho_beg);
    rec.f64(&format!("{prefix}.bobyqa_rho_end"), *bobyqa_rho_end);
    rec.usize(
        &format!("{prefix}.bobyqa_max_fcn_calls"),
        *bobyqa_max_fcn_calls,
    );
    rec.str(
        &format!("{prefix}.bobyqa_output_filename"),
        bobyqa_output_filename,
    );
    rec.f64(&format!("{prefix}.newuoa_rho_beg"), *newuoa_rho_beg);
    rec.f64(&format!("{prefix}.newuoa_rho_end"), *newuoa_rho_end);
    rec.usize(
        &format!("{prefix}.newuoa_max_fcn_calls"),
        *newuoa_max_fcn_calls,
    );
    rec.str(
        &format!("{prefix}.newuoa_output_filename"),
        newuoa_output_filename,
    );
    rec.str(
        &format!("{prefix}.astero_results_directory"),
        astero_results_directory,
    );
    rec.str(
        &format!("{prefix}.scan_grid_output_filename"),
        scan_grid_output_filename,
    );
    rec.str(
        &format!("{prefix}.filename_for_parameters"),
        filename_for_parameters,
    );
    rec.isize(&format!("{prefix}.max_num_from_file"), *max_num_from_file);
    rec.isize(
        &format!("{prefix}.file_column_for_mass"),
        *file_column_for_mass,
    );
    rec.isize(&format!("{prefix}.file_column_for_y"), *file_column_for_y);
    rec.isize(
        &format!("{prefix}.file_column_for_feh"),
        *file_column_for_feh,
    );
    rec.isize(
        &format!("{prefix}.file_column_for_alpha"),
        *file_column_for_alpha,
    );
    rec.isize(
        &format!("{prefix}.file_column_for_f_ov"),
        *file_column_for_f_ov,
    );
    rec.slice_isize(
        &format!("{prefix}.file_column_for_my_param"),
        file_column_for_my_param,
    );
    rec.str(
        &format!("{prefix}.from_file_output_filename"),
        from_file_output_filename,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_when_cold"),
        *max_yrs_dt_when_cold,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_when_warm"),
        *max_yrs_dt_when_warm,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_when_hot"),
        *max_yrs_dt_when_hot,
    );
    rec.f64(
        &format!("{prefix}.chi2_limit_for_small_timesteps"),
        *chi2_limit_for_small_timesteps,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_chi2_small_limit"),
        *max_yrs_dt_chi2_small_limit,
    );
    rec.f64(
        &format!("{prefix}.chi2_limit_for_smaller_timesteps"),
        *chi2_limit_for_smaller_timesteps,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_chi2_smaller_limit"),
        *max_yrs_dt_chi2_smaller_limit,
    );
    rec.f64(
        &format!("{prefix}.chi2_limit_for_smallest_timesteps"),
        *chi2_limit_for_smallest_timesteps,
    );
    rec.f64(
        &format!("{prefix}.max_yrs_dt_chi2_smallest_limit"),
        *max_yrs_dt_chi2_smallest_limit,
    );
    rec.usize(
        &format!("{prefix}.min_num_samples_for_avg"),
        *min_num_samples_for_avg,
    );
    rec.usize(
        &format!("{prefix}.max_num_samples_for_avg"),
        *max_num_samples_for_avg,
    );
    rec.f64(
        &format!("{prefix}.avg_age_sigma_limit"),
        *avg_age_sigma_limit,
    );
    rec.f64(
        &format!("{prefix}.avg_model_number_sigma_limit"),
        *avg_model_number_sigma_limit,
    );
    rec.str(&format!("{prefix}.surf_coef1_name"), surf_coef1_name);
    rec.str(&format!("{prefix}.surf_coef2_name"), surf_coef2_name);
    rec.bool(
        &format!("{prefix}.save_next_best_at_higher_frequency"),
        *save_next_best_at_higher_frequency,
    );
    rec.bool(
        &format!("{prefix}.save_next_best_at_lower_frequency"),
        *save_next_best_at_lower_frequency,
    );
    rec.str(
        &format!("{prefix}.astero_results_dbl_format"),
        astero_results_dbl_format,
    );
    rec.str(
        &format!("{prefix}.astero_results_int_format"),
        astero_results_int_format,
    );
    rec.str(
        &format!("{prefix}.astero_results_txt_format"),
        astero_results_txt_format,
    );
    rec.bool(
        &format!("{prefix}.write_best_model_data_for_each_sample"),
        *write_best_model_data_for_each_sample,
    );
    rec.usize(&format!("{prefix}.num_digits"), *num_digits);
    rec.str(
        &format!("{prefix}.sample_results_prefix"),
        sample_results_prefix,
    );
    rec.str(
        &format!("{prefix}.sample_results_postfix"),
        sample_results_postfix,
    );
    rec.usize(&format!("{prefix}.model_num_digits"), *model_num_digits);
    rec.bool(
        &format!("{prefix}.write_fgong_for_each_model"),
        *write_fgong_for_each_model,
    );
    rec.str(&format!("{prefix}.fgong_prefix"), fgong_prefix);
    rec.str(&format!("{prefix}.fgong_postfix"), fgong_postfix);
    rec.bool(
        &format!("{prefix}.write_fgong_for_best_model"),
        *write_fgong_for_best_model,
    );
    rec.str(
        &format!("{prefix}.best_model_fgong_filename"),
        best_model_fgong_filename,
    );
    rec.bool(
        &format!("{prefix}.write_gyre_for_each_model"),
        *write_gyre_for_each_model,
    );
    rec.str(&format!("{prefix}.gyre_prefix"), gyre_prefix);
    rec.str(&format!("{prefix}.gyre_postfix"), gyre_postfix);
    rec.isize(
        &format!("{prefix}.max_num_gyre_points"),
        *max_num_gyre_points,
    );
    rec.bool(
        &format!("{prefix}.write_gyre_for_best_model"),
        *write_gyre_for_best_model,
    );
    rec.str(
        &format!("{prefix}.best_model_gyre_filename"),
        best_model_gyre_filename,
    );
    rec.bool(
        &format!("{prefix}.write_profile_for_best_model"),
        *write_profile_for_best_model,
    );
    rec.str(
        &format!("{prefix}.best_model_profile_filename"),
        best_model_profile_filename,
    );
    rec.bool(
        &format!("{prefix}.save_model_for_best_model"),
        *save_model_for_best_model,
    );
    rec.str(
        &format!("{prefix}.best_model_save_model_filename"),
        best_model_save_model_filename,
    );
    rec.bool(
        &format!("{prefix}.save_info_for_last_model"),
        *save_info_for_last_model,
    );
    rec.str(
        &format!("{prefix}.last_model_save_info_filename"),
        last_model_save_info_filename,
    );
    rec.bool(&format!("{prefix}.save_controls"), *save_controls);
    rec.str(
        &format!("{prefix}.save_controls_filename"),
        save_controls_filename,
    );
    rec.isize(
        &format!("{prefix}.save_mode_model_number"),
        *save_mode_model_number,
    );
    rec.str(&format!("{prefix}.save_mode_filename"), save_mode_filename);
    rec.i64(&format!("{prefix}.el_to_save"), i64::from(*el_to_save));
    rec.i64(
        &format!("{prefix}.order_to_save"),
        i64::from(*order_to_save),
    );
    rec.i64(&format!("{prefix}.em_to_save"), i64::from(*em_to_save));
    rec.i64(
        &format!("{prefix}.adipls_irotkr"),
        i64::from(*adipls_irotkr),
    );
    rec.i64(
        &format!("{prefix}.adipls_nprtkr"),
        i64::from(*adipls_nprtkr),
    );
    rec.i64(
        &format!("{prefix}.adipls_igm1kr"),
        i64::from(*adipls_igm1kr),
    );
    rec.i64(
        &format!("{prefix}.adipls_npgmkr"),
        i64::from(*adipls_npgmkr),
    );
    rec.slice_bool(
        &format!("{prefix}.read_extra_astero_search_inlist"),
        read_extra_astero_search_inlist,
    );
    rec.slice_str(
        &format!("{prefix}.extra_astero_search_inlist_name"),
        extra_astero_search_inlist_name,
    );
    rec.slice_str(&format!("{prefix}.constraint_names"), constraint_names);
    for (idx, elem) in indexed_constraints.iter().enumerate() {
        rec_spectro_constraint(
            elem,
            &format!("{prefix}.indexed_constraints[{idx}]"),
            rec,
        );
    }
    rec.slice_str(&format!("{prefix}.param_names"), param_names);
    for (idx, elem) in indexed_params.iter().enumerate() {
        rec_astero_search_param(
            elem,
            &format!("{prefix}.indexed_params[{idx}]"),
            rec,
        );
    }
    rec.slice_isize(&format!("{prefix}.indexed_file_cols"), indexed_file_cols);
    rec.slice_bool(&format!("{prefix}.has_custom_param"), has_custom_param);
    rec.opt_str(
        &format!("{prefix}.mesa_dir"),
        mesa_dir.as_deref().map(|p| p.to_string_lossy()).as_deref(),
    );
}

/// Records all fields of [`AsteroSearchControls`] into `rec`.
pub fn record_astero_controls(
    controls: &AsteroSearchControls,
    rec: &mut ControlDigestRecorder,
) {
    rec_astero_search_controls(controls, "astero_search_controls", rec);
}

/// Returns the SHA-256 hex digest of [`AsteroSearchControls`].
#[must_use]
pub fn digest_astero_controls(controls: &AsteroSearchControls) -> String {
    let mut rec = ControlDigestRecorder::new();
    record_astero_controls(controls, &mut rec);
    rec.sha256_hex()
}

/// Returns exact per-field mismatches between two [`AsteroSearchControls`] values.
#[must_use]
pub fn diff_astero_controls(
    a: &AsteroSearchControls,
    b: &AsteroSearchControls,
) -> Vec<(String, String, String)> {
    let mut ra = ControlDigestRecorder::new();
    record_astero_controls(a, &mut ra);
    let mut rb = ControlDigestRecorder::new();
    record_astero_controls(b, &mut rb);
    diff_recorded_entries(&ra.into_entries(), &rb.into_entries())
}
