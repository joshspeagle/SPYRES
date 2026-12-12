// SPDX-License-Identifier: GPL-3.0-or-later
//! Supported `&astero_search_controls` schema inventory, validation, and
//! case-cleaning utility (infrastructure, no upstream counterpart).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use spyres_schema::{
    copy_cleaned_case_dir, is_headless_plotting_section, is_include_key,
    upstream_section_keys, ControlValidationReport,
};
use spyres_star::{supported_star_control_inventory, StarError};

/// Supported `&astero_search_controls` keys in MESA `26.4.1`.
pub const ASTERO_SEARCH_CONTROLS_SUPPORTED: &[&str] = &[
    "add_atmosphere",
    "add_center_point",
    "adipls_igm1kr",
    "adipls_irotkr",
    "adipls_npgmkr",
    "adipls_nprtkr",
    "age_sigma",
    "age_target",
    "astero_results_dbl_format",
    "astero_results_directory",
    "astero_results_int_format",
    "astero_results_txt_format",
    "avg_age_sigma_limit",
    "avg_model_number_sigma_limit",
    "best_model_fgong_filename",
    "best_model_gyre_filename",
    "best_model_profile_filename",
    "best_model_save_model_filename",
    "bobyqa_output_filename",
    "bobyqa_rhoend",
    "chi2_delta_nu_limit",
    "chi2_limit_for_small_timesteps",
    "chi2_limit_for_smaller_timesteps",
    "chi2_limit_for_smallest_timesteps",
    "chi2_radial_limit",
    "chi2_relative_increase_limit",
    "chi2_search_limit1",
    "chi2_search_limit2",
    "chi2_seismo_delta_nu_fraction",
    "chi2_seismo_fraction",
    "chi2_seismo_nu_max_fraction",
    "chi2_seismo_r_010_fraction",
    "chi2_seismo_r_02_fraction",
    "chi2_spectroscopic_limit",
    "constraint_name",
    "constraint_sigma",
    "constraint_target",
    "correction_b",
    "correction_factor",
    "correction_scheme",
    "delta_nu",
    "delta_nu_sigma",
    "delta_param",
    "do_redistribute_mesh",
    "dt_for_smaller_steps_before_age_target",
    "dydz",
    "el_to_save",
    "em_to_save",
    "eval_chi2_at_target_age_only",
    "extra_astero_search_inlist_name",
    "f0_ov_div_f_ov",
    "fgong_postfix",
    "fgong_prefix",
    "file_column_for_param",
    "filename_for_parameters",
    "first_param",
    "freq_sigma",
    "freq_target",
    "from_file_output_filename",
    "gyre_input_file",
    "gyre_non_ad",
    "gyre_postfix",
    "gyre_prefix",
    "include_age_in_chi2_spectro",
    "include_constraint_in_chi2_spectro",
    "iscan_factor",
    "keep_surface_point",
    "l0_n_obs",
    "last_model_save_info_filename",
    "limit_num_chi2_too_big",
    "lnuc_div_l_limit",
    "max_age_for_chi2",
    "max_num_from_file",
    "max_num_gyre_points",
    "max_num_samples_for_avg",
    "max_param",
    "max_yrs_dt_chi2_small_limit",
    "max_yrs_dt_chi2_smaller_limit",
    "max_yrs_dt_chi2_smallest_limit",
    "max_yrs_dt_when_cold",
    "max_yrs_dt_when_hot",
    "max_yrs_dt_when_warm",
    "min_age_for_chi2",
    "min_age_limit",
    "min_num_samples_for_avg",
    "min_param",
    "model_num_digits",
    "newuoa_output_filename",
    "newuoa_rhoend",
    "nl",
    "normalize_chi2_seismo_frequencies",
    "normalize_chi2_seismo_r_010",
    "normalize_chi2_seismo_r_02",
    "normalize_chi2_spectro",
    "nu_lower_factor",
    "nu_max",
    "nu_max_sigma",
    "nu_upper_factor",
    "num_digits",
    "num_smaller_steps_before_age_target",
    "order_to_save",
    "oscillation_code",
    "param_name",
    "read_extra_astero_search_inlist",
    "restart_scan_grid_from_file",
    "restart_simplex_from_file",
    "sample_results_postfix",
    "sample_results_prefix",
    "save_controls",
    "save_controls_filename",
    "save_info_for_last_model",
    "save_mode_filename",
    "save_mode_model_number",
    "save_model_for_best_model",
    "save_next_best_at_higher_frequency",
    "save_next_best_at_lower_frequency",
    "scan_grid_output_filename",
    "search_type",
    "sigmas_coeff_for_constraint_limit",
    "sigmas_coeff_for_delta_nu_limit",
    "simplex_adaptive_random_search",
    "simplex_alpha",
    "simplex_beta",
    "simplex_centroid_weight_power",
    "simplex_chi2_tol",
    "simplex_delta",
    "simplex_enforce_bounds",
    "simplex_fcn_calls_max",
    "simplex_gamma",
    "simplex_itermax",
    "simplex_output_filename",
    "simplex_seed",
    "simplex_x_atol",
    "simplex_x_rtol",
    "surf_coef1_name",
    "surf_coef2_name",
    "trace_chi2_seismo_delta_nu_info",
    "trace_chi2_seismo_frequencies_info",
    "trace_chi2_seismo_nu_max_info",
    "trace_chi2_seismo_ratios_info",
    "trace_chi2_spectro_info",
    "trace_limits",
    "trace_time_in_oscillation_code",
    "vary_param",
    "write_best_model_data_for_each_sample",
    "write_fgong_for_best_model",
    "write_fgong_for_each_model",
    "write_gyre_for_best_model",
    "write_gyre_for_each_model",
    "write_profile_for_best_model",
    "y0",
    "y_depends_on_z",
    "y_frac_he3",
    "z_div_x_solar",
];

/// Parsed-but-unused or unimplemented `&astero_search_controls` keys (`0` remaining).
pub const ASTERO_SEARCH_CONTROLS_UNUSED: &[&str] = &[];

/// Supported control-key sets for asteroseismic namelists.
#[derive(Clone, Debug)]
pub struct AsteroControlInventory {
    /// Supported `&astero_search_controls` keys.
    pub supported: HashSet<&'static str>,
    /// Unimplemented / parsed-but-unused `&astero_search_controls` keys.
    pub unused: HashSet<&'static str>,
}

static ASTERO_INVENTORY: OnceLock<AsteroControlInventory> = OnceLock::new();

/// Returns the cached [`AsteroControlInventory`] for asteroseismic namelists.
#[must_use]
pub fn supported_astero_control_inventory() -> &'static AsteroControlInventory {
    ASTERO_INVENTORY.get_or_init(|| AsteroControlInventory {
        supported: ASTERO_SEARCH_CONTROLS_SUPPORTED.iter().copied().collect(),
        unused: ASTERO_SEARCH_CONTROLS_UNUSED.iter().copied().collect(),
    })
}

/// Validates parsed asteroseismic namelist sections against MESA `26.4.1`
/// defaults with `&astero_pgstar_controls` validation gated by `pgstar_active`
/// (`astero/private/astero_run_support.f90:103-106`).
#[must_use]
pub fn validate_astero_sections_with_pgstar<S: ::std::hash::BuildHasher>(
    sections: &HashMap<String, Vec<String>, S>,
    pgstar_active: bool,
) -> ControlValidationReport {
    let inv = supported_astero_control_inventory();
    let empty: HashSet<&'static str> = HashSet::new();
    let mut report = ControlValidationReport::default();

    for (sec, keys) in sections {
        match sec.as_str() {
            "astero_pgstar_controls" => {
                report.validate_headless_plotting_section_with_active(
                    sec,
                    keys,
                    pgstar_active,
                );
            }
            "astero_search_controls" => {
                report.validate_implemented_section(
                    sec,
                    keys,
                    &inv.supported,
                    &inv.unused,
                    &empty,
                );
            }
            other => {
                if is_headless_plotting_section(other) {
                    report.validate_headless_plotting_section_with_active(
                        other,
                        keys,
                        pgstar_active,
                    );
                } else {
                    report.validate_other_section(other);
                }
            }
        }
    }
    report
}

/// Copies an asteroseismic test case directory `src_case` to `dst_case` and
/// strips unsupported sections/keys so strict `#147` loading passes cleanly.
///
/// # Errors
/// Returns [`StarError::IoError`] if copying or rewriting files fails.
pub fn copy_cleaned_astero_case(
    src_case: &Path,
    dst_case: &Path,
) -> Result<(), StarError> {
    let star_inv = supported_star_control_inventory();
    let ast_inv = supported_astero_control_inventory();
    copy_cleaned_case_dir(
        src_case,
        dst_case,
        &|sec| {
            matches!(
                sec,
                "star_job"
                    | "eos"
                    | "kap"
                    | "controls"
                    | "pgstar"
                    | "astero_search_controls"
                    | "astero_pgstar_controls"
            )
        },
        &|sec, key| match sec {
            "star_job" => {
                is_include_key(sec, key)
                    || star_inv.star_job_supported.contains(key)
                    || star_inv.star_job_headless_gui_flags.contains(key)
            }
            "eos" => {
                is_include_key(sec, key) || star_inv.eos_supported.contains(key)
            }
            "kap" => {
                is_include_key(sec, key) || star_inv.kap_supported.contains(key)
            }
            "controls" => {
                is_include_key(sec, key)
                    || star_inv.controls_supported.contains(key)
            }
            "astero_search_controls" => {
                is_include_key(sec, key) || ast_inv.supported.contains(key)
            }
            "pgstar" | "astero_pgstar_controls" => {
                is_include_key(sec, key)
                    || upstream_section_keys(sec)
                        .is_some_and(|set| set.contains(key))
            }
            _ => false,
        },
    )
    .map_err(|e| StarError::IoError(e.to_string()))
}
