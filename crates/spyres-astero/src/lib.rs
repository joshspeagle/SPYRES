// SPDX-License-Identifier: GPL-3.0-or-later
//! Asteroseismic scaling relations, surface-effect frequency corrections,
//! separation ratios ($r_{01}, r_{10}, r_{02}$), composite $\chi^2$ evaluation,
//! optimization drivers, and `astero/test_suite` runner for `SPYRES`.
//!
//! Corresponds to the upstream Fortran MESA `astero/` module (`astero_def`,
//! `astero_lib`, `astero_support`, `astero_run_support`, `extras_support`, and
//! `pgstar_astero_plots`) and `star/private/report.f90` / `star_utils.f90`.
//!
//! **Status**: Closed-form surface corrections, separation ratios, and $\chi^2$
//! kernels are unit-tested; the coupled asteroseismic search driver, in-house
//! pulsation scaffolding, and `astero/test_suite` runner are **unverified**
//! against real MESA output (pending #143, #162, #170, and #171).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::unreadable_literal
)]

pub mod eval;
pub mod inlist;
pub mod pulse;
pub mod search;
pub mod work;

pub use eval::mode_scan::{
    astero_get_one_el_info, scan_bounds_from_targets, MatchedDegreeWithAlt,
};
pub use eval::ratios_chi2::{
    eval_astero_chi2, eval_frequency_ratios_r01_r10, eval_frequency_ratios_r02,
    eval_frequency_ratios_r02_with_dnu, eval_frequency_ratios_with_trimming,
    eval_r02_model_with_indices, eval_r02_obs_with_indices, get_max_sequence,
    interpolate_ratio_r010, interpolate_ratio_r02, match_modes_by_degree,
    AsteroChi2Weights, FrequencyRatiosR010, FrequencyRatiosR02Obs,
};
pub use eval::sample::{eval_model_astero_sample, AsteroSampleResult};
pub use eval::scaling::{
    eval_acoustic_profile, eval_delta_nu_asymptotic,
    eval_delta_nu_radius_scaling, eval_delta_nu_scaling,
    eval_delta_pg_bildsten2012, eval_delta_pg_traditional,
    eval_glitch_acoustic_depths, eval_nu_ac, eval_nu_max,
    eval_radial_delta_nu_ols, DELTA_NU_SUN, NU_MAX_SUN, TEFF_SUN_ASTERO,
};
pub use eval::surface_corr::{
    astero_get_kjeldsen_radial_freq_corr, astero_interpolate_l0_inertia,
    estimate_l0_n_obs, estimate_l0_n_obs_with_numax, eval_combined_corr,
    eval_cubic_corr, eval_kjeldsen_corr, eval_power_law_corr,
    eval_power_law_corr_radial_only, eval_sonoi_corr,
    eval_sonoi_corr_radial_only, eval_surf_coefs,
    get_kjeldsen_nonradial_freq_corr, get_kjeldsen_radial_freq_corr,
    init_obs_data, interpolate_l0_inertia, power_law, power_law_dual, sonoi,
    sonoi_dual, try_eval_kjeldsen_corr, InitObsDataOutput,
};
pub use inlist::config_intake::{load_astero_config, AsteroConfigBundle};
pub use inlist::controls::{
    AsteroParamSet, AsteroSearchControls, AsteroSearchParam, SpectroConstraint,
    MAX_CONSTRAINTS,
};
pub use inlist::inventory::{
    copy_cleaned_astero_case, supported_astero_control_inventory,
    validate_astero_sections_with_pgstar, AsteroControlInventory,
    ASTERO_SEARCH_CONTROLS_SUPPORTED, ASTERO_SEARCH_CONTROLS_UNUSED,
};
pub use inlist::overrides::{
    apply_astero_extras_control_write, override_astero_control,
    FrozenAsteroControls,
};
pub use inlist::parser::{
    parse_astero_search_controls, parse_astero_search_controls_from_file,
    parse_astero_search_controls_with_options,
};
pub use pulse::adipls_support::{
    adipls_get_one_el_info, spcout_adi, AdiplsModeInfoFn, AsteroAdipls,
};
pub use pulse::gyre_support::{
    astero_gyre_get_modes, store_new_oscillation_results, AsteroGyre,
};
pub use search::driver::AsteroCaseHooks as AsteroExtras;
pub use search::driver::{
    run_single_astero_track_with_case_hooks, run_star_astero,
    run_star_astero_from_bundle_with_case_hooks,
    run_star_astero_with_case_hooks, run_star_astero_with_logs,
    run_star_astero_with_options, validate_astero_case_controls,
    AsteroCaseHooks, AsteroSearchReport,
};
pub use search::powell_grid::{
    bobyqa_minimize, map_bobyqa_param, newuoa_minimize,
    powell_quadratic_minimize, scan_cartesian_grid, try_bobyqa_minimize,
    try_newuoa_minimize,
};
pub use search::sample_io::save_sample_results_to_file;
pub use search::simplex::{
    nelder_mead_minimize, simplex_minimize_with_options,
    try_simplex_minimize_with_options,
};

#[cfg(test)]
mod unit_tests;
