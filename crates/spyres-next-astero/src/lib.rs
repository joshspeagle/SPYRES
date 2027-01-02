// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate asteroseismic adapter connecting `spyres-next-star`,
//! `spyres-next-gyre`, and the pure evaluation / intake / sample-I/O routines of
//! `spyres-astero` without editing any frozen crate (`#2205`).
//!
//! Library code holds no test-case names (`#148`).
//!
//! Design guarantees:
//! - **Observables**: [`adapter::AsteroObservables`] computes `mass`,
//!   `radius`, `Teff`, `L`, `log g`, surface `Z/X`, `Fe/H`, `age`,
//!   `delta_nu`, and `nu_max` with the exact definitions MESA's `astero`
//!   module and frozen `spyres-astero` read.
//! - **Dual acceptance reporting**: [`sample::SearchComparison`] records
//!   both a run's own stop/check outcome and its best `chi2` and parameters
//!   against a MESA reference row.
//! - **Clean per-trial state**: [`adapter::CleanTrialRunner`] clones an
//!   immutable base [`spyres_next_star::StarConfig`] and constructs fresh
//!   per-trial state through its caller-supplied factory, carrying zero
//!   caches between trial stars.

#![forbid(unsafe_code)]

pub mod adapter;
pub mod adipls;
pub mod controls_ext;
pub mod driver;
pub mod gyre;
pub mod sample;
pub mod search;

pub use adapter::{
    apply_param_set_to_config, parse_search_controls, read_parameter_table,
    AsteroObservables, CleanTrialRunner, ObservableOptions, SurfaceAbundances,
    STAR_DELTA_NU_SUN, STAR_NU_MAX_SUN, STAR_TEFF_SUN_ASTERO,
};
pub use adipls::{
    fgong_from_gyre_model_120, load_adipls_input, load_redistrb_input,
    NextAdipls, FGONG_IVAR_MIN,
};
pub use controls_ext::{extract_constraints, extract_params, param_set_eq};
pub use driver::{
    append_astero_not_written_outputs, astero_max_years_for_timestep,
    astero_not_written_outputs, check_astero_intake, check_sigmas_limits,
    evaluate_sample_with_radial_limit, evaluate_search_limits,
    format_astero_not_written_outputs, prepare_astero_trial_config,
    run_astero_case, run_astero_case_with_policy, run_from_file_case,
    run_newuoa_case, run_scan_grid_case, run_simplex_case,
    run_use_first_values_case, validate_param_names,
    validate_supported_controls, verify_astero_extras, verify_expected_mode,
    write_astero_intake, write_astero_run_txt, AsteroExtrasDeclaration,
    AsteroRunOptions, AsteroRunReport, AsteroStepHooks, AsteroTrialConfigPrep,
    FreqCheckResult, FreqCheckSpec, OscillationBackend, StepCheckOutcome,
};
pub use gyre::{
    build_gyre_model_120, build_gyre_model_for_star,
    compute_brunt_n2_from_faces, compute_grad_t_and_brunt_n2,
    gyre_model_from_state, GyreModel120, NextGyre,
};
pub use sample::{
    compare_best_against_mesa, eval_next_astero_sample,
    eval_next_astero_sample_with_nu_max_sun, run_from_file_samples,
    MesaReferenceBest, SearchComparison,
};
pub use search::{
    active_search_params, build_scan_grid_params, run_newuoa_search,
    run_simplex_search, set_param_by_name, try_set_param_by_name,
};
