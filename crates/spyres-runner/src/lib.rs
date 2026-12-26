// SPDX-License-Identifier: GPL-3.0-or-later
//! Layer-4 suite runners, temporary case staging, and process-environment
//! resolution for `SPYRES` (`#1841`).
//!
//! Keeps `TempCaseStaging`, `ColdNetsOutputGuard`, `test_suite` drivers, and
//! process environment lookups outside the Layer 0-3 simulation engines.

pub mod astero;
pub mod binary;
pub mod inlist_env;
pub mod inlist_provenance;
pub mod provenance;
pub mod pulse_test;
pub mod staging;
pub mod star;
pub mod static_provenance;

pub use crate::astero::{
    copy_generated_staged_artifacts, is_astero_search_passed, run_astero_case,
    run_astero_config, run_astero_config_with_run_record,
    run_astero_test_suite_case, run_astero_test_suite_case_with_case_hooks,
    run_astero_test_suite_case_with_hooks,
    run_astero_test_suite_case_with_logs,
    run_astero_test_suite_case_with_options,
    run_astero_test_suite_case_with_run_record, snapshot_staged_files,
    AsteroRunOptions,
};
pub use crate::binary::{
    run_binary_config, run_binary_config_with_restart_and_run_record,
    run_binary_config_with_run_record, run_binary_suite_case,
    run_binary_test_suite_case, run_binary_test_suite_case_with_extras,
    run_binary_test_suite_case_with_logs,
    run_binary_test_suite_case_with_options,
    run_binary_test_suite_case_with_run_record,
    run_binary_test_suite_photo_restart_with_extras,
    run_binary_test_suite_restart_with_extras, BinaryRunOptions,
};
pub use crate::inlist_env::{
    apply_runner_inlist_env, resolve_inlist_fname, resolve_mesa_dir_env,
    resolve_resolution_factor_env,
};
pub use crate::provenance::{
    build_config_run_record, build_suite_run_record, collect_star_model_logs,
    maybe_write_run_record, ProvenanceCollector,
};
pub use crate::pulse_test::{
    run_adipls_test_suite_from_fgong, run_gyre_test_suite_values,
};
pub use crate::staging::TempCaseStaging;
pub use crate::star::{
    run_star_case, run_star_config,
    run_star_config_with_restart_and_run_record,
    run_star_config_with_run_record, run_test_suite_case,
    run_test_suite_case_for_stage_inlist, run_test_suite_case_with_extras,
    run_test_suite_case_with_logs, run_test_suite_case_with_options,
    run_test_suite_case_with_run_record,
    run_test_suite_photo_restart_with_extras,
    run_test_suite_restart_with_extras, stage_cold_run_nets,
    ColdNetsOutputGuard, StarRunOptions,
};
pub use crate::static_provenance::{
    config_static_run_record, direct_static_run_record,
};
