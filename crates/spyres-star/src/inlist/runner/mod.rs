// SPDX-License-Identifier: GPL-3.0-or-later
//! Multi-stage `inlist` execution driver (`run_inlist_stage`,
//! `run_test_suite_case`), `run_star_extras` hook trait ([`StarExtras`]),
//! and bit-identical photo restart verification (`verify_photo_restart_parity`).

pub mod extras_traits;
pub mod helpers;
pub mod stage_stepper;
pub mod suite_driver;

pub use self::extras_traits::{
    install_star_aux_hooks, DefaultStarExtras, ExtrasDirective,
    RspBuildOutcome, StarExtras,
};
pub use self::helpers::{
    check_if_want_to_stop_warnings, photo_restart_filename,
    rel_run_e_err_exceeds_warn_limit, termination_code_string_okay,
    termination_code_string_okay_opt, virial_thm_rel_err_exceeds_warn_limit,
    write_pulse_data_to_case_dir, CaseRunReport, StageCounters, StageRunReport,
    StarLogsOptions, StarPhotoRestartReport,
};
pub(crate) use self::stage_stepper::StageStepper;
pub use self::stage_stepper::{run_inlist_stage, run_inlist_stage_with_logs};
pub use self::suite_driver::{
    run_test_suite_case, run_test_suite_case_with_extras,
    run_test_suite_case_with_logs, run_test_suite_case_with_options,
    run_test_suite_photo_restart_with_extras, stage_cold_run_nets,
    verify_photo_restart_parity, ColdNetsOutputGuard,
};
