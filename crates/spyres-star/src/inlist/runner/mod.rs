// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-stage `inlist` execution driver (`run_inlist_stage`,
//! `run_do_one_stage`, `run_multi_stars_stage`), `run_star_extras` hook trait
//! ([`StarExtras`]), and photo restart check (`verify_photo_restart_parity`).

pub mod extras_traits;
pub mod helpers;
pub mod stage_stepper;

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
pub use self::stage_stepper::{
    run_do_one_stage, run_do_one_stage_from_bundle,
    run_do_one_stage_from_bundle_with_stage_id,
    run_do_one_stage_from_config_stage,
    run_do_one_stage_from_config_stage_with_stage_id,
    run_do_one_stage_with_stage_id, run_inlist_stage,
    run_inlist_stage_with_logs, run_multi_stars_stage,
    run_multi_stars_stage_from_config, verify_photo_restart_parity,
    MultiStarStageOutcome, StarStageOutcome,
};
