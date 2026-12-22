// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary star orbital mechanics, Roche-lobe overflow, angular momentum loss,
//! tidal synchronization/circularization, and coupled binary evolution for
//! `SPYRES`.
//!
//! Corresponds to the upstream Fortran MESA `binary/` module (`binary_def`,
//! `binary_lib`, `binary_utils`, `binary_mdot`, `binary_disk`, `binary_wind`,
//! `binary_jdot`, `binary_tides`, `binary_edot`, `binary_timestep`, and
//! `binary_evolve`).
//!
//! **Status**: Closed-form Roche-lobe, torque, and mass-transfer kernels are
//! unit-tested; the coupled `BinarySystem` evolution driver, orbital step
//! sequence, implicit mass-transfer search, and `binary/test_suite` runner are
//! **unverified** against real MESA output (pending #143, #154, and #160).

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::fn_params_excessive_bools,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc,
    clippy::module_name_repetitions,
    clippy::must_use_candidate,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::suboptimal_flops,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

pub mod history;
pub mod inlist;
pub mod other;
pub mod physics;
pub mod step;
pub mod system;
pub mod work;

pub use history::columns::{
    default_binary_history_specs, parse_binary_history_columns,
    resolve_binary_history_columns, BinaryHistoryColumnSpec,
    BINARY_LOG_COL_WIDTH, DEFAULT_BINARY_HISTORY_COLUMNS_TEXT,
};
pub use history::eval::{
    binary_history_row_as_f64_pairs, evaluate_binary_history_row,
};
pub use history::writer::{
    format_binary_history_data_line, format_binary_history_file_header,
    BinaryLogsWriter, IncrementalBinaryHistoryWriter,
};
pub use inlist::config_intake::{load_binary_config, BinaryConfigBundle};
pub use inlist::controls::{BinaryInlistControls, BINARY_NUM_X_CTRLS};
pub use inlist::inventory::{
    copy_cleaned_binary_case, supported_binary_control_inventory,
    validate_binary_sections, BinaryControlInventory,
    BINARY_CONTROLS_SUPPORTED, BINARY_CONTROLS_TERMINAL_OUTPUT,
    BINARY_JOB_HEADLESS_GUI, BINARY_JOB_SUPPORTED, BINARY_JOB_TERMINAL_OUTPUT,
};
pub use physics::ce::BinaryCeOtherHooks;
pub use physics::disk::eval_l2_mass_loss_fraction;
pub use physics::edd_wind::{
    bh_initial_equatorial_mass, eval_accreted_material_j, eval_bh_spin,
    eval_bondi_hoyle_wind_fraction, eval_mdot_edd,
    eval_mdot_edd_with_overrides, eval_point_mass_edd_and_retention,
    eval_tout_wind_enhancement, eval_tout_wind_enhancement_orbit_averaged,
    PointMassEddRetention,
};
pub use physics::jdot_tides::{
    check_jdot_mb_conditions, eval_edot_tidal_hut, eval_jdot_gr, eval_jdot_ls,
    eval_jdot_ls_with_am_removed, eval_jdot_ls_with_winds, eval_jdot_mb,
    eval_jdot_mb_with_scale_mass, eval_jdot_missing_wind, eval_jdot_ml,
    eval_k_div_t_convective, eval_k_div_t_radiative, eval_tsync, hut_f2,
    hut_f3, hut_f4, hut_f5,
};
pub use physics::mdot::{
    eval_arras_mdot_thin, eval_edot_enhancement_isotropic,
    eval_kolb_mdot_eccentric, eval_kolb_mdot_eccentric_photosphere,
    eval_kolb_mdot_thick, eval_kolb_mdot_thick_photosphere,
    eval_ritter_mdot_eccentric, eval_ritter_mdot_thin, kolb_f3,
    update_change_factor_after_step, ImplicitMdotSolver, ImplicitRlofSolver,
    ImplicitStepAction,
};
pub use physics::orbit::{
    build_anomaly_grid, eval_j_orb, eval_l2_overflow_limit,
    eval_rl_relative_gap, eval_rlobe, eval_rlobe_ad, period_from_separation,
    separation_from_j_orb, separation_from_period,
};
pub use physics::roche_deformation::{
    eval_synchronicity_switch, BinaryTidalDeformationHook,
    RocheDeformationTables, RocheTable2D, ROCHE_NUDGE,
};
pub use step::driver::BinaryStepOutcome;
pub use step::extras::{BinaryExtras, BinaryExtrasAction, DefaultBinaryExtras};
pub use step::session::{
    run_binary_case,
    run_binary_case_from_config_photo_restart_with_logs_and_record,
    run_binary_case_from_config_with_logs_and_record,
    run_binary_photo_restart_case, BinaryCaseRunReport, BinaryLogsOptions,
    BinaryPhotoRestartReport,
};
pub use step::timestep::{
    binary_dt_why_str, binary_pick_next_timestep, check_binary_hard_limits,
    BinaryHardLimitViolation, BinaryTimestepControls, B_NUM_TLIM, B_TLIM_COMP,
    B_TLIM_DM, B_TLIM_ECC, B_TLIM_ENV, B_TLIM_JORB, B_TLIM_ROCHE, B_TLIM_SEP,
};
pub use system::edot::{
    eval_coupled_edot, eval_coupled_edot_breakdown, EdotBreakdown,
};
pub use system::field_accessor::{
    binary_field_catalog, binary_get_field, FieldDescriptor, FieldLookupError,
    StarFieldValue, BINARY_FIELD_CATALOG,
};
pub use system::jdot::{eval_gated_jdot, JdotBreakdown};
pub use system::photo_mesa_build::{
    BinaryPhotoHistory, BinaryStepValues, BinaryXtra,
};
pub use system::photos::{load_mesa_binary_photo, LoadedMesaBinaryPhoto};
pub use system::rlof::{
    blend_explicit_mdot, eval_scheme_explicit_mdot,
    eval_scheme_explicit_mdot_with_steps, prepare_coupled_mdots,
    prepare_coupled_mdots_with_extras, set_accretion_composition,
    star_skips_hard_limits, CoupledMdotAccounting, MAX_NUM_ACCRETION_SPECIES,
};
pub use system::snapshot::BinaryStepSnapshot;
pub use system::system::{BinaryCompanion, BinaryStepCounters, BinarySystem};
pub use system::tides::{
    BinaryTidesOtherHandle, BinaryTidesOtherHooks, NullBinaryTidesOtherHooks,
};
pub use system::wind::eval_star_intrinsic_wind_cgs_eccentric;

#[cfg(test)]
mod unit_tests;
