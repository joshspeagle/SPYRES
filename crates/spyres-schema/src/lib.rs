// SPDX-License-Identifier: GPL-3.0-or-later
//! Declarative MESA `.defaults` and `*_columns.list` schema parser and
//! Fortran `&namelist` (`inlist`) validator for `SPYRES`.
//!
//! Parses upstream MESA `<pkg>/defaults/*.defaults` and `*_columns.list`
//! files into typed [`ControlDefault`] and [`ColumnEntry`] structures, and
//! validates legacy Fortran `&namelist ... /` configurations against those
//! schemas in 100% Safe Rust.

pub mod namelist;
pub mod provenance;
pub mod run_record;
pub mod validation;

mod defaults;
mod types;

pub use defaults::{
    parse_columns_file, parse_columns_text, parse_control_value,
    parse_defaults_file, parse_defaults_text, strip_fortran_comment,
};
pub use namelist::{
    default_mesa_lower_bound, parse_namelist_file, parse_namelist_text,
    parse_namelist_text_with_lower_bounds, validate_namelist_block,
    NamelistAssignment, NamelistBlock,
};
pub use provenance::{
    ControlWriteLog, FrozenControls, InternalWriteNote, LogCheckpoint,
    OverrideError, ProvenanceValue, SourceLocation, WriteEvent, WriteKind,
    WriteRecord,
};
pub use run_record::{
    build_run_record_from_logs, write_run_record_json, JsonValue, RunRecord,
    RunRecordFinding, RunRecordHistoryEvent, RunRecordInput, RunRecordPolicy,
    RunRecordProvenanceEntry, MESA_RELEASE, RUN_RECORD_SCHEMA, SPYRES_VERSION,
};
pub use types::{
    ColumnEntry, ControlDefault, ControlType, ControlValue, SchemaError,
};
pub use validation::{
    copy_cleaned_case_dir, is_headless_plotting_section, is_include_key,
    is_known_upstream_only_section, section_include_prefix,
    upstream_section_keys, ControlValidationReport,
};
