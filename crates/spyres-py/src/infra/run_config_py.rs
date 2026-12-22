// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for native `spyres-config/1` execution (`spyres run`,
//! `#1828`).
//!
//! Wraps the Layer-4 explicit-path config runners in `spyres-runner` across
//! `star` (and `rsp`), `binary`, and `astero`, returning both simulation
//! telemetry and the serialized `spyres-run-record/1` provenance record.

use std::path::{Path, PathBuf};

use pyo3::prelude::*;
use pyo3::types::PyDict;
use spyres_astero::AsteroCaseHooks;
use spyres_binary::BinaryLogsOptions;
use spyres_runner::{
    run_astero_config_with_run_record,
    run_binary_config_with_restart_and_run_record,
    run_star_config_with_restart_and_run_record,
};
use spyres_schema::run_record::RunRecord;
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::runner::StarLogsOptions;

use super::trace_py::{parse_opt_mode, run_in_opt_mode};
use crate::binary_astero::astero_case_hooks_py::adapter_from_extras;
use crate::binary_astero::binary_extras_adapter_py::run_with_binary_extras;
use crate::star::extras_adapter_setup_py::{
    hook_is_active, run_with_star_extras,
};
use crate::star::star_e2e_py::{
    binary_report_to_pydict, case_report_to_pydict,
};
use crate::star::star_helpers_py::to_py_err;

fn build_config_load_opts(
    inputs_base_dir: Option<&str>,
    allow_unsupported_controls: bool,
) -> ConfigLoadOptions {
    ConfigLoadOptions {
        inputs_base_dir: inputs_base_dir.map(PathBuf::from),
        verify_input_files: true,
        allow_unsupported_controls,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    }
}

fn attach_run_record(
    dict: &Bound<'_, PyDict>,
    out_dir: Option<&str>,
    record: &RunRecord,
) -> PyResult<()> {
    let record_path =
        out_dir.map(|root| Path::new(root).join("run_record.json"));
    dict.set_item(
        "run_record_path",
        record_path.map(|p| p.display().to_string()),
    )?;
    dict.set_item("run_record_json", record.to_json_pretty())?;
    Ok(())
}

/// Runs a `star` (or `rsp`) `spyres-config/1` TOML configuration file natively
/// and returns the report dict with `run_record_path` and `run_record_json`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_dir=None,
    *,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=true,
    write_profiles=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    inputs_base_dir=None,
    restart_photo=None,
    restart_stage=None,
    extras=None
))]
#[allow(clippy::too_many_arguments)]
pub fn run_star_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_dir: Option<&str>,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    inputs_base_dir: Option<&str>,
    restart_photo: Option<&str>,
    restart_stage: Option<&str>,
    extras: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts =
        build_config_load_opts(inputs_base_dir, allow_unsupported_controls);
    let logs_opts = out_dir.map_or_else(StarLogsOptions::default, |root| {
        StarLogsOptions::from_target(
            Path::new(root),
            true,
            respect_intervals,
            write_profiles,
        )
    });
    let (rep, record) = run_with_star_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_star_config_with_restart_and_run_record(
                Path::new(config_path),
                &cfg_opts,
                skip_optional,
                max_steps_per_stage,
                false,
                restart_photo.map(Path::new),
                restart_stage,
                logs_opts,
                ex,
            )
        })
    })?;
    let out = case_report_to_pydict(py, &rep)?;
    attach_run_record(&out, out_dir, &record)?;
    Ok(out)
}

/// Runs a `binary` `spyres-config/1` TOML configuration file natively and
/// returns the report dict with `run_record_path` and `run_record_json`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_dir=None,
    *,
    max_steps=None,
    respect_intervals=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    inputs_base_dir=None,
    restart_photo=None,
    extras=None
))]
#[allow(clippy::too_many_arguments)]
pub fn run_binary_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_dir: Option<&str>,
    max_steps: Option<usize>,
    respect_intervals: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    inputs_base_dir: Option<&str>,
    restart_photo: Option<&str>,
    extras: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts =
        build_config_load_opts(inputs_base_dir, allow_unsupported_controls);
    let hist_override = (!respect_intervals).then_some(1);
    let logs_opts = out_dir.map_or_else(BinaryLogsOptions::default, |root| {
        BinaryLogsOptions {
            output_root: Some(Path::new(root)),
            explicit_binary_history_file: None,
            history_interval_override: hist_override,
            write_star_logs: true,
        }
    });
    let (rep, record) = run_with_binary_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_binary_config_with_restart_and_run_record(
                Path::new(config_path),
                &cfg_opts,
                max_steps,
                restart_photo.map(Path::new),
                logs_opts,
                ex,
            )
        })
    })?;
    let out = binary_report_to_pydict(py, &rep)?;
    attach_run_record(&out, out_dir, &record)?;
    Ok(out)
}

/// Runs an `astero` `spyres-config/1` TOML configuration file natively and
/// returns the report dict with `run_record_path` and `run_record_json`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_dir=None,
    *,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=true,
    write_profiles=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    inputs_base_dir=None,
    extras=None
))]
pub fn run_astero_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_dir: Option<&str>,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    inputs_base_dir: Option<&str>,
    extras: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts =
        build_config_load_opts(inputs_base_dir, allow_unsupported_controls);
    let logs_opts = out_dir.map_or_else(StarLogsOptions::default, |root| {
        StarLogsOptions::from_target(
            Path::new(root),
            true,
            respect_intervals,
            write_profiles,
        )
    });
    let is_case_hooks = match &extras {
        Some(obj) => hook_is_active(obj.bind(py), "set_param")?,
        None => true,
    };
    if !is_case_hooks {
        let (rep, record) = run_with_star_extras(py, extras, |ex| {
            run_in_opt_mode(mode, || {
                run_astero_config_with_run_record(
                    Path::new(config_path),
                    &cfg_opts,
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    logs_opts,
                    None,
                    Some(ex),
                )
            })
        })?;
        let out = case_report_to_pydict(py, &rep)?;
        attach_run_record(&out, out_dir, &record)?;
        return Ok(out);
    }
    let mut set_param = adapter_from_extras(py, extras)?;
    let (rep, record) = py
        .detach(|| {
            run_in_opt_mode(mode, || {
                run_astero_config_with_run_record(
                    Path::new(config_path),
                    &cfg_opts,
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    logs_opts,
                    set_param.as_mut().map(|a| a as &mut dyn AsteroCaseHooks),
                    None,
                )
            })
        })
        .map_err(to_py_err)?;
    let out = case_report_to_pydict(py, &rep)?;
    attach_run_record(&out, out_dir, &record)?;
    Ok(out)
}

/// Registers native `spyres-config/1` runner functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(run_star_config, m)?)?;
    m.add_function(wrap_pyfunction!(run_binary_config, m)?)?;
    m.add_function(wrap_pyfunction!(run_astero_config, m)?)?;
    Ok(())
}
