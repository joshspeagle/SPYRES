// SPDX-License-Identifier: GPL-3.0-or-later
//! `PyO3` bindings for `spyres trace` (`star`, `binary`, `astero` incremental
//! MESA log tracers) and the 6-line MESA ASCII log reader (`#143`, `#163`).

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use numpy::PyArray1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use spyres_astero::AsteroCaseHooks;
use spyres_binary::BinaryLogsOptions;
use spyres_runner::{
    config_static_run_record, direct_static_run_record,
    run_astero_config_with_run_record,
    run_astero_test_suite_case_with_case_hooks,
    run_astero_test_suite_case_with_hooks, run_binary_config_with_run_record,
    run_binary_test_suite_case_with_extras,
    run_binary_test_suite_photo_restart_with_extras,
    run_binary_test_suite_restart_with_extras, run_star_config_with_run_record,
    run_test_suite_case_for_stage_inlist, run_test_suite_case_with_extras,
    run_test_suite_photo_restart_with_extras,
    run_test_suite_restart_with_extras,
};
use spyres_schema::run_record::RunRecord;
use spyres_star::inlist::runner::StarLogsOptions;
use spyres_star::io::log_reader::{read_mesa_log_file, MesaHeaderValue};
use spyres_star::{ConfigLoadOptions, InlistLoadOptions};

use crate::binary_astero::binary_extras_adapter_py::run_with_binary_extras;
use crate::star::extras_adapter_setup_py::{
    hook_is_active, run_with_star_extras,
};
use crate::star::star_e2e_py::{
    binary_report_to_pydict, case_report_to_pydict,
};
use crate::star::star_helpers_py::to_py_err;

pub(crate) fn parse_opt_mode(
    mode: Option<&str>,
) -> PyResult<Option<spyres_math::NumericsMode>> {
    mode.map(|raw| {
        raw.parse::<spyres_math::NumericsMode>()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    })
    .transpose()
}

pub(crate) fn run_in_opt_mode<T, F>(
    mode: Option<spyres_math::NumericsMode>,
    f: F,
) -> T
where
    F: FnOnce() -> T,
{
    if let Some(m) = mode {
        spyres_math::with_numerics_mode(m, f)
    } else {
        f()
    }
}

/// Restarts the final stage of an upstream `star/test_suite/<case>`
/// directory from a MESA or SPYRES restart photo, emitting fresh `LOGS/`
/// history rows and verifying the target `final_model` under `out_target`.
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    photo_path,
    out_target,
    max_steps=None,
    skip_optional=true,
    respect_intervals=true,
    write_profiles=false,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    final_model=None,
    cold_nets_dir=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_star_photo_restart<'py>(
    py: Python<'py>,
    case_dir: &str,
    photo_path: &str,
    out_target: &str,
    max_steps: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    final_model: Option<&str>,
    cold_nets_dir: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let opts = StarLogsOptions::from_target(
        Path::new(out_target),
        true,
        respect_intervals,
        write_profiles,
    );
    let rep = run_with_star_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_test_suite_photo_restart_with_extras(
                Path::new(case_dir),
                Path::new(photo_path),
                skip_optional,
                max_steps,
                opts,
                load_opts,
                final_model,
                cold_nets_dir.map(Path::new),
                ex,
            )
        })
    })?;
    let out = case_report_to_pydict(py, &rep.report)?;
    out.set_item("photo_model_number", rep.photo_model_number)?;
    out.set_item(
        "saved_model_path",
        rep.saved_model_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "history_path",
        rep.history_path.map(|p| p.display().to_string()),
    )?;
    Ok(out)
}

/// Restarts a `binary/test_suite/<case>` directory from a MESA `b_<photo>`
/// checkpoint set, emitting fresh `binary_history.data`, component `LOGS/`,
/// and verifying the target `final_model` under `out_target`.
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    photo_path,
    out_target,
    max_steps=None,
    respect_intervals=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    final_model=None,
    cold_nets_dir=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_binary_photo_restart<'py>(
    py: Python<'py>,
    case_dir: &str,
    photo_path: &str,
    out_target: &str,
    max_steps: Option<usize>,
    respect_intervals: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    final_model: Option<&str>,
    cold_nets_dir: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let opts = BinaryLogsOptions {
        output_root: Some(Path::new(out_target)),
        explicit_binary_history_file: None,
        history_interval_override: (!respect_intervals).then_some(1),
        write_star_logs: true,
    };
    let rep = run_with_binary_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_binary_test_suite_photo_restart_with_extras(
                Path::new(case_dir),
                Path::new(photo_path),
                max_steps,
                opts,
                load_opts,
                final_model,
                cold_nets_dir.map(Path::new),
                ex,
            )
        })
    })?;
    let out = binary_report_to_pydict(py, &rep.report)?;
    out.set_item("photo_model_number", rep.photo_model_number)?;
    out.set_item("star1_photo_model_number", rep.star1_photo_model_number)?;
    out.set_item("star2_photo_model_number", rep.star2_photo_model_number)?;
    out.set_item(
        "saved_model_path",
        rep.saved_model_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "history_path",
        rep.history_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "star1_history_path",
        rep.star1_history_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "star2_history_path",
        rep.star2_history_path.map(|p| p.display().to_string()),
    )?;
    Ok(out)
}

/// Runs an upstream `star/test_suite/<case>` directory while streaming
/// incremental MESA-format `LOGS/history.data` (and optional profiles).
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    out_target,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=false,
    write_profiles=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    stage_inlist=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_star_case<'py>(
    py: Python<'py>,
    case_dir: &str,
    out_target: &str,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    stage_inlist: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let opts = StarLogsOptions::from_target(
        Path::new(out_target),
        is_logs_dir,
        respect_intervals,
        write_profiles,
    );
    let rep = run_with_star_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || match stage_inlist {
            Some(target) => run_test_suite_case_for_stage_inlist(
                Path::new(case_dir),
                target,
                skip_optional,
                max_steps_per_stage,
                false,
                opts,
                load_opts,
                ex,
            ),
            None => run_test_suite_case_with_extras(
                Path::new(case_dir),
                skip_optional,
                max_steps_per_stage,
                false,
                opts,
                load_opts,
                ex,
            ),
        })
    })?;
    case_report_to_pydict(py, &rep)
}

/// Runs an upstream `binary/test_suite/<case>` directory while streaming
/// incremental MESA-format `binary_history.data` and component `LOGS1/`/`LOGS2/`.
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    out_target,
    max_steps=None,
    respect_intervals=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_binary_case<'py>(
    py: Python<'py>,
    case_dir: &str,
    out_target: &str,
    max_steps: Option<usize>,
    respect_intervals: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let out_p = Path::new(out_target);
    let hist_override = (!respect_intervals).then_some(1);
    let opts = if is_logs_dir {
        BinaryLogsOptions {
            output_root: Some(out_p),
            explicit_binary_history_file: None,
            history_interval_override: hist_override,
            write_star_logs: true,
        }
    } else {
        BinaryLogsOptions {
            output_root: None,
            explicit_binary_history_file: Some(out_p),
            history_interval_override: hist_override,
            write_star_logs: false,
        }
    };
    let rep = run_with_binary_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_binary_test_suite_case_with_extras(
                Path::new(case_dir),
                max_steps,
                opts,
                load_opts,
                ex,
            )
        })
    })?;
    binary_report_to_pydict(py, &rep)
}

/// Runs an upstream `astero/test_suite/<case>` directory while streaming
/// incremental MESA-format `LOGS/history.data` and asteroseismic tables.
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    out_target,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=false,
    write_profiles=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    save_search_tracks=false
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_astero_case<'py>(
    py: Python<'py>,
    case_dir: &str,
    out_target: &str,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    save_search_tracks: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    // An astero search case's extras implement `set_param` (case hooks);
    // a case with `astero_just_call_my_extras_check_model` supplies star
    // extras instead (`extras_check_model` and the other hooks).
    let is_case_hooks = match &extras {
        Some(obj) => hook_is_active(obj.bind(py), "set_param")?,
        None => true,
    };
    if !is_case_hooks {
        let rep = run_with_star_extras(py, extras, |ex| {
            run_in_opt_mode(mode, || {
                let opts = StarLogsOptions::from_target(
                    Path::new(out_target),
                    is_logs_dir,
                    respect_intervals,
                    write_profiles,
                )
                .with_save_search_tracks(save_search_tracks);
                run_astero_test_suite_case_with_hooks(
                    Path::new(case_dir),
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    opts,
                    load_opts,
                    None,
                    Some(ex),
                )
            })
        })?;
        return case_report_to_pydict(py, &rep);
    }
    let mut set_param =
        crate::binary_astero::astero_case_hooks_py::adapter_from_extras(
            py, extras,
        )?;
    let rep = py
        .detach(|| {
            run_in_opt_mode(mode, || {
                let opts = StarLogsOptions::from_target(
                    Path::new(out_target),
                    is_logs_dir,
                    respect_intervals,
                    write_profiles,
                )
                .with_save_search_tracks(save_search_tracks);
                run_astero_test_suite_case_with_case_hooks(
                    Path::new(case_dir),
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    opts,
                    load_opts,
                    set_param.as_mut().map(|a| a as &mut dyn AsteroCaseHooks),
                )
            })
        })
        .map_err(to_py_err)?;
    case_report_to_pydict(py, &rep)
}

/// Reads a 6-line-header MESA ASCII table (`history.data`, `profileN.data`, or
/// `binary_history.data`) into a dictionary of headers and 1D `float64` arrays.
#[pyfunction]
pub fn mesa_read_log_file<'py>(
    py: Python<'py>,
    path: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let tbl = py
        .detach(|| read_mesa_log_file(Path::new(path)))
        .map_err(to_py_err)?;
    let out = PyDict::new(py);
    let hdr = PyDict::new(py);
    for (k, v) in &tbl.header {
        match v {
            MesaHeaderValue::Text(s) => hdr.set_item(k, s)?,
            MesaHeaderValue::Int(i) => hdr.set_item(k, *i)?,
            MesaHeaderValue::Float(f) => hdr.set_item(k, *f)?,
        }
    }
    out.set_item("header", hdr)?;
    out.set_item("column_names", &tbl.column_names)?;
    out.set_item("num_rows", tbl.num_rows)?;

    let cols = PyDict::new(py);
    let pos_list = PyList::empty(py);
    let mut seen_names = HashSet::with_capacity(tbl.column_names.len());
    for (name, vec) in tbl.column_names.iter().zip(tbl.column_values) {
        let arr = PyArray1::from_vec(py, vec);
        if seen_names.insert(name.as_str()) {
            cols.set_item(name, &arr)?;
        }
        pos_list.append(arr)?;
    }
    out.set_item("columns", cols)?;
    out.set_item("column_values", pos_list)?;
    Ok(out)
}

fn attach_run_record_json(
    out: &Bound<'_, PyDict>,
    record: &RunRecord,
) -> PyResult<()> {
    let json_text = record.to_json_pretty();
    if let Ok(raw_path) = std::env::var("SPYRES_RUN_RECORD_PATH") {
        let trimmed = raw_path.trim();
        if !trimmed.is_empty() {
            let path = Path::new(trimmed);
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent).map_err(|e| {
                        PyValueError::new_err(format!(
                            "failed to create run record directory '{}': {e}",
                            parent.display()
                        ))
                    })?;
                }
            }
            fs::write(path, &json_text).map_err(|e| {
                PyValueError::new_err(format!(
                    "failed to write run record '{}': {e}",
                    path.display()
                ))
            })?;
        }
    }
    out.set_item("run_record_json", json_text)?;
    Ok(())
}

/// Executes a `spyres-config/1` star case while streaming incremental
/// MESA-format `LOGS/history.data` (and optional profiles) and returning
/// `run_record_json` with `input.kind == "spyres_config_v1"`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_target,
    inputs_base_dir=None,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=false,
    write_profiles=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    verify_input_files=true
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_star_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_target: &str,
    inputs_base_dir: Option<&str>,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    verify_input_files: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts = ConfigLoadOptions {
        inputs_base_dir: inputs_base_dir.map(Path::new).map(Path::to_path_buf),
        verify_input_files,
        allow_unsupported_controls,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let opts = StarLogsOptions::from_target(
        Path::new(out_target),
        is_logs_dir,
        respect_intervals,
        write_profiles,
    );
    let (rep, record) = run_with_star_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_star_config_with_run_record(
                Path::new(config_path),
                &cfg_opts,
                skip_optional,
                max_steps_per_stage,
                false,
                opts,
                ex,
            )
        })
    })?;
    let out = case_report_to_pydict(py, &rep)?;
    attach_run_record_json(&out, &record)?;
    Ok(out)
}

/// Executes a `spyres-config/1` binary case while streaming incremental
/// MESA-format `binary_history.data` and component `LOGS1/`/`LOGS2/` and
/// returning `run_record_json` with `input.kind == "spyres_config_v1"`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_target,
    inputs_base_dir=None,
    max_steps=None,
    respect_intervals=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    verify_input_files=true
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_binary_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_target: &str,
    inputs_base_dir: Option<&str>,
    max_steps: Option<usize>,
    respect_intervals: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    verify_input_files: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts = ConfigLoadOptions {
        inputs_base_dir: inputs_base_dir.map(Path::new).map(Path::to_path_buf),
        verify_input_files,
        allow_unsupported_controls,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let out_p = Path::new(out_target);
    let hist_override = (!respect_intervals).then_some(1);
    let opts = if is_logs_dir {
        BinaryLogsOptions {
            output_root: Some(out_p),
            explicit_binary_history_file: None,
            history_interval_override: hist_override,
            write_star_logs: true,
        }
    } else {
        BinaryLogsOptions {
            output_root: None,
            explicit_binary_history_file: Some(out_p),
            history_interval_override: hist_override,
            write_star_logs: false,
        }
    };
    let (rep, record) = run_with_binary_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_binary_config_with_run_record(
                Path::new(config_path),
                &cfg_opts,
                max_steps,
                opts,
                ex,
            )
        })
    })?;
    let out = binary_report_to_pydict(py, &rep)?;
    attach_run_record_json(&out, &record)?;
    Ok(out)
}

/// Executes a `spyres-config/1` astero case while streaming incremental
/// MESA-format `LOGS/history.data` and asteroseismic tables and returning
/// `run_record_json` with `input.kind == "spyres_config_v1"`.
#[pyfunction]
#[pyo3(signature = (
    config_path,
    out_target,
    inputs_base_dir=None,
    max_steps_per_stage=None,
    skip_optional=true,
    respect_intervals=false,
    write_profiles=false,
    is_logs_dir=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    verify_input_files=true,
    save_search_tracks=false
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_astero_config<'py>(
    py: Python<'py>,
    config_path: &str,
    out_target: &str,
    inputs_base_dir: Option<&str>,
    max_steps_per_stage: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    is_logs_dir: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    verify_input_files: bool,
    save_search_tracks: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let cfg_opts = ConfigLoadOptions {
        inputs_base_dir: inputs_base_dir.map(Path::new).map(Path::to_path_buf),
        verify_input_files,
        allow_unsupported_controls,
        resolution_factor: None,
        audit_allow_unported_extras: false,
    };
    let is_case_hooks = match &extras {
        Some(obj) => hook_is_active(obj.bind(py), "set_param")?,
        None => true,
    };
    let (rep, record) = if is_case_hooks {
        let mut set_param =
            crate::binary_astero::astero_case_hooks_py::adapter_from_extras(
                py, extras,
            )?;
        py.detach(|| {
            run_in_opt_mode(mode, || {
                let opts = StarLogsOptions::from_target(
                    Path::new(out_target),
                    is_logs_dir,
                    respect_intervals,
                    write_profiles,
                )
                .with_save_search_tracks(save_search_tracks);
                run_astero_config_with_run_record(
                    Path::new(config_path),
                    &cfg_opts,
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    opts,
                    set_param.as_mut().map(|a| a as &mut dyn AsteroCaseHooks),
                    None,
                )
            })
        })
        .map_err(to_py_err)?
    } else {
        run_with_star_extras(py, extras, |ex| {
            run_in_opt_mode(mode, || {
                let opts = StarLogsOptions::from_target(
                    Path::new(out_target),
                    is_logs_dir,
                    respect_intervals,
                    write_profiles,
                )
                .with_save_search_tracks(save_search_tracks);
                run_astero_config_with_run_record(
                    Path::new(config_path),
                    &cfg_opts,
                    skip_optional,
                    max_steps_per_stage,
                    false,
                    opts,
                    None,
                    Some(ex),
                )
            })
        })?
    };
    let out = case_report_to_pydict(py, &rep)?;
    attach_run_record_json(&out, &record)?;
    Ok(out)
}

/// Restarts a star case directory from `photo_path` using `./re` semantics
/// (resuming in `restart_stage` or the active stage, continuing through later
/// stages, preserving existing `LOGS/`, and persisting new artifacts under
/// `out_target`).
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    photo_path,
    out_target,
    max_steps=None,
    skip_optional=true,
    respect_intervals=true,
    write_profiles=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None,
    restart_stage=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_star_restart<'py>(
    py: Python<'py>,
    case_dir: &str,
    photo_path: &str,
    out_target: &str,
    max_steps: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
    restart_stage: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let opts = StarLogsOptions::from_target(
        Path::new(out_target),
        true,
        respect_intervals,
        write_profiles,
    );
    let rep = run_with_star_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_test_suite_restart_with_extras(
                Path::new(case_dir),
                Path::new(photo_path),
                restart_stage,
                skip_optional,
                max_steps,
                opts,
                load_opts,
                ex,
            )
        })
    })?;
    let out = case_report_to_pydict(py, &rep.report)?;
    out.set_item("photo_model_number", rep.photo_model_number)?;
    out.set_item(
        "history_path",
        rep.history_path.map(|p| p.display().to_string()),
    )?;
    Ok(out)
}

/// Restarts a coupled binary case directory from `photo_path` (`b_<stem>`)
/// using `./re` semantics (preserving existing `binary_history.data` and
/// component `LOGS*/` for append and persisting new artifacts under
/// `out_target`).
#[pyfunction]
#[pyo3(signature = (
    case_dir,
    photo_path,
    out_target,
    max_steps=None,
    respect_intervals=true,
    numerics_mode=None,
    allow_unsupported_controls=false,
    extras=None
))]
#[allow(clippy::too_many_arguments)]
pub fn trace_binary_restart<'py>(
    py: Python<'py>,
    case_dir: &str,
    photo_path: &str,
    out_target: &str,
    max_steps: Option<usize>,
    respect_intervals: bool,
    numerics_mode: Option<&str>,
    allow_unsupported_controls: bool,
    extras: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let mode = parse_opt_mode(numerics_mode)?;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls,
        resolution_factor: None,
    };
    let opts = BinaryLogsOptions {
        output_root: Some(Path::new(out_target)),
        explicit_binary_history_file: None,
        history_interval_override: (!respect_intervals).then_some(1),
        write_star_logs: true,
    };
    let rep = run_with_binary_extras(py, extras, |ex| {
        run_in_opt_mode(mode, || {
            run_binary_test_suite_restart_with_extras(
                Path::new(case_dir),
                Path::new(photo_path),
                max_steps,
                opts,
                load_opts,
                ex,
            )
        })
    })?;
    let out = binary_report_to_pydict(py, &rep.report)?;
    out.set_item("photo_model_number", rep.photo_model_number)?;
    out.set_item("star1_photo_model_number", rep.star1_photo_model_number)?;
    out.set_item("star2_photo_model_number", rep.star2_photo_model_number)?;
    out.set_item(
        "history_path",
        rep.history_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "star1_history_path",
        rep.star1_history_path.map(|p| p.display().to_string()),
    )?;
    out.set_item(
        "star2_history_path",
        rep.star2_history_path.map(|p| p.display().to_string()),
    )?;
    Ok(out)
}

/// Builds the load-time `spyres-run-record/1` of a run without evolving a
/// star and returns it as JSON (`#2234`): `mode = "direct"` reads the case
/// directory `path` as a direct run does (for `star`, only the `do_one`
/// part `inlist` when given), and `mode = "config"` loads the
/// `spyres-config/1` file `path` as a config run does.
#[pyfunction]
#[pyo3(signature = (
    suite,
    mode,
    path,
    inlist=None,
    inputs_base_dir=None,
    skip_optional=true,
    allow_unsupported_controls=false
))]
pub fn static_run_record_json(
    suite: &str,
    mode: &str,
    path: &str,
    inlist: Option<&str>,
    inputs_base_dir: Option<&str>,
    skip_optional: bool,
    allow_unsupported_controls: bool,
) -> PyResult<String> {
    let record = match mode {
        "direct" => direct_static_run_record(
            suite,
            Path::new(path),
            inlist,
            skip_optional,
            InlistLoadOptions {
                allow_unsupported_controls,
                resolution_factor: None,
            },
        ),
        "config" => config_static_run_record(
            suite,
            Path::new(path),
            &ConfigLoadOptions {
                inputs_base_dir: inputs_base_dir
                    .map(Path::new)
                    .map(Path::to_path_buf),
                verify_input_files: true,
                allow_unsupported_controls,
                resolution_factor: None,
                audit_allow_unported_extras: false,
            },
        ),
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown mode '{other}' (expected direct or config)"
            )))
        }
    }
    .map_err(to_py_err)?;
    Ok(record.to_json_pretty())
}

/// Registers incremental tracer and MESA log-reader functions on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(trace_star_case, m)?)?;
    m.add_function(wrap_pyfunction!(trace_star_config, m)?)?;
    m.add_function(wrap_pyfunction!(trace_star_photo_restart, m)?)?;
    m.add_function(wrap_pyfunction!(trace_star_restart, m)?)?;
    m.add_function(wrap_pyfunction!(trace_binary_case, m)?)?;
    m.add_function(wrap_pyfunction!(trace_binary_config, m)?)?;
    m.add_function(wrap_pyfunction!(trace_binary_photo_restart, m)?)?;
    m.add_function(wrap_pyfunction!(trace_binary_restart, m)?)?;
    m.add_function(wrap_pyfunction!(trace_astero_case, m)?)?;
    m.add_function(wrap_pyfunction!(trace_astero_config, m)?)?;
    m.add_function(wrap_pyfunction!(mesa_read_log_file, m)?)?;
    m.add_function(wrap_pyfunction!(static_run_record_json, m)?)?;
    Ok(())
}
