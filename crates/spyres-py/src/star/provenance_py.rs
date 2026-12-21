// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared `PyO3` helpers for `override_control`, provenance write-log export,
//! and `spyres-run-record/1` JSON emission (`#1815`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyString};
use spyres_schema::provenance::{ControlWriteLog, ProvenanceValue, WriteEvent};
use spyres_schema::run_record::{build_run_record_from_logs, RunRecordInput};
use spyres_star::state::model::StarModel;
use spyres_utils::sha256::compute_sha256_bytes;

/// Extract a typed [`ProvenanceValue`] from a Python scalar (`bool` checked
/// before `int` because `bool` subclasses `int` in Python).
///
/// # Errors
/// Returns [`PyValueError`] for unsupported Python object types.
pub(crate) fn extract_provenance_value(
    val: &Bound<'_, PyAny>,
) -> PyResult<ProvenanceValue> {
    if val.is_instance_of::<PyBool>() {
        return Ok(ProvenanceValue::Bool(val.extract::<bool>()?));
    }
    if val.is_instance_of::<PyInt>() {
        return Ok(ProvenanceValue::Int(val.extract::<i64>()?));
    }
    if val.is_instance_of::<PyString>() {
        return Ok(ProvenanceValue::String(val.extract::<String>()?));
    }
    if let Ok(v) = val.extract::<f64>() {
        return Ok(ProvenanceValue::float(v));
    }
    Err(PyValueError::new_err(format!(
        "invalid override_control value type '{}'; expected bool, int, float, or str",
        val.get_type().name()?
    )))
}

fn provenance_value_to_py<'py>(
    py: Python<'py>,
    value: &ProvenanceValue,
) -> PyResult<Py<PyAny>> {
    let obj = match value {
        ProvenanceValue::Bool(v) => v.into_pyobject(py)?.to_owned().into_any(),
        ProvenanceValue::Int(v) => v.into_pyobject(py)?.to_owned().into_any(),
        ProvenanceValue::Float { value: v, .. } => {
            v.into_pyobject(py)?.to_owned().into_any()
        }
        ProvenanceValue::String(s) => {
            s.into_pyobject(py)?.to_owned().into_any()
        }
    };
    Ok(obj.unbind())
}

/// Serialize one [`WriteEvent`] as a read-only Python dictionary preserving
/// exact IEEE-754 float bit patterns alongside decoded scalar values.
pub(crate) fn write_event_to_py_dict<'py>(
    py: Python<'py>,
    log_label: &str,
    ev: &WriteEvent,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("log", log_label)?;
    d.set_item("seq", ev.seq)?;
    d.set_item("stage_id", &ev.stage_id)?;
    d.set_item("model_number", ev.model_number)?;
    d.set_item("kind", ev.kind.as_str())?;
    d.set_item("namelist", &ev.namelist)?;
    d.set_item("key", &ev.key)?;
    d.set_item("subscript", ev.subscript.as_deref())?;
    d.set_item("qualified_key", ev.qualified_key())?;
    if let Some(old) = &ev.old_value {
        d.set_item("old_value", provenance_value_to_py(py, old)?)?;
        d.set_item(
            "old_bits",
            old.float_bits().map(|b| format!("0x{b:016x}")),
        )?;
    } else {
        d.set_item("old_value", py.None())?;
        d.set_item("old_bits", py.None())?;
    }
    d.set_item("value", provenance_value_to_py(py, &ev.value)?)?;
    d.set_item(
        "value_bits",
        ev.value.float_bits().map(|b| format!("0x{b:016x}")),
    )?;
    d.set_item("file", &ev.source.file)?;
    d.set_item("line", ev.source.line)?;
    d.set_item("reason", ev.reason.as_deref())?;
    d.set_item("actor", ev.actor.as_deref())?;
    d.set_item("site_id", ev.site_id.as_deref())?;
    d.set_item("rolled_back", ev.rolled_back)?;
    Ok(d)
}

/// Convert labeled write logs into a flat Python list of event dictionaries.
pub(crate) fn logs_to_py_list<'py>(
    py: Python<'py>,
    logs: &[(&str, &ControlWriteLog)],
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let mut out = Vec::new();
    for (label, log) in logs {
        for ev in log.events() {
            out.push(write_event_to_py_dict(py, label, ev)?);
        }
    }
    Ok(out)
}

/// Collect the four frozen control write logs attached to a [`StarModel`].
pub(crate) fn star_model_logs(
    model: &StarModel,
) -> [(&'static str, &ControlWriteLog); 4] {
    [
        ("controls", model.controls.write_log()),
        ("job", model.job.write_log()),
        ("eos", model.eos_config.write_log()),
        ("kap", model.kap_config.write_log()),
    ]
}

/// Build a deterministic `spyres-run-record/1` JSON string with SHA-256 digest
/// over canonical provenance bytes.
pub(crate) fn build_run_record_json(
    suite: &str,
    stage_id: &str,
    logs: &[(&str, &ControlWriteLog)],
) -> String {
    let inputs = vec![RunRecordInput {
        stage: String::from(stage_id),
        kind: format!("{suite}_model"),
        path: format!("in_memory:{suite}"),
        sha256: None,
        includes: Vec::new(),
    }];
    let mut rec = build_run_record_from_logs("", inputs, logs);
    let canonical = rec.canonical_provenance_json();
    rec.config_digest_sha256 = compute_sha256_bytes(canonical.as_bytes());
    rec.to_json_pretty()
}
