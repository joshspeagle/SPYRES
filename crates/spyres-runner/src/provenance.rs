// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared `spyres-run-record/1` provenance collection and emission helpers
//! across Layer-4 `star`, `binary`, and `astero` runners (`#1815`).

use std::path::Path;

use spyres_schema::provenance::ControlWriteLog;
use spyres_schema::run_record::{
    build_run_record_from_logs, write_run_record_json, RunRecord,
    RunRecordInput,
};
use spyres_star::controls::StarError;
use spyres_star::state::model::StarModel;
use spyres_utils::sha256::compute_sha256_bytes;

/// Collect cloned provenance write logs from all four frozen control structs
/// on a [`StarModel`], tagged with `stage_id`.
#[must_use]
pub fn collect_star_model_logs(
    stage_id: &str,
    model: &StarModel,
) -> Vec<(String, ControlWriteLog)> {
    let mut out = Vec::with_capacity(4);
    for (suffix, log) in [
        ("controls", model.controls.write_log()),
        ("job", model.job.write_log()),
        ("eos", model.eos_config.write_log()),
        ("kap", model.kap_config.write_log()),
    ] {
        let mut cloned = log.clone();
        cloned.set_stage_id(stage_id);
        out.push((format!("{stage_id}:{suffix}"), cloned));
    }
    out
}

/// Build a deterministic `spyres-run-record/1` payload with a SHA-256 digest
/// over the canonical provenance serialization.
#[must_use]
pub fn build_suite_run_record(
    suite: &str,
    case_name: &str,
    logs: &[(String, ControlWriteLog)],
) -> RunRecord {
    let inputs = vec![RunRecordInput {
        stage: String::from("stage_1"),
        kind: format!("{suite}_case"),
        path: String::from(case_name),
        sha256: None,
        includes: Vec::new(),
    }];
    finalize_run_record(inputs, logs)
}

/// Build a deterministic `spyres-run-record/1` payload for a native
/// `spyres-config/1` run, recording `kind = "spyres_config_v1"` and the
/// config file SHA-256 digest (`#1827`).
#[must_use]
pub fn build_config_run_record(
    _suite: &str,
    config_path: &Path,
    config_sha256: &str,
    logs: &[(String, ControlWriteLog)],
) -> RunRecord {
    let inputs = vec![RunRecordInput {
        stage: String::from("stage_1"),
        kind: String::from("spyres_config_v1"),
        path: config_path.to_string_lossy().into_owned(),
        sha256: Some(config_sha256.to_owned()),
        includes: Vec::new(),
    }];
    finalize_run_record(inputs, logs)
}

fn finalize_run_record(
    inputs: Vec<RunRecordInput>,
    logs: &[(String, ControlWriteLog)],
) -> RunRecord {
    let borrowed: Vec<(&str, &ControlWriteLog)> = logs
        .iter()
        .map(|(label, log)| (label.as_str(), log))
        .collect();
    let mut record = build_run_record_from_logs("", inputs, &borrowed);
    record.strict_numerics = matches!(
        spyres_math::numerics_mode(),
        spyres_math::NumericsMode::Strict
    );
    let canonical = record.canonical_provenance_json();
    record.config_digest_sha256 = compute_sha256_bytes(canonical.as_bytes());
    record
}

/// Write `<output_root>/run_record.json` when `output_root` is provided.
///
/// # Errors
/// Returns [`StarError::IoError`] if directory creation or JSON writing fails.
pub fn maybe_write_run_record(
    output_root: Option<&Path>,
    record: &RunRecord,
) -> Result<(), StarError> {
    let Some(root) = output_root else {
        return Ok(());
    };
    let path = root.join("run_record.json");
    write_run_record_json(record, &path).map_err(|e| {
        StarError::IoError(format!(
            "failed to write run record {}: {e}",
            path.display()
        ))
    })?;
    Ok(())
}
