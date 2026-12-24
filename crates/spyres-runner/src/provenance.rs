// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared `spyres-run-record/1` provenance collection and emission helpers
//! across Layer-4 `star`, `binary`, and `astero` runners (`#1815`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use spyres_schema::provenance::{
    ControlWriteLog, ProvenanceValue, SourceLocation, WriteEvent, WriteKind,
};
use spyres_schema::run_record::{
    build_run_record_from_logs, write_run_record_json, JsonValue, RunRecord,
    RunRecordInput,
};
use spyres_star::controls::StarError;
use spyres_star::state::model::StarModel;
use spyres_utils::sha256::compute_sha256_bytes;

use crate::inlist_provenance::{
    defaults_reset_ref, find_mesa_defaults_root, inlist_load_logs, MesaDefaults,
};

/// Namelists recorded for each star stage, in collected-log order.
pub const STAR_NAMELISTS: [&str; 4] = ["controls", "star_job", "eos", "kap"];

/// Actor tag on the `.defaults` reset events recorded at a stage boundary.
pub const STAGE_RESET_ACTOR: &str = "stage_defaults_reset";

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

/// Whether `ev` is a static load event: a value given to a control when the
/// stage's settings are read, before any step (`InlistAssignment`, a
/// `spyres-config/1` baseline `StageDefault`, or a `.defaults` reset).
fn is_static_load(ev: &WriteEvent) -> bool {
    ev.model_number.is_none()
        && !ev.key.starts_with("__")
        && matches!(
            ev.kind,
            WriteKind::InlistAssignment
                | WriteKind::StageDefault
                | WriteKind::MesaDefault
        )
}

/// The namelist a collected log records: the namelist of its first event,
/// else the one its label suffix names.
fn log_namelist(label: &str, log: &ControlWriteLog) -> Option<String> {
    if let Some(ev) = log.events().first() {
        return Some(ev.namelist.clone());
    }
    let nl = match label.rsplit(':').next()? {
        "controls" if label.starts_with("binary:") => "binary_controls",
        "controls" => "controls",
        "job" => "star_job",
        "eos" => "eos",
        "kap" => "kap",
        _ => return None,
    };
    Some(nl.to_owned())
}

fn provenance_error(id: &str, stage: &str, message: String) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(String::from("id"), JsonValue::String(id.to_owned()));
    obj.insert(String::from("message"), JsonValue::String(message));
    obj.insert(
        String::from("severity"),
        JsonValue::String(String::from("error")),
    );
    obj.insert(String::from("stage"), JsonValue::String(stage.to_owned()));
    JsonValue::Object(obj)
}

/// A control the previous stage wrote, with what its reset needs.
#[derive(Debug)]
struct SeenControl {
    namelist: String,
    key: String,
    subscript: Option<String>,
    /// Loaded from the stage's settings (a namelist member, so a missing
    /// default is an error), as opposed to only written while running,
    /// which may be engine state no reader resets (`s% do_burn`,
    /// `star/private/struct_burn_mix.f90:79`).
    from_settings: bool,
    /// The last value, so an integer default literal of a real control
    /// (`dxdt_nuc_factor = 1`) is recorded as a float.
    last_is_float: bool,
}

/// Collects per-stage provenance logs for one run and records the control
/// resets at each stage boundary (`#2234`).
///
/// Each `do_one` part of a MESA `rn` script is a new `./star` process
/// (`star/test_suite/test_suite_helpers:25`, `rn1:6`) whose readers reset
/// every control to its `.defaults` value before reading the part's inlist
/// (`star/private/ctrls_io.f90:599-600`,
/// `star/private/star_job_ctrls_io.f90:544`,
/// `eos/private/eos_ctrls_io.f90:276`, `kap/private/kap_ctrls_io.f90:144`).
/// So a control written in an earlier stage that the next stage does not
/// load returns to its default. [`Self::push_stage`] records that return as
/// a `MesaDefault` event at the start of the stage, so each control's
/// `effective_value` is the value of the last stage.
#[derive(Debug)]
pub struct ProvenanceCollector {
    logs: Vec<(String, ControlWriteLog)>,
    seen: BTreeMap<String, SeenControl>,
    defaults: MesaDefaults,
    errors: Vec<JsonValue>,
}

impl ProvenanceCollector {
    /// A collector reading `.defaults` from the MESA root found from
    /// `case_dir` ([`find_mesa_defaults_root`]); the files are read only if a
    /// reset is needed.
    #[must_use]
    pub fn new(case_dir: &Path) -> Self {
        Self::with_defaults(MesaDefaults::new(find_mesa_defaults_root(
            case_dir,
        )))
    }

    /// A collector reading `.defaults` through `defaults`.
    #[must_use]
    pub fn with_defaults(defaults: MesaDefaults) -> Self {
        Self {
            logs: Vec::new(),
            seen: BTreeMap::new(),
            defaults,
            errors: Vec::new(),
        }
    }

    /// Appends logs that belong to no stage (the astero search controls),
    /// without stage-boundary resets.
    pub fn push_unstaged(&mut self, logs: Vec<(String, ControlWriteLog)>) {
        self.logs.extend(logs);
    }

    /// Appends one stage's logs, first prepending a `.defaults` reset event
    /// for every control an earlier stage wrote that this stage does not
    /// load. A reset whose default cannot be found is reported as a run-record
    /// error when the earlier stage loaded the control from its settings, and
    /// skipped when it only wrote it while running (engine state).
    pub fn push_stage(
        &mut self,
        stage_id: &str,
        mut logs: Vec<(String, ControlWriteLog)>,
    ) {
        let loaded: BTreeSet<String> = logs
            .iter()
            .flat_map(|(_, log)| log.active_events())
            .filter(|ev| is_static_load(ev))
            .map(WriteEvent::qualified_key)
            .collect();
        let mut resets: BTreeMap<String, Vec<WriteEvent>> = BTreeMap::new();
        for (qkey, seen) in &self.seen {
            if loaded.contains(qkey) {
                continue;
            }
            let (nl, key, sub) = (&seen.namelist, &seen.key, &seen.subscript);
            match self.defaults.lookup(nl, key, sub.as_deref()) {
                Ok(mut def) => {
                    if let (true, ProvenanceValue::Int(i)) =
                        (seen.last_is_float, &def.value)
                    {
                        #[allow(clippy::cast_precision_loss)]
                        let as_float = *i as f64;
                        def.value = ProvenanceValue::float(as_float);
                    }
                    resets.entry(nl.clone()).or_default().push(WriteEvent {
                        seq: 0,
                        stage_id: stage_id.to_owned(),
                        model_number: None,
                        kind: WriteKind::MesaDefault,
                        namelist: nl.clone(),
                        key: key.clone(),
                        subscript: sub.clone(),
                        old_value: None,
                        value: def.value,
                        source: SourceLocation::new(
                            def.file,
                            Some(def.line),
                            nl.as_str(),
                        ),
                        reason: Some(String::from(defaults_reset_ref(nl))),
                        actor: Some(String::from(STAGE_RESET_ACTOR)),
                        site_id: None,
                        rolled_back: false,
                    });
                }
                // Written only while running, and no `.defaults` entry:
                // engine state outside the namelists, not reset by a reader.
                Err(_) if !seen.from_settings => {}
                Err(msg) => self.errors.push(provenance_error(
                    &format!("CFG-ERR-PROV-001:{qkey}"),
                    stage_id,
                    format!(
                        "cannot record the stage-boundary reset of {qkey}: \
                         {msg}"
                    ),
                )),
            }
        }
        for (label, log) in &mut logs {
            if let Some(nl) = log_namelist(label, log) {
                if let Some(evs) = resets.remove(&nl) {
                    log.prepend_events(&evs);
                }
            }
        }
        for (nl, evs) in resets {
            let mut log = ControlWriteLog::new(stage_id);
            log.prepend_events(&evs);
            logs.push((format!("{stage_id}:{nl}:reset"), log));
        }
        // After this stage every control holds its default except those the
        // stage itself wrote, so only those can need a reset next stage.
        self.seen.clear();
        for ev in logs.iter().flat_map(|(_, log)| log.active_events()) {
            if !ev.key.starts_with("__")
                && ev.actor.as_deref() != Some(STAGE_RESET_ACTOR)
            {
                let entry =
                    self.seen.entry(ev.qualified_key()).or_insert_with(|| {
                        SeenControl {
                            namelist: ev.namelist.clone(),
                            key: ev.key.clone(),
                            subscript: ev.subscript.clone(),
                            from_settings: false,
                            last_is_float: false,
                        }
                    });
                entry.from_settings |= is_static_load(ev);
                entry.last_is_float =
                    matches!(ev.value, ProvenanceValue::Float { .. });
            }
        }
        self.logs.extend(logs);
    }

    /// Adds the inlist load events of `inlist` (read in `case_dir`) to
    /// `logs`, one stage's collected star logs. A read failure is reported as
    /// a run-record error and leaves `logs` unchanged.
    ///
    /// Only logs whose label starts with `label_prefix` receive events, so
    /// the logs of one binary component can be targeted.
    pub fn add_inlist_load_events(
        &mut self,
        stage_id: &str,
        case_dir: &Path,
        inlist: &str,
        namelists: &[&str],
        label_prefix: &str,
        logs: &mut [(String, ControlWriteLog)],
    ) {
        if let Some(load) =
            self.read_inlist(stage_id, case_dir, inlist, namelists)
        {
            for (label, log) in logs.iter_mut() {
                if !label.starts_with(label_prefix) {
                    continue;
                }
                let Some(nl) = log_namelist(label, log) else {
                    continue;
                };
                if let Some((_, load_log)) = load.iter().find(|(n, _)| *n == nl)
                {
                    log.prepend_events(load_log.events());
                }
            }
        }
    }

    /// Prepends the load events of every namelist in `namelists`, in that
    /// order, onto the single log `log` (the binary log, which the
    /// `spyres-config/1` runner gives both `&binary_job` and
    /// `&binary_controls` events).
    pub fn add_inlist_load_events_onto(
        &mut self,
        stage_id: &str,
        case_dir: &Path,
        inlist: &str,
        namelists: &[&str],
        log: &mut ControlWriteLog,
    ) {
        if let Some(load) =
            self.read_inlist(stage_id, case_dir, inlist, namelists)
        {
            let events: Vec<WriteEvent> = load
                .iter()
                .flat_map(|(_, l)| l.events().iter().cloned())
                .collect();
            log.prepend_events(&events);
        }
    }

    fn read_inlist(
        &mut self,
        stage_id: &str,
        case_dir: &Path,
        inlist: &str,
        namelists: &[&str],
    ) -> Option<Vec<(String, ControlWriteLog)>> {
        match inlist_load_logs(
            case_dir,
            inlist,
            stage_id,
            namelists,
            Some(&mut self.defaults),
        ) {
            Ok(load) => Some(load),
            Err(msg) => {
                self.record_error(
                    "CFG-ERR-PROV-002",
                    stage_id,
                    format!(
                        "cannot record the load events of '{inlist}': {msg}"
                    ),
                );
                None
            }
        }
    }

    /// Records a provenance collection error in the run record's `errors`.
    pub fn record_error(&mut self, id: &str, stage: &str, message: String) {
        self.errors.push(provenance_error(id, stage, message));
    }

    /// Appends the logs of a star stage run directly from `inlist`, with the
    /// inlist's load events ahead of the model's own events.
    pub fn push_direct_star_stage(
        &mut self,
        stage_id: &str,
        case_dir: &Path,
        inlist: &str,
        model: &StarModel,
    ) {
        self.push_direct_star_logs(
            stage_id,
            case_dir,
            inlist,
            collect_star_model_logs(stage_id, model),
        );
    }

    /// [`Self::push_direct_star_stage`] on already collected star logs
    /// (`<stage>:controls`, `:job`, `:eos`, `:kap`).
    pub fn push_direct_star_logs(
        &mut self,
        stage_id: &str,
        case_dir: &Path,
        inlist: &str,
        mut logs: Vec<(String, ControlWriteLog)>,
    ) {
        self.add_inlist_load_events(
            stage_id,
            case_dir,
            inlist,
            &STAR_NAMELISTS,
            "",
            &mut logs,
        );
        self.push_stage(stage_id, logs);
    }

    fn finish(mut self, mut record: RunRecord) -> RunRecord {
        record.errors.append(&mut self.errors);
        record
    }

    /// The run record of a direct (`rn` work directory) run
    /// ([`build_suite_run_record`]) with any collection errors.
    #[must_use]
    pub fn finish_suite(self, suite: &str, case_name: &str) -> RunRecord {
        let record = build_suite_run_record(suite, case_name, &self.logs);
        self.finish(record)
    }

    /// The run record of a `spyres-config/1` run
    /// ([`build_config_run_record`]) with any collection errors.
    #[must_use]
    pub fn finish_config(
        self,
        suite: &str,
        config_path: &Path,
        config_sha256: &str,
    ) -> RunRecord {
        let record = build_config_run_record(
            suite,
            config_path,
            config_sha256,
            &self.logs,
        );
        self.finish(record)
    }
}
