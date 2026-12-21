// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic `spyres-run-record/1` model and JSON serializer (`#1815`).
//!
//! Produces run-record payloads matching `src/spyres/migrate/policy.py` and
//! `docs/design/settings-contract.md` Section 6 without adding external JSON
//! crate dependencies.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::provenance::{
    ControlWriteLog, InternalWriteNote, ProvenanceValue, SourceLocation,
    WriteEvent, WriteKind,
};

/// Canonical schema identifier for serialized SPYRES run records.
pub const RUN_RECORD_SCHEMA: &str = "spyres-run-record/1";

/// SPYRES release identifier embedded in `spyres-run-record/1`.
pub const SPYRES_VERSION: &str = "0.2.0";

/// Upstream MESA baseline identifier embedded in `spyres-run-record/1`.
pub const MESA_RELEASE: &str = "26.4.1";

/// Policy metadata block in `spyres-run-record/1`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecordPolicy {
    /// Active policy mode (`"warn"` or `"strict"`).
    pub mode: String,
    /// Whether unacknowledged `warn` entries block execution.
    pub strict_config: bool,
    /// Whether unacknowledged `note` entries block execution.
    pub strict_notes: bool,
    /// Sorted list of acknowledged warning identifiers.
    pub acknowledged_ids: Vec<String>,
    /// Optional path label for the active policy configuration file.
    pub config_path: Option<String>,
}

impl Default for RunRecordPolicy {
    fn default() -> Self {
        Self {
            mode: String::from("warn"),
            strict_config: false,
            strict_notes: false,
            acknowledged_ids: Vec::new(),
            config_path: None,
        }
    }
}

/// Input entry recorded under `inputs` in `spyres-run-record/1`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecordInput {
    /// Stage identifier (for example, `"stage_1"`).
    pub stage: String,
    /// Input classification (for example, `"case"` or `"inlist"`).
    pub kind: String,
    /// Input directory or file label.
    pub path: String,
    /// Optional SHA-256 hex digest of the input content.
    pub sha256: Option<String>,
    /// Optional included files referenced from this input.
    pub includes: Vec<String>,
}

/// Structured runtime warning or note entry matching `policy.py`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecordFinding {
    /// Stable identifier (`CFG-RTW-00N:<subject>`).
    pub id: String,
    /// Rule code (`CFG-RTW-001`, `CFG-RTW-002`, or `CFG-RTW-003`).
    pub rule: String,
    /// Contract warning class (`"runtime_write"`).
    pub warning_class: String,
    /// Severity tier (`"warn"` or `"note"`).
    pub severity: String,
    /// Stage identifier where the write occurred.
    pub stage: String,
    /// Normalized subject scoped to the control key or write site.
    pub subject: String,
    /// Human-readable diagnostic summary.
    pub message: String,
    /// Originating source locations.
    pub sources: Vec<SourceLocation>,
    /// Machine-readable diagnostic metadata fields.
    pub details: BTreeMap<String, JsonValue>,
    /// Whether this entry was explicitly acknowledged.
    pub acknowledged: bool,
}

/// Single chronological history entry inside `provenance[key].history`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecordHistoryEvent {
    /// Monotonic 1-based sequence number across the merged run record.
    pub seq: u64,
    /// Stage identifier owning this write event.
    pub stage_id: String,
    /// Canonical `WriteKind` string (`StarJobAction`, `ExtrasHook`, etc.).
    pub kind: String,
    /// Serialized effective scalar value (or `null` for non-finite floats).
    pub value: JsonValue,
    /// Exact IEEE-754 bit pattern when `value` came from a float.
    pub value_bits: Option<u64>,
    /// Raw source token representation when available.
    pub raw_token: String,
    /// Source file or caller tag.
    pub file: String,
    /// Optional 1-based line number within `file`.
    pub line: Option<usize>,
    /// Lowercase namelist owning this control.
    pub namelist: String,
    /// Optional model number when the mutation fired.
    pub model_number: Option<i64>,
    /// Optional canonical 1-based subscript.
    pub subscript: Option<String>,
    /// Optional include chain traversed to reach `file`.
    pub include_chain: Vec<String>,
    /// Optional justification or upstream reference.
    pub reason: Option<String>,
    /// Optional actor label.
    pub actor: Option<String>,
    /// Optional catalogued `internal_writes.toml` site identifier.
    pub site_id: Option<String>,
}

/// Per-control provenance entry inside `run_record.provenance`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecordProvenanceEntry {
    /// Most recent effective value written during the run.
    pub effective_value: JsonValue,
    /// Chronological active writes for this control key.
    pub history: Vec<RunRecordHistoryEvent>,
}

/// Minimal lossless JSON value tree with exact string/number/bool/null forms.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean.
    Bool(bool),
    /// Signed 64-bit integer.
    Int(i64),
    /// Unsigned 64-bit integer (used for exact IEEE-754 bit patterns).
    Uint(u64),
    /// Finite IEEE-754 `f64` stored by bit pattern for `Eq` fidelity.
    FloatBits(u64),
    /// JSON string.
    String(String),
    /// Ordered JSON array.
    Array(Vec<JsonValue>),
    /// Sorted-key JSON object.
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    /// Convert a [`ProvenanceValue`] into a JSON-safe scalar value.
    ///
    /// Non-finite floats serialize as `null`; callers record exact bit
    /// patterns separately in `*_bits` fields so NaN payloads and infinities
    /// never corrupt JSON output.
    #[must_use]
    pub fn from_provenance(value: &ProvenanceValue) -> Self {
        match value {
            ProvenanceValue::Bool(v) => Self::Bool(*v),
            ProvenanceValue::Int(v) => Self::Int(*v),
            ProvenanceValue::Float { value: v, bits, .. } => {
                if v.is_finite() {
                    Self::FloatBits(*bits)
                } else {
                    Self::Null
                }
            }
            ProvenanceValue::String(s) => Self::String(s.clone()),
        }
    }

    /// Format a [`ProvenanceValue`] as its raw token string.
    #[must_use]
    pub fn raw_token(value: &ProvenanceValue) -> String {
        match value {
            ProvenanceValue::Bool(v) => {
                String::from(if *v { "true" } else { "false" })
            }
            ProvenanceValue::Int(v) => v.to_string(),
            ProvenanceValue::Float {
                value: v,
                bits,
                raw,
            } => raw.clone().unwrap_or_else(|| {
                if v.is_finite() {
                    format!("{v}")
                } else {
                    format!("0x{bits:016x}")
                }
            }),
            ProvenanceValue::String(s) => s.clone(),
        }
    }
}

/// Full `spyres-run-record/1` payload matching `policy.py`'s 15 top-level
/// keys.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RunRecord {
    /// Schema identifier (`"spyres-run-record/1"`).
    pub schema: String,
    /// SPYRES release identifier.
    pub spyres_version: String,
    /// Upstream MESA baseline identifier.
    pub mesa_release: String,
    /// Whether strict numerics mode was active.
    pub strict_numerics: bool,
    /// Deterministic SHA-256 hex digest over canonical provenance inputs.
    pub config_digest_sha256: String,
    /// Policy mode and acknowledgement summary.
    pub policy: RunRecordPolicy,
    /// Input descriptors recorded for the run.
    pub inputs: Vec<RunRecordInput>,
    /// All triggered findings prior to acknowledgement filtering.
    pub triggered_warnings: Vec<RunRecordFinding>,
    /// Unacknowledged findings emitted for the run.
    pub warnings_emitted: Vec<RunRecordFinding>,
    /// Acknowledged findings retained for full disclosure.
    pub warnings_acknowledged: Vec<RunRecordFinding>,
    /// Acknowledgement patterns matching zero findings.
    pub stale_acknowledgements: Vec<String>,
    /// Runtime `CFG-RTW-001` and `CFG-RTW-002` override entries.
    pub runtime_overrides: Vec<RunRecordFinding>,
    /// Deduplicated `CFG-RTW-003` MESA-internal write notes.
    pub internal_write_notes: Vec<RunRecordFinding>,
    /// Fatal resolution or runtime errors recorded alongside the run.
    pub errors: Vec<JsonValue>,
    /// Per-control chronological write histories keyed by qualified name.
    pub provenance: BTreeMap<String, RunRecordProvenanceEntry>,
}

fn format_bits_hex(bits: u64) -> String {
    format!("0x{bits:016x}")
}

fn insert_opt_prov(
    details: &mut BTreeMap<String, JsonValue>,
    val_key: &str,
    bits_key: &str,
    value: Option<&ProvenanceValue>,
) {
    match value {
        Some(v) => {
            details
                .insert(String::from(val_key), JsonValue::from_provenance(v));
            if let Some(bits) = v.float_bits() {
                details.insert(
                    String::from(bits_key),
                    JsonValue::String(format_bits_hex(bits)),
                );
            }
        }
        None => {
            details.insert(String::from(val_key), JsonValue::Null);
        }
    }
}

fn finding_from_override(
    stage_label: &str,
    ev: &WriteEvent,
) -> RunRecordFinding {
    let qkey = ev.qualified_key();
    let (rule, message) = match ev.kind {
        WriteKind::StarJobAction => (
            "CFG-RTW-001",
            format!(
                "job action mutated '{qkey}' at model {}",
                ev.model_number
                    .map_or_else(|| String::from("load"), |m| m.to_string(),)
            ),
        ),
        WriteKind::ExtrasHook => (
            "CFG-RTW-002",
            format!(
                "extras hook '{}' updated '{qkey}' at model {}",
                ev.actor.as_deref().unwrap_or("extras"),
                ev.model_number
                    .map_or_else(|| String::from("load"), |m| m.to_string(),)
            ),
        ),
        _ => (
            "CFG-RTW-002",
            format!(
                "explicit override '{}' updated '{qkey}' at model {}",
                ev.actor.as_deref().unwrap_or("override"),
                ev.model_number
                    .map_or_else(|| String::from("load"), |m| m.to_string(),)
            ),
        ),
    };
    let mut details = BTreeMap::new();
    details.insert(
        String::from("kind"),
        JsonValue::String(String::from(ev.kind.as_str())),
    );
    details.insert(
        String::from("actor"),
        ev.actor
            .as_deref()
            .map_or(JsonValue::Null, |a| JsonValue::String(a.to_owned())),
    );
    details.insert(
        String::from("reason"),
        ev.reason
            .as_deref()
            .map_or(JsonValue::Null, |r| JsonValue::String(r.to_owned())),
    );
    details.insert(
        String::from("model_number"),
        ev.model_number.map_or(JsonValue::Null, JsonValue::Int),
    );
    details.insert(
        String::from("upstream_ref"),
        JsonValue::String(ev.source.file.clone()),
    );
    insert_opt_prov(
        &mut details,
        "prior_value",
        "prior_bits",
        ev.old_value.as_ref(),
    );
    insert_opt_prov(
        &mut details,
        "effective_value",
        "effective_bits",
        Some(&ev.value),
    );
    RunRecordFinding {
        id: format!("{rule}:{qkey}"),
        rule: String::from(rule),
        warning_class: String::from("runtime_write"),
        severity: String::from("warn"),
        stage: String::from(stage_label),
        subject: qkey,
        message,
        sources: vec![ev.source.clone()],
        details,
        acknowledged: false,
    }
}

fn finding_from_internal_note(
    stage_label: &str,
    note: &InternalWriteNote,
) -> RunRecordFinding {
    let mut details = BTreeMap::new();
    details.insert(
        String::from("site_id"),
        JsonValue::String(note.site_id.clone()),
    );
    details.insert(
        String::from("mesa_ref"),
        JsonValue::String(note.mesa_ref.clone()),
    );
    details.insert(
        String::from("upstream_ref"),
        JsonValue::String(note.mesa_ref.clone()),
    );
    details.insert(String::from("key"), JsonValue::String(note.key.clone()));
    details.insert(
        String::from("first_model"),
        note.first_model.map_or(JsonValue::Null, JsonValue::Int),
    );
    details.insert(
        String::from("last_model"),
        note.last_model.map_or(JsonValue::Null, JsonValue::Int),
    );
    details.insert(String::from("count"), JsonValue::Uint(note.count));
    details.insert(
        String::from("model_number"),
        note.last_model.map_or(JsonValue::Null, JsonValue::Int),
    );
    insert_opt_prov(
        &mut details,
        "prior_value",
        "prior_bits",
        note.last_old_value.as_ref(),
    );
    insert_opt_prov(
        &mut details,
        "effective_value",
        "effective_bits",
        Some(&note.last_new_value),
    );
    insert_opt_prov(
        &mut details,
        "last_old_value",
        "last_old_bits",
        note.last_old_value.as_ref(),
    );
    insert_opt_prov(
        &mut details,
        "last_new_value",
        "last_new_bits",
        Some(&note.last_new_value),
    );
    let subject = format!("{}@{}", note.key, note.site_id);
    RunRecordFinding {
        id: note.id.clone(),
        rule: String::from("CFG-RTW-003"),
        warning_class: String::from("runtime_write"),
        severity: String::from("note"),
        stage: String::from(stage_label),
        subject,
        message: format!(
            "MESA internal write site '{}' updated '{}' ({}x)",
            note.site_id, note.key, note.count
        ),
        sources: vec![SourceLocation::new(
            note.mesa_ref.clone(),
            None,
            note.key.split('.').next().unwrap_or("controls"),
        )],
        details,
        acknowledged: false,
    }
}

/// Build a `spyres-run-record/1` payload from labeled [`ControlWriteLog`]s.
///
/// Rolled-back retry events are omitted from `triggered_warnings`,
/// `runtime_overrides`, `internal_write_notes`, and `provenance` so the run
/// record reflects accepted trajectory provenance.
#[must_use]
pub fn build_run_record_from_logs(
    config_digest_sha256: impl Into<String>,
    inputs: Vec<RunRecordInput>,
    labeled_logs: &[(&str, &ControlWriteLog)],
) -> RunRecord {
    let mut triggered_warnings = Vec::new();
    let mut runtime_overrides = Vec::new();
    let mut internal_write_notes = Vec::new();
    let mut provenance: BTreeMap<String, RunRecordProvenanceEntry> =
        BTreeMap::new();
    let mut merged_seq = 1_u64;

    for (label, log) in labeled_logs {
        let stage_label = if log.stage_id().is_empty() {
            *label
        } else {
            log.stage_id()
        };
        for ev in log.active_events() {
            let qkey = ev.qualified_key();
            let hist_ev = RunRecordHistoryEvent {
                seq: merged_seq,
                stage_id: ev.stage_id.clone(),
                kind: String::from(ev.kind.as_str()),
                value: JsonValue::from_provenance(&ev.value),
                value_bits: ev.value.float_bits(),
                raw_token: JsonValue::raw_token(&ev.value),
                file: ev.source.file.clone(),
                line: ev.source.line,
                namelist: ev.source.namelist.clone(),
                model_number: ev.model_number,
                subscript: ev.subscript.clone(),
                include_chain: ev.source.include_chain.clone(),
                reason: ev.reason.clone(),
                actor: ev.actor.clone(),
                site_id: ev.site_id.clone(),
            };
            merged_seq += 1;
            let eff_val = hist_ev.value.clone();
            provenance
                .entry(qkey)
                .and_modify(|entry| {
                    entry.effective_value = eff_val.clone();
                    entry.history.push(hist_ev.clone());
                })
                .or_insert_with(|| RunRecordProvenanceEntry {
                    effective_value: eff_val,
                    history: vec![hist_ev],
                });

            if matches!(
                ev.kind,
                WriteKind::StarJobAction
                    | WriteKind::ExplicitOverride
                    | WriteKind::ExtrasHook
            ) {
                let f = finding_from_override(stage_label, ev);
                triggered_warnings.push(f.clone());
                runtime_overrides.push(f);
            }
        }
        for note in log.internal_write_notes() {
            let f = finding_from_internal_note(stage_label, &note);
            triggered_warnings.push(f.clone());
            internal_write_notes.push(f);
        }
    }

    let warnings_emitted = triggered_warnings.clone();
    RunRecord {
        schema: String::from(RUN_RECORD_SCHEMA),
        spyres_version: String::from(SPYRES_VERSION),
        mesa_release: String::from(MESA_RELEASE),
        strict_numerics: true,
        config_digest_sha256: config_digest_sha256.into(),
        policy: RunRecordPolicy::default(),
        inputs,
        triggered_warnings,
        warnings_emitted,
        warnings_acknowledged: Vec::new(),
        stale_acknowledgements: Vec::new(),
        runtime_overrides,
        internal_write_notes,
        errors: Vec::new(),
        provenance,
    }
}

fn source_to_json(src: &SourceLocation) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(String::from("file"), JsonValue::String(src.file.clone()));
    obj.insert(
        String::from("line"),
        src.line
            .and_then(|n| i64::try_from(n).ok())
            .map_or(JsonValue::Null, JsonValue::Int),
    );
    obj.insert(
        String::from("namelist"),
        JsonValue::String(src.namelist.clone()),
    );
    if !src.include_chain.is_empty() {
        obj.insert(
            String::from("include_chain"),
            JsonValue::Array(
                src.include_chain
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        );
    }
    JsonValue::Object(obj)
}

fn finding_to_json(f: &RunRecordFinding) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(
        String::from("acknowledged"),
        JsonValue::Bool(f.acknowledged),
    );
    obj.insert(
        String::from("class"),
        JsonValue::String(f.warning_class.clone()),
    );
    obj.insert(
        String::from("details"),
        JsonValue::Object(f.details.clone()),
    );
    obj.insert(String::from("id"), JsonValue::String(f.id.clone()));
    obj.insert(
        String::from("message"),
        JsonValue::String(f.message.clone()),
    );
    obj.insert(String::from("rule"), JsonValue::String(f.rule.clone()));
    obj.insert(
        String::from("severity"),
        JsonValue::String(f.severity.clone()),
    );
    obj.insert(
        String::from("sources"),
        JsonValue::Array(f.sources.iter().map(source_to_json).collect()),
    );
    obj.insert(String::from("stage"), JsonValue::String(f.stage.clone()));
    obj.insert(
        String::from("subject"),
        JsonValue::String(f.subject.clone()),
    );
    JsonValue::Object(obj)
}

fn history_event_to_json(ev: &RunRecordHistoryEvent) -> JsonValue {
    let mut obj = BTreeMap::new();
    obj.insert(String::from("seq"), JsonValue::Uint(ev.seq));
    obj.insert(
        String::from("stage_id"),
        JsonValue::String(ev.stage_id.clone()),
    );
    obj.insert(String::from("kind"), JsonValue::String(ev.kind.clone()));
    obj.insert(String::from("value"), ev.value.clone());
    if let Some(bits) = ev.value_bits {
        obj.insert(
            String::from("value_bits"),
            JsonValue::String(format_bits_hex(bits)),
        );
    }
    obj.insert(
        String::from("raw_token"),
        JsonValue::String(ev.raw_token.clone()),
    );
    obj.insert(String::from("file"), JsonValue::String(ev.file.clone()));
    obj.insert(
        String::from("line"),
        ev.line
            .and_then(|n| i64::try_from(n).ok())
            .map_or(JsonValue::Null, JsonValue::Int),
    );
    obj.insert(
        String::from("namelist"),
        JsonValue::String(ev.namelist.clone()),
    );
    if let Some(mn) = ev.model_number {
        obj.insert(String::from("model_number"), JsonValue::Int(mn));
    }
    if let Some(sub) = &ev.subscript {
        obj.insert(String::from("subscript"), JsonValue::String(sub.clone()));
    }
    if !ev.include_chain.is_empty() {
        obj.insert(
            String::from("include_chain"),
            JsonValue::Array(
                ev.include_chain
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        );
    }
    if let Some(reason) = &ev.reason {
        obj.insert(String::from("reason"), JsonValue::String(reason.clone()));
    }
    if let Some(actor) = &ev.actor {
        obj.insert(String::from("actor"), JsonValue::String(actor.clone()));
    }
    if let Some(site_id) = &ev.site_id {
        obj.insert(String::from("site_id"), JsonValue::String(site_id.clone()));
    }
    JsonValue::Object(obj)
}

fn policy_to_json(policy: &RunRecordPolicy) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        String::from("acknowledged_ids"),
        JsonValue::Array(
            policy
                .acknowledged_ids
                .iter()
                .map(|s| JsonValue::String(s.clone()))
                .collect(),
        ),
    );
    map.insert(
        String::from("config_path"),
        policy
            .config_path
            .as_deref()
            .map_or(JsonValue::Null, |s| JsonValue::String(s.to_owned())),
    );
    map.insert(String::from("mode"), JsonValue::String(policy.mode.clone()));
    map.insert(
        String::from("strict_config"),
        JsonValue::Bool(policy.strict_config),
    );
    map.insert(
        String::from("strict_notes"),
        JsonValue::Bool(policy.strict_notes),
    );
    JsonValue::Object(map)
}

fn input_to_json(inp: &RunRecordInput) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(String::from("kind"), JsonValue::String(inp.kind.clone()));
    m.insert(String::from("path"), JsonValue::String(inp.path.clone()));
    m.insert(String::from("stage"), JsonValue::String(inp.stage.clone()));
    if let Some(sha) = &inp.sha256 {
        m.insert(String::from("sha256"), JsonValue::String(sha.clone()));
    }
    if !inp.includes.is_empty() {
        m.insert(
            String::from("includes"),
            JsonValue::Array(
                inp.includes
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        );
    }
    JsonValue::Object(m)
}

impl RunRecord {
    /// Convert this record into a deterministic sorted-key [`JsonValue`].
    #[must_use]
    pub fn to_json_value(&self) -> JsonValue {
        let mut prov = BTreeMap::new();
        for (k, entry) in &self.provenance {
            let mut em = BTreeMap::new();
            em.insert(
                String::from("effective_value"),
                entry.effective_value.clone(),
            );
            em.insert(
                String::from("history"),
                JsonValue::Array(
                    entry.history.iter().map(history_event_to_json).collect(),
                ),
            );
            prov.insert(k.clone(), JsonValue::Object(em));
        }

        let mut root = BTreeMap::new();
        root.insert(
            String::from("config_digest_sha256"),
            JsonValue::String(self.config_digest_sha256.clone()),
        );
        root.insert(
            String::from("errors"),
            JsonValue::Array(self.errors.clone()),
        );
        root.insert(
            String::from("inputs"),
            JsonValue::Array(self.inputs.iter().map(input_to_json).collect()),
        );
        root.insert(
            String::from("internal_write_notes"),
            JsonValue::Array(
                self.internal_write_notes
                    .iter()
                    .map(finding_to_json)
                    .collect(),
            ),
        );
        root.insert(
            String::from("mesa_release"),
            JsonValue::String(self.mesa_release.clone()),
        );
        root.insert(String::from("policy"), policy_to_json(&self.policy));
        root.insert(String::from("provenance"), JsonValue::Object(prov));
        root.insert(
            String::from("runtime_overrides"),
            JsonValue::Array(
                self.runtime_overrides.iter().map(finding_to_json).collect(),
            ),
        );
        root.insert(
            String::from("schema"),
            JsonValue::String(self.schema.clone()),
        );
        root.insert(
            String::from("spyres_version"),
            JsonValue::String(self.spyres_version.clone()),
        );
        root.insert(
            String::from("stale_acknowledgements"),
            JsonValue::Array(
                self.stale_acknowledgements
                    .iter()
                    .map(|s| JsonValue::String(s.clone()))
                    .collect(),
            ),
        );
        root.insert(
            String::from("strict_numerics"),
            JsonValue::Bool(self.strict_numerics),
        );
        root.insert(
            String::from("triggered_warnings"),
            JsonValue::Array(
                self.triggered_warnings
                    .iter()
                    .map(finding_to_json)
                    .collect(),
            ),
        );
        root.insert(
            String::from("warnings_acknowledged"),
            JsonValue::Array(
                self.warnings_acknowledged
                    .iter()
                    .map(finding_to_json)
                    .collect(),
            ),
        );
        root.insert(
            String::from("warnings_emitted"),
            JsonValue::Array(
                self.warnings_emitted.iter().map(finding_to_json).collect(),
            ),
        );
        JsonValue::Object(root)
    }

    /// Serialize this run record deterministically as pretty-printed JSON.
    #[must_use]
    pub fn to_json_pretty(&self) -> String {
        let mut out = String::new();
        write_json_pretty(&mut out, &self.to_json_value(), 0);
        out.push('\n');
        out
    }

    /// Serialize the canonical provenance map as deterministic JSON bytes for
    /// digest calculation.
    #[must_use]
    pub fn canonical_provenance_json(&self) -> String {
        let mut prov = BTreeMap::new();
        for (k, entry) in &self.provenance {
            let mut em = BTreeMap::new();
            em.insert(
                String::from("effective_value"),
                entry.effective_value.clone(),
            );
            em.insert(
                String::from("history"),
                JsonValue::Array(
                    entry.history.iter().map(history_event_to_json).collect(),
                ),
            );
            prov.insert(k.clone(), JsonValue::Object(em));
        }
        let mut out = String::new();
        write_json_pretty(&mut out, &JsonValue::Object(prov), 0);
        out
    }
}

fn push_json_escaped(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_json_pretty(out: &mut String, value: &JsonValue, indent: usize) {
    match value {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
        JsonValue::Int(v) => {
            let _ = write!(out, "{v}");
        }
        JsonValue::Uint(v) => {
            let _ = write!(out, "{v}");
        }
        JsonValue::FloatBits(bits) => {
            let v = f64::from_bits(*bits);
            if v.is_finite() {
                let s = format!("{v}");
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    out.push_str(&s);
                } else {
                    out.push_str(&s);
                    out.push_str(".0");
                }
            } else {
                out.push_str("null");
            }
        }
        JsonValue::String(s) => push_json_escaped(out, s),
        JsonValue::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push_str("[\n");
            for (idx, item) in items.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                write_json_pretty(out, item, indent + 2);
                if idx + 1 < items.len() {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push_str("{\n");
            let len = map.len();
            for (idx, (k, v)) in map.iter().enumerate() {
                for _ in 0..(indent + 2) {
                    out.push(' ');
                }
                push_json_escaped(out, k);
                out.push_str(": ");
                write_json_pretty(out, v, indent + 2);
                if idx + 1 < len {
                    out.push(',');
                }
                out.push('\n');
            }
            for _ in 0..indent {
                out.push(' ');
            }
            out.push('}');
        }
    }
}

/// Write a `spyres-run-record/1` JSON payload deterministically to disk.
///
/// # Errors
/// Returns an [`std::io::Error`] if parent directory creation or file writing
/// fails.
pub fn write_run_record_json(
    record: &RunRecord,
    output_path: &Path,
) -> std::io::Result<PathBuf> {
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(output_path, record.to_json_pretty())?;
    Ok(output_path.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::WriteRecord;

    #[test]
    #[allow(clippy::too_many_lines)]
    fn run_record_emits_fifteen_keys_and_classifies_rtw_events() {
        let mut log = ControlWriteLog::new("stage_1");
        log.record_write(WriteRecord {
            kind: WriteKind::StarJobAction,
            namelist: "controls",
            key: "irradiation_flux",
            subscript: None,
            old_value: Some(ProvenanceValue::float(0.0)),
            value: ProvenanceValue::float(1.0e8),
            model_number: Some(0),
            source: SourceLocation::new(
                "spyres:test_star_job",
                None,
                "star_job",
            ),
            reason: Some("set_irradiation"),
            actor: Some("star_job:set_irradiation"),
            site_id: None,
        });
        log.record_write(WriteRecord {
            kind: WriteKind::ExplicitOverride,
            namelist: "controls",
            key: "varcontrol_target",
            subscript: None,
            old_value: Some(ProvenanceValue::float(-0.0)),
            value: ProvenanceValue::float(f64::NAN),
            model_number: Some(12),
            source: SourceLocation::new("test:override", None, "controls"),
            reason: Some("tighten step"),
            actor: Some("caller:test"),
            site_id: None,
        });
        let cp = log.checkpoint();
        log.record_write(WriteRecord {
            kind: WriteKind::ExtrasHook,
            namelist: "controls",
            key: "mesh_delta_coeff",
            subscript: None,
            old_value: Some(ProvenanceValue::float(1.0)),
            value: ProvenanceValue::float(0.5),
            model_number: Some(13),
            source: SourceLocation::new(
                "extras:extras_check_model",
                None,
                "controls",
            ),
            reason: Some("retried attempt"),
            actor: Some("extras:extras_check_model"),
            site_id: None,
        });
        log.rollback_to(cp);
        for mn in [1, 2, 3] {
            log.record_write(WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "controls",
                key: "max_timestep",
                subscript: None,
                old_value: Some(ProvenanceValue::float(1.0e36)),
                value: ProvenanceValue::float(1.0e7),
                model_number: Some(mn),
                source: SourceLocation::new(
                    "spyres:test_evolve_relax_dt",
                    None,
                    "controls",
                ),
                reason: None,
                actor: None,
                site_id: Some("evolve:relax_dt"),
            });
        }

        let rec = build_run_record_from_logs(
            "0".repeat(64),
            vec![RunRecordInput {
                stage: String::from("stage_1"),
                kind: String::from("case"),
                path: String::from("synthetic"),
                sha256: None,
                includes: Vec::new(),
            }],
            &[("stage_1", &log)],
        );
        let JsonValue::Object(root) = rec.to_json_value() else {
            panic!("expected object root");
        };
        assert_eq!(root.len(), 15);
        assert_eq!(rec.schema, RUN_RECORD_SCHEMA);
        assert_eq!(rec.runtime_overrides.len(), 2);
        assert_eq!(rec.internal_write_notes.len(), 1);
        assert_eq!(rec.triggered_warnings.len(), 3);
        assert!(!rec.provenance.contains_key("controls.mesh_delta_coeff"));

        let ov = &rec.runtime_overrides[1];
        assert_eq!(ov.rule, "CFG-RTW-002");
        assert_eq!(
            ov.details.get("prior_bits"),
            Some(&JsonValue::String(String::from("0x8000000000000000")))
        );
        assert_eq!(ov.details.get("effective_value"), Some(&JsonValue::Null));

        let note = &rec.internal_write_notes[0];
        assert_eq!(note.rule, "CFG-RTW-003");
        assert_eq!(note.severity, "note");
        assert_eq!(note.details.get("count"), Some(&JsonValue::Uint(3)));
        assert_eq!(note.details.get("first_model"), Some(&JsonValue::Int(1)));
        assert_eq!(note.details.get("last_model"), Some(&JsonValue::Int(3)));

        let json_text = rec.to_json_pretty();
        assert!(json_text.contains("\"schema\": \"spyres-run-record/1\""));
        assert!(!json_text.contains("NaN"));
        assert!(json_text.ends_with('\n'));
    }

    #[test]
    fn json_escaping_handles_quotes_backslashes_and_controls() {
        let mut log = ControlWriteLog::new("stage_1");
        log.record_write(WriteRecord {
            kind: WriteKind::ExplicitOverride,
            namelist: "controls",
            key: "x_character_ctrl",
            subscript: Some("1"),
            old_value: None,
            value: ProvenanceValue::String(String::from("a\"b\\c\n\t\x01")),
            model_number: Some(0),
            source: SourceLocation::new("test:escape", None, "controls"),
            reason: Some("line1\nline2"),
            actor: Some("caller\"1"),
            site_id: None,
        });
        let rec =
            build_run_record_from_logs("", Vec::new(), &[("stage_1", &log)]);
        let json = rec.to_json_pretty();
        assert!(json.contains("a\\\"b\\\\c\\n\\t\\u0001"));
        assert!(json.contains("line1\\nline2"));
        assert!(json.contains("caller\\\"1"));
    }
}
