// SPDX-License-Identifier: GPL-3.0-or-later
//! Post-load provenance, runtime-write recording, and `FrozenControls<T>`
//! foundation (`docs/design/settings-contract.md`, `#1815`).
//!
//! All resolved control structs are wrapped in [`FrozenControls<T>`], which
//! exposes read-only [`Deref`] access (never [`std::ops::DerefMut`]). Any
//! post-load mutation flows through an explicit audited method that records a
//! [`WriteEvent`] into [`ControlWriteLog`] without altering numerical state.

use std::collections::BTreeMap;
use std::fmt;
use std::ops::Deref;

use crate::types::ControlValue;

/// Origin classification for one static or runtime control write event.
///
/// Mirrors `WriteKind` in `src/spyres/migrate/resolver.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum WriteKind {
    /// Value supplied by an upstream MESA `.defaults` file.
    MesaDefault,
    /// Explicit assignment in an inlist file.
    InlistAssignment,
    /// Value inherited across a multi-stage sequence.
    StageDefault,
    /// Class 5 `CFG-RTW-001` `&star_job` / `&binary_job` action.
    StarJobAction,
    /// Class 5 `CFG-RTW-002` explicit `override_control` call.
    ExplicitOverride,
    /// Class 5 `CFG-RTW-002` user `extras` hook update.
    ExtrasHook,
    /// Class 5 `CFG-RTW-003` MESA-internal runtime control write.
    MesaInternalWrite,
}

impl WriteKind {
    /// Return the canonical `PascalCase` contract name for this write kind.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MesaDefault => "MesaDefault",
            Self::InlistAssignment => "InlistAssignment",
            Self::StageDefault => "StageDefault",
            Self::StarJobAction => "StarJobAction",
            Self::ExplicitOverride => "ExplicitOverride",
            Self::ExtrasHook => "ExtrasHook",
            Self::MesaInternalWrite => "MesaInternalWrite",
        }
    }
}

impl fmt::Display for WriteKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Bit-exact scalar control value recorded in runtime provenance logs.
///
/// Floating-point entries carry IEEE-754 bit patterns so `-0.0`, `+0.0`,
/// subnormals, and NaN payloads round-trip without decimal drift.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ProvenanceValue {
    /// Boolean control value.
    Bool(bool),
    /// 64-bit signed integer control value.
    Int(i64),
    /// IEEE-754 `f64` value with exact bit pattern and optional raw token.
    Float {
        /// Numeric floating-point value.
        value: f64,
        /// Exact `f64::to_bits` representation.
        bits: u64,
        /// Optional raw literal token from source text.
        raw: Option<String>,
    },
    /// String control value.
    String(String),
}

impl ProvenanceValue {
    /// Construct a [`ProvenanceValue::Float`] capturing exact IEEE-754 bits.
    #[must_use]
    pub const fn float(value: f64) -> Self {
        Self::Float {
            value,
            bits: value.to_bits(),
            raw: None,
        }
    }

    /// Construct a [`ProvenanceValue::Float`] capturing bits and raw text.
    #[must_use]
    pub fn float_with_raw(value: f64, raw: impl Into<String>) -> Self {
        Self::Float {
            value,
            bits: value.to_bits(),
            raw: Some(raw.into()),
        }
    }

    /// Return the canonical short type name for diagnostics.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Bool(_) => "bool",
            Self::Int(_) => "int",
            Self::Float { .. } => "float",
            Self::String(_) => "string",
        }
    }

    /// Return the IEEE-754 bit pattern when this value is a float.
    #[must_use]
    pub const fn float_bits(&self) -> Option<u64> {
        match self {
            Self::Float { bits, .. } => Some(*bits),
            _ => None,
        }
    }

    /// Return the raw literal token when preserved on a float value.
    #[must_use]
    pub fn raw_token(&self) -> Option<&str> {
        match self {
            Self::Float { raw, .. } => raw.as_deref(),
            _ => None,
        }
    }
}

impl PartialEq for ProvenanceValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float { bits: a, .. }, Self::Float { bits: b, .. }) => {
                a == b
            }
            (Self::String(a), Self::String(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ProvenanceValue {}

impl From<bool> for ProvenanceValue {
    fn from(value: bool) -> Self {
        Self::Bool(value)
    }
}

impl From<i64> for ProvenanceValue {
    fn from(value: i64) -> Self {
        Self::Int(value)
    }
}

impl From<f64> for ProvenanceValue {
    fn from(value: f64) -> Self {
        Self::float(value)
    }
}

impl From<String> for ProvenanceValue {
    fn from(value: String) -> Self {
        Self::String(value)
    }
}

impl From<&str> for ProvenanceValue {
    fn from(value: &str) -> Self {
        Self::String(value.to_owned())
    }
}

impl From<&ControlValue> for ProvenanceValue {
    fn from(value: &ControlValue) -> Self {
        match value {
            ControlValue::Logical(v) => Self::Bool(*v),
            ControlValue::Integer(v) => Self::Int(*v),
            ControlValue::Float(v) => Self::float(*v),
            ControlValue::String(v) => Self::String(v.clone()),
        }
    }
}

/// Exact origin metadata attached to a provenance write event.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SourceLocation {
    /// Work-directory or repo-relative source path (or caller tag).
    pub file: String,
    /// Optional 1-based line number within `file`.
    pub line: Option<usize>,
    /// Lowercase namelist name (for example, `"controls"` or `"star_job"`).
    pub namelist: String,
    /// Optional include chain traversed to reach `file`.
    pub include_chain: Vec<String>,
}

impl SourceLocation {
    /// Construct a source location with an empty include chain.
    #[must_use]
    pub fn new(
        file: impl Into<String>,
        line: Option<usize>,
        namelist: impl Into<String>,
    ) -> Self {
        Self {
            file: file.into(),
            line,
            namelist: namelist.into(),
            include_chain: Vec::new(),
        }
    }
}

/// Single chronological control mutation record.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct WriteEvent {
    /// Monotonic 1-based sequence number across the log lifecycle.
    pub seq: u64,
    /// Stage identifier (for example, `"stage_1"`).
    pub stage_id: String,
    /// Simulation model number at write time, or `None` during static load.
    pub model_number: Option<i64>,
    /// Classification of the write source.
    pub kind: WriteKind,
    /// Lowercase namelist owning `key`.
    pub namelist: String,
    /// Lowercase control key name.
    pub key: String,
    /// Optional canonical 1-based array subscript (for example, `"1"`).
    pub subscript: Option<String>,
    /// Prior value before the write when available.
    pub old_value: Option<ProvenanceValue>,
    /// New effective value written.
    pub value: ProvenanceValue,
    /// Source file/line or caller metadata.
    pub source: SourceLocation,
    /// Required non-empty justification for `ExplicitOverride`, or upstream ref.
    pub reason: Option<String>,
    /// Actor tag (for example, `"star_job:set_initial_irradiation"`).
    pub actor: Option<String>,
    /// Catalogued `internal_writes.toml` site identifier for `CFG-RTW-003`.
    pub site_id: Option<String>,
    /// True when the write occurred inside a solver attempt rolled back later.
    pub rolled_back: bool,
}

impl WriteEvent {
    /// Return the canonical `namelist.key` identifier (with optional subscript).
    #[must_use]
    pub fn qualified_key(&self) -> String {
        match &self.subscript {
            Some(sub) => format!("{}.{}({sub})", self.namelist, self.key),
            None => format!("{}.{}", self.namelist, self.key),
        }
    }
}

/// Deduplicated Class 5 `CFG-RTW-003` summary for one `(site_id, key)` pair.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InternalWriteNote {
    /// Stable diagnostic identifier (`CFG-RTW-003:<key>@<site_id>`).
    pub id: String,
    /// Catalogued internal write site identifier.
    pub site_id: String,
    /// Upstream MESA source reference (`file:line`).
    pub mesa_ref: String,
    /// Canonical `namelist.key` (with optional subscript).
    pub key: String,
    /// First model number observed for this write site.
    pub first_model: Option<i64>,
    /// Most recent model number observed for this write site.
    pub last_model: Option<i64>,
    /// Number of active (non-rolled-back) firings.
    pub count: u64,
    /// Previous value captured on the most recent firing.
    pub last_old_value: Option<ProvenanceValue>,
    /// New value written on the most recent firing.
    pub last_new_value: ProvenanceValue,
}

/// Fail-closed error returned by audited `override_control` mutations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OverrideError {
    /// Explicit override omitted a non-blank `reason`.
    EmptyReason,
    /// Explicit override omitted a non-blank `actor`.
    EmptyActor,
    /// Requested `(namelist, key)` is unknown or not overridable.
    UnknownControl {
        /// Namelist name supplied by caller.
        namelist: String,
        /// Control key supplied by caller.
        key: String,
    },
    /// Supplied array subscript is malformed or out of bounds.
    InvalidSubscript {
        /// Namelist name supplied by caller.
        namelist: String,
        /// Control key supplied by caller.
        key: String,
        /// Rejected subscript string.
        subscript: String,
    },
    /// Supplied value type does not match the target control field.
    TypeMismatch {
        /// Namelist name supplied by caller.
        namelist: String,
        /// Control key supplied by caller.
        key: String,
        /// Expected control type name.
        expected: &'static str,
        /// Received control type name.
        got: &'static str,
    },
    /// Additional domain validation failed before mutating controls.
    ValidationFailed {
        /// Human-readable error message.
        message: String,
    },
}

impl fmt::Display for OverrideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyReason => {
                f.write_str("override_control requires a non-empty reason")
            }
            Self::EmptyActor => {
                f.write_str("override_control requires a non-empty actor")
            }
            Self::UnknownControl { namelist, key } => {
                write!(f, "unknown control '{namelist}.{key}'")
            }
            Self::InvalidSubscript {
                namelist,
                key,
                subscript,
            } => write!(
                f,
                "invalid subscript '({subscript})' for control \
                 '{namelist}.{key}'"
            ),
            Self::TypeMismatch {
                namelist,
                key,
                expected,
                got,
            } => write!(
                f,
                "type mismatch for control '{namelist}.{key}': expected \
                 {expected}, got {got}"
            ),
            Self::ValidationFailed { message } => f.write_str(message),
        }
    }
}

impl std::error::Error for OverrideError {}

/// Opaque cursor returned by [`ControlWriteLog::checkpoint`] for retry scoping.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogCheckpoint(usize);

/// Append-only provenance log recording every post-load control mutation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ControlWriteLog {
    stage_id: String,
    next_seq: u64,
    events: Vec<WriteEvent>,
}

/// Request metadata for recording a single control write event.
#[derive(Clone, Debug)]
pub struct WriteRecord<'a> {
    /// Origin classification for this write.
    pub kind: WriteKind,
    /// Lowercase namelist name.
    pub namelist: &'a str,
    /// Lowercase control key name.
    pub key: &'a str,
    /// Optional 1-based canonical array subscript.
    pub subscript: Option<&'a str>,
    /// Optional previous value captured before mutation.
    pub old_value: Option<ProvenanceValue>,
    /// New effective value written.
    pub value: ProvenanceValue,
    /// Model number when the mutation fired.
    pub model_number: Option<i64>,
    /// Origin file/line or caller tag.
    pub source: SourceLocation,
    /// Optional justification or upstream reference.
    pub reason: Option<&'a str>,
    /// Optional actor tag.
    pub actor: Option<&'a str>,
    /// Optional catalogued `internal_writes.toml` site ID.
    pub site_id: Option<&'a str>,
}

impl ControlWriteLog {
    /// Create an empty write log scoped to `stage_id`.
    #[must_use]
    pub fn new(stage_id: impl Into<String>) -> Self {
        Self {
            stage_id: stage_id.into(),
            next_seq: 1,
            events: Vec::new(),
        }
    }

    /// Return the active stage identifier.
    #[must_use]
    pub fn stage_id(&self) -> &str {
        &self.stage_id
    }

    /// Update the active stage identifier for subsequent events.
    pub fn set_stage_id(&mut self, stage_id: impl Into<String>) {
        self.stage_id = stage_id.into();
    }

    /// Return all recorded events, including rolled-back attempt events.
    #[must_use]
    pub fn events(&self) -> &[WriteEvent] {
        &self.events
    }

    /// Iterate over active (non-rolled-back) events in sequence order.
    pub fn active_events(&self) -> impl Iterator<Item = &WriteEvent> {
        self.events.iter().filter(|ev| !ev.rolled_back)
    }

    /// Return active user/job runtime override events (`CFG-RTW-001/002`).
    #[must_use]
    pub fn runtime_overrides(&self) -> Vec<&WriteEvent> {
        self.active_events()
            .filter(|ev| {
                matches!(
                    ev.kind,
                    WriteKind::StarJobAction
                        | WriteKind::ExplicitOverride
                        | WriteKind::ExtrasHook
                )
            })
            .collect()
    }

    /// Build deduplicated `CFG-RTW-003` summaries ordered by `(site_id, key)`.
    #[must_use]
    pub fn internal_write_notes(&self) -> Vec<InternalWriteNote> {
        let mut grouped: BTreeMap<(String, String), InternalWriteNote> =
            BTreeMap::new();
        for ev in self.active_events() {
            if ev.kind != WriteKind::MesaInternalWrite {
                continue;
            }
            let site_id = ev
                .site_id
                .clone()
                .unwrap_or_else(|| format!("unclassified:{}", ev.key));
            let key = ev.qualified_key();
            let group_key = (site_id.clone(), key.clone());
            grouped
                .entry(group_key)
                .and_modify(|note| {
                    note.count += 1;
                    note.last_model = ev.model_number;
                    note.last_old_value.clone_from(&ev.old_value);
                    note.last_new_value = ev.value.clone();
                })
                .or_insert_with(|| InternalWriteNote {
                    id: format!("CFG-RTW-003:{key}@{site_id}"),
                    site_id,
                    mesa_ref: ev.source.file.clone(),
                    key,
                    first_model: ev.model_number,
                    last_model: ev.model_number,
                    count: 1,
                    last_old_value: ev.old_value.clone(),
                    last_new_value: ev.value.clone(),
                });
        }
        grouped.into_values().collect()
    }

    /// Capture a cursor for rollback marking across retried solver attempts.
    #[must_use]
    pub fn checkpoint(&self) -> LogCheckpoint {
        LogCheckpoint(self.events.len())
    }

    /// Mark events recorded at or after `checkpoint` as rolled back.
    pub fn rollback_to(&mut self, checkpoint: LogCheckpoint) {
        let start = checkpoint.0.min(self.events.len());
        for ev in &mut self.events[start..] {
            ev.rolled_back = true;
        }
    }

    /// Prepend `prefix` events ahead of existing events and renumber `seq`
    /// monotonically `1..=N` while preserving all event fields and flags.
    pub fn prepend_events(&mut self, prefix: &[WriteEvent]) {
        if prefix.is_empty() {
            return;
        }
        let mut combined = Vec::with_capacity(prefix.len() + self.events.len());
        combined.extend(prefix.iter().cloned());
        combined.append(&mut self.events);
        for (idx, ev) in combined.iter_mut().enumerate() {
            ev.seq = u64::try_from(idx + 1).unwrap_or(u64::MAX);
        }
        self.next_seq = u64::try_from(combined.len() + 1).unwrap_or(u64::MAX);
        self.events = combined;
    }

    /// Validate that explicit override metadata is non-empty before mutation.
    ///
    /// # Errors
    /// Returns [`OverrideError::EmptyActor`] or [`OverrideError::EmptyReason`]
    /// if either string is blank after trimming ASCII whitespace.
    pub fn validate_override_metadata(
        actor: &str,
        reason: &str,
    ) -> Result<(), OverrideError> {
        if actor.trim().is_empty() {
            return Err(OverrideError::EmptyActor);
        }
        if reason.trim().is_empty() {
            return Err(OverrideError::EmptyReason);
        }
        Ok(())
    }

    /// Append a write event and return a shared reference to the stored entry.
    pub fn record_write(&mut self, rec: WriteRecord<'_>) -> &WriteEvent {
        let seq = self.next_seq;
        self.next_seq += 1;
        let event = WriteEvent {
            seq,
            stage_id: self.stage_id.clone(),
            model_number: rec.model_number,
            kind: rec.kind,
            namelist: rec.namelist.to_ascii_lowercase(),
            key: rec.key.to_ascii_lowercase(),
            subscript: rec.subscript.map(str::to_owned),
            old_value: rec.old_value,
            value: rec.value,
            source: rec.source,
            reason: rec.reason.map(str::to_owned),
            actor: rec.actor.map(str::to_owned),
            site_id: rec.site_id.map(str::to_owned),
            rolled_back: false,
        };
        self.events.push(event);
        &self.events[self.events.len() - 1]
    }
}

/// Read-only wrapper enforcing audited post-load mutation of control structs.
///
/// Implements [`Deref`] for zero-cost reads and intentionally omits
/// [`std::ops::DerefMut`] so callers cannot mutate resolved controls without
/// recording a [`WriteEvent`] in [`ControlWriteLog`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FrozenControls<T> {
    inner: T,
    write_log: ControlWriteLog,
}

impl<T> FrozenControls<T> {
    /// Wrap a resolved control struct together with its initialized write log.
    #[must_use]
    pub const fn freeze(inner: T, write_log: ControlWriteLog) -> Self {
        Self { inner, write_log }
    }

    /// Wrap a resolved control struct with an empty log scoped to `stage_id`.
    ///
    /// Intended for tests inside this workspace; production code uses
    /// [`Self::freeze`], [`Self::freeze_initial`], or
    /// [`Self::restore_snapshot`].
    #[must_use]
    pub fn freeze_default(inner: T, stage_id: impl Into<String>) -> Self {
        Self {
            inner,
            write_log: ControlWriteLog::new(stage_id),
        }
    }

    /// Wrap a resolved control struct with an initial baseline provenance
    /// event carrying `stage_id`, `namelist`, and `input_source`.
    #[must_use]
    pub fn freeze_initial(
        inner: T,
        stage_id: impl Into<String>,
        namelist: &str,
        input_source: &str,
    ) -> Self {
        let mut write_log = ControlWriteLog::new(stage_id);
        write_log.record_write(WriteRecord {
            kind: WriteKind::StageDefault,
            namelist,
            key: "__freeze_initial__",
            subscript: None,
            old_value: None,
            value: ProvenanceValue::String(input_source.to_owned()),
            model_number: None,
            source: SourceLocation::new(input_source, None, namelist),
            reason: Some("initial_freeze"),
            actor: Some("freeze_initial"),
            site_id: None,
        });
        Self { inner, write_log }
    }

    /// Wrap a control struct restored from a snapshot or restart photo,
    /// recording a `"restore"` baseline event carrying `snapshot_source`.
    #[must_use]
    pub fn restore_snapshot(
        inner: T,
        stage_id: impl Into<String>,
        namelist: &str,
        snapshot_source: &str,
    ) -> Self {
        let mut write_log = ControlWriteLog::new(stage_id);
        write_log.record_write(WriteRecord {
            kind: WriteKind::StageDefault,
            namelist,
            key: "__restore_snapshot__",
            subscript: None,
            old_value: None,
            value: ProvenanceValue::String(snapshot_source.to_owned()),
            model_number: None,
            source: SourceLocation::new(snapshot_source, None, namelist),
            reason: Some("restore"),
            actor: Some("restore_snapshot"),
            site_id: None,
        });
        Self { inner, write_log }
    }

    /// Return a read-only reference to the wrapped controls.
    #[must_use]
    pub const fn get(&self) -> &T {
        &self.inner
    }

    /// Return a read-only reference to the attached provenance write log.
    #[must_use]
    pub const fn write_log(&self) -> &ControlWriteLog {
        &self.write_log
    }

    /// Capture a retry checkpoint in the attached provenance write log.
    #[must_use]
    pub fn checkpoint(&self) -> LogCheckpoint {
        self.write_log.checkpoint()
    }

    /// Mark log entries recorded since `checkpoint` as rolled back.
    pub fn rollback_log_to(&mut self, checkpoint: LogCheckpoint) {
        self.write_log.rollback_to(checkpoint);
    }

    /// Prepend static load provenance events ahead of runtime write events.
    pub fn prepend_load_log(&mut self, load_log: &ControlWriteLog) {
        self.write_log.prepend_events(load_log.events());
    }

    /// Consume the wrapper and return `(inner, write_log)`.
    #[must_use]
    pub fn into_parts(self) -> (T, ControlWriteLog) {
        (self.inner, self.write_log)
    }

    /// Apply an audited `CFG-RTW-002` explicit override after validating
    /// `actor` and `reason`.
    ///
    /// # Errors
    /// Returns [`OverrideError`] before mutating state if `actor` or `reason`
    /// is empty, or propagates any error returned by `apply` without appending
    /// a log entry.
    pub fn apply_override<R>(
        &mut self,
        record: WriteRecord<'_>,
        apply: impl FnOnce(&mut T) -> Result<R, OverrideError>,
    ) -> Result<R, OverrideError> {
        let actor = record.actor.unwrap_or("");
        let reason = record.reason.unwrap_or("");
        ControlWriteLog::validate_override_metadata(actor, reason)?;
        let out = apply(&mut self.inner)?;
        let mut audited = record;
        audited.kind = WriteKind::ExplicitOverride;
        self.write_log.record_write(audited);
        Ok(out)
    }

    /// Apply an audited `CFG-RTW-002` user `extras` hook mutation.
    pub fn apply_extras_write<R>(
        &mut self,
        record: WriteRecord<'_>,
        apply: impl FnOnce(&mut T) -> R,
    ) -> R {
        let out = apply(&mut self.inner);
        let mut audited = record;
        audited.kind = WriteKind::ExtrasHook;
        self.write_log.record_write(audited);
        out
    }

    /// Apply an audited `CFG-RTW-001` `&star_job` / `&binary_job` action.
    pub fn apply_star_job_action<R>(
        &mut self,
        record: WriteRecord<'_>,
        apply: impl FnOnce(&mut T) -> R,
    ) -> R {
        let out = apply(&mut self.inner);
        let mut audited = record;
        audited.kind = WriteKind::StarJobAction;
        self.write_log.record_write(audited);
        out
    }

    /// Apply an audited `CFG-RTW-003` MESA-internal runtime control mutation.
    pub fn apply_internal_write<R>(
        &mut self,
        record: WriteRecord<'_>,
        apply: impl FnOnce(&mut T) -> R,
    ) -> R {
        let out = apply(&mut self.inner);
        let mut audited = record;
        audited.kind = WriteKind::MesaInternalWrite;
        self.write_log.record_write(audited);
        out
    }

    /// Direct mutable access restricted strictly to unit tests in this crate.
    #[cfg(test)]
    pub fn inner_mut_for_test(&mut self) -> &mut T {
        &mut self.inner
    }
}

impl<T> Deref for FrozenControls<T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ControlValue, ControlWriteLog, FrozenControls, OverrideError,
        ProvenanceValue, SourceLocation, WriteKind, WriteRecord,
    };

    #[derive(Clone, Debug, PartialEq)]
    struct SampleControls {
        varcontrol_target: f64,
        irradiation_flux: f64,
        max_years_for_timestep: f64,
    }

    fn base_sample() -> SampleControls {
        SampleControls {
            varcontrol_target: 1.0e-4,
            irradiation_flux: 1.0e8,
            max_years_for_timestep: 1.0e4,
        }
    }

    fn test_record(
        key: &'static str,
        actor: Option<&'static str>,
        reason: Option<&'static str>,
    ) -> WriteRecord<'static> {
        WriteRecord {
            kind: WriteKind::ExplicitOverride,
            namelist: "controls",
            key,
            subscript: None,
            old_value: Some(ProvenanceValue::float(1.0e-4)),
            value: ProvenanceValue::float_with_raw(3.0e-5, "3.0e-5"),
            model_number: Some(250),
            source: SourceLocation::new(
                "extras_override.toml",
                Some(11),
                "controls",
            ),
            reason,
            actor,
            site_id: None,
        }
    }

    #[test]
    fn frozen_controls_deref_reads_and_override_fails_closed() {
        let mut frozen = FrozenControls::freeze_default(base_sample(), "stage_1");
        assert_eq!(frozen.varcontrol_target.to_bits(), 1.0e-4_f64.to_bits());
        assert_eq!(frozen.get().irradiation_flux.to_bits(), 1.0e8_f64.to_bits());

        let err_reason = frozen.apply_override(
            test_record("varcontrol_target", Some("notebook:cell_4"), Some("   ")),
            |c| {
                c.varcontrol_target = 3.0e-5;
                Ok(())
            },
        );
        assert_eq!(err_reason, Err(OverrideError::EmptyReason));
        assert_eq!(frozen.varcontrol_target.to_bits(), 1.0e-4_f64.to_bits());
        assert_eq!(frozen.write_log().events(), []);

        let err_actor = frozen.apply_override(
            test_record("varcontrol_target", Some(""), Some("tighten near flash")),
            |c| {
                c.varcontrol_target = 3.0e-5;
                Ok(())
            },
        );
        assert_eq!(err_actor, Err(OverrideError::EmptyActor));
        assert_eq!(frozen.write_log().events(), []);

        let err_apply = frozen.apply_override(
            test_record("unknown_key", Some("caller"), Some("test failure path")),
            |_| {
                Err::<(), _>(OverrideError::UnknownControl {
                    namelist: String::from("controls"),
                    key: String::from("unknown_key"),
                })
            },
        );
        assert!(matches!(err_apply, Err(OverrideError::UnknownControl { .. })));
        assert_eq!(frozen.write_log().events(), []);

        let mut rec = test_record(
            "Varcontrol_Target",
            Some("notebook:cell_4"),
            Some("tighten varcontrol"),
        );
        rec.kind = WriteKind::MesaDefault;
        rec.namelist = "CONTROLS";
        frozen
            .apply_override(rec, |c| {
                c.varcontrol_target = 3.0e-5;
                Ok(())
            })
            .expect("valid override succeeds");
        assert_eq!(frozen.varcontrol_target.to_bits(), 3.0e-5_f64.to_bits());
        assert_eq!(frozen.write_log().events().len(), 1);
        let ev = &frozen.write_log().events()[0];
        assert_eq!(ev.seq, 1);
        assert_eq!(ev.kind, WriteKind::ExplicitOverride);
        assert_eq!(ev.qualified_key(), "controls.varcontrol_target");
        assert_eq!(ev.value.raw_token(), Some("3.0e-5"));
        assert_eq!(ev.value.float_bits(), Some(3.0e-5_f64.to_bits()));

        frozen.inner_mut_for_test().irradiation_flux = 2.0e8;
        assert_eq!(frozen.irradiation_flux.to_bits(), 2.0e8_f64.to_bits());
    }

    #[test]
    fn provenance_value_preserves_ieee754_bits() {
        let pos = ProvenanceValue::float(0.0);
        let neg = ProvenanceValue::float(-0.0);
        assert_ne!(pos, neg);
        assert_eq!(pos.float_bits(), Some(0x0000_0000_0000_0000));
        assert_eq!(neg.float_bits(), Some(0x8000_0000_0000_0000));

        let nan_a = ProvenanceValue::float(f64::from_bits(0x7ff8_0000_0000_0001));
        let nan_b = ProvenanceValue::float(f64::from_bits(0x7ff8_0000_0000_0002));
        assert_ne!(nan_a, nan_b);

        let from_cv = ProvenanceValue::from(&ControlValue::Float(1.5));
        assert_eq!(from_cv, ProvenanceValue::float(1.5));
        assert_eq!(from_cv.type_name(), "float");
    }

    #[test]
    fn checkpoint_rollback_and_internal_note_deduplication() {
        let mut frozen = FrozenControls::freeze_default(base_sample(), "stage_1");
        frozen.apply_star_job_action(
            WriteRecord {
                kind: WriteKind::StarJobAction,
                namelist: "controls",
                key: "irradiation_flux",
                subscript: None,
                old_value: Some(ProvenanceValue::float(1.0e8)),
                value: ProvenanceValue::float(1.0e9),
                model_number: Some(0),
                source: SourceLocation::new(
                    "star/job/run_star_support.f90:2357-2362",
                    None,
                    "controls",
                ),
                reason: Some("set_initial_irradiation"),
                actor: Some("star_job:set_initial_irradiation"),
                site_id: None,
            },
            |c| c.irradiation_flux = 1.0e9,
        );

        frozen.apply_extras_write(
            WriteRecord {
                kind: WriteKind::ExtrasHook,
                namelist: "controls",
                key: "varcontrol_target",
                subscript: None,
                old_value: Some(ProvenanceValue::float(1.0e-4)),
                value: ProvenanceValue::float(5.0e-5),
                model_number: Some(12),
                source: SourceLocation::new("extras:check_model", None, "controls"),
                reason: None,
                actor: Some("extras:extras_check_model"),
                site_id: None,
            },
            |c| c.varcontrol_target = 5.0e-5,
        );

        for (mn, val) in [(3, 100.0), (4, 50.0)] {
            frozen.apply_internal_write(
                WriteRecord {
                    kind: WriteKind::MesaInternalWrite,
                    namelist: "controls",
                    key: "max_years_for_timestep",
                    subscript: None,
                    old_value: Some(ProvenanceValue::float(1.0e4)),
                    value: ProvenanceValue::float(val),
                    model_number: Some(mn),
                    source: SourceLocation::new(
                        "star/private/evolve.f90:705-709",
                        None,
                        "controls",
                    ),
                    reason: None,
                    actor: None,
                    site_id: Some("evolve:hi_t_max_timestep"),
                },
                |c| c.max_years_for_timestep = val,
            );
        }

        let cp = frozen.checkpoint();
        frozen.apply_internal_write(
            WriteRecord {
                kind: WriteKind::MesaInternalWrite,
                namelist: "controls",
                key: "max_years_for_timestep",
                subscript: None,
                old_value: Some(ProvenanceValue::float(50.0)),
                value: ProvenanceValue::float(25.0),
                model_number: Some(5),
                source: SourceLocation::new(
                    "star/private/evolve.f90:705-709",
                    None,
                    "controls",
                ),
                reason: None,
                actor: None,
                site_id: Some("evolve:hi_t_max_timestep"),
            },
            |c| c.max_years_for_timestep = 25.0,
        );
        frozen.rollback_log_to(cp);

        let log: &ControlWriteLog = frozen.write_log();
        assert_eq!(log.events().len(), 5);
        assert_eq!(log.active_events().count(), 4);
        assert!(log.events()[4].rolled_back);
        assert_eq!(log.runtime_overrides().len(), 2);

        let notes = log.internal_write_notes();
        assert_eq!(notes.len(), 1);
        let note = &notes[0];
        assert_eq!(
            note.id,
            "CFG-RTW-003:controls.max_years_for_timestep@evolve:hi_t_max_timestep"
        );
        assert_eq!(note.first_model, Some(3));
        assert_eq!(note.last_model, Some(4));
        assert_eq!(note.count, 2);
        assert_eq!(note.last_new_value, ProvenanceValue::float(50.0));
    }

    fn internal_write_rec(
        old_val: f64,
        new_val: f64,
        model_number: i64,
    ) -> WriteRecord<'static> {
        WriteRecord {
            kind: WriteKind::MesaInternalWrite,
            namelist: "controls",
            key: "max_years_for_timestep",
            subscript: None,
            old_value: Some(ProvenanceValue::float(old_val)),
            value: ProvenanceValue::float(new_val),
            model_number: Some(model_number),
            source: SourceLocation::new(
                "star/private/evolve.f90:705-709",
                None,
                "controls",
            ),
            reason: None,
            actor: None,
            site_id: Some("evolve:hi_t_max_timestep"),
        }
    }

    fn sample_load_log() -> ControlWriteLog {
        let mut load_log = ControlWriteLog::new("stage_1");
        load_log.record_write(WriteRecord {
            kind: WriteKind::MesaDefault,
            namelist: "controls",
            key: "varcontrol_target",
            subscript: None,
            old_value: None,
            value: ProvenanceValue::float(1.0e-4),
            model_number: None,
            source: SourceLocation::new("controls.defaults", Some(10), "controls"),
            reason: None,
            actor: Some("config_v1"),
            site_id: None,
        });
        load_log.record_write(WriteRecord {
            kind: WriteKind::InlistAssignment,
            namelist: "controls",
            key: "irradiation_flux",
            subscript: None,
            old_value: None,
            value: ProvenanceValue::float(1.0e8),
            model_number: None,
            source: SourceLocation::new("spyres.toml", Some(12), "controls"),
            reason: None,
            actor: Some("config_v1"),
            site_id: None,
        });
        load_log
    }

    #[test]
    fn prepend_load_log_orders_static_before_runtime_and_preserves_rollback_dedup(
    ) {
        let load_log = sample_load_log();

        let mut frozen = FrozenControls::freeze_default(base_sample(), "stage_1");
        frozen.apply_star_job_action(
            WriteRecord {
                kind: WriteKind::StarJobAction,
                namelist: "controls",
                key: "irradiation_flux",
                subscript: None,
                old_value: Some(ProvenanceValue::float(1.0e8)),
                value: ProvenanceValue::float(1.0e9),
                model_number: Some(0),
                source: SourceLocation::new(
                    "star/job/run_star_support.f90:2357-2362",
                    None,
                    "controls",
                ),
                reason: Some("set_initial_irradiation"),
                actor: Some("star_job:set_initial_irradiation"),
                site_id: None,
            },
            |c| c.irradiation_flux = 1.0e9,
        );
        frozen.apply_extras_write(
            WriteRecord {
                kind: WriteKind::ExtrasHook,
                namelist: "controls",
                key: "varcontrol_target",
                subscript: None,
                old_value: Some(ProvenanceValue::float(1.0e-4)),
                value: ProvenanceValue::float(5.0e-5),
                model_number: Some(1),
                source: SourceLocation::new("extras:check_model", None, "controls"),
                reason: None,
                actor: Some("extras:extras_check_model"),
                site_id: None,
            },
            |c| c.varcontrol_target = 5.0e-5,
        );
        frozen.apply_internal_write(internal_write_rec(1.0e4, 100.0, 2), |c| {
            c.max_years_for_timestep = 100.0;
        });
        let cp = frozen.checkpoint();
        frozen.apply_internal_write(internal_write_rec(100.0, 10.0, 3), |c| {
            c.max_years_for_timestep = 10.0;
        });
        frozen.rollback_log_to(cp);

        frozen.prepend_load_log(&load_log);
        let log = frozen.write_log();
        let seqs: Vec<u64> = log.events().iter().map(|e| e.seq).collect();
        assert_eq!(seqs, vec![1, 2, 3, 4, 5, 6]);
        let kinds: Vec<WriteKind> = log.events().iter().map(|e| e.kind).collect();
        assert_eq!(
            kinds,
            vec![
                WriteKind::MesaDefault,
                WriteKind::InlistAssignment,
                WriteKind::StarJobAction,
                WriteKind::ExtrasHook,
                WriteKind::MesaInternalWrite,
                WriteKind::MesaInternalWrite,
            ]
        );
        assert!(!log.events()[4].rolled_back);
        assert!(log.events()[5].rolled_back);
        assert_eq!(log.active_events().count(), 5);
        assert_eq!(log.runtime_overrides().len(), 2);
        let notes = log.internal_write_notes();
        assert_eq!(notes.len(), 1);
        assert_eq!(notes[0].count, 1);
        assert_eq!(notes[0].first_model, Some(2));
        assert_eq!(notes[0].last_model, Some(2));
        assert_eq!(notes[0].last_new_value, ProvenanceValue::float(100.0));

        // Appending after prepend continues sequence monotonically.
        frozen.apply_internal_write(internal_write_rec(100.0, 50.0, 4), |c| {
            c.max_years_for_timestep = 50.0;
        });
        assert_eq!(frozen.write_log().events()[6].seq, 7);
    }
}
