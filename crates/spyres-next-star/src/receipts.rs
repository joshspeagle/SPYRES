// SPDX-License-Identifier: GPL-3.0-or-later
//! Run receipts (`#2432` item 1): each active, user-supplied setting from
//! intake records which runtime routine actually took it (and with what
//! effective value) when its kernel is built — never per zone. After the
//! first accepted step, [`ReceiptHandle::verify_after_step1`] stops the run
//! if any expected active setting was never taken (and is not explicitly
//! waiting for a condition) or was silently changed without a recorded
//! override.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// Relative/absolute tolerance for comparing floating-point receipt values.
pub const FLOAT_TOL: f64 = 1.0e-12;

/// Typed representation of a setting value so Fortran formatting differences
/// (such as `"20d0"` vs `20.0` or case differences in scheme names) never
/// cause brittle string mismatches.
#[derive(Debug, Clone, PartialEq)]
pub enum ReceiptValue {
    /// Logical value (`.true.` / `.false.`).
    Bool(bool),
    /// Floating-point scalar compared within [`FLOAT_TOL`].
    Float(f64),
    /// Integer scalar.
    Int(i64),
    /// Lower-cased string value (scheme name, net name, option word).
    Str(String),
    /// Vector of floating-point values (e.g. `diffusion_class_factor`).
    FloatSlice(Vec<f64>),
    /// Presence marker when intake only requires that the consumer took the
    /// setting (e.g. multi-part table blocks).
    Present,
}

impl ReceiptValue {
    /// Parses a Fortran namelist scalar literal into a typed [`ReceiptValue`].
    #[must_use]
    pub fn parse_fortran(raw: &str) -> Self {
        let t = raw.trim();
        if t.eq_ignore_ascii_case(".true.")
            || t.eq_ignore_ascii_case(".t.")
            || t.eq_ignore_ascii_case("true")
            || t.eq_ignore_ascii_case("t")
        {
            return Self::Bool(true);
        }
        if t.eq_ignore_ascii_case(".false.")
            || t.eq_ignore_ascii_case(".f.")
            || t.eq_ignore_ascii_case("false")
            || t.eq_ignore_ascii_case("f")
        {
            return Self::Bool(false);
        }
        let unquoted = t
            .strip_prefix('\'')
            .and_then(|s| s.strip_suffix('\''))
            .or_else(|| t.strip_prefix('"').and_then(|s| s.strip_suffix('"')))
            .unwrap_or(t);
        // Handle Fortran D/d exponents such as "20d0" or "1.5D-3".
        if let Ok(i) = unquoted.parse::<i64>() {
            return Self::Int(i);
        }
        let normalized = unquoted.replace(['d', 'D'], "e");
        if let Ok(f) = normalized.parse::<f64>() {
            if f.is_finite() {
                return Self::Float(f);
            }
        }
        Self::Str(unquoted.trim().to_ascii_lowercase())
    }

    /// Returns whether `actual` matches `self` (allowing `Int` <-> `Float`
    /// numeric equivalence so `"20"` matches `20.0`, and using [`FLOAT_TOL`]
    /// for floats).
    #[must_use]
    pub fn matches(&self, actual: &Self) -> bool {
        match (self, actual) {
            (Self::Present, _) | (_, Self::Present) => true,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Int(a), Self::Int(b)) => a == b,
            (Self::Float(a), Self::Float(b)) => floats_close(*a, *b),
            #[allow(clippy::cast_precision_loss)]
            (Self::Int(a), Self::Float(b)) => floats_close(*a as f64, *b),
            #[allow(clippy::cast_precision_loss)]
            (Self::Float(a), Self::Int(b)) => floats_close(*a, *b as f64),
            (Self::Str(a), Self::Str(b)) => {
                a.trim().eq_ignore_ascii_case(b.trim())
            }
            (Self::FloatSlice(a), Self::FloatSlice(b)) => {
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(x, y)| floats_close(*x, *y))
            }
            _ => false,
        }
    }

    /// Returns whether `self` matches the leading elements of `actual` (used
    /// when a full-net vector is expanded beyond the explicitly given prefix).
    #[must_use]
    pub fn matches_prefix(&self, actual: &Self) -> bool {
        match (self, actual) {
            (Self::FloatSlice(exp), Self::FloatSlice(act)) => {
                act.len() >= exp.len()
                    && exp
                        .iter()
                        .zip(act.iter())
                        .all(|(x, y)| floats_close(*x, *y))
            }
            _ => self.matches(actual),
        }
    }
}

impl fmt::Display for ReceiptValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bool(b) => write!(f, "{b}"),
            Self::Float(x) => write!(f, "{x:e}"),
            Self::Int(i) => write!(f, "{i}"),
            Self::Str(s) => write!(f, "'{s}'"),
            Self::FloatSlice(v) => write!(f, "{v:?}"),
            Self::Present => write!(f, "<present>"),
        }
    }
}

fn floats_close(a: f64, b: f64) -> bool {
    if !(a.is_finite() && b.is_finite()) {
        return false;
    }
    let scale = a.abs().max(b.abs()).max(1.0);
    (a - b).abs() <= FLOAT_TOL * scale
}

/// One active, user-supplied setting from intake that the run must account
/// for after the first accepted step.
#[derive(Debug, Clone, PartialEq)]
pub struct Expectation {
    /// Namelist group (`"controls"`, `"star_job"`, `"kap"`, `"eos"`).
    pub group: &'static str,
    /// Lower-case setting name.
    pub name: String,
    /// Typed intake value fingerprint.
    pub value: ReceiptValue,
    /// Provenance (`"inlist1:63"`).
    pub source: String,
    /// Optional condition hint if the consumer may wait for it.
    pub waiting_on: Option<&'static str>,
}

/// What a runtime consumer recorded for one setting.
#[derive(Debug, Clone, PartialEq)]
pub enum Claim {
    /// Consumed when building a kernel or entering step 1, with the actual
    /// effective value the consumer received.
    Taken {
        /// Routine name (e.g. `"StarConfig::components"`).
        routine: &'static str,
        /// Source location (`"file.rs:line"`).
        at: &'static str,
        /// Effective value actually seen by the consumer.
        value: ReceiptValue,
    },
    /// Consumer exists and is wired, waiting for a runtime condition.
    Waiting {
        /// Routine name.
        routine: &'static str,
        /// Source location (`"file.rs:line"`).
        at: &'static str,
        /// Condition being waited for.
        condition: &'static str,
    },
}

/// Explicit record of an intentional post-intake override (e.g. CLI/env flag
/// or active search parameter) that exempts a setting from matching its raw
/// intake value.
#[derive(Debug, Clone, PartialEq)]
pub struct OverrideRecord {
    /// Value before override (if known).
    pub from: ReceiptValue,
    /// Value after override.
    pub to: ReceiptValue,
    /// Human-readable reason (e.g. `"STAR_OVERSHOOT"` or `"astero my_param3"`).
    pub reason: String,
    /// Source location of the override.
    pub at: &'static str,
}

/// Failure severity per the `#2432` item 1b ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// Informational record.
    Note,
    /// Clear, applied replacement, declared override, disabled switch, or
    /// departure.
    Warning,
    /// Stops the run unless bypassed by an accepted finding identifier or
    /// `live_dangerously`.
    Error,
}

impl fmt::Display for Severity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Note => f.write_str("NOTE"),
            Self::Warning => f.write_str("WARNING"),
            Self::Error => f.write_str("ERROR"),
        }
    }
}

/// Finding identifier for an active intake setting never taken by any runtime
/// routine.
pub const FINDING_NOT_TAKEN: &str = "CFG_RECEIPT_NOT_TAKEN";

/// Finding identifier for an active intake setting whose effective runtime
/// value differs from intake with no declared override.
pub const FINDING_MISMATCH: &str = "CFG_RECEIPT_MISMATCH";

/// Failure kind reported after the first accepted step.
#[derive(Debug, Clone, PartialEq)]
pub enum ViolationKind {
    /// Given and active at intake, never taken or marked waiting by any
    /// runtime routine.
    NotTaken,
    /// Taken by a runtime routine, but with an effective value that disagrees
    /// with intake without an explicit [`OverrideRecord`].
    ValueMismatch {
        /// Actual value received by the consumer.
        actual: ReceiptValue,
        /// Routine that took the mismatched value.
        routine: &'static str,
        /// Source location of that routine.
        at: &'static str,
    },
}

/// One receipt failure linking the setting back to its intake `file:line`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiptViolation {
    /// Severity level (`ERROR` for receipt failures per `#2432`).
    pub severity: Severity,
    /// Stable finding identifier for item 1b acceptance rules.
    pub finding_id: &'static str,
    /// Whether `live_dangerously` or an accepted `finding_id` may downgrade
    /// this error to a warning.
    pub bypassable: bool,
    /// Namelist group.
    pub group: &'static str,
    /// Setting name.
    pub name: String,
    /// Expected intake value.
    pub expected: ReceiptValue,
    /// Intake `file:line`.
    pub source: String,
    /// Specific failure.
    pub kind: ViolationKind,
}

impl fmt::Display for ReceiptViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            ViolationKind::NotTaken => write!(
                f,
                "{} [{}]: receipt missing: {}.{} = {} (from {}) was active \
                 at intake and never taken by any runtime routine",
                self.severity,
                self.finding_id,
                self.group,
                self.name,
                self.expected,
                self.source
            ),
            ViolationKind::ValueMismatch {
                actual,
                routine,
                at,
            } => write!(
                f,
                "{} [{}]: receipt mismatch: {}.{} = {} (from {}) reached \
                 {routine} ({at}) as {actual} with no recorded override",
                self.severity,
                self.finding_id,
                self.group,
                self.name,
                self.expected,
                self.source
            ),
        }
    }
}

/// Mutable table of intake expectations, runtime claims, and explicit
/// overrides for one run.
#[derive(Debug, Default)]
pub struct ReceiptBook {
    expectations: Vec<Expectation>,
    claims: BTreeMap<String, Claim>,
    overrides: BTreeMap<String, OverrideRecord>,
    accepted_ids: std::collections::BTreeSet<String>,
    live_dangerously: bool,
    warnings: Vec<String>,
    checked: bool,
    step1_check_us: Option<u64>,
}

impl ReceiptBook {
    /// Creates a new book expecting `expectations`.
    #[must_use]
    pub fn new(expectations: Vec<Expectation>) -> Self {
        Self {
            expectations,
            claims: BTreeMap::new(),
            overrides: BTreeMap::new(),
            accepted_ids: std::collections::BTreeSet::new(),
            live_dangerously: false,
            warnings: Vec::new(),
            checked: false,
            step1_check_us: None,
        }
    }

    /// Enables or disables `live_dangerously`, downgrading bypassable receipt
    /// `ERROR`s into `WARNING`s recorded in [`Self::summary_lines`].
    pub fn set_live_dangerously(&mut self, enabled: bool) {
        self.live_dangerously = enabled;
    }

    /// Accepts one finding identifier (such as [`FINDING_NOT_TAKEN`]),
    /// downgrading matching bypassable errors into `WARNING`s.
    pub fn accept_finding(&mut self, finding_id: &str) {
        self.accepted_ids.insert(finding_id.to_owned());
    }

    /// Returns whether no active expectations were registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.expectations.is_empty()
    }

    /// Records that `routine` at `at` took `name` with effective `value`.
    pub fn take(
        &mut self,
        name: &str,
        value: ReceiptValue,
        routine: &'static str,
        at: &'static str,
    ) {
        self.claims.insert(
            name.to_ascii_lowercase(),
            Claim::Taken { routine, at, value },
        );
    }

    /// Records that `routine` at `at` is wired for `name` and waiting on
    /// `condition`.
    pub fn wait(
        &mut self,
        name: &str,
        condition: &'static str,
        routine: &'static str,
        at: &'static str,
    ) {
        self.claims.insert(
            name.to_ascii_lowercase(),
            Claim::Waiting {
                routine,
                at,
                condition,
            },
        );
    }

    /// Records an explicit post-intake override for `name`.
    pub fn record_override(
        &mut self,
        name: &str,
        from: ReceiptValue,
        to: ReceiptValue,
        reason: impl Into<String>,
        at: &'static str,
    ) {
        self.overrides.insert(
            name.to_ascii_lowercase(),
            OverrideRecord {
                from,
                to,
                reason: reason.into(),
                at,
            },
        );
    }

    /// Verifies every registered expectation once after the first accepted
    /// step. Returns `Ok(None)` if empty or already checked, `Ok(Some(us))`
    /// with the measured check duration in microseconds on pass, or
    /// `Err(violations)` on failure.
    ///
    /// # Errors
    /// Returns every missing or mismatched expectation.
    pub fn verify_after_step1(
        &mut self,
    ) -> Result<Option<u64>, Vec<ReceiptViolation>> {
        if self.checked || self.expectations.is_empty() {
            return Ok(None);
        }
        let t0 = Instant::now();
        let mut violations = Vec::new();
        for exp in &self.expectations {
            let key = exp.name.to_ascii_lowercase();
            match self.claims.get(&key) {
                None => violations.push(ReceiptViolation {
                    severity: Severity::Error,
                    finding_id: FINDING_NOT_TAKEN,
                    bypassable: true,
                    group: exp.group,
                    name: exp.name.clone(),
                    expected: exp.value.clone(),
                    source: exp.source.clone(),
                    kind: ViolationKind::NotTaken,
                }),
                Some(Claim::Waiting { .. }) => {}
                Some(Claim::Taken {
                    routine,
                    at,
                    value: actual,
                }) => {
                    let overridden = self.overrides.contains_key(&key);
                    let ok = if overridden {
                        true
                    } else if exp.name == "diffusion_class_factor" {
                        exp.value.matches_prefix(actual)
                    } else {
                        exp.value.matches(actual)
                    };
                    if !ok {
                        violations.push(ReceiptViolation {
                            severity: Severity::Error,
                            finding_id: FINDING_MISMATCH,
                            bypassable: true,
                            group: exp.group,
                            name: exp.name.clone(),
                            expected: exp.value.clone(),
                            source: exp.source.clone(),
                            kind: ViolationKind::ValueMismatch {
                                actual: actual.clone(),
                                routine,
                                at,
                            },
                        });
                    }
                }
            }
        }
        let mut errors = Vec::new();
        for mut v in violations {
            if v.bypassable
                && (self.live_dangerously
                    || self.accepted_ids.contains(v.finding_id))
            {
                v.severity = Severity::Warning;
                let note = if self.live_dangerously {
                    "bypassed by live_dangerously"
                } else {
                    "accepted finding_id"
                };
                self.warnings.push(format!("{v} ({note})"));
            } else {
                errors.push(v);
            }
        }
        let elapsed_us =
            u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.checked = true;
        self.step1_check_us = Some(elapsed_us);
        if errors.is_empty() {
            Ok(Some(elapsed_us))
        } else {
            Err(errors)
        }
    }

    /// Returns the measured step-1 check time in microseconds, if checked.
    #[must_use]
    pub fn step1_check_us(&self) -> Option<u64> {
        self.step1_check_us
    }

    /// Formats concise lines for `run.txt`, including `receipt_us` and any
    /// settings waiting for a condition.
    #[must_use]
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(us) = self.step1_check_us {
            let taken = self
                .claims
                .values()
                .filter(|c| matches!(c, Claim::Taken { .. }))
                .count();
            let waiting = self
                .claims
                .values()
                .filter(|c| matches!(c, Claim::Waiting { .. }))
                .count();
            lines.push(format!(
                "receipts: {} expected, {} taken, {} waiting, {} overrides, receipt_us={us}",
                self.expectations.len(),
                taken,
                waiting,
                self.overrides.len(),
            ));
        }
        for exp in &self.expectations {
            if let Some(Claim::Waiting {
                routine,
                at,
                condition,
            }) = self.claims.get(&exp.name.to_ascii_lowercase())
            {
                lines.push(format!(
                    "  waiting: {}.{} ({}) -> {condition} [{routine} at {at}]",
                    exp.group, exp.name, exp.source
                ));
            }
        }
        for (name, ov) in &self.overrides {
            lines.push(format!(
                "  WARNING: declared override {name} -> {} ({}) at {}",
                ov.to, ov.reason, ov.at
            ));
        }
        for w in &self.warnings {
            lines.push(format!("  {w}"));
        }
        lines
    }
}

/// Lock-free state for the per-step `energy_eqn_option` check inside
/// `StarStructure::prepare_structure` and once-per-run wind receipt claim.
#[derive(Debug, Default)]
struct FastStepChecks {
    /// `0` = none/overridden, `1` = `"dedt"`, `2` = `"eps_grav"`.
    expected_energy: AtomicU8,
    energy_taken: AtomicBool,
    energy_checks: AtomicU64,
    winds_recorded: AtomicBool,
}

fn energy_code(word: &str) -> u8 {
    if word.eq_ignore_ascii_case("dedt") {
        1
    } else if word.eq_ignore_ascii_case("eps_grav") {
        2
    } else {
        0
    }
}

/// Shared handle to a [`ReceiptBook`], following the same `Arc<Mutex<...>>`
/// pointer-equality pattern as [`crate::irradiation::LiveControls`] so
/// `StarConfig` keeps `Clone`, `Debug`, and `PartialEq`.
#[derive(Debug, Clone, Default)]
pub struct ReceiptHandle {
    book: Arc<Mutex<ReceiptBook>>,
    fast: Arc<FastStepChecks>,
}

impl PartialEq for ReceiptHandle {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.book, &other.book)
    }
}

impl ReceiptHandle {
    /// Creates a new shared handle with `expectations`.
    #[must_use]
    pub fn new(expectations: Vec<Expectation>) -> Self {
        let expected_energy = expectations
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case("energy_eqn_option"))
            .map_or(0, |e| match &e.value {
                ReceiptValue::Str(s) => energy_code(s),
                _ => 0,
            });
        Self {
            book: Arc::new(Mutex::new(ReceiptBook::new(expectations))),
            fast: Arc::new(FastStepChecks {
                expected_energy: AtomicU8::new(expected_energy),
                energy_taken: AtomicBool::new(false),
                energy_checks: AtomicU64::new(0),
                winds_recorded: AtomicBool::new(false),
            }),
        }
    }

    /// Creates an independent handle for a relax run, leaving `self`
    /// untouched. The fork starts with the expectations, accepted finding
    /// identifiers, `live_dangerously` and the recorded overrides of `self`,
    /// since the relax runs on settings those overrides already changed; its
    /// claims and warnings are empty and `checked` is `false`.
    #[must_use]
    pub fn fork_for_relax(&self) -> Self {
        let src = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        let expected_energy = src
            .expectations
            .iter()
            .find(|e| e.name.eq_ignore_ascii_case("energy_eqn_option"))
            .map_or(0, |e| match &e.value {
                ReceiptValue::Str(s) => energy_code(s),
                _ => 0,
            });
        let mut book = ReceiptBook::new(src.expectations.clone());
        book.accepted_ids.clone_from(&src.accepted_ids);
        book.live_dangerously = src.live_dangerously;
        book.overrides.clone_from(&src.overrides);
        // Preserve already-`Taken` `star_job` start-action claims across
        // relax forks — including before step 1 finishes (e.g. near-ZAMS
        // rotation relax inside model 1) — so the relax handle does not
        // report completed start actions as missing.
        for exp in &src.expectations {
            if exp.group == "star_job" {
                let key = exp.name.to_ascii_lowercase();
                if let Some(
                    claim @ (Claim::Taken { .. } | Claim::Waiting { .. }),
                ) = src.claims.get(&key)
                {
                    book.claims.insert(key, claim.clone());
                }
            }
        }
        Self {
            book: Arc::new(Mutex::new(book)),
            fast: Arc::new(FastStepChecks {
                expected_energy: AtomicU8::new(expected_energy),
                energy_taken: AtomicBool::new(false),
                energy_checks: AtomicU64::new(0),
                winds_recorded: AtomicBool::new(false),
            }),
        }
    }

    /// Claims the one-shot wind-receipt recording slot for this handle.
    /// Returns `true` exactly once per handle (lock-free afterwards).
    #[must_use]
    pub fn claim_winds_record(&self) -> bool {
        !self.fast.winds_recorded.swap(true, Ordering::AcqRel)
    }

    /// Returns whether [`Self::verify_after_step1`] has run on this handle.
    #[must_use]
    pub fn is_checked(&self) -> bool {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .checked
    }

    /// Number of explicit overrides recorded on this handle.
    #[must_use]
    pub fn override_count(&self) -> usize {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .overrides
            .len()
    }

    /// Returns the claim recorded for `name` (case-insensitive), if any.
    #[must_use]
    pub fn claim(&self, name: &str) -> Option<Claim> {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .claims
            .get(&name.to_ascii_lowercase())
            .cloned()
    }

    /// Returns the expected value registered for `name` (case-insensitive),
    /// if any.
    #[must_use]
    pub fn expectation_value(&self, name: &str) -> Option<ReceiptValue> {
        let key = name.to_ascii_lowercase();
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .expectations
            .iter()
            .find(|e| e.name.to_ascii_lowercase() == key)
            .map(|e| e.value.clone())
    }

    /// Returns the override recorded for `name` (case-insensitive), if any.
    #[must_use]
    pub fn override_record(&self, name: &str) -> Option<OverrideRecord> {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .overrides
            .get(&name.to_ascii_lowercase())
            .cloned()
    }

    /// Returns whether no active expectations are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Records that `routine` at `at` took `name` with effective `value`.
    pub fn take(
        &self,
        name: &str,
        value: ReceiptValue,
        routine: &'static str,
        at: &'static str,
    ) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take(name, value, routine, at);
    }

    /// Records that `routine` at `at` is waiting on `condition` for `name`.
    pub fn wait(
        &self,
        name: &str,
        condition: &'static str,
        routine: &'static str,
        at: &'static str,
    ) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .wait(name, condition, routine, at);
    }

    /// Records an explicit post-intake override for `name`.
    pub fn record_override(
        &self,
        name: &str,
        from: ReceiptValue,
        to: ReceiptValue,
        reason: impl Into<String>,
        at: &'static str,
    ) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .record_override(name, from, to, reason, at);
        if name.eq_ignore_ascii_case("energy_eqn_option") {
            self.fast.expected_energy.store(0, Ordering::Release);
        }
    }

    /// Fast per-step check of the actual solved energy form (`"dedt"` or
    /// `"eps_grav"`). Once taken, steady matching steps take a lock-free,
    /// allocation-free atomic path.
    ///
    /// # Errors
    /// Returns a [`ReceiptViolation`] when an expected `energy_eqn_option`
    /// changes without a declared override and is not bypassed.
    pub fn verify_step_energy_form(
        &self,
        actual_word: &'static str,
        _model_number: u64,
        routine: &'static str,
        at: &'static str,
    ) -> Result<(), Box<ReceiptViolation>> {
        self.fast.energy_checks.fetch_add(1, Ordering::Relaxed);
        let act = energy_code(actual_word);
        let exp = self.fast.expected_energy.load(Ordering::Acquire);
        if self.fast.energy_taken.load(Ordering::Acquire)
            && (exp == 0 || exp == act)
        {
            return Ok(());
        }
        let mut book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        book.take(
            "energy_eqn_option",
            ReceiptValue::Str(actual_word.to_owned()),
            routine,
            at,
        );
        self.fast.energy_taken.store(true, Ordering::Release);
        if exp != 0
            && exp != act
            && !book.overrides.contains_key("energy_eqn_option")
        {
            if let Some(expectation) = book
                .expectations
                .iter()
                .find(|e| e.name.eq_ignore_ascii_case("energy_eqn_option"))
            {
                let mut v = ReceiptViolation {
                    severity: Severity::Error,
                    finding_id: FINDING_MISMATCH,
                    bypassable: true,
                    group: expectation.group,
                    name: expectation.name.clone(),
                    expected: expectation.value.clone(),
                    source: expectation.source.clone(),
                    kind: ViolationKind::ValueMismatch {
                        actual: ReceiptValue::Str(actual_word.to_owned()),
                        routine,
                        at,
                    },
                };
                if book.live_dangerously
                    || book.accepted_ids.contains(FINDING_MISMATCH)
                {
                    v.severity = Severity::Warning;
                    let note = if book.live_dangerously {
                        "bypassed by live_dangerously"
                    } else {
                        "accepted finding_id"
                    };
                    book.warnings.push(format!("{v} ({note})"));
                    self.fast.expected_energy.store(0, Ordering::Release);
                    return Ok(());
                }
                return Err(Box::new(v));
            }
        }
        Ok(())
    }

    /// Number of per-step energy-form checks executed.
    #[must_use]
    pub fn energy_checks(&self) -> u64 {
        self.fast.energy_checks.load(Ordering::Relaxed)
    }

    /// Enables or disables `live_dangerously`.
    pub fn set_live_dangerously(&self, enabled: bool) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .set_live_dangerously(enabled);
    }

    /// Accepts one finding identifier.
    pub fn accept_finding(&self, finding_id: &str) {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .accept_finding(finding_id);
    }

    /// Verifies that `name` (if expected) is no longer `Claim::Waiting` or
    /// missing, returning a violation if it was never taken by the end of the
    /// run (or when the gated feature turned on).
    ///
    /// # Errors
    /// Returns a `NotTaken` or `ValueMismatch` violation for `name`.
    pub fn verify_key_taken(
        &self,
        name: &str,
    ) -> Result<(), Vec<ReceiptViolation>> {
        let book = self.book.lock().unwrap_or_else(PoisonError::into_inner);
        let key = name.to_ascii_lowercase();
        let Some(exp) = book
            .expectations
            .iter()
            .find(|e| e.name.to_ascii_lowercase() == key)
        else {
            return Ok(());
        };
        let violation = match book.claims.get(&key) {
            None | Some(Claim::Waiting { .. }) => Some(ReceiptViolation {
                severity: Severity::Error,
                finding_id: FINDING_NOT_TAKEN,
                bypassable: true,
                group: exp.group,
                name: exp.name.clone(),
                expected: exp.value.clone(),
                source: exp.source.clone(),
                kind: ViolationKind::NotTaken,
            }),
            Some(Claim::Taken {
                routine,
                at,
                value: actual,
            }) => {
                if book.overrides.contains_key(&key)
                    || exp.value.matches(actual)
                {
                    None
                } else {
                    Some(ReceiptViolation {
                        severity: Severity::Error,
                        finding_id: FINDING_MISMATCH,
                        bypassable: true,
                        group: exp.group,
                        name: exp.name.clone(),
                        expected: exp.value.clone(),
                        source: exp.source.clone(),
                        kind: ViolationKind::ValueMismatch {
                            actual: actual.clone(),
                            routine,
                            at,
                        },
                    })
                }
            }
        };
        let Some(v) = violation else {
            return Ok(());
        };
        if v.bypassable
            && (book.live_dangerously
                || book.accepted_ids.contains(v.finding_id))
        {
            return Ok(());
        }
        Err(vec![v])
    }

    /// Runs [`ReceiptBook::verify_after_step1`].
    ///
    /// # Errors
    /// Returns every missing or mismatched expectation.
    pub fn verify_after_step1(
        &self,
    ) -> Result<Option<u64>, Vec<ReceiptViolation>> {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .verify_after_step1()
    }

    /// Returns [`ReceiptBook::step1_check_us`].
    #[must_use]
    pub fn step1_check_us(&self) -> Option<u64> {
        self.book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .step1_check_us()
    }

    /// Returns [`ReceiptBook::summary_lines`], including `step_checks={n}`
    /// when per-step energy checks ran.
    #[must_use]
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = self
            .book
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .summary_lines();
        let n = self.energy_checks();
        if n > 0 {
            if let Some(first) =
                lines.iter_mut().find(|l| l.starts_with("receipts: "))
            {
                use fmt::Write as _;
                let _ = write!(first, ", step_checks={n}");
            } else {
                lines.push(format!("receipts: step_checks={n}"));
            }
        }
        lines
    }
}

#[cfg(test)]
mod key_taken_tests {
    use super::*;

    #[test]
    fn verify_key_taken_rejects_waiting_and_mismatch_and_accepts_match() {
        let exp = Expectation {
            group: "controls",
            name: "use_other_torque".to_owned(),
            value: ReceiptValue::Bool(true),
            source: "inlist:1".to_owned(),
            waiting_on: None,
        };
        let rc = ReceiptHandle::new(vec![exp]);
        rc.wait("use_other_torque", "rotation", "evolve_core", "run.rs:1");
        assert!(rc.verify_key_taken("use_other_torque").is_err());

        rc.take(
            "use_other_torque",
            ReceiptValue::Bool(false),
            "evolve_core",
            "run.rs:1",
        );
        assert!(rc.verify_key_taken("use_other_torque").is_err());

        rc.take(
            "use_other_torque",
            ReceiptValue::Bool(true),
            "evolve_core",
            "run.rs:1",
        );
        assert!(rc.verify_key_taken("use_other_torque").is_ok());
    }
}

/// Formats a list of [`ReceiptViolation`]s for error output.
#[must_use]
pub fn format_violations(violations: &[ReceiptViolation]) -> String {
    violations
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod relax_fork_tests {
    use super::*;

    #[test]
    fn fork_for_relax_preserves_taken_star_job_before_step1_check() {
        let taken_exp = Expectation {
            group: "star_job",
            name: "change_initial_z".to_owned(),
            value: ReceiptValue::Present,
            source: "inlist:1".to_owned(),
            waiting_on: None,
        };
        let untaken_exp = Expectation {
            group: "star_job",
            name: "new_z".to_owned(),
            value: ReceiptValue::Float(0.02),
            source: "inlist:2".to_owned(),
            waiting_on: None,
        };
        let rc = ReceiptHandle::new(vec![taken_exp, untaken_exp]);
        rc.take(
            "change_initial_z",
            ReceiptValue::Present,
            "init_mod",
            "init_mod.rs:1",
        );
        assert!(!rc.is_checked());

        let fork = rc.fork_for_relax();
        let err = fork
            .verify_after_step1()
            .expect_err("untaken star_job must still fail on fork");
        assert_eq!(err.len(), 1, "unexpected violations: {err:?}");
        assert_eq!(err[0].name, "new_z");
        assert_eq!(err[0].finding_id, FINDING_NOT_TAKEN);
    }
}
