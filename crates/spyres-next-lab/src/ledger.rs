// SPDX-License-Identifier: GPL-3.0-or-later
//! Experiment ledger `spyres-exp-ledger/1` (`#2212`).
//!
//! A ledger is a JSONL file of three row kinds, each one canonical JSON
//! object per line (see [`crate::json`] and
//! `docs/design/experiment-ledger-v1.md`):
//!
//! - `registration`: an experiment's hypothesis, arms, metrics and kill
//!   criterion, with a SHA-256 hash over those fields, written before any
//!   run;
//! - `run_started`: written when a run begins, naming the registration hash
//!   it runs under;
//! - `run_finished`: written when the run ends, with its exit status, cost
//!   counters and metric values.
//!
//! A run counts only if its experiment's registration appears earlier in
//! the file, carries an earlier or equal timestamp, and has the hash the run
//! names. [`summarize`] reports runs started against runs finished, so runs
//! that never logged a result stay visible.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::OpenOptions;
use std::io::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::json::Value;
use crate::sha256::hex_digest;
use crate::CostCounters;

/// Schema identifier written in every row.
pub const SCHEMA: &str = "spyres-exp-ledger/1";

/// Ledger file used when neither `--ledger` nor [`LEDGER_ENV`] is given.
pub const DEFAULT_LEDGER: &str = "spyres-exp-ledger.jsonl";

/// Environment variable naming the ledger file.
pub const LEDGER_ENV: &str = "SPYRES_LAB_LEDGER";

const REGISTRATION_KEYS: &[&str] = &[
    "arms",
    "author",
    "experiment",
    "hash",
    "hypothesis",
    "kill_criterion",
    "kind",
    "metrics",
    "registered_at",
    "schema",
    "writer",
];
const REQUEST_KEYS: &[&str] = &[
    "arms",
    "author",
    "experiment",
    "hypothesis",
    "kill_criterion",
    "metrics",
];
const STARTED_KEYS: &[&str] = &[
    "arm",
    "experiment",
    "git_commit",
    "kind",
    "recipe",
    "registration_hash",
    "run",
    "schema",
    "started_at",
    "writer",
];
const FINISHED_KEYS: &[&str] = &[
    "arm",
    "cost",
    "exit_status",
    "experiment",
    "finished_at",
    "kind",
    "metrics",
    "registration_hash",
    "run",
    "schema",
    "writer",
];
const NAMED_KEYS: &[&str] = &["description", "name"];

/// Writer tag recorded in rows written by this crate.
#[must_use]
pub fn writer_tag() -> String {
    format!("spyres-next-lab {}", crate::LAB_VERSION)
}

/// Resolves the ledger path: `cli` if given, else [`LEDGER_ENV`], else
/// [`DEFAULT_LEDGER`] in the current directory.
#[must_use]
pub fn resolve_path(cli: Option<&Path>) -> PathBuf {
    if let Some(p) = cli {
        return p.to_path_buf();
    }
    match std::env::var_os(LEDGER_ENV) {
        Some(p) if !p.is_empty() => PathBuf::from(p),
        _ => PathBuf::from(DEFAULT_LEDGER),
    }
}

// ---------------------------------------------------------------- time ----

/// Current UTC time as `YYYY-MM-DDTHH:MM:SS.ffffffZ`.
#[must_use]
pub fn utc_now() -> String {
    let d = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    format_utc(d.as_secs(), d.subsec_micros())
}

/// Formats seconds and microseconds since the Unix epoch as a ledger
/// timestamp (`YYYY-MM-DDTHH:MM:SS.ffffffZ`).
#[must_use]
pub fn format_utc(secs: u64, micros: u32) -> String {
    let days = i64::try_from(secs / 86_400).unwrap_or(i64::MAX);
    let rem = secs % 86_400;
    let (y, m, d) = civil_from_days(days);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.{micros:06}Z",
        rem / 3600,
        (rem / 60) % 60,
        rem % 60
    )
}

/// Days since 1970-01-01 to a proleptic Gregorian (year, month, day).
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// True when `s` has the ledger timestamp shape
/// `YYYY-MM-DDTHH:MM:SS.ffffffZ` with in-range fields. Timestamps of this
/// fixed width order chronologically as strings.
#[must_use]
pub fn is_timestamp(s: &str) -> bool {
    let b = s.as_bytes();
    if b.len() != 27 {
        return false;
    }
    let shape_ok = b.iter().enumerate().all(|(i, &c)| match i {
        4 | 7 => c == b'-',
        10 => c == b'T',
        13 | 16 => c == b':',
        19 => c == b'.',
        26 => c == b'Z',
        _ => c.is_ascii_digit(),
    });
    let num =
        |r: std::ops::Range<usize>| s[r].parse::<u32>().unwrap_or(u32::MAX);
    shape_ok
        && (1..=12).contains(&num(5..7))
        && (1..=31).contains(&num(8..10))
        && num(11..13) < 24
        && num(14..16) < 60
        && num(17..19) < 60
}

static RUN_COUNTER: AtomicU64 = AtomicU64::new(0);

/// A fresh run id, `run-<unix nanoseconds, hex>-<pid>-<counter>`.
#[must_use]
pub fn new_run_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let n = RUN_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("run-{nanos:x}-{}-{n}", std::process::id())
}

/// The `HEAD` commit of the git checkout at the current directory, if any.
#[must_use]
pub fn current_git_commit() -> Option<String> {
    let out = std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let sha = String::from_utf8(out.stdout).ok()?.trim().to_owned();
    (!sha.is_empty()).then_some(sha)
}

// --------------------------------------------------------------- rows ----

/// Work counters of a run keyed by counter name. The ledger stores counters
/// as an open map, so counters added to [`CostCounters`] need no schema
/// change.
pub type CostMap = BTreeMap<String, u64>;

/// The counters of `c` as a [`CostMap`], one entry per field.
///
/// The destructuring names every field, so a field added to
/// [`CostCounters`] stops this from compiling until it is listed here.
#[must_use]
pub fn cost_map(c: &CostCounters) -> CostMap {
    let CostCounters {
        steps,
        tries,
        iterations,
        zone_iterations,
        jacobians,
        factorizations,
        residuals,
        solves,
        provider_zones,
        burn_substeps,
    } = *c;
    [
        ("steps", steps),
        ("tries", tries),
        ("iterations", iterations),
        ("zone_iterations", zone_iterations),
        ("jacobians", jacobians),
        ("factorizations", factorizations),
        ("residuals", residuals),
        ("solves", solves),
        ("provider_zones", provider_zones),
        ("burn_substeps", burn_substeps),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect()
}

/// A named arm or metric with a one-line description.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Named {
    /// Identifier, unique within its list.
    pub name: String,
    /// What the arm runs, or what the metric measures and which way is
    /// better.
    pub description: String,
}

impl Named {
    /// Builds a named entry.
    #[must_use]
    pub fn new(name: &str, description: &str) -> Self {
        Self {
            name: name.to_owned(),
            description: description.to_owned(),
        }
    }

    fn to_value(&self) -> Value {
        obj([
            ("description", self.description.as_str().into()),
            ("name", self.name.as_str().into()),
        ])
    }
}

/// An experiment's pre-registration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Registration {
    /// Experiment id, unique within the ledger.
    pub experiment: String,
    /// The claim the experiment tests.
    pub hypothesis: String,
    /// Arms compared (at least one; names unique).
    pub arms: Vec<Named>,
    /// Metrics recorded (at least one; names unique). Run results may only
    /// report these.
    pub metrics: Vec<Named>,
    /// The result that stops the line of work.
    pub kill_criterion: String,
    /// Who registered the experiment.
    pub author: String,
    /// Registration time ([`is_timestamp`] format).
    pub registered_at: String,
}

impl Registration {
    /// The hashed fields as a JSON object (includes `schema`).
    fn hashed_value(&self) -> Value {
        obj([
            (
                "arms",
                Value::Array(self.arms.iter().map(Named::to_value).collect()),
            ),
            ("author", self.author.as_str().into()),
            ("experiment", self.experiment.as_str().into()),
            ("hypothesis", self.hypothesis.as_str().into()),
            ("kill_criterion", self.kill_criterion.as_str().into()),
            (
                "metrics",
                Value::Array(
                    self.metrics.iter().map(Named::to_value).collect(),
                ),
            ),
            ("registered_at", self.registered_at.as_str().into()),
            ("schema", SCHEMA.into()),
        ])
    }

    /// SHA-256 (lowercase hex) of the canonical JSON of `schema`,
    /// `experiment`, `hypothesis`, `arms`, `metrics`, `kill_criterion`,
    /// `author` and `registered_at`.
    #[must_use]
    pub fn hash(&self) -> String {
        // The hashed fields hold strings only, so the canonical form exists.
        let text = self.hashed_value().to_canonical().unwrap_or_default();
        hex_digest(text.as_bytes())
    }

    /// Checks the content rules: non-empty text fields, at least one arm
    /// and one metric, unique names, and a well-formed timestamp.
    ///
    /// # Errors
    ///
    /// Returns a message naming the first rule broken.
    pub fn check(&self) -> Result<(), String> {
        for (field, v) in [
            ("experiment", &self.experiment),
            ("hypothesis", &self.hypothesis),
            ("kill_criterion", &self.kill_criterion),
            ("author", &self.author),
        ] {
            if v.trim().is_empty() {
                return Err(format!("`{field}` is empty"));
            }
        }
        for (field, list) in [("arms", &self.arms), ("metrics", &self.metrics)]
        {
            if list.is_empty() {
                return Err(format!("`{field}` is empty"));
            }
            let mut seen = BTreeSet::new();
            for n in list {
                if n.name.trim().is_empty() {
                    return Err(format!("`{field}` has an empty name"));
                }
                if !seen.insert(n.name.as_str()) {
                    return Err(format!(
                        "`{field}` repeats the name `{}`",
                        n.name
                    ));
                }
            }
        }
        if !is_timestamp(&self.registered_at) {
            return Err("`registered_at` is not a ledger timestamp".to_owned());
        }
        Ok(())
    }

    /// Builds a registration from a request object holding exactly
    /// `experiment`, `hypothesis`, `arms`, `metrics`, `kill_criterion` and
    /// `author`, stamped with `registered_at`.
    ///
    /// # Errors
    ///
    /// Returns a message when the request has missing, extra or mistyped
    /// fields or breaks a rule of [`Registration::check`].
    pub fn from_request(
        request: &Value,
        registered_at: &str,
    ) -> Result<Self, String> {
        let m = request
            .as_object()
            .ok_or("registration request is not a JSON object")?;
        check_keys(m, REQUEST_KEYS)?;
        let reg = Self {
            experiment: get_str(m, "experiment")?,
            hypothesis: get_str(m, "hypothesis")?,
            arms: get_named_list(m, "arms")?,
            metrics: get_named_list(m, "metrics")?,
            kill_criterion: get_str(m, "kill_criterion")?,
            author: get_str(m, "author")?,
            registered_at: registered_at.to_owned(),
        };
        reg.check()?;
        Ok(reg)
    }
}

/// The record written when a run begins.
#[derive(Debug, Clone, PartialEq)]
pub struct RunStart {
    /// Experiment id.
    pub experiment: String,
    /// Hash of the registration this run runs under.
    pub registration_hash: String,
    /// Run id, unique within the ledger.
    pub run: String,
    /// Arm name.
    pub arm: String,
    /// Start time ([`is_timestamp`] format).
    pub started_at: String,
    /// Git commit of the code that runs, when known.
    pub git_commit: Option<String>,
    /// Recipe or settings of the run (any JSON value).
    pub recipe: Value,
}

impl RunStart {
    /// A run starting now, with a fresh run id and the current git commit.
    #[must_use]
    pub fn begin(
        experiment: &str,
        registration_hash: &str,
        arm: &str,
        recipe: Value,
    ) -> Self {
        Self {
            experiment: experiment.to_owned(),
            registration_hash: registration_hash.to_owned(),
            run: new_run_id(),
            arm: arm.to_owned(),
            started_at: utc_now(),
            git_commit: current_git_commit(),
            recipe,
        }
    }
}

/// How a run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExitStatus {
    /// The run completed and produced its metrics.
    Ok,
    /// The run stopped on an error.
    Failed,
    /// The run hit its time or step budget.
    Timeout,
    /// The run was killed from outside (signal, memory limit).
    Killed,
}

impl ExitStatus {
    /// The ledger spelling.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ExitStatus::Ok => "ok",
            ExitStatus::Failed => "failed",
            ExitStatus::Timeout => "timeout",
            ExitStatus::Killed => "killed",
        }
    }

    fn parse(s: &str) -> Option<Self> {
        match s {
            "ok" => Some(ExitStatus::Ok),
            "failed" => Some(ExitStatus::Failed),
            "timeout" => Some(ExitStatus::Timeout),
            "killed" => Some(ExitStatus::Killed),
            _ => None,
        }
    }
}

/// The record written when a run ends.
#[derive(Debug, Clone, PartialEq)]
pub struct RunEnd {
    /// Experiment id (as in the run start).
    pub experiment: String,
    /// Registration hash (as in the run start).
    pub registration_hash: String,
    /// Run id (as in the run start).
    pub run: String,
    /// Arm name (as in the run start).
    pub arm: String,
    /// End time ([`is_timestamp`] format).
    pub finished_at: String,
    /// How the run ended.
    pub exit_status: ExitStatus,
    /// Work counters keyed by counter name, when the run measured them.
    pub cost: Option<CostMap>,
    /// Metric values keyed by registered metric name.
    pub metrics: BTreeMap<String, Value>,
}

impl RunEnd {
    /// The end of `start`, finishing now.
    #[must_use]
    pub fn finish(
        start: &RunStart,
        exit_status: ExitStatus,
        cost: Option<CostMap>,
        metrics: BTreeMap<String, Value>,
    ) -> Self {
        Self {
            experiment: start.experiment.clone(),
            registration_hash: start.registration_hash.clone(),
            run: start.run.clone(),
            arm: start.arm.clone(),
            finished_at: utc_now(),
            exit_status,
            cost,
            metrics,
        }
    }
}

/// One ledger row.
#[derive(Debug, Clone, PartialEq)]
pub enum Row {
    /// A registration with the hash stored in the row (which may disagree
    /// with [`Registration::hash`] if the row was edited).
    Registration {
        /// The registered fields.
        registration: Registration,
        /// The `hash` field as written.
        hash: String,
    },
    /// A run start.
    RunStarted(RunStart),
    /// A run end.
    RunFinished(RunEnd),
}

impl Row {
    /// The experiment id the row belongs to.
    #[must_use]
    pub fn experiment(&self) -> &str {
        match self {
            Row::Registration { registration, .. } => &registration.experiment,
            Row::RunStarted(s) => &s.experiment,
            Row::RunFinished(e) => &e.experiment,
        }
    }

    /// The row as a JSON object, tagged with `writer`.
    #[must_use]
    pub fn to_value(&self, writer: &str) -> Value {
        let mut m = match self {
            Row::Registration { registration, hash } => {
                let Value::Object(mut m) = registration.hashed_value() else {
                    unreachable!("hashed_value builds an object")
                };
                m.insert("kind".into(), "registration".into());
                m.insert("hash".into(), hash.as_str().into());
                m
            }
            Row::RunStarted(s) => obj_map([
                ("kind", "run_started".into()),
                ("experiment", s.experiment.as_str().into()),
                ("registration_hash", s.registration_hash.as_str().into()),
                ("run", s.run.as_str().into()),
                ("arm", s.arm.as_str().into()),
                ("started_at", s.started_at.as_str().into()),
                (
                    "git_commit",
                    s.git_commit.as_deref().map_or(Value::Null, Value::from),
                ),
                ("recipe", s.recipe.clone()),
            ]),
            Row::RunFinished(e) => obj_map([
                ("kind", "run_finished".into()),
                ("experiment", e.experiment.as_str().into()),
                ("registration_hash", e.registration_hash.as_str().into()),
                ("run", e.run.as_str().into()),
                ("arm", e.arm.as_str().into()),
                ("finished_at", e.finished_at.as_str().into()),
                ("exit_status", e.exit_status.as_str().into()),
                ("cost", e.cost.as_ref().map_or(Value::Null, cost_to_value)),
                ("metrics", Value::Object(e.metrics.clone())),
            ]),
        };
        m.insert("schema".into(), SCHEMA.into());
        m.insert("writer".into(), writer.into());
        Value::Object(m)
    }

    /// Parses a row object, enforcing the exact key set of its kind.
    /// Returns the row and its `writer` tag.
    ///
    /// # Errors
    ///
    /// Returns a message for a wrong schema, unknown kind, missing or extra
    /// keys, mistyped fields or malformed timestamps and hashes.
    pub fn from_value(v: &Value) -> Result<(Self, String), String> {
        let m = v.as_object().ok_or("row is not a JSON object")?;
        if m.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
            return Err(format!("`schema` is not `{SCHEMA}`"));
        }
        let kind = get_str(m, "kind")?;
        let row = match kind.as_str() {
            "registration" => {
                check_keys(m, REGISTRATION_KEYS)?;
                let registration = Registration {
                    experiment: get_str(m, "experiment")?,
                    hypothesis: get_str(m, "hypothesis")?,
                    arms: get_named_list(m, "arms")?,
                    metrics: get_named_list(m, "metrics")?,
                    kill_criterion: get_str(m, "kill_criterion")?,
                    author: get_str(m, "author")?,
                    registered_at: get_str(m, "registered_at")?,
                };
                registration.check()?;
                Row::Registration {
                    registration,
                    hash: get_hash(m, "hash")?,
                }
            }
            "run_started" => {
                check_keys(m, STARTED_KEYS)?;
                let git_commit = match &m["git_commit"] {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    _ => {
                        return Err("`git_commit` is neither a string nor null"
                            .to_owned())
                    }
                };
                Row::RunStarted(RunStart {
                    experiment: get_str(m, "experiment")?,
                    registration_hash: get_hash(m, "registration_hash")?,
                    run: get_nonempty(m, "run")?,
                    arm: get_str(m, "arm")?,
                    started_at: get_time(m, "started_at")?,
                    git_commit,
                    recipe: m["recipe"].clone(),
                })
            }
            "run_finished" => {
                check_keys(m, FINISHED_KEYS)?;
                let status = get_str(m, "exit_status")?;
                let exit_status =
                    ExitStatus::parse(&status).ok_or_else(|| {
                        format!("unknown `exit_status` `{status}`")
                    })?;
                let cost = match &m["cost"] {
                    Value::Null => None,
                    c => Some(cost_from_value(c)?),
                };
                let metrics = m["metrics"]
                    .as_object()
                    .ok_or("`metrics` is not an object")?
                    .clone();
                Row::RunFinished(RunEnd {
                    experiment: get_str(m, "experiment")?,
                    registration_hash: get_hash(m, "registration_hash")?,
                    run: get_nonempty(m, "run")?,
                    arm: get_str(m, "arm")?,
                    finished_at: get_time(m, "finished_at")?,
                    exit_status,
                    cost,
                    metrics,
                })
            }
            other => return Err(format!("unknown `kind` `{other}`")),
        };
        Ok((row, get_str(m, "writer")?))
    }
}

fn obj_map<const N: usize>(
    pairs: [(&str, Value); N],
) -> BTreeMap<String, Value> {
    pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect()
}

fn obj<const N: usize>(pairs: [(&str, Value); N]) -> Value {
    Value::Object(obj_map(pairs))
}

fn int(x: u64) -> Value {
    // Counters beyond i64 cannot occur in practice; saturate rather than wrap.
    Value::Int(i64::try_from(x).unwrap_or(i64::MAX))
}

fn cost_to_value(c: &CostMap) -> Value {
    Value::Object(c.iter().map(|(k, v)| (k.clone(), int(*v))).collect())
}

fn cost_from_value(v: &Value) -> Result<CostMap, String> {
    let m = v
        .as_object()
        .ok_or("`cost` is neither an object nor null")?;
    m.iter()
        .map(|(k, v)| {
            if k.is_empty() {
                return Err("`cost` has an empty counter name".to_owned());
            }
            match v {
                Value::Int(i) => u64::try_from(*i)
                    .map(|n| (k.clone(), n))
                    .map_err(|_| format!("`cost.{k}` is negative")),
                _ => Err(format!("`cost.{k}` is not an integer")),
            }
        })
        .collect()
}

fn check_keys(
    m: &BTreeMap<String, Value>,
    expected: &[&str],
) -> Result<(), String> {
    if let Some(k) = expected.iter().find(|k| !m.contains_key(**k)) {
        return Err(format!("missing key `{k}`"));
    }
    if let Some(k) = m.keys().find(|k| !expected.contains(&k.as_str())) {
        return Err(format!("unknown key `{k}`"));
    }
    Ok(())
}

fn get_str(m: &BTreeMap<String, Value>, k: &str) -> Result<String, String> {
    m.get(k)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| format!("`{k}` is missing or not a string"))
}

fn get_nonempty(
    m: &BTreeMap<String, Value>,
    k: &str,
) -> Result<String, String> {
    let s = get_str(m, k)?;
    if s.is_empty() {
        return Err(format!("`{k}` is empty"));
    }
    Ok(s)
}

fn get_time(m: &BTreeMap<String, Value>, k: &str) -> Result<String, String> {
    let s = get_str(m, k)?;
    if !is_timestamp(&s) {
        return Err(format!("`{k}` is not a ledger timestamp"));
    }
    Ok(s)
}

fn get_hash(m: &BTreeMap<String, Value>, k: &str) -> Result<String, String> {
    let s = get_str(m, k)?;
    if s.len() != 64
        || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
    {
        return Err(format!("`{k}` is not 64 lowercase hex digits"));
    }
    Ok(s)
}

fn get_named_list(
    m: &BTreeMap<String, Value>,
    k: &str,
) -> Result<Vec<Named>, String> {
    let items = m
        .get(k)
        .and_then(Value::as_array)
        .ok_or_else(|| format!("`{k}` is not an array"))?;
    items
        .iter()
        .map(|item| {
            let o = item
                .as_object()
                .ok_or_else(|| format!("`{k}` entry is not an object"))?;
            check_keys(o, NAMED_KEYS)
                .map_err(|e| format!("`{k}` entry: {e}"))?;
            Ok(Named {
                name: get_str(o, "name")?,
                description: get_str(o, "description")?,
            })
        })
        .collect()
}

// -------------------------------------------------------------- reading ----

/// Parses ledger text into `(line number, row or error)`, skipping blank
/// lines. Line numbers start at 1.
#[must_use]
pub fn parse_lines(text: &str) -> Vec<(usize, Result<Row, String>)> {
    text.split('\n')
        .enumerate()
        .filter(|(_, line)| !line.trim_matches([' ', '\t', '\r']).is_empty())
        .map(|(i, line)| {
            let row = Value::parse(line)
                .map_err(|e| e.to_string())
                .and_then(|v| Row::from_value(&v))
                .map(|(row, _writer)| row);
            (i + 1, row)
        })
        .collect()
}

/// Counts for one experiment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExperimentSummary {
    /// Experiment id.
    pub experiment: String,
    /// Whether a valid registration exists anywhere in the ledger.
    pub registered: bool,
    /// Valid runs started.
    pub started: usize,
    /// Valid runs with a valid result.
    pub finished: usize,
    /// Valid runs started but with no result (`started - finished`).
    pub no_result: usize,
    /// Runs with any invalid row (late or missing registration, hash
    /// mismatch, unknown arm, unregistered metric, duplicate or unmatched
    /// rows).
    pub invalid: usize,
}

/// A problem found in one ledger line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    /// Line number (from 1).
    pub line: usize,
    /// What is wrong.
    pub message: String,
}

/// Summary of a whole ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Summary {
    /// Non-blank rows read.
    pub rows: usize,
    /// Per-experiment counts, in order of first appearance.
    pub experiments: Vec<ExperimentSummary>,
    /// Problems in line order. Malformed rows appear here only.
    pub problems: Vec<Problem>,
}

impl Summary {
    /// The summary as a plain-text table followed by the problem list.
    #[must_use]
    pub fn render(&self) -> String {
        use std::fmt::Write as _;
        let width = self
            .experiments
            .iter()
            .map(|e| e.experiment.len())
            .max()
            .unwrap_or(0)
            .max(10);
        let mut s = format!(
            "{:<width$}  registered  started  finished  no_result  invalid\n",
            "experiment"
        );
        for e in &self.experiments {
            let _ = writeln!(
                s,
                "{:<width$}  {:<10}  {:>7}  {:>8}  {:>9}  {:>7}",
                e.experiment,
                if e.registered { "yes" } else { "no" },
                e.started,
                e.finished,
                e.no_result,
                e.invalid
            );
        }
        let _ =
            writeln!(s, "{} rows, {} problems", self.rows, self.problems.len());
        for p in &self.problems {
            let _ = writeln!(s, "line {}: {}", p.line, p.message);
        }
        s
    }
}

struct RegInfo<'a> {
    line: usize,
    registration: &'a Registration,
    hash: String,
}

struct RunState<'a> {
    experiment: String,
    start: Option<&'a RunStart>,
    finished: bool,
    invalid: bool,
}

/// Summarizes ledger text, applying the validity rules of the schema.
#[must_use]
pub fn summarize(text: &str) -> Summary {
    let parsed = parse_lines(text);

    // Pass 1: the first registration with a matching hash, per experiment.
    let mut regs: BTreeMap<&str, RegInfo<'_>> = BTreeMap::new();
    for (line, row) in &parsed {
        if let Ok(Row::Registration { registration, hash }) = row {
            if *hash == registration.hash()
                && !regs.contains_key(registration.experiment.as_str())
            {
                regs.insert(
                    &registration.experiment,
                    RegInfo {
                        line: *line,
                        registration,
                        hash: hash.clone(),
                    },
                );
            }
        }
    }

    // Pass 2: judge every row in file order.
    let mut order: Vec<&str> = Vec::new();
    let mut runs: BTreeMap<&str, RunState<'_>> = BTreeMap::new();
    let mut problems = Vec::new();
    for (line, row) in &parsed {
        let row = match row {
            Ok(r) => r,
            Err(e) => {
                problems.push(Problem {
                    line: *line,
                    message: format!("malformed row: {e}"),
                });
                continue;
            }
        };
        if !order.contains(&row.experiment()) {
            order.push(row.experiment());
        }
        let verdict = judge(row, *line, &regs, &mut runs);
        if let Err(message) = verdict {
            problems.push(Problem {
                line: *line,
                message,
            });
        }
    }

    let experiments = order
        .iter()
        .map(|&exp| {
            let mut s = ExperimentSummary {
                experiment: exp.to_owned(),
                registered: regs.contains_key(exp),
                started: 0,
                finished: 0,
                no_result: 0,
                invalid: 0,
            };
            for st in runs.values().filter(|st| st.experiment == exp) {
                if st.invalid {
                    s.invalid += 1;
                } else if st.start.is_some() {
                    s.started += 1;
                    s.finished += usize::from(st.finished);
                }
            }
            s.no_result = s.started - s.finished;
            s
        })
        .collect();
    Summary {
        rows: parsed.len(),
        experiments,
        problems,
    }
}

/// Judges one well-formed row against the registrations and the runs seen
/// so far, updating the run's state.
fn judge<'a>(
    row: &'a Row,
    line: usize,
    regs: &BTreeMap<&str, RegInfo<'_>>,
    runs: &mut BTreeMap<&'a str, RunState<'a>>,
) -> Result<(), String> {
    match row {
        Row::Registration { registration, hash } => {
            if *hash != registration.hash() {
                Err("registration hash does not match its fields".to_owned())
            } else if regs.get(registration.experiment.as_str()).map(|r| r.line)
                != Some(line)
            {
                Err("duplicate registration of the experiment".to_owned())
            } else {
                Ok(())
            }
        }
        Row::RunStarted(s) => {
            let state = runs.entry(&s.run).or_insert_with(|| RunState {
                experiment: s.experiment.clone(),
                start: None,
                finished: false,
                invalid: false,
            });
            let v = if state.start.is_some() || state.invalid || state.finished
            {
                Err("duplicate run id".to_owned())
            } else {
                check_start(s, line, regs.get(s.experiment.as_str()))
            };
            match v {
                Ok(()) => state.start = Some(s),
                Err(_) => state.invalid = true,
            }
            v
        }
        Row::RunFinished(e) => {
            let state = runs.entry(&e.run).or_insert_with(|| RunState {
                experiment: e.experiment.clone(),
                start: None,
                finished: false,
                invalid: false,
            });
            let v = check_finish(e, state, regs.get(e.experiment.as_str()));
            match v {
                Ok(()) => state.finished = true,
                Err(_) => state.invalid = true,
            }
            v
        }
    }
}

fn check_start(
    s: &RunStart,
    line: usize,
    reg: Option<&RegInfo<'_>>,
) -> Result<(), String> {
    let reg = reg.ok_or("run of an unregistered experiment")?;
    if reg.line > line {
        return Err(
            "registration comes after the run start (late registration)"
                .to_owned(),
        );
    }
    if reg.registration.registered_at > s.started_at {
        return Err(
            "registration time is after the run start (late registration)"
                .to_owned(),
        );
    }
    if reg.hash != s.registration_hash {
        return Err("registration hash mismatch".to_owned());
    }
    if !reg.registration.arms.iter().any(|a| a.name == s.arm) {
        return Err(format!("unknown arm `{}`", s.arm));
    }
    Ok(())
}

fn check_finish(
    e: &RunEnd,
    state: &RunState<'_>,
    reg: Option<&RegInfo<'_>>,
) -> Result<(), String> {
    if state.invalid {
        return Err("result for an invalid run".to_owned());
    }
    let start = state.start.ok_or("result without a run start")?;
    if start.experiment != e.experiment
        || start.arm != e.arm
        || start.registration_hash != e.registration_hash
    {
        return Err("result does not match its run start".to_owned());
    }
    if e.finished_at < start.started_at {
        return Err("result predates its run start".to_owned());
    }
    if state.finished {
        return Err("duplicate result for the run".to_owned());
    }
    // A valid start implies a registration.
    let metrics = reg
        .map(|r| &r.registration.metrics)
        .ok_or("run of an unregistered experiment")?;
    if let Some(k) = e
        .metrics
        .keys()
        .find(|k| !metrics.iter().any(|m| &m.name == *k))
    {
        return Err(format!("unregistered metric `{k}`"));
    }
    Ok(())
}

// -------------------------------------------------------------- writing ----

/// Error from a ledger write.
#[derive(Debug)]
pub enum LedgerError {
    /// Reading or appending to the file failed.
    Io(io::Error),
    /// The row was refused.
    Invalid(String),
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LedgerError::Io(e) => write!(f, "ledger I/O error: {e}"),
            LedgerError::Invalid(m) => write!(f, "ledger row refused: {m}"),
        }
    }
}

impl std::error::Error for LedgerError {}

impl From<io::Error> for LedgerError {
    fn from(e: io::Error) -> Self {
        LedgerError::Io(e)
    }
}

/// An append-only ledger file.
#[derive(Debug, Clone)]
pub struct Ledger {
    path: PathBuf,
}

impl Ledger {
    /// A ledger at `path` (created on first write).
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// The ledger file path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The ledger text; an absent file reads as empty.
    ///
    /// # Errors
    ///
    /// Returns the I/O error for an unreadable file.
    pub fn read_text(&self) -> io::Result<String> {
        match std::fs::read_to_string(&self.path) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(String::new()),
            r => r,
        }
    }

    /// Summarizes the ledger.
    ///
    /// # Errors
    ///
    /// Returns the I/O error for an unreadable file.
    pub fn summary(&self) -> io::Result<Summary> {
        Ok(summarize(&self.read_text()?))
    }

    /// Appends `row` as one canonical line, with a single write call.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::Invalid`] when the row holds a non-finite
    /// float and [`LedgerError::Io`] when the append fails.
    pub fn append(&self, row: &Row) -> Result<(), LedgerError> {
        let mut line = row
            .to_value(&writer_tag())
            .to_canonical()
            .map_err(|e| LedgerError::Invalid(e.to_string()))?;
        line.push('\n');
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)?;
        f.write_all(line.as_bytes())?;
        Ok(())
    }

    /// Checks and appends a registration; returns its hash.
    ///
    /// # Errors
    ///
    /// Returns [`LedgerError::Invalid`] when the registration breaks a
    /// content rule or the experiment id already has a registration row.
    pub fn register(
        &self,
        registration: &Registration,
    ) -> Result<String, LedgerError> {
        registration.check().map_err(LedgerError::Invalid)?;
        let exists = parse_lines(&self.read_text()?).iter().any(|(_, r)| {
            matches!(r, Ok(Row::Registration { registration: old, .. })
                if old.experiment == registration.experiment)
        });
        if exists {
            return Err(LedgerError::Invalid(format!(
                "experiment `{}` is already registered",
                registration.experiment
            )));
        }
        let hash = registration.hash();
        self.append(&Row::Registration {
            registration: registration.clone(),
            hash: hash.clone(),
        })?;
        Ok(hash)
    }

    /// Appends a `run_started` row. The row is written even when the run is
    /// not valid under the schema, so that every run stays visible.
    ///
    /// # Errors
    ///
    /// See [`Ledger::append`].
    pub fn start_run(&self, start: &RunStart) -> Result<(), LedgerError> {
        self.append(&Row::RunStarted(start.clone()))
    }

    /// Appends a `run_finished` row.
    ///
    /// # Errors
    ///
    /// See [`Ledger::append`].
    pub fn finish_run(&self, end: &RunEnd) -> Result<(), LedgerError> {
        self.append(&Row::RunFinished(end.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::{format_utc, is_timestamp};

    #[test]
    fn timestamps_format_known_epochs_and_validate_shape() {
        assert_eq!(format_utc(0, 0), "1970-01-01T00:00:00.000000Z");
        // 2000-02-29T12:34:56Z is 951827696 s after the epoch.
        assert_eq!(format_utc(951_827_696, 7), "2000-02-29T12:34:56.000007Z");
        // 2026-12-24T00:00:00Z is 1798070400 s after the epoch.
        assert_eq!(format_utc(1_798_070_400, 0), "2026-12-24T00:00:00.000000Z");
        assert!(is_timestamp("2026-12-24T10:00:00.000000Z"));
        assert!(!is_timestamp("2026-12-24T10:00:00Z"));
        assert!(!is_timestamp("2026-13-24T10:00:00.000000Z"));
        assert!(!is_timestamp("2026-12-24 10:00:00.000000Z"));
    }
}
