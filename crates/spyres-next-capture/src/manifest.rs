// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-capture/1` snapshot manifest (`docs/design/capture-v1.md`).
//!
//! The Python capture command writes `manifest.toml`; this module reads the
//! fields the loader needs, checks the schema and the internal references,
//! and verifies every listed file against its size and SHA-256. Unknown
//! keys are allowed (they are descriptive); a missing or mistyped required
//! key is an error.

use std::path::Path;

use toml_edit::{DocumentMut, Item, Table};

use crate::error::CaptureError;
use crate::sha256::hash_file;
use crate::SCHEMA;

/// Source facilities a file can come from.
pub const FACILITIES: [&str; 7] = [
    "stepdump",
    "history",
    "photo",
    "model",
    "replay_tap",
    "log",
    "profile",
];

/// Quantities a snapshot can hold.
pub const QUANTITIES: [&str; 8] = [
    "start_state",
    "micro_inputs",
    "aux_outputs",
    "residual_initial",
    "solver_scalars",
    "jacobian",
    "burn_inputs",
    "age",
];

/// One file of the snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileEntry {
    /// Path relative to the snapshot directory (forward slashes).
    pub path: String,
    /// Role: `stepdump`, `history`, `artifact` or `engine_log`.
    pub role: String,
    /// Source facility, one of [`FACILITIES`].
    pub facility: String,
    /// Lowercase hexadecimal SHA-256.
    pub sha256: String,
    /// Size in bytes.
    pub bytes: u64,
}

/// Valid `state_point` tags recording where in a step a state was captured.
pub const STATE_POINTS: [&str; 3] =
    ["first_solver_call", "step_start", "step_end"];

/// Bundled pre-step starting model metadata (`[step_start]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepStart {
    /// Always `"step_start"`.
    pub state_point: String,
    /// First model number evolved from this starting model.
    pub model: u64,
    /// Path relative to the snapshot directory (must appear in `files`).
    pub path: String,
    /// Original file name from the case or trace directory.
    pub source_file: String,
}

/// Profile-derived end-of-step metadata (`[step_end]`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepEnd {
    /// Always `"step_end"`.
    pub state_point: String,
    /// Always `"profile"`.
    pub source: String,
    /// Floating-point format string emitted by the frozen engine.
    pub float_format: String,
    /// Significant decimal digits printed by `float_format`.
    pub significant_digits: u64,
    /// Always `true` (enforced on load).
    pub history_byte_identical: bool,
    /// SHA-256 of the profiled run's history output.
    pub history_sha256: String,
    /// SHA-256 of the un-profiled baseline run's history output.
    pub baseline_history_sha256: String,
    /// Precision caveat explaining decimal round-off of base-10 log columns.
    pub precision_note: String,
    /// Relative paths of profile files (each listed in `files`).
    pub files: Vec<String>,
}

/// One captured solver call.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotEntry {
    /// Star id.
    pub star: usize,
    /// Model number being computed.
    pub model: u64,
    /// 1-based solver call within the model.
    pub call: usize,
    /// Zone count of the call's records (0 when none were written).
    pub nz: usize,
    /// Time step of the call (s).
    pub dt_s: f64,
    /// Age at the start of the step (s), when known.
    pub age_start_s: Option<f64>,
    /// Quantities present, from [`QUANTITIES`].
    pub quantities: Vec<String>,
    /// Iterations with Jacobian blocks.
    pub jacobian_iterations: Vec<usize>,
    /// Where in the step this state was captured, when recorded.
    pub state_point: Option<String>,
    /// Path of the step dump holding the records.
    pub file: String,
}

impl SnapshotEntry {
    /// Whether `quantity` is present.
    #[must_use]
    pub fn has(&self, quantity: &str) -> bool {
        self.quantities.iter().any(|q| q == quantity)
    }
}

/// The parsed manifest.
#[derive(Debug, Clone, PartialEq)]
pub struct Manifest {
    /// Suite (`star`, `binary`, `astero`).
    pub suite: String,
    /// Case name.
    pub case: String,
    /// 1-based part (solver stage) of the case.
    pub part: usize,
    /// Frozen engine name (`mesa-26.4.1`).
    pub engine: String,
    /// Frozen engine version.
    pub engine_version: String,
    /// Zone ordering (`surface-first`).
    pub zone_order: String,
    /// Species names in network order, when known.
    pub species_names: Vec<String>,
    /// Files of the snapshot.
    pub files: Vec<FileEntry>,
    /// Captured solver calls.
    pub snapshots: Vec<SnapshotEntry>,
    /// Bundled pre-step starting model, when captured.
    pub step_start: Option<StepStart>,
    /// Reason a non-shipped starting model was not bundled, when recorded.
    pub step_start_missing: Option<String>,
    /// Profile-derived end-of-step metadata, when captured.
    pub step_end: Option<StepEnd>,
}

fn err(msg: impl Into<String>) -> CaptureError {
    CaptureError::Manifest(msg.into())
}

fn table<'a>(parent: &'a Table, key: &str) -> Result<&'a Table, CaptureError> {
    parent
        .get(key)
        .and_then(Item::as_table)
        .ok_or_else(|| err(format!("missing table [{key}]")))
}

fn string(t: &Table, key: &str, ctx: &str) -> Result<String, CaptureError> {
    t.get(key)
        .and_then(Item::as_str)
        .map(str::to_owned)
        .ok_or_else(|| err(format!("{ctx}.{key} must be a string")))
}

fn boolean(t: &Table, key: &str, ctx: &str) -> Result<bool, CaptureError> {
    t.get(key)
        .and_then(Item::as_bool)
        .ok_or_else(|| err(format!("{ctx}.{key} must be a bool")))
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn integer(t: &Table, key: &str, ctx: &str) -> Result<i64, CaptureError> {
    t.get(key)
        .and_then(Item::as_integer)
        .ok_or_else(|| err(format!("{ctx}.{key} must be an integer")))
}

fn unsigned<T: TryFrom<i64>>(
    t: &Table,
    key: &str,
    ctx: &str,
) -> Result<T, CaptureError> {
    T::try_from(integer(t, key, ctx)?)
        .map_err(|_| err(format!("{ctx}.{key} out of range")))
}

fn float(t: &Table, key: &str, ctx: &str) -> Result<f64, CaptureError> {
    t.get(key)
        .and_then(Item::as_float)
        .ok_or_else(|| err(format!("{ctx}.{key} must be a float")))
}

fn strings(
    t: &Table,
    key: &str,
    ctx: &str,
) -> Result<Vec<String>, CaptureError> {
    let arr = t
        .get(key)
        .and_then(Item::as_array)
        .ok_or_else(|| err(format!("{ctx}.{key} must be an array")))?;
    arr.iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| err(format!("{ctx}.{key} holds a non-string")))
        })
        .collect()
}

fn integers(
    t: &Table,
    key: &str,
    ctx: &str,
) -> Result<Vec<usize>, CaptureError> {
    let arr = t
        .get(key)
        .and_then(Item::as_array)
        .ok_or_else(|| err(format!("{ctx}.{key} must be an array")))?;
    arr.iter()
        .map(|v| {
            v.as_integer()
                .and_then(|i| usize::try_from(i).ok())
                .ok_or_else(|| err(format!("{ctx}.{key} holds a non-index")))
        })
        .collect()
}

impl FileEntry {
    fn parse(t: &Table) -> Result<Self, CaptureError> {
        let f = Self {
            path: string(t, "path", "files")?,
            role: string(t, "role", "files")?,
            facility: string(t, "facility", "files")?,
            sha256: string(t, "sha256", "files")?,
            bytes: unsigned(t, "bytes", "files")?,
        };
        if !FACILITIES.contains(&f.facility.as_str()) {
            return Err(err(format!("unknown facility {:?}", f.facility)));
        }
        if !is_sha256(&f.sha256) {
            return Err(err(format!("{}: malformed sha256", f.path)));
        }
        if f.path.starts_with('/') || f.path.split('/').any(|p| p == "..") {
            return Err(err(format!("{}: path leaves the snapshot", f.path)));
        }
        Ok(f)
    }
}

impl SnapshotEntry {
    fn parse(t: &Table) -> Result<Self, CaptureError> {
        let ctx = "snapshots";
        let s = Self {
            star: unsigned(t, "star", ctx)?,
            model: unsigned(t, "model", ctx)?,
            call: unsigned(t, "call", ctx)?,
            nz: unsigned(t, "nz", ctx)?,
            dt_s: float(t, "dt_s", ctx)?,
            age_start_s: match t.get("age_start_s") {
                None => None,
                Some(_) => Some(float(t, "age_start_s", ctx)?),
            },
            quantities: strings(t, "quantities", ctx)?,
            jacobian_iterations: integers(t, "jacobian_iterations", ctx)?,
            state_point: if t.get("state_point").is_some() {
                let sp = string(t, "state_point", ctx)?;
                if !STATE_POINTS.contains(&sp.as_str()) {
                    return Err(err(format!("invalid state_point {sp:?}")));
                }
                Some(sp)
            } else {
                None
            },
            file: string(t, "file", ctx)?,
        };
        if let Some(q) = s
            .quantities
            .iter()
            .find(|q| !QUANTITIES.contains(&q.as_str()))
        {
            return Err(err(format!("unknown quantity {q:?}")));
        }
        Ok(s)
    }
}

impl StepStart {
    fn parse(t: &Table, files: &[FileEntry]) -> Result<Self, CaptureError> {
        let sp = string(t, "state_point", "step_start")?;
        if sp != "step_start" {
            return Err(err(format!(
                "step_start.state_point {sp:?}, expected \"step_start\""
            )));
        }
        let path = string(t, "path", "step_start")?;
        if !files.iter().any(|f| f.path == path) {
            return Err(err(format!(
                "step_start.path {path:?} is not listed in files"
            )));
        }
        Ok(Self {
            state_point: sp,
            model: unsigned(t, "model", "step_start")?,
            path,
            source_file: string(t, "source_file", "step_start")?,
        })
    }
}

impl StepEnd {
    fn parse(t: &Table, files: &[FileEntry]) -> Result<Self, CaptureError> {
        let ctx = "step_end";
        let sp = string(t, "state_point", ctx)?;
        if sp != "step_end" {
            return Err(err(format!(
                "step_end.state_point {sp:?}, expected \"step_end\""
            )));
        }
        let source = string(t, "source", ctx)?;
        if source != "profile" {
            return Err(err(format!(
                "step_end.source {source:?}, expected \"profile\""
            )));
        }
        let float_format = string(t, "float_format", ctx)?;
        if float_format.trim().is_empty() {
            return Err(err(
                "step_end.float_format must be a non-empty string",
            ));
        }
        let significant_digits: u64 = unsigned(t, "significant_digits", ctx)?;
        if significant_digits < 1 {
            return Err(err("step_end.significant_digits must be >= 1"));
        }
        let history_byte_identical = boolean(t, "history_byte_identical", ctx)?;
        if !history_byte_identical {
            return Err(err("step_end.history_byte_identical must be true"));
        }
        let history_sha256 = string(t, "history_sha256", ctx)?;
        let baseline_history_sha256 =
            string(t, "baseline_history_sha256", ctx)?;
        if !is_sha256(&history_sha256) {
            return Err(err("step_end.history_sha256: malformed sha256"));
        }
        if !is_sha256(&baseline_history_sha256) {
            return Err(err(
                "step_end.baseline_history_sha256: malformed sha256",
            ));
        }
        if history_sha256 != baseline_history_sha256 {
            return Err(err(
                "step_end.history_sha256 must equal baseline_history_sha256",
            ));
        }
        let precision_note = string(t, "precision_note", ctx)?;
        if precision_note.trim().is_empty() {
            return Err(err(
                "step_end.precision_note must be a non-empty string",
            ));
        }
        let se_files = strings(t, "files", ctx)?;
        if se_files.is_empty() {
            return Err(err("step_end.files must be non-empty"));
        }
        for rel in &se_files {
            if !files.iter().any(|f| &f.path == rel) {
                return Err(err(format!(
                    "step_end.files entry {rel:?} is not listed in files"
                )));
            }
        }
        Ok(Self {
            state_point: sp,
            source,
            float_format,
            significant_digits,
            history_byte_identical,
            history_sha256,
            baseline_history_sha256,
            precision_note,
            files: se_files,
        })
    }
}

fn parse_step_start_fields(
    root: &Table,
    files: &[FileEntry],
) -> Result<(Option<StepStart>, Option<String>), CaptureError> {
    let step_start = match root.get("step_start") {
        None => None,
        Some(item) => {
            let st = item
                .as_table()
                .ok_or_else(|| err("step_start must be a table"))?;
            Some(StepStart::parse(st, files)?)
        }
    };
    let step_start_missing = if root.get("step_start_missing").is_some() {
        let ssm = string(root, "step_start_missing", "manifest")?;
        if ssm.trim().is_empty() {
            return Err(err(
                "manifest.step_start_missing must be a non-empty string",
            ));
        }
        Some(ssm)
    } else {
        None
    };
    if step_start.is_some() && step_start_missing.is_some() {
        return Err(err(
            "manifest cannot define both step_start and step_start_missing",
        ));
    }
    Ok((step_start, step_start_missing))
}

impl Manifest {
    /// Parses manifest text.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Manifest`] for invalid TOML, a wrong schema,
    /// a missing or mistyped key, an unknown facility or quantity, a
    /// duplicate file or snapshot, or a snapshot naming an unlisted file.
    pub fn parse(text: &str) -> Result<Self, CaptureError> {
        let doc: DocumentMut = text
            .parse()
            .map_err(|e: toml_edit::TomlError| err(e.to_string()))?;
        let root = doc.as_table();
        let schema = string(root, "schema", "manifest")?;
        if schema != SCHEMA {
            return Err(err(format!("schema {schema:?}, expected {SCHEMA:?}")));
        }
        let case = table(root, "case")?;
        let engine = table(root, "engine")?;
        let conv = table(root, "conventions")?;
        let layout = table(root, "layout")?;
        let mut files = Vec::new();
        if let Some(item) = root.get("files") {
            let arr = item
                .as_array_of_tables()
                .ok_or_else(|| err("files must be an array of tables"))?;
            for t in arr {
                let f = FileEntry::parse(t)?;
                if files.iter().any(|g: &FileEntry| g.path == f.path) {
                    return Err(err(format!("{}: listed twice", f.path)));
                }
                files.push(f);
            }
        }
        let mut snapshots = Vec::new();
        if let Some(item) = root.get("snapshots") {
            let arr = item
                .as_array_of_tables()
                .ok_or_else(|| err("snapshots must be an array of tables"))?;
            for t in arr {
                let s = SnapshotEntry::parse(t)?;
                if !files
                    .iter()
                    .any(|f| f.path == s.file && f.role == "stepdump")
                {
                    return Err(err(format!(
                        "snapshot of model {} names unlisted step dump {}",
                        s.model, s.file
                    )));
                }
                if snapshots.iter().any(|o: &SnapshotEntry| {
                    o.star == s.star && o.model == s.model && o.call == s.call
                }) {
                    return Err(err(format!(
                        "snapshot star {} model {} call {} listed twice",
                        s.star, s.model, s.call
                    )));
                }
                snapshots.push(s);
            }
        }
        let (step_start, step_start_missing) =
            parse_step_start_fields(root, &files)?;
        let step_end = match root.get("step_end") {
            None => None,
            Some(item) => {
                let st = item
                    .as_table()
                    .ok_or_else(|| err("step_end must be a table"))?;
                Some(StepEnd::parse(st, &files)?)
            }
        };
        Ok(Self {
            suite: string(case, "suite", "case")?,
            case: string(case, "case", "case")?,
            part: unsigned(case, "part", "case")?,
            engine: string(engine, "name", "engine")?,
            engine_version: string(engine, "version", "engine")?,
            zone_order: string(conv, "zone_order", "conventions")?,
            species_names: strings(layout, "species_names", "layout")?,
            files,
            snapshots,
            step_start,
            step_start_missing,
            step_end,
        })
    }

    /// Reads and parses `dir/manifest.toml`.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Io`] when the file cannot be read, otherwise
    /// as for [`Manifest::parse`].
    pub fn read(dir: &Path) -> Result<Self, CaptureError> {
        let path = dir.join("manifest.toml");
        let text =
            std::fs::read_to_string(&path).map_err(|e| CaptureError::Io {
                path: path.display().to_string(),
                message: e.to_string(),
            })?;
        Self::parse(&text)
    }

    /// Checks every listed file under `dir` against its size and SHA-256.
    ///
    /// # Errors
    ///
    /// Returns [`CaptureError::Io`] for an unreadable file and
    /// [`CaptureError::HashMismatch`] for a changed one.
    pub fn verify(&self, dir: &Path) -> Result<(), CaptureError> {
        for f in &self.files {
            let (digest, bytes) = hash_file(&dir.join(&f.path))?;
            if digest != f.sha256 || bytes != f.bytes {
                return Err(CaptureError::HashMismatch {
                    path: f.path.clone(),
                    expected: format!("{} ({} bytes)", f.sha256, f.bytes),
                    actual: format!("{digest} ({bytes} bytes)"),
                });
            }
        }
        Ok(())
    }

    /// The snapshot entry of `(star, model, call)`.
    #[must_use]
    pub fn snapshot(
        &self,
        star: usize,
        model: u64,
        call: usize,
    ) -> Option<&SnapshotEntry> {
        self.snapshots
            .iter()
            .find(|s| s.star == star && s.model == model && s.call == call)
    }
}
