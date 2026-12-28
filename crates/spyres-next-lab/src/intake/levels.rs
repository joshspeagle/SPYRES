// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake finding levels (`#2432` item 1b):
//! - **ERROR** (stops the run unless bypassed by an accepted `CFG_*`
//!   identifier or `live_dangerously`): undeclared replacement (same file
//!   with different values OR layered `read_extra_*_inlist` replacement) and
//!   unsupported settings. Unknown settings, wrong types, missing files, bad
//!   subscripts, and null assignments remain hard non-bypassable errors in
//!   [`super::read`].
//! - **WARNING** (clear and applied): bypassed errors, declared overrides,
//!   settings whose switch is off, departures.
//! - **NOTE**: equal duplicate values (Fortran equality via
//!   [`super::read::same`]).

use std::collections::{BTreeSet, HashMap};
use std::fmt::{self, Write as _};

use spyres_schema::ControlValue;

use super::read::{self, Entry};

/// Severity level for intake findings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    /// Informational note (e.g. equal duplicate assignment).
    Note,
    /// Clear, applied replacement/override or downgraded bypassable error.
    Warning,
    /// Stops the run unless bypassed by an accepted `CFG_*` identifier or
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

/// Finding identifier for two different values of the same setting in one
/// file.
pub const FINDING_REPLACEMENT_SAME_FILE: &str = "CFG_REPLACEMENT_SAME_FILE";

/// Finding identifier for a layered replacement across `read_extra_*_inlist`
/// files (in MESA's reading order, the included file is read later and wins).
pub const FINDING_REPLACEMENT_LAYERED: &str = "CFG_REPLACEMENT_LAYERED";

/// Finding identifier for two equal assignments of the same setting.
pub const FINDING_DUPLICATE_SAME: &str = "CFG_DUPLICATE_SAME";

/// Finding identifier for an unsupported setting (`Class::Refused`).
pub const FINDING_UNSUPPORTED: &str = "CFG_UNSUPPORTED";

/// Finding identifier for a declared replacement entry matching no live
/// finding.
pub const FINDING_REPLACEMENT_STALE: &str = "CFG_REPLACEMENT_STALE";

/// One declared replacement entry matching a live [`ReplacementFinding`] on
/// all eight identity fields plus `header`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct DeclaredReplacement {
    /// Header file basename (e.g. `"inlist_timing_header"`).
    pub header: String,
    /// Stable finding ID (`CFG_REPLACEMENT_SAME_FILE` or
    /// `CFG_REPLACEMENT_LAYERED`).
    pub finding_id: String,
    /// Namelist group.
    pub group: String,
    /// Lower-case member name (with `(k)` for array elements).
    pub name: String,
    /// Earlier `file:line`.
    pub old_loc: String,
    /// Earlier formatted value.
    pub old_value: String,
    /// Later `file:line`.
    pub new_loc: String,
    /// Later formatted value.
    pub new_value: String,
    /// Winning `file:line`.
    pub winner: String,
}

impl DeclaredReplacement {
    /// Builds a [`DeclaredReplacement`] from a live [`ReplacementFinding`].
    #[must_use]
    pub fn from_finding(header_name: &str, f: &ReplacementFinding) -> Self {
        Self {
            header: header_name.to_owned(),
            finding_id: f.finding_id.to_owned(),
            group: f.group.to_owned(),
            name: f.name.clone(),
            old_loc: f.old_loc.clone(),
            old_value: f.old_value.clone(),
            new_loc: f.new_loc.clone(),
            new_value: f.new_value.clone(),
            winner: f.winner.clone(),
        }
    }

    fn matches(&self, header_name: &str, f: &ReplacementFinding) -> bool {
        self.header == header_name
            && self.finding_id == f.finding_id
            && self.group == f.group
            && self.name == f.name
            && self.old_loc == f.old_loc
            && self.old_value == f.old_value
            && self.new_loc == f.new_loc
            && self.new_value == f.new_value
            && self.winner == f.winner
    }
}

/// Loaded per-case replacement declaration table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplacementDeclaration {
    /// Human-readable source label (path or repo-relative path).
    pub source_label: String,
    /// Declared replacement entries.
    pub entries: Vec<DeclaredReplacement>,
}

fn toml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn toml_unquote(raw: &str) -> Result<String, String> {
    let s = raw.trim();
    if let Some(inner) = s.strip_prefix('\'').and_then(|t| t.strip_suffix('\''))
    {
        return Ok(inner.to_owned());
    }
    let Some(inner) = s.strip_prefix('"').and_then(|t| t.strip_suffix('"'))
    else {
        return Err(format!("expected quoted string, got {s}"));
    };
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(format!("unsupported escape \\{other}"));
                }
                None => return Err("dangling escape".to_owned()),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

/// Formats `entries` into deterministic `[[replacement]]` TOML blocks sorted
/// by all identity fields.
#[must_use]
pub fn format_replacement_declaration(
    entries: &[DeclaredReplacement],
) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut out = String::new();
    for (i, e) in sorted.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        let _ = writeln!(out, "[[replacement]]");
        let _ = writeln!(out, "header = {}", toml_quote(&e.header));
        let _ = writeln!(out, "finding_id = {}", toml_quote(&e.finding_id));
        let _ = writeln!(out, "group = {}", toml_quote(&e.group));
        let _ = writeln!(out, "name = {}", toml_quote(&e.name));
        let _ = writeln!(out, "old_loc = {}", toml_quote(&e.old_loc));
        let _ = writeln!(out, "old_value = {}", toml_quote(&e.old_value));
        let _ = writeln!(out, "new_loc = {}", toml_quote(&e.new_loc));
        let _ = writeln!(out, "new_value = {}", toml_quote(&e.new_value));
        let _ = writeln!(out, "winner = {}", toml_quote(&e.winner));
    }
    out
}

/// Parses a `[[replacement]]` TOML file produced by
/// [`format_replacement_declaration`].
///
/// # Errors
/// Returns an error string on unknown keys, missing required fields, or bad
/// TOML string quoting.
pub fn parse_replacement_declaration(
    text: &str,
    source_label: String,
) -> Result<ReplacementDeclaration, String> {
    let mut entries = Vec::new();
    let mut cur: Option<std::collections::BTreeMap<String, String>> = None;
    let flush = |cur: &mut Option<
        std::collections::BTreeMap<String, String>,
    >,
                 out: &mut Vec<DeclaredReplacement>|
     -> Result<(), String> {
        let Some(mut map) = cur.take() else {
            return Ok(());
        };
        let mut take = |k: &str| {
            map.remove(k)
                .ok_or_else(|| format!("{source_label}: missing field `{k}`"))
        };
        let entry = DeclaredReplacement {
            header: take("header")?,
            finding_id: take("finding_id")?,
            group: take("group")?,
            name: take("name")?,
            old_loc: take("old_loc")?,
            old_value: take("old_value")?,
            new_loc: take("new_loc")?,
            new_value: take("new_value")?,
            winner: take("winner")?,
        };
        if let Some((extra, _)) = map.into_iter().next() {
            return Err(format!("{source_label}: unknown field `{extra}`"));
        }
        out.push(entry);
        Ok(())
    };
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[replacement]]" {
            flush(&mut cur, &mut entries)?;
            cur = Some(std::collections::BTreeMap::new());
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!(
                "{source_label}:{}: expected `key = value`",
                idx + 1
            ));
        };
        let Some(map) = cur.as_mut() else {
            return Err(format!(
                "{source_label}:{}: key outside `[[replacement]]` block",
                idx + 1
            ));
        };
        let key = k.trim();
        let val = toml_unquote(v)
            .map_err(|e| format!("{source_label}:{}: {e}", idx + 1))?;
        map.insert(key.to_owned(), val);
    }
    flush(&mut cur, &mut entries)?;
    Ok(ReplacementDeclaration {
        source_label,
        entries,
    })
}

fn suite_and_case(header: &std::path::Path) -> Option<(&'static str, String)> {
    let comps: Vec<String> = header
        .components()
        .map(|c| c.as_os_str().to_string_lossy().into_owned())
        .collect();
    for i in 0..comps.len().saturating_sub(2) {
        let suite = match comps[i].as_str() {
            "star" => "star",
            "binary" => "binary",
            "astero" => "astero",
            _ => continue,
        };
        if comps[i + 1] == "test_suite" && i + 2 < comps.len() {
            return Some((suite, comps[i + 2].clone()));
        }
    }
    None
}

/// Loads the per-case replacement declaration for `header`, if one exists.
///
/// Search order:
/// 1. `STAR_REPLACEMENTS_FILE` env var (if set);
/// 2. `header.parent()/spyres_replacements.toml`;
/// 3. `STAR_REPLACEMENTS_DIR/<suite>/<case>.toml` (only when
///    `STAR_REPLACEMENTS_DIR` is explicitly set and `header` sits under
///    `.../<suite>/test_suite/<case>/...`).
///
/// # Errors
/// Returns an error string when a found file fails to read or parse.
pub fn load_case_replacement_declaration(
    header: &std::path::Path,
) -> Result<Option<ReplacementDeclaration>, String> {
    let explicit_file = std::env::var_os("STAR_REPLACEMENTS_FILE")
        .map(std::path::PathBuf::from);
    let explicit_dir =
        std::env::var_os("STAR_REPLACEMENTS_DIR").map(std::path::PathBuf::from);
    load_case_replacement_declaration_with_override(
        header,
        explicit_file.as_deref(),
        explicit_dir.as_deref(),
    )
}

/// Loads the per-case replacement declaration for `header` using explicit
/// override paths instead of reading environment variables.
///
/// Search order:
/// 1. `explicit_file` (when `Some`);
/// 2. `header.parent()/spyres_replacements.toml`;
/// 3. `explicit_dir/<suite>/<case>.toml` (when `Some` and `header` sits under
///    `.../<suite>/test_suite/<case>/...`).
///
/// # Errors
/// Returns an error string when a found file fails to read or parse.
pub fn load_case_replacement_declaration_with_override(
    header: &std::path::Path,
    explicit_file: Option<&std::path::Path>,
    explicit_dir: Option<&std::path::Path>,
) -> Result<Option<ReplacementDeclaration>, String> {
    if let Some(p) = explicit_file {
        let label = p.display().to_string();
        let text =
            std::fs::read_to_string(p).map_err(|e| format!("{label}: {e}"))?;
        return parse_replacement_declaration(&text, label).map(Some);
    }
    if let Some(parent) = header.parent() {
        let local = parent.join("spyres_replacements.toml");
        if local.is_file() {
            let label = local.display().to_string();
            let text = std::fs::read_to_string(&local)
                .map_err(|e| format!("{label}: {e}"))?;
            return parse_replacement_declaration(&text, label).map(Some);
        }
    }
    if let Some(dir) = explicit_dir {
        if let Some((suite, case)) = suite_and_case(header) {
            let p = dir.join(suite).join(format!("{case}.toml"));
            if p.is_file() {
                let label = p.display().to_string();
                let text = std::fs::read_to_string(&p)
                    .map_err(|e| format!("{label}: {e}"))?;
                return parse_replacement_declaration(&text, label).map(Some);
            }
        }
    }
    Ok(None)
}

/// Formats the single command that writes a replacement declaration for the
/// case containing `header`.
#[must_use]
pub fn declare_command_for(header: &std::path::Path) -> String {
    let dir = header
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    format!("spyres-lab declare-replacements {}", dir.display())
}

/// Formats the `run.txt` line recording the loaded replacement declaration
/// file and entry count.
#[must_use]
pub fn format_declaration_line(decl: &ReplacementDeclaration) -> String {
    format!(
        "replacement declarations: {} ({} entries)",
        decl.source_label,
        decl.entries.len()
    )
}

/// One duplicate or replacement found in MESA's exact reading order.
#[derive(Debug, Clone, PartialEq)]
pub struct ReplacementFinding {
    /// Stable identifier (`CFG_REPLACEMENT_SAME_FILE`,
    /// `CFG_REPLACEMENT_LAYERED`, or `CFG_DUPLICATE_SAME`).
    pub finding_id: &'static str,
    /// `ERROR` when values differ, `NOTE` when equal.
    pub severity: Severity,
    /// Whether `live_dangerously` or an accepted `finding_id` may downgrade
    /// this finding to a `WARNING`.
    pub bypassable: bool,
    /// Namelist group (`"star_job"`, `"controls"`, `"kap"`, `"eos"`).
    pub group: &'static str,
    /// Member name, lower case, with `(k)` for array elements.
    pub name: String,
    /// Earlier value formatted for display.
    pub old_value: String,
    /// Earlier `file:line`.
    pub old_loc: String,
    /// Later (replacing) value formatted for display.
    pub new_value: String,
    /// Later `file:line`.
    pub new_loc: String,
    /// Winning `file:line` (in MESA, later entries — including included files
    /// read after the including file — win).
    pub winner: String,
    /// `true` when both assignments come from the same file.
    pub same_file: bool,
}

impl fmt::Display for ReplacementFinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.severity == Severity::Note {
            write!(
                f,
                "{} [{}]: &{} {}: {} ({}) repeated with equal value at {} ({})",
                self.severity,
                self.finding_id,
                self.group,
                self.name,
                self.old_loc,
                self.old_value,
                self.new_loc,
                self.new_value
            )
        } else {
            write!(
                f,
                "{} [{}]: &{} {}: {} ({}) replaced by {} ({}) [winner: {}]",
                self.severity,
                self.finding_id,
                self.group,
                self.name,
                self.old_loc,
                self.old_value,
                self.new_loc,
                self.new_value,
                self.winner
            )
        }
    }
}

/// Bypass policy controlling whether bypassable intake `ERROR`s downgrade to
/// `WARNING`s. Unknown settings, wrong types, missing files, bad subscripts,
/// and null assignments fail inside [`read`] before policy is consulted and
/// cannot be bypassed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Policy {
    /// Accepted `CFG_*` finding identifiers (recommended narrow bypass).
    pub accept_ids: BTreeSet<String>,
    /// Global bypass flag (`STAR_LIVE_DANGEROUSLY=1`), downgrading every
    /// bypassable `ERROR` to a `WARNING` printed at start and end and saved in
    /// `run.txt`.
    pub live_dangerously: bool,
}

fn format_value(v: &ControlValue) -> String {
    match v {
        ControlValue::Integer(i) => i.to_string(),
        ControlValue::Float(x) => format!("{x:e}"),
        ControlValue::Logical(b) => {
            if *b {
                ".true.".to_owned()
            } else {
                ".false.".to_owned()
            }
        }
        ControlValue::String(s) => format!("'{s}'"),
    }
}

fn is_include_plumbing(group: &str, name: &str) -> bool {
    name == format!("read_extra_{group}_inlist")
        || name == format!("extra_{group}_inlist_name")
}

/// Scans `entries` in MESA's exact reading order and reports every duplicate
/// or replacement. Equal values yield `NOTE` (`CFG_DUPLICATE_SAME`);
/// differing values yield `ERROR` (`CFG_REPLACEMENT_SAME_FILE` or
/// `CFG_REPLACEMENT_LAYERED`), with the later entry winning (MESA reads an
/// included file after the file that includes it).
#[must_use]
pub fn find_replacements(entries: &[Entry]) -> Vec<ReplacementFinding> {
    let mut prev: HashMap<(&'static str, String, usize), &Entry> =
        HashMap::new();
    let mut out = Vec::new();
    for e in entries {
        if is_include_plumbing(e.group, &e.name) {
            continue;
        }
        let elem = e.subscript.unwrap_or(1);
        let key = (e.group, e.name.clone(), elem);
        let display_name = match e.subscript {
            Some(k) => format!("{}({k})", e.name),
            None => e.name.clone(),
        };
        if let Some(old) = prev.insert(key, e) {
            let old_loc = read::source(old);
            let new_loc = read::source(e);
            let old_value = format_value(&old.value);
            let new_value = format_value(&e.value);
            let same_file = old.file == e.file;
            if read::same(&old.value, &e.value) {
                out.push(ReplacementFinding {
                    finding_id: FINDING_DUPLICATE_SAME,
                    severity: Severity::Note,
                    bypassable: false,
                    group: e.group,
                    name: display_name,
                    old_value,
                    old_loc,
                    new_value,
                    new_loc: new_loc.clone(),
                    winner: new_loc,
                    same_file,
                });
            } else {
                out.push(ReplacementFinding {
                    finding_id: if same_file {
                        FINDING_REPLACEMENT_SAME_FILE
                    } else {
                        FINDING_REPLACEMENT_LAYERED
                    },
                    severity: Severity::Error,
                    bypassable: true,
                    group: e.group,
                    name: display_name,
                    old_value,
                    old_loc,
                    new_value,
                    new_loc: new_loc.clone(),
                    winner: new_loc,
                    same_file,
                });
            }
        }
    }
    out
}

/// Applies `policy` (and optional per-case `decl` matched against
/// `header_name`) to `findings`, returning `(warnings, errors)`. Equal
/// duplicates (`Severity::Note`) produce neither warnings nor errors.
/// Stale `decl` entries for `header_name` matching no live finding produce
/// `ERROR [CFG_REPLACEMENT_STALE]` unless bypassed by `live_dangerously`.
#[must_use]
pub fn judge_replacements_for_header(
    header_name: &str,
    findings: &[ReplacementFinding],
    policy: &Policy,
    decl: Option<&ReplacementDeclaration>,
) -> (Vec<String>, Vec<String>) {
    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    let mut matched_decl = BTreeSet::new();
    for f in findings {
        if f.severity != Severity::Error {
            continue;
        }
        if let Some(d) = decl {
            if let Some((idx, _)) = d
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.matches(header_name, f))
            {
                matched_decl.insert(idx);
                warnings.push(format!(
                    "WARNING [{}]: &{} {}: {} ({}) replaced by {} ({}) [winner: {}] (declared in {})",
                    f.finding_id,
                    f.group,
                    f.name,
                    f.old_loc,
                    f.old_value,
                    f.new_loc,
                    f.new_value,
                    f.winner,
                    d.source_label
                ));
                continue;
            }
        }
        let accepted = policy.accept_ids.contains(f.finding_id);
        if f.bypassable && (policy.live_dangerously || accepted) {
            let note = if accepted {
                format!("accepted {}", f.finding_id)
            } else {
                "bypassed by live_dangerously".to_owned()
            };
            warnings.push(format!(
                "WARNING [{}]: &{} {}: {} ({}) replaced by {} ({}) [winner: {}] ({note})",
                f.finding_id,
                f.group,
                f.name,
                f.old_loc,
                f.old_value,
                f.new_loc,
                f.new_value,
                f.winner
            ));
        } else {
            errors.push(f.to_string());
        }
    }
    if let Some(d) = decl {
        for (idx, e) in d.entries.iter().enumerate() {
            if e.header != header_name || matched_decl.contains(&idx) {
                continue;
            }
            let msg = format!(
                "{FINDING_REPLACEMENT_STALE}: declared replacement &{} {} ({} -> {}) in {} matched no live finding",
                e.group, e.name, e.old_loc, e.new_loc, d.source_label
            );
            if policy.live_dangerously {
                warnings.push(format!(
                    "WARNING [{msg}] (bypassed by live_dangerously)"
                ));
            } else {
                errors.push(format!("ERROR [{msg}]"));
            }
        }
    }
    (warnings, errors)
}

/// Applies `policy` to `findings` with no per-case declaration, returning
/// `(warnings, errors)`. Equal duplicates (`Severity::Note`) produce neither
/// warnings nor errors.
#[must_use]
pub fn judge_replacements(
    findings: &[ReplacementFinding],
    policy: &Policy,
) -> (Vec<String>, Vec<String>) {
    judge_replacements_for_header("", findings, policy, None)
}

/// Banner written to `stderr` and `run.txt` when `STAR_LIVE_DANGEROUSLY=1`.
pub const LIVE_DANGEROUSLY_BANNER: &str =
    "WARNING: live_dangerously enabled; bypassable intake errors downgraded to warnings";

/// Reads [`Policy`] from `STAR_LIVE_DANGEROUSLY` (`0`/`1`) and any `CFG_*`
/// tokens in comma-separated `STAR_ALLOW_MISSING` (matching `star_run`).
///
/// # Errors
/// Returns an error string if `STAR_LIVE_DANGEROUSLY` is set to anything
/// other than `"0"` or `"1"`.
pub fn policy_from_env() -> Result<Policy, String> {
    let live_dangerously = match std::env::var("STAR_LIVE_DANGEROUSLY") {
        Err(std::env::VarError::NotPresent) => false,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err("STAR_LIVE_DANGEROUSLY: use 0 or 1".to_owned());
        }
        Ok(v) => match v.as_str() {
            "1" => true,
            "0" => false,
            other => {
                return Err(format!(
                    "STAR_LIVE_DANGEROUSLY={other}: use 0 or 1"
                ));
            }
        },
    };
    let mut accept_ids = BTreeSet::new();
    if let Ok(raw) = std::env::var("STAR_ALLOW_MISSING") {
        for item in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let up = item.to_ascii_uppercase();
            if up.starts_with("CFG_") {
                accept_ids.insert(up);
            }
        }
    }
    Ok(Policy {
        accept_ids,
        live_dangerously,
    })
}

/// Scans `header` (and its `read_extra_<group>_inlist` chain) for
/// [`EXTRA_GROUPS`] replacements and applies `policy`.
///
/// # Errors
/// Returns formatted `ERROR [CFG_REPLACEMENT_*]` lines when any un-bypassed
/// replacement error is present.
pub fn check_extra_groups_with_policy(
    header: &std::path::Path,
    policy: &Policy,
) -> Result<Vec<String>, String> {
    check_extra_groups_files_with_policy(&[header], policy)
}

/// Scans each file in `headers` for [`EXTRA_GROUPS`] replacements,
/// deduplicates findings by `(group, name, old_loc, new_loc)`, and applies
/// `policy`.
///
/// # Errors
/// Returns formatted `ERROR [CFG_REPLACEMENT_*]` lines when any un-bypassed
/// replacement error is present.
pub fn check_extra_groups_files_with_policy(
    headers: &[&std::path::Path],
    policy: &Policy,
) -> Result<Vec<String>, String> {
    let mut seen = BTreeSet::new();
    let mut by_header: Vec<(String, Vec<ReplacementFinding>)> = Vec::new();
    let mut decl = None;
    for header in headers {
        if decl.is_none() {
            decl = load_case_replacement_declaration(header)?;
        }
        let hname = header
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        let mut hfindings = Vec::new();
        for f in scan_extra_groups(header) {
            let key = (
                f.group,
                f.name.clone(),
                f.old_loc.clone(),
                f.new_loc.clone(),
            );
            if seen.insert(key) {
                hfindings.push(f);
            }
        }
        by_header.push((hname, hfindings));
    }
    let mut warnings = Vec::new();
    let mut errors = Vec::new();
    for (hname, hfindings) in &by_header {
        let (w, e) = judge_replacements_for_header(
            hname,
            hfindings,
            policy,
            decl.as_ref(),
        );
        warnings.extend(w);
        errors.extend(e);
    }
    if !errors.is_empty() {
        let cmd = headers
            .first()
            .map(|h| declare_command_for(h))
            .unwrap_or_else(|| "spyres-lab declare-replacements .".to_owned());
        return Err(format!(
            "undeclared replacement(s) (run `{cmd}`, accept finding_id, or pass STAR_LIVE_DANGEROUSLY=1):\n{}",
            errors.join("\n")
        ));
    }
    Ok(warnings)
}

/// Appends the formatted `live_dangerously` banner (when enabled) and every
/// intake warning line to `out` (matching `star_run`'s `run.txt` format).
pub fn append_intake_lines(
    out: &mut String,
    policy: &Policy,
    warnings: &[String],
) {
    if policy.live_dangerously {
        let _ = writeln!(out, "{LIVE_DANGEROUSLY_BANNER}");
    }
    for w in warnings {
        let _ = writeln!(out, "{w}");
    }
}

/// Emits the formatted `live_dangerously` banner (when enabled) and every
/// intake warning line to `stderr`.
pub fn emit_intake_warnings_stderr(policy: &Policy, warnings: &[String]) {
    if policy.live_dangerously {
        eprintln!("{LIVE_DANGEROUSLY_BANNER}");
    }
    for w in warnings {
        eprintln!("{w}");
    }
}

/// Non-star namelist groups checked for same-file and layered replacements
/// via [`scan_extra_groups`].
pub const EXTRA_GROUPS: [&str; 3] =
    ["binary_job", "binary_controls", "astero_search_controls"];

/// Follows `header` (and any `read_extra_<group>_inlist` files it names) for
/// each group in [`EXTRA_GROUPS`] using [`spyres_schema::parse_namelist_file`]
/// and returns all duplicate/replacement findings via [`find_replacements`].
/// Absent groups and unreadable extra files are skipped cleanly.
#[must_use]
pub fn scan_extra_groups(header: &std::path::Path) -> Vec<ReplacementFinding> {
    let dir = header.parent().unwrap_or_else(|| std::path::Path::new("."));
    let mut out = Vec::new();
    for group in EXTRA_GROUPS {
        let mut entries = Vec::new();
        let mut visited = BTreeSet::new();
        collect_extra_group(dir, header, group, 0, &mut visited, &mut entries);
        out.extend(find_replacements(&entries));
    }
    out
}

fn collect_extra_group(
    dir: &std::path::Path,
    path: &std::path::Path,
    group: &'static str,
    level: usize,
    visited: &mut BTreeSet<std::path::PathBuf>,
    out: &mut Vec<Entry>,
) {
    if level >= 10 || !visited.insert(path.to_path_buf()) {
        return;
    }
    let Ok(blocks) = spyres_schema::parse_namelist_file(path) else {
        return;
    };
    let Some(block) = blocks
        .into_iter()
        .find(|b| b.name.eq_ignore_ascii_case(group))
    else {
        return;
    };
    let flag_key = format!("read_extra_{group}_inlist");
    let name_key = format!("extra_{group}_inlist_name");
    let mut flags = [false; 5];
    let mut names: [Option<String>; 5] = Default::default();
    for a in block.assignments {
        let raw_name = a.name.to_ascii_lowercase();
        let (name, subscript) = match a.subscript.as_deref().map(str::trim) {
            None | Some("") => (raw_name, None),
            Some(sub) => match sub.parse::<usize>() {
                Ok(k) => (raw_name, Some(k)),
                Err(_) => {
                    let norm: String =
                        sub.chars().filter(|c| !c.is_whitespace()).collect();
                    (format!("{raw_name}({norm})"), None)
                }
            },
        };
        let slot = subscript.unwrap_or(1);
        if (name == flag_key || name == name_key) && (1..=5).contains(&slot) {
            match &a.value {
                ControlValue::Logical(b) if name == flag_key => {
                    flags[slot - 1] = *b;
                }
                ControlValue::String(s) if name == name_key => {
                    names[slot - 1] = Some(s.clone());
                }
                _ => {}
            }
        }
        out.push(Entry {
            group,
            name,
            subscript,
            value: a.value,
            file: path.to_path_buf(),
            line: a.line_number,
        });
    }
    for i in 0..5 {
        if flags[i] {
            if let Some(next_name) = names[i].as_deref() {
                let next = dir.join(next_name.trim());
                collect_extra_group(dir, &next, group, level + 1, visited, out);
            }
        }
    }
}

/// Structured translator helper emitting ready-to-paste
/// `[[declared_override]]` blocks for every replacement error in `findings`.
#[must_use]
pub fn format_override_declarations(findings: &[ReplacementFinding]) -> String {
    let mut out = String::new();
    for f in findings {
        if f.severity != Severity::Error {
            continue;
        }
        let _ = writeln!(out, "[[declared_override]]");
        let _ = writeln!(out, "finding_id = \"{}\"", f.finding_id);
        let _ = writeln!(out, "group = \"{}\"", f.group);
        let _ = writeln!(out, "name = \"{}\"", f.name);
        let _ = writeln!(out, "old_loc = \"{}\"", f.old_loc);
        let _ = writeln!(out, "new_loc = \"{}\"", f.new_loc);
        let _ = writeln!(out, "winner = \"{}\"", f.winner);
        let _ = writeln!(out, "same_file = {}", f.same_file);
        out.push('\n');
    }
    out
}
