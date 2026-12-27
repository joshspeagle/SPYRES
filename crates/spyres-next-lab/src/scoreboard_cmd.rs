// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-lab scoreboard` command (`G11`, `#2205`).
//!
//! ```text
//! spyres-lab scoreboard --manifest PATH --mesa-dir PATH
//!                       [--tdc] [--captures-dir PATH]
//!                       [--allowed-cases PATH] [--declarations-json PATH]
//!                       [--runs-dir PATH] [--include-unlisted] [--git-rev REV]
//!                       [--json-out PATH] [--md-out PATH]
//! ```
//!
//! Runs every active `MESA_SKIP_OPTIONAL=t` stage of every case in
//! `case_manifest.toml` through [`crate::intake`] unchanged (loading MESA's
//! defaults once), separates `settings_accepted` from verified `start`
//! (requiring either verified captures for every active stage under
//! `--captures-dir` with `--allowed-cases`, or an `own_start` run record in
//! `--runs-dir`), applies optional hook declarations via
//! [`CaseConfig::apply_owned_declaration`] (with `run_star_extras.f90` SHA-256
//! and `x_*ctrl`-only validation) to classify `starts_outputs_missing`,
//! and documents `within_target` as meeting the pinned science targets of the
//! `spyres` engine (not the frozen engine's `case_manifest.toml` tolerances).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::intake::{
    is_stop_control, CaseConfig, Class, Defaults, OwnedControlDecl,
    OwnedControlUse, OwnedDeclaration, OwnedOtherDecl, OwnedOtherUse, TDC,
};
use crate::json::Value;

/// Usage string for `spyres-lab scoreboard`.
pub const USAGE: &str = "  spyres-lab scoreboard --manifest PATH \
--mesa-dir PATH [--tdc] [--captures-dir PATH] [--allowed-cases PATH] \
[--declarations-json PATH] [--runs-dir PATH] [--include-unlisted] \
[--git-rev REV] [--json-out PATH] [--md-out PATH]";

/// Schema identifier written into the scoreboard JSON document.
pub const SCHEMA: &str = "spyres-scoreboard/1";

/// Feature group names in canonical table order.
pub const FEATURE_GROUPS: [&str; 8] = [
    "atm",
    "convection_tdc",
    "stopping",
    "hooks_extras",
    "winds_mass_change",
    "opacity_mixture",
    "reader_defaults",
    "other",
];

/// Start-control categories tallied for G13 (`#2205`).
pub const START_CATEGORIES: [&str; 4] =
    ["create_pre_ms", "load_mod", "load_photo", "relax"];

/// Suites checked against `<mesa-dir>/<suite>/test_suite/`.
const SUITES: [&str; 3] = ["star", "binary", "astero"];

/// Non-case template directories under `<suite>/test_suite/`.
const EXCLUDED_DIRS: [&str; 2] = ["test_case_template", "test_memory"];

/// Parsed `case_manifest.toml` subset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    /// MESA release string from `[metadata]`.
    pub mesa_release: String,
    /// Manifest case entries in file order.
    pub cases: Vec<ManifestCase>,
}

/// One `[[cases]]` entry from `case_manifest.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestCase {
    /// Suite name (`star`, `binary`, or `astero`).
    pub suite: String,
    /// Case directory name.
    pub case: String,
    /// Required termination code from the manifest.
    pub required_termination: String,
    /// Reference status string from the manifest.
    pub reference_status: String,
    /// True only when added via `--include-unlisted`.
    pub unlisted: bool,
}

/// Active and skipped-optional stages resolved from `<case_dir>/rn` with
/// `MESA_SKIP_OPTIONAL=t`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedStages {
    /// Active `do_one` header inlists in execution order (1-based `part`).
    pub active: Vec<String>,
    /// Optional output `.mod` file named by each active `do_one` stage.
    pub active_outputs: Vec<Option<String>>,
    /// Active `cp <src> <dst>` mappings (`dst -> src`) under
    /// `MESA_SKIP_OPTIONAL=t`.
    pub copies: BTreeMap<String, String>,
    /// Optional `do_one` header inlists skipped under `MESA_SKIP_OPTIONAL=t`.
    pub optional: Vec<String>,
}

/// Capture verification state for one active stage under `--captures-dir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureStatus {
    /// No complete matching capture manifest found.
    None,
    /// Complete capture whose `[request].first_model` matches the stage's
    /// expected first evolved model.
    VerifiedStart,
    /// Complete capture exists for `(suite, case, part)` but starts later than
    /// the stage's expected first model (or the expected first model is
    /// provisional because an earlier active stage writes the `.mod`).
    LateCapture,
}

impl CaptureStatus {
    /// Canonical string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::VerifiedStart => "verified_start",
            Self::LateCapture => "late_capture",
        }
    }
}

/// Disjoint intake/start state for one case or stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CaseState {
    /// All active stages accepted AND every active stage has a verified
    /// capture (or the case has an `own_start` run report).
    Start,
    /// Reserved at `0` until `CaseConfig::apply_declaration` validates
    /// `run_star_extras.f90` SHA-256 and `x_*ctrl`-only declarations.
    StartsOutputsMissing,
    /// All active stages accepted with zero refusals/errors, awaiting verified
    /// captures for every active stage or an `own_start` run report.
    SettingsAccepted,
    /// Blocked by one or more refused controls across active stages.
    Refused,
    /// Intake or `rn`/header resolution failed on at least one active stage.
    ReaderError,
    /// Suite is not supported by the current intake (`binary`).
    UnsupportedSuite,
}

impl CaseState {
    /// Canonical string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::StartsOutputsMissing => "starts_outputs_missing",
            Self::SettingsAccepted => "settings_accepted",
            Self::Refused => "refused",
            Self::ReaderError => "reader_error",
            Self::UnsupportedSuite => "unsupported_suite",
        }
    }
}

/// Whether a starting case loads a frozen capture or builds its own start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartProvenance {
    /// Loaded from verified frozen-engine captures for every active stage.
    SavedState,
    /// Builds or loads its own starting model without frozen captures.
    OwnStart,
    /// Does not start.
    None,
}

impl StartProvenance {
    /// Canonical string label.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SavedState => "saved_state",
            Self::OwnStart => "own_start",
            Self::None => "none",
        }
    }
}

/// Per-stage result inside a [`CaseRecord`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageRecord {
    /// 1-based active stage index (`SPYRES_STEPDUMP_STAGE`).
    pub part: usize,
    /// Header inlist file name (empty when unresolved).
    pub header: String,
    /// Stage state (`settings_accepted`, `refused`, `reader_error`,
    /// `unsupported_suite`).
    pub state: CaseState,
    /// Whether `--captures-dir` holds a verified start capture for this stage.
    pub has_verified_capture: bool,
    /// Capture status (`none`, `verified_start`, or `late_capture`).
    pub capture_status: CaptureStatus,
    /// Expected first evolved model number (`None` when provisional).
    pub expected_first_model: Option<u64>,
    /// Reader/resolution error message, if any.
    pub reader_error: Option<String>,
    /// Start-model categories requested by this stage.
    pub start_controls_needed: Vec<String>,
    /// Sorted refused control keys for this stage.
    pub refused_keys: Vec<String>,
    /// Sorted feature groups holding this stage's refused keys or error.
    pub refused_groups: Vec<String>,
    /// Sorted refused keys that landed in `other` for this stage.
    pub unmapped_keys: Vec<String>,
    /// Sorted `not_reached` control keys for this stage.
    pub not_reached_keys: Vec<String>,
    /// Count of `not_looked_at` controls for this stage.
    pub not_looked_at_count: usize,
    /// Count of `Class::OutputMissing` lines for this stage (from an applied
    /// declaration).
    pub output_missing_count: usize,
}

/// Whether `--captures-dir` inspection was permitted for a case.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureAccess {
    /// `--captures-dir` was not provided.
    NotChecked,
    /// Case was present in `--allowed-cases`.
    Allowed,
    /// Case was absent from `--allowed-cases`; capture dir was not inspected.
    Disallowed,
}

/// Per-case result stored in the scoreboard report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseRecord {
    /// Suite name.
    pub suite: String,
    /// Case directory name.
    pub case: String,
    /// Last active header inlist file name (empty when unresolved).
    pub header: String,
    /// Number of active `MESA_SKIP_OPTIONAL=t` stages.
    pub stage_count: usize,
    /// Optional stage headers skipped under `MESA_SKIP_OPTIONAL=t`.
    pub optional_stages: Vec<String>,
    /// Per-stage records in execution order.
    pub stages: Vec<StageRecord>,
    /// Whether this case was unlisted in the manifest (`--include-unlisted`).
    pub unlisted: bool,
    /// Disjoint case state.
    pub state: CaseState,
    /// Start provenance (`saved_state`, `own_start`, or `none`).
    pub start_provenance: StartProvenance,
    /// Union of start-model categories across active stages (for G13).
    pub start_controls_needed: Vec<String>,
    /// First reader/resolution error message across active stages, if any.
    pub reader_error: Option<String>,
    /// Sorted union of refused control keys across active stages.
    pub refused_keys: Vec<String>,
    /// Sorted union of feature groups across active stages.
    pub refused_groups: Vec<String>,
    /// Sorted union of refused keys landing in `other` across active stages.
    pub unmapped_keys: Vec<String>,
    /// Sorted union of `not_reached` control keys across active stages.
    pub not_reached_keys: Vec<String>,
    /// Sum of `not_looked_at` controls across active stages.
    pub not_looked_at_count: usize,
    /// Number of active stages with a `late_capture` (0 unless excluded
    /// from `start` by a late or provisional capture).
    pub late_capture_stages: usize,
    /// Whether `--captures-dir` inspection was permitted for this case.
    pub capture_access: CaptureAccess,
    /// Sum of `Class::OutputMissing` lines across active stages.
    pub output_missing_count: usize,
    /// Manifest `required_termination`.
    pub required_termination: String,
    /// Whether the case finished from a run report.
    pub finish: bool,
    /// Whether the case met the **pinned science targets of the `spyres`
    /// engine** (NOT the frozen engine's `case_manifest.toml` tolerances).
    pub within_target: bool,
    /// Optional SHA-256 of the pinned science-target file from `--runs-dir`.
    pub target_file_sha256: Option<String>,
}

/// Aggregate counts for all cases or one suite.
///
/// Headline progress counts (`settings_accepted`, `start`, `finish`,
/// `within_target`) are **cumulative**:
/// `settings_accepted >= start >= finish >= within_target`.
/// Disjoint per-case states remain on each [`CaseRecord::state`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts {
    /// Total cases counted.
    pub total: usize,
    /// Cumulative: all cases whose active stages are accepted (includes cases
    /// that also reach `start`, `finish`, or `within_target`).
    pub settings_accepted: usize,
    /// Cumulative: verified starts (all active stages accepted + verified
    /// start captures or `own_start`; includes `finish` and `within_target`).
    pub start: usize,
    /// Reserved at `0` awaiting verified output-only hook declarations.
    pub starts_outputs_missing: usize,
    /// Cumulative: cases with `finish == true` (includes `within_target`).
    pub finish: usize,
    /// Cumulative: cases meeting the pinned science targets of the `spyres`
    /// engine.
    pub within_target: usize,
    /// Starting cases loaded from verified frozen-engine start captures.
    pub starts_from_saved_state: usize,
    /// Starting cases that build/load their own start.
    pub builds_own_start: usize,
    /// Cases with a complete capture starting after the stage's first model
    /// (or with a provisional first model), excluded from `start`.
    pub late_capture: usize,
    /// Cases whose capture directories were skipped because they were absent
    /// from `--allowed-cases`.
    pub capture_disallowed: usize,
    /// Cases with a reader or header-resolution error on any active stage.
    pub reader_error: usize,
    /// Cases in an unsupported suite.
    pub unsupported_suite: usize,
    /// Cases blocked by refused controls on any active stage.
    pub refused: usize,
}

impl Counts {
    fn record(&mut self, r: &CaseRecord) {
        self.total += 1;
        match r.state {
            CaseState::Start => {
                self.settings_accepted += 1;
                self.start += 1;
            }
            CaseState::StartsOutputsMissing => {
                self.settings_accepted += 1;
                self.starts_outputs_missing += 1;
            }
            CaseState::SettingsAccepted => self.settings_accepted += 1,
            CaseState::Refused => self.refused += 1,
            CaseState::ReaderError => self.reader_error += 1,
            CaseState::UnsupportedSuite => self.unsupported_suite += 1,
        }
        if r.finish {
            self.finish += 1;
        }
        if r.within_target {
            self.within_target += 1;
        }
        if r.late_capture_stages > 0 {
            self.late_capture += 1;
        }
        if r.capture_access == CaptureAccess::Disallowed {
            self.capture_disallowed += 1;
        }
        if r.state == CaseState::Start {
            match r.start_provenance {
                StartProvenance::SavedState => {
                    self.starts_from_saved_state += 1;
                }
                StartProvenance::OwnStart => self.builds_own_start += 1,
                StartProvenance::None => {}
            }
        }
    }

    fn to_json(&self) -> Value {
        let mut m = BTreeMap::new();
        m.insert("total".to_owned(), usize_val(self.total));
        m.insert("start".to_owned(), usize_val(self.start));
        m.insert(
            "starts_outputs_missing".to_owned(),
            usize_val(self.starts_outputs_missing),
        );
        m.insert(
            "settings_accepted".to_owned(),
            usize_val(self.settings_accepted),
        );
        m.insert("finish".to_owned(), usize_val(self.finish));
        m.insert("within_target".to_owned(), usize_val(self.within_target));
        m.insert(
            "starts_from_saved_state".to_owned(),
            usize_val(self.starts_from_saved_state),
        );
        m.insert(
            "builds_own_start".to_owned(),
            usize_val(self.builds_own_start),
        );
        m.insert("late_capture".to_owned(), usize_val(self.late_capture));
        m.insert(
            "capture_disallowed".to_owned(),
            usize_val(self.capture_disallowed),
        );
        m.insert("reader_error".to_owned(), usize_val(self.reader_error));
        m.insert(
            "unsupported_suite".to_owned(),
            usize_val(self.unsupported_suite),
        );
        m.insert("refused".to_owned(), usize_val(self.refused));
        Value::Object(m)
    }
}

/// Group tally for blocked cases.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GroupSummary {
    /// Number of cases blocked by this group (any active stage).
    pub case_count: usize,
    /// Sorted unique refused keys in this group.
    pub refused_keys: BTreeSet<String>,
}

/// Ranked unmapped control count (`other` bucket).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnmappedCount {
    /// Control key name.
    pub key: String,
    /// Number of distinct cases refusing this key across active stages.
    pub cases: usize,
}

/// Full scoreboard output document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreboardReport {
    /// Optional git revision label (`--git-rev`).
    pub git_rev: Option<String>,
    /// MESA release string from the manifest.
    pub mesa_release: String,
    /// Whether `MLT_option = 'TDC'` opt-in was enabled.
    pub tdc_opt_in: bool,
    /// Number of cases loaded from `case_manifest.toml`.
    pub manifest_cases: usize,
    /// Unlisted non-template directories found under `<suite>/test_suite/`.
    pub suite_extras: BTreeMap<String, Vec<String>>,
    /// Overall counts.
    pub total: Counts,
    /// Counts per suite.
    pub by_suite: BTreeMap<String, Counts>,
    /// Active stage counts per suite (includes `binary` placeholder `1` and
    /// `reader_error` placeholder `1` where `rn` failed).
    pub active_stages_by_suite: BTreeMap<String, usize>,
    /// Optional stage counts skipped under `MESA_SKIP_OPTIONAL=t` per suite.
    pub optional_stages_by_suite: BTreeMap<String, usize>,
    /// Counts per feature group.
    pub groups: BTreeMap<String, GroupSummary>,
    /// Counts per G13 start-control category across all active stages.
    pub start_controls_counts: BTreeMap<String, usize>,
    /// Sorted union of refused keys that landed in `other`.
    pub unmapped_keys: Vec<String>,
    /// Keys in `other` ranked by descending case count, then key name.
    pub other_unmapped_counts: Vec<UnmappedCount>,
    /// Sorted per-case records.
    pub cases: Vec<CaseRecord>,
}

/// Optional run-artifact outcome loaded from `--runs-dir`.
#[derive(Debug, Clone, PartialEq, Eq)]
struct RunOutcome {
    finish: bool,
    within_target: bool,
    start_provenance: Option<StartProvenance>,
    target_file_sha256: Option<String>,
}

/// Parsed CLI options.
#[derive(Debug, Clone)]
pub struct Options {
    /// Path to `case_manifest.toml`.
    pub manifest: PathBuf,
    /// Path to MESA directory or test-inputs bundle.
    pub mesa_dir: PathBuf,
    /// Enable opt-in TDC kernel during intake.
    pub tdc: bool,
    /// Optional root holding `<suite>/<case>/p<part>_*/manifest.toml`.
    pub captures_dir: Option<PathBuf>,
    /// Required alongside `captures_dir`: plain-text `suite/case` allowlist
    /// preventing sealed-set captures from being inspected or counted.
    pub allowed_cases: Option<PathBuf>,
    /// Optional JSON array of hook declarations from `declarations_json`.
    pub declarations_json: Option<PathBuf>,
    /// Optional directory holding per-case JSON run reports.
    pub runs_dir: Option<PathBuf>,
    /// Evaluate unlisted non-template test-suite dirs too.
    pub include_unlisted: bool,
    /// Optional git revision tag recorded in JSON output.
    pub git_rev: Option<String>,
    /// Optional canonical JSON output path.
    pub json_out: Option<PathBuf>,
    /// Optional Markdown summary output path.
    pub md_out: Option<PathBuf>,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut manifest = None;
    let mut mesa_dir = None;
    let mut tdc = false;
    let mut captures_dir = None;
    let mut allowed_cases = None;
    let mut declarations_json = None;
    let mut runs_dir = None;
    let mut include_unlisted = false;
    let mut git_rev = None;
    let mut json_out = None;
    let mut md_out = None;
    let mut it = args.iter();
    while let Some(flag) = it.next() {
        let mut next_val = || {
            it.next()
                .cloned()
                .ok_or_else(|| format!("`{flag}` needs a value"))
        };
        match flag.as_str() {
            "--manifest" => manifest = Some(PathBuf::from(next_val()?)),
            "--mesa-dir" => mesa_dir = Some(PathBuf::from(next_val()?)),
            "--tdc" => tdc = true,
            "--captures-dir" => captures_dir = Some(PathBuf::from(next_val()?)),
            "--allowed-cases" => {
                allowed_cases = Some(PathBuf::from(next_val()?));
            }
            "--declarations-json" => {
                declarations_json = Some(PathBuf::from(next_val()?));
            }
            "--runs-dir" => runs_dir = Some(PathBuf::from(next_val()?)),
            "--include-unlisted" => include_unlisted = true,
            "--git-rev" => git_rev = Some(next_val()?),
            "--json-out" => json_out = Some(PathBuf::from(next_val()?)),
            "--md-out" => md_out = Some(PathBuf::from(next_val()?)),
            _ => return Err(format!("unknown option `{flag}`\n{USAGE}")),
        }
    }
    if captures_dir.is_some() && allowed_cases.is_none() {
        return Err(
            "`--captures-dir` requires `--allowed-cases PATH` so sealed-set \
             captures are never inspected or counted"
                .to_owned(),
        );
    }
    Ok(Options {
        manifest: manifest
            .ok_or_else(|| format!("`--manifest` is required\n{USAGE}"))?,
        mesa_dir: mesa_dir
            .ok_or_else(|| format!("`--mesa-dir` is required\n{USAGE}"))?,
        tdc,
        captures_dir,
        allowed_cases,
        declarations_json,
        runs_dir,
        include_unlisted,
        git_rev,
        json_out,
        md_out,
    })
}

/// Runs the `spyres-lab scoreboard` subcommand.
///
/// # Errors
///
/// Returns a user-facing error message for invalid flags, unreadable inputs,
/// malformed manifests/run reports, or failed output writes.
pub fn run(args: &[String]) -> Result<u8, String> {
    let opts = parse_args(args)?;
    let report = build_report(&opts)?;
    let json_text =
        report.to_json().to_canonical().map_err(|e| e.to_string())?;
    let md_text = report.render_markdown();
    if let Some(path) = &opts.json_out {
        write_file(path, &format!("{json_text}\n"))?;
    }
    if let Some(path) = &opts.md_out {
        write_file(path, &md_text)?;
    }
    if opts.md_out.is_none() && opts.json_out.is_none() {
        print!("{md_text}");
    } else {
        println!("{}", report.headline_line());
    }
    Ok(0)
}

fn write_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    fs::write(path, content).map_err(|e| format!("{}: {e}", path.display()))
}

/// Builds a complete [`ScoreboardReport`] from [`Options`].
///
/// # Errors
///
/// Returns an error if the manifest, defaults, or run reports are invalid or
/// unreadable.
pub fn build_report(opts: &Options) -> Result<ScoreboardReport, String> {
    if opts.captures_dir.is_some() && opts.allowed_cases.is_none() {
        return Err(
            "`--captures-dir` requires `--allowed-cases PATH` so sealed-set \
             captures are never inspected or counted"
                .to_owned(),
        );
    }
    let allowed_set = match &opts.allowed_cases {
        Some(path) => {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            Some(
                parse_allowed_cases(&text)
                    .map_err(|e| format!("{}: {e}", path.display()))?,
            )
        }
        None => None,
    };
    let declarations = match &opts.declarations_json {
        Some(path) => {
            let text = fs::read_to_string(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            parse_declarations_json(&text)
                .map_err(|e| format!("{}: {e}", path.display()))?
        }
        None => BTreeMap::new(),
    };
    let manifest_text = fs::read_to_string(&opts.manifest)
        .map_err(|e| format!("{}: {e}", opts.manifest.display()))?;
    let manifest = parse_manifest(&manifest_text)
        .map_err(|e| format!("{}: {e}", opts.manifest.display()))?;
    let defaults = Defaults::load(&opts.mesa_dir)
        .map_err(|e| format!("{}: {e}", opts.mesa_dir.display()))?;
    let manifest_cases = manifest.cases.len();
    let mut suite_extras = scan_suite_extras(&opts.mesa_dir, &manifest.cases);
    let mut all_cases = manifest.cases;
    if opts.include_unlisted {
        for (suite, names) in &suite_extras {
            for name in names {
                all_cases.push(ManifestCase {
                    suite: suite.clone(),
                    case: name.clone(),
                    required_termination: String::new(),
                    reference_status: "unlisted".to_owned(),
                    unlisted: true,
                });
            }
        }
    }
    suite_extras.retain(|_, v| !v.is_empty());

    let mut pairs = Vec::with_capacity(all_cases.len());
    for mc in &all_cases {
        let run_outcome = match &opts.runs_dir {
            Some(dir) => load_run_outcome(dir, &mc.suite, &mc.case)?,
            None => None,
        };
        let capture_allowed = allowed_set.as_ref().is_none_or(|set| {
            set.contains(&(mc.suite.clone(), mc.case.clone()))
        });
        let capture_dir = if capture_allowed {
            opts.captures_dir.as_deref()
        } else {
            None
        };
        let capture_access = if opts.captures_dir.is_none() {
            CaptureAccess::NotChecked
        } else if capture_allowed {
            CaptureAccess::Allowed
        } else {
            CaptureAccess::Disallowed
        };
        pairs.push(evaluate_case(
            mc,
            &opts.mesa_dir,
            &defaults,
            opts.tdc,
            capture_dir,
            capture_access,
            &declarations,
            run_outcome,
        ));
    }
    pairs.sort_by(|a, b| (&a.0.suite, &a.0.case).cmp(&(&b.0.suite, &b.0.case)));

    Ok(assemble_report(
        opts.git_rev.clone(),
        manifest.mesa_release,
        opts.tdc,
        manifest_cases,
        suite_extras,
        pairs,
    ))
}

fn assemble_report(
    git_rev: Option<String>,
    mesa_release: String,
    tdc_opt_in: bool,
    manifest_cases: usize,
    suite_extras: BTreeMap<String, Vec<String>>,
    pairs: Vec<(CaseRecord, Vec<(String, String)>)>,
) -> ScoreboardReport {
    let mut total = Counts::default();
    let mut by_suite: BTreeMap<String, Counts> = SUITES
        .iter()
        .map(|s| ((*s).to_owned(), Counts::default()))
        .collect();
    let mut active_stages_by_suite: BTreeMap<String, usize> =
        SUITES.iter().map(|s| ((*s).to_owned(), 0)).collect();
    let mut optional_stages_by_suite: BTreeMap<String, usize> =
        SUITES.iter().map(|s| ((*s).to_owned(), 0)).collect();
    let mut groups: BTreeMap<String, GroupSummary> = FEATURE_GROUPS
        .iter()
        .map(|g| ((*g).to_owned(), GroupSummary::default()))
        .collect();
    let mut start_controls_counts: BTreeMap<String, usize> = START_CATEGORIES
        .iter()
        .map(|c| ((*c).to_owned(), 0))
        .collect();
    let mut other_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut cases = Vec::with_capacity(pairs.len());

    for (rec, key_groups) in pairs {
        total.record(&rec);
        by_suite.entry(rec.suite.clone()).or_default().record(&rec);
        *active_stages_by_suite.entry(rec.suite.clone()).or_default() +=
            rec.stage_count;
        *optional_stages_by_suite
            .entry(rec.suite.clone())
            .or_default() += rec.optional_stages.len();
        for g in &rec.refused_groups {
            groups.entry(g.clone()).or_default().case_count += 1;
        }
        for (grp, key) in key_groups {
            groups.entry(grp).or_default().refused_keys.insert(key);
        }
        for key in &rec.unmapped_keys {
            *other_counts.entry(key.clone()).or_default() += 1;
        }
        for cat in &rec.start_controls_needed {
            *start_controls_counts.entry(cat.clone()).or_default() += 1;
        }
        cases.push(rec);
    }

    let unmapped_keys: Vec<String> = other_counts.keys().cloned().collect();
    let mut other_unmapped_counts: Vec<UnmappedCount> = other_counts
        .into_iter()
        .map(|(key, cases)| UnmappedCount { key, cases })
        .collect();
    other_unmapped_counts
        .sort_by(|a, b| b.cases.cmp(&a.cases).then_with(|| a.key.cmp(&b.key)));

    ScoreboardReport {
        git_rev,
        mesa_release,
        tdc_opt_in,
        manifest_cases,
        suite_extras,
        total,
        by_suite,
        active_stages_by_suite,
        optional_stages_by_suite,
        groups,
        start_controls_counts,
        unmapped_keys,
        other_unmapped_counts,
        cases,
    }
}

struct IntakeFindings {
    refused_keys: BTreeSet<String>,
    refused_groups: BTreeSet<String>,
    unmapped_keys: BTreeSet<String>,
    key_groups: BTreeSet<(String, String)>,
    not_reached_keys: BTreeSet<String>,
    not_looked_at_count: usize,
    output_missing_count: usize,
    start_controls: BTreeSet<String>,
}

fn collect_intake_findings(parsed: &CaseConfig) -> IntakeFindings {
    let mut f = IntakeFindings {
        refused_keys: BTreeSet::new(),
        refused_groups: BTreeSet::new(),
        unmapped_keys: BTreeSet::new(),
        key_groups: BTreeSet::new(),
        not_reached_keys: BTreeSet::new(),
        not_looked_at_count: 0,
        output_missing_count: 0,
        start_controls: BTreeSet::new(),
    };
    for line in &parsed.report.lines {
        collect_start_control(
            line.group,
            &line.name,
            &line.value,
            &line.source,
            &mut f.start_controls,
        );
        match &line.class {
            Class::Refused { key, .. } => {
                f.refused_keys.insert(key.clone());
                let grp = classify_refused_group(line.group, key);
                f.refused_groups.insert(grp.to_owned());
                f.key_groups.insert((grp.to_owned(), key.clone()));
                if grp == "other" {
                    f.unmapped_keys.insert(key.clone());
                }
            }
            Class::NotReached { key, .. } => {
                f.not_reached_keys.insert(key.clone());
            }
            Class::OutputMissing(_) => f.output_missing_count += 1,
            Class::NotLookedAt => f.not_looked_at_count += 1,
            _ => {}
        }
    }
    f
}

/// Parses a plain-text `--allowed-cases` file (`suite/case` per line, blank
/// lines and `#` comments ignored).
///
/// # Errors
///
/// Returns an error if any non-comment line is malformed or names an unknown
/// suite.
pub fn parse_allowed_cases(
    text: &str,
) -> Result<BTreeSet<(String, String)>, String> {
    let mut out = BTreeSet::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let Some((suite, case)) = line.split_once('/') else {
            return Err(format!(
                "line {}: expected `suite/case`, got `{line}`",
                idx + 1
            ));
        };
        if case.contains('/') || suite.is_empty() || case.is_empty() {
            return Err(format!(
                "line {}: expected `suite/case`, got `{line}`",
                idx + 1
            ));
        }
        if !SUITES.contains(&suite) {
            return Err(format!(
                "line {}: unknown suite `{suite}` in `{line}`",
                idx + 1
            ));
        }
        out.insert((suite.to_owned(), case.to_owned()));
    }
    Ok(out)
}

fn req_str<'a>(
    obj: &'a BTreeMap<String, Value>,
    key: &str,
    ctx: &str,
) -> Result<&'a str, String> {
    match obj.get(key) {
        Some(Value::String(s)) => Ok(s.as_str()),
        _ => Err(format!("{ctx}: missing or non-string `{key}`")),
    }
}

/// The `other_hooks` array of one declaration.
fn parse_other_hooks(
    obj: &BTreeMap<String, Value>,
    ctx: &str,
) -> Result<Vec<OwnedOtherDecl>, String> {
    let Some(raw) = obj.get("other_hooks").and_then(Value::as_array) else {
        return Err(format!("{ctx}: missing or non-array `other_hooks`"));
    };
    let mut out = Vec::with_capacity(raw.len());
    for (i, v) in raw.iter().enumerate() {
        let octx = format!("{ctx}.other_hooks[{i}]");
        let Some(o) = v.as_object() else {
            return Err(format!("{octx}: entry must be an object"));
        };
        let what = req_str(o, "hook_or_reason", &octx)?.to_owned();
        let usage = match req_str(o, "usage", &octx)? {
            "hook" => OwnedOtherUse::Hook(what),
            "not_pointed" => OwnedOtherUse::NotPointed(what),
            other => {
                return Err(format!(
                    "{octx}: unknown usage `{other}` \
                     (expected hook or not_pointed)"
                ));
            }
        };
        out.push(OwnedOtherDecl {
            name: req_str(o, "name", &octx)?.to_owned(),
            usage,
            reads: req_str(o, "reads", &octx)?.to_owned(),
        });
    }
    Ok(out)
}

/// Parses the JSON array emitted by `examples/extras-next`'s
/// `declarations_json` binary.
///
/// # Errors
///
/// Returns an error on invalid JSON, missing/mistyped fields, unknown `usage`,
/// or duplicate case entries.
pub fn parse_declarations_json(
    text: &str,
) -> Result<BTreeMap<String, OwnedDeclaration>, String> {
    let root =
        Value::parse(text).map_err(|e| format!("declarations JSON: {e}"))?;
    let Some(items) = root.as_array() else {
        return Err("declarations JSON must be a top-level array".to_owned());
    };
    let mut out = BTreeMap::new();
    for (idx, item) in items.iter().enumerate() {
        let ctx = format!("declarations[{idx}]");
        let Some(obj) = item.as_object() else {
            return Err(format!("{ctx}: entry must be an object"));
        };
        let case = req_str(obj, "case", &ctx)?;
        if case.is_empty() {
            return Err(format!("{ctx}: `case` must not be empty"));
        }
        let extras_sha256 = req_str(obj, "extras_sha256", &ctx)?.to_owned();
        let Some(raw_ctrls) = obj.get("controls").and_then(Value::as_array)
        else {
            return Err(format!("{ctx}: missing or non-array `controls`"));
        };
        let mut controls = Vec::with_capacity(raw_ctrls.len());
        for (cidx, cval) in raw_ctrls.iter().enumerate() {
            let cctx = format!("{ctx}.controls[{cidx}]");
            let Some(cobj) = cval.as_object() else {
                return Err(format!("{cctx}: control must be an object"));
            };
            let name = req_str(cobj, "name", &cctx)?.to_owned();
            let usage_str = req_str(cobj, "usage", &cctx)?;
            let what = req_str(cobj, "hook_or_output", &cctx)?;
            let reads = req_str(cobj, "reads", &cctx)?.to_owned();
            let usage = match usage_str {
                "hook" => OwnedControlUse::Hook(what.to_owned()),
                "output_only" => OwnedControlUse::OutputOnly(what.to_owned()),
                "unread" => OwnedControlUse::Unread,
                "refused" => OwnedControlUse::Refused(what.to_owned()),
                other => {
                    return Err(format!(
                        "{cctx}: unknown usage `{other}` \
                         (expected hook, output_only, unread, or refused)"
                    ));
                }
            };
            controls.push(OwnedControlDecl { name, usage, reads });
        }
        let other_hooks = parse_other_hooks(obj, &ctx)?;
        let Some(raw_nw) = obj.get("not_written").and_then(Value::as_array)
        else {
            return Err(format!("{ctx}: missing or non-array `not_written`"));
        };
        let mut not_written = Vec::with_capacity(raw_nw.len());
        for (nidx, nval) in raw_nw.iter().enumerate() {
            let Some(s) = nval.as_str() else {
                return Err(format!(
                    "{ctx}.not_written[{nidx}]: entry must be a string"
                ));
            };
            not_written.push(s.to_owned());
        }
        let Some(raw_rr) = obj.get("redo_or_retry").and_then(Value::as_array)
        else {
            return Err(format!("{ctx}: missing or non-array `redo_or_retry`"));
        };
        let mut redo_or_retry = Vec::with_capacity(raw_rr.len());
        for (ridx, rval) in raw_rr.iter().enumerate() {
            let Some(s) = rval.as_str() else {
                return Err(format!(
                    "{ctx}.redo_or_retry[{ridx}]: entry must be a string"
                ));
            };
            redo_or_retry.push(s.to_owned());
        }
        // `redo` (sites the hooks reproduce) is optional: a listing
        // written before it existed has none.
        let mut redo = Vec::new();
        if let Some(raw) = obj.get("redo") {
            let Some(raw) = raw.as_array() else {
                return Err(format!("{ctx}: non-array `redo`"));
            };
            for (ridx, rval) in raw.iter().enumerate() {
                let Some(s) = rval.as_str() else {
                    return Err(format!(
                        "{ctx}.redo[{ridx}]: entry must be a string"
                    ));
                };
                redo.push(s.to_owned());
            }
        }
        if out
            .insert(
                case.to_owned(),
                OwnedDeclaration {
                    extras_sha256,
                    controls,
                    other_hooks,
                    not_written,
                    redo_or_retry,
                    redo,
                },
            )
            .is_some()
        {
            return Err(format!("{ctx}: duplicate declaration for `{case}`"));
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn evaluate_stage(
    mc: &ManifestCase,
    part: usize,
    header: &str,
    case_dir: &Path,
    copies: &BTreeMap<String, String>,
    defaults: &Defaults,
    tdc: bool,
    captures_dir: Option<&Path>,
    decl: Option<&OwnedDeclaration>,
) -> (StageRecord, BTreeSet<(String, String)>) {
    let header_path = case_dir.join(header);
    if !header_path.is_file() {
        return (
            stage_error_record(
                part,
                header.to_owned(),
                format!(
                    "{}: scored header `{header}` not found",
                    case_dir.display()
                ),
            ),
            BTreeSet::new(),
        );
    }
    let mut parsed =
        match CaseConfig::read_with_defaults(defaults, &header_path, tdc) {
            Ok(c) => c,
            Err(e) => {
                return (
                    stage_error_record(part, header.to_owned(), e.to_string()),
                    BTreeSet::new(),
                );
            }
        };
    if let Some(d) = decl {
        if let Err(e) = parsed.apply_owned_declaration(d) {
            let msg = e.to_string();
            if !d.redo_or_retry.is_empty() && msg.contains("redo or retry") {
                let reason_key = format!(
                    "run_star_extras: redo_or_retry ({})",
                    d.redo_or_retry.join(", ")
                );
                let mut key_groups = BTreeSet::new();
                key_groups.insert((
                    "hooks_extras".to_owned(),
                    "run_star_extras".to_owned(),
                ));
                return (
                    StageRecord {
                        part,
                        header: header.to_owned(),
                        state: CaseState::Refused,
                        has_verified_capture: false,
                        capture_status: CaptureStatus::None,
                        expected_first_model: None,
                        reader_error: None,
                        start_controls_needed: Vec::new(),
                        refused_keys: vec![
                            "run_star_extras".to_owned(),
                            reason_key,
                        ],
                        refused_groups: vec!["hooks_extras".to_owned()],
                        unmapped_keys: Vec::new(),
                        not_reached_keys: Vec::new(),
                        not_looked_at_count: 0,
                        output_missing_count: 0,
                    },
                    key_groups,
                );
            }
            return (
                stage_error_record(part, header.to_owned(), msg),
                BTreeSet::new(),
            );
        }
    }
    // The model the stage loads, under its name on disk: rotation in it
    // refuses the stage by name (rotation plan S0).
    if let Some(path) = loaded_model(&parsed, case_dir, copies) {
        crate::intake::rotation::check_start_model(&mut parsed.report, &path);
    }
    let expected_first_model = expected_first_model(&parsed, case_dir, copies);
    let capture_status = captures_dir.map_or(CaptureStatus::None, |dir| {
        stage_capture_status(dir, mc, part, expected_first_model)
    });
    let f = collect_intake_findings(&parsed);
    let state = if f.refused_keys.is_empty() {
        CaseState::SettingsAccepted
    } else {
        CaseState::Refused
    };
    (
        StageRecord {
            part,
            header: header.to_owned(),
            state,
            has_verified_capture: capture_status
                == CaptureStatus::VerifiedStart,
            capture_status,
            expected_first_model,
            reader_error: None,
            start_controls_needed: f.start_controls.into_iter().collect(),
            refused_keys: f.refused_keys.into_iter().collect(),
            refused_groups: f.refused_groups.into_iter().collect(),
            unmapped_keys: f.unmapped_keys.into_iter().collect(),
            not_reached_keys: f.not_reached_keys.into_iter().collect(),
            not_looked_at_count: f.not_looked_at_count,
            output_missing_count: f.output_missing_count,
        },
        f.key_groups,
    )
}

/// The file of the stage's `load_model_filename` under its name on disk
/// (`copies`), when the stage loads a saved model and the file is there.
fn loaded_model(
    parsed: &CaseConfig,
    case_dir: &Path,
    copies: &BTreeMap<String, String>,
) -> Option<PathBuf> {
    let job = |n: &str| {
        parsed
            .report
            .lines
            .iter()
            .find(|l| l.group == "star_job" && l.name == n)
            .map(|l| l.value.trim_matches('\'').trim().to_owned())
    };
    if job("load_saved_model").as_deref() != Some(".true.") {
        return None;
    }
    let file = job("load_model_filename")?;
    let disk = copies.get(&file).map_or(file.as_str(), String::as_str);
    Some(case_dir.join(disk)).filter(|p| p.is_file())
}

/// The expected first evolved model number of an active stage
/// ([`crate::intake::start::part_first_model`]), reading the loaded `.mod`
/// under its name on disk (`copies`); `None` when provisional because an
/// earlier active stage writes the `.mod` or the file is missing.
fn expected_first_model(
    parsed: &CaseConfig,
    case_dir: &Path,
    copies: &BTreeMap<String, String>,
) -> Option<u64> {
    crate::intake::start::part_first_model(&parsed.report, &|f: &str| {
        let disk = copies.get(f).map_or(f, String::as_str);
        Some(case_dir.join(disk)).filter(|p| p.is_file())
    })
}

fn stage_error_record(part: usize, header: String, msg: String) -> StageRecord {
    StageRecord {
        part,
        header,
        state: CaseState::ReaderError,
        has_verified_capture: false,
        capture_status: CaptureStatus::None,
        expected_first_model: None,
        reader_error: Some(msg),
        start_controls_needed: Vec::new(),
        refused_keys: Vec::new(),
        refused_groups: vec!["reader_defaults".to_owned()],
        unmapped_keys: Vec::new(),
        not_reached_keys: Vec::new(),
        not_looked_at_count: 0,
        output_missing_count: 0,
    }
}

fn unsupported_case(
    mc: &ManifestCase,
    capture_access: CaptureAccess,
    run_outcome: Option<&RunOutcome>,
) -> (CaseRecord, Vec<(String, String)>) {
    let stage = StageRecord {
        part: 1,
        header: "inlist".to_owned(),
        state: CaseState::UnsupportedSuite,
        has_verified_capture: false,
        capture_status: CaptureStatus::None,
        expected_first_model: None,
        reader_error: None,
        start_controls_needed: Vec::new(),
        refused_keys: Vec::new(),
        refused_groups: Vec::new(),
        unmapped_keys: Vec::new(),
        not_reached_keys: Vec::new(),
        not_looked_at_count: 0,
        output_missing_count: 0,
    };
    (
        CaseRecord {
            suite: mc.suite.clone(),
            case: mc.case.clone(),
            header: "inlist".to_owned(),
            stage_count: 1,
            optional_stages: Vec::new(),
            stages: vec![stage],
            unlisted: mc.unlisted,
            state: CaseState::UnsupportedSuite,
            start_provenance: StartProvenance::None,
            start_controls_needed: Vec::new(),
            reader_error: None,
            refused_keys: Vec::new(),
            refused_groups: Vec::new(),
            unmapped_keys: Vec::new(),
            not_reached_keys: Vec::new(),
            not_looked_at_count: 0,
            late_capture_stages: 0,
            capture_access,
            output_missing_count: 0,
            required_termination: mc.required_termination.clone(),
            finish: false,
            within_target: false,
            target_file_sha256: run_outcome
                .and_then(|ro| ro.target_file_sha256.clone()),
        },
        Vec::new(),
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_case(
    mc: &ManifestCase,
    mesa_dir: &Path,
    defaults: &Defaults,
    tdc: bool,
    captures_dir: Option<&Path>,
    capture_access: CaptureAccess,
    declarations: &BTreeMap<String, OwnedDeclaration>,
    run_outcome: Option<RunOutcome>,
) -> (CaseRecord, Vec<(String, String)>) {
    if mc.suite == "binary" {
        return unsupported_case(mc, capture_access, run_outcome.as_ref());
    }
    let case_dir = mesa_dir.join(&mc.suite).join("test_suite").join(&mc.case);
    let resolved = match resolve_rn_stages(&case_dir) {
        Ok(r) => r,
        Err(msg) => {
            let st = stage_error_record(1, String::new(), msg.clone());
            return (
                CaseRecord {
                    suite: mc.suite.clone(),
                    case: mc.case.clone(),
                    header: String::new(),
                    stage_count: 0,
                    optional_stages: Vec::new(),
                    stages: vec![st],
                    unlisted: mc.unlisted,
                    state: CaseState::ReaderError,
                    start_provenance: StartProvenance::None,
                    start_controls_needed: Vec::new(),
                    reader_error: Some(msg),
                    refused_keys: Vec::new(),
                    refused_groups: vec!["reader_defaults".to_owned()],
                    unmapped_keys: Vec::new(),
                    not_reached_keys: Vec::new(),
                    not_looked_at_count: 0,
                    late_capture_stages: 0,
                    capture_access,
                    output_missing_count: 0,
                    required_termination: mc.required_termination.clone(),
                    finish: false,
                    within_target: false,
                    target_file_sha256: run_outcome
                        .and_then(|ro| ro.target_file_sha256),
                },
                Vec::new(),
            );
        }
    };
    let decl = declarations.get(&mc.case);
    let mut stages = Vec::with_capacity(resolved.active.len());
    let mut key_groups = BTreeSet::new();
    for (idx, header) in resolved.active.iter().enumerate() {
        let (st, kg) = evaluate_stage(
            mc,
            idx + 1,
            header,
            &case_dir,
            &resolved.copies,
            defaults,
            tdc,
            captures_dir,
            decl,
        );
        key_groups.extend(kg);
        stages.push(st);
    }
    (
        rollup_case(mc, resolved, stages, capture_access, run_outcome),
        key_groups.into_iter().collect(),
    )
}

fn rollup_case(
    mc: &ManifestCase,
    resolved: ResolvedStages,
    stages: Vec<StageRecord>,
    capture_access: CaptureAccess,
    run_outcome: Option<RunOutcome>,
) -> CaseRecord {
    let mut refused_keys = BTreeSet::new();
    let mut refused_groups = BTreeSet::new();
    let mut unmapped_keys = BTreeSet::new();
    let mut not_reached_keys = BTreeSet::new();
    let mut start_controls = BTreeSet::new();
    let mut not_looked_at_count = 0usize;
    let mut output_missing_count = 0usize;
    let mut first_error = None;
    for st in &stages {
        refused_keys.extend(st.refused_keys.iter().cloned());
        refused_groups.extend(st.refused_groups.iter().cloned());
        unmapped_keys.extend(st.unmapped_keys.iter().cloned());
        not_reached_keys.extend(st.not_reached_keys.iter().cloned());
        start_controls.extend(st.start_controls_needed.iter().cloned());
        not_looked_at_count += st.not_looked_at_count;
        output_missing_count += st.output_missing_count;
        if first_error.is_none() {
            first_error.clone_from(&st.reader_error);
        }
    }
    let all_accepted = stages
        .iter()
        .all(|s| s.state == CaseState::SettingsAccepted);
    let all_captured = stages
        .iter()
        .all(|s| s.capture_status == CaptureStatus::VerifiedStart);
    let is_own_start = run_outcome.as_ref().and_then(|ro| ro.start_provenance)
        == Some(StartProvenance::OwnStart);
    let (state, start_provenance) = if first_error.is_some() {
        (CaseState::ReaderError, StartProvenance::None)
    } else if !all_accepted {
        (CaseState::Refused, StartProvenance::None)
    } else if output_missing_count > 0 {
        (CaseState::StartsOutputsMissing, StartProvenance::None)
    } else if is_own_start {
        (CaseState::Start, StartProvenance::OwnStart)
    } else if all_captured {
        (CaseState::Start, StartProvenance::SavedState)
    } else {
        (CaseState::SettingsAccepted, StartProvenance::None)
    };
    let (finish, within_target) = if state == CaseState::Start {
        run_outcome
            .as_ref()
            .map_or((false, false), |ro| (ro.finish, ro.within_target))
    } else {
        (false, false)
    };
    let late_capture_stages = if state == CaseState::Start {
        0
    } else {
        stages
            .iter()
            .filter(|s| s.capture_status == CaptureStatus::LateCapture)
            .count()
    };
    CaseRecord {
        suite: mc.suite.clone(),
        case: mc.case.clone(),
        header: resolved.active.last().cloned().unwrap_or_default(),
        stage_count: stages.len(),
        optional_stages: resolved.optional,
        stages,
        unlisted: mc.unlisted,
        state,
        start_provenance,
        start_controls_needed: start_controls.into_iter().collect(),
        reader_error: first_error,
        refused_keys: refused_keys.into_iter().collect(),
        refused_groups: refused_groups.into_iter().collect(),
        unmapped_keys: unmapped_keys.into_iter().collect(),
        not_reached_keys: not_reached_keys.into_iter().collect(),
        not_looked_at_count,
        late_capture_stages,
        capture_access,
        output_missing_count,
        required_termination: mc.required_termination.clone(),
        finish,
        within_target,
        target_file_sha256: run_outcome.and_then(|ro| ro.target_file_sha256),
    }
}

fn collect_start_control(
    group: &str,
    name: &str,
    value: &str,
    source: &str,
    out: &mut BTreeSet<String>,
) {
    if group != "star_job" {
        return;
    }
    let base = name.split('(').next().unwrap_or(name);
    if base == "create_pre_main_sequence_model" && value == ".true." {
        out.insert("create_pre_ms".to_owned());
    } else if base == "load_saved_model" && value == ".true." {
        out.insert("load_mod".to_owned());
    } else if (base == "load_photo" || base == "load_saved_photo")
        && value == ".true."
    {
        out.insert("load_photo".to_owned());
    } else if base.starts_with("relax_")
        && source != "default"
        && value == ".true."
    {
        out.insert("relax".to_owned());
    }
}

/// Checks `<captures-dir>/<suite>/<case>/p<part>_*/manifest.toml` for a
/// matching `(suite, case, part)` with empty `missing_models` and
/// `incomplete_models`, classifying `VerifiedStart` when
/// `[request].first_model == expected_first_model` vs `LateCapture` when a
/// complete capture starts later (or when `expected_first_model` is
/// provisional).
fn stage_capture_status(
    captures_dir: &Path,
    mc: &ManifestCase,
    part: usize,
    expected_first_model: Option<u64>,
) -> CaptureStatus {
    let dir = captures_dir.join(&mc.suite).join(&mc.case);
    let prefix = format!("p{part}_");
    let Ok(rd) = fs::read_dir(&dir) else {
        return CaptureStatus::None;
    };
    let mut best = CaptureStatus::None;
    for entry in rd.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.starts_with(&prefix) {
            continue;
        }
        let manifest = entry.path().join("manifest.toml");
        if let Ok(text) = fs::read_to_string(&manifest) {
            match capture_manifest_status(
                &text,
                &mc.suite,
                &mc.case,
                part,
                expected_first_model,
            ) {
                CaptureStatus::VerifiedStart => {
                    return CaptureStatus::VerifiedStart;
                }
                CaptureStatus::LateCapture => best = CaptureStatus::LateCapture,
                CaptureStatus::None => {}
            }
        }
    }
    best
}

fn capture_manifest_status(
    text: &str,
    suite: &str,
    case: &str,
    part: usize,
    expected_first_model: Option<u64>,
) -> CaptureStatus {
    #[derive(PartialEq, Eq)]
    enum Sec {
        Other,
        Case,
        Request,
    }
    let mut sec = Sec::Other;
    let mut got_suite = None;
    let mut got_case = None;
    let mut got_part = None;
    let mut got_first_model = None;
    let mut missing_ok = false;
    let mut incomplete_ok = false;
    for raw in text.lines() {
        let line = strip_shell_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[case]" {
            sec = Sec::Case;
            continue;
        }
        if line == "[request]" {
            sec = Sec::Request;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            sec = Sec::Other;
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match sec {
            Sec::Case if key == "suite" => {
                got_suite = parse_toml_string(val).ok();
            }
            Sec::Case if key == "case" => {
                got_case = parse_toml_string(val).ok();
            }
            Sec::Case if key == "part" => got_part = val.parse::<usize>().ok(),
            Sec::Request if key == "first_model" => {
                got_first_model = val.parse::<u64>().ok();
            }
            Sec::Request if key == "missing_models" => {
                missing_ok = val.replace(' ', "") == "[]";
            }
            Sec::Request if key == "incomplete_models" => {
                incomplete_ok = val.replace(' ', "") == "[]";
            }
            _ => {}
        }
    }
    let complete = got_suite.as_deref() == Some(suite)
        && got_case.as_deref() == Some(case)
        && got_part == Some(part)
        && missing_ok
        && incomplete_ok;
    if !complete {
        return CaptureStatus::None;
    }
    match (expected_first_model, got_first_model) {
        (Some(exp), Some(got)) if got == exp => CaptureStatus::VerifiedStart,
        (Some(exp), Some(got)) if got > exp => CaptureStatus::LateCapture,
        (None, Some(_)) => CaptureStatus::LateCapture,
        _ => CaptureStatus::None,
    }
}

/// Maps one refused `(group, key)` pair to its single feature-group bucket.
#[must_use]
pub fn classify_refused_group(group: &str, key: &str) -> &'static str {
    if key == "atm_option"
        || key == "atm_t_tau_relation"
        || key == "atm_t_tau_opacity"
        || key.starts_with("atm_")
        || key == "use_t_tau_gradr_factor"
        || (key.starts_with("use_") && key.ends_with("_outer_bc"))
    {
        return "atm";
    }
    if key == "mlt_option"
        || TDC.contains(&key)
        || key.starts_with("tdc_")
        || key == "steps_before_use_tdc"
        || key == "use_ledoux_criterion"
        || key.starts_with("semiconvection_")
        || key.starts_with("thermohaline_")
        || key == "alpha_semiconvection"
        || key.starts_with("overshoot_")
        || key.starts_with("predictive_")
        || key.starts_with("mlt_")
        || key == "use_superad_reduction"
        || key == "okay_to_reduce_gradt_excess"
        || key == "do_conv_premix"
        || key == "make_gradr_sticky_in_solver_iters"
        || key == "include_mlt_pturb_in_thermodynamic_gradients"
    {
        return "convection_tdc";
    }
    if is_stopping_key(key) {
        return "stopping";
    }
    if group == "extras"
        || key.starts_with("use_other_")
        || key.starts_with("x_ctrl")
        || key.starts_with("x_integer_ctrl")
        || key.starts_with("x_logical_ctrl")
        || key.starts_with("x_character_ctrl")
    {
        return "hooks_extras";
    }
    if is_wind_key(key) {
        return "winds_mass_change";
    }
    if group == "kap"
        || group == "eos"
        || key == "zbase"
        || key.starts_with("kap_")
        || key.starts_with("eos_")
        || key == "initial_zfracs"
        || key == "use_type2_opacities"
        || key == "opacity_factor"
        || key == "opacity_min"
        || key == "opacity_max"
        || key == "use_simple_es_for_kap"
        || key == "use_starting_composition_for_kap"
        || key.contains("op_mono")
        || key == "type2_zbase"
    {
        return "opacity_mixture";
    }
    "other"
}

fn is_wind_key(key: &str) -> bool {
    key.starts_with("cool_wind_")
        || key.starts_with("hot_wind_")
        || key == "reimers_scaling_factor"
        || key == "blocker_scaling_factor"
        || key.starts_with("dutch_")
        || key == "mass_change"
        || key == "eps_mdot_factor"
        || key == "max_mdot_redo_cnt"
        || key.starts_with("vink_")
        || key.starts_with("mdot_")
        || key.starts_with("implicit_mdot_")
        || key == "max_tries_for_implicit_wind"
        || key.starts_with("iwind_")
        || key == "min_years_dt_for_redo_mdot"
        || key.starts_with("rotational_mdot_")
        || key.starts_with("surf_omega_div_omega_crit_")
        || key == "rgb_to_agb_wind_switch"
        || key == "max_wind"
        || key == "super_eddington_scaling_factor"
        || key == "super_eddington_wind_ledd_factor"
        || key == "van_loon_scaling_factor"
}

fn is_stopping_key(key: &str) -> bool {
    is_stop_control(key)
        || key.starts_with("xa_central_lower_limit")
        || key.starts_with("xa_surface_")
        || key.starts_with("xa_average_")
        || key.starts_with("max_age")
        || key.ends_with("_core_mass_limit")
        || key.ends_with("_burn_upper_limit")
        || key == "log_l_upper_limit"
        || key == "log_l_lower_limit"
        || key.starts_with("teff_")
        || key.starts_with("log_teff_")
        || key.starts_with("star_mass_m")
        || key == "stop_near_zams"
        || key == "lnuc_div_l_zams_limit"
        || key == "max_abs_rel_run_e_err"
        || key == "center_degeneracy_limit"
        || key == "gamma_center_limit"
        || key.starts_with("log_center_t_limit")
        || key.starts_with("log_center_rho_limit")
        || key == "log_center_density_upper_limit"
        || key == "log_center_temp_lower_limit"
        || key == "log_center_temp_upper_limit"
        || key == "log_rsurf_upper_limit"
        || key == "remnant_mass_min_limit"
        || key == "xa_central_upper_limit_species"
        || key == "when_to_stop_atol"
        || key == "when_to_stop_rtol"
        || key.starts_with("center_ye_limit")
        || key.starts_with("log_xmstar_limit")
        || key == "min_timestep_limit"
        || key == "max_model_number"
}

/// Resolves all active `MESA_SKIP_OPTIONAL=t` stages, output `.mod` names,
/// active `cp` mappings, and skipped optional stages from `<case_dir>/rn`.
///
/// Unknown `if` or `elif` conditionals (anything other than
/// `MESA_SKIP_OPTIONAL`) are explicitly refused instead of guessed.
///
/// # Errors
///
/// Returns an error if `rn` is missing/unreadable, contains an unsupported
/// `if`/`elif` conditional, or declares no stages and no `inlist` file exists.
pub fn resolve_rn_stages(case_dir: &Path) -> Result<ResolvedStages, String> {
    let rn_path = case_dir.join("rn");
    let text = fs::read_to_string(&rn_path)
        .map_err(|e| format!("{}: {e}", rn_path.display()))?;
    let mut stack: Vec<(bool, bool)> = Vec::new();
    let is_active = |st: &[(bool, bool)]| {
        st.iter()
            .all(|&(cond, in_else)| if in_else { !cond } else { cond })
    };
    let mut active = Vec::new();
    let mut active_outputs = Vec::new();
    let mut copies = BTreeMap::new();
    let mut optional = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let stripped = strip_shell_comment(raw).trim();
        if stripped.is_empty() {
            continue;
        }
        if stripped.starts_with("elif ") || stripped.starts_with("elif\t") {
            return Err(format!(
                "{}:{}: unsupported `elif` conditional in `rn`",
                rn_path.display(),
                idx + 1
            ));
        }
        if stripped.starts_with("if ") || stripped.starts_with("if\t") {
            let parent = is_active(&stack);
            let cond = parse_skip_optional_cond(stripped).ok_or_else(|| {
                format!(
                    "{}:{}: unsupported conditional `{stripped}` in `rn`",
                    rn_path.display(),
                    idx + 1
                )
            })?;
            stack.push((cond && parent, false));
            continue;
        }
        if stripped == "else" {
            if let Some((c, _)) = stack.pop() {
                stack.push((c, true));
            }
            continue;
        }
        if stripped == "fi" {
            let _ = stack.pop();
            continue;
        }
        if is_active(&stack) && stripped.starts_with("cp ") {
            let toks: Vec<&str> = stripped.split_whitespace().collect();
            if toks.len() >= 3 {
                copies.insert(toks[2].to_owned(), toks[1].to_owned());
            }
            continue;
        }
        if stripped == "do_one"
            || stripped.starts_with("do_one ")
            || stripped.starts_with("do_one\t")
        {
            let mut toks = stripped.split_whitespace();
            let _ = toks.next();
            let header = toks.next().unwrap_or("inlist").to_owned();
            let out_mod = toks.next().map(str::to_owned);
            if is_active(&stack) {
                active.push(header);
                active_outputs.push(out_mod);
            } else {
                optional.push(header);
            }
        }
    }
    if active.is_empty() {
        if case_dir.join("inlist").is_file() {
            active.push("inlist".to_owned());
            active_outputs.push(None);
        } else {
            return Err(format!(
                "{}: no active `do_one` stage and no `inlist` found",
                rn_path.display()
            ));
        }
    }
    Ok(ResolvedStages {
        active,
        active_outputs,
        copies,
        optional,
    })
}

fn parse_skip_optional_cond(stripped: &str) -> Option<bool> {
    if !stripped.contains("MESA_SKIP_OPTIONAL") {
        return None;
    }
    if stripped.contains("-z") || stripped.contains("==") {
        Some(false)
    } else if stripped.contains("-n") || stripped.contains("!=") {
        Some(true)
    } else {
        None
    }
}

fn strip_shell_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (idx, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '#' if !in_single && !in_double => return &line[..idx],
            _ => {}
        }
    }
    line
}

fn scan_suite_extras(
    mesa_dir: &Path,
    manifest_cases: &[ManifestCase],
) -> BTreeMap<String, Vec<String>> {
    let mut known: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for mc in manifest_cases {
        known
            .entry(mc.suite.as_str())
            .or_default()
            .insert(mc.case.as_str());
    }
    let mut extras = BTreeMap::new();
    for suite in SUITES {
        let dir = mesa_dir.join(suite).join("test_suite");
        let Ok(rd) = fs::read_dir(&dir) else {
            continue;
        };
        let mut names = Vec::new();
        for entry in rd.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if EXCLUDED_DIRS.contains(&name.as_str()) {
                continue;
            }
            if !known
                .get(suite)
                .is_some_and(|set| set.contains(name.as_str()))
            {
                names.push(name);
            }
        }
        names.sort();
        extras.insert(suite.to_owned(), names);
    }
    extras
}

/// Parses the `[metadata]` and `[[cases]]` subset of `case_manifest.toml`.
///
/// # Errors
///
/// Returns an error if a table header or quoted string is malformed, if a
/// `[[cases]]` entry omits `suite` or `case`, or if no cases are present.
pub fn parse_manifest(text: &str) -> Result<Manifest, String> {
    #[derive(PartialEq, Eq)]
    enum Section {
        Other,
        Metadata,
        Case,
    }
    let mut section = Section::Other;
    let mut mesa_release = String::new();
    let mut cases = Vec::new();
    let mut current: Option<BTreeMap<String, String>> = None;
    let flush = |cur: &mut Option<BTreeMap<String, String>>,
                 out: &mut Vec<ManifestCase>|
     -> Result<(), String> {
        let Some(map) = cur.take() else {
            return Ok(());
        };
        let suite = map
            .get("suite")
            .cloned()
            .filter(|s| !s.is_empty())
            .ok_or("`[[cases]]` entry missing `suite`")?;
        let case = map
            .get("case")
            .cloned()
            .filter(|s| !s.is_empty())
            .ok_or("`[[cases]]` entry missing `case`")?;
        out.push(ManifestCase {
            suite,
            case,
            required_termination: map
                .get("required_termination")
                .cloned()
                .unwrap_or_default(),
            reference_status: map
                .get("reference_status")
                .cloned()
                .unwrap_or_default(),
            unlisted: false,
        });
        Ok(())
    };
    for (idx, raw) in text.lines().enumerate() {
        let line = strip_shell_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[cases]]" {
            flush(&mut current, &mut cases)?;
            section = Section::Case;
            current = Some(BTreeMap::new());
            continue;
        }
        if line == "[metadata]" {
            flush(&mut current, &mut cases)?;
            section = Section::Metadata;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            flush(&mut current, &mut cases)?;
            section = Section::Other;
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        match section {
            Section::Metadata if key == "mesa_release" => {
                mesa_release = parse_toml_string(val)
                    .map_err(|e| format!("line {}: {e}", idx + 1))?;
            }
            Section::Case
                if matches!(
                    key,
                    "suite"
                        | "case"
                        | "required_termination"
                        | "reference_status"
                ) =>
            {
                let s = parse_toml_string(val)
                    .map_err(|e| format!("line {}: {e}", idx + 1))?;
                if let Some(map) = current.as_mut() {
                    map.insert(key.to_owned(), s);
                }
            }
            _ => {}
        }
    }
    flush(&mut current, &mut cases)?;
    if cases.is_empty() {
        return Err("manifest contains zero `[[cases]]` entries".to_owned());
    }
    Ok(Manifest {
        mesa_release,
        cases,
    })
}

fn parse_toml_string(raw: &str) -> Result<String, String> {
    if let Some(inner) = raw.strip_prefix('"').and_then(|s| s.strip_suffix('"'))
    {
        return Ok(inner.to_owned());
    }
    if let Some(inner) =
        raw.strip_prefix('\'').and_then(|s| s.strip_suffix('\''))
    {
        return Ok(inner.to_owned());
    }
    Err(format!("expected quoted string, got `{raw}`"))
}

fn load_run_outcome(
    runs_dir: &Path,
    suite: &str,
    case: &str,
) -> Result<Option<RunOutcome>, String> {
    let path = runs_dir.join(suite).join(format!("{case}.json"));
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(&path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let val =
        Value::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let obj = val
        .as_object()
        .ok_or_else(|| format!("{}: expected JSON object", path.display()))?;
    let bool_field = |name: &str| -> Result<bool, String> {
        match obj.get(name) {
            None => Ok(false),
            Some(Value::Bool(b)) => Ok(*b),
            Some(_) => {
                Err(format!("{}: `{name}` must be a boolean", path.display()))
            }
        }
    };
    let finish = bool_field("finish")?;
    let within_target = bool_field("within_target")?;
    if within_target && !finish {
        return Err(format!(
            "{}: `within_target` cannot be true when `finish` is false",
            path.display()
        ));
    }
    let start_provenance = match obj.get("start_provenance") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => match s.as_str() {
            "saved_state" => Some(StartProvenance::SavedState),
            "own_start" => Some(StartProvenance::OwnStart),
            "none" => Some(StartProvenance::None),
            other => {
                return Err(format!(
                    "{}: unknown `start_provenance` `{other}`",
                    path.display()
                ));
            }
        },
        Some(_) => {
            return Err(format!(
                "{}: `start_provenance` must be a string",
                path.display()
            ));
        }
    };
    let target_file_sha256 = match obj.get("target_file_sha256") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(format!(
                "{}: `target_file_sha256` must be a string",
                path.display()
            ));
        }
    };
    Ok(Some(RunOutcome {
        finish,
        within_target,
        start_provenance,
        target_file_sha256,
    }))
}

impl ScoreboardReport {
    /// Serializes the report as canonical [`Value`].
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut root = BTreeMap::new();
        root.insert("schema".to_owned(), Value::from(SCHEMA));
        root.insert(
            "git_rev".to_owned(),
            self.git_rev.as_deref().map_or(Value::Null, Value::from),
        );
        root.insert(
            "mesa_release".to_owned(),
            Value::from(self.mesa_release.as_str()),
        );
        root.insert("tdc_opt_in".to_owned(), Value::Bool(self.tdc_opt_in));
        root.insert(
            "manifest_cases".to_owned(),
            usize_val(self.manifest_cases),
        );
        root.insert(
            "active_stages_by_suite".to_owned(),
            Value::Object(
                self.active_stages_by_suite
                    .iter()
                    .map(|(s, n)| (s.clone(), usize_val(*n)))
                    .collect(),
            ),
        );
        root.insert(
            "optional_stages_by_suite".to_owned(),
            Value::Object(
                self.optional_stages_by_suite
                    .iter()
                    .map(|(s, n)| (s.clone(), usize_val(*n)))
                    .collect(),
            ),
        );
        root.insert(
            "stage_accounting_note".to_owned(),
            Value::from(
                "active_stages_by_suite counts every binary case as 1 unsupported stage and every rn-error case as 1 reader_error placeholder stage",
            ),
        );
        root.insert(
            "within_target_definition".to_owned(),
            Value::from(
                "pinned science targets of the spyres engine (not frozen case_manifest.toml tolerances)",
            ),
        );
        root.insert(
            "suite_extras".to_owned(),
            Value::Object(
                self.suite_extras
                    .iter()
                    .map(|(s, v)| (s.clone(), str_array(v)))
                    .collect(),
            ),
        );
        let mut counts = BTreeMap::new();
        counts.insert("total".to_owned(), self.total.to_json());
        counts.insert(
            "by_suite".to_owned(),
            Value::Object(
                self.by_suite
                    .iter()
                    .map(|(s, c)| (s.clone(), c.to_json()))
                    .collect(),
            ),
        );
        root.insert("counts".to_owned(), Value::Object(counts));
        root.insert("groups".to_owned(), groups_to_json(&self.groups));
        root.insert(
            "start_controls_counts".to_owned(),
            usize_map_to_json(&self.start_controls_counts),
        );
        root.insert("unmapped_keys".to_owned(), str_array(&self.unmapped_keys));
        root.insert(
            "other_unmapped_counts".to_owned(),
            Value::Array(
                self.other_unmapped_counts
                    .iter()
                    .map(|u| {
                        let mut um = BTreeMap::new();
                        um.insert(
                            "key".to_owned(),
                            Value::from(u.key.as_str()),
                        );
                        um.insert("cases".to_owned(), usize_val(u.cases));
                        Value::Object(um)
                    })
                    .collect(),
            ),
        );
        root.insert(
            "cases".to_owned(),
            Value::Array(self.cases.iter().map(case_to_json).collect()),
        );
        Value::Object(root)
    }

    /// One-line headline summary matching the Markdown header.
    #[must_use]
    pub fn headline_line(&self) -> String {
        format!(
            "scoreboard ({} cases, tdc={}, cumulative): settings_accepted {} / start {} / starts_outputs_missing {} / finish {} / within_target {} | saved_state {} / own_start {} / late_capture {} / capture_disallowed {} | refused {} / reader_error {} / unsupported_suite {}",
            self.total.total,
            self.tdc_opt_in,
            self.total.settings_accepted,
            self.total.start,
            self.total.starts_outputs_missing,
            self.total.finish,
            self.total.within_target,
            self.total.starts_from_saved_state,
            self.total.builds_own_start,
            self.total.late_capture,
            self.total.capture_disallowed,
            self.total.refused,
            self.total.reader_error,
            self.total.unsupported_suite,
        )
    }

    /// Renders the scoreboard as a Markdown document.
    #[must_use]
    pub fn render_markdown(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "# SPYRES v0.3.0 Scoreboard\n");
        let _ = writeln!(s, "- {}", self.headline_line());
        let _ = writeln!(
            s,
            "- manifest_cases: {} | mesa_release: {}",
            self.manifest_cases, self.mesa_release
        );
        let _ = writeln!(
            s,
            "- `within_target`: meets the pinned science targets of the `spyres` engine (not the frozen engine's `case_manifest.toml` tolerances)."
        );
        let _ = writeln!(
            s,
            "- `starts_outputs_missing`: cases whose active stages pass with declared `Class::OutputMissing` lines from `--declarations-json` (counted in `settings_accepted`, excluded from `start`)."
        );
        if !self.suite_extras.is_empty() {
            let parts: Vec<String> = self
                .suite_extras
                .iter()
                .map(|(k, v)| format!("{k}: {}", v.join(", ")))
                .collect();
            let _ = writeln!(
                s,
                "- suite_extras (unlisted non-template dirs): {}",
                parts.join("; ")
            );
        }
        let start_parts: Vec<String> = self
            .start_controls_counts
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect();
        let stage_parts: Vec<String> = self
            .active_stages_by_suite
            .iter()
            .map(|(k, v)| {
                let opt =
                    self.optional_stages_by_suite.get(k).copied().unwrap_or(0);
                format!("{k}={v} (opt={opt})")
            })
            .collect();
        let _ = writeln!(
            s,
            "- active_stages_by_suite (includes binary=1/case & reader_error=1/case): {}",
            stage_parts.join(", ")
        );
        let _ = writeln!(
            s,
            "- start_controls_needed (G13, all active stages): {}\n",
            start_parts.join(", ")
        );
        self.write_suite_markdown(&mut s);
        self.write_groups_markdown(&mut s);
        self.write_unmapped_markdown(&mut s);
        self.write_cases_markdown(&mut s);
        s
    }

    fn write_suite_markdown(&self, s: &mut String) {
        let _ = writeln!(s, "## By suite\n");
        let _ = writeln!(
            s,
            "| suite | total | accepted | start | outputs_missing | finish | within_target | saved_state | own_start | late_capture | refused | reader_error | unsupported |"
        );
        let _ = writeln!(
            s,
            "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"
        );
        for (suite, c) in &self.by_suite {
            let _ = writeln!(
                s,
                "| {suite} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                c.total,
                c.settings_accepted,
                c.start,
                c.starts_outputs_missing,
                c.finish,
                c.within_target,
                c.starts_from_saved_state,
                c.builds_own_start,
                c.late_capture,
                c.refused,
                c.reader_error,
                c.unsupported_suite
            );
        }
    }

    fn write_groups_markdown(&self, s: &mut String) {
        let _ = writeln!(s, "\n## Refused feature groups\n");
        let _ = writeln!(s, "| group | cases | keys |");
        let _ = writeln!(s, "| :-- | --: | :-- |");
        for g in FEATURE_GROUPS {
            if let Some(gs) = self.groups.get(g) {
                let keys: Vec<&str> =
                    gs.refused_keys.iter().map(String::as_str).collect();
                let _ = writeln!(
                    s,
                    "| {g} | {} | {} |",
                    gs.case_count,
                    if keys.is_empty() {
                        "-".to_owned()
                    } else {
                        keys.join(", ")
                    }
                );
            }
        }
    }

    fn write_unmapped_markdown(&self, s: &mut String) {
        let _ = writeln!(s, "\n## Unmapped controls (other)\n");
        if self.other_unmapped_counts.is_empty() {
            let _ = writeln!(s, "None.");
            return;
        }
        let _ = writeln!(s, "| key | cases |");
        let _ = writeln!(s, "| :-- | --: |");
        for u in &self.other_unmapped_counts {
            let _ = writeln!(s, "| {} | {} |", u.key, u.cases);
        }
    }

    fn write_cases_markdown(&self, s: &mut String) {
        let _ = writeln!(s, "\n## Cases\n");
        let _ = writeln!(
            s,
            "| suite/case | state | provenance | stages | header | groups | refused / error |"
        );
        let _ = writeln!(s, "| :-- | :-- | :-- | --: | :-- | :-- | :-- |");
        for c in &self.cases {
            let detail = if let Some(err) = &c.reader_error {
                err.replace('|', "/")
            } else if !c.refused_keys.is_empty() {
                c.refused_keys.join(", ")
            } else {
                "-".to_owned()
            };
            let _ = writeln!(
                s,
                "| {}/{} | {} | {} | {} | {} | {} | {} |",
                c.suite,
                c.case,
                c.state.as_str(),
                c.start_provenance.as_str(),
                c.stage_count,
                if c.header.is_empty() { "-" } else { &c.header },
                if c.refused_groups.is_empty() {
                    "-".to_owned()
                } else {
                    c.refused_groups.join(", ")
                },
                detail
            );
        }
    }
}

fn stage_to_json(s: &StageRecord) -> Value {
    let mut m = BTreeMap::new();
    m.insert("part".to_owned(), usize_val(s.part));
    m.insert("header".to_owned(), Value::from(s.header.as_str()));
    m.insert("state".to_owned(), Value::from(s.state.as_str()));
    m.insert(
        "has_verified_capture".to_owned(),
        Value::Bool(s.has_verified_capture),
    );
    m.insert(
        "capture_status".to_owned(),
        Value::from(s.capture_status.as_str()),
    );
    m.insert(
        "expected_first_model".to_owned(),
        s.expected_first_model.map_or(Value::Null, |n| {
            Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
        }),
    );
    m.insert(
        "reader_error".to_owned(),
        s.reader_error.as_deref().map_or(Value::Null, Value::from),
    );
    m.insert(
        "start_controls_needed".to_owned(),
        str_array(&s.start_controls_needed),
    );
    m.insert("refused_keys".to_owned(), str_array(&s.refused_keys));
    m.insert("refused_groups".to_owned(), str_array(&s.refused_groups));
    m.insert("unmapped_keys".to_owned(), str_array(&s.unmapped_keys));
    m.insert(
        "not_reached_keys".to_owned(),
        str_array(&s.not_reached_keys),
    );
    m.insert(
        "not_looked_at_count".to_owned(),
        usize_val(s.not_looked_at_count),
    );
    m.insert(
        "output_missing_count".to_owned(),
        usize_val(s.output_missing_count),
    );
    Value::Object(m)
}

fn case_to_json(c: &CaseRecord) -> Value {
    let mut m = BTreeMap::new();
    m.insert("suite".to_owned(), Value::from(c.suite.as_str()));
    m.insert("case".to_owned(), Value::from(c.case.as_str()));
    m.insert("header".to_owned(), Value::from(c.header.as_str()));
    m.insert("stage_count".to_owned(), usize_val(c.stage_count));
    m.insert("optional_stages".to_owned(), str_array(&c.optional_stages));
    m.insert(
        "stages".to_owned(),
        Value::Array(c.stages.iter().map(stage_to_json).collect()),
    );
    m.insert("unlisted".to_owned(), Value::Bool(c.unlisted));
    m.insert("state".to_owned(), Value::from(c.state.as_str()));
    m.insert(
        "start_provenance".to_owned(),
        Value::from(c.start_provenance.as_str()),
    );
    m.insert(
        "start_controls_needed".to_owned(),
        str_array(&c.start_controls_needed),
    );
    m.insert(
        "reader_error".to_owned(),
        c.reader_error.as_deref().map_or(Value::Null, Value::from),
    );
    m.insert("refused_keys".to_owned(), str_array(&c.refused_keys));
    m.insert("refused_groups".to_owned(), str_array(&c.refused_groups));
    m.insert("unmapped_keys".to_owned(), str_array(&c.unmapped_keys));
    m.insert(
        "not_reached_keys".to_owned(),
        str_array(&c.not_reached_keys),
    );
    m.insert(
        "not_looked_at_count".to_owned(),
        usize_val(c.not_looked_at_count),
    );
    m.insert(
        "required_termination".to_owned(),
        Value::from(c.required_termination.as_str()),
    );
    m.insert(
        "has_late_capture".to_owned(),
        Value::Bool(c.late_capture_stages > 0),
    );
    m.insert(
        "capture_disallowed".to_owned(),
        Value::Bool(c.capture_access == CaptureAccess::Disallowed),
    );
    m.insert(
        "output_missing_count".to_owned(),
        usize_val(c.output_missing_count),
    );
    m.insert("finish".to_owned(), Value::Bool(c.finish));
    m.insert("within_target".to_owned(), Value::Bool(c.within_target));
    m.insert(
        "target_file_sha256".to_owned(),
        c.target_file_sha256
            .as_deref()
            .map_or(Value::Null, Value::from),
    );
    Value::Object(m)
}

fn groups_to_json(groups: &BTreeMap<String, GroupSummary>) -> Value {
    Value::Object(
        groups
            .iter()
            .map(|(g, s)| {
                let mut gm = BTreeMap::new();
                gm.insert("case_count".to_owned(), usize_val(s.case_count));
                gm.insert(
                    "refused_keys".to_owned(),
                    Value::Array(
                        s.refused_keys
                            .iter()
                            .map(|k| Value::from(k.as_str()))
                            .collect(),
                    ),
                );
                (g.clone(), Value::Object(gm))
            })
            .collect(),
    )
}

fn usize_map_to_json(map: &BTreeMap<String, usize>) -> Value {
    Value::Object(
        map.iter()
            .map(|(k, v)| (k.clone(), usize_val(*v)))
            .collect(),
    )
}

fn usize_val(n: usize) -> Value {
    Value::Int(i64::try_from(n).unwrap_or(i64::MAX))
}

fn str_array(items: &[String]) -> Value {
    Value::Array(items.iter().map(|s| Value::from(s.as_str())).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stub_stage(
        part: usize,
        state: CaseState,
        capture_status: CaptureStatus,
    ) -> StageRecord {
        StageRecord {
            part,
            header: format!("inlist_{part}"),
            state,
            has_verified_capture: capture_status
                == CaptureStatus::VerifiedStart,
            capture_status,
            expected_first_model: Some(1),
            reader_error: None,
            start_controls_needed: Vec::new(),
            refused_keys: Vec::new(),
            refused_groups: Vec::new(),
            unmapped_keys: Vec::new(),
            not_reached_keys: Vec::new(),
            not_looked_at_count: 0,
            output_missing_count: 0,
        }
    }

    fn mc(name: &str) -> ManifestCase {
        ManifestCase {
            suite: "star".to_owned(),
            case: name.to_owned(),
            required_termination: "max_model_number".to_owned(),
            reference_status: "mesa_26_4_1".to_owned(),
            unlisted: false,
        }
    }

    fn resolved(n: usize) -> ResolvedStages {
        ResolvedStages {
            active: (1..=n).map(|i| format!("inlist_{i}")).collect(),
            active_outputs: vec![None; n],
            copies: BTreeMap::new(),
            optional: Vec::new(),
        }
    }

    #[test]
    fn accepted_without_capture_is_not_start_or_saved_state() {
        let rec = rollup_case(
            &mc("a"),
            resolved(2),
            vec![
                stub_stage(
                    1,
                    CaseState::SettingsAccepted,
                    CaptureStatus::VerifiedStart,
                ),
                stub_stage(2, CaseState::SettingsAccepted, CaptureStatus::None),
            ],
            CaptureAccess::NotChecked,
            None,
        );
        assert_eq!(rec.state, CaseState::SettingsAccepted);
        assert_eq!(rec.start_provenance, StartProvenance::None);
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            1,
            BTreeMap::new(),
            vec![(rec, Vec::new())],
        );
        assert_eq!(report.total.settings_accepted, 1);
        assert_eq!(report.total.start, 0);
        assert_eq!(report.total.starts_from_saved_state, 0);
        assert_eq!(report.total.builds_own_start, 0);
    }

    #[test]
    fn late_capture_is_reported_separately_and_excluded_from_start() {
        let text = "[case]\nsuite = \"star\"\ncase = \"late\"\npart = 1\n\n\
                    [request]\nfirst_model = 25\nmissing_models = []\n\
                    incomplete_models = []\n";
        assert_eq!(
            capture_manifest_status(text, "star", "late", 1, Some(1)),
            CaptureStatus::LateCapture
        );
        assert_eq!(
            capture_manifest_status(text, "star", "late", 1, None),
            CaptureStatus::LateCapture
        );
        assert_eq!(
            capture_manifest_status(text, "star", "late", 1, Some(25)),
            CaptureStatus::VerifiedStart
        );
        let rec = rollup_case(
            &mc("late"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::LateCapture,
            )],
            CaptureAccess::NotChecked,
            None,
        );
        assert_eq!(rec.state, CaseState::SettingsAccepted);
        assert!(rec.late_capture_stages > 0);
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            1,
            BTreeMap::new(),
            vec![(rec, Vec::new())],
        );
        assert_eq!(report.total.settings_accepted, 1);
        assert_eq!(report.total.start, 0);
        assert_eq!(report.total.starts_from_saved_state, 0);
        assert_eq!(report.total.late_capture, 1);
    }

    #[test]
    fn cumulative_counts_are_monotonic_across_all_states() {
        let c_wt = rollup_case(
            &mc("wt"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::VerifiedStart,
            )],
            CaptureAccess::NotChecked,
            Some(RunOutcome {
                finish: true,
                within_target: true,
                start_provenance: None,
                target_file_sha256: Some("abc123".to_owned()),
            }),
        );
        let c_fin = rollup_case(
            &mc("fin"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::VerifiedStart,
            )],
            CaptureAccess::NotChecked,
            Some(RunOutcome {
                finish: true,
                within_target: false,
                start_provenance: None,
                target_file_sha256: None,
            }),
        );
        let c_start = rollup_case(
            &mc("st"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::VerifiedStart,
            )],
            CaptureAccess::NotChecked,
            None,
        );
        let c_acc = rollup_case(
            &mc("acc"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::None,
            )],
            CaptureAccess::NotChecked,
            None,
        );
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            4,
            BTreeMap::new(),
            vec![
                (c_wt, Vec::new()),
                (c_fin, Vec::new()),
                (c_start, Vec::new()),
                (c_acc, Vec::new()),
            ],
        );
        assert_eq!(report.total.settings_accepted, 4);
        assert_eq!(report.total.start, 3);
        assert_eq!(report.total.finish, 2);
        assert_eq!(report.total.within_target, 1);
        assert_eq!(report.total.starts_from_saved_state, 3);
        assert!(report.total.settings_accepted >= report.total.start);
        assert!(report.total.start >= report.total.finish);
        assert!(report.total.finish >= report.total.within_target);
    }

    #[test]
    fn accepted_with_own_start_counts_builds_own_start() {
        let rec = rollup_case(
            &mc("c"),
            resolved(1),
            vec![stub_stage(
                1,
                CaseState::SettingsAccepted,
                CaptureStatus::None,
            )],
            CaptureAccess::NotChecked,
            Some(RunOutcome {
                finish: false,
                within_target: false,
                start_provenance: Some(StartProvenance::OwnStart),
                target_file_sha256: None,
            }),
        );
        assert_eq!(rec.state, CaseState::Start);
        assert_eq!(rec.start_provenance, StartProvenance::OwnStart);
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            1,
            BTreeMap::new(),
            vec![(rec, Vec::new())],
        );
        assert_eq!(report.total.settings_accepted, 1);
        assert_eq!(report.total.start, 1);
        assert_eq!(report.total.builds_own_start, 1);
        assert_eq!(report.total.starts_from_saved_state, 0);
    }

    #[test]
    fn multi_stage_refusal_in_stage1_blocks_case_even_if_stage2_accepted() {
        let mut s1 =
            stub_stage(1, CaseState::Refused, CaptureStatus::VerifiedStart);
        s1.refused_keys = vec!["atm_option".to_owned()];
        s1.refused_groups = vec!["atm".to_owned()];
        let s2 = stub_stage(
            2,
            CaseState::SettingsAccepted,
            CaptureStatus::VerifiedStart,
        );
        let rec = rollup_case(
            &mc("d"),
            resolved(2),
            vec![s1, s2],
            CaptureAccess::NotChecked,
            None,
        );
        assert_eq!(rec.state, CaseState::Refused);
        assert_eq!(rec.start_provenance, StartProvenance::None);
        assert_eq!(rec.refused_keys, vec!["atm_option"]);
    }

    #[test]
    fn extras_decl_flag_is_rejected() {
        let args = vec![
            "--manifest".to_owned(),
            "m.toml".to_owned(),
            "--mesa-dir".to_owned(),
            "d".to_owned(),
            "--extras-decl".to_owned(),
            "e.json".to_owned(),
        ];
        assert!(parse_args(&args).is_err());
    }

    #[test]
    fn other_unmapped_counts_sorted_desc_then_key() {
        let mut r1 = rollup_case(
            &mc("c1"),
            resolved(1),
            vec![stub_stage(1, CaseState::Refused, CaptureStatus::None)],
            CaptureAccess::NotChecked,
            None,
        );
        r1.unmapped_keys = vec!["zeta".to_owned(), "alpha".to_owned()];
        let mut r2 = rollup_case(
            &mc("c2"),
            resolved(1),
            vec![stub_stage(1, CaseState::Refused, CaptureStatus::None)],
            CaptureAccess::NotChecked,
            None,
        );
        r2.unmapped_keys = vec!["beta".to_owned(), "alpha".to_owned()];
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            2,
            BTreeMap::new(),
            vec![(r1, Vec::new()), (r2, Vec::new())],
        );
        assert_eq!(
            report.other_unmapped_counts,
            vec![
                UnmappedCount {
                    key: "alpha".to_owned(),
                    cases: 2
                },
                UnmappedCount {
                    key: "beta".to_owned(),
                    cases: 1
                },
                UnmappedCount {
                    key: "zeta".to_owned(),
                    cases: 1
                },
            ]
        );
    }

    #[test]
    fn relax_default_true_does_not_count_as_active_relax_step() {
        let mut out = BTreeSet::new();
        collect_start_control(
            "star_job",
            "relax_angular_momentum_constant_omega_center",
            ".true.",
            "default",
            &mut out,
        );
        assert!(out.is_empty());
        collect_start_control(
            "star_job",
            "relax_initial_mass",
            ".true.",
            "inlist:3",
            &mut out,
        );
        assert!(out.contains("relax"));
    }
}
