// SPDX-License-Identifier: GPL-3.0-or-later
//! The `spyres-lab scoreboard` command (`G11`, `#2205`).
//!
//! ```text
//! spyres-lab scoreboard --manifest PATH --mesa-dir PATH
//!                       [--tdc] [--extras-decl PATH] [--runs-dir PATH]
//!                       [--include-unlisted] [--git-rev REV]
//!                       [--json-out PATH] [--md-out PATH]
//! ```
//!
//! Runs every case in `case_manifest.toml` through [`crate::intake`]
//! unchanged, resolves the scored header inlist from each case's `rn` script,
//! separates the four headline states (`start`, `starts_outputs_missing`,
//! `finish`, `within_target`), tracks start provenance separately
//! (`starts_from_saved_state` vs `builds_own_start`), surfaces reader errors
//! and unsupported suites explicitly, and groups every refused control into a
//! single feature bucket with an `other` / `unmapped_keys` catch-all.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use crate::intake::{
    is_stop_not_reached, CaseConfig, Class, STOPS_NOT_IMPLEMENTED, TDC,
};
use crate::json::Value;

/// Usage string for `spyres-lab scoreboard`.
pub const USAGE: &str = "  spyres-lab scoreboard --manifest PATH \
--mesa-dir PATH [--tdc] [--extras-decl PATH] [--runs-dir PATH] \
[--include-unlisted] [--git-rev REV] [--json-out PATH] [--md-out PATH]";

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

/// Disjoint intake/suite state for one case.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CaseState {
    /// Accepted with no refusals and no unwritten output-only hooks.
    Start,
    /// Accepted only because output-only hooks are declared not written.
    StartsOutputsMissing,
    /// Blocked by one or more refused controls (not covered by declarations).
    Refused,
    /// Intake or `rn`/header resolution failed with an explicit error.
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
            Self::Refused => "refused",
            Self::ReaderError => "reader_error",
            Self::UnsupportedSuite => "unsupported_suite",
        }
    }
}

/// Whether a starting case loads a frozen capture or builds its own start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StartProvenance {
    /// Loaded from a frozen-engine saved state.
    SavedState,
    /// Builds or loads its own starting model without a frozen capture.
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

/// Per-case result stored in the scoreboard report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaseRecord {
    /// Suite name.
    pub suite: String,
    /// Case directory name.
    pub case: String,
    /// Scored header inlist file name (empty when unresolved).
    pub header: String,
    /// Number of `do_one` stages in `rn`.
    pub stage_count: usize,
    /// Whether this case was unlisted in the manifest (`--include-unlisted`).
    pub unlisted: bool,
    /// Disjoint case state.
    pub state: CaseState,
    /// Start provenance (`saved_state`, `own_start`, or `none`).
    pub start_provenance: StartProvenance,
    /// Start-model categories requested by the case (for G13).
    pub start_controls_needed: Vec<String>,
    /// Reader/resolution error message, if any.
    pub reader_error: Option<String>,
    /// Output-only hooks declared not written for this case.
    pub output_only_hooks: Vec<String>,
    /// Sorted refused control keys.
    pub refused_keys: Vec<String>,
    /// Sorted feature groups holding this case's refused keys or reader error.
    pub refused_groups: Vec<String>,
    /// Sorted refused keys that landed in `other`.
    pub unmapped_keys: Vec<String>,
    /// Sorted `not_reached` control keys.
    pub not_reached_keys: Vec<String>,
    /// Count of `not_looked_at` controls.
    pub not_looked_at_count: usize,
    /// Manifest `required_termination`.
    pub required_termination: String,
    /// Whether the case finished from a run report.
    pub finish: bool,
    /// Whether the case met manifest tolerances from a run report.
    pub within_target: bool,
}

/// Aggregate counts for all cases or one suite.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Counts {
    /// Total cases counted.
    pub total: usize,
    /// Full starts (excludes `starts_outputs_missing`).
    pub start: usize,
    /// Starts only because output-only hooks are declared not written.
    pub starts_outputs_missing: usize,
    /// Cases with `finish == true`.
    pub finish: usize,
    /// Cases with `within_target == true`.
    pub within_target: usize,
    /// Starting cases loaded from a frozen-engine capture.
    pub starts_from_saved_state: usize,
    /// Starting cases that build/load their own start.
    pub builds_own_start: usize,
    /// Cases with a reader or header-resolution error.
    pub reader_error: usize,
    /// Cases in an unsupported suite.
    pub unsupported_suite: usize,
    /// Cases blocked by refused controls.
    pub refused: usize,
}

impl Counts {
    fn record(&mut self, r: &CaseRecord) {
        self.total += 1;
        match r.state {
            CaseState::Start => self.start += 1,
            CaseState::StartsOutputsMissing => {
                self.starts_outputs_missing += 1;
            }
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
        if matches!(r.state, CaseState::Start | CaseState::StartsOutputsMissing)
        {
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
    /// Number of cases blocked by this group.
    pub case_count: usize,
    /// Sorted unique refused keys in this group.
    pub refused_keys: BTreeSet<String>,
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
    /// Counts per feature group.
    pub groups: BTreeMap<String, GroupSummary>,
    /// Counts per G13 start-control category.
    pub start_controls_counts: BTreeMap<String, usize>,
    /// Sorted union of refused keys that landed in `other`.
    pub unmapped_keys: Vec<String>,
    /// Sorted per-case records.
    pub cases: Vec<CaseRecord>,
}

/// Optional run-artifact outcome loaded from `--runs-dir`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RunOutcome {
    finish: bool,
    within_target: bool,
    start_provenance: Option<StartProvenance>,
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
    /// Optional file or directory declaring output-only hooks.
    pub extras_decl: Option<PathBuf>,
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

/// Parses CLI arguments for `spyres-lab scoreboard`.
fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut manifest = None;
    let mut mesa_dir = None;
    let mut tdc = false;
    let mut extras_decl = None;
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
            "--extras-decl" => extras_decl = Some(PathBuf::from(next_val()?)),
            "--runs-dir" => runs_dir = Some(PathBuf::from(next_val()?)),
            "--include-unlisted" => include_unlisted = true,
            "--git-rev" => git_rev = Some(next_val()?),
            "--json-out" => json_out = Some(PathBuf::from(next_val()?)),
            "--md-out" => md_out = Some(PathBuf::from(next_val()?)),
            _ => return Err(format!("unknown option `{flag}`\n{USAGE}")),
        }
    }
    Ok(Options {
        manifest: manifest
            .ok_or_else(|| format!("`--manifest` is required\n{USAGE}"))?,
        mesa_dir: mesa_dir
            .ok_or_else(|| format!("`--mesa-dir` is required\n{USAGE}"))?,
        tdc,
        extras_decl,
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
/// malformed manifests/declarations/run reports, or failed output writes.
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
/// Returns an error if the manifest, declarations, or run reports are invalid
/// or unreadable.
pub fn build_report(opts: &Options) -> Result<ScoreboardReport, String> {
    let manifest_text = fs::read_to_string(&opts.manifest)
        .map_err(|e| format!("{}: {e}", opts.manifest.display()))?;
    let manifest = parse_manifest(&manifest_text)
        .map_err(|e| format!("{}: {e}", opts.manifest.display()))?;
    let manifest_cases = manifest.cases.len();
    let extras_decl = match &opts.extras_decl {
        Some(path) => load_extras_decl(path)?,
        None => BTreeMap::new(),
    };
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
    // Keep only non-empty entries for clean canonical output.
    suite_extras.retain(|_, v| !v.is_empty());

    let mut pairs = Vec::with_capacity(all_cases.len());
    for mc in &all_cases {
        let key = format!("{}/{}", mc.suite, mc.case);
        let decl = extras_decl.get(&key).map_or_default(Vec::as_slice);
        let run_outcome = match &opts.runs_dir {
            Some(dir) => load_run_outcome(dir, &mc.suite, &mc.case)?,
            None => None,
        };
        pairs.push(evaluate_case(
            mc,
            &opts.mesa_dir,
            opts.tdc,
            decl,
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
    let mut groups: BTreeMap<String, GroupSummary> = FEATURE_GROUPS
        .iter()
        .map(|g| ((*g).to_owned(), GroupSummary::default()))
        .collect();
    let mut start_controls_counts: BTreeMap<String, usize> = START_CATEGORIES
        .iter()
        .map(|c| ((*c).to_owned(), 0))
        .collect();
    let mut unmapped = BTreeSet::new();
    let mut cases = Vec::with_capacity(pairs.len());

    for (rec, key_groups) in pairs {
        total.record(&rec);
        by_suite.entry(rec.suite.clone()).or_default().record(&rec);
        for g in &rec.refused_groups {
            let entry = groups.entry(g.clone()).or_default();
            entry.case_count += 1;
        }
        for (grp, key) in key_groups {
            groups
                .entry(grp.clone())
                .or_default()
                .refused_keys
                .insert(key.clone());
            if grp == "other" {
                unmapped.insert(key);
            }
        }
        for cat in &rec.start_controls_needed {
            *start_controls_counts.entry(cat.clone()).or_default() += 1;
        }
        cases.push(rec);
    }

    ScoreboardReport {
        git_rev,
        mesa_release,
        tdc_opt_in,
        manifest_cases,
        suite_extras,
        total,
        by_suite,
        groups,
        start_controls_counts,
        unmapped_keys: unmapped.into_iter().collect(),
        cases,
    }
}

/// Findings extracted from one parsed `CaseConfig::report`.
struct IntakeFindings {
    refused_keys: BTreeSet<String>,
    refused_groups: BTreeSet<String>,
    unmapped_keys: BTreeSet<String>,
    key_groups: BTreeSet<(String, String)>,
    not_reached_keys: BTreeSet<String>,
    not_looked_at_count: usize,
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
            Class::NotLookedAt => f.not_looked_at_count += 1,
            _ => {}
        }
    }
    f
}

fn unsupported_suite_record(
    mc: &ManifestCase,
    output_only_hooks: Vec<String>,
) -> CaseRecord {
    CaseRecord {
        suite: mc.suite.clone(),
        case: mc.case.clone(),
        header: String::new(),
        stage_count: 0,
        unlisted: mc.unlisted,
        state: CaseState::UnsupportedSuite,
        start_provenance: StartProvenance::None,
        start_controls_needed: Vec::new(),
        reader_error: None,
        output_only_hooks,
        refused_keys: Vec::new(),
        refused_groups: Vec::new(),
        unmapped_keys: Vec::new(),
        not_reached_keys: Vec::new(),
        not_looked_at_count: 0,
        required_termination: mc.required_termination.clone(),
        finish: false,
        within_target: false,
    }
}

/// Evaluates a single manifest case against `<mesa-dir>`.
fn evaluate_case(
    mc: &ManifestCase,
    mesa_dir: &Path,
    tdc: bool,
    output_only_hooks: &[String],
    run_outcome: Option<RunOutcome>,
) -> (CaseRecord, Vec<(String, String)>) {
    let mut decl: Vec<String> = output_only_hooks
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    decl.sort();
    decl.dedup();
    if mc.suite == "binary" {
        return (unsupported_suite_record(mc, decl), Vec::new());
    }
    let case_dir = mesa_dir.join(&mc.suite).join("test_suite").join(&mc.case);
    let (header, stage_count) = match resolve_rn_stages(&case_dir) {
        Ok(res) => res,
        Err(msg) => {
            return (
                reader_error_record(mc, String::new(), 0, msg, decl, vec![]),
                Vec::new(),
            );
        }
    };
    let parsed =
        match CaseConfig::read_with(&case_dir.join(&header), mesa_dir, tdc) {
            Ok(c) => c,
            Err(e) => {
                return (
                    reader_error_record(
                        mc,
                        header,
                        stage_count,
                        e.to_string(),
                        decl,
                        vec![],
                    ),
                    Vec::new(),
                );
            }
        };
    let f = collect_intake_findings(&parsed);
    let decl_set: BTreeSet<&str> = decl.iter().map(String::as_str).collect();
    let state = if f
        .refused_keys
        .iter()
        .any(|k| !decl_set.contains(k.as_str()))
    {
        CaseState::Refused
    } else if !decl.is_empty() {
        CaseState::StartsOutputsMissing
    } else {
        CaseState::Start
    };
    let (finish, within_target, start_provenance) = match state {
        CaseState::Start | CaseState::StartsOutputsMissing => run_outcome
            .map_or((false, false, StartProvenance::SavedState), |ro| {
                (
                    ro.finish,
                    ro.within_target,
                    ro.start_provenance.unwrap_or(StartProvenance::SavedState),
                )
            }),
        _ => (false, false, StartProvenance::None),
    };
    (
        CaseRecord {
            suite: mc.suite.clone(),
            case: mc.case.clone(),
            header,
            stage_count,
            unlisted: mc.unlisted,
            state,
            start_provenance,
            start_controls_needed: f.start_controls.into_iter().collect(),
            reader_error: None,
            output_only_hooks: decl,
            refused_keys: f.refused_keys.into_iter().collect(),
            refused_groups: f.refused_groups.into_iter().collect(),
            unmapped_keys: f.unmapped_keys.into_iter().collect(),
            not_reached_keys: f.not_reached_keys.into_iter().collect(),
            not_looked_at_count: f.not_looked_at_count,
            required_termination: mc.required_termination.clone(),
            finish,
            within_target,
        },
        f.key_groups.into_iter().collect(),
    )
}

fn reader_error_record(
    mc: &ManifestCase,
    header: String,
    stage_count: usize,
    msg: String,
    output_only_hooks: Vec<String>,
    start_controls_needed: Vec<String>,
) -> CaseRecord {
    CaseRecord {
        suite: mc.suite.clone(),
        case: mc.case.clone(),
        header,
        stage_count,
        unlisted: mc.unlisted,
        state: CaseState::ReaderError,
        start_provenance: StartProvenance::None,
        start_controls_needed,
        reader_error: Some(msg),
        output_only_hooks,
        refused_keys: Vec::new(),
        refused_groups: vec!["reader_defaults".to_owned()],
        unmapped_keys: Vec::new(),
        not_reached_keys: Vec::new(),
        not_looked_at_count: 0,
        required_termination: mc.required_termination.clone(),
        finish: false,
        within_target: false,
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
    if key.starts_with("use_other_")
        || key.starts_with("x_ctrl")
        || key.starts_with("x_integer_ctrl")
        || key.starts_with("x_logical_ctrl")
        || key.starts_with("x_character_ctrl")
    {
        return "hooks_extras";
    }
    if key.starts_with("cool_wind_")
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
    {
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

fn is_stopping_key(key: &str) -> bool {
    STOPS_NOT_IMPLEMENTED.contains(&key)
        || is_stop_not_reached(key)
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

/// Resolves `(scored_header, stage_count)` from `<case_dir>/rn`.
///
/// # Errors
///
/// Returns an error if `rn` is missing/unreadable or if no header inlist is
/// found.
pub fn resolve_rn_stages(case_dir: &Path) -> Result<(String, usize), String> {
    let rn_path = case_dir.join("rn");
    let text = fs::read_to_string(&rn_path)
        .map_err(|e| format!("{}: {e}", rn_path.display()))?;
    let mut stages = Vec::new();
    for raw in text.lines() {
        let stripped = strip_shell_comment(raw).trim();
        if stripped == "do_one"
            || stripped.starts_with("do_one ")
            || stripped.starts_with("do_one\t")
        {
            let mut toks = stripped.split_whitespace();
            let _ = toks.next();
            let header = toks.next().unwrap_or("inlist");
            stages.push(header.to_owned());
        }
    }
    if let Some(last) = stages.last() {
        let path = case_dir.join(last);
        if !path.is_file() {
            return Err(format!(
                "{}: scored header `{last}` not found",
                rn_path.display()
            ));
        }
        return Ok((last.clone(), stages.len()));
    }
    let fallback = case_dir.join("inlist");
    if fallback.is_file() {
        return Ok(("inlist".to_owned(), 0));
    }
    Err(format!(
        "{}: no `do_one` stage and no `inlist` found",
        rn_path.display()
    ))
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
            let in_manifest = known
                .get(suite)
                .is_some_and(|set| set.contains(name.as_str()));
            if !in_manifest {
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
            Section::Case => {
                if matches!(
                    key,
                    "suite"
                        | "case"
                        | "required_termination"
                        | "reference_status"
                ) {
                    let s = parse_toml_string(val)
                        .map_err(|e| format!("line {}: {e}", idx + 1))?;
                    if let Some(map) = current.as_mut() {
                        map.insert(key.to_owned(), s);
                    }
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

fn load_extras_decl(
    path: &Path,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = fs::read_dir(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| {
                p.is_file()
                    && matches!(
                        p.extension().and_then(|s| s.to_str()),
                        Some("json" | "toml")
                    )
            })
            .collect();
        entries.sort();
        for file in entries {
            merge_extras_file(&file, &mut out)?;
        }
        return Ok(out);
    }
    merge_extras_file(path, &mut out)?;
    Ok(out)
}

fn merge_extras_file(
    path: &Path,
    out: &mut BTreeMap<String, Vec<String>>,
) -> Result<(), String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let parsed = if ext == "json" || text.trim_start().starts_with('{') {
        parse_extras_json(&text)
    } else {
        parse_extras_toml(&text)
    }
    .map_err(|e| format!("{}: {e}", path.display()))?;
    for (k, mut v) in parsed {
        let entry = out.entry(k).or_default();
        entry.append(&mut v);
        entry.sort();
        entry.dedup();
    }
    Ok(())
}

fn parse_extras_json(
    text: &str,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    let val = Value::parse(text).map_err(|e| e.to_string())?;
    let root = val
        .as_object()
        .ok_or("extras declaration JSON must be an object")?;
    let map = root.get("cases").and_then(Value::as_object).unwrap_or(root);
    let mut out = BTreeMap::new();
    for (case_key, hooks_val) in map {
        let arr = hooks_val.as_array().ok_or_else(|| {
            format!("extras declaration `{case_key}` must map to an array")
        })?;
        let mut hooks = Vec::with_capacity(arr.len());
        for item in arr {
            let s = item.as_str().ok_or_else(|| {
                format!("extras declaration `{case_key}` holds non-string")
            })?;
            hooks.push(s.to_ascii_lowercase());
        }
        out.insert(case_key.clone(), hooks);
    }
    Ok(out)
}

fn parse_extras_toml(
    text: &str,
) -> Result<BTreeMap<String, Vec<String>>, String> {
    let mut out: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut in_table = false;
    for (idx, raw) in text.lines().enumerate() {
        let line = strip_shell_comment(raw).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[output_only_hooks]" {
            in_table = true;
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            in_table = false;
            continue;
        }
        if !in_table {
            continue;
        }
        let Some((k, v)) = line.split_once('=') else {
            return Err(format!("line {}: expected `key = [...]`", idx + 1));
        };
        let key = parse_toml_string(k.trim())
            .or_else(|_| Ok::<String, String>(k.trim().to_owned()))?;
        let inner = v
            .trim()
            .strip_prefix('[')
            .and_then(|s| s.strip_suffix(']'))
            .ok_or_else(|| format!("line {}: expected array", idx + 1))?;
        let mut hooks = Vec::new();
        for tok in inner.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            hooks.push(
                parse_toml_string(t)
                    .map_err(|e| format!("line {}: {e}", idx + 1))?
                    .to_ascii_lowercase(),
            );
        }
        out.insert(key, hooks);
    }
    Ok(out)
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
    Ok(Some(RunOutcome {
        finish,
        within_target,
        start_provenance,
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

        root.insert(
            "groups".to_owned(),
            Value::Object(
                self.groups
                    .iter()
                    .map(|(g, s)| {
                        let mut gm = BTreeMap::new();
                        gm.insert(
                            "case_count".to_owned(),
                            usize_val(s.case_count),
                        );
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
            ),
        );
        root.insert(
            "start_controls_counts".to_owned(),
            Value::Object(
                self.start_controls_counts
                    .iter()
                    .map(|(k, v)| (k.clone(), usize_val(*v)))
                    .collect(),
            ),
        );
        root.insert("unmapped_keys".to_owned(), str_array(&self.unmapped_keys));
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
            "scoreboard ({} cases, tdc={}): start {} / starts_outputs_missing {} / finish {} / within_target {} | saved_state {} / own_start {} | refused {} / reader_error {} / unsupported_suite {}",
            self.total.total,
            self.tdc_opt_in,
            self.total.start,
            self.total.starts_outputs_missing,
            self.total.finish,
            self.total.within_target,
            self.total.starts_from_saved_state,
            self.total.builds_own_start,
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
        let _ = writeln!(
            s,
            "- start_controls_needed (G13, scored stage): {}\n",
            start_parts.join(", ")
        );

        let _ = writeln!(s, "## By suite\n");
        let _ = writeln!(
            s,
            "| suite | total | start | outputs_missing | finish | within_target | saved_state | own_start | refused | reader_error | unsupported |"
        );
        let _ = writeln!(
            s,
            "| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |"
        );
        for (suite, c) in &self.by_suite {
            let _ = writeln!(
                s,
                "| {suite} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
                c.total,
                c.start,
                c.starts_outputs_missing,
                c.finish,
                c.within_target,
                c.starts_from_saved_state,
                c.builds_own_start,
                c.refused,
                c.reader_error,
                c.unsupported_suite
            );
        }

        self.write_groups_markdown(&mut s);
        self.write_cases_markdown(&mut s);
        s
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
        if !self.unmapped_keys.is_empty() {
            let _ = writeln!(
                s,
                "\nUnmapped keys: {}\n",
                self.unmapped_keys.join(", ")
            );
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
            } else if !c.output_only_hooks.is_empty() {
                format!("outputs missing: {}", c.output_only_hooks.join(", "))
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

fn case_to_json(c: &CaseRecord) -> Value {
    let mut m = BTreeMap::new();
    m.insert("suite".to_owned(), Value::from(c.suite.as_str()));
    m.insert("case".to_owned(), Value::from(c.case.as_str()));
    m.insert("header".to_owned(), Value::from(c.header.as_str()));
    m.insert("stage_count".to_owned(), usize_val(c.stage_count));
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
    m.insert(
        "output_only_hooks".to_owned(),
        str_array(&c.output_only_hooks),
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
    m.insert("finish".to_owned(), Value::Bool(c.finish));
    m.insert("within_target".to_owned(), Value::Bool(c.within_target));
    Value::Object(m)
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

    fn stub_case(
        name: &str,
        state: CaseState,
        prov: StartProvenance,
    ) -> (CaseRecord, Vec<(String, String)>) {
        (
            CaseRecord {
                suite: "star".to_owned(),
                case: name.to_owned(),
                header: "inlist".to_owned(),
                stage_count: 1,
                unlisted: false,
                state,
                start_provenance: prov,
                start_controls_needed: Vec::new(),
                reader_error: None,
                output_only_hooks: Vec::new(),
                refused_keys: Vec::new(),
                refused_groups: Vec::new(),
                unmapped_keys: Vec::new(),
                not_reached_keys: Vec::new(),
                not_looked_at_count: 0,
                required_termination: "max_model_number".to_owned(),
                finish: false,
                within_target: false,
            },
            Vec::new(),
        )
    }

    #[test]
    fn saved_state_and_own_start_counts_are_separate() {
        let report = assemble_report(
            None,
            "26.4.1".to_owned(),
            false,
            2,
            BTreeMap::new(),
            vec![
                stub_case(
                    "saved_case",
                    CaseState::Start,
                    StartProvenance::SavedState,
                ),
                stub_case(
                    "own_case",
                    CaseState::StartsOutputsMissing,
                    StartProvenance::OwnStart,
                ),
            ],
        );
        assert_eq!(report.total.start, 1);
        assert_eq!(report.total.starts_outputs_missing, 1);
        assert_eq!(report.total.starts_from_saved_state, 1);
        assert_eq!(report.total.builds_own_start, 1);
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
