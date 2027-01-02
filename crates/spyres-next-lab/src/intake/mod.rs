// SPDX-License-Identifier: GPL-3.0-or-later
//! Case intake (`#2225`, decision L-v030-case-physics): the settings of a
//! lab run of a MESA `26.4.1` case come from the case's own inlists.
//!
//! [`CaseConfig::read`] reads the `&star_job`, `&controls`, `&kap` and
//! `&eos` namelists of the header inlist and the extra inlists it names,
//! in MESA's order, refusing a name that is not a member, a value of the
//! wrong type and a subscript on a scalar. Every member of the four groups
//! then gets a class, defaults included:
//!
//! - *honoured*: the engine does what MESA does with this value;
//! - *borrowed*: taken from the frozen engine (start state, tables);
//! - *shortcut*: a recorded simplification, accepted without allowance;
//! - *inert*: output, terminal and include controls;
//! - *at default*: not read by the engine, and at a MESA default that
//!   turns nothing on, for a reason the table records;
//! - *not looked at yet*: not read by the engine and at MESA's default,
//!   with no reason recorded yet (counted in the run record, listed in
//!   `intake.txt`);
//! - *not reached*: a feature the engine lacks that MESA turns on only
//!   after a condition the history row can test (the AGB wind, a stop
//!   condition); the run starts and stops with an error when it holds;
//! - *refused*: the case asks for something the engine does not do. MESA
//!   defaults count: a default that turns physics on (`MLT_option =
//!   'TDC'`, the wind blend, MESA's mesh refinements) is refused while the
//!   engine lacks it.
//!
//! [`CaseConfig::from_inlists`] stops on every refusal not named in the
//! allowance list (`STAR_ALLOW_MISSING` in `star_run`: full control
//! names, no patterns), and on an allowed name that nothing refuses. `&pgstar` is not read (plotting only).

mod core;
pub mod extras;
mod infall;
pub mod initial;
mod irradiation;
pub mod levels;
mod output_only;
pub mod read;
pub mod receipt_coverage;
pub mod rotation;
mod silent;
pub mod start;
mod table;
mod winds;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use spyres_next_engine::error::ConfigError;
use spyres_schema::ControlValue;

pub use read::Defaults;
pub(crate) use table::{is_stop_control, TDC};
pub use table::{
    table_names, CaseStops, EOS_KAP_INCLUDE_KEYS, INERT_PREFIXES, NAMED,
    PRE_MS_MAPPED_KEYS, PRE_MS_RADIATIVE_CORE_THRESHOLDS,
};
pub use winds::KEYS as WIND_KEYS;

use read::{Effective, Entry, FType};
use spyres_next_star::hooks::{ControlUse, Declaration, OtherUse};
use spyres_next_star::mesa_limits::{LimitClass, MesaLimitControls, MesaValue};
use spyres_next_star::not_reached::{NotReached, Reach};
use spyres_next_star::recipe::StarConfig;

/// How the run treats one control.
#[derive(Debug, Clone, PartialEq)]
pub enum Class {
    /// The engine does what MESA does with this value.
    Honoured(String),
    /// Taken from the frozen engine.
    Borrowed(String),
    /// A recorded simplification, accepted without allowance.
    Shortcut(String),
    /// Output, terminal or include control.
    Inert(&'static str),
    /// As [`Self::Inert`], with the reason the case's hook set declares.
    InertByCase(String),
    /// Not read by the engine; at a MESA default that turns nothing on,
    /// for the reason given.
    AtDefault(&'static str),
    /// Not read by the engine and at MESA's default, with no reason in
    /// the table yet: counted and listed, not judged.
    NotLookedAt,
    /// A feature the engine lacks that MESA turns on only once `reach`
    /// holds: the run may start and stops with an error when it holds.
    NotReached {
        /// The control that asks for it.
        key: String,
        /// What is missing.
        why: String,
        /// When MESA turns it on.
        reach: Reach,
    },
    /// Read by the case's extras only to form output, which the run does
    /// not write; declared by the case's hook set
    /// ([`spyres_next_star::hooks::Declaration`]). The run starts, with
    /// outputs missing.
    OutputMissing(String),
    /// Replaced by a named departure (for example the core edge replacing
    /// a predictive-mixing set at a hydrogen core).
    Replaced(String),
    /// The case asks for what the engine does not do. `key` is the
    /// control whose full name allows it.
    Refused {
        /// Allowance name.
        key: String,
        /// What is missing.
        why: String,
    },
}

impl Class {
    fn label(&self) -> &'static str {
        match self {
            Self::Honoured(_) => "honoured",
            Self::Borrowed(_) => "borrowed",
            Self::Shortcut(_) => "shortcut",
            Self::Inert(_) | Self::InertByCase(_) => "inert",
            Self::AtDefault(_) => "at default",
            Self::NotLookedAt => "not looked at yet",
            Self::NotReached { .. } => "not reached",
            Self::OutputMissing(_) => "output missing",
            Self::Replaced(_) => "replaced",
            Self::Refused { .. } => "refused",
        }
    }

    /// What the class says about the control.
    pub fn note(&self) -> String {
        match self {
            Self::Honoured(s)
            | Self::Borrowed(s)
            | Self::Shortcut(s)
            | Self::OutputMissing(s)
            | Self::Replaced(s)
            | Self::InertByCase(s) => s.clone(),
            Self::Inert(s) | Self::AtDefault(s) => (*s).to_owned(),
            Self::NotLookedAt => {
                "not read by the engine; no reason recorded yet".to_owned()
            }
            Self::NotReached { why, reach, .. } => {
                format!("{why}; the run stops with an error once {reach:?}")
            }
            Self::Refused { key, why } => format!("{why} [allow: {key}]"),
        }
    }
}

/// One control in the run record.
#[derive(Debug, Clone, PartialEq)]
pub struct Line {
    /// Namelist group.
    pub group: &'static str,
    /// Member, lower case, with `(k)` for an array element.
    pub name: String,
    /// The effective value.
    pub value: String,
    /// `default` or `file:line`.
    pub source: String,
    /// The class.
    pub class: Class,
}

impl Line {
    /// Display label for this line: `Class::Honoured` prints `"honoured"` only
    /// when a runtime receipt covers `(group, name)`, and `"read"` otherwise.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match &self.class {
            Class::Honoured(_)
                if receipt_coverage::is_receipted(self.group, &self.name) =>
            {
                "honoured"
            }
            Class::Honoured(_) => "read",
            c => c.label(),
        }
    }
}

/// The intake's account of a case.
#[derive(Debug, Clone, PartialEq)]
pub struct Report {
    /// The header inlist.
    pub header: PathBuf,
    /// Every control of the four groups.
    pub lines: Vec<Line>,
    /// The allowance names this run used.
    pub allowed: Vec<String>,
    /// Inlists read for a group of [`read::MAY_BE_ABSENT`] that hold no
    /// such namelist; each sets nothing, as in MESA.
    pub absent: Vec<(&'static str, PathBuf)>,
    /// Duplicate and replacement findings in MESA's reading order
    /// (`#2432` item 1b).
    pub replacements: Vec<levels::ReplacementFinding>,
    /// Bypassed replacement or override warnings kept for `intake.txt` /
    /// `run.txt` and start/end printing.
    pub warnings: Vec<String>,
    /// Whether `live_dangerously` downgraded bypassable errors to warnings.
    pub live_dangerously: bool,
}

/// The controls of one predictive mixing set.
const PREDICTIVE_SET: [&str; 10] = [
    "predictive_mix",
    "predictive_zone_type",
    "predictive_zone_loc",
    "predictive_bdy_loc",
    "predictive_bdy_q_min",
    "predictive_bdy_q_max",
    "predictive_superad_thresh",
    "predictive_avoid_reversal",
    "predictive_limit_ingestion",
    "predictive_ingestion_factor",
];

/// Parses a Fortran namelist logical literal (`.true.`, `.t.`, `t`,
/// `.false.`, `.f.`, `f`, case-insensitive).
fn parse_fortran_logical(s: &str) -> Option<bool> {
    let t = s.trim();
    if t.eq_ignore_ascii_case(".true.")
        || t.eq_ignore_ascii_case(".t.")
        || t.eq_ignore_ascii_case("t")
    {
        Some(true)
    } else if t.eq_ignore_ascii_case(".false.")
        || t.eq_ignore_ascii_case(".f.")
        || t.eq_ignore_ascii_case("f")
    {
        Some(false)
    } else {
        None
    }
}

impl Report {
    /// Records that the core's edge replaces the predictive mixing sets
    /// `replaced` (indices among the sets that are on) at a hydrogen core:
    /// reclasses their controls and returns the line for the run record,
    /// `None` when no set is replaced.
    pub fn core_edge_replaces(&mut self, replaced: &[usize]) -> Option<String> {
        const WHERE: &str = "at a hydrogen core, while its central hydrogen \
             is 1e-6 or more";
        // Last value wins for duplicate `predictive_mix(j)` lines, sorted by
        // slot index `j` to match `intake/table.rs`.
        let mut active = std::collections::BTreeMap::<usize, bool>::new();
        for l in &self.lines {
            let Some(slot) = l
                .name
                .strip_prefix("predictive_mix(")
                .and_then(|n| n.strip_suffix(')'))
                .and_then(|n| n.parse::<usize>().ok())
            else {
                continue;
            };
            if let Some(b) = parse_fortran_logical(&l.value) {
                active.insert(slot, b);
            }
        }
        let slots: Vec<String> = active
            .into_iter()
            .filter(|&(_, on)| on)
            .map(|(j, _)| j.to_string())
            .collect();
        // The edge reads the threshold of the first set, the one that acts
        // there (`StarConfig::core_edge_superad`).
        let kept = replaced
            .first()
            .and_then(|i| slots.get(*i))
            .map(|j| format!("predictive_superad_thresh({j})"));
        let names: Vec<String> = replaced
            .iter()
            .filter_map(|i| slots.get(*i))
            .flat_map(|j| PREDICTIVE_SET.map(|n| format!("{n}({j})")))
            .filter(|n| kept.as_ref() != Some(n))
            .collect();
        if names.is_empty() {
            return None;
        }
        let reason = format!(
            "replaced by a named departure (core edge) {WHERE}; without \
             effect there"
        );
        for l in &mut self.lines {
            if names.contains(&l.name) {
                l.class = Class::Replaced(reason.clone());
            } else if kept.as_ref() == Some(&l.name) {
                l.class = Class::Honoured(format!(
                    "the core edge stops growing there {WHERE}"
                ));
            }
        }
        Some(format!(
            "core edge replaces predictive mixing {WHERE}; without effect \
             there: {}",
            names.join(", ")
        ))
    }

    /// The allowance names of every refusal, sorted.
    #[must_use]
    pub fn refused_keys(&self) -> BTreeSet<String> {
        self.lines
            .iter()
            .filter_map(|l| match &l.class {
                Class::Refused { key, .. } => Some(key.clone()),
                _ => None,
            })
            .collect()
    }

    /// Returns `(used, handed_over, start)` counts for this report's receipted
    /// `Class::Honoured` controls.
    #[must_use]
    pub fn receipt_taken_counts(&self) -> (usize, usize, usize) {
        let (mut used, mut handed_over, mut start) = (0, 0, 0);
        for l in &self.lines {
            if !matches!(l.class, Class::Honoured(_)) {
                continue;
            }
            match receipt_coverage::taken_at(l.group, &l.name) {
                Some(receipt_coverage::TakenAt::Used) => used += 1,
                Some(receipt_coverage::TakenAt::HandedOver) => handed_over += 1,
                Some(receipt_coverage::TakenAt::Start) => start += 1,
                None => {}
            }
        }
        (used, handed_over, start)
    }

    /// Formats the `receipted by site:` breakdown line for this report.
    #[must_use]
    pub fn receipt_site_summary_line(&self) -> String {
        let (used, handed_over, start) = self.receipt_taken_counts();
        format!(
            "case receipted by site: used {used}, handed over {handed_over}, start {start}"
        )
    }

    /// The lines of the run record's head: allowances, refusals, shortcuts
    /// and every value the case sets.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "case: {}", self.header.display());
        let _ = writeln!(
            s,
            "case controls allowed missing (STAR_ALLOW_MISSING): {}",
            if self.allowed.is_empty() {
                "none".to_owned()
            } else {
                self.allowed.join(", ")
            }
        );
        for (g, f) in &self.absent {
            let at = if *g == "eos" {
                "eos/private/eos_ctrls_io.f90:318-323"
            } else {
                "kap/private/kap_ctrls_io.f90:181-186"
            };
            let _ = writeln!(
                s,
                "case inlist without &{g}: {}; as MESA ({at}) it sets \
                 nothing, and the &{g} controls keep the values read so far \
                 (MESA's defaults at the top level)",
                f.display()
            );
        }
        let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
        for l in &self.lines {
            *counts.entry(l.label()).or_default() += 1;
        }
        let _ = writeln!(
            s,
            "case controls by class: {}",
            counts
                .iter()
                .map(|(k, n)| format!("{k} {n}"))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let _ = writeln!(s, "{}", self.receipt_site_summary_line());
        for l in &self.lines {
            let show = matches!(
                l.class,
                Class::Refused { .. }
                    | Class::Shortcut(_)
                    | Class::Replaced(_)
                    | Class::OutputMissing(_)
            ) || l.source != "default";
            if show {
                let label = match &l.class {
                    Class::Refused { key, .. }
                        if self.allowed.contains(key) =>
                    {
                        "allowed missing"
                    }
                    _ => l.label(),
                };
                let _ = writeln!(
                    s,
                    "  {} &{} {} = {} ({}): {}",
                    label,
                    l.group,
                    l.name,
                    l.value,
                    l.source,
                    l.class.note()
                );
            }
        }
        s
    }

    /// Every control, one per line, for `intake.txt`.
    #[must_use]
    pub fn full(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "{}", self.receipt_site_summary_line());
        for l in &self.lines {
            let _ = writeln!(
                s,
                "{}\t&{}\t{}\t{}\t{}\t{}",
                l.label(),
                l.group,
                l.name,
                l.value,
                l.source,
                l.class.note()
            );
        }
        for f in &self.replacements {
            let _ = writeln!(s, "{f}");
        }
        if self.live_dangerously {
            let _ = writeln!(s, "{}", levels::LIVE_DANGEROUSLY_BANNER);
        }
        for w in &self.warnings {
            let _ = writeln!(s, "{w}");
        }
        s
    }

    /// Every user-set (`source != "default"`) `Class::Honoured` namelist
    /// setting (`&controls`, `&star_job`, `&kap`, `&eos`) that does not yet
    /// have a runtime receipt.
    #[must_use]
    pub fn unreceipted_user_settings(&self) -> Vec<&Line> {
        self.lines
            .iter()
            .filter(|l| {
                l.source != "default"
                    && matches!(
                        l.group,
                        "controls" | "star_job" | "kap" | "eos"
                    )
                    && matches!(l.class, Class::Honoured(_))
                    && !receipt_coverage::is_receipted(l.group, &l.name)
            })
            .collect()
    }

    /// Formats `WARNING [CFG_UNRECEIPTED_SETTING]` lines for every user-set
    /// `Class::Honoured` setting that has no runtime receipt yet.
    #[must_use]
    pub fn format_unreceipted_warnings(&self) -> Vec<String> {
        self.unreceipted_user_settings()
            .into_iter()
            .map(|l| {
                format!(
                    "WARNING [CFG_UNRECEIPTED_SETTING] &{} {} = {} ({}): \
                     accepted; this version does not yet prove at run time that it is used",
                    l.group, l.name, l.value, l.source
                )
            })
            .collect()
    }

    /// Formats a one-line `WARNING [CFG_UNRECEIPTED_SETTING]` summary naming
    /// every user-set `Class::Honoured` setting without a runtime receipt, or
    /// `None` when all user-set honoured settings are receipted.
    #[must_use]
    pub fn format_unreceipted_summary(&self) -> Option<String> {
        let names: Vec<String> = self
            .unreceipted_user_settings()
            .into_iter()
            .map(|l| format!("&{} {}", l.group, l.name))
            .collect();
        if names.is_empty() {
            None
        } else {
            Some(format!(
                "WARNING [CFG_UNRECEIPTED_SETTING] {} user-set setting(s) \
                 accepted; this version does not yet prove at run time that they are used: {}",
                names.len(),
                names.join(", ")
            ))
        }
    }
}

/// The entries of every group of [`read::GROUPS`], and the inlists that
/// hold no namelist of a group that may be absent.
///
/// # Errors
/// As [`read::read_group`].
#[allow(clippy::type_complexity)]
pub fn read_all(
    header: &Path,
    types: &std::collections::HashMap<(String, String), (FType, usize)>,
) -> Result<(Vec<Entry>, Vec<(&'static str, PathBuf)>), ConfigError> {
    let mut entries = Vec::new();
    let mut absent = Vec::new();
    for g in read::GROUPS {
        let mut files = Vec::new();
        entries.extend(read::read_group(header, g, types, &mut files)?);
        absent.extend(files.into_iter().map(|f| (g, f)));
    }
    Ok((entries, absent))
}

/// Values of a case: what it sets, over MESA's defaults.
struct CaseValues<'a> {
    eff: &'a Effective,
    defaults: &'a Defaults,
    dir: Option<&'a Path>,
    declared_other_torque: bool,
    start_has_u: bool,
    declared_inactive_calls: &'static [&'static str],
}

impl<'a> CaseValues<'a> {
    /// The values of the case whose header inlist is `header`.
    fn new(
        eff: &'a Effective,
        defaults: &'a Defaults,
        header: &'a Path,
        declared_other_torque: bool,
        declared_inactive_calls: &'static [&'static str],
    ) -> Self {
        Self {
            eff,
            defaults,
            dir: header.parent(),
            declared_other_torque,
            start_has_u: false,
            declared_inactive_calls,
        }
    }

    fn with_start_u(mut self, start_has_u: bool) -> Self {
        self.start_has_u = start_has_u;
        self
    }
}

impl table::Values for CaseValues<'_> {
    fn get(&self, group: &str, name: &str, k: usize) -> Option<ControlValue> {
        self.eff
            .set
            .get(&(group.to_owned(), name.to_owned()))
            .and_then(|m| m.get(&k))
            .map(|e| e.value.clone())
            .or_else(|| self.defaults.value(group, name, k))
    }

    fn at_default(&self, group: &str, name: &str, k: usize) -> bool {
        match (
            self.get(group, name, k),
            self.defaults.value(group, name, k),
        ) {
            (Some(a), Some(b)) => read::same(&a, &b),
            // No default line: MESA's reader leaves the value it was
            // initialised to; only an unset member counts as default.
            (_, None) => !self
                .eff
                .set
                .get(&(group.to_owned(), name.to_owned()))
                .is_some_and(|m| m.contains_key(&k)),
            (None, Some(_)) => true,
        }
    }

    fn set_elements(&self, group: &str, name: &str) -> Vec<usize> {
        self.eff
            .set
            .get(&(group.to_owned(), name.to_owned()))
            .map_or_else(Vec::new, |m| m.keys().copied().collect())
    }

    fn case_dir(&self) -> Option<&Path> {
        self.dir
    }

    fn declared_other_torque(&self) -> bool {
        self.declared_other_torque
    }

    fn start_has_u(&self) -> bool {
        self.start_has_u
    }

    fn declared_inactive_extras_calls(&self) -> &[&str] {
        self.declared_inactive_calls
    }
}

/// The entries of the case's history columns file (`&star_job
/// history_columns_file`, default `history_columns.list`, in the case
/// directory of `header`) that are not among `written`, each as
/// `name (file)`, compared without regard to case (lab, `#2225`). A
/// missing output does not change the star: the run writes what it
/// writes and names the rest.
///
/// # Errors
/// A columns file that cannot be read.
pub fn history_columns_not_written(
    report: &Report,
    header: &Path,
    mesa_dir: &Path,
    written: &[&str],
) -> Result<Vec<String>, String> {
    let file = report
        .lines
        .iter()
        .find(|l| l.group == "star_job" && l.name == "history_columns_file")
        .map(|l| {
            l.value
                .trim()
                .trim_matches(|c| c == '\'' || c == '"')
                .trim()
                .to_owned()
        })
        .filter(|f| !f.is_empty())
        .unwrap_or_else(|| "history_columns.list".to_owned());
    let dir = header.parent().unwrap_or(Path::new("."));
    let entries = output_only::history_entries(dir, &file, mesa_dir)?;
    Ok(entries
        .into_iter()
        .filter(|(n, _)| !written.iter().any(|w| w.eq_ignore_ascii_case(n)))
        .map(|(n, f)| format!("{n} ({f})"))
        .collect())
}

/// The library's typed value of a namelist value.
fn parse_override_value(raw: &str) -> Result<ControlValue, String> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case(".true.") || s.eq_ignore_ascii_case(".t.") {
        return Ok(ControlValue::Logical(true));
    }
    if s.eq_ignore_ascii_case(".false.") || s.eq_ignore_ascii_case(".f.") {
        return Ok(ControlValue::Logical(false));
    }
    if let Some(inner) = s
        .strip_prefix('\'')
        .and_then(|t| t.strip_suffix('\''))
        .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
    {
        return Ok(ControlValue::String(inner.to_owned()));
    }
    if let Ok(i) = s.parse::<i64>() {
        return Ok(ControlValue::Integer(i));
    }
    let norm = s.replace(['d', 'D'], "e");
    if let Ok(x) = norm.parse::<f64>() {
        if x.is_finite() {
            return Ok(ControlValue::Float(x));
        }
    }
    Err(format!("cannot parse namelist literal '{s}'"))
}

fn typed(v: &ControlValue) -> MesaValue {
    match v {
        ControlValue::Logical(b) => MesaValue::Logical(*b),
        ControlValue::Integer(i) => MesaValue::Integer(*i),
        ControlValue::Float(x) => MesaValue::Real(*x),
        ControlValue::String(s) => MesaValue::Text(s.clone()),
    }
}

fn show(v: &ControlValue) -> String {
    match v {
        ControlValue::Logical(b) => {
            if *b { ".true." } else { ".false." }.to_owned()
        }
        ControlValue::Integer(i) => i.to_string(),
        ControlValue::Float(x) => format!("{x:e}"),
        ControlValue::String(s) => format!("'{}'", s.trim_end()),
    }
}

/// Resolved `&star_job` model-saving request (`save_model_when_terminate`,
/// `save_model_number`, `save_model_filename`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveModelSpec {
    /// Target path (relative paths are written under the run's output dir).
    pub filename: String,
    /// Write the final accepted state on termination.
    pub when_terminate: bool,
    /// Write the accepted state at this model number (`> 0`).
    pub model_number: Option<u64>,
}

/// A case read from its inlists.
#[derive(Debug, Clone)]
pub struct CaseConfig {
    /// The run's settings, from the case.
    pub config: StarConfig,
    /// Stop conditions besides [`StarConfig`].
    pub stops: CaseStops,
    /// Every control with its class.
    pub report: Report,
    /// Resolved `.mod` start specification when `load_saved_model = .true.`.
    pub start_model: Option<start::SavedModSpec>,
}

impl CaseConfig {
    /// Reads the case whose header inlist is `header`, with MESA's
    /// defaults from `mesa_dir` (a MESA directory or the test-inputs
    /// bundle), and classes every control. Refusals are in the report;
    /// nothing is judged here.
    ///
    /// # Errors
    ///
    /// An unreadable inlist or defaults file, a name that is not a member,
    /// a value of the wrong type, a subscript on a scalar or outside its
    /// array, or an entry the MESA limits refuse to read.
    pub fn read(header: &Path, mesa_dir: &Path) -> Result<Self, ConfigError> {
        Self::read_with(header, mesa_dir, true)
    }

    /// As [`Self::read`]; with `tdc` (the default of [`Self::read`]),
    /// `MLT_option = 'TDC'`, asked for or left at MESA's default
    /// (`controls.defaults:2328`), runs the time-dependent convection
    /// kernel (`#2225`, P4); without it the option is refused, as before
    /// the kernel was the default.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with(
        header: &Path,
        mesa_dir: &Path,
        tdc: bool,
    ) -> Result<Self, ConfigError> {
        let defaults = Defaults::load(mesa_dir)?;
        Self::read_with_defaults(&defaults, header, tdc)
    }

    /// As [`Self::read_with`], reusing pre-loaded MESA [`Defaults`] so batch
    /// scanners such as `spyres-lab scoreboard` parse the defaults files once.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with_defaults(
        defaults: &Defaults,
        header: &Path,
        tdc: bool,
    ) -> Result<Self, ConfigError> {
        Self::read_with_defaults_torque(defaults, header, tdc, false)
    }

    /// As [`Self::read_with`], allowing `use_other_torque` when the case's
    /// hook declaration accounts for it.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with_torque(
        header: &Path,
        mesa_dir: &Path,
        tdc: bool,
        declared_other_torque: bool,
    ) -> Result<Self, ConfigError> {
        Self::read_with_hooks(header, mesa_dir, tdc, declared_other_torque, &[])
    }

    /// As [`Self::read_with_torque`], also passing star-library rotation call
    /// names declared inactive for this part of a multi-part test.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with_hooks(
        header: &Path,
        mesa_dir: &Path,
        tdc: bool,
        declared_other_torque: bool,
        declared_inactive_calls: &'static [&'static str],
    ) -> Result<Self, ConfigError> {
        let defaults = Defaults::load(mesa_dir)?;
        Self::read_with_defaults_hooks(
            &defaults,
            header,
            tdc,
            declared_other_torque,
            declared_inactive_calls,
        )
    }

    /// As [`Self::read_with_defaults`], passing `declared_other_torque` to
    /// rotation classification.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with_defaults_torque(
        defaults: &Defaults,
        header: &Path,
        tdc: bool,
        declared_other_torque: bool,
    ) -> Result<Self, ConfigError> {
        Self::read_with_defaults_hooks_and_overrides(
            defaults,
            header,
            tdc,
            declared_other_torque,
            &[],
            &[],
        )
    }

    /// As [`Self::read_with_torque`], passing inactive rotation calls and
    /// `overrides` (supplied by case hooks) before intake classification.
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or if an override value has invalid syntax or type.
    pub fn read_with_hooks_and_overrides(
        header: &Path,
        mesa_dir: &Path,
        tdc: bool,
        declared_other_torque: bool,
        declared_inactive_calls: &'static [&'static str],
        overrides: &[spyres_next_star::hooks::ControlOverride],
    ) -> Result<Self, ConfigError> {
        let defaults = Defaults::load(mesa_dir)?;
        Self::read_with_defaults_hooks_and_overrides(
            &defaults,
            header,
            tdc,
            declared_other_torque,
            declared_inactive_calls,
            overrides,
        )
    }

    /// As [`Self::read_with_torque`], applying `overrides` (supplied by case
    /// hooks) before intake classification and recording each override's
    /// `source` verbatim in [`Report::lines`].
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or if an override value has invalid syntax or type.
    pub fn read_with_overrides(
        header: &Path,
        mesa_dir: &Path,
        tdc: bool,
        declared_other_torque: bool,
        overrides: &[spyres_next_star::hooks::ControlOverride],
    ) -> Result<Self, ConfigError> {
        Self::read_with_hooks_and_overrides(
            header,
            mesa_dir,
            tdc,
            declared_other_torque,
            &[],
            overrides,
        )
    }

    /// As [`Self::read_with_defaults_torque`], also passing star-library
    /// rotation call names declared inactive for this part of a multi-part
    /// test.
    ///
    /// # Errors
    ///
    /// As [`Self::read`].
    pub fn read_with_defaults_hooks(
        defaults: &Defaults,
        header: &Path,
        tdc: bool,
        declared_other_torque: bool,
        declared_inactive_calls: &'static [&'static str],
    ) -> Result<Self, ConfigError> {
        Self::read_with_defaults_hooks_and_overrides(
            defaults,
            header,
            tdc,
            declared_other_torque,
            declared_inactive_calls,
            &[],
        )
    }

    /// As [`Self::read_with_defaults_torque`], applying `overrides` before
    /// classification and recording each override's `source` verbatim in
    /// [`Report::lines`].
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or if an override value has invalid syntax or type.
    pub fn read_with_defaults_torque_and_overrides(
        defaults: &Defaults,
        header: &Path,
        tdc: bool,
        declared_other_torque: bool,
        overrides: &[spyres_next_star::hooks::ControlOverride],
    ) -> Result<Self, ConfigError> {
        Self::read_with_defaults_hooks_and_overrides(
            defaults,
            header,
            tdc,
            declared_other_torque,
            &[],
            overrides,
        )
    }

    /// Full reader passing `declared_other_torque`, `declared_inactive_calls`,
    /// and hook `overrides`.
    ///
    /// # Errors
    ///
    /// As [`Self::read`], or if an override value has invalid syntax or type.
    pub fn read_with_defaults_hooks_and_overrides(
        defaults: &Defaults,
        header: &Path,
        tdc: bool,
        declared_other_torque: bool,
        declared_inactive_calls: &'static [&'static str],
        overrides: &[spyres_next_star::hooks::ControlOverride],
    ) -> Result<Self, ConfigError> {
        let types = read::member_types();
        let (mut entries, absent) = read_all(header, &types)?;
        let mut override_sources: std::collections::HashMap<
            (&'static str, String, usize),
            String,
        > = std::collections::HashMap::new();
        for ov in overrides {
            let name = ov.name.to_ascii_lowercase();
            let val = parse_override_value(&ov.value).map_err(|why| {
                ConfigError::InvalidSetting {
                    name: "control_override",
                    value: format!(
                        "{}.{} = {}: {why}",
                        ov.group, name, ov.value
                    ),
                }
            })?;
            let key = ov.subscript.unwrap_or(1);
            override_sources
                .insert((ov.group, name.clone(), key), ov.source.clone());
            entries.push(read::Entry {
                group: ov.group,
                name,
                subscript: ov.subscript,
                value: val,
                file: PathBuf::from(&ov.source),
                line: 0,
            });
        }
        let replacements = levels::find_replacements(&entries);
        let eff = Effective::new(&entries);
        let values = CaseValues::new(
            &eff,
            defaults,
            header,
            declared_other_torque,
            declared_inactive_calls,
        );
        let start_has_u =
            if table::Values::get(&values, "star_job", "load_saved_model", 1)
                == Some(ControlValue::Logical(true))
            {
                table::Values::get(
                    &values,
                    "star_job",
                    "load_model_filename",
                    1,
                )
                .and_then(|v| match v {
                    ControlValue::String(s) => header
                        .parent()
                        .and_then(|d| start::resolve_mod_file(d, s.trim())),
                    _ => None,
                })
                .and_then(|p| {
                    spyres_next_star::init_mod::read_mod_has_u_flag(&p).ok()
                })
                .unwrap_or(false)
            } else {
                false
            };
        let values = values.with_start_u(start_has_u);
        // The MESA limits read their `&controls` entries in order.
        let mut limits = MesaLimitControls::default();
        for e in entries.iter().filter(|e| e.group == "controls") {
            limits.set(&e.name, e.subscript, &typed(&e.value))?;
        }
        let owned: BTreeSet<String> = MesaLimitControls::default()
            .entries()
            .into_iter()
            .map(|l| l.name.split('(').next().unwrap_or(&l.name).to_owned())
            .filter(|k| k != "diffusion_steps_hard_limit")
            .collect();
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let mut stops = CaseStops::default();
        let mut lines = Vec::new();
        // Classes first (they set the configuration), lines in group order.
        let mut members: Vec<(&String, &String, FType, usize)> = types
            .iter()
            .map(|((g, n), (t, r))| (g, n, *t, *r))
            .collect();
        let order = |g: &str| read::GROUPS.iter().position(|x| *x == g);
        members.sort_by(|a, b| (order(a.0), a.1).cmp(&(order(b.0), b.1)));
        for (g, n, _, rank) in members {
            let group = read::GROUPS[order(g).unwrap_or(0)];
            if group == "controls" && owned.contains(n.as_str()) {
                continue;
            }
            let class =
                table::classify(group, n, &values, &mut cfg, &mut stops, tdc);
            let mut elems = if rank == 0 {
                vec![1]
            } else {
                values_set(&values, group, n)
            };
            if elems.is_empty() {
                elems.push(1);
            }
            for k in elems {
                let value = table::Values::get(&values, group, n, k);
                let entry = eff
                    .set
                    .get(&(group.to_owned(), n.clone()))
                    .and_then(|m| m.get(&k));
                let class = class.clone().unwrap_or_else(|| {
                    if table::Values::at_default(&values, group, n, k) {
                        table::at_default_reason(n)
                            .map_or(Class::NotLookedAt, Class::AtDefault)
                    } else {
                        Class::Refused {
                            key: n.clone(),
                            why: "set by the case; the engine does not read it"
                                .to_owned(),
                        }
                    }
                });
                let source = override_sources
                    .get(&(group, n.clone(), k))
                    .cloned()
                    .unwrap_or_else(|| {
                        entry.map_or_else(|| "default".to_owned(), read::source)
                    });
                lines.push(Line {
                    group,
                    name: if rank == 0 {
                        n.clone()
                    } else {
                        format!("{n}({k})")
                    },
                    value: value
                        .as_ref()
                        .map_or_else(|| "(unset)".to_owned(), show),
                    source,
                    class,
                });
            }
        }
        limit_lines(&limits, &eff, &owned, &mut lines);
        lines.extend(extras::gate_lines(header));
        lines.extend(colors_gate_lines(&entries));
        // The limits own `dxdt_nuc_factor`; the network takes it too
        // (`net.f90:374-379`).
        cfg.dxdt_nuc_factor = limits.dxdt_nuc_factor;
        // And `mix_factor`, which the limits take at 0 or 1 only: at 0 no
        // face mixes the composition (`sig = mix_factor*cdc`,
        // `mix_info.f90:1419`; `do_mix`, `struct_burn_mix.f90:80`), as the
        // relaxes that switch mixing off set it.
        #[allow(clippy::float_cmp)] // MESA compares to exactly 0
        {
            cfg.mix_composition = limits.mix_factor != 0.0;
        }
        push_not_reached(&lines, &mut cfg);
        cfg.enable_mesa_defaults();
        if limits.force_timestep > 0.0 {
            cfg.dynamical_cap = None;
        }
        // The growth cap MESA's limits imply, as the run takes it
        // (`max_timestep_factor`, or its high-T value when larger).
        cfg.max_growth = limits
            .max_timestep_factor
            .max(limits.max_timestep_factor_at_high_t);
        cfg.mesa_controls = limits;
        let mut report = Report {
            header: header.to_owned(),
            lines,
            allowed: Vec::new(),
            absent,
            replacements,
            warnings: Vec::new(),
            live_dangerously: false,
        };
        // The model the case loads, when it is in the case directory
        // under its own name (rotation plan S0).
        if let Some(path) = start_model_path(&report, header) {
            rotation::check_start_model_evolved(
                &mut report,
                &path,
                &values,
                &mut cfg,
            );
        }
        let start_model =
            start::parse_saved_mod(header, &report).map_err(|value| {
                ConfigError::InvalidSetting {
                    name: "star_job",
                    value,
                }
            })?;
        Ok(Self {
            config: cfg,
            stops,
            report,
            start_model,
        })
    }

    /// Parses the case's default ZAMS start request (`STAR_START=zams`)
    /// without silent defaults or `.ok()` drops. Returns `Ok(None)` when the
    /// case sets an explicit start switch.
    ///
    /// # Errors
    /// Returns a message naming the offending `&controls` or `&star_job`
    /// control when `zams_filename`, `initial_mass`, `initial_z`, `initial_y`,
    /// or an enabled override is missing, blank, unparseable, or non-finite.
    pub fn zams_start(
        &self,
    ) -> Result<Option<start::ZamsStartRequest>, String> {
        start::parse_zams_start_request(&self.report)
    }

    /// Parses the case's `create_pre_main_sequence_model = .true.` request
    /// into [`spyres_next_star::init_prems::PreMsSpec`]. Returns `Ok(None)`
    /// when `create_pre_main_sequence_model` is not `.true.`.
    ///
    /// # Errors
    /// Returns a message naming any offending, missing, or unsupported
    /// control.
    pub fn pre_ms_start(
        &self,
    ) -> Result<Option<start::PreMsStartRequest>, String> {
        start::parse_pre_ms_start_request(&self.report, &self.config)
    }

    /// Parses the case's `create_initial_model = .true.` request into
    /// [`spyres_next_star::init_initial_model::InitialModelSpec`]. Returns
    /// `Ok(None)` when `create_initial_model` is not `.true.`.
    ///
    /// # Errors
    /// Returns a message naming any offending, missing, or unsupported
    /// control.
    pub fn initial_model_start(
        &self,
    ) -> Result<Option<start::InitialModelStartRequest>, String> {
        start::parse_initial_model_start_request(&self.report, &self.config)
    }

    /// `&controls initial_z` as the case resolves it, or `None` when it is
    /// absent or not a finite number.
    #[must_use]
    pub fn initial_z(&self) -> Option<f64> {
        self.report
            .lines
            .iter()
            .find(|l| l.group == "controls" && l.name == "initial_z")
            .and_then(|l| {
                l.value.trim().replace(['D', 'd'], "E").parse::<f64>().ok()
            })
            .filter(|z| z.is_finite())
    }

    /// MESA's automatic network extension when `&star_job auto_extend_net`
    /// is on (MESA's default; `run_star_support.f90:579-582`): the
    /// networks `h_he_net`, `co_net` and `adv_net` (defaults included),
    /// `adjust_abundances_for_new_isos` and the
    /// `lgT_*_for_set_new_abundances` of `set_new_abundances` as the case
    /// sets them, with `initial_z` the run's
    /// `s% initial_z`. `Ok(None)` when it is off.
    ///
    /// # Errors
    ///
    /// A value of the wrong form, as at the start of a run.
    pub fn extend_net(
        &self,
        initial_z: f64,
    ) -> Result<Option<spyres_next_star::extend_net::AutoExtend>, String> {
        let line = |name: &str| {
            self.report
                .lines
                .iter()
                .find(|l| l.group == "star_job" && l.name == name)
                .map(|l| {
                    l.value.trim().trim_matches(['\'', '"']).trim().to_owned()
                })
        };
        let on = line("auto_extend_net")
            .is_some_and(|v| v.eq_ignore_ascii_case(".true."));
        if !on {
            return Ok(None);
        }
        let defaults = spyres_next_star::extend_net::ExtendNet::default();
        let net = |name: &str, default: &str| {
            line(name).unwrap_or_else(|| default.to_owned())
        };
        let nets = spyres_next_star::extend_net::ExtendNet {
            h_he_net: net("h_he_net", &defaults.h_he_net),
            co_net: net("co_net", &defaults.co_net),
            adv_net: net("adv_net", &defaults.adv_net),
        };
        let ov = start::parse_start_overrides(&self.report)?;
        Ok(Some(spyres_next_star::extend_net::AutoExtend {
            nets,
            initial_z,
            adjust_abundances_for_new_isos: ov.adjust_abundances_for_new_isos,
            lgt_lo_hi: (
                ov.lgt_lo_for_set_new_abundances,
                ov.lgt_hi_for_set_new_abundances,
            ),
        }))
    }

    /// Returns all non-empty `&star_job required_termination_code_string`
    /// entries (scalar or `(1:9)` subscripts), trimmed of enclosing quotes and
    /// trailing blanks matching Fortran `==` semantics.
    #[must_use]
    pub fn required_termination_codes(&self) -> Vec<String> {
        let mut codes = Vec::new();
        for l in &self.report.lines {
            if l.group != "star_job" {
                continue;
            }
            let base =
                l.name.split_once('(').map_or(l.name.as_str(), |(b, _)| b);
            if base != "required_termination_code_string" {
                continue;
            }
            let v = l
                .value
                .trim()
                .trim_matches('\'')
                .trim_matches('"')
                .trim_end();
            if !v.is_empty() && !codes.iter().any(|c: &String| c == v) {
                codes.push(v.to_owned());
            }
        }
        codes
    }

    /// MESA's adaptive nuclear network when `&star_job
    /// enable_adaptive_network = .true.` (`run_star_support.f90:567-577`,
    /// `adjust_net.f90:31-247`). Returns `Ok(None)` when disabled.
    ///
    /// # Errors
    /// Unparseable, non-finite, or negative threshold/bound values.
    pub fn adjust_net(
        &self,
        case_dir: &Path,
    ) -> Result<Option<spyres_next_star::adjust_net::AdaptiveNetControls>, String>
    {
        let line = |name: &str| {
            self.report
                .lines
                .iter()
                .find(|l| l.group == "star_job" && l.name == name)
                .map(|l| l.value.trim())
        };
        let on = line("enable_adaptive_network")
            .is_some_and(|v| v.eq_ignore_ascii_case(".true."));
        if !on {
            return Ok(None);
        }
        let f64_or = |name: &str, def: f64| -> Result<f64, String> {
            let Some(raw) = line(name) else {
                return Ok(def);
            };
            let v = raw
                .replace(['D', 'd'], "E")
                .parse::<f64>()
                .map_err(|e| format!("&star_job {name} = {raw:?}: {e}"))?;
            if !v.is_finite() || v < 0.0 {
                return Err(format!(
                    "&star_job {name} must be finite and >= 0, got {v:e}"
                ));
            }
            Ok(v)
        };
        Ok(Some(spyres_next_star::adjust_net::AdaptiveNetControls {
            min_x_for_keep: f64_or("min_x_for_keep", 1.0e-5)?,
            min_x_for_n: f64_or("min_x_for_n", 1.0e-4)?,
            min_x_for_add: f64_or("min_x_for_add", 1.0e-4)?,
            max_z_for_add: f64_or("max_z_for_add", 999.0)?,
            max_n_for_add: f64_or("max_n_for_add", 999.0)?,
            max_a_for_add: f64_or("max_a_for_add", 999.0)?,
            case_dir: case_dir.to_path_buf(),
        }))
    }

    /// Parses `&star_job` `save_model_when_terminate`, `save_model_number`,
    /// and `save_model_filename`. Returns `Ok(None)` when neither trigger is
    /// active.
    ///
    /// # Errors
    /// Returns an error if a save trigger is active with an empty or
    /// `'undefined'` filename, or with a malformed `save_model_number`.
    pub fn save_model_spec(&self) -> Result<Option<SaveModelSpec>, String> {
        let line = |name: &str| {
            self.report
                .lines
                .iter()
                .find(|l| l.group == "star_job" && l.name == name)
                .map(|l| l.value.trim())
        };
        let when_terminate = line("save_model_when_terminate")
            .is_some_and(|v| v.eq_ignore_ascii_case(".true."));
        let model_number = match line("save_model_number") {
            None => None,
            Some(raw) => {
                let n: i64 = raw.parse().map_err(|e| {
                    format!("&star_job save_model_number '{raw}': {e}")
                })?;
                if n > 0 {
                    Some(u64::try_from(n).unwrap_or(0))
                } else {
                    None
                }
            }
        };
        if !when_terminate && model_number.is_none() {
            return Ok(None);
        }
        let filename = line("save_model_filename")
            .map(|s| s.trim_matches('\'').trim_matches('"').trim().to_owned())
            .unwrap_or_default();
        if filename.is_empty() || filename.eq_ignore_ascii_case("undefined") {
            return Err(
                "&star_job save_model_when_terminate/save_model_number \
                 requires a defined save_model_filename"
                    .to_owned(),
            );
        }
        Ok(Some(SaveModelSpec {
            filename,
            when_terminate,
            model_number,
        }))
    }

    /// [`Self::read`], then stops on every refusal whose name is not in
    /// `allow`, and on a name in `allow` that nothing refuses.
    ///
    /// # Errors
    ///
    /// As [`Self::read`]; [`ConfigError::InvalidSetting`] listing every
    /// refusal not allowed, or every allowance that matches no refusal.
    pub fn from_inlists(
        header: &Path,
        mesa_dir: &Path,
        allow: &[String],
    ) -> Result<Self, ConfigError> {
        Self::from_inlists_with(header, mesa_dir, allow, true)
    }

    /// As [`Self::from_inlists`], with the `tdc` switch of
    /// [`Self::read_with`].
    ///
    /// # Errors
    ///
    /// As [`Self::from_inlists`].
    pub fn from_inlists_with(
        header: &Path,
        mesa_dir: &Path,
        allow: &[String],
        tdc: bool,
    ) -> Result<Self, ConfigError> {
        Self::from_inlists_hooked(header, mesa_dir, allow, tdc, None)
    }

    /// As [`Self::from_inlists_with`], with the declaration `decl` of the
    /// case's hook set applied before refusals are judged
    /// ([`Self::apply_declaration`]).
    ///
    /// # Errors
    ///
    /// As [`Self::from_inlists`] and [`Self::apply_declaration`].
    pub fn from_inlists_hooked(
        header: &Path,
        mesa_dir: &Path,
        allow: &[String],
        tdc: bool,
        decl: Option<&Declaration>,
    ) -> Result<Self, ConfigError> {
        let torque = decl.is_some_and(decl_handles_other_torque);
        let mut case = Self::read_with_torque(header, mesa_dir, tdc, torque)?;
        if let Some(d) = decl {
            case.apply_declaration(d)?;
        }
        case.judge(allow)
    }

    /// Stops on every refusal of the read case whose name is not in
    /// `allow`, and on a name in `allow` that nothing refuses; otherwise
    /// records the allowance and returns the case.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] listing every refusal not allowed,
    /// or every allowance that matches no refusal.
    pub fn judge(self, allow: &[String]) -> Result<Self, ConfigError> {
        self.judge_with_policy(allow, &levels::Policy::default())
    }

    /// As [`Self::judge`], applying `policy` (and any per-case replacement
    /// declaration loaded from `STAR_REPLACEMENTS_FILE`, the case directory
    /// or `STAR_REPLACEMENTS_DIR`) to
    /// bypassable replacement and unsupported-setting `ERROR`s. Unknown
    /// settings, wrong types, missing files, bad subscripts, and null
    /// assignments fail in [`read`] before this method runs and cannot be
    /// bypassed.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] listing every un-bypassed refusal,
    /// undeclared or stale replacement error, or stale allowance.
    pub fn judge_with_policy(
        self,
        allow: &[String],
        policy: &levels::Policy,
    ) -> Result<Self, ConfigError> {
        let mut case = self;
        // Control names as MESA writes them (any case) or as reported.
        let allow: Vec<String> =
            allow.iter().map(|a| a.to_ascii_lowercase()).collect();
        let allow = allow.as_slice();
        let keys = case.report.refused_keys();
        let stale: Vec<&String> =
            allow.iter().filter(|a| !keys.contains(*a)).collect();
        if !stale.is_empty() {
            return Err(ConfigError::InvalidSetting {
                name: "STAR_ALLOW_MISSING",
                value: format!(
                    "{}: nothing in the case is refused under these names",
                    stale
                        .iter()
                        .map(|s| s.as_str())
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            });
        }
        let decl =
            levels::load_case_replacement_declaration(&case.report.header)
                .map_err(|e| ConfigError::InvalidSetting {
                    name: "replacement_declaration",
                    value: e,
                })?;
        let header_name = case
            .report
            .header
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let (rep_warnings, rep_errors) = levels::judge_replacements_for_header(
            header_name,
            &case.report.replacements,
            policy,
            decl.as_ref(),
        );
        let accept_unsupported =
            policy.accept_ids.contains(levels::FINDING_UNSUPPORTED);
        let mut missing = Vec::new();
        let mut bypass_warnings = rep_warnings;
        for l in &case.report.lines {
            if let Class::Refused { key, why } = &l.class {
                if allow.contains(key) && key != rotation::START_KEY {
                    continue;
                }
                if key != rotation::START_KEY
                    && (policy.live_dangerously || accept_unsupported)
                {
                    let note = if accept_unsupported {
                        format!("accepted {}", levels::FINDING_UNSUPPORTED)
                    } else {
                        "bypassed by live_dangerously".to_owned()
                    };
                    bypass_warnings.push(format!(
                        "WARNING [{}]: &{} {} = {} [{key}]: {why} ({note})",
                        levels::FINDING_UNSUPPORTED,
                        l.group,
                        l.name,
                        l.value
                    ));
                } else {
                    missing.push(format!(
                        "&{} {} = {} [{key}]: {why}",
                        l.group, l.name, l.value
                    ));
                }
            }
        }
        let mut errors = Vec::new();
        if !missing.is_empty() {
            errors.push(format!(
                "the case asks for what the engine does not do (name each in STAR_ALLOW_MISSING to run anyway): {}",
                missing.join("; ")
            ));
        }
        if !rep_errors.is_empty() {
            let cmd = levels::declare_command_for(&case.report.header);
            errors.push(format!(
                "undeclared replacement(s) (run `{cmd}`, accept finding_id, or pass STAR_LIVE_DANGEROUSLY=1):\n{}",
                rep_errors.join("\n")
            ));
        }
        if !errors.is_empty() {
            return Err(ConfigError::InvalidSetting {
                name: "case_inlists",
                value: errors.join("\n"),
            });
        }
        case.report.allowed = allow.to_vec();
        case.report.warnings = bypass_warnings;
        case.report.live_dangerously = policy.live_dangerously;
        Ok(case)
    }

    /// Builds the list of active, user-supplied intake expectations that the
    /// runtime must receipt before the end of the first accepted step
    /// (`#2432` item 1), deriving membership from
    /// [`receipt_coverage::is_receipted`].
    #[must_use]
    pub fn receipt_expectations(
        &self,
    ) -> Vec<spyres_next_star::receipts::Expectation> {
        use spyres_next_star::receipts::{Expectation, ReceiptValue};
        let mut out = Vec::new();
        let mut seen = BTreeSet::new();
        let mut diff_factors: BTreeMap<usize, (f64, String)> = BTreeMap::new();
        let mut dt_switch_on = false;
        let mut dt_line: Option<&Line> = None;
        let mut tau_set_on = false;
        let mut tau_relax_on = false;
        let mut tau_val_line: Option<&Line> = None;
        let mut v_change_on = false;
        let mut new_v_line: Option<&Line> = None;
        let mut d_omega_change_on = false;
        let mut new_d_omega_line: Option<&Line> = None;
        let mut relax_tau_init_on = false;
        let mut relax_core_on = false;
        let mut relax_irrad_on = false;
        let mut set_omega_on = false;
        let mut set_surf_v_on = false;
        let mut near_zams_omega_on = false;
        let mut near_zams_surf_v_on = false;
        let mut near_zams_any_on = false;
        let mut save_on_term = false;
        let mut load_saved_on = false;
        let all_overshoot_schemes_blank = !self.report.lines.iter().any(|l| {
            l.group == "controls"
                && l.source != "default"
                && receipt_coverage::base_name(&l.name) == "overshoot_scheme"
                && !l
                    .value
                    .trim()
                    .trim_matches('\'')
                    .trim_matches('"')
                    .trim()
                    .is_empty()
        });
        for l in &self.report.lines {
            let base = receipt_coverage::base_name(&l.name);
            let is_true = parse_fortran_logical(&l.value) == Some(true);
            if l.group == "star_job"
                && (base == "set_initial_dt" || base == "limit_initial_dt")
                && is_true
            {
                dt_switch_on = true;
            }
            if l.group == "star_job" && is_true {
                match base {
                    "relax_initial_tau_factor" => relax_tau_init_on = true,
                    "relax_core" | "relax_initial_core" => relax_core_on = true,
                    "relax_initial_irradiation" => relax_irrad_on = true,
                    "set_omega" | "set_initial_omega" => set_omega_on = true,
                    "set_surface_rotation_v"
                    | "set_initial_surface_rotation_v" => set_surf_v_on = true,
                    "near_zams_relax_omega" => {
                        near_zams_omega_on = true;
                        near_zams_any_on = true;
                    }
                    "near_zams_relax_initial_surface_rotation_v" => {
                        near_zams_surf_v_on = true;
                        near_zams_any_on = true;
                    }
                    "near_zams_relax_omega_div_omega_crit" => {
                        near_zams_any_on = true;
                    }
                    "save_model_when_terminate" => save_on_term = true,
                    "load_saved_model" => load_saved_on = true,
                    _ => {}
                }
            }
            if l.group == "star_job" && base == "years_for_initial_dt" {
                dt_line = Some(l);
                continue;
            }
            if l.group == "star_job"
                && (base == "set_tau_factor"
                    || base == "set_initial_tau_factor")
                && parse_fortran_logical(&l.value) == Some(true)
            {
                tau_set_on = true;
            }
            if l.group == "star_job"
                && (base == "relax_tau_factor"
                    || base == "relax_initial_tau_factor")
                && parse_fortran_logical(&l.value) == Some(true)
            {
                tau_relax_on = true;
            }
            if l.group == "star_job" && base == "set_to_this_tau_factor" {
                tau_val_line = Some(l);
                continue;
            }
            if l.group == "star_job"
                && (base == "change_v_flag" || base == "change_initial_v_flag")
                && parse_fortran_logical(&l.value) == Some(true)
            {
                v_change_on = true;
            }
            if l.group == "star_job" && base == "new_v_flag" {
                new_v_line = Some(l);
                continue;
            }
            if l.group == "star_job"
                && (base == "change_d_omega_flag"
                    || base == "change_initial_d_omega_flag")
                && parse_fortran_logical(&l.value) == Some(true)
            {
                d_omega_change_on = true;
            }
            if l.group == "star_job" && base == "new_d_omega_flag" {
                new_d_omega_line = Some(l);
                continue;
            }
            if l.source == "default" {
                continue;
            }
            if !matches!(l.class, Class::Honoured(_)) {
                continue;
            }
            if base == "diffusion_class_factor" {
                if let Some(idx) = l
                    .name
                    .strip_prefix("diffusion_class_factor(")
                    .and_then(|s| s.strip_suffix(')'))
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    if let ReceiptValue::Float(f) =
                        ReceiptValue::parse_fortran(&l.value)
                    {
                        diff_factors.insert(idx, (f, l.source.clone()));
                    } else if let ReceiptValue::Int(i) =
                        ReceiptValue::parse_fortran(&l.value)
                    {
                        #[allow(clippy::cast_precision_loss)]
                        diff_factors.insert(idx, (i as f64, l.source.clone()));
                    }
                }
                continue;
            }
            if !receipt_coverage::is_receipted(l.group, base) {
                continue;
            }
            let parsed = ReceiptValue::parse_fortran(&l.value);
            if matches!(
                base,
                "do_element_diffusion"
                    | "do_diffusion_heating"
                    | "do_wd_sedimentation_heating"
                    | "do_conv_premix"
                    | "use_t_tau_gradr_factor"
                    | "new_rotation_flag"
                    | "change_rotation_flag"
                    | "change_initial_rotation_flag"
                    | "change_v_flag"
                    | "change_initial_v_flag"
                    | "change_d_omega_flag"
                    | "change_initial_d_omega_flag"
                    | "change_initial_z"
                    | "set_tau_factor"
                    | "set_min_d_mix"
                    | "change_net"
                    | "change_initial_net"
                    | "op_split_burn"
                    | "auto_extend_net"
                    | "use_special_weak_rates"
                    | "use_other_torque"
                    | "use_other_timestep_limit"
                    | "use_other_adjust_mdot"
                    | "use_accreted_material_j"
                    | "use_other_cgrav"
                    | "use_other_mesh_delta_coeff_factor"
                    | "use_other_mesh_functions"
                    | "use_other_rsp_build_model"
                    | "use_other_rsp_linear_analysis"
                    | "create_rsp_model"
                    | "near_zams_relax_initial_surface_rotation_v"
                    | "near_zams_relax_omega_div_omega_crit"
                    | "predictive_mix"
                    | "set_initial_tau_factor"
                    | "relax_initial_tau_factor"
                    | "set_initial_surface_rotation_v"
                    | "set_initial_omega"
                    | "relax_core"
                    | "relax_initial_core"
                    | "relax_initial_irradiation"
                    | "save_model_when_terminate"
                    | "load_saved_model"
                    | "set_initial_cumulative_energy_error"
                    | "set_initial_model_number"
                    | "set_initial_age"
                    | "set_initial_dt"
                    | "create_initial_model"
                    | "set_uniform_initial_composition"
                    | "use_3a_fl87"
            ) && parsed == ReceiptValue::Bool(false)
            {
                continue;
            }
            if l.group == "star_job" {
                match base {
                    "relax_to_this_tau_factor" if !relax_tau_init_on => {
                        continue;
                    }
                    "new_core_mass" | "relax_core_years_for_dt"
                        if !relax_core_on =>
                    {
                        continue;
                    }
                    "relax_irradiation_min_steps"
                    | "relax_irradiation_max_yrs_dt"
                    | "relax_to_this_irrad_flux"
                        if !relax_irrad_on =>
                    {
                        continue;
                    }
                    "new_omega" if !(set_omega_on || near_zams_omega_on) => {
                        continue;
                    }
                    "new_surface_rotation_v"
                        if !(set_surf_v_on || near_zams_surf_v_on) =>
                    {
                        continue;
                    }
                    "relax_omega_max_yrs_dt" if !near_zams_any_on => {
                        continue;
                    }
                    "remove_initial_center_by_temperature"
                        if matches!(
                            parsed,
                            ReceiptValue::Float(x) if x <= 0.0
                        ) || matches!(parsed, ReceiptValue::Int(i) if i <= 0) =>
                    {
                        continue;
                    }
                    "save_model_filename" if !save_on_term => continue,
                    "load_model_filename" if !load_saved_on => continue,
                    "new_cumulative_energy_error" if !near_zams_any_on => {
                        continue;
                    }
                    _ => {}
                }
            }
            if matches!(
                base,
                "cool_wind_rgb_scheme"
                    | "cool_wind_agb_scheme"
                    | "hot_wind_scheme"
            ) && matches!(&parsed, ReceiptValue::Str(s) if s.is_empty())
            {
                continue;
            }
            if matches!(
                base,
                "overshoot_scheme"
                    | "overshoot_zone_type"
                    | "overshoot_f"
                    | "predictive_mix"
                    | "predictive_zone_type"
                    | "predictive_superad_thresh"
                    | "change_net"
                    | "change_initial_net"
                    | "change_v_flag"
                    | "change_initial_v_flag"
                    | "change_d_omega_flag"
                    | "change_initial_d_omega_flag"
                    | "change_initial_z"
                    | "set_tau_factor"
                    | "load_model_filename"
                    | "save_model_filename"
                    | "required_termination_code_string"
            ) {
                if seen.insert(base.to_owned()) {
                    let waiting_on = match base {
                        "save_model_filename" => {
                            Some("end of evolution (save_model_when_terminate)")
                        }
                        "required_termination_code_string" => Some(
                            "end of evolution (required_termination_code_string)",
                        ),
                        _ => None,
                    };
                    let value = if base == "overshoot_scheme"
                        && all_overshoot_schemes_blank
                    {
                        ReceiptValue::Str(String::new())
                    } else {
                        ReceiptValue::Present
                    };
                    out.push(Expectation {
                        group: l.group,
                        name: base.to_owned(),
                        value,
                        source: l.source.clone(),
                        waiting_on,
                    });
                }
                continue;
            }
            if seen.insert(base.to_owned()) {
                let waiting_on = match base {
                    "auto_extend_net" => {
                        Some("extend_net abundance/temperature trigger")
                    }
                    "max_t_center_for_any_mass_loss"
                    | "max_t_center_for_full_mass_loss" => {
                        Some("Teff/central-T/Ledd wind gate")
                    }
                    "relax_omega_max_yrs_dt" => {
                        Some("Lnuc_div_L_zams_limit for near_zams_rotation")
                    }
                    "new_omega" | "new_surface_rotation_v"
                        if near_zams_any_on
                            && !(set_omega_on || set_surf_v_on) =>
                    {
                        Some("Lnuc_div_L_zams_limit for near_zams_rotation")
                    }
                    "save_model_when_terminate" => {
                        Some("end of evolution (save_model_when_terminate)")
                    }
                    "new_cumulative_energy_error" => {
                        Some("Lnuc_div_L_zams_limit for near_zams_rotation")
                    }
                    _ => None,
                };
                out.push(Expectation {
                    group: l.group,
                    name: base.to_owned(),
                    value: parsed,
                    source: l.source.clone(),
                    waiting_on,
                });
            }
        }
        if seen.contains("do_element_diffusion") && !diff_factors.is_empty() {
            let max_idx = diff_factors.keys().copied().max().unwrap_or(0);
            let mut vals = vec![1.0; max_idx];
            let first_src = diff_factors
                .values()
                .next()
                .map_or_else(|| "default".to_owned(), |(_, s)| s.clone());
            for (k, (v, _)) in diff_factors {
                if k >= 1 && k <= vals.len() {
                    vals[k - 1] = v;
                }
            }
            out.push(Expectation {
                group: "controls",
                name: "diffusion_class_factor".to_owned(),
                value: ReceiptValue::FloatSlice(vals),
                source: first_src,
                waiting_on: None,
            });
        }
        if dt_switch_on {
            if let Some(l) = dt_line {
                let value = ReceiptValue::parse_fortran(&l.value);
                let positive = matches!(value, ReceiptValue::Float(v) if v > 0.0)
                    || matches!(value, ReceiptValue::Int(i) if i > 0);
                if positive {
                    out.push(Expectation {
                        group: l.group,
                        name: "years_for_initial_dt".to_owned(),
                        value,
                        source: l.source.clone(),
                        waiting_on: None,
                    });
                }
            }
        }
        if tau_set_on && !tau_relax_on {
            if let Some(l) = tau_val_line {
                if l.source != "default"
                    && matches!(l.class, Class::Honoured(_))
                {
                    out.push(Expectation {
                        group: l.group,
                        name: "set_to_this_tau_factor".to_owned(),
                        value: ReceiptValue::parse_fortran(&l.value),
                        source: l.source.clone(),
                        waiting_on: None,
                    });
                }
            }
        }
        if v_change_on {
            if let Some(l) = new_v_line {
                if matches!(l.class, Class::Honoured(_)) {
                    out.push(Expectation {
                        group: l.group,
                        name: "new_v_flag".to_owned(),
                        value: ReceiptValue::parse_fortran(&l.value),
                        source: l.source.clone(),
                        waiting_on: None,
                    });
                }
            }
        }
        if d_omega_change_on {
            if let Some(l) = new_d_omega_line {
                if matches!(l.class, Class::Honoured(_)) {
                    out.push(Expectation {
                        group: l.group,
                        name: "new_d_omega_flag".to_owned(),
                        value: ReceiptValue::parse_fortran(&l.value),
                        source: l.source.clone(),
                        waiting_on: None,
                    });
                }
            }
        }
        out
    }
}

/// Records an explicit `OutputMissing` line when any inlist visited by
/// `read_all` enables the `&colors` synthetic photometry namelist
/// (`use_colors = .true.`), which `GROUPS` does not read.
fn colors_gate_lines(entries: &[read::Entry]) -> Vec<Line> {
    let mut seen = BTreeSet::new();
    for e in entries {
        if !seen.insert(e.file.clone()) {
            continue;
        }
        let Ok(blocks) = spyres_schema::parse_namelist_file(&e.file) else {
            continue;
        };
        for b in blocks
            .into_iter()
            .filter(|b| b.name.eq_ignore_ascii_case("colors"))
        {
            if b.assignments.iter().any(|en| {
                en.name.eq_ignore_ascii_case("use_colors")
                    && matches!(en.value, ControlValue::Logical(true))
            }) {
                return vec![Line {
                    group: "colors",
                    name: "use_colors".to_owned(),
                    value: ".true.".to_owned(),
                    source: e.file.display().to_string(),
                    class: Class::Honoured(
                        "synthetic photometry via spyres-colors (&colors)"
                            .to_owned(),
                    ),
                }];
            }
        }
    }
    Vec::new()
}

/// The file of `load_saved_model`'s `load_model_filename` in the case
/// directory of `header`, when the case loads one and it is there.
fn start_model_path(report: &Report, header: &Path) -> Option<PathBuf> {
    let job = |n: &str| {
        report
            .lines
            .iter()
            .find(|l| l.group == "star_job" && l.name == n)
            .map(|l| l.value.clone())
    };
    if job("load_saved_model").as_deref() != Some(".true.") {
        return None;
    }
    let file = job("load_model_filename")?;
    start::resolve_mod_file(header.parent()?, &file)
}

fn push_not_reached(lines: &[Line], cfg: &mut StarConfig) {
    // One run-time test per control that asks for a feature not yet reached.
    for l in lines {
        if let Class::NotReached { key, why, reach } = &l.class {
            if !cfg.not_reached.iter().any(|g| g.control == *key) {
                cfg.not_reached.push(NotReached {
                    control: key.clone(),
                    reach: *reach,
                    lacks: why.clone(),
                });
            }
        }
    }
}

/// Owned counterpart of [`ControlUse`] for declarations loaded from JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnedControlUse {
    /// Read by the named hook of the case's hook set.
    Hook(String),
    /// Read only to form output that the run does not write.
    OutputOnly(String),
    /// Read by nothing in the case's extras.
    Unread,
    /// Has an effect the engine does not do yet; kept refused with this
    /// reason so the scoreboard shows why.
    Refused(String),
}

/// Owned counterpart of [`ControlDecl`] for declarations loaded from JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedControlDecl {
    /// Entry name as the intake names it, lower case (e.g. `x_ctrl(2)`).
    pub name: String,
    /// How the extras use this entry.
    pub usage: OwnedControlUse,
    /// Upstream read locations (`file:line`), empty when unread.
    pub reads: String,
}

/// Owned counterpart of [`OtherUse`] for declarations loaded from JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OwnedOtherUse {
    /// The case's routine is reproduced by the named hook.
    Hook(String),
    /// Never pointed; the text says why MESA's default changes nothing.
    NotPointed(String),
}

/// Owned counterpart of [`spyres_next_star::hooks::OtherDecl`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedOtherDecl {
    /// The `use_other_*` switch, lower case.
    pub name: String,
    /// What the extras do with it.
    pub usage: OwnedOtherUse,
    /// Upstream `file:line` of the routine that runs.
    pub reads: String,
}

/// Owned counterpart of [`Declaration`] for declarations loaded from JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OwnedDeclaration {
    /// Expected SHA-256 (lower-case hex) of `src/run_star_extras.f90`.
    pub extras_sha256: String,
    /// Declared `x_*ctrl` entries.
    pub controls: Vec<OwnedControlDecl>,
    /// Declared `use_other_*` switches.
    pub other_hooks: Vec<OwnedOtherDecl>,
    /// Outputs MESA writes that the run does not.
    pub not_written: Vec<String>,
    /// Upstream `file:line` sites requesting step redo or retry that the
    /// hooks do not reproduce (refused).
    pub redo_or_retry: Vec<String>,
    /// Upstream `file:line` sites requesting a redo that the hooks'
    /// per-try call reproduces.
    pub redo: Vec<String>,
}

impl CaseConfig {
    /// Applies the declaration `decl` of the case's hook set
    /// ([`spyres_next_star::hooks`]): each `x_*ctrl` entry it declares
    /// takes the class of its use (read by a hook: honoured; read only
    /// for output: output missing; read by nothing: inert), entries it
    /// declares at their default get a line, and each output it names as
    /// not written gets an output-missing line. Set entries it does not
    /// declare stay refused.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] when the declaration names anything
    /// but an `x_*ctrl` entry or lists a redo or retry, or when the case's
    /// `src/run_star_extras.f90` cannot be read or is not the file the
    /// declaration was written from.
    pub fn apply_declaration(
        &mut self,
        decl: &Declaration,
    ) -> Result<(), ConfigError> {
        let owned = OwnedDeclaration {
            extras_sha256: decl.extras_sha256.to_owned(),
            controls: decl
                .controls
                .iter()
                .map(|c| OwnedControlDecl {
                    name: c.name.to_owned(),
                    usage: match c.usage {
                        ControlUse::Hook(h) => {
                            OwnedControlUse::Hook(h.to_owned())
                        }
                        ControlUse::OutputOnly(w) => {
                            OwnedControlUse::OutputOnly(w.to_owned())
                        }
                        ControlUse::Unread => OwnedControlUse::Unread,
                        ControlUse::Refused(why) => {
                            OwnedControlUse::Refused(why.to_owned())
                        }
                    },
                    reads: c.reads.to_owned(),
                })
                .collect(),
            other_hooks: decl
                .other_hooks
                .iter()
                .map(|o| OwnedOtherDecl {
                    name: o.name.to_owned(),
                    usage: match o.usage {
                        OtherUse::Hook(h) => OwnedOtherUse::Hook(h.to_owned()),
                        OtherUse::NotPointed(w) => {
                            OwnedOtherUse::NotPointed(w.to_owned())
                        }
                    },
                    reads: o.reads.to_owned(),
                })
                .collect(),
            not_written: decl
                .not_written
                .iter()
                .map(|w| (*w).to_owned())
                .collect(),
            redo_or_retry: decl
                .redo_or_retry
                .iter()
                .map(|r| (*r).to_owned())
                .collect(),
            redo: decl.redo.iter().map(|r| (*r).to_owned()).collect(),
        };
        self.apply_owned_declaration(&owned)
    }

    /// As [`Self::apply_declaration`], taking an owned [`OwnedDeclaration`]
    /// parsed from JSON without leaking strings.
    ///
    /// # Errors
    ///
    /// Same validation errors as [`Self::apply_declaration`].
    pub fn apply_owned_declaration(
        &mut self,
        decl: &OwnedDeclaration,
    ) -> Result<(), ConfigError> {
        let dir = self
            .report
            .header
            .parent()
            .map_or_else(PathBuf::new, Path::to_path_buf);
        let files = extras::read_extras(&dir).map_err(|e| {
            ConfigError::InvalidSetting {
                name: "run_star_extras",
                value: e,
            }
        })?;
        let path = files.main.clone();
        let got = files.digest;
        if got != decl.extras_sha256 {
            return Err(ConfigError::InvalidSetting {
                name: "run_star_extras",
                value: format!(
                    "{} has digest {got}; the case's hook declaration was \
                     written from {}",
                    path.display(),
                    decl.extras_sha256
                ),
            });
        }
        // A redo the hooks reproduce runs through their per-try call
        // (`StarHooks::check_try`); any other redo or retry is refused.
        if !decl.redo_or_retry.is_empty() {
            return Err(ConfigError::InvalidSetting {
                name: "run_star_extras",
                value: format!(
                    "the case's extras ask for a redo or retry of the step \
                     ({}) that the case's hooks do not reproduce",
                    decl.redo_or_retry.join(", ")
                ),
            });
        }
        // A declaration speaks only for the case's own entries: no engine
        // control can be declared honoured, output-only or inert.
        if let Some(c) = decl.controls.iter().find(|c| !is_x_entry(&c.name)) {
            return Err(ConfigError::InvalidSetting {
                name: "run_star_extras",
                value: format!(
                    "the case's hook declaration names {}, which is not an \
                     x_ctrl, x_integer_ctrl, x_logical_ctrl or \
                     x_character_ctrl entry",
                    c.name
                ),
            });
        }
        for l in self
            .report
            .lines
            .iter_mut()
            .filter(|l| l.group == "extras" && l.name == extras::LINE)
        {
            l.class = Class::Honoured(
                "the case's hook set was declared from this file".to_owned(),
            );
        }
        let class_of = |c: &OwnedControlDecl| match &c.usage {
            OwnedControlUse::Hook(h) => Class::Honoured(format!(
                "read by the case hook {h} ({})",
                c.reads
            )),
            OwnedControlUse::OutputOnly(what) => Class::OutputMissing(format!(
                "read only for output the run does not write: {what} ({})",
                c.reads
            )),
            OwnedControlUse::Unread => Class::Inert(
                "set by the case; read by nothing in its run_star_extras \
                 (declared by its hook set)",
            ),
            OwnedControlUse::Refused(why) => Class::Refused {
                key: c.name.clone(),
                why: format!("{why} ({})", c.reads),
            },
        };
        for c in &decl.controls {
            match self
                .report
                .lines
                .iter_mut()
                .find(|l| l.group == "controls" && l.name == c.name)
            {
                Some(l) => l.class = class_of(c),
                None => self.report.lines.push(Line {
                    group: "controls",
                    name: c.name.clone(),
                    value: "(default)".to_owned(),
                    source: "default".to_owned(),
                    class: class_of(c),
                }),
            }
        }
        self.apply_other_hooks(&decl.other_hooks)?;
        for what in &decl.not_written {
            self.report.lines.push(Line {
                group: "extras",
                name: "run_star_extras".to_owned(),
                value: String::new(),
                source: path.display().to_string(),
                class: Class::OutputMissing(format!("not written: {what}")),
            });
        }
        Ok(())
    }

    /// Accepts `overshoot_scheme = 'other'` when the case's hook supplies
    /// `other_overshooting_scheme`, re-parsing the overshoot sets onto
    /// `self.config.overshoot`.
    ///
    /// # Errors
    /// Returns an error if the overshoot controls fail validation even with
    /// `'other'` allowed.
    pub fn accept_other_overshoot(
        &mut self,
        header: &Path,
        mesa_dir: &Path,
    ) -> Result<(), ConfigError> {
        let has_other = self.report.lines.iter().any(|l| {
            l.group == "controls"
                && matches!(&l.class, Class::Refused { key, why } if key == "overshoot_scheme" && why.contains("= 'other'"))
        });
        if !has_other {
            return Ok(());
        }
        let defaults = Defaults::load(mesa_dir)?;
        let types = read::member_types();
        let (entries, _) = read_all(header, &types)?;
        let eff = Effective::new(&entries);
        let values = CaseValues::new(&eff, &defaults, header, false, &[]);
        let settings =
            table::parse_overshoot_with_other(&values).map_err(|why| {
                ConfigError::InvalidSetting {
                    name: "overshoot_scheme",
                    value: why,
                }
            })?;
        let n = settings.sets.len();
        self.config.overshoot = settings;
        for l in &mut self.report.lines {
            if l.group == "controls"
                && matches!(&l.class, Class::Refused { key, .. } if key == "overshoot_scheme")
            {
                l.class = Class::Honoured(format!(
                    "MESA's overshooting with hook 'other', {n} parameter set(s)"
                ));
            }
        }
        Ok(())
    }
}

impl CaseConfig {
    /// The classes of the declared `use_other_*` switches
    /// ([`Declaration::other_hooks`]), where this part turns the switch
    /// on: the declaration covers every part of the case, and a part that
    /// leaves the switch off calls no routine.
    fn apply_other_hooks(
        &mut self,
        other: &[OwnedOtherDecl],
    ) -> Result<(), ConfigError> {
        for o in other {
            let class = other_class(o)?;
            if let Some(l) = self
                .report
                .lines
                .iter_mut()
                .find(|l| l.group == "controls" && l.name == o.name)
            {
                if l.value == ".true." || l.value == "true" {
                    l.class = class;
                } else if let OwnedOtherUse::Hook(m) = &o.usage {
                    l.class = Class::InertByCase(format!(
                        "declared hook {m} is attached; {} is {} in the \
                         inlist (may be set by the case's own program; \
                         not claimed .true.)",
                        o.name, l.value
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Whether `decl` accounts for `use_other_torque` via `Hook("other_torque")`
/// or `NotPointed`.
#[must_use]
pub fn decl_handles_other_torque(decl: &Declaration) -> bool {
    use spyres_next_star::hooks::OtherUse;
    decl.other_hooks.iter().any(|o| {
        o.name == "use_other_torque"
            && matches!(
                o.usage,
                OtherUse::Hook("other_torque") | OtherUse::NotPointed(_)
            )
    })
}

/// The `use_other_*` hooks the engine applies, with the [`StarHooks`]
/// method that gives each: the alpha rule
/// ([`spyres_next_star::hooks::AlphaRule`], applied per face by
/// [`spyres_next_star::alpha_mlt`]) and the per-face gravitational
/// constant ([`spyres_next_star::cgrav::CgravRule`], read wherever MESA
/// reads `cgrav(k)`, [`spyres_next_star::cgrav`]). A case that declares
/// any other hook is refused.
///
/// [`StarHooks`]: spyres_next_star::hooks::StarHooks
const APPLIED_OTHER_HOOKS: &[(&str, &str)] = &[
    ("use_other_alpha_mlt", "alpha_mlt"),
    (
        "use_other_mesh_delta_coeff_factor",
        "other_mesh_delta_coeff_factor",
    ),
    ("use_other_mesh_functions", "other_mesh_functions"),
    ("use_other_cgrav", "cgrav"),
    ("use_other_rsp_build_model", "rsp_build_model"),
    ("use_other_rsp_linear_analysis", "rsp_linear_analysis"),
    ("use_other_wind", "other_wind"),
    ("use_other_adjust_mdot", "other_adjust_mdot"),
    ("use_other_torque", "other_torque"),
    ("use_other_timestep_limit", "other_timestep_limit"),
    ("use_other_build_initial_model", "start_model"),
    ("use_other_surface_pt", "other_surface_pt"),
    ("use_other_kap", "other_kap"),
];

/// The class of a declared `use_other_*` switch.
fn other_class(o: &OwnedOtherDecl) -> Result<Class, ConfigError> {
    if !o.name.starts_with("use_other_") {
        return Err(ConfigError::InvalidSetting {
            name: "run_star_extras",
            value: format!(
                "the case's hook declaration names {} among its other_* \
                 hooks, which is not a use_other_* switch",
                o.name
            ),
        });
    }
    Ok(match &o.usage {
        OwnedOtherUse::NotPointed(why) => Class::InertByCase(why.clone()),
        OwnedOtherUse::Hook(m) => {
            if APPLIED_OTHER_HOOKS.contains(&(o.name.as_str(), m.as_str())) {
                Class::Honoured(format!(
                    "the case's routine, reproduced by its hook {m} ({})",
                    o.reads
                ))
            } else {
                Class::Refused {
                    key: o.name.clone(),
                    why: format!(
                        "the case's routine ({}) has a hook ({m}), which the \
                         engine does not apply yet",
                        o.reads
                    ),
                }
            }
        }
    })
}

/// Whether `name` is an `x_*ctrl(n)` entry, `n` a positive integer, in
/// the intake's lower-case spelling.
fn is_x_entry(name: &str) -> bool {
    [
        "x_ctrl(",
        "x_integer_ctrl(",
        "x_logical_ctrl(",
        "x_character_ctrl(",
    ]
    .iter()
    .find_map(|p| name.strip_prefix(p))
    .and_then(|rest| rest.strip_suffix(')'))
    .is_some_and(|n| {
        !n.is_empty()
            && n.bytes().all(|b| b.is_ascii_digit())
            && n.parse::<usize>().is_ok_and(|v| v > 0)
    })
}
fn values_set(v: &CaseValues<'_>, group: &str, name: &str) -> Vec<usize> {
    table::Values::set_elements(v, group, name)
}

/// The lines of the MESA limits' controls, with their own classes, and a
/// refusal of the combination when [`MesaLimitControls::finish`] refuses
/// it for a reason no line carries.
fn limit_lines(
    limits: &MesaLimitControls,
    eff: &Effective,
    owned: &BTreeSet<String>,
    lines: &mut Vec<Line>,
) {
    // The MESA limits' own classes.
    let finish = limits.finish();
    for l in limits.entries() {
        let base = l.name.split('(').next().unwrap_or(&l.name).to_owned();
        if !owned.contains(&base) {
            continue;
        }
        let k = l
            .name
            .split_once('(')
            .and_then(|(_, r)| r.trim_end_matches(')').parse::<usize>().ok())
            .unwrap_or(1);
        let entry = eff
            .set
            .get(&("controls".to_owned(), base.clone()))
            .and_then(|m| m.get(&k));
        let class = match l.class {
            // `mix_factor = 0` acts beyond the limits: say so on its line.
            #[allow(clippy::float_cmp)] // MESA compares to exactly 0
            LimitClass::Honoured | LimitClass::Off
                if base == "mix_factor" && limits.mix_factor == 0.0 =>
            {
                Class::Honoured(
                    "0: mixing of the composition is off, no face mixes it (sig = mix_factor*cdc, mix_info.f90:1419; do_mix off, struct_burn_mix.f90:80); the composition limits return without mixing or burning (timestep.f90:501, 1492, 1527); the mixing coefficients are still formed for the mesh"
                        .to_owned(),
                )
            }
            LimitClass::Honoured => {
                Class::Honoured("MESA timestep limit".to_owned())
            }
            LimitClass::Off => {
                Class::Honoured("MESA timestep limit, off".to_owned())
            }
            LimitClass::NotApplied(why) => Class::Shortcut(format!(
                "MESA timestep limit not applied (L-v030-limits): {why}"
            )),
            LimitClass::Refused(q) => Class::Refused {
                key: base.clone(),
                why: format!("MESA timestep limit not transcribed: {q}"),
            },
        };
        lines.push(Line {
            group: "controls",
            name: l.name,
            value: l.value,
            source: entry.map_or_else(|| "default".to_owned(), read::source),
            class,
        });
    }
    if let Err(e) = finish {
        if !lines.iter().any(|l| {
            l.group == "controls"
                && owned.contains(l.name.split('(').next().unwrap_or(&l.name))
                && matches!(l.class, Class::Refused { .. })
        }) {
            lines.push(Line {
                group: "controls",
                name: "varcontrol_target".to_owned(),
                value: format!("{:e}", limits.varcontrol_target),
                source: "limits".to_owned(),
                class: Class::Refused {
                    key: "varcontrol_target".to_owned(),
                    why: e.to_string(),
                },
            });
        }
    }
}

#[cfg(test)]
mod other_hook_receipt_tests {
    use super::*;

    #[test]
    fn attached_hook_with_false_flag_notes_mismatch_instead_of_claiming_true() {
        let mut cfg = CaseConfig {
            config: StarConfig::new("basic.net", 0.02, 1.89),
            stops: CaseStops::default(),
            report: Report {
                header: PathBuf::from("inlist"),
                lines: vec![Line {
                    group: "controls",
                    name: "use_other_cgrav".to_owned(),
                    value: ".false.".to_owned(),
                    source: "inlist".to_owned(),
                    class: Class::Inert("off at default"),
                }],
                allowed: Vec::new(),
                absent: Vec::new(),
                replacements: Vec::new(),
                warnings: Vec::new(),
                live_dangerously: false,
            },
            start_model: None,
        };
        let decl = OwnedOtherDecl {
            name: "use_other_cgrav".to_owned(),
            reads: "test".to_owned(),
            usage: OwnedOtherUse::Hook("cgrav".to_owned()),
        };
        cfg.apply_other_hooks(&[decl]).expect("apply other hooks");
        match &cfg.report.lines[0].class {
            Class::InertByCase(msg) => {
                assert!(msg.contains("attached"), "{msg}");
                assert!(msg.contains(".false."), "{msg}");
                assert!(msg.contains("not claimed .true."), "{msg}");
            }
            other => panic!("expected InertByCase note, got {other:?}"),
        }
    }

    #[test]
    fn extend_net_reads_custom_nets_defaults_when_omitted_and_none_when_false()
    {
        let mk = |lines: Vec<(&str, &str)>| CaseConfig {
            config: StarConfig::new("basic.net", 0.02, 1.89),
            stops: CaseStops::default(),
            report: Report {
                header: PathBuf::from("inlist"),
                lines: lines
                    .into_iter()
                    .map(|(n, v)| Line {
                        group: "star_job",
                        name: n.to_owned(),
                        value: v.to_owned(),
                        source: "inlist".to_owned(),
                        class: Class::Honoured("test".to_owned()),
                    })
                    .collect(),
                allowed: Vec::new(),
                absent: Vec::new(),
                replacements: Vec::new(),
                warnings: Vec::new(),
                live_dangerously: false,
            },
            start_model: None,
        };

        // Explicit .false. -> Ok(None).
        let off = mk(vec![("auto_extend_net", ".false.")]);
        assert!(off.extend_net(0.02).expect("off ok").is_none());

        // .true. with omitted nets -> MESA star_job.defaults.
        let def = mk(vec![("auto_extend_net", ".true.")]);
        let ax = def
            .extend_net(0.015)
            .expect("def ok")
            .expect("Some when true");
        assert_eq!(ax.nets.h_he_net, "basic.net");
        assert_eq!(ax.nets.co_net, "co_burn.net");
        assert_eq!(ax.nets.adv_net, "approx21.net");
        assert!((ax.initial_z - 0.015).abs() <= 1e-15);

        // .true. with custom net names.
        let custom = mk(vec![
            ("auto_extend_net", ".true."),
            ("h_he_net", "'basic.net'"),
            ("co_net", "'co_burn.net'"),
            ("adv_net", "'mesa_49.net'"),
        ]);
        let axc = custom
            .extend_net(0.03)
            .expect("custom ok")
            .expect("Some when true");
        assert_eq!(axc.nets.adv_net, "mesa_49.net");
        assert!((axc.initial_z - 0.03).abs() <= 1e-15);
    }
}
