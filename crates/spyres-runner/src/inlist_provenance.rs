// SPDX-License-Identifier: GPL-3.0-or-later
//! Static inlist load provenance for direct-mode runs (`#2234`).
//!
//! A run started from a MESA work directory freezes each stage's controls
//! with one `__freeze_initial__` baseline event, so the run record would
//! otherwise carry no per-key load history. This module re-reads a stage's
//! entry inlist with the [`spyres_schema`] namelist parser, follows the
//! `read_extra_<prefix>_inlist(1:5)` includes in the order the engine's
//! loader does, and records one `InlistAssignment` event per assignment with
//! its file, line and include chain. It also looks up the MESA `.defaults`
//! value a control returns to when a later stage's inlist leaves it unset.
//!
//! The walk mirrors `InlistBundle::load_sections_in_case_dir` in
//! `spyres-star` (the slot copy-and-reset loop of
//! `star/private/ctrls_io.f90:697-708` and
//! `star/private/star_job_ctrls_io.f90:597-607`); the test
//! `inlist_walk_matches_engine_loader` checks the two agree on every
//! assignment of every MESA test-suite inlist.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use spyres_schema::provenance::{
    ControlWriteLog, ProvenanceValue, SourceLocation, WriteKind, WriteRecord,
};
use spyres_schema::{
    default_mesa_lower_bound, is_include_key, parse_defaults_file,
    parse_namelist_file, section_include_prefix, ControlDefault, ControlValue,
    NamelistAssignment,
};
use spyres_star::inlist::parser::InlistBundle;

/// `max_extra_inlists` (`star/private/star_job_ctrls_io.f90:30`).
const MAX_EXTRA_INLISTS: usize = 5;
/// Nesting limit of the namelist readers (`star/private/ctrls_io.f90:665`).
const MAX_INCLUDE_LEVEL: usize = 10;

/// Actor tag on load events recorded from a direct-mode inlist read.
pub const INLIST_LOAD_ACTOR: &str = "inlist_load";

/// The `read_extra_<prefix>_inlist(1:5)` and `extra_<prefix>_inlist_name(1:5)`
/// module variables of one namelist reader, kept across the recursion.
#[derive(Default)]
struct Slots {
    read: [bool; MAX_EXTRA_INLISTS],
    name: [Option<String>; MAX_EXTRA_INLISTS],
    line: [usize; MAX_EXTRA_INLISTS],
    aborted: bool,
}

struct SectionWalk<'a> {
    case_dir: &'a Path,
    namelist: String,
    prefix: String,
    slots: Slots,
    log: ControlWriteLog,
    /// `.defaults` declarations, used to name the slot of an unsubscripted
    /// assignment to an array control (`None`: names are left as written).
    defaults: Option<&'a mut MesaDefaults>,
    /// Lowest integer subscript written to each array key in this walk.
    min_subscript: HashMap<String, i64>,
}

/// Whether a missing extra inlist ends this namelist's reading silently
/// (`star/private/ctrls_io.f90:628-638, 672-676`,
/// `star/private/star_job_ctrls_io.f90:545-546, 570-574`); for other
/// namelists the engine stops the run with an error.
fn missing_extra_is_silent(namelist: &str) -> bool {
    matches!(namelist, "controls" | "star_job")
}

fn display_path(case_dir: &Path, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(case_dir) {
        return rel.to_string_lossy().into_owned();
    }
    if let (Some(parent), Some(name)) = (path.parent(), path.file_name()) {
        if case_dir.parent() == parent.parent() {
            if let Some(dir) = parent.file_name() {
                return format!(
                    "../{}/{}",
                    dir.to_string_lossy(),
                    name.to_string_lossy()
                );
            }
        }
    }
    path.to_string_lossy().into_owned()
}

/// The slot index `1..=5` of an include directive `base(idx)` or the legacy
/// unsubscripted `base<idx>` spelling, as `try_get_indexed_bool` and
/// `try_get_indexed_inlist_name` read them in `spyres-star`.
fn slot_of(assign: &NamelistAssignment, base: &str) -> Option<usize> {
    let name = assign.name.to_ascii_lowercase();
    let idx = if name == base {
        assign.subscript.as_deref()?.trim().parse::<usize>().ok()?
    } else {
        let rest = name.strip_prefix(base)?;
        if assign.subscript.is_some() {
            return None;
        }
        rest.parse::<usize>().ok()?
    };
    (1..=MAX_EXTRA_INLISTS).contains(&idx).then_some(idx)
}

impl SectionWalk<'_> {
    /// The subscript an assignment is recorded under. A Fortran namelist
    /// read of one unsubscripted value into an array sets its first element,
    /// so for a control the `.defaults` files declare as an array (or that
    /// this walk saw subscripted) the slot is named explicitly, as the
    /// converter names it (`spyres.migrate.resolver._array_lower_bound_slot`:
    /// the array's lower bound, else the lowest subscript written).
    fn record_subscript(
        &mut self,
        assign: &NamelistAssignment,
    ) -> Option<String> {
        let key = assign.name.to_ascii_lowercase();
        if let Some(sub) = assign.subscript.as_deref() {
            if let Ok(idx) = sub.trim().parse::<i64>() {
                let min = self.min_subscript.entry(key).or_insert(idx);
                *min = (*min).min(idx);
            }
            return Some(sub.to_owned());
        }
        if let Some(defs) = self.defaults.as_deref_mut() {
            if defs.is_array(&self.namelist, &key) {
                let lb = default_mesa_lower_bound(&self.namelist, &key, 0);
                return Some(lb.to_string());
            }
        }
        self.min_subscript.get(&key).map(ToString::to_string)
    }

    fn record(
        &mut self,
        assign: &NamelistAssignment,
        file: &str,
        chain: &[String],
    ) {
        let subscript = self.record_subscript(assign);
        self.log.record_write(WriteRecord {
            kind: WriteKind::InlistAssignment,
            namelist: &self.namelist,
            key: &assign.name,
            subscript: subscript.as_deref(),
            old_value: None,
            value: ProvenanceValue::from(&assign.value),
            model_number: None,
            source: SourceLocation {
                file: file.to_owned(),
                line: (assign.line_number > 0).then_some(assign.line_number),
                namelist: self.namelist.clone(),
                include_chain: chain.to_vec(),
            },
            reason: None,
            actor: Some(INLIST_LOAD_ACTOR),
            site_id: None,
        });
    }

    /// Records one block's assignments and merges the include slots it sets
    /// (the last write to a slot in the block wins, as `SectionControls`
    /// keeps it in the engine's loader).
    fn read_block(
        &mut self,
        assigns: &[NamelistAssignment],
        file: &str,
        chain: &[String],
    ) {
        let read_base = format!("read_extra_{}_inlist", self.prefix);
        let name_base = format!("extra_{}_inlist_name", self.prefix);
        let legacy_prefix = format!("extra_{}_inlist", self.prefix);
        let mut flag: [Option<bool>; MAX_EXTRA_INLISTS] = Default::default();
        let mut named: [Option<String>; MAX_EXTRA_INLISTS] = Default::default();
        let mut legacy_name: [Option<String>; MAX_EXTRA_INLISTS] =
            Default::default();
        let mut unsub_name: Option<String> = None;
        let mut lines = [0_usize; MAX_EXTRA_INLISTS];
        for assign in assigns {
            if is_include_key(&self.namelist, &assign.name) {
                let low = assign.name.to_ascii_lowercase();
                if let Some(idx) = slot_of(assign, &read_base) {
                    if let ControlValue::Logical(b) = assign.value {
                        flag[idx - 1] = Some(b);
                        lines[idx - 1] = assign.line_number;
                    }
                } else if let ControlValue::String(s) = &assign.value {
                    if low == name_base && assign.subscript.is_some() {
                        if let Some(idx) = slot_of(assign, &name_base) {
                            named[idx - 1] = Some(s.clone());
                            if lines[idx - 1] == 0 {
                                lines[idx - 1] = assign.line_number;
                            }
                        }
                    } else if low == name_base && assign.subscript.is_none() {
                        unsub_name = Some(s.clone());
                    } else if let Some(idx) = low
                        .strip_prefix(&legacy_prefix)
                        .and_then(|r| r.strip_suffix("_name"))
                        .and_then(|d| d.parse::<usize>().ok())
                        .filter(|i| (1..=MAX_EXTRA_INLISTS).contains(i))
                    {
                        legacy_name[idx - 1] = Some(s.clone());
                    }
                }
                // Include directives are consumed by the reader and reset
                // after the read (`star/private/ctrls_io.f90:698-701`), so
                // they are not recorded as control values.
                continue;
            }
            self.record(assign, file, chain);
        }
        for i in 0..MAX_EXTRA_INLISTS {
            if let Some(b) = flag[i] {
                self.slots.read[i] = b;
                self.slots.line[i] = lines[i];
            }
            let name = named[i].clone().or_else(|| {
                (flag[i] == Some(true))
                    .then(|| {
                        legacy_name[i].clone().or_else(|| unsub_name.clone())
                    })
                    .flatten()
            });
            if let Some(n) = name {
                self.slots.name[i] = Some(n);
                if self.slots.line[i] == 0 {
                    self.slots.line[i] = lines[i];
                }
            }
        }
    }

    /// Reads `path` for this namelist at `level`, recursing into the extra
    /// inlists it names. Returns `Err` where the engine's loader would.
    fn walk(
        &mut self,
        path: &Path,
        level: usize,
        chain: &[String],
    ) -> Result<(), String> {
        if level >= MAX_INCLUDE_LEVEL {
            if missing_extra_is_silent(&self.namelist) {
                self.slots.aborted = true;
                return Ok(());
            }
            return Err(format!(
                "too many levels of nested extra inlist files at '{}'",
                path.display()
            ));
        }
        let blocks = parse_namelist_file(path).map_err(|e| {
            format!("failed to parse '{}': {e}", path.display())
        })?;
        let file = display_path(self.case_dir, path);
        for block in &blocks {
            if !block.name.eq_ignore_ascii_case(&self.namelist)
                || self.slots.aborted
            {
                continue;
            }
            self.read_block(&block.assignments, &file, chain);
            for i in 0..MAX_EXTRA_INLISTS {
                let read_flag = self.slots.read[i];
                let name = self.slots.name[i].take();
                let trig = std::mem::take(&mut self.slots.line[i]);
                self.slots.read[i] = false;
                if !read_flag {
                    continue;
                }
                // An unnamed slot opens the reset name 'undefined'
                // (`star/defaults/star_job.defaults:2967`).
                let name = name.unwrap_or_else(|| String::from("undefined"));
                let trimmed = name.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some(next) =
                    InlistBundle::resolve_inlist_path(self.case_dir, trimmed)
                else {
                    if missing_extra_is_silent(&self.namelist) {
                        self.slots.aborted = true;
                        return Ok(());
                    }
                    return Err(format!(
                        "missing extra_{}_inlist({}) = '{trimmed}' referenced \
                         from '{file}'",
                        self.prefix,
                        i + 1
                    ));
                };
                let mut next_chain = chain.to_vec();
                next_chain.push(format!(
                    "{file}:{trig} -> read_extra_{}_inlist({})",
                    self.prefix,
                    i + 1
                ));
                self.walk(&next, level + 1, &next_chain)?;
                if self.slots.aborted {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

/// Reads `entry_inlist` in `case_dir` once per namelist in `namelists` and
/// returns one load [`ControlWriteLog`] per namelist (scoped to `stage_id`)
/// holding an `InlistAssignment` event for every assignment, in read order.
/// With `defaults`, an unsubscripted assignment to an array control is
/// recorded under its first element's subscript ([`SectionWalk`]).
///
/// # Errors
/// Returns a message when the entry inlist or an extra inlist it names cannot
/// be found or parsed, where the engine's own loader fails too.
pub fn inlist_load_logs(
    case_dir: &Path,
    entry_inlist: &str,
    stage_id: &str,
    namelists: &[&str],
    mut defaults: Option<&mut MesaDefaults>,
) -> Result<Vec<(String, ControlWriteLog)>, String> {
    let entry = InlistBundle::resolve_inlist_path(case_dir, entry_inlist)
        .ok_or_else(|| {
            format!(
                "missing entry inlist '{entry_inlist}' in '{}'",
                case_dir.display()
            )
        })?;
    let mut out = Vec::with_capacity(namelists.len());
    for nl in namelists {
        let namelist = nl.to_ascii_lowercase();
        let mut walk = SectionWalk {
            case_dir,
            prefix: section_include_prefix(&namelist).to_owned(),
            namelist,
            slots: Slots::default(),
            log: ControlWriteLog::new(stage_id),
            defaults: defaults.as_deref_mut(),
            min_subscript: HashMap::new(),
        };
        walk.walk(&entry, 1, &[])?;
        out.push((walk.namelist, walk.log));
    }
    Ok(out)
}

/// `.defaults` files a namelist reader includes, in include order
/// (`star/private/ctrls_io.f90:761-762`,
/// `star/private/star_job_ctrls_io.f90:1129-1130`,
/// `eos/private/eos_ctrls_io.f90:361`, `kap/private/kap_ctrls_io.f90:223`,
/// `binary/private/binary_ctrls_io.f90:334`).
fn defaults_files(namelist: &str) -> &'static [&'static str] {
    match namelist {
        "controls" => &[
            "star/defaults/controls.defaults",
            "star/defaults/controls_dev.defaults",
        ],
        "star_job" => &[
            "star/defaults/star_job.defaults",
            "star/defaults/star_job_dev.defaults",
        ],
        "eos" => &["eos/defaults/eos.defaults"],
        "kap" => &["kap/defaults/kap.defaults"],
        "binary_controls" => &["binary/defaults/binary_controls.defaults"],
        "binary_job" => &["binary/defaults/binary_job.defaults"],
        "astero_search_controls" => &["astero/defaults/astero_search.defaults"],
        _ => &[],
    }
}

/// The upstream line where a namelist reader resets every control to its
/// `.defaults` value before reading the stage inlist.
#[must_use]
pub fn defaults_reset_ref(namelist: &str) -> &'static str {
    match namelist {
        "star_job" => "star/private/star_job_ctrls_io.f90:544",
        "eos" => "eos/private/eos_ctrls_io.f90:276",
        "kap" => "kap/private/kap_ctrls_io.f90:144",
        "binary_controls" => "binary/private/binary_ctrls_io.f90:334",
        "binary_job" => "binary/private/binary_job_ctrls_io.f90:193",
        // `&controls`, and the star reader for anything else.
        _ => "star/private/ctrls_io.f90:599-600",
    }
}

/// Finds a MESA root holding `star/defaults/controls.defaults`: the first
/// ancestor of `case_dir`, else [`spyres_utils::resolve_mesa_test_inputs_dir`]
/// (`MESA_DIR`, then the cached test inputs).
#[must_use]
pub fn find_mesa_defaults_root(case_dir: &Path) -> Option<PathBuf> {
    let has = |p: &Path| p.join("star/defaults/controls.defaults").is_file();
    case_dir
        .ancestors()
        .find(|p| has(p))
        .map(Path::to_path_buf)
        .or_else(|| {
            let root = spyres_utils::resolve_mesa_test_inputs_dir();
            has(&root).then_some(root)
        })
}

/// A `.defaults` value with the file and line it comes from.
#[derive(Clone, Debug)]
pub struct DefaultValue {
    /// Value the reader assigns.
    pub value: ProvenanceValue,
    /// MESA-root-relative `.defaults` path.
    pub file: String,
    /// 1-based line in `file`.
    pub line: usize,
}

/// Lazily parsed MESA `.defaults` files under one MESA root.
#[derive(Debug, Default)]
pub struct MesaDefaults {
    root: Option<PathBuf>,
    parsed: HashMap<String, Result<Vec<(String, ControlDefault)>, String>>,
}

impl MesaDefaults {
    /// Defaults read from `root` (`None` when no MESA root was found).
    #[must_use]
    pub fn new(root: Option<PathBuf>) -> Self {
        Self {
            root,
            parsed: HashMap::new(),
        }
    }

    fn entries(
        &mut self,
        namelist: &str,
    ) -> Result<&[(String, ControlDefault)], String> {
        let root = self.root.clone();
        let res = self.parsed.entry(namelist.to_owned()).or_insert_with(|| {
            let root = root.ok_or_else(|| {
                String::from(
                    "no MESA root with star/defaults found (set MESA_DIR or \
                     run `spyres data fetch --include-test-inputs`)",
                )
            })?;
            let mut out = Vec::new();
            for rel in defaults_files(namelist) {
                let path = root.join(rel);
                if !path.is_file() {
                    continue;
                }
                let parsed = parse_defaults_file(&path)
                    .map_err(|e| format!("{rel}: {e}"))?;
                out.extend(parsed.into_iter().map(|c| ((*rel).to_owned(), c)));
            }
            Ok(out)
        });
        res.as_deref().map_err(Clone::clone)
    }

    /// Whether the `.defaults` files declare `namelist::key` as an array;
    /// `false` when it is undeclared or no MESA root was found.
    pub fn is_array(&mut self, namelist: &str, key: &str) -> bool {
        self.entries(namelist).is_ok_and(|entries| {
            entries
                .iter()
                .rev()
                .find(|(_, c)| c.name.eq_ignore_ascii_case(key))
                .is_some_and(|(_, c)| c.is_array)
        })
    }

    /// The `.defaults` value of `namelist::key(subscript)`; the last
    /// declaration wins, as the included files assign in order.
    ///
    /// # Errors
    /// Returns a message when no MESA root was found, a `.defaults` file does
    /// not parse, or the key has no `.defaults` declaration.
    pub fn lookup(
        &mut self,
        namelist: &str,
        key: &str,
        subscript: Option<&str>,
    ) -> Result<DefaultValue, String> {
        let entries = self.entries(namelist)?;
        let (file, ctrl) = entries
            .iter()
            .rev()
            .find(|(_, c)| c.name.eq_ignore_ascii_case(key))
            .ok_or_else(|| {
                format!("no .defaults declaration for {namelist}.{key}")
            })?;
        let want = match subscript {
            Some(s) => Some(s.trim().to_owned()),
            None if ctrl.is_array => {
                Some(default_mesa_lower_bound(namelist, key, 0).to_string())
            }
            None => None,
        };
        let value = want
            .and_then(|w| {
                ctrl.element_overrides
                    .iter()
                    .rev()
                    .find(|(s, _)| s.trim() == w)
                    .map(|(_, v)| v)
            })
            .unwrap_or(&ctrl.default_value);
        Ok(DefaultValue {
            value: ProvenanceValue::from(value),
            file: file.clone(),
            line: ctrl.line_number,
        })
    }
}

#[cfg(test)]
#[path = "inlist_provenance_tests.rs"]
mod tests;
