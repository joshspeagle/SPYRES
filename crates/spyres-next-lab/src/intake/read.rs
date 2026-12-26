// SPDX-License-Identifier: GPL-3.0-or-later
//! Reading a MESA `26.4.1` case for the intake (`#2225`): the namelists of
//! the header inlist and the extra inlists it names, checked against the
//! Fortran type of every member, and MESA's defaults, so that every
//! control has an effective value and a source.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use spyres_next_engine::error::ConfigError;
use spyres_schema::{ControlDefault, ControlValue, NamelistBlock};

use super::initial;

/// The namelist groups the intake reads. `&pgstar` (plotting) is not read.
pub const GROUPS: [&str; 4] = ["star_job", "controls", "kap", "eos"];

/// Groups whose reader takes a file without the namelist as setting
/// nothing: MESA warns and keeps the values read so far, the defaults at
/// the top level (`eos/private/eos_ctrls_io.f90:318-323`,
/// `kap/private/kap_ctrls_io.f90:181-186`). For `&star_job` and
/// `&controls` the same file is an error (`star/private/ctrls_io.f90:677-690`,
/// `star/private/star_job_ctrls_io.f90:575-590`).
pub const MAY_BE_ABSENT: [&str; 2] = ["kap", "eos"];

/// MESA's `max_extra_inlists` (`star/private/ctrls_io.f90:30`).
const MAX_EXTRA: usize = 5;

/// MESA's nesting cap on extra inlists (`ctrls_io.f90:665`).
const MAX_LEVEL: usize = 10;

/// The Fortran type of a namelist member.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FType {
    /// `integer`.
    Integer,
    /// `real(dp)`.
    Real,
    /// `logical`.
    Logical,
    /// `character`.
    Character,
}

/// Type and array rank of every member of the four groups, generated from
/// the migration map's control rows (MESA `26.4.1`) by
/// `scripts/lab/build_control_types.py`.
const TYPES: &str = include_str!("../../data/mesa_26_4_1_control_types.txt");

/// `(group, member) -> (type, rank)`.
#[must_use]
pub fn member_types() -> HashMap<(String, String), (FType, usize)> {
    let mut out = HashMap::new();
    let mut group = String::new();
    for line in TYPES.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(g) =
            line.strip_prefix('[').and_then(|l| l.strip_suffix(']'))
        {
            g.clone_into(&mut group);
            continue;
        }
        let mut it = line.split_whitespace();
        let (Some(name), Some(t), Some(rank)) =
            (it.next(), it.next(), it.next())
        else {
            continue;
        };
        let t = match t {
            "integer" => FType::Integer,
            "real" => FType::Real,
            "logical" => FType::Logical,
            _ => FType::Character,
        };
        out.insert(
            (group.clone(), name.to_owned()),
            (t, rank.parse().unwrap_or(0)),
        );
    }
    out
}

/// One assignment as the case's inlists give it.
#[derive(Debug, Clone, PartialEq)]
pub struct Entry {
    /// Namelist group.
    pub group: &'static str,
    /// Member, lower case.
    pub name: String,
    /// 1-based element of an array (`None`: a scalar, or element 1).
    pub subscript: Option<usize>,
    /// The value.
    pub value: ControlValue,
    /// The inlist and line it comes from.
    pub file: PathBuf,
    /// 1-based line.
    pub line: usize,
}

fn err(what: String) -> ConfigError {
    ConfigError::InvalidSetting {
        name: "case_inlists",
        value: what,
    }
}

/// Whether `v` is a valid value for a member of type `t` (an integer is a
/// valid real, as in Fortran's namelist read).
fn type_ok(t: FType, v: &ControlValue) -> bool {
    matches!(
        (t, v),
        (FType::Integer, ControlValue::Integer(_))
            | (
                FType::Real,
                ControlValue::Integer(_) | ControlValue::Float(_)
            )
            | (FType::Logical, ControlValue::Logical(_))
            | (FType::Character, ControlValue::String(_))
    )
}

/// The assignments of `group` in the header inlist and its extra inlists,
/// in MESA's reading order (`star/private/ctrls_io.f90:653-711` and the
/// matching readers of the other groups): a file's assignments, then for
/// `i = 1..5` the file named by `extra_<group>_inlist_name(i)` when
/// `read_extra_<group>_inlist(i)` is true. The flags and names are held
/// between files and cleared after use, as MESA's module variables are,
/// and file names are relative to the header's directory (MESA's work
/// directory).
///
/// # Errors
///
/// An unreadable file, a file without the group's namelist (for a group
/// not in [`MAY_BE_ABSENT`]; for those the file is pushed to `absent` and
/// sets nothing), a member the group does not have, a value of the wrong type, a subscript on a scalar
/// or outside an array, or more than ten levels of nesting.
#[allow(clippy::implicit_hasher)]
pub fn read_group(
    header: &Path,
    group: &'static str,
    types: &HashMap<(String, String), (FType, usize)>,
    absent: &mut Vec<PathBuf>,
) -> Result<Vec<Entry>, ConfigError> {
    let dir = header.parent().unwrap_or_else(|| Path::new(".")).to_owned();
    let mut flags = [false; MAX_EXTRA];
    let mut names: [Option<String>; MAX_EXTRA] = Default::default();
    let mut out = Vec::new();
    read_file(
        &dir,
        header,
        group,
        0,
        types,
        &mut Reading {
            flags: &mut flags,
            names: &mut names,
            out: &mut out,
            absent,
        },
    )?;
    Ok(out)
}

/// The first `&group` namelist of `path`, as gfortran's
/// `read(unit, nml=group)` reads it; `None` when the file has none and
/// the group may be absent ([`MAY_BE_ABSENT`]).
fn group_block(
    path: &Path,
    group: &str,
) -> Result<Option<NamelistBlock>, ConfigError> {
    let blocks: Vec<NamelistBlock> =
        spyres_schema::parse_namelist_file(path)
            .map_err(|e| err(format!("{}: {e}", path.display())))?;
    match blocks
        .into_iter()
        .find(|b| b.name.eq_ignore_ascii_case(group))
    {
        Some(b) => Ok(Some(b)),
        None if MAY_BE_ABSENT.contains(&group) => Ok(None),
        None => Err(err(format!("{}: no &{group} namelist", path.display()))),
    }
}

/// The state [`read_file`] carries between files: MESA's module variables
/// for the extra inlists, and what has been read.
struct Reading<'a> {
    flags: &'a mut [bool; MAX_EXTRA],
    names: &'a mut [Option<String>; MAX_EXTRA],
    out: &'a mut Vec<Entry>,
    absent: &'a mut Vec<PathBuf>,
}

fn read_file(
    dir: &Path,
    path: &Path,
    group: &'static str,
    level: usize,
    types: &HashMap<(String, String), (FType, usize)>,
    st: &mut Reading<'_>,
) -> Result<(), ConfigError> {
    if level >= MAX_LEVEL {
        return Err(err(format!(
            "&{group}: more than {MAX_LEVEL} levels of extra inlists"
        )));
    }
    let Some(block) = group_block(path, group)? else {
        // MESA returns before its extra-inlist loop, so the flags of the
        // file that named this one stay as they are.
        st.absent.push(path.to_owned());
        return Ok(());
    };
    let flag_key = format!("read_extra_{group}_inlist");
    let name_key = format!("extra_{group}_inlist_name");
    if let Some((n, _, line)) = block.null_assignments.first() {
        return Err(err(format!(
            "{}:{line}: &{group} {n}: null value",
            path.display()
        )));
    }
    for a in block.assignments {
        let name = a.name.to_ascii_lowercase();
        let at = || {
            format!("{}:{} &{group} {}", path.display(), a.line_number, a.name)
        };
        let &(t, rank) = types
            .get(&(group.to_owned(), name.clone()))
            .ok_or_else(|| {
                err(format!("{}: not a member of &{group}", at()))
            })?;
        let subscript = match (&a.subscript, rank) {
            (None, _) => None,
            // The parser gives a list, a repeat count or a section as one
            // subscripted assignment per element; on a scalar that is a
            // subscript or more than one value, both errors in MESA.
            (Some(s), 0) => {
                return Err(err(format!(
                    "{}({s}): not an array (a subscript, or more than one value, on a scalar)",
                    at()
                )));
            }
            (Some(s), 1) => {
                Some(s.trim().parse::<usize>().map_err(|_| {
                    err(format!("{}({s}): bad subscript", at()))
                })?)
            }
            (Some(s), _) => {
                return Err(err(format!(
                    "{}({s}): arrays of rank 2 or more are not supported",
                    at()
                )));
            }
        };
        if subscript == Some(0) {
            return Err(err(format!("{}(0): subscript below 1", at())));
        }
        if !type_ok(t, &a.value) {
            return Err(err(format!(
                "{} = {:?}: wrong type, the control is {t:?}",
                at(),
                a.value
            )));
        }
        let slot = subscript.unwrap_or(1);
        if name == flag_key || name == name_key {
            if slot > MAX_EXTRA {
                return Err(err(format!("{}: index above {MAX_EXTRA}", at())));
            }
            match &a.value {
                ControlValue::Logical(b) if name == flag_key => {
                    st.flags[slot - 1] = *b;
                }
                ControlValue::String(s) => {
                    st.names[slot - 1] = Some(s.clone());
                }
                _ => {}
            }
        }
        st.out.push(Entry {
            group,
            name,
            subscript,
            value: a.value,
            file: path.to_owned(),
            line: a.line_number,
        });
    }
    for i in 0..MAX_EXTRA {
        let on = std::mem::replace(&mut st.flags[i], false);
        let name = st.names[i].take();
        if on {
            let name = name.ok_or_else(|| {
                err(format!(
                    "{}: {flag_key}({}) without {name_key}",
                    path.display(),
                    i + 1
                ))
            })?;
            let next = dir.join(name.trim());
            read_file(dir, &next, group, level + 1, types, st)?;
        }
    }
    Ok(())
}

/// MESA's defaults files for each group, relative to the test-inputs
/// directory (or a MESA directory): the `_dev` files are included by the
/// readers as well (`star_job_ctrls_io.f90:1129-1130`).
const DEFAULT_FILES: [(&str, &[&str]); 4] = [
    (
        "star_job",
        &[
            "star/defaults/star_job.defaults",
            "star/defaults/star_job_dev.defaults",
        ],
    ),
    (
        "controls",
        &[
            "star/defaults/controls.defaults",
            "star/defaults/controls_dev.defaults",
        ],
    ),
    ("kap", &["kap/defaults/kap.defaults"]),
    ("eos", &["eos/defaults/eos.defaults"]),
];

/// MESA's defaults of the four groups.
#[derive(Debug, Clone)]
pub struct Defaults {
    by_name: HashMap<(String, String), ControlDefault>,
    /// How the defaults lines cover each member ([`initial::Cover`]).
    covers: HashMap<(String, String), initial::Cover>,
}

impl Defaults {
    /// Reads the defaults files under `mesa_dir` (a MESA directory or the
    /// test-inputs bundle).
    ///
    /// # Errors
    ///
    /// A missing or unreadable defaults file.
    pub fn load(mesa_dir: &Path) -> Result<Self, ConfigError> {
        let mut by_name = HashMap::new();
        let mut covers: HashMap<(String, String), initial::Cover> =
            HashMap::new();
        for (group, files) in DEFAULT_FILES {
            for f in files {
                let path = mesa_dir.join(f);
                let text = std::fs::read_to_string(&path)
                    .map_err(|e| err(format!("{}: {e}", path.display())))?;
                for (name, c) in initial::covers(&text) {
                    let e =
                        covers.entry(((*group).to_owned(), name)).or_default();
                    e.whole |= c.whole;
                    e.open_from = match (e.open_from, c.open_from) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    e.listed.extend(c.listed);
                }
                for d in spyres_schema::parse_defaults_file(&path)
                    .map_err(|e| err(format!("{}: {e}", path.display())))?
                {
                    by_name
                        .entry((group.to_owned(), d.name.to_ascii_lowercase()))
                        .or_insert(d);
                }
            }
        }
        // An array whose defaults lines leave elements unnamed needs
        // MESA's starting value (or every element listed): anything else
        // would be a guess.
        let mut unknown: Vec<String> = covers
            .iter()
            .filter(|((g, n), c)| {
                !c.all()
                    && initial::start(g, n).is_none()
                    && !initial::LISTED.iter().any(|(lg, ln, len, _)| {
                        lg == g && ln == n && c.first(*len)
                    })
            })
            .map(|((g, n), _)| format!("&{g} {n}"))
            .collect();
        unknown.sort();
        if !unknown.is_empty() {
            return Err(err(format!(
                "MESA's defaults name only some elements of {}, and the \
                 intake has no starting value for the rest \
                 (intake::initial::START)",
                unknown.join(", ")
            )));
        }
        Ok(Self { by_name, covers })
    }

    /// The default of element `k` (1-based; 1 for a scalar), if MESA's
    /// defaults set the member.
    #[must_use]
    pub fn value(
        &self,
        group: &str,
        name: &str,
        k: usize,
    ) -> Option<ControlValue> {
        let key = (group.to_owned(), name.to_owned());
        let init = initial::start(group, name);
        let Some(d) = self.by_name.get(&key) else {
            // Set by MESA's reader, named by no defaults line.
            return init.map(|i| i.value(None));
        };
        // An element no defaults line names keeps MESA's starting value
        // (`set_default_controls`, `ctrls_io.f90:714-764`).
        let covered = self.covers.get(&key).is_none_or(initial::Cover::all);
        let mut v = match init {
            Some(i) if !covered => i.value(Some(d.control_type)),
            _ => d.default_value.clone(),
        };
        for (sub, x) in &d.element_overrides {
            let sub = sub.trim();
            let hit = sub == ":"
                || sub.parse::<usize>().is_ok_and(|i| i == k)
                || sub.split_once(':').is_some_and(|(a, b)| {
                    let lo = a.trim().parse().unwrap_or(1);
                    let hi = b.trim().parse().unwrap_or(usize::MAX);
                    (lo..=hi).contains(&k)
                });
            if hit {
                v = x.clone();
            }
        }
        Some(v)
    }
}

/// Whether two values are equal as Fortran would read them (an integer
/// equals the same real; strings compare without trailing blanks).
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::float_cmp)]
pub fn same(a: &ControlValue, b: &ControlValue) -> bool {
    match (a, b) {
        (ControlValue::Integer(x), ControlValue::Float(y))
        | (ControlValue::Float(y), ControlValue::Integer(x)) => *x as f64 == *y,
        (ControlValue::String(x), ControlValue::String(y)) => {
            x.trim_end() == y.trim_end()
        }
        _ => a == b,
    }
}

/// The value of every member a case sets, after MESA's reading order
/// (the last assignment wins), with where it was set.
#[derive(Debug, Clone, Default)]
pub struct Effective {
    /// `(group, name) -> element (1 for a scalar) -> entry`.
    pub set: HashMap<(String, String), BTreeMap<usize, Entry>>,
}

impl Effective {
    /// Collects the entries in reading order.
    #[must_use]
    pub fn new(entries: &[Entry]) -> Self {
        let mut set: HashMap<(String, String), BTreeMap<usize, Entry>> =
            HashMap::new();
        for e in entries {
            set.entry((e.group.to_owned(), e.name.clone()))
                .or_default()
                .insert(e.subscript.unwrap_or(1), e.clone());
        }
        Self { set }
    }
}

/// The source of a value in the run record.
#[must_use]
pub fn source(e: &Entry) -> String {
    let file = e.file.file_name().map_or_else(
        || e.file.display().to_string(),
        |f| f.to_string_lossy().into_owned(),
    );
    format!("{file}:{}", e.line)
}
