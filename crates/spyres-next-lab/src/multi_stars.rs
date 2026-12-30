// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal `&multi_stars_job` driver matching MESA `26.4.1`'s
//! `star/job/multi_stars_extras.inc` (`do_run_multi_stars`):
//! parses `num_stars`, `inlist_names(1..)`, `stopping_age`,
//! `stop_when_1st_finishes`, `restart_flag`, and `restart_names(1..)`,
//! tracks per-star progress, selects the youngest active star, and stops
//! cleanly at `stopping_age` (`forced_stop`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_schema::ControlValue;

const EXTRA_GROUPS: [&str; 5] =
    ["star_job", "eos", "kap", "controls", "pgstar"];
const MAX_EXTRA_INLISTS: usize = 5;
const MAX_EXTRA_DEPTH: usize = 10;

/// Parsed `&multi_stars_job` namelist (`star/job/multi_stars_extras.inc`).
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStarsJob {
    /// `num_stars` (`>= 1`).
    pub num_stars: usize,
    /// Ordered inlist headers `inlist_names(1..=num_stars)`.
    pub inlist_names: Vec<String>,
    /// `stopping_age` (`yr`; default `1e99`).
    pub stopping_age: f64,
    /// `stop_when_1st_finishes` (default `.true.`).
    pub stop_when_1st_finishes: bool,
    /// `restart_flag` (default `.false.`).
    pub restart_flag: bool,
    /// Optional restart photo names `restart_names(1..=num_stars)`.
    pub restart_names: Vec<String>,
}

impl Default for MultiStarsJob {
    fn default() -> Self {
        Self {
            num_stars: 0,
            inlist_names: Vec::new(),
            stopping_age: 1.0e99,
            stop_when_1st_finishes: true,
            restart_flag: false,
            restart_names: Vec::new(),
        }
    }
}

fn unquote(s: &str) -> String {
    s.trim().trim_matches('\'').trim_matches('"').to_owned()
}

fn subscript_index(name: &str) -> Option<usize> {
    let (_, rest) = name.split_once('(')?;
    rest.trim().strip_suffix(')')?.trim().parse::<usize>().ok()
}

fn assignment_subscript(
    a: &spyres_schema::NamelistAssignment,
) -> Option<usize> {
    if let Some(s) = a.subscript.as_deref() {
        return s.trim().parse::<usize>().ok();
    }
    subscript_index(&a.name.to_ascii_lowercase())
}

/// An extra inlist entry declared by a parent header that is overwritten (and
/// therefore never read) because an earlier nested extra inlist reuses the
/// same shared slot (`read_extra_<group>_inlist(k)` /
/// `extra_<group>_inlist_name(k)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OverwrittenExtraInlist {
    /// Namelist group (`star_job`, `eos`, `kap`, `controls`, or `pgstar`).
    pub group: String,
    /// Parent inlist that requested `skipped_file`.
    pub parent_file: PathBuf,
    /// 1-based extra-inlist slot that was overwritten.
    pub slot: usize,
    /// File that the parent requested but that is skipped.
    pub skipped_file: PathBuf,
    /// Nested inlist that overwrote the shared slot.
    pub overwritten_by_file: PathBuf,
    /// Replacement file written to that slot (if any).
    pub replacement_file: Option<PathBuf>,
}

struct PendingExtraSlot {
    slot: usize,
    parent_file: PathBuf,
    skipped_file: PathBuf,
    overwritten_by_file: Option<PathBuf>,
    replacement_file: Option<PathBuf>,
}

struct ExtraScanState {
    flags: [bool; MAX_EXTRA_INLISTS],
    names: [Option<String>; MAX_EXTRA_INLISTS],
    pending: Vec<PendingExtraSlot>,
}

fn scan_group_overwrites(
    dir: &Path,
    path: &Path,
    group: &'static str,
    level: usize,
    st: &mut ExtraScanState,
    out: &mut Vec<OverwrittenExtraInlist>,
) -> Result<(), String> {
    if level >= MAX_EXTRA_DEPTH {
        return Err(format!(
            "&{group}: more than {MAX_EXTRA_DEPTH} levels of extra inlists"
        ));
    }
    let blocks = spyres_schema::parse_namelist_file(path)
        .map_err(|e| format!("parse {}: {e}", path.display()))?;
    let Some(block) = blocks
        .into_iter()
        .find(|b| b.name.eq_ignore_ascii_case(group))
    else {
        return Ok(());
    };
    let flag_key = format!("read_extra_{group}_inlist");
    let name_key = format!("extra_{group}_inlist_name");
    let mut local_flags = [false; MAX_EXTRA_INLISTS];
    let mut local_names: [Option<String>; MAX_EXTRA_INLISTS] =
        Default::default();
    for a in &block.assignments {
        let name_lc = a.name.to_ascii_lowercase();
        let base = name_lc.split_once('(').map_or(name_lc.as_str(), |(n, _)| n);
        if base != flag_key && base != name_key {
            continue;
        }
        let slot = assignment_subscript(a).unwrap_or(1);
        if !(1..=MAX_EXTRA_INLISTS).contains(&slot) {
            continue;
        }
        let idx = slot - 1;
        match &a.value {
            ControlValue::Logical(b) if base == flag_key => {
                st.flags[idx] = *b;
                local_flags[idx] = *b;
                for p in st.pending.iter_mut().rev() {
                    if p.slot == idx && p.parent_file != path {
                        if p.overwritten_by_file.is_none() {
                            p.overwritten_by_file = Some(path.to_owned());
                        }
                        break;
                    }
                }
            }
            ControlValue::String(s) if base == name_key => {
                let clean = unquote(s);
                let resolved = dir.join(clean.trim());
                st.names[idx] = Some(clean.clone());
                local_names[idx] = Some(clean);
                for p in st.pending.iter_mut().rev() {
                    if p.slot == idx && p.parent_file != path {
                        if p.overwritten_by_file.is_none() {
                            p.overwritten_by_file = Some(path.to_owned());
                            p.replacement_file = Some(resolved);
                        } else if p.overwritten_by_file.as_deref() == Some(path)
                        {
                            p.replacement_file = Some(resolved);
                        }
                        break;
                    }
                }
            }
            _ => {}
        }
    }
    for i in 0..MAX_EXTRA_INLISTS {
        let on = std::mem::replace(&mut st.flags[i], false);
        let name = st.names[i].take();
        if !on {
            continue;
        }
        let Some(name) = name else {
            continue;
        };
        let next = dir.join(name.trim());
        let saved_len = st.pending.len();
        for k in (i + 1)..MAX_EXTRA_INLISTS {
            if local_flags[k] {
                if let Some(ref later) = local_names[k] {
                    st.pending.push(PendingExtraSlot {
                        slot: k,
                        parent_file: path.to_owned(),
                        skipped_file: dir.join(later.trim()),
                        overwritten_by_file: None,
                        replacement_file: None,
                    });
                }
            }
        }
        scan_group_overwrites(dir, &next, group, level + 1, st, out)?;
        for p in st.pending.drain(saved_len..) {
            if let Some(by) = p.overwritten_by_file {
                out.push(OverwrittenExtraInlist {
                    group: group.to_owned(),
                    parent_file: p.parent_file,
                    slot: p.slot + 1,
                    skipped_file: p.skipped_file,
                    overwritten_by_file: by,
                    replacement_file: p.replacement_file,
                });
            }
        }
    }
    Ok(())
}

/// Detects extra inlists skipped by MESA `26.4.1`'s shared extra-inlist
/// module variables when a nested extra inlist overwrites a parent's slot.
///
/// # Errors
/// Returns an error if any referenced inlist cannot be parsed or nesting
/// exceeds the depth limit.
pub fn detect_overwritten_extra_inlists(
    header: &Path,
) -> Result<Vec<OverwrittenExtraInlist>, String> {
    let dir = header.parent().unwrap_or_else(|| Path::new("."));
    let mut out = Vec::new();
    for group in EXTRA_GROUPS {
        let mut st = ExtraScanState {
            flags: [false; MAX_EXTRA_INLISTS],
            names: Default::default(),
            pending: Vec::new(),
        };
        scan_group_overwrites(dir, header, group, 0, &mut st, &mut out)?;
    }
    Ok(out)
}

fn display_name(p: &Path) -> String {
    p.file_name()
        .and_then(|n| n.to_str())
        .map_or_else(|| p.display().to_string(), str::to_owned)
}

/// Formats loud warning lines naming every extra inlist skipped because a
/// nested header overwrote its shared slot (matching MESA `26.4.1`, `#705`).
#[must_use]
pub fn format_overwritten_extra_inlist_lines(
    star_index: usize,
    header: &Path,
    skipped: &[OverwrittenExtraInlist],
) -> Vec<String> {
    skipped
        .iter()
        .map(|s| {
            let rep = s.replacement_file.as_deref().map_or_else(
                || "cleared".to_owned(),
                |p| format!("'{}'", display_name(p)),
            );
            format!(
                "WARNING [MESA #705]: star {star_index} ({}) SKIPS '{}' in \
                 &{} slot({}) because nested '{}' overwrote it with {rep}. \
                 MESA 26.4.1 skips this file too, and this run skips it too.",
                display_name(header),
                display_name(&s.skipped_file),
                s.group,
                s.slot,
                display_name(&s.overwritten_by_file),
            )
        })
        .collect()
}

/// Parsed CLI arguments for `multi_stars_run`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiStarsCliArgs {
    /// Directory containing `inlist_multi_stars_job` and star inlists.
    pub work_dir: PathBuf,
    /// Output directory (receives `multi_stars.log` and `star_<k>/`).
    pub out_dir: PathBuf,
    /// Step mode forwarded to `star_run` (`own-dt`, etc.).
    pub mode: String,
    /// Hard step ceiling per star.
    pub max_steps: u64,
}

/// Parses `multi_stars_run <case dir> <out dir> <mode> <max steps>`.
///
/// # Errors
/// Returns an error if the argument count or `max_steps` is invalid.
pub fn parse_cli_args(args: &[String]) -> Result<MultiStarsCliArgs, String> {
    if args.len() != 4 {
        return Err(
            "usage: multi_stars_run <case dir> <out dir> <mode> <max steps>"
                .to_owned(),
        );
    }
    let max_steps: u64 = args[3]
        .parse()
        .map_err(|e| format!("invalid max_steps '{}': {e}", args[3]))?;
    Ok(MultiStarsCliArgs {
        work_dir: PathBuf::from(&args[0]),
        out_dir: PathBuf::from(&args[1]),
        mode: args[2].clone(),
        max_steps,
    })
}

/// Thin CLI entrypoint for `&multi_stars_job` cases.
///
/// Detects and loudly logs (to both `stderr` and `<out>/multi_stars.log`, plus
/// each star's `run.txt` preamble) any extra inlist overwritten by a nested
/// header (MESA `26.4.1` `#705`), then evolves each uncoupled star to
/// `stopping_age` (`forced_stop`).
///
/// # Errors
/// Returns an error on invalid CLI args, unreadable or invalid inlists, I/O
/// failure, or a failing star run.
pub fn run_cli(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    run_cli_with(args, None)
}

/// CLI entrypoint for `&multi_stars_job` cases with optional case hooks.
///
/// # Errors
/// Returns an error on invalid CLI args, unreadable or invalid inlists, I/O
/// failure, hook setup failure, or a failing star run.
pub fn run_cli_with(
    args: &[String],
    hooks_for: Option<&crate::star_run::HooksFor>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cli = parse_cli_args(args)?;
    let job_path = cli.work_dir.join("inlist_multi_stars_job");
    let job = parse_multi_stars_job(&job_path)?;
    let stars = prepare_multi_stars(&cli.work_dir, &cli.out_dir, &job)?;
    let mut log = String::new();
    let _ = writeln!(
        log,
        "multi_stars_job: num_stars={} stopping_age={:.6e} yr \
         stop_when_1st_finishes={}",
        job.num_stars, job.stopping_age, job.stop_when_1st_finishes
    );
    let _ = writeln!(
        log,
        "note: uncoupled stars are evolved sequentially to stopping_age \
         (each stops as forced_stop)"
    );
    let mut notices_by_star: Vec<Vec<String>> = Vec::with_capacity(stars.len());
    for star in &stars {
        let skipped = detect_overwritten_extra_inlists(&star.inlist)?;
        let lines = format_overwritten_extra_inlist_lines(
            star.index,
            &star.inlist,
            &skipped,
        );
        for line in &lines {
            eprintln!("{line}");
            let _ = writeln!(log, "{line}");
        }
        notices_by_star.push(lines);
    }
    let log_path = cli.out_dir.join("multi_stars.log");
    fs::write(&log_path, &log)?;
    let mut summaries = Vec::with_capacity(stars.len());
    for (star, notices) in stars.iter().zip(notices_by_star.into_iter()) {
        let ov = crate::star_run::MultiStarOverride {
            inlist: star.inlist.clone(),
            out_dir: star.out_dir.clone(),
            mode: cli.mode.clone(),
            max_steps: cli.max_steps,
            stopping_age_yr: job.stopping_age,
            notices,
        };
        let outcome = crate::star_run::run_with_multi_star(&ov, hooks_for)?;
        let summary = MultiStarSummary {
            index: star.index,
            end_age_yr: outcome.end_age_yr,
            steps: outcome.steps,
            stop: outcome.stop,
            out_dir: star.out_dir.clone(),
        };
        let line = format!(
            "multi_star {} end_age_yr={:.12e} steps={} stop={} out={}",
            summary.index,
            summary.end_age_yr,
            summary.steps,
            summary.stop,
            summary.out_dir.display()
        );
        println!("{line}");
        let _ = writeln!(log, "{line}");
        fs::write(&log_path, &log)?;
        let stopped_early = summary.stop != "forced_stop";
        summaries.push(summary);
        if stopped_early && job.stop_when_1st_finishes {
            break;
        }
    }
    Ok(())
}

/// Parses `inlist_multi_stars_job` from `path`.
///
/// # Errors
/// Returns an error if the file cannot be parsed or `num_stars` /
/// `inlist_names` are missing or invalid.
pub fn parse_multi_stars_job(path: &Path) -> Result<MultiStarsJob, String> {
    let blocks = spyres_schema::parse_namelist_file(path)
        .map_err(|e| format!("parse {}: {e}", path.display()))?;
    let mut job = MultiStarsJob::default();
    let mut names: Vec<(usize, String)> = Vec::new();
    let mut restarts: Vec<(usize, String)> = Vec::new();
    for b in blocks {
        if !b.name.eq_ignore_ascii_case("multi_stars_job") {
            continue;
        }
        for a in b.assignments {
            let name_lc = a.name.to_ascii_lowercase();
            let base =
                name_lc.split_once('(').map_or(name_lc.as_str(), |(n, _)| n);
            match base {
                "num_stars" => {
                    if let ControlValue::Integer(n) = a.value {
                        job.num_stars = usize::try_from(n).map_err(|_| {
                            format!("num_stars must be >= 1, got {n}")
                        })?;
                    }
                }
                "inlist_names" => {
                    if let (Some(idx), ControlValue::String(s)) =
                        (assignment_subscript(&a), a.value)
                    {
                        names.push((idx, unquote(&s)));
                    }
                }
                "restart_names" => {
                    if let (Some(idx), ControlValue::String(s)) =
                        (assignment_subscript(&a), a.value)
                    {
                        restarts.push((idx, unquote(&s)));
                    }
                }
                "stopping_age" => match a.value {
                    ControlValue::Float(x) => job.stopping_age = x,
                    #[allow(clippy::cast_precision_loss)]
                    ControlValue::Integer(i) => job.stopping_age = i as f64,
                    _ => {}
                },
                "stop_when_1st_finishes" => {
                    if let ControlValue::Logical(flag) = a.value {
                        job.stop_when_1st_finishes = flag;
                    }
                }
                "restart_flag" => {
                    if let ControlValue::Logical(flag) = a.value {
                        job.restart_flag = flag;
                    }
                }
                _ => {}
            }
        }
    }
    if job.num_stars == 0 {
        return Err("multi_stars_job: need num_stars >= 1".to_owned());
    }
    if !job.stopping_age.is_finite() || job.stopping_age <= 0.0 {
        return Err(format!(
            "multi_stars_job: invalid stopping_age = {}",
            job.stopping_age
        ));
    }
    for i in 1..=job.num_stars {
        let Some((_, hdr)) = names.iter().find(|(idx, _)| *idx == i) else {
            return Err(format!("multi_stars_job: missing inlist_names({i})"));
        };
        job.inlist_names.push(hdr.clone());
        let r = restarts
            .iter()
            .find(|(idx, _)| *idx == i)
            .map_or_else(String::new, |(_, s)| s.clone());
        job.restart_names.push(r);
    }
    Ok(job)
}

/// Runtime tracking entry for one star in [`MultiStarsJob`].
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStarEntry {
    /// 1-based star index.
    pub index: usize,
    /// Inlist header path.
    pub inlist: PathBuf,
    /// Output directory (`<out>/star_<index>`).
    pub out_dir: PathBuf,
    /// Current stellar age (`yr`).
    pub age_yr: f64,
    /// Accepted model count.
    pub model_number: u64,
    /// Whether this star has terminated.
    pub done: bool,
}

/// MESA's `select_youngest_star` (`multi_stars_extras.inc`): returns the
/// index of the non-done star with the smallest `age_yr`, or `None` when all
/// stars are done.
#[must_use]
pub fn select_youngest_star(stars: &[MultiStarEntry]) -> Option<usize> {
    let mut best: Option<(usize, f64)> = None;
    for (i, s) in stars.iter().enumerate() {
        if s.done {
            continue;
        }
        if best.is_none_or(|(_, age)| s.age_yr < age) {
            best = Some((i, s.age_yr));
        }
    }
    best.map(|(i, _)| i)
}

/// Whether `stars[idx]` has reached `job.stopping_age`
/// (`multi_stars_extras.inc`).
#[must_use]
pub fn reached_stopping_age(
    stars: &[MultiStarEntry],
    idx: usize,
    job: &MultiStarsJob,
) -> bool {
    stars[idx].age_yr >= job.stopping_age
}

/// Summary returned for each star after a multi-star run finishes.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStarSummary {
    /// 1-based star index.
    pub index: usize,
    /// Final age (`yr`).
    pub end_age_yr: f64,
    /// Final model count.
    pub steps: u64,
    /// Termination code (`forced_stop` when stopped at `stopping_age`).
    pub stop: String,
    /// Per-star output directory.
    pub out_dir: PathBuf,
}

/// Builds per-star `MultiStarEntry` handles for `job` under `work_dir` and
/// `out_dir`, creating output subdirectories.
///
/// # Errors
/// Returns an error if an output subdirectory cannot be created or an inlist
/// header is missing.
pub fn prepare_multi_stars(
    work_dir: &Path,
    out_dir: &Path,
    job: &MultiStarsJob,
) -> Result<Vec<MultiStarEntry>, String> {
    let mut stars = Vec::with_capacity(job.num_stars);
    for (pos, rel) in job.inlist_names.iter().enumerate() {
        let index = pos + 1;
        let inlist = work_dir.join(rel);
        if !inlist.is_file() {
            return Err(format!(
                "multi_stars_job: star {index} inlist missing: {}",
                inlist.display()
            ));
        }
        let star_out = out_dir.join(format!("star_{index}"));
        fs::create_dir_all(&star_out)
            .map_err(|e| format!("mkdir {}: {e}", star_out.display()))?;
        stars.push(MultiStarEntry {
            index,
            inlist,
            out_dir: star_out,
            age_yr: 0.0,
            model_number: 0,
            done: false,
        });
    }
    Ok(stars)
}

/// Runs `job` using a caller-supplied per-star single-step callback (so unit
/// tests and `star_run` share the exact `multi_stars_extras.inc` scheduling
/// loop). Returns per-star summaries with `forced_stop` when stopped by
/// `stopping_age`.
///
/// # Errors
/// Propagates any error from the stepper callback.
pub fn drive_multi_stars<F>(
    stars: &mut [MultiStarEntry],
    job: &MultiStarsJob,
    mut step_one: F,
) -> Result<Vec<MultiStarSummary>, String>
where
    F: FnMut(&mut MultiStarEntry) -> Result<bool, String>,
{
    let mut stop_reason = "all_done";
    loop {
        let Some(idx) = select_youngest_star(stars) else {
            break;
        };
        if reached_stopping_age(stars, idx, job) {
            stop_reason = "forced_stop";
            break;
        }
        let keep_going = step_one(&mut stars[idx])?;
        if !keep_going {
            stars[idx].done = true;
            if job.stop_when_1st_finishes {
                stop_reason = "forced_stop";
                break;
            }
        }
    }
    Ok(stars
        .iter()
        .map(|s| MultiStarSummary {
            index: s.index,
            end_age_yr: s.age_yr,
            steps: s.model_number,
            stop: stop_reason.to_owned(),
            out_dir: s.out_dir.clone(),
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_multi_stars_job_reads_all_fields() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_multi_stars_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        let p = dir.join("inlist_multi_stars_job");
        fs::write(
            &p,
            "&multi_stars_job\n\
             \x20 num_stars = 2\n\
             \x20 inlist_names(1) = 'inlist_star1_header'\n\
             \x20 inlist_names(2) = 'inlist_star2_header'\n\
             \x20 restart_names(1) = 'x050'\n\
             \x20 restart_names(2) = 'x150'\n\
             \x20 stopping_age = 1.013e7\n\
             \x20 stop_when_1st_finishes = .false.\n/\n",
        )
        .expect("write");
        let job = parse_multi_stars_job(&p).expect("parse");
        assert_eq!(job.num_stars, 2);
        assert_eq!(
            job.inlist_names,
            vec!["inlist_star1_header", "inlist_star2_header"]
        );
        assert_eq!(job.restart_names, vec!["x050", "x150"]);
        assert!((job.stopping_age - 1.013e7).abs() < 1.0);
        assert!(!job.stop_when_1st_finishes);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn drive_multi_stars_selects_youngest_and_stops_at_stopping_age() {
        let job = MultiStarsJob {
            num_stars: 2,
            inlist_names: vec!["s1".into(), "s2".into()],
            stopping_age: 10.0,
            stop_when_1st_finishes: false,
            restart_flag: false,
            restart_names: vec![String::new(), String::new()],
        };
        let mut stars = vec![
            MultiStarEntry {
                index: 1,
                inlist: PathBuf::from("s1"),
                out_dir: PathBuf::from("o1"),
                age_yr: 0.0,
                model_number: 0,
                done: false,
            },
            MultiStarEntry {
                index: 2,
                inlist: PathBuf::from("s2"),
                out_dir: PathBuf::from("o2"),
                age_yr: 0.0,
                model_number: 0,
                done: false,
            },
        ];
        let out = drive_multi_stars(&mut stars, &job, |s| {
            s.age_yr += if s.index == 1 { 2.0 } else { 5.0 };
            s.model_number += 1;
            Ok(true)
        })
        .expect("drive");
        assert_eq!(out[0].stop, "forced_stop");
        assert_eq!(out[1].stop, "forced_stop");
        assert_eq!(out[0].end_age_yr, 10.0);
        assert_eq!(out[1].end_age_yr, 10.0);
        assert_eq!(out[0].steps, 5);
        assert_eq!(out[1].steps, 2);
    }

    #[test]
    fn detect_overwritten_extra_inlists_catches_nested_slot_override() {
        let dir = std::env::temp_dir()
            .join(format!("spyres_multi_overwrite_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("mkdir");
        fs::write(
            dir.join("inlist_parent"),
            "&controls\n\
             \x20 read_extra_controls_inlist(1) = .true.\n\
             \x20 extra_controls_inlist_name(1) = 'inlist_nested'\n\
             \x20 read_extra_controls_inlist(2) = .true.\n\
             \x20 extra_controls_inlist_name(2) = 'inlist_child_skipped'\n/\n\
             &eos\n\
             \x20 read_extra_eos_inlist(1) = .true.\n\
             \x20 extra_eos_inlist_name(1) = 'inlist_nested'\n\
             \x20 read_extra_eos_inlist(2) = .true.\n\
             \x20 extra_eos_inlist_name(2) = 'inlist_child_ok'\n/\n",
        )
        .expect("write parent");
        fs::write(
            dir.join("inlist_nested"),
            "&controls\n\
             \x20 read_extra_controls_inlist(2) = .true.\n\
             \x20 extra_controls_inlist_name(2) = 'inlist_override'\n/\n\
             &eos\n/\n",
        )
        .expect("write nested");
        fs::write(dir.join("inlist_override"), "&controls\n/\n")
            .expect("write override");
        fs::write(dir.join("inlist_child_ok"), "&eos\n/\n")
            .expect("write child ok");
        fs::write(dir.join("inlist_child_skipped"), "&controls\n/\n")
            .expect("write child skipped");

        let found =
            detect_overwritten_extra_inlists(&dir.join("inlist_parent"))
                .expect("detect");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].group, "controls");
        assert_eq!(found[0].slot, 2);
        assert_eq!(found[0].skipped_file, dir.join("inlist_child_skipped"));
        assert_eq!(found[0].overwritten_by_file, dir.join("inlist_nested"));
        assert_eq!(
            found[0].replacement_file,
            Some(dir.join("inlist_override"))
        );
        let lines = format_overwritten_extra_inlist_lines(
            1,
            &dir.join("inlist_parent"),
            &found,
        );
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("inlist_child_skipped"));
        assert!(lines[0].contains("inlist_nested"));
        assert!(lines[0].contains("inlist_override"));
        assert!(lines[0].contains("MESA 26.4.1 skips this file too"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_cli_args_validates_shape() {
        let ok = parse_cli_args(&[
            "case_dir".into(),
            "out_dir".into(),
            "own-dt".into(),
            "500".into(),
        ])
        .expect("valid");
        assert_eq!(ok.max_steps, 500);
        assert_eq!(ok.mode, "own-dt");
        assert!(parse_cli_args(&["only_one".into()]).is_err());
    }
}
