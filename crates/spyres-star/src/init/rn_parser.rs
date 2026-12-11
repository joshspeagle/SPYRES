// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream MESA `./rn` shell script stage parser (`RnStage`,
//! `parse_rn_stages`).
//!
//! Resolves `do_one` / `do_one_binary`, `cp`, `MESA_SKIP_OPTIONAL` /
//! `MESA_RUN_OPTIONAL` conditionals, `./rn1` / `./star` / `./binary`, and
//! `inlist_multi_stars_job` expansion cleanly for single-star, binary, and
//! astero suites.

use std::fs;
use std::path::Path;

use spyres_schema::parse_namelist_file;

use crate::controls::StarError;
use crate::inlist::parser::SectionControls;

/// Single execution stage parsed from an upstream MESA `./rn` bash script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RnStage {
    /// Execute `do_one <inlist> [output_mod] [logs_dir]`.
    DoOne {
        /// Entry `inlist` filename relative to the case directory.
        inlist: String,
        /// Optional expected output `.mod` filename.
        output_mod: Option<String>,
        /// Optional `LOGS` destination directory name.
        logs_dir: Option<String>,
    },
    /// Copy a pre-computed checkpoint (`cp standard_*.mod *.mod`).
    CopyCheckpoint {
        /// Source `.mod` file in the case directory.
        src_mod: String,
        /// Destination `.mod` file in the case directory.
        dst_mod: String,
    },
}

/// Controls of `&multi_stars_job` (`star/job/multi_stars_extras_def.inc`)
/// for an `./rn` whose `do_one` runs `do_run_multi_stars`
/// (`star/job/multi_stars_extras.inc:3-173`). The parsed stages hold one
/// `do_one` per star, `stages[first_stage..first_stage + num_stars]`, which
/// the case runner evolves together in upstream's youngest-first loop.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiStarsJob {
    /// `num_stars` (`1..=MAX_NUM_STARS`).
    pub num_stars: usize,
    /// `inlist_names(1:num_stars)`, the entry inlist of each star.
    pub inlist_names: Vec<String>,
    /// `stopping_age` (yr): checked before each step of a star
    /// (`multi_stars_extras.inc:74-77`); upstream default `1d99`.
    pub stopping_age: f64,
    /// `stop_when_1st_finishes`: end the loop for every star when one star
    /// terminates normally (`multi_stars_extras.inc:83-86`); upstream
    /// default `.true.`.
    pub stop_when_1st_finishes: bool,
    /// `restart_flag`, passed as `okay_to_restart` to each star's
    /// `start_run1_star` (`multi_stars_extras.inc:35, 50-53`); upstream
    /// default `.false.`.
    pub restart_flag: bool,
    /// `restart_names(1:num_stars)`, each star's restart photo in
    /// `photo_directory` (`'undefined'` when unset,
    /// `multi_stars_extras.inc:135`).
    pub restart_names: Vec<String>,
    /// Index in the parsed stages of the first star's `do_one`.
    pub first_stage: usize,
}

/// `max_num_stars` (`star/job/multi_stars_extras_def.inc:1`).
pub const MAX_NUM_STARS: usize = 10;

/// The records `read_controls` writes after reading `&multi_stars_job`
/// (`star/job/multi_stars_extras.inc:159-170`), in gfortran list-directed
/// form without the record terminators; MESA builds with `-fno-sign-zero`.
/// An unset `restart_names(i)` is `'undefined'` (`:135`).
fn read_controls_echo(
    filename: &str,
    stop_when_1st_finishes: bool,
    num_stars: i64,
    which_for_pgstar: i64,
    stopping_age: f64,
    restart_flag: bool,
    restart_names: &[String],
) -> Result<Vec<String>, StarError> {
    use spyres_utils::fortran_format::FortranValue as V;
    use spyres_utils::fortran_write::write_list_directed;
    let ld = |items: &[V<'_>]| {
        write_list_directed(items, false).map_err(StarError::InvalidInput)
    };
    let mut out = vec![
        ld(&[V::Str(&format!("read {}", filename.trim_end()))])?,
        ld(&[
            V::Str("stop_when_1st_finishes"),
            V::Logical(stop_when_1st_finishes),
        ])?,
        ld(&[V::Str("num_stars"), V::Int(num_stars)])?,
        ld(&[V::Str("which_for_pgstar"), V::Int(which_for_pgstar)])?,
        ld(&[V::Str("stopping_age"), V::Real(stopping_age)])?,
        ld(&[V::Str("restart_flag"), V::Logical(restart_flag)])?,
    ];
    if restart_flag {
        for i in 1..=num_stars {
            let name = usize::try_from(i - 1)
                .ok()
                .and_then(|j| restart_names.get(j))
                .filter(|n| !n.is_empty())
                .map_or("undefined", String::as_str);
            out.push(ld(&[
                V::Str("restart_names"),
                V::Int(i),
                V::Str(name.trim_end()),
            ])?);
        }
    }
    // `write(*,*)` with no items writes an empty record.
    out.push(String::new());
    Ok(out)
}

/// `trim(filename)` of the `&multi_stars_job` file as `read_controls` opened
/// it (`'inlist_multi_stars_job'`, `star/job/multi_stars_extras.inc:20`).
fn ms_path_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

/// Reads `case_dir/inlist_multi_stars_job` as upstream's `read_controls`
/// does (`star/job/multi_stars_extras.inc:128-171`, defaults at `:136-142`).
///
/// # Errors
/// Returns [`StarError::IoError`] if the file cannot be parsed, and
/// [`StarError::InvalidInput`] for an unknown `&multi_stars_job` key, for
/// `num_stars` outside `1..=MAX_NUM_STARS` (upstream stops without evolving,
/// `:25-33`), and for a missing `inlist_names(i)`.
pub fn read_multi_stars_job(
    case_dir: &Path,
) -> Result<MultiStarsJob, StarError> {
    const SEC: &str = "multi_stars_job";
    const KEYS: [&str; 7] = [
        "num_stars",
        "inlist_names",
        "restart_flag",
        "restart_names",
        "which_for_pgstar",
        "stopping_age",
        "stop_when_1st_finishes",
    ];
    let ms_path = case_dir.join("inlist_multi_stars_job");
    let blocks = parse_namelist_file(&ms_path).map_err(|e| {
        StarError::IoError(format!(
            "failed parsing '{}': {e}",
            ms_path.display()
        ))
    })?;
    let mut sec = SectionControls::default();
    for b in &blocks {
        for a in &b.assignments {
            sec.insert(a);
        }
    }
    if let Some(k) = sec
        .all_keys()
        .into_iter()
        .find(|k| !KEYS.contains(&k.as_str()))
    {
        return Err(StarError::InvalidInput(format!(
            "unknown control '&{SEC}::{k}' in '{}'",
            ms_path.display()
        )));
    }
    // `read_controls` defaults (`star/job/multi_stars_extras.inc:133-139`).
    let num_stars = sec.try_get_i64(SEC, "num_stars")?.unwrap_or(0);
    let restart_flag = sec.try_get_bool(SEC, "restart_flag")?.unwrap_or(false);
    let restart_names = sec.try_get_indexed_strings(SEC, "restart_names")?;
    let stop_when_1st_finishes = sec
        .try_get_bool(SEC, "stop_when_1st_finishes")?
        .unwrap_or(true);
    let stopping_age = sec.try_get_f64(SEC, "stopping_age")?.unwrap_or(1.0e99);
    let which_for_pgstar =
        sec.try_get_i64(SEC, "which_for_pgstar")?.unwrap_or(-1);
    for rec in read_controls_echo(
        &ms_path_name(&ms_path),
        stop_when_1st_finishes,
        num_stars,
        which_for_pgstar,
        stopping_age,
        restart_flag,
        &restart_names,
    )? {
        println!("{rec}");
    }
    // `do_run_multi_stars` (`:25-33`).
    if num_stars < 1 || num_stars > MAX_NUM_STARS as i64 {
        return Err(StarError::InvalidInput(format!(
            "'&{SEC}::num_stars' = {num_stars} in '{}' is outside 1..={MAX_NUM_STARS} \
             (star/job/multi_stars_extras.inc:25-33)",
            ms_path.display()
        )));
    }
    let num_stars = num_stars as usize;
    let all_names = sec.try_get_indexed_strings(SEC, "inlist_names")?;
    if all_names.len() < num_stars {
        return Err(StarError::InvalidInput(format!(
            "'&{SEC}::inlist_names' in '{}' names {} stars, num_stars = {num_stars}",
            ms_path.display(),
            all_names.len()
        )));
    }
    Ok(MultiStarsJob {
        num_stars,
        inlist_names: all_names[..num_stars].to_vec(),
        stopping_age,
        stop_when_1st_finishes,
        restart_flag,
        restart_names: (0..num_stars)
            .map(|i| {
                restart_names
                    .get(i)
                    .filter(|n| !n.is_empty())
                    .map_or_else(|| String::from("undefined"), Clone::clone)
            })
            .collect(),
        first_stage: 0,
    })
}

#[derive(Clone, Copy)]
enum ShellQuote {
    None,
    Single,
    Double,
}

#[derive(Clone, Copy)]
struct IfFrame {
    parent_active: bool,
    any_taken: bool,
    current_active: Option<bool>,
}

impl IfFrame {
    fn is_active(self) -> bool {
        self.parent_active && self.current_active.unwrap_or(true)
    }
}

fn join_continued_lines(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for raw in text.lines() {
        let line = raw.strip_suffix('\r').unwrap_or(raw);
        if let Some(prefix) = line.strip_suffix('\\') {
            cur.push_str(prefix);
        } else {
            cur.push_str(line);
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn split_shell_statements(line: &str) -> Vec<Vec<String>> {
    let mut stmts: Vec<Vec<String>> = Vec::new();
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut has_tok = false;
    let mut quote = ShellQuote::None;
    let mut escaped = false;
    let mut chars = line.chars().peekable();

    while let Some(ch) = chars.next() {
        if escaped {
            cur.push(ch);
            has_tok = true;
            escaped = false;
            continue;
        }
        match quote {
            ShellQuote::Single => {
                if ch == '\'' {
                    quote = ShellQuote::None;
                } else {
                    cur.push(ch);
                }
                has_tok = true;
            }
            ShellQuote::Double => {
                if ch == '\\' {
                    if matches!(chars.peek(), Some('"' | '\\' | '$')) {
                        escaped = true;
                    } else {
                        cur.push(ch);
                    }
                } else if ch == '"' {
                    quote = ShellQuote::None;
                } else {
                    cur.push(ch);
                }
                has_tok = true;
            }
            ShellQuote::None => match ch {
                '#' if !has_tok => break,
                ';' => {
                    if has_tok {
                        toks.push(std::mem::take(&mut cur));
                        has_tok = false;
                    }
                    if !toks.is_empty() {
                        stmts.push(std::mem::take(&mut toks));
                    }
                }
                '\\' => {
                    escaped = true;
                    has_tok = true;
                }
                '\'' => {
                    quote = ShellQuote::Single;
                    has_tok = true;
                }
                '"' => {
                    quote = ShellQuote::Double;
                    has_tok = true;
                }
                c if c.is_whitespace() => {
                    if has_tok {
                        toks.push(std::mem::take(&mut cur));
                        has_tok = false;
                    }
                }
                _ => {
                    cur.push(ch);
                    has_tok = true;
                }
            },
        }
    }
    if has_tok {
        toks.push(cur);
    }
    if !toks.is_empty() {
        stmts.push(toks);
    }
    stmts
}

fn eval_optional_condition(
    toks: &[String],
    skip_optional: bool,
) -> Option<bool> {
    let has_skip = toks.iter().any(|t| t.contains("MESA_SKIP_OPTIONAL"));
    let has_run = toks.iter().any(|t| t.contains("MESA_RUN_OPTIONAL"));
    if !has_skip && !has_run {
        return None;
    }
    let has_z = toks.iter().any(|t| t == "-z");
    let negated = toks.iter().filter(|t| t.as_str() == "!").count() % 2 == 1;
    let var_nonempty = if has_run {
        !skip_optional
    } else {
        skip_optional
    };
    let base = if has_z { !var_nonempty } else { var_nonempty };
    Some(if negated { !base } else { base })
}

/// Parses an upstream MESA `./rn` bash script in `case_dir` into an ordered
/// sequence of [`RnStage`] steps, honoring `skip_optional`
/// (`MESA_SKIP_OPTIONAL`).
///
/// # Errors
/// Returns [`StarError::IoError`] if `case_dir/rn` cannot be read, or
/// [`StarError::InvalidInput`] if no runnable stages exist or
/// `inlist_multi_stars_job` fails validation.
pub fn parse_rn_stages(
    case_dir: &Path,
    skip_optional: bool,
) -> Result<Vec<RnStage>, StarError> {
    parse_rn_stages_with_multi_stars(case_dir, skip_optional).map(|(s, _)| s)
}

/// [`parse_rn_stages`], also returning the [`MultiStarsJob`] when a `do_one`
/// expands `inlist_multi_stars_job` into one stage per star.
///
/// # Errors
/// As [`parse_rn_stages`].
pub fn parse_rn_stages_with_multi_stars(
    case_dir: &Path,
    skip_optional: bool,
) -> Result<(Vec<RnStage>, Option<MultiStarsJob>), StarError> {
    let rn_path = case_dir.join("rn");
    if !rn_path.exists() {
        let default_inlist = if case_dir.join("inlist_project").exists() {
            String::from("inlist_project")
        } else {
            String::from("inlist")
        };
        return Ok((
            vec![RnStage::DoOne {
                inlist: default_inlist,
                output_mod: None,
                logs_dir: None,
            }],
            None,
        ));
    }
    let text = fs::read_to_string(&rn_path).map_err(|e| {
        StarError::IoError(format!(
            "failed to read '{}': {e}",
            rn_path.display()
        ))
    })?;

    let mut stages = Vec::new();
    let mut multi_stars: Option<MultiStarsJob> = None;
    let mut if_stack: Vec<IfFrame> = Vec::new();
    let logical_lines = join_continued_lines(&text);

    'lines: for line in logical_lines {
        for toks in split_shell_statements(&line) {
            if toks.is_empty() {
                continue;
            }
            let cur_active =
                if_stack.last().copied().is_none_or(IfFrame::is_active);
            match toks[0].as_str() {
                "if" => {
                    let branch = eval_optional_condition(&toks, skip_optional);
                    if_stack.push(IfFrame {
                        parent_active: cur_active,
                        any_taken: branch == Some(true),
                        current_active: branch,
                    });
                    continue;
                }
                "elif" => {
                    if let Some(top) = if_stack.last_mut() {
                        if top.any_taken {
                            top.current_active = Some(false);
                        } else if top.current_active.is_some() {
                            match eval_optional_condition(&toks, skip_optional)
                            {
                                Some(true) => {
                                    top.any_taken = true;
                                    top.current_active = Some(true);
                                }
                                Some(false) => {
                                    top.current_active = Some(false);
                                }
                                None => {
                                    top.any_taken = true;
                                    top.current_active = None;
                                }
                            }
                        }
                    }
                    continue;
                }
                "else" => {
                    if let Some(top) = if_stack.last_mut() {
                        if top.any_taken {
                            top.current_active = Some(false);
                        } else if let Some(cur) = top.current_active {
                            let next = !cur;
                            top.any_taken |= next;
                            top.current_active = Some(next);
                        }
                    }
                    continue;
                }
                "fi" => {
                    let _ = if_stack.pop();
                    continue;
                }
                "then" => continue,
                _ => {}
            }
            if !cur_active {
                continue;
            }
            if toks[0] == "return" || toks[0] == "exit" {
                break 'lines;
            }
            if toks[0] == "do_one" || toks[0] == "do_one_binary" {
                let inlist = toks
                    .get(1)
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .unwrap_or_else(|| String::from("inlist"));
                let output_mod = toks.get(2).filter(|s| !s.is_empty()).cloned();
                let logs_dir = toks.get(3).filter(|s| !s.is_empty()).cloned();
                if inlist == "inlist"
                    && !case_dir.join("inlist").exists()
                    && case_dir.join("inlist_multi_stars_job").exists()
                {
                    let mut job = read_multi_stars_job(case_dir)?;
                    if multi_stars.is_some() {
                        return Err(StarError::InvalidInput(format!(
                            "more than one multi-star 'do_one' in '{}'",
                            rn_path.display()
                        )));
                    }
                    job.first_stage = stages.len();
                    let names = job.inlist_names.clone();
                    multi_stars = Some(job);
                    for n in names {
                        stages.push(RnStage::DoOne {
                            inlist: n,
                            output_mod: None,
                            logs_dir: None,
                        });
                    }
                } else {
                    stages.push(RnStage::DoOne {
                        inlist,
                        output_mod,
                        logs_dir,
                    });
                }
            } else if toks[0] == "cp" {
                let mut operands = Vec::new();
                let mut after_sep = false;
                for arg in &toks[1..] {
                    if !after_sep && arg == "--" {
                        after_sep = true;
                        continue;
                    }
                    if !after_sep && arg.starts_with('-') && arg.len() > 1 {
                        continue;
                    }
                    operands.push(arg);
                }
                if operands.len() >= 2 {
                    stages.push(RnStage::CopyCheckpoint {
                        src_mod: operands[0].clone(),
                        dst_mod: operands[1].clone(),
                    });
                }
            } else if toks[0] == "./rn1"
                || toks[0] == "./star"
                || toks[0] == "./binary"
            {
                let inlist = if case_dir.join("inlist_project").exists()
                    && !case_dir.join("inlist").exists()
                {
                    String::from("inlist_project")
                } else {
                    String::from("inlist")
                };
                stages.push(RnStage::DoOne {
                    inlist,
                    output_mod: None,
                    logs_dir: None,
                });
            }
        }
    }

    if stages.is_empty() {
        return Err(StarError::InvalidInput(format!(
            "no runnable stages parsed from '{}'",
            rn_path.display()
        )));
    }
    Ok((stages, multi_stars))
}

#[cfg(test)]
mod tests {
    use super::read_controls_echo;

    /// Expected records from `write(*,*)` statements of the same items,
    /// compiled with the MESA SDK `x86_64-linux-26.6.1` gfortran and
    /// `-fno-sign-zero`: an empty `write(*,*)` is an empty record, `1d99`
    /// is `9.9999999999999997E+098`.
    #[test]
    fn multi_stars_read_controls_echo_matches_gfortran_list_directed() {
        let recs = read_controls_echo(
            "inlist_multi_stars_job",
            true,
            2,
            -1,
            1.0e99,
            true,
            &[String::from("x.mod")],
        )
        .expect("echo");
        assert_eq!(
            recs,
            [
                " read inlist_multi_stars_job",
                " stop_when_1st_finishes T",
                " num_stars           2",
                " which_for_pgstar          -1",
                " stopping_age   9.9999999999999997E+098",
                " restart_flag T",
                " restart_names           1 x.mod",
                " restart_names           2 undefined",
                "",
            ]
        );
    }
}
