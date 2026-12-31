// SPDX-License-Identifier: GPL-3.0-or-later
//! The case declarations against the MESA `26.4.1` test inputs (`#2225`):
//! each was written from the case's own `run_star_extras.f90` (by
//! SHA-256), declares every `x_*ctrl` entry any of the case's inlists
//! sets, cites upstream lines that do read each entry it says is read,
//! and leaves the case intake with no refused `x_*ctrl` entry in any part.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_extras_next::{all_declarations, declarations_json};
use spyres_next_lab::intake::{CaseConfig, Class};
use spyres_next_star::hooks::{ControlUse, Declaration, OtherUse};

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn case_dir(case: &str) -> PathBuf {
    let star = inputs().join("star/test_suite").join(case);
    if star.is_dir() {
        star
    } else {
        inputs().join("binary/test_suite").join(case)
    }
}

/// Every declared case with its declaration, the stop hooks included.
fn all() -> Vec<(&'static str, Declaration)> {
    all_declarations()
}

fn inlist_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for sub in [dir.to_path_buf(), dir.join("inlists")] {
        let Ok(rd) = std::fs::read_dir(&sub) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            if p.is_file() && name.starts_with("inlist") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// `x_*ctrl(n)` assignments in `text`, comments dropped, lower case.
fn x_entries(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in text.lines() {
        let code = line.split('!').next().unwrap_or("").trim().to_lowercase();
        for kind in [
            "x_ctrl",
            "x_integer_ctrl",
            "x_logical_ctrl",
            "x_character_ctrl",
        ] {
            let Some(rest) = code.strip_prefix(kind) else {
                continue;
            };
            let rest = rest.trim_start();
            let Some(rest) = rest.strip_prefix('(') else {
                continue;
            };
            let Some((idx, after)) = rest.split_once(')') else {
                continue;
            };
            if after.trim_start().starts_with('=') {
                out.insert(format!("{kind}({})", idx.trim()));
            }
        }
    }
    out
}

/// Whether `line` reads entry `name` (`x_ctrl(9)`), spaces ignored. Also
/// matches `s%x_ctrl(j)` when an upstream subroutine indexes by overshoot set
/// `j` (`extended_convective_penetration`, `src/run_star_extras.f90:269`).
fn fortran_int_params(
    text: &str,
) -> std::collections::BTreeMap<String, String> {
    let mut map = std::collections::BTreeMap::new();
    for line in text.lines() {
        let code = line.split('!').next().unwrap_or("").to_lowercase();
        let Some(rest) = code.split_once("::").map(|(_, r)| r) else {
            continue;
        };
        if !code.contains("parameter") || !code.contains("integer") {
            continue;
        }
        for item in rest.split(',') {
            let Some((k, v)) = item.split_once('=') else {
                continue;
            };
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty()
                && val.chars().all(|c| c.is_ascii_digit())
                && !val.is_empty()
            {
                map.insert(key.to_owned(), val.to_owned());
            }
        }
    }
    map
}

fn reads(line: &str, name: &str) -> bool {
    let empty = std::collections::BTreeMap::new();
    reads_with_params(line, name, &empty)
}

fn reads_with_params(
    line: &str,
    name: &str,
    params: &std::collections::BTreeMap<String, String>,
) -> bool {
    let mut code: String = line
        .split('!')
        .next()
        .unwrap_or("")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_lowercase();
    if code.contains(&format!("%{name}")) {
        return true;
    }
    if let Some((prefix, idx)) = name.split_once('(') {
        if code.contains(&format!("%{prefix}(j)")) {
            return true;
        }
        for (p, v) in params {
            let pat = format!("%{prefix}({p})");
            if code.contains(&pat) {
                code = code.replace(&pat, &format!("%{prefix}({v})"));
            }
        }
        let target = format!("%{prefix}({idx}");
        if code.contains(&target) {
            return true;
        }
    }
    false
}

#[test]
fn each_declaration_is_for_the_case_s_own_extras_file() {
    for (case, d) in all() {
        let digest =
            spyres_next_lab::intake::extras::extras_digest(&case_dir(case))
                .unwrap();
        assert_eq!(digest, d.extras_sha256, "{case}");
    }
}

/// The code lines (comments dropped) of `text` that set
/// `extras_check_model` to `redo` or `retry`, as `file:line`.
fn redo_or_retry_lines(text: &str) -> Vec<String> {
    text.lines()
        .enumerate()
        .filter_map(|(i, l)| {
            let code = l.split('!').next().unwrap_or("").to_lowercase();
            let compact: String =
                code.chars().filter(|c| !c.is_whitespace()).collect();
            (compact.contains("extras_check_model=redo")
                || compact.contains("extras_check_model=retry"))
            .then(|| format!("src/run_star_extras.f90:{}", i + 1))
        })
        .collect()
}

#[test]
fn every_redo_or_retry_in_the_extras_is_declared() {
    for (case, d) in all() {
        let text = std::fs::read_to_string(
            case_dir(case).join("src/run_star_extras.f90"),
        )
        .unwrap();
        let found = redo_or_retry_lines(&text);
        // `make_sdb`'s retry at line 111 is guarded by
        // `s% Reimers_scaling_factor > 0d0` (line 108); `inlist_make_sdb`
        // leaves it at 0 and `MakeSdb::guard_winds` refuses non-zero values,
        // so the branch is unreachable under this declaration.
        if case == "make_sdb" {
            assert_eq!(found, vec!["src/run_star_extras.f90:111".to_owned()]);
            let lines: Vec<&str> = text.lines().collect();
            assert!(lines[107].contains("Reimers_scaling_factor > 0d0"));
            assert!(d.redo_or_retry.is_empty() && d.redo.is_empty());
            for f in inlist_files(&case_dir(case)) {
                let low =
                    std::fs::read_to_string(&f).unwrap().to_ascii_lowercase();
                assert!(
                    !low.contains("reimers_scaling_factor"),
                    "{}: sets reimers_scaling_factor",
                    f.display()
                );
            }
            continue;
        }
        // Reproduced by the hooks (`redo`) or refused (`redo_or_retry`),
        // and never both.
        let mut declared: Vec<String> = d
            .redo_or_retry
            .iter()
            .chain(d.redo)
            .map(|s| (*s).to_owned())
            .collect();
        declared.sort();
        assert_eq!(found, declared, "{case}");
    }
    // The scan finds them where upstream has them.
    let redo = std::fs::read_to_string(
        case_dir("check_redo").join("src/run_star_extras.f90"),
    )
    .unwrap();
    assert_eq!(
        redo_or_retry_lines(&redo),
        vec!["src/run_star_extras.f90:111".to_owned()]
    );
}

#[test]
fn every_entry_any_inlist_sets_is_declared() {
    for (case, d) in all() {
        let mut set = BTreeSet::new();
        for f in inlist_files(&case_dir(case)) {
            set.extend(x_entries(&std::fs::read_to_string(&f).unwrap()));
        }
        // `make_o_ne_wd` and `make_sdb` set none (their declared entries are
        // read at their defaults, keeping their guard branches inert); the
        // output-only cases below, `check_redo`,
        // `conserve_angular_momentum`, `wd_nova_burst` and the three `ns_*`
        // cases set and read none.
        assert!(
            !set.is_empty()
                || matches!(
                    case,
                    "1.4M_ms_op_mono"
                        | "1M_pre_ms_to_wd"
                        | "1M_thermohaline"
                        | "carbon_kh"
                        | "check_redo"
                        | "conserve_angular_momentum"
                        | "double_bh"
                        | "high_rot_darkening"
                        | "hot_cool_wind"
                        | "jdot_ls_check"
                        | "low_z"
                        | "make_o_ne_wd"
                        | "make_sdb"
                        | "ns_c"
                        | "ns_h"
                        | "ns_he"
                        | "other_physics_hooks"
                        | "semiconvection"
                        | "wd_acc_small_dm"
                        | "wd_cool_0.6M"
                        | "wd_diffusion"
                        | "wd_nova_burst"
                ),
            "{case}: no x_*ctrl entry found"
        );
        for e in &set {
            assert!(d.control(e).is_some(), "{case}: {e} not declared");
        }
    }
}

#[test]
fn every_cited_read_line_reads_its_entry() {
    let mut checked = 0;
    for (case, d) in all() {
        for c in d.controls {
            if c.usage == ControlUse::Unread {
                assert!(c.reads.is_empty(), "{case} {}", c.name);
                continue;
            }
            // `path:a, b, c`
            let (path, lines) = c.reads.split_once(':').unwrap();
            let file = if path.starts_with("src/") {
                case_dir(case).join(path)
            } else {
                inputs().join(path)
            };
            let text = std::fs::read_to_string(&file).unwrap();
            let params = fortran_int_params(&text);
            let all_lines: Vec<&str> = text.lines().collect();
            for n in lines.split(',') {
                let n: usize = n.trim().parse().unwrap();
                assert!(
                    reads_with_params(all_lines[n - 1], c.name, &params),
                    "{case} {}: {path}:{n} is {:?}",
                    c.name,
                    all_lines[n - 1]
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 13, "{checked}");
}

#[test]
fn no_entry_is_read_anywhere_else_in_the_case_s_extras() {
    // A declared entry's upstream reads are all cited: no other line of
    // the case's extras file reads it.
    for (case, d) in all() {
        let text = std::fs::read_to_string(
            case_dir(case).join("src/run_star_extras.f90"),
        )
        .unwrap();
        for c in d.controls {
            let cited: BTreeSet<usize> = c
                .reads
                .split_once(':')
                .filter(|(p, _)| p.starts_with("src/run_star_extras.f90"))
                .map_or_else(BTreeSet::new, |(_, l)| {
                    l.split(',').map(|n| n.trim().parse().unwrap()).collect()
                });
            for (i, line) in text.lines().enumerate() {
                if reads(line, c.name) {
                    assert!(
                        cited.contains(&(i + 1)),
                        "{case} {}: uncited read at line {}",
                        c.name,
                        i + 1
                    );
                }
            }
        }
    }
}

/// `use_other_*` switches `text` turns on, comments dropped, lower case.
fn other_switches_on(text: &str) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for line in text.lines() {
        let code: String = line
            .split('!')
            .next()
            .unwrap_or("")
            .chars()
            .filter(|c| !c.is_whitespace())
            .collect::<String>()
            .to_lowercase();
        if let Some((lhs, value)) = code.split_once('=') {
            let name = lhs.rsplit('%').next().unwrap_or(lhs);
            if name.starts_with("use_other_") && value == ".true." {
                out.insert(name.to_owned());
            }
        }
    }
    out
}

/// Extracts the quoted target of a Fortran `include '...'` / `"..."` line.
fn parse_fortran_include(line: &str) -> Option<&str> {
    let code = line.split('!').next()?.trim();
    let lower = code.to_ascii_lowercase();
    let rest = lower.strip_prefix("include")?.trim_start();
    let offset = code.len() - rest.len();
    let rest = &code[offset..];
    let quote = rest.as_bytes().first().copied()?;
    if quote != b'\'' && quote != b'"' {
        return None;
    }
    let tail = &rest[1..];
    let end = tail.find(quote as char)?;
    Some(&tail[..end])
}

/// Recursively collects `entry` and every Fortran `include` file it reaches,
/// resolving relative to each file's parent and then `fallback_dirs`.
/// Panics if any included file is missing or unreadable.
fn collect_fortran_sources(
    entry: &std::path::Path,
    fallback_dirs: &[std::path::PathBuf],
) -> Vec<std::path::PathBuf> {
    fn walk(
        file: &std::path::Path,
        fallback_dirs: &[std::path::PathBuf],
        visited: &mut BTreeSet<std::path::PathBuf>,
        out: &mut Vec<std::path::PathBuf>,
    ) {
        let canon = std::fs::canonicalize(file).unwrap_or_else(|e| {
            panic!("cannot resolve Fortran source {}: {e}", file.display())
        });
        if !visited.insert(canon.clone()) {
            return;
        }
        let text = std::fs::read_to_string(&canon).unwrap_or_else(|e| {
            panic!("cannot read Fortran source {}: {e}", canon.display())
        });
        out.push(canon.clone());
        let parent = canon.parent();
        for line in text.lines() {
            let Some(inc) = parse_fortran_include(line) else {
                continue;
            };
            let mut found = None;
            if let Some(dir) = parent {
                let cand = dir.join(inc);
                if cand.is_file() {
                    found = Some(cand);
                }
            }
            if found.is_none() {
                for dir in fallback_dirs {
                    let cand = dir.join(inc);
                    if cand.is_file() {
                        found = Some(cand);
                        break;
                    }
                }
            }
            let target = found.unwrap_or_else(|| {
                panic!(
                    "missing Fortran include '{inc}' referenced from {}",
                    canon.display()
                )
            });
            walk(&target, fallback_dirs, visited, out);
        }
    }

    let mut visited = BTreeSet::new();
    let mut out = Vec::new();
    walk(entry, fallback_dirs, &mut visited, &mut out);
    out
}

fn mesa_include_fallbacks() -> Vec<std::path::PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(mesa_dir) = std::env::var("MESA_DIR") {
        let base = std::path::PathBuf::from(mesa_dir);
        dirs.push(base.join("include"));
        dirs.push(base.join("star/test_suite"));
    }
    dirs
}

/// The lines of the extras file `text` that point MESA's routine
/// `other_x` (the switch's name without `use_`) at the case's own.
fn pointer_lines(text: &str, switch: &str) -> Vec<usize> {
    let routine = switch.trim_start_matches("use_");
    let target = if switch == "use_other_mesh_functions" {
        // MESA `star/other/other_mesh_functions.f90:23-30` binds this switch
        // via `how_many_other_mesh_fcns` and `other_mesh_fcn_data`.
        "%how_many_other_mesh_fcns=>".to_owned()
    } else if routine == "other_kap" {
        "%other_kap_get=>".to_owned()
    } else {
        format!("%{routine}=>")
    };
    text.lines()
        .enumerate()
        .filter(|(_, l)| {
            let code: String = l
                .split('!')
                .next()
                .unwrap_or("")
                .chars()
                .filter(|c| !c.is_whitespace())
                .collect::<String>()
                .to_lowercase();
            code.contains(&target)
        })
        .map(|(i, _)| i + 1)
        .collect()
}

/// Every `use_other_*` switch any of a case's inlists or recursively included
/// `src/run_star_extras.f90` files turns on is declared, and only those; a
/// switch declared as hooked is pointed by the extras at the first cited line,
/// and one declared as not pointed is pointed nowhere in the file.
#[test]
fn every_other_switch_the_case_turns_on_is_declared_as_its_extras_point_it() {
    let fallbacks = mesa_include_fallbacks();
    let mut hooked = 0;
    for (case, d) in all() {
        let mut on = BTreeSet::new();
        for f in inlist_files(&case_dir(case)) {
            on.extend(other_switches_on(&std::fs::read_to_string(&f).unwrap()));
        }
        let extras = case_dir(case).join("src/run_star_extras.f90");
        if extras.is_file() {
            for f in collect_fortran_sources(&extras, &fallbacks) {
                on.extend(other_switches_on(
                    &std::fs::read_to_string(&f).unwrap(),
                ));
            }
        }
        let declared: BTreeSet<String> =
            d.other_hooks.iter().map(|o| o.name.to_owned()).collect();
        assert_eq!(declared, on, "{case}");
        let text = std::fs::read_to_string(&extras).unwrap();
        for o in d.other_hooks {
            match o.usage {
                OtherUse::Hook(_) => {
                    let (file, lines) = o
                        .reads
                        .split_once(':')
                        .unwrap_or_else(|| panic!("{case}: {}", o.reads));
                    let first: usize = lines
                        .split(',')
                        .next()
                        .and_then(|n| n.trim().parse().ok())
                        .unwrap_or_else(|| panic!("{case}: {}", o.reads));
                    let ptr_text = if file == "src/run_star_extras.f90" {
                        text.clone()
                    } else {
                        std::fs::read_to_string(case_dir(case).join(file))
                            .unwrap()
                    };
                    let at = pointer_lines(&ptr_text, o.name);
                    assert_eq!(at, vec![first], "{case} {}", o.name);
                    hooked += 1;
                }
                OtherUse::NotPointed(_) => {
                    let at = pointer_lines(&text, o.name);
                    assert_eq!(at, Vec::<usize>::new(), "{case} {}", o.name);
                }
            }
        }
    }
    // `1M_pre_ms_to_wd` (`use_other_mesh_delta_coeff_factor`),
    // `12M_pre_ms_to_core_collapse` and `20M_pre_ms_to_core_collapse`
    // (`use_other_alpha_mlt`), `ns_he`, `ns_c` and `ns_h`
    // (`use_other_cgrav`), `accreted_material_j` (`use_other_adjust_mdot`),
    // `magnetic_braking`, `double_bh` and `jdot_ls_check` (`w2_hooks`),
    // `other_physics_hooks` (8 src/inc-enabled switches),
    // `simplex_solar_calibration` (`use_other_mesh_functions`),
    // `ccsn_IIp`, `ppisn` (3), `tzo` (`use_other_cgrav`), plus the `rsp_*` hooks.
    assert_eq!(hooked, 32);
    // The scan finds a pointer where upstream has one.
    let text = std::fs::read_to_string(
        case_dir("12M_pre_ms_to_core_collapse").join("src/run_star_extras.f90"),
    )
    .unwrap();
    assert_eq!(pointer_lines(&text, "use_other_alpha_mlt"), vec![59]);
}

#[test]
fn recursive_include_scanner_finds_nested_switches_cycles_and_missing_files() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_inc_scan_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let sub = dir.join("sub");
    std::fs::create_dir_all(&sub).unwrap();
    let a = dir.join("a.f90");
    let b = sub.join("b.inc");
    let c = sub.join("c.inc");
    std::fs::write(&a, "include 'sub/b.inc'\n").unwrap();
    std::fs::write(&b, "  INCLUDE \"c.inc\" ! nested\n").unwrap();
    std::fs::write(
        &c,
        "include '../a.f90'\n s% use_other_nested_test = .true.\n",
    )
    .unwrap();
    let files = collect_fortran_sources(&a, &[]);
    assert_eq!(files.len(), 3);
    let mut found = BTreeSet::new();
    for f in &files {
        found.extend(other_switches_on(&std::fs::read_to_string(f).unwrap()));
    }
    assert!(found.contains("use_other_nested_test"));

    let missing_dir = dir.join("missing");
    std::fs::create_dir_all(&missing_dir).unwrap();
    let m = missing_dir.join("m.f90");
    std::fs::write(&m, "include 'does_not_exist.inc'\n").unwrap();
    let res = std::panic::catch_unwind(|| collect_fortran_sources(&m, &[]));
    assert!(res.is_err(), "missing include must fail loudly");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every part the intake can read today has no refused `x_*ctrl` entry
/// after the case's declaration, and some output-missing line. Parts the
/// intake cannot read yet (a missing `&eos` or `&kap` namelist, a reader
/// limit outside the hooks) are skipped by name of the error, and every
/// case keeps at least one checked part.
#[test]
fn every_readable_part_has_no_refused_x_entry_after_its_declaration() {
    let mut parts = 0;
    for (case, d) in all() {
        let mut checked = 0;
        for f in inlist_files(&case_dir(case)) {
            let is_header = f.file_name().is_some_and(|n| {
                let s = n.to_string_lossy();
                s.ends_with("_header")
                    || (case == "check_redo" && s == "inlist")
                    || (matches!(case, "double_bh" | "jdot_ls_check")
                        && (s == "inlist1" || s == "inlist2"))
            });
            if !is_header {
                continue;
            }
            let mut c = match CaseConfig::read(&f, &inputs()) {
                Ok(c) => c,
                Err(e) if e.to_string().contains("namelist") => continue,
                // R_CrB_star part 2 includes inlist_nzhi, written by part 1's
                // extras_after_evolve.
                Err(e)
                    if case == "R_CrB_star"
                        && e.to_string().contains("inlist_nzhi") =>
                {
                    continue;
                }
                Err(e) => panic!("{}: {e}", f.display()),
            };
            if !d.redo_or_retry.is_empty() {
                let err = c.apply_declaration(&d).unwrap_err().to_string();
                assert!(err.contains("redo or retry"), "{case}: {err}");
                checked += 1;
                continue;
            }
            c.apply_declaration(&d).unwrap();
            for l in &c.report.lines {
                if l.name.starts_with("x_") {
                    match d.control(&l.name).map(|cd| cd.usage) {
                        Some(ControlUse::Refused(expected_why)) => {
                            let Class::Refused { key, why } = &l.class else {
                                panic!(
                                    "{}: {} expected Refused, got {:?}",
                                    f.display(),
                                    l.name,
                                    l.class
                                );
                            };
                            assert_eq!(key, &l.name);
                            assert!(why.contains(expected_why), "{why}");
                        }
                        _ => {
                            assert!(
                                !matches!(l.class, Class::Refused { .. }),
                                "{}: {} {:?}",
                                f.display(),
                                l.name,
                                l.class
                            );
                        }
                    }
                }
            }
            // `binary/test_suite/{double_bh,jdot_ls_check}` star extras do
            // not include `test_suite_extras.inc` (`testhub.yml`).
            if !matches!(case, "double_bh" | "jdot_ls_check") {
                assert!(c
                    .report
                    .lines
                    .iter()
                    .any(|l| matches!(l.class, Class::OutputMissing(_))));
            }
            // The extras gate takes the declaration.
            assert!(!c.report.refused_keys().contains("run_star_extras"));
            checked += 1;
        }
        assert!(checked > 0, "{case}: no part the intake can read");
        parts += checked;
    }
    assert!(parts >= 13, "{parts}");
}

/// The JSON listing holds every declared case once, each control and
/// output, and parses as the expected shape (checked by structure, not by
/// a JSON library: one object per case, balanced brackets).
#[test]
fn the_json_listing_has_every_case_and_entry() {
    let j = declarations_json();
    let all = all_declarations();
    assert_eq!(j.matches("\"case\": ").count(), all.len());
    assert_eq!(j.matches("\"redo_or_retry\": ").count(), all.len());
    assert_eq!(j.matches("\"redo\": ").count(), all.len());
    assert_eq!(j.matches("\"other_hooks\": ").count(), all.len());
    for (case, d) in &all {
        assert_eq!(j.matches(&format!("\"case\": \"{case}\"")).count(), 1);
        assert!(j.contains(d.extras_sha256));
        for c in d.controls {
            assert!(j.contains(&format!("\"name\": \"{}\"", c.name)));
        }
        for r in d.redo_or_retry.iter().chain(d.redo) {
            assert!(j.contains(r));
        }
    }
    let n_out: usize = all.iter().map(|(_, d)| d.not_written.len()).sum();
    // testhub.yml is the intake's, listed once for every case.
    assert!(!j.contains("testhub.yml"));
    assert!(n_out >= all.len() - 1);
    assert_eq!(j.matches('[').count(), j.matches(']').count());
    assert_eq!(j.matches('{').count(), j.matches('}').count());
}

/// The lab's reader of the JSON listing gives back every declaration as
/// written, with its `use_other_*` switches.
#[test]
fn the_lab_reads_the_json_listing_back_to_the_declarations() {
    use spyres_next_lab::intake::OwnedOtherUse;
    use spyres_next_star::hooks::OtherUse;
    let parsed = spyres_next_lab::scoreboard_cmd::parse_declarations_json(
        &declarations_json(),
    )
    .unwrap();
    let all = all_declarations();
    assert_eq!(parsed.len(), all.len());
    for (case, d) in &all {
        let o = &parsed[*case];
        assert_eq!(o.extras_sha256, d.extras_sha256);
        assert_eq!(o.controls.len(), d.controls.len(), "{case}");
        assert_eq!(o.not_written, d.not_written, "{case}");
        assert_eq!(o.redo_or_retry, d.redo_or_retry, "{case}");
        assert_eq!(o.redo, d.redo, "{case}");
        assert_eq!(o.other_hooks.len(), d.other_hooks.len(), "{case}");
        for (a, b) in o.other_hooks.iter().zip(d.other_hooks) {
            assert_eq!(a.name, b.name);
            assert_eq!(a.reads, b.reads);
            let same = match (&a.usage, b.usage) {
                (OwnedOtherUse::Hook(x), OtherUse::Hook(y))
                | (OwnedOtherUse::NotPointed(x), OtherUse::NotPointed(y)) => {
                    x == y
                }
                _ => false,
            };
            assert!(same, "{case} {}", a.name);
        }
    }
}
