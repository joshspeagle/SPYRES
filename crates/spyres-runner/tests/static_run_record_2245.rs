// SPDX-License-Identifier: GPL-3.0-or-later
//! Load-time run records of direct runs (`#2234`) against the MESA `26.4.1`
//! test-suite inlists they were read from (`#2245`).
//!
//! Every recorded inlist assignment must point at a line of the named MESA
//! inlist that assigns the same control, and a single-token value on that
//! line must equal the recorded value (Fortran literal rules: `d` exponent,
//! `.true.`/`T`, quoted strings). Each include-chain hop must point at a
//! line that sets its `read_extra_<namelist>_inlist(i)` slot. For one case every
//! assignment of the included inlist must be recorded at its line.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_runner::{config_static_run_record, direct_static_run_record};
use spyres_schema::run_record::{JsonValue, RunRecord};
use spyres_star::controls::StarError;
use spyres_star::inlist::config_v1::ConfigLoadOptions;
use spyres_star::inlist::parser::InlistLoadOptions;

fn suite_dir(suite: &str) -> Option<PathBuf> {
    spyres_utils::require_mesa_test_input_path(&format!("{suite}/test_suite"))
}

/// Cases listed by `do_one` in upstream's `do1_test_source` for a suite.
fn listed_cases(dir: &Path) -> Vec<String> {
    let text = std::fs::read_to_string(dir.join("do1_test_source"))
        .expect("read do1_test_source");
    text.lines()
        .filter_map(|l| l.trim().strip_prefix("do_one "))
        .filter_map(|rest| rest.split_whitespace().next())
        .map(str::to_owned)
        .collect()
}

/// The right-hand side of `line` when it assigns `key` (or an element or
/// section of it), compared case-insensitively with blanks ignored.
fn assigned_rhs<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let code = line.split('!').next().unwrap_or("");
    let (lhs, rhs) = code.split_once('=')?;
    let lhs: String = lhs
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect::<String>()
        .to_ascii_lowercase();
    let key = key.to_ascii_lowercase();
    let hit = lhs == key
        || lhs.strip_prefix(&key).is_some_and(|r| r.starts_with('('));
    hit.then_some(rhs)
}

/// Whether a single Fortran literal `rhs` equals `v`; `None` when `rhs` is
/// not a single literal (lists, repeat counts).
fn literal_matches(rhs: &str, v: &JsonValue) -> Option<bool> {
    let tok = rhs.trim().trim_end_matches(',').trim();
    if tok.is_empty() || tok.contains('*') {
        return None;
    }
    let unq = tok
        .strip_prefix('\'')
        .and_then(|t| t.strip_suffix('\''))
        .or_else(|| tok.strip_prefix('"').and_then(|t| t.strip_suffix('"')));
    if unq.is_none() && tok.contains(',') {
        return None;
    }
    let num = || tok.replace(['d', 'D'], "e").parse::<f64>().ok();
    Some(match v {
        JsonValue::String(s) => unq.is_some_and(|u| u.trim_end() == s),
        JsonValue::Bool(b) => {
            let t = tok.to_ascii_lowercase();
            let t = t.trim_start_matches('.');
            (t.starts_with('t') && *b) || (t.starts_with('f') && !*b)
        }
        JsonValue::Int(i) => tok.parse::<i64>().ok() == Some(*i),
        JsonValue::Uint(u) => tok.parse::<u64>().ok() == Some(*u),
        JsonValue::FloatBits(bits) => {
            num().is_some_and(|x| x.to_bits() == *bits)
        }
        _ => return None,
    })
}

/// The case file a record names. An astero case without an `inlist` is
/// staged with its first `rn` `do_one` inlist copied to `inlist`
/// (`spyres_runner::static_provenance`), so `inlist` maps back to that file.
fn case_file(case: &Path, file: &str) -> PathBuf {
    let direct = case.join(file);
    if direct.exists() || file != "inlist" {
        return direct;
    }
    let rn = std::fs::read_to_string(case.join("rn")).expect("read rn");
    let first = rn
        .lines()
        .filter_map(|l| l.trim().strip_prefix("do_one "))
        .find_map(|r| r.split_whitespace().next())
        .expect("a do_one line in rn");
    case.join(first)
}

/// Checks each hop `file:line -> read_extra_<nml>_inlist(i)` of a chain.
///
/// MESA consumes the global `read_extra_*` slots one at a time while it
/// recurses (`star/private/ctrls_io.f90:696-707` at `26.4.1`), so a slot set
/// in an outer file can be consumed by the loop of a file read inside it.
/// The hop then names the consuming file, while its line is where the slot
/// was set. The line must therefore assign the flag in one of the chain's
/// files.
fn check_include_chain(case: &Path, chain: &[String], what: &str) {
    let files: Vec<&str> = chain
        .iter()
        .filter_map(|h| h.split_once(':').map(|(f, _)| f))
        .collect();
    for hop in chain {
        let (loc, flag) = hop.split_once(" -> ").expect("hop format");
        let (_, m) = loc.rsplit_once(':').expect("file:line");
        let m: usize = m.parse().expect("hop line number");
        let sub = flag.split_once('(').map(|(_, s)| s.trim_end_matches(')'));
        let flag_key = flag.split('(').next().unwrap_or(flag);
        let found = files.iter().any(|f| {
            std::fs::read_to_string(case_file(case, f))
                .ok()
                .and_then(|t| t.lines().nth(m - 1).map(str::to_owned))
                .is_some_and(|src| {
                    let compact: String = src
                        .split('!')
                        .next()
                        .unwrap_or("")
                        .chars()
                        .filter(|c| !c.is_whitespace())
                        .collect::<String>()
                        .to_ascii_lowercase();
                    let want = format!(
                        "{}({})=",
                        flag_key.to_ascii_lowercase(),
                        sub.unwrap_or("")
                    );
                    compact.starts_with(&want)
                })
        });
        assert!(
            found,
            "{what}: include hop `{hop}` matches no line {m} of {files:?}"
        );
    }
}

/// Checks every inlist-assignment event of `rec` against the inlist lines
/// it cites; returns the number of values compared.
fn check_record(case: &Path, rec: &RunRecord, what: &str) -> usize {
    let mut compared = 0;
    for (pkey, entry) in &rec.provenance {
        let ctl = pkey.rsplit(':').next().unwrap_or(pkey);
        let ctl = ctl.split_once('.').map_or(ctl, |(_, c)| c);
        let key = ctl.split('(').next().unwrap_or(ctl);
        for ev in &entry.history {
            if ev.kind != "InlistAssignment" {
                continue;
            }
            let n = ev
                .line
                .unwrap_or_else(|| panic!("{what}: {pkey} event lacks a line"));
            let path = case_file(case, &ev.file);
            let text = std::fs::read_to_string(&path).unwrap_or_else(|e| {
                panic!("{what}: {pkey}: read {}: {e}", path.display())
            });
            let line = text.lines().nth(n - 1).unwrap_or_else(|| {
                panic!("{what}: {pkey}: {}:{n} past the end", ev.file)
            });
            let rhs = assigned_rhs(line, key).unwrap_or_else(|| {
                panic!("{what}: {pkey} recorded at {}:{n}: `{line}`", ev.file)
            });
            if let Some(ok) = literal_matches(rhs, &ev.value) {
                assert!(
                    ok,
                    "{what}: {pkey} = {:?}, but {}:{n} reads `{line}`",
                    ev.value, ev.file
                );
                compared += 1;
            }
            check_include_chain(
                case,
                &ev.include_chain,
                &format!("{what}: {pkey}"),
            );
        }
    }
    compared
}

#[test]
fn direct_static_records_match_the_mesa_inlist_lines_of_every_listed_case() {
    for suite in ["star", "binary", "astero"] {
        let Some(dir) = suite_dir(suite) else {
            return;
        };
        let cases = listed_cases(&dir);
        assert!(cases.len() >= 8, "{suite}: {} cases listed", cases.len());
        let (mut compared, mut run, mut absent) = (0, 0, Vec::new());
        for case in &cases {
            let case_dir = dir.join(case);
            if !case_dir.is_dir() {
                absent.push(case.clone());
                continue;
            }
            let rec = direct_static_run_record(
                suite,
                &case_dir,
                None,
                false,
                InlistLoadOptions::default(),
            )
            .unwrap_or_else(|e| panic!("{suite}/{case}: {e}"));
            assert!(rec.errors.is_empty(), "{suite}/{case}: {:?}", rec.errors);
            compared +=
                check_record(&case_dir, &rec, &format!("{suite}/{case}"));
            run += 1;
        }
        eprintln!(
            "{suite}: {run} cases, {compared} values compared, not in the \
             test inputs: {absent:?}"
        );
        assert!(compared >= 10 * run, "{suite}: {compared} compared");
    }
}

#[test]
fn direct_static_record_holds_every_assignment_of_an_included_inlist() {
    let Some(dir) = suite_dir("star") else {
        return;
    };
    let case = dir.join("1.3M_ms_high_Z");
    let rec = direct_static_run_record(
        "star",
        &case,
        Some("inlist_1.3M_ms_high_Z_header"),
        false,
        InlistLoadOptions::default(),
    )
    .expect("static record");
    let recorded: BTreeSet<usize> = rec
        .provenance
        .values()
        .flat_map(|e| e.history.iter())
        .filter(|h| h.kind == "InlistAssignment")
        .filter(|h| h.file == "inlist_1.3M_ms_high_Z")
        .filter_map(|h| h.line)
        .collect();
    let text = std::fs::read_to_string(case.join("inlist_1.3M_ms_high_Z"))
        .expect("read inlist");
    let mut section = String::new();
    let mut expected = BTreeSet::new();
    for (i, line) in text.lines().enumerate() {
        let code = line.split('!').next().unwrap_or("").trim();
        if let Some(name) = code.strip_prefix('&') {
            section = name.trim().to_ascii_lowercase();
        } else if code.contains('=')
            && matches!(
                section.as_str(),
                "star_job" | "eos" | "kap" | "controls"
            )
        {
            expected.insert(i + 1);
        }
    }
    assert!(expected.len() >= 25, "{} assignments", expected.len());
    assert_eq!(recorded, expected, "recorded lines vs assignment lines");
    assert_eq!(check_record(&case, &rec, "1.3M_ms_high_Z"), expected.len());
}

#[test]
fn static_records_reject_unknown_suites_and_unloadable_configs() {
    let dir = std::env::temp_dir();
    let opts = InlistLoadOptions::default();
    for r in [
        direct_static_run_record("planet", &dir, None, false, opts),
        config_static_run_record(
            "planet",
            &dir.join("x.toml"),
            &ConfigLoadOptions::default(),
        ),
    ] {
        match r {
            Err(StarError::InvalidInput(m)) => {
                assert!(m.contains("unknown suite 'planet'"), "{m}");
            }
            other => panic!("expected InvalidInput, got {other:?}"),
        }
    }
    for suite in ["star", "binary", "astero"] {
        let r = config_static_run_record(
            suite,
            &dir.join("spyres_2245_absent_config.toml"),
            &ConfigLoadOptions::default(),
        );
        assert!(
            matches!(r, Err(StarError::InvalidInput(_))),
            "{suite}: {r:?}"
        );
    }
}
