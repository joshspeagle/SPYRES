// SPDX-License-Identifier: GPL-3.0-or-later
//! Command-line replay and comparison of MESA 26.4.1 captures (`#552`).
//!
//! Usage:
//!
//! - `spyres-replay <capture> [--probes <toml>] [--all-diffs]`: replays
//!   every kernel record (`TDC`, `MLT`, `EOS`, or families declared in
//!   `--probes`) of a MESA capture through the `SPYRES` ports. Prints, per
//!   family, the calls replayed and identical, per-output tallies with their
//!   largest ulp distance, every differing component of the first differing
//!   call in file order, and the earliest differing call.
//! - `spyres-replay compare <MESA capture> <SPYRES capture> [--probes <toml>]
//!   [--all-diffs]`: matches the records of a MESA capture with those
//!   `SPYRES`'s tap wrote for the same case and compares every common field bit
//!   for bit. Prints per-family match counts, per-field tallies with the
//!   earliest differing call of each field, and every differing field of the
//!   earliest differing call.
//! - `spyres-replay check <capture> [--probes <toml>]`: validates capture
//!   syntax, `SCHEMA` declarations, and `CONFIG` blocks without invoking
//!   kernels.
//! - `spyres-replay probes [--probes <toml>]`: prints declared probe families
//!   from the built-in manifest or `--probes <toml>`.
//!
//! Exit status: 0 when everything is identical (or checks pass), 1 on any
//! difference or check issue, 2 on a malformed capture or bad usage.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::process::ExitCode;

use spyres_replay::argdiff::{
    compare_captures, compare_captures_with, ArgDiffSummary, CompareConfig,
    RecordDiff,
};
use spyres_replay::compare::CallDiff;
use spyres_replay::registry::ReplayRegistry;
use spyres_replay::spec::{FamilyKind, ProbeManifest};

fn open(path: &str) -> Result<BufReader<File>, ExitCode> {
    File::open(path).map(BufReader::new).map_err(|e| {
        eprintln!("cannot open {path}: {e}");
        ExitCode::from(2)
    })
}

fn print_diff(diff: &CallDiff, all: bool) {
    for d in &diff.discrete {
        println!("    {d}");
    }
    let shown = if all { diff.mismatches.len() } else { 12 };
    for m in diff.mismatches.iter().take(shown) {
        println!("    {}", m.describe());
    }
    if diff.mismatches.len() > shown {
        println!(
            "    ... {} more components (--all-diffs)",
            diff.mismatches.len() - shown
        );
    }
}

fn load_manifest(
    probes: Option<&str>,
) -> Result<Option<ProbeManifest>, ExitCode> {
    let Some(path) = probes else {
        return Ok(None);
    };
    ProbeManifest::from_file(Path::new(path))
        .map(Some)
        .map_err(|e| {
            eprintln!("{e}");
            ExitCode::from(2)
        })
}

fn run_replay(path: &str, all: bool, probes: Option<&str>) -> ExitCode {
    let reader = match open(path) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let manifest = match load_manifest(probes) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let summary = match manifest {
        Some(m) => spyres_replay::replay_with_manifest(reader, m),
        None => spyres_replay::replay(reader),
    };
    let summary = match summary {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    for h in &summary.header {
        println!("# {h}");
    }
    for (family, f) in &summary.families {
        println!(
            "{family}: {} calls replayed, {} identical, {} differ, {} not replayed",
            f.calls,
            f.identical,
            f.calls - f.identical,
            f.not_replayed.len()
        );
        for (field, t) in &f.fields {
            println!(
                "  {field}: val differs in {} calls (max {} ulp), \
                 partials differ in {} calls (max {} ulp)",
                t.val_calls, t.val_max_ulp, t.d1_calls, t.d1_max_ulp
            );
        }
        for (field, n) in &f.discrete {
            println!("  {field}: differs in {n} calls");
        }
        if let Some((ctx, diff)) = &f.first {
            println!("  first differing call: {ctx}");
            print_diff(diff, all);
        }
        if let Some((_, ctx)) = &f.earliest {
            println!("  earliest differing call: {ctx}");
        }
        for nr in f.not_replayed.iter().take(5) {
            println!("  not replayed: {nr}");
        }
    }
    if summary.argument_records > 0 {
        let names = if summary.argument_families.is_empty() {
            "GETR".to_string()
        } else {
            summary
                .argument_families
                .keys()
                .cloned()
                .collect::<Vec<_>>()
                .join(", ")
        };
        println!(
            "{} argument records ({names}) not replayed; compare them with \
             `spyres-replay compare`",
            summary.argument_records
        );
    }
    for (fam, n) in &summary.unimplemented_families {
        println!(
            "{fam}: {n} records (declared kernel has no Rust handler yet)"
        );
    }
    if summary.all_identical() {
        println!("all replayed calls identical");
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_compare(
    mesa: &str,
    flex: &str,
    all: bool,
    probes: Option<&str>,
) -> ExitCode {
    let (a, b) = match (open(mesa), open(flex)) {
        (Ok(a), Ok(b)) => (a, b),
        (Err(code), _) | (_, Err(code)) => return code,
    };
    let manifest = match load_manifest(probes) {
        Ok(m) => m,
        Err(code) => return code,
    };
    let s = match manifest {
        Some(m) => compare_captures_with(a, b, &CompareConfig::new(m)),
        None => compare_captures(a, b),
    };
    let s = match s {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    print_compare_summary(&s, all);
    if s.all_identical() {
        println!("all matched calls identical");
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn print_compare_summary(s: &ArgDiffSummary, all: bool) {
    for h in &s.mesa_header {
        println!("# MESA: {h}");
    }
    for h in &s.spyres_header {
        println!("# SPYRES: {h}");
    }
    for (family, f) in &s.families {
        println!(
            "{family}: {} matched calls, {} identical, {} differ; \
             {} only in MESA, {} only in SPYRES",
            f.matched,
            f.identical,
            f.matched - f.identical,
            f.mesa_only.0,
            f.spyres_only.0
        );
        if f.beyond_window != (0, 0) {
            println!(
                "  outside the other side's window (not compared): {} MESA, \
                 {} SPYRES calls",
                f.beyond_window.0, f.beyond_window.1
            );
        }
        if let Some(c) = &f.mesa_only.1 {
            println!("  first only in MESA: {c}");
        }
        if let Some(c) = &f.spyres_only.1 {
            println!("  first only in SPYRES: {c}");
        }
    }
    for n in &s.sweep_notes {
        println!("call counts differ: {n}");
    }
    if s.signed_zero_calls > 0 {
        println!(
            "{} matched calls identical except for the sign of zero \
             components (+0.0 against -0.0; counted as identical)",
            s.signed_zero_calls
        );
    }
    for o in &s.one_sided_fields {
        println!("field written by one side only: {o}");
    }
    for (u, n) in &s.unavailable {
        println!("field not available: {u} in {n} calls");
    }
    if !s.fields.is_empty() {
        println!(
            "differing fields (calls with the value differing / with only \
             partials differing; earliest call):"
        );
    }
    for (field, st) in &s.fields {
        println!(
            "  {field}: value {} (max {} ulp), partials only {}",
            st.val_calls, st.val_max_ulp, st.d1_calls
        );
        if let Some((_, c, d)) = &st.earliest {
            println!("    earliest at {c}: {d}");
        }
    }
    if let Some((
        _,
        c,
        RecordDiff {
            diff,
            unavailable,
            signed_zero,
        },
    )) = &s.first
    {
        println!("earliest differing call: {c}");
        print_diff(diff, all);
        for u in unavailable {
            println!("    not available: {u}");
        }
        if *signed_zero > 0 {
            println!(
                "    (+ {signed_zero} components differing only in the sign \
                 of zero)"
            );
        }
    }
}

fn build_registry(probes: Option<&str>) -> Result<ReplayRegistry, ExitCode> {
    let mut reg = ReplayRegistry::builtin();
    if let Some(m) = load_manifest(probes)? {
        reg.register_manifest(m);
    }
    Ok(reg)
}

fn run_check(path: &str, probes: Option<&str>) -> ExitCode {
    let reader = match open(path) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let reg = match build_registry(probes) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let s = match reg.check(reader) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    for h in &s.header {
        println!("# {h}");
    }
    for (family, st) in &s.families {
        let kind = st.kind.map_or("unknown", FamilyKind::as_str);
        println!(
            "{family}: kind={kind}, handler={}, schema={}, configs={}, \
             records={}",
            if st.has_handler { "yes" } else { "no" },
            if st.schema_present { "yes" } else { "no" },
            st.config_count,
            st.records
        );
    }
    for issue in &s.issues {
        println!("issue: {issue}");
    }
    if s.is_ok() {
        println!("capture check passed");
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

fn run_probes(probes: Option<&str>) -> ExitCode {
    let reg = match build_registry(probes) {
        Ok(r) => r,
        Err(code) => return code,
    };
    let m = reg.manifest();
    println!(
        "manifest version={} marker={} key_fields={}",
        m.version,
        m.marker,
        m.default_key_fields.join(",")
    );
    for (name, spec) in &m.families {
        let outs: Vec<&str> =
            spec.output_fields().map(|f| f.name.as_str()).collect();
        let cfg_count =
            spec.config.as_ref().map_or(0, |c| c.expected_names().len());
        println!(
            "{name}: kind={} rank={} handler={} keys={} fields={} \
             outputs={} config_controls={}",
            spec.kind.as_str(),
            spec.rank,
            if reg.has_handler(name) { "yes" } else { "no" },
            spec.key_fields.join(","),
            spec.fields.len(),
            outs.len(),
            cfg_count
        );
    }
    ExitCode::SUCCESS
}

fn usage() -> ExitCode {
    eprintln!(
        "usage: spyres-replay <capture> [--probes <toml>] [--all-diffs]\n       \
         spyres-replay compare <MESA capture> <SPYRES capture> \
         [--probes <toml>] [--all-diffs]\n       \
         spyres-replay check <capture> [--probes <toml>]\n       \
         spyres-replay probes [--probes <toml>]"
    );
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    let mut all = false;
    let mut probes: Option<String> = None;
    let mut pos: Vec<String> = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        let arg = &raw_args[i];
        if arg == "--all-diffs" {
            all = true;
        } else if arg == "--probes" {
            i += 1;
            let Some(val) = raw_args.get(i) else {
                eprintln!("--probes requires a path");
                return usage();
            };
            probes = Some(val.clone());
        } else if let Some(val) = arg.strip_prefix("--probes=") {
            probes = Some(val.to_string());
        } else if arg.starts_with("--") {
            eprintln!("unknown option: {arg}");
            return usage();
        } else {
            pos.push(arg.clone());
        }
        i += 1;
    }
    let pos_refs: Vec<&str> = pos.iter().map(String::as_str).collect();
    match pos_refs.as_slice() {
        ["probes"] => run_probes(probes.as_deref()),
        ["check", path] => run_check(path, probes.as_deref()),
        ["compare", mesa, flex] => {
            run_compare(mesa, flex, all, probes.as_deref())
        }
        [path] => run_replay(path, all, probes.as_deref()),
        _ => usage(),
    }
}
