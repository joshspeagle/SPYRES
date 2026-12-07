// SPDX-License-Identifier: GPL-3.0-or-later
//! State replay of a MESA 26.4.1 capture made by `state_patch.py`.
//!
//! Usage: `spyres-replay-state <capture> [--flip-input <field>]
//! [--flip-output <field>] [--drop <field>] [--extra-write-calls <n>]
//! [--from-exit <field|*>]... [--read-probe <calls>]
//! [--scorecard <tsv> [--label <capture label>]] [--map]`.
//!
//! Prints, per wrapped routine, the calls replayed and identical, every
//! written field with its tallies and first difference, the fields not
//! compared or not hydrated, and the Rust storages the call changed that
//! are not compared outputs. `--scorecard` appends one line per routine
//! to a tab-separated file (header written when the file is new), labelled
//! with `--label` or the capture's file name. Exit status 0 when at least
//! one call was replayed and every call of every routine is identical (at
//! least one exit field compared, every exit field compared or a named
//! exclusion, and equal); 1 when no call was replayed, a call is partial,
//! differing or both-failed, a record is unpaired, a routine has no
//! binding, or a diagnostic control (`--flip-input`, `--flip-output`,
//! `--drop`, `--from-exit`) is set; 2 for a malformed capture (including
//! a record whose tag no `SCHEMA` line declared) or bad usage, and for
//! `--scorecard` with a diagnostic control.

#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Write};
use std::path::Path;
use std::process::ExitCode;

use spyres_replay_state::{
    replay, scorecard_tsv, Controls, FamilyReport, FIELD_MAP, SCORECARD_HEADER,
    UNMAPPED,
};

/// Parsed command line.
#[derive(Default)]
struct Args {
    ctl: Controls,
    path: Option<String>,
    scorecard: Option<String>,
    label: Option<String>,
    map: bool,
}

/// Parses the command line; a missing option value, a count that does
/// not parse or a second capture path is an error.
fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        ctl: Controls {
            extra_write_calls: 3,
            ..Controls::default()
        },
        ..Args::default()
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let takes_value = matches!(
            a.as_str(),
            "--flip-input"
                | "--flip-output"
                | "--drop"
                | "--scorecard"
                | "--label"
                | "--from-exit"
                | "--read-probe"
                | "--extra-write-calls"
        );
        let value = if takes_value {
            it.next()
                .cloned()
                .ok_or_else(|| format!("{a} needs a value"))?
        } else {
            String::new()
        };
        let count = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("{a}: {value} is not a count"))
        };
        match a.as_str() {
            "--flip-input" => out.ctl.flip_input = Some(value),
            "--flip-output" => out.ctl.flip_output = Some(value),
            "--drop" => out.ctl.drop = Some(value),
            "--scorecard" => out.scorecard = Some(value),
            "--label" => out.label = Some(value),
            "--from-exit" => out.ctl.from_exit.push(value),
            "--read-probe" => out.ctl.read_probe_calls = count()?,
            "--extra-write-calls" => out.ctl.extra_write_calls = count()?,
            "--map" => out.map = true,
            p if out.path.is_none() => out.path = Some(p.to_string()),
            other => return Err(format!("unexpected argument {other}")),
        }
    }
    Ok(out)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Args {
        ctl,
        path,
        scorecard,
        label,
        map,
    } = match parse_args(&args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    if map {
        for f in FIELD_MAP {
            println!("{:<28} -> {:<36} ({})", f.mesa, f.rust, f.how);
        }
        for (n, w) in UNMAPPED {
            println!("{n:<28} -- {w}");
        }
        return ExitCode::SUCCESS;
    }
    let Some(path) = path else {
        eprintln!("usage: spyres-replay-state <capture> [options]");
        return ExitCode::from(2);
    };
    if ctl.is_diagnostic() && scorecard.is_some() {
        eprintln!("--scorecard takes no diagnostic control");
        return ExitCode::from(2);
    }
    let file = match File::open(&path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("{path}: {e}");
            return ExitCode::from(2);
        }
    };
    let rep = match replay(BufReader::new(file), &ctl) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{path}: {e}");
            return ExitCode::from(2);
        }
    };
    if let Some(tsv) = &scorecard {
        let label = label.clone().unwrap_or_else(|| {
            Path::new(&path)
                .file_name()
                .map_or_else(|| path.clone(), |n| n.to_string_lossy().into())
        });
        if let Err(e) = append_scorecard(tsv, &scorecard_tsv(&rep, &label)) {
            eprintln!("{tsv}: {e}");
            return ExitCode::from(2);
        }
    }
    let mut all = true;
    let mut calls = 0;
    println!("bytes by record tag:");
    for (t, b) in &rep.bytes_by_tag {
        println!("  {t:<24} {b:>12} bytes");
    }
    for (t, n) in &rep.ignored_tags {
        println!("  ignored: {t:<24} {n:>12} lines");
    }
    for (fam, n) in &rep.unbound {
        all = false;
        println!("{fam}: {n} calls without a binding (skipped)");
    }
    for (fam, f) in &rep.families {
        all &= f.identical == f.calls && f.unpaired == 0;
        calls += f.calls;
        print_family(fam, f);
    }
    let verdict = if ctl.is_diagnostic() {
        "diagnostic (a control changed the hydration or the comparison)"
    } else if calls == 0 {
        "nothing replayed"
    } else if all {
        "every call identical"
    } else {
        "not every call identical"
    };
    println!("\nverdict: {verdict}");
    if all && calls > 0 && !ctl.is_diagnostic() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Prints one routine's tallies, first differences and coverage.
fn print_family(fam: &str, f: &FamilyReport) {
    println!(
        "\n{fam}: {} calls, {} identical, {} partial, {} differing, {} both \
         failed, {} Rust errors, {} Rust Ok where MESA failed, {} MESA ierr, \
         {} unpaired",
        f.calls,
        f.identical,
        f.partial,
        f.differing(),
        f.both_failed,
        f.rust_errors,
        f.rust_ok_mesa_failed,
        f.mesa_ierr,
        f.unpaired
    );
    if let Some(e) = &f.first_error {
        println!("  first failure disagreement: {e}");
    }
    if f.probed_calls > 0 {
        println!(
            "  read probe ({} calls): Rust reads of unhydrated storage {:?}",
            f.probed_calls, f.unhydrated_reads
        );
    }
    if !f.unrepresentable_entries.is_empty() {
        println!(
            "  written outputs with an entry value the Rust type cannot hold \
             (started as the marker): {:?}",
            f.unrepresentable_entries
        );
    }
    if !f.lost_lanes.is_empty() {
        println!(
            "  entry values with a dropped nonzero lane: {:?}",
            f.lost_lanes
        );
    }
    if f.compare_errors > 0 {
        println!(
            "  {} exit values not comparable; first: {}",
            f.compare_errors,
            f.first_compare_error.as_deref().unwrap_or("")
        );
    }
    if f.hydrate_errors > 0 {
        println!(
            "  {} calls with a hydration error; first: {}",
            f.hydrate_errors,
            f.first_hydrate_error.as_deref().unwrap_or("")
        );
    }
    for (name, t) in &f.fields {
        print!(
            "  {name:<26} compared {:>7} differ {:>7} unwritten {:>7} poison-read {:>7}",
            t.compared, t.differ, t.unwritten, t.poisoned
        );
        if let Some(x) = &t.first {
            print!(
                "  first line {} (model, iter, k) {:?} elem {}: MESA {:016X} Rust {:016X}",
                x.line, x.at, x.elem, x.mesa, x.rust
            );
        }
        println!();
    }
    println!(
        "  written, not compared (calls; makes a call partial): {:?}",
        f.not_compared
    );
    println!("  excluded on purpose: {:?}", f.excluded);
    println!("  not hydrated (no counterpart): {:?}", f.not_hydrated);
    println!("  Rust-only writes (first calls): {:?}", f.extra_writes);
}

/// Appends `lines` to the scorecard at `tsv`, writing the header first
/// when the file does not exist yet.
fn append_scorecard(tsv: &str, lines: &str) -> std::io::Result<()> {
    let new = !Path::new(tsv).exists();
    let mut f = OpenOptions::new().create(true).append(true).open(tsv)?;
    if new {
        writeln!(f, "{SCORECARD_HEADER}")?;
    }
    f.write_all(lines.as_bytes())
}
