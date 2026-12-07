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
//! with `--label` or the capture's file name. Exit
//! status 0 when every call is identical,
//! 1 otherwise, 2 for a malformed capture or bad usage.

#![forbid(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Write};
use std::path::Path;
use std::process::ExitCode;

use spyres_replay_state::{
    replay, scorecard_tsv, Controls, FamilyReport, FIELD_MAP, SCORECARD_HEADER,
    UNMAPPED,
};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut ctl = Controls {
        extra_write_calls: 3,
        ..Controls::default()
    };
    let mut path = None;
    let mut scorecard = None;
    let mut label = None;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--flip-input" => ctl.flip_input = it.next().cloned(),
            "--flip-output" => ctl.flip_output = it.next().cloned(),
            "--drop" => ctl.drop = it.next().cloned(),
            "--scorecard" => scorecard = it.next().cloned(),
            "--label" => label = it.next().cloned(),
            "--from-exit" => ctl.from_exit.extend(it.next().cloned()),
            "--read-probe" => {
                ctl.read_probe_calls =
                    it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--extra-write-calls" => {
                ctl.extra_write_calls =
                    it.next().and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--map" => {
                for f in FIELD_MAP {
                    println!("{:<28} -> {:<36} ({})", f.mesa, f.rust, f.how);
                }
                for (n, w) in UNMAPPED {
                    println!("{n:<28} -- {w}");
                }
                return ExitCode::SUCCESS;
            }
            p if path.is_none() => path = Some(p.to_string()),
            other => {
                eprintln!("unexpected argument {other}");
                return ExitCode::from(2);
            }
        }
    }
    let Some(path) = path else {
        eprintln!("usage: spyres-replay-state <capture> [options]");
        return ExitCode::from(2);
    };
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
    println!("bytes by record tag:");
    for (t, b) in &rep.bytes_by_tag {
        println!("  {t:<24} {b:>12} bytes");
    }
    for (fam, n) in &rep.unbound {
        println!("{fam}: {n} calls without a binding (skipped)");
    }
    for (fam, f) in &rep.families {
        all &= f.identical == f.calls && f.unpaired == 0;
        print_family(fam, f);
    }
    if all {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Prints one routine's tallies, first differences and coverage.
fn print_family(fam: &str, f: &FamilyReport) {
    println!(
        "\n{fam}: {} calls, {} identical, {} Rust errors, {} MESA ierr, {} unpaired",
        f.calls, f.identical, f.rust_errors, f.mesa_ierr, f.unpaired
    );
    if let Some(e) = &f.first_error {
        println!("  first error: {e}");
    }
    if f.probed_calls > 0 {
        println!(
            "  read probe ({} calls): Rust reads of unhydrated storage {:?}",
            f.probed_calls, f.unhydrated_reads
        );
    }
    if !f.lost_lanes.is_empty() {
        println!(
            "  entry values with a dropped nonzero lane: {:?}",
            f.lost_lanes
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
    println!("  not compared (no counterpart): {:?}", f.not_compared);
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
