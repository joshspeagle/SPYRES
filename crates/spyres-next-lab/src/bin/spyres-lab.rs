// SPDX-License-Identifier: GPL-3.0-or-later
//! `spyres-lab`: command-line entry for `v0.3.0` experiments (`#2205`).
//!
//! ```text
//! spyres-lab ledger register <request.json | inline JSON> [--ledger PATH]
//! spyres-lab ledger summary [--ledger PATH]
//! spyres-lab ledger validate [--ledger PATH]
//! spyres-lab time noop [--steps N] [--rejections K] [--repeats R] ...
//! spyres-lab toy run|converge --mass M --out DIR ...
//! spyres-lab scoreboard --manifest PATH --mesa-dir PATH [options]
//! ```
//!
//! The ledger path defaults to `$SPYRES_LAB_LEDGER`, then
//! `spyres-exp-ledger.jsonl` in the current directory. Exit status is 0 on
//! success, 1 when `validate` finds problems or `register` is refused, and
//! 2 for usage or I/O errors.

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use spyres_next_lab::json::Value;
use spyres_next_lab::ledger::{
    resolve_path, utc_now, Ledger, LedgerError, Registration,
};

const USAGE: &str = "usage:
  spyres-lab ledger register <request.json | inline JSON> [--ledger PATH]
  spyres-lab ledger summary [--ledger PATH]
  spyres-lab ledger validate [--ledger PATH]
  spyres-lab time noop [--steps N] [--rejections K] [--repeats R] \
[--policy exact|fast] [--ledger PATH] [--json-out PATH]
  spyres-lab toy run|converge --mass M --out DIR [options]
  spyres-lab scoreboard --manifest PATH --mesa-dir PATH [--tdc] \
[--captures-dir PATH] [--allowed-cases PATH] [--declarations-json PATH] \
[--runs-dir PATH] [--include-unlisted] [--git-rev REV] [--json-out PATH] \
[--md-out PATH]
  spyres-lab declare-replacements <case_dir> [--out PATH]
  spyres-lab declare-replacements --all-mesa <mesa_dir> --out-dir <dir>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("spyres-lab: {msg}");
            ExitCode::from(2)
        }
    }
}

/// Splits `--ledger PATH` out of `args`, returning the rest.
fn take_ledger(
    args: &[String],
) -> Result<(Option<PathBuf>, Vec<&str>), String> {
    let mut ledger = None;
    let mut rest = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        if a == "--ledger" {
            let p = it.next().ok_or("`--ledger` needs a path")?;
            ledger = Some(PathBuf::from(p));
        } else if let Some(p) = a.strip_prefix("--ledger=") {
            ledger = Some(PathBuf::from(p));
        } else if a.starts_with("--") {
            return Err(format!("unknown option `{a}`\n{USAGE}"));
        } else {
            rest.push(a.as_str());
        }
    }
    Ok((ledger, rest))
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let Some(first) = args.first() else {
        println!("spyres-lab {}\n{USAGE}", spyres_next_lab::LAB_VERSION);
        return Ok(ExitCode::SUCCESS);
    };
    if first == "--version" {
        println!("spyres-lab {}", spyres_next_lab::LAB_VERSION);
        return Ok(ExitCode::SUCCESS);
    }
    if first == "time" {
        return spyres_next_lab::time_cmd::run(&args[1..]).map(ExitCode::from);
    }
    if first == "toy" {
        return spyres_next_lab::toy_cmd::run(&args[1..]).map(ExitCode::from);
    }
    if first == "scoreboard" {
        return spyres_next_lab::scoreboard_cmd::run(&args[1..])
            .map(ExitCode::from);
    }
    if first == "declare-replacements" {
        return declare_replacements(&args[1..]);
    }
    if first != "ledger" {
        return Err(format!("unknown command `{first}`\n{USAGE}"));
    }
    let (ledger_arg, rest) = take_ledger(&args[1..])?;
    let ledger = Ledger::new(resolve_path(ledger_arg.as_deref()));
    match rest.as_slice() {
        ["register", request] => register(&ledger, request),
        ["summary"] => {
            let s = ledger
                .summary()
                .map_err(|e| format!("{}: {e}", ledger.path().display()))?;
            print!("{}", s.render());
            Ok(ExitCode::SUCCESS)
        }
        ["validate"] => {
            let s = ledger
                .summary()
                .map_err(|e| format!("{}: {e}", ledger.path().display()))?;
            for p in &s.problems {
                println!("line {}: {}", p.line, p.message);
            }
            if s.problems.is_empty() {
                println!("ok: {} rows, no problems", s.rows);
                Ok(ExitCode::SUCCESS)
            } else {
                println!("{} rows, {} problems", s.rows, s.problems.len());
                Ok(ExitCode::from(1))
            }
        }
        _ => Err(USAGE.to_owned()),
    }
}

fn collect_case_replacements(
    case_dir: &std::path::Path,
) -> Vec<spyres_next_lab::intake::levels::DeclaredReplacement> {
    use spyres_next_lab::intake::{levels, read, read_all};
    let types = read::member_types();
    let mut entries = Vec::new();
    let Ok(rd) = std::fs::read_dir(case_dir) else {
        return entries;
    };
    let mut files: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|x| x.path()))
        .filter(|p| {
            p.is_file()
                && p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                    n == "inlist"
                        || n.starts_with("inlist_")
                        || n == "inlist1"
                        || n == "inlist2"
                })
        })
        .collect();
    files.sort();
    for path in files {
        let hname = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_owned();
        if let Ok((raw_entries, _)) = read_all(&path, &types) {
            for f in levels::find_replacements(&raw_entries) {
                if f.severity == levels::Severity::Error {
                    entries.push(levels::DeclaredReplacement::from_finding(
                        &hname, &f,
                    ));
                }
            }
        }
        for f in levels::scan_extra_groups(&path) {
            if f.severity == levels::Severity::Error {
                entries.push(levels::DeclaredReplacement::from_finding(
                    &hname, &f,
                ));
            }
        }
    }
    entries.sort();
    entries.dedup();
    entries
}

fn declare_replacements(args: &[String]) -> Result<ExitCode, String> {
    use spyres_next_lab::intake::levels::format_replacement_declaration;
    let mut all_mesa: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut out_file: Option<PathBuf> = None;
    let mut positional: Vec<&str> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--all-mesa" => {
                all_mesa = Some(PathBuf::from(
                    it.next().ok_or("--all-mesa needs a path")?,
                ));
            }
            "--out-dir" => {
                out_dir = Some(PathBuf::from(
                    it.next().ok_or("--out-dir needs a path")?,
                ));
            }
            "--out" => {
                out_file =
                    Some(PathBuf::from(it.next().ok_or("--out needs a path")?));
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option `{other}`\n{USAGE}"));
            }
            other => positional.push(other),
        }
    }
    if let Some(mesa_dir) = all_mesa {
        let dest = out_dir.ok_or("--all-mesa requires --out-dir <dir>")?;
        let mut written = 0usize;
        let mut total_entries = 0usize;
        for suite in ["star", "binary", "astero"] {
            let suite_dir = mesa_dir.join(suite).join("test_suite");
            let Ok(rd) = std::fs::read_dir(&suite_dir) else {
                continue;
            };
            let mut cases: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|x| x.path()))
                .filter(|p| p.is_dir())
                .collect();
            cases.sort();
            for cdir in cases {
                let Some(case_name) = cdir.file_name().and_then(|s| s.to_str())
                else {
                    continue;
                };
                let entries = collect_case_replacements(&cdir);
                if entries.is_empty() {
                    continue;
                }
                let out_path =
                    dest.join(suite).join(format!("{case_name}.toml"));
                if let Some(parent) = out_path.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| format!("{}: {e}", parent.display()))?;
                }
                let text = format_replacement_declaration(&entries);
                std::fs::write(&out_path, text)
                    .map_err(|e| format!("{}: {e}", out_path.display()))?;
                total_entries += entries.len();
                written += 1;
            }
        }
        println!(
            "wrote {written} declaration file(s) ({total_entries} replacement(s)) under {}",
            dest.display()
        );
        return Ok(ExitCode::SUCCESS);
    }
    if positional.len() != 1 {
        return Err(USAGE.to_owned());
    }
    let case_dir = PathBuf::from(positional[0]);
    let entries = collect_case_replacements(&case_dir);
    let out_path =
        out_file.unwrap_or_else(|| case_dir.join("spyres_replacements.toml"));
    let text = format_replacement_declaration(&entries);
    std::fs::write(&out_path, text)
        .map_err(|e| format!("{}: {e}", out_path.display()))?;
    println!(
        "wrote {} ({} replacement(s))",
        out_path.display(),
        entries.len()
    );
    Ok(ExitCode::SUCCESS)
}

fn register(ledger: &Ledger, request: &str) -> Result<ExitCode, String> {
    let text = if request.trim_start().starts_with('{') {
        request.to_owned()
    } else {
        std::fs::read_to_string(request)
            .map_err(|e| format!("{request}: {e}"))?
    };
    let value = Value::parse(&text)
        .map_err(|e| format!("registration request: {e}"))?;
    let reg = match Registration::from_request(&value, &utc_now()) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("spyres-lab: registration refused: {e}");
            return Ok(ExitCode::from(1));
        }
    };
    match ledger.register(&reg) {
        Ok(hash) => {
            println!(
                "registered {} at {} with hash {hash}",
                reg.experiment, reg.registered_at
            );
            Ok(ExitCode::SUCCESS)
        }
        Err(LedgerError::Invalid(e)) => {
            eprintln!("spyres-lab: registration refused: {e}");
            Ok(ExitCode::from(1))
        }
        Err(LedgerError::Io(e)) => {
            Err(format!("{}: {e}", ledger.path().display()))
        }
    }
}
