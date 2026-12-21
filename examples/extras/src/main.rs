// SPDX-License-Identifier: GPL-3.0-or-later
//! Static-dispatch CLI runner for `examples/extras/` (`#1833`).

#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use spyres_examples_extras::{
    dispatch_astero_handler, dispatch_binary_handler, dispatch_star_handler,
    ExtrasDispatchRequest, LINKED_ASTERO_HANDLERS, LINKED_BINARY_HANDLERS,
    LINKED_STAR_HANDLERS,
};
use spyres_runner::run_test_suite_case_with_run_record;
use spyres_star::{InlistLoadOptions, StarLogsOptions};

fn usage() -> &'static str {
    "usage:\n  spyres-examples-extras --list-handlers\n  \
     spyres-examples-extras --suite <star|binary|astero> \
     --language <none|rust|python> [--handler <name>] [--status <status>] \
     [--case-dir <path> --output-dir <path>]"
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut list_only = false;
    let mut suite: Option<String> = None;
    let mut language: Option<String> = None;
    let mut handler: Option<String> = None;
    let mut status: Option<String> = None;
    let mut case_dir: Option<PathBuf> = None;
    let mut output_dir: Option<PathBuf> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list-handlers" => list_only = true,
            "--suite" => suite = Some(args.next().ok_or(usage())?),
            "--language" => language = Some(args.next().ok_or(usage())?),
            "--handler" => handler = Some(args.next().ok_or(usage())?),
            "--status" => status = Some(args.next().ok_or(usage())?),
            "--case-dir" => {
                case_dir = Some(PathBuf::from(args.next().ok_or(usage())?));
            }
            "--output-dir" => {
                output_dir = Some(PathBuf::from(args.next().ok_or(usage())?));
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            other => {
                return Err(format!("unknown argument '{other}'\n{}", usage()));
            }
        }
    }

    if list_only {
        println!("star: [{}]", LINKED_STAR_HANDLERS.join(", "));
        println!("binary: [{}]", LINKED_BINARY_HANDLERS.join(", "));
        println!("astero: [{}]", LINKED_ASTERO_HANDLERS.join(", "));
        return Ok(());
    }

    let suite = suite.ok_or_else(|| format!("missing --suite\n{}", usage()))?;
    let language =
        language.ok_or_else(|| format!("missing --language\n{}", usage()))?;
    let req = ExtrasDispatchRequest {
        config_path: "<cli>",
        table_name: "[extras]",
        language: &language,
        handler: handler.as_deref(),
        status: status.as_deref(),
        fortran_source: None,
        detected_hooks: &[],
        stub_path: None,
    };

    match suite.as_str() {
        "star" => {
            let mut extras =
                dispatch_star_handler(&req).map_err(|e| e.to_string())?;
            if let (Some(cdir), Some(odir)) = (case_dir, output_dir) {
                let logs_opts = StarLogsOptions {
                    output_root: Some(odir.as_path()),
                    explicit_history_file: None,
                    history_interval_override: None,
                    write_profiles_override: Some(false),
                };
                let (rep, _rec) = run_test_suite_case_with_run_record(
                    cdir.as_path(),
                    false,
                    None,
                    false,
                    logs_opts,
                    InlistLoadOptions::default(),
                    extras.as_mut(),
                )
                .map_err(|e| e.to_string())?;
                println!(
                    "case={} steps={} termination={} passed={}",
                    rep.case_name,
                    rep.total_steps,
                    rep.termination_code,
                    rep.passed
                );
            }
            Ok(())
        }
        "binary" => {
            let _extras =
                dispatch_binary_handler(&req).map_err(|e| e.to_string())?;
            Ok(())
        }
        "astero" => {
            let _extras =
                dispatch_astero_handler(&req).map_err(|e| e.to_string())?;
            Ok(())
        }
        other => Err(format!(
            "unknown --suite '{other}'; expected star, binary, or astero"
        )),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            ExitCode::FAILURE
        }
    }
}
