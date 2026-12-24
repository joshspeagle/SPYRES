// SPDX-License-Identifier: GPL-3.0-or-later
//! Static-dispatch CLI runner for `examples/extras/` (`#1833`, `#1835`).

#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use spyres_binary::{BinaryCaseRunReport, BinaryLogsOptions};
use spyres_examples_extras::{
    dispatch_astero_handler, dispatch_astero_handler_with_case_dir,
    dispatch_astero_star_extras, dispatch_binary_handler,
    dispatch_star_handler, ExtrasDispatchRequest, LINKED_ASTERO_HANDLERS,
    LINKED_BINARY_HANDLERS, LINKED_STAR_HANDLERS,
};
use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_runner::{
    run_astero_test_suite_case_with_run_record,
    run_binary_test_suite_case_with_run_record,
    run_test_suite_case_with_run_record,
};
use spyres_schema::run_record::{write_run_record_json, RunRecord};
use spyres_star::{CaseRunReport, InlistLoadOptions, StarLogsOptions};

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default, PartialEq, Eq)]
struct CliArgs {
    list_handlers: bool,
    list_handlers_json: bool,
    suite: Option<String>,
    language: Option<String>,
    handler: Option<String>,
    status: Option<String>,
    case_dir: Option<PathBuf>,
    out_target: Option<PathBuf>,
    single_history_file: bool,
    max_steps: Option<usize>,
    skip_optional: bool,
    respect_intervals: bool,
    write_profiles: bool,
    save_search_tracks: bool,
    numerics_mode: Option<NumericsMode>,
    allow_unsupported_controls: bool,
    run_record_path: Option<PathBuf>,
    report_json: Option<PathBuf>,
    show_help: bool,
}

fn usage() -> &'static str {
    "usage:\n  spyres-examples-extras --list-handlers\n  \
     spyres-examples-extras --list-handlers-json\n  \
     spyres-examples-extras --suite <star|binary|astero> \
     --language <none|rust|python> [--handler <name>] [--status <status>] \
     [--case-dir <path> --output-dir <path> | --out-target <path>] \
     [--single-history-file] [--max-steps <n>] [--skip-optional] \
     [--respect-intervals] [--write-profiles] [--save-search-tracks] \
     [--numerics-mode <strict|fast>] [--allow-unsupported-controls] \
     [--run-record-path <path>] [--report-json <path>]"
}

fn parse_next_value(
    args: &mut impl Iterator<Item = String>,
    flag: &str,
) -> Result<String, String> {
    args.next()
        .ok_or_else(|| format!("missing value for {flag}\n{}", usage()))
}

fn parse_args(
    raw_args: impl IntoIterator<Item = String>,
) -> Result<CliArgs, String> {
    let mut args = raw_args.into_iter();
    let mut cfg = CliArgs::default();

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--list-handlers" => cfg.list_handlers = true,
            "--list-handlers-json" => cfg.list_handlers_json = true,
            "--suite" => {
                cfg.suite = Some(parse_next_value(&mut args, "--suite")?);
            }
            "--language" => {
                cfg.language = Some(parse_next_value(&mut args, "--language")?);
            }
            "--handler" => {
                cfg.handler = Some(parse_next_value(&mut args, "--handler")?);
            }
            "--status" => {
                cfg.status = Some(parse_next_value(&mut args, "--status")?);
            }
            "--case-dir" => {
                let raw = parse_next_value(&mut args, "--case-dir")?;
                cfg.case_dir = Some(PathBuf::from(raw));
            }
            "--output-dir" | "--out-target" => {
                let raw = parse_next_value(&mut args, arg.as_str())?;
                cfg.out_target = Some(PathBuf::from(raw));
            }
            "--single-history-file" => cfg.single_history_file = true,
            "--max-steps" => {
                let raw = parse_next_value(&mut args, "--max-steps")?;
                let parsed = raw
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-steps '{raw}': {e}"))?;
                cfg.max_steps = Some(parsed);
            }
            "--skip-optional" => cfg.skip_optional = true,
            "--respect-intervals" => cfg.respect_intervals = true,
            "--write-profiles" => cfg.write_profiles = true,
            "--save-search-tracks" => cfg.save_search_tracks = true,
            "--numerics-mode" => {
                let raw = parse_next_value(&mut args, "--numerics-mode")?;
                let mode = raw.parse::<NumericsMode>().map_err(|e| {
                    format!("invalid --numerics-mode '{raw}': {e}")
                })?;
                cfg.numerics_mode = Some(mode);
            }
            "--allow-unsupported-controls" => {
                cfg.allow_unsupported_controls = true;
            }
            "--run-record-path" => {
                let raw = parse_next_value(&mut args, "--run-record-path")?;
                cfg.run_record_path = Some(PathBuf::from(raw));
            }
            "--report-json" => {
                let raw = parse_next_value(&mut args, "--report-json")?;
                cfg.report_json = Some(PathBuf::from(raw));
            }
            "--help" | "-h" => {
                cfg.show_help = true;
                return Ok(cfg);
            }
            other => {
                return Err(format!("unknown argument '{other}'\n{}", usage()));
            }
        }
    }
    Ok(cfg)
}

fn json_escape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_f64(val: f64) -> String {
    if val.is_finite() {
        format!("{val}")
    } else {
        String::from("null")
    }
}

fn json_str_array(items: &[&str]) -> String {
    let mut out = String::from("[");
    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(item));
    }
    out.push(']');
    out
}

fn handlers_json() -> String {
    format!(
        "{{\"star\":{},\"binary\":{},\"astero\":{}}}\n",
        json_str_array(LINKED_STAR_HANDLERS),
        json_str_array(LINKED_BINARY_HANDLERS),
        json_str_array(LINKED_ASTERO_HANDLERS),
    )
}

fn case_report_json(rep: &CaseRunReport) -> String {
    let mut stages = String::from("[");
    for (idx, st) in rep.stages.iter().enumerate() {
        if idx > 0 {
            stages.push(',');
        }
        let counters = if let Some(c) = &st.counters {
            let calls = c
                .total_num_solver_calls
                .map_or_else(|| String::from("null"), |n| n.to_string());
            format!(
                ",\"num_retries\":{},\"total_num_solver_iterations\":{},\
                 \"total_num_solver_calls\":{}",
                c.num_retries, c.total_num_solver_iterations, calls
            )
        } else {
            String::new()
        };
        let _ = write!(
            stages,
            "{{\"inlist_name\":{},\"steps_taken\":{},\"model_number\":{},\
             \"total_newton_iterations\":{},\"total_retries\":{},\
             \"termination_code\":{},\"runtime_sec\":{},\"star_age\":{},\
             \"star_mass\":{},\"log_l\":{},\"log_teff\":{},\"log_r\":{},\
             \"log_center_t\":{},\"log_center_rho\":{},\"center_h1\":{},\
             \"center_he4\":{},\"num_zones\":{}{counters}}}",
            json_escape(&st.inlist_name),
            st.steps_taken,
            st.final_history.model_number,
            st.total_newton_iterations,
            st.total_retries,
            json_escape(&st.termination_code),
            json_f64(st.runtime_sec),
            json_f64(st.final_history.star_age),
            json_f64(st.final_history.star_mass),
            json_f64(st.final_history.log_l),
            json_f64(st.final_history.log_teff),
            json_f64(st.final_history.log_r),
            json_f64(st.final_history.log_center_t),
            json_f64(st.final_history.log_center_rho),
            json_f64(st.final_history.center_h1),
            json_f64(st.final_history.center_he4),
            st.final_history.num_zones,
        );
    }
    stages.push(']');
    format!(
        "{{\"case_name\":{},\"tier\":{},\"passed\":{},\"termination_code\":{},\
         \"total_steps\":{},\"total_newton_iters\":{},\
         \"total_newton_iterations\":{},\"total_retries\":{},\
         \"total_runtime_sec\":{},\"wall_time_ms\":{},\"final_teff\":{},\
         \"final_log_l\":{},\"final_log_r\":{},\"final_log_tc\":{},\
         \"final_log_rhoc\":{},\"final_center_h1\":{},\"final_center_he4\":{},\
         \"photo_restart_passed\":{},\"photo_restart_verified\":{},\
         \"assertions_passed\":{},\"stages\":{stages}}}\n",
        json_escape(&rep.case_name),
        rep.tier,
        rep.passed,
        json_escape(&rep.termination_code),
        rep.total_steps,
        rep.total_newton_iterations,
        rep.total_newton_iterations,
        rep.total_retries,
        json_f64(rep.total_runtime_sec),
        json_f64(rep.wall_time_ms),
        json_f64(rep.final_teff),
        json_f64(rep.final_log_l),
        json_f64(rep.final_log_r),
        json_f64(rep.final_log_tc),
        json_f64(rep.final_log_rhoc),
        json_f64(rep.final_center_h1),
        json_f64(rep.final_center_he4),
        rep.photo_restart_verified,
        rep.photo_restart_verified,
        rep.assertions_passed,
    )
}

fn binary_report_json(rep: &BinaryCaseRunReport) -> String {
    format!(
        "{{\"case_name\":{},\"passed\":{},\"termination_code\":{},\
         \"total_steps\":{},\"final_m1_msun\":{},\"final_m2_msun\":{},\
         \"final_separation_rsun\":{},\"final_period_days\":{},\
         \"final_abs_mdot_msun_yr\":{},\"wall_time_ms\":{},\
         \"binary_retries\":{},\"implicit_trials\":{},\"dt_cuts\":{},\
         \"hard_limit_retries\":{},\"donor_retries\":{},\
         \"accretor_retries\":{}}}\n",
        json_escape(&rep.case_name),
        rep.passed,
        json_escape(&rep.termination_code),
        rep.total_steps,
        json_f64(rep.final_m1_msun),
        json_f64(rep.final_m2_msun),
        json_f64(rep.final_separation_rsun),
        json_f64(rep.final_period_days),
        json_f64(rep.final_abs_mdot_msun_yr),
        json_f64(rep.wall_time_ms),
        rep.binary_retries,
        rep.implicit_trials,
        rep.dt_cuts,
        rep.hard_limit_retries,
        rep.donor_retries,
        rep.accretor_retries,
    )
}

fn write_text_file(path: &Path, content: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                format!(
                    "failed to create directory '{}': {e}",
                    parent.display()
                )
            })?;
        }
    }
    fs::write(path, content)
        .map_err(|e| format!("failed to write '{}': {e}", path.display()))
}

fn maybe_persist_outputs(
    cfg: &CliArgs,
    rec: &RunRecord,
    report_json_text: &str,
) -> Result<(), String> {
    if let Some(rr_path) = cfg.run_record_path.as_deref() {
        write_run_record_json(rec, rr_path).map_err(|e| {
            format!("failed to write run record '{}': {e}", rr_path.display())
        })?;
    }
    if let Some(rep_path) = cfg.report_json.as_deref() {
        write_text_file(rep_path, report_json_text)?;
    }
    Ok(())
}

fn run_in_opt_mode<T, F>(mode: Option<NumericsMode>, f: F) -> T
where
    F: FnOnce() -> T,
{
    if let Some(m) = mode {
        with_numerics_mode(m, f)
    } else {
        f()
    }
}

fn run_star_case(
    cfg: &CliArgs,
    req: &ExtrasDispatchRequest<'_>,
    cdir: &Path,
    out_target: &Path,
) -> Result<(), String> {
    let mut extras = dispatch_star_handler(req).map_err(|e| e.to_string())?;
    let is_logs_dir = !cfg.single_history_file;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: cfg.allow_unsupported_controls,
        resolution_factor: None,
    };
    let logs_opts = StarLogsOptions::from_target(
        out_target,
        is_logs_dir,
        cfg.respect_intervals,
        cfg.write_profiles,
    );
    let (rep, rec) = run_in_opt_mode(cfg.numerics_mode, || {
        run_test_suite_case_with_run_record(
            cdir,
            cfg.skip_optional,
            cfg.max_steps,
            false,
            logs_opts,
            load_opts,
            extras.as_mut(),
        )
    })
    .map_err(|e| e.to_string())?;
    maybe_persist_outputs(cfg, &rec, &case_report_json(&rep))?;
    println!(
        "case={} steps={} termination={} passed={}",
        rep.case_name, rep.total_steps, rep.termination_code, rep.passed
    );
    Ok(())
}

fn run_binary_case(
    cfg: &CliArgs,
    req: &ExtrasDispatchRequest<'_>,
    cdir: &Path,
    out_target: &Path,
) -> Result<(), String> {
    let mut extras = dispatch_binary_handler(req).map_err(|e| e.to_string())?;
    let is_logs_dir = !cfg.single_history_file;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: cfg.allow_unsupported_controls,
        resolution_factor: None,
    };
    let hist_override = (!cfg.respect_intervals).then_some(1);
    let logs_opts = if is_logs_dir {
        BinaryLogsOptions {
            output_root: Some(out_target),
            explicit_binary_history_file: None,
            history_interval_override: hist_override,
            write_star_logs: true,
        }
    } else {
        BinaryLogsOptions {
            output_root: None,
            explicit_binary_history_file: Some(out_target),
            history_interval_override: hist_override,
            write_star_logs: false,
        }
    };
    let (rep, rec) = run_in_opt_mode(cfg.numerics_mode, || {
        run_binary_test_suite_case_with_run_record(
            cdir,
            cfg.max_steps,
            logs_opts,
            load_opts,
            extras.as_mut(),
        )
    })
    .map_err(|e| e.to_string())?;
    maybe_persist_outputs(cfg, &rec, &binary_report_json(&rep))?;
    println!(
        "case={} steps={} termination={} passed={}",
        rep.case_name, rep.total_steps, rep.termination_code, rep.passed
    );
    Ok(())
}

fn run_astero_case(
    cfg: &CliArgs,
    req: &ExtrasDispatchRequest<'_>,
    cdir: &Path,
    out_target: &Path,
) -> Result<(), String> {
    let astero_hooks = dispatch_astero_handler_with_case_dir(req, cdir)
        .map_err(|e| e.to_string())?;
    let star_extras = if req.language == "rust" {
        if let Some(key) = req.handler {
            let mut se = dispatch_astero_star_extras(key)?;
            if let Some(ref mut ex) = se {
                ex.set_staged_case_dir(cdir);
            }
            se
        } else {
            None
        }
    } else {
        None
    };
    let is_logs_dir = !cfg.single_history_file;
    let load_opts = InlistLoadOptions {
        allow_unsupported_controls: cfg.allow_unsupported_controls,
        resolution_factor: None,
    };
    let mut logs_opts = StarLogsOptions::from_target(
        out_target,
        is_logs_dir,
        cfg.respect_intervals,
        cfg.write_profiles,
    );
    logs_opts.save_search_tracks = cfg.save_search_tracks && is_logs_dir;
    let (rep, rec) = run_in_opt_mode(cfg.numerics_mode, move || {
        match (astero_hooks, star_extras) {
            (Some(mut h), Some(mut s)) => {
                run_astero_test_suite_case_with_run_record(
                    cdir,
                    cfg.skip_optional,
                    cfg.max_steps,
                    false,
                    logs_opts,
                    load_opts,
                    Some(h.as_mut()),
                    Some(s.as_mut()),
                )
            }
            (Some(mut h), None) => run_astero_test_suite_case_with_run_record(
                cdir,
                cfg.skip_optional,
                cfg.max_steps,
                false,
                logs_opts,
                load_opts,
                Some(h.as_mut()),
                None,
            ),
            (None, Some(mut s)) => run_astero_test_suite_case_with_run_record(
                cdir,
                cfg.skip_optional,
                cfg.max_steps,
                false,
                logs_opts,
                load_opts,
                None,
                Some(s.as_mut()),
            ),
            (None, None) => run_astero_test_suite_case_with_run_record(
                cdir,
                cfg.skip_optional,
                cfg.max_steps,
                false,
                logs_opts,
                load_opts,
                None,
                None,
            ),
        }
    })
    .map_err(|e| e.to_string())?;
    maybe_persist_outputs(cfg, &rec, &case_report_json(&rep))?;
    println!(
        "case={} steps={} termination={} passed={}",
        rep.case_name, rep.total_steps, rep.termination_code, rep.passed
    );
    Ok(())
}

fn run() -> Result<(), String> {
    let cfg = parse_args(std::env::args().skip(1))?;
    if cfg.show_help {
        println!("{}", usage());
        return Ok(());
    }
    if cfg.list_handlers_json {
        print!("{}", handlers_json());
        return Ok(());
    }
    if cfg.list_handlers {
        println!("star: [{}]", LINKED_STAR_HANDLERS.join(", "));
        println!("binary: [{}]", LINKED_BINARY_HANDLERS.join(", "));
        println!("astero: [{}]", LINKED_ASTERO_HANDLERS.join(", "));
        return Ok(());
    }

    let suite = cfg
        .suite
        .as_deref()
        .ok_or_else(|| format!("missing --suite\n{}", usage()))?;
    let language = cfg
        .language
        .as_deref()
        .ok_or_else(|| format!("missing --language\n{}", usage()))?;
    let req = ExtrasDispatchRequest {
        config_path: "<cli>",
        table_name: "[extras]",
        language,
        handler: cfg.handler.as_deref(),
        status: cfg.status.as_deref(),
        fortran_source: None,
        detected_hooks: &[],
        stub_path: None,
    };

    let pair = match (cfg.case_dir.as_deref(), cfg.out_target.as_deref()) {
        (Some(c), Some(o)) => Some((c, o)),
        (None, None) => None,
        _ => {
            return Err(format!(
                "--case-dir and --output-dir/--out-target must be given \
                 together\n{}",
                usage()
            ));
        }
    };

    match (suite, pair) {
        ("star", Some((cdir, odir))) => run_star_case(&cfg, &req, cdir, odir),
        ("star", None) => {
            let _ = dispatch_star_handler(&req).map_err(|e| e.to_string())?;
            Ok(())
        }
        ("binary", Some((cdir, odir))) => {
            run_binary_case(&cfg, &req, cdir, odir)
        }
        ("binary", None) => {
            let _ = dispatch_binary_handler(&req).map_err(|e| e.to_string())?;
            Ok(())
        }
        ("astero", Some((cdir, odir))) => {
            run_astero_case(&cfg, &req, cdir, odir)
        }
        ("astero", None) => {
            let _ = dispatch_astero_handler(&req).map_err(|e| e.to_string())?;
            Ok(())
        }
        (other, _) => Err(format!(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(items: &[&str]) -> Result<CliArgs, String> {
        parse_args(items.iter().map(|s| (*s).to_owned()))
    }

    #[test]
    fn parse_args_accepts_all_runner_flags() {
        let cfg = parse(&[
            "--suite",
            "star",
            "--language",
            "rust",
            "--handler",
            "examples_extras::star::T_tau_gradr",
            "--case-dir",
            "/tmp/c",
            "--out-target",
            "/tmp/o/history.data",
            "--single-history-file",
            "--max-steps",
            "5",
            "--skip-optional",
            "--respect-intervals",
            "--write-profiles",
            "--save-search-tracks",
            "--numerics-mode",
            "strict",
            "--allow-unsupported-controls",
            "--run-record-path",
            "/tmp/o/rr.json",
            "--report-json",
            "/tmp/o/rep.json",
        ])
        .expect("valid args parse");
        assert_eq!(cfg.suite.as_deref(), Some("star"));
        assert_eq!(cfg.max_steps, Some(5));
        assert!(cfg.single_history_file);
        assert!(cfg.skip_optional);
        assert!(cfg.respect_intervals);
        assert!(cfg.write_profiles);
        assert!(cfg.save_search_tracks);
        assert!(cfg.allow_unsupported_controls);
        assert_eq!(cfg.numerics_mode, Some(NumericsMode::Strict));

        let defaults = parse(&["--suite", "astero", "--language", "rust"])
            .expect("minimal args parse");
        assert!(!defaults.save_search_tracks);
    }

    #[test]
    fn parse_args_rejects_invalid_numerics_mode_and_max_steps() {
        assert!(parse(&["--numerics-mode", "approx"]).is_err());
        assert!(parse(&["--max-steps", "-1"]).is_err());
        assert!(parse(&["--bogus"]).is_err());
    }

    #[test]
    fn handlers_json_lists_all_suites_and_t_tau_alias() {
        let text = handlers_json();
        assert!(text.contains("\"star\":["));
        assert!(text.contains("\"binary\":["));
        assert!(text.contains("\"astero\":["));
        assert!(text.contains("\"examples_extras::TTauGradrExtras\""));
        assert!(text.contains("\"examples_extras::star::T_tau_gradr\""));
        for &key in LINKED_BINARY_HANDLERS {
            assert!(text.contains(key), "missing binary handler {key}");
        }
        for &key in LINKED_ASTERO_HANDLERS {
            assert!(text.contains(key), "missing astero handler {key}");
        }
    }

    #[test]
    fn json_escape_and_non_finite_floats_are_valid_json() {
        assert_eq!(json_escape("a\"b\\c\n"), "\"a\\\"b\\\\c\\n\"");
        assert_eq!(json_f64(f64::NAN), "null");
        assert_eq!(json_f64(f64::INFINITY), "null");
        assert_eq!(json_f64(1.25), "1.25");
    }
}
