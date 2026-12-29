// SPDX-License-Identifier: GPL-3.0-or-later
//! `star_run`'s refusals (`#2225`): unreadable or unknown `STAR_*`
//! variables, and in case mode the controls the engine does not do, an
//! allowance that names nothing refused, and a pattern in place of a name.

use std::process::Command;

/// The declared replacements of `timing`'s inlist, handed to `star_run`
/// openly: without them the run stops (`#2432`).
const TIMING_DECLARATION: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/history_harness/replacements/star/timing.toml"
);

/// `star_run` with the given `STAR_*` variables (and no others) and
/// arguments that would fail later; returns its error text.
fn refusal(vars: &[(&str, &str)], mode: &str) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_star_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    cmd.envs(vars.iter().copied()).args([
        "/nonexistent-capture",
        "/nonexistent-out",
        mode,
        "1",
    ]);
    let out = cmd.output().expect("star_run runs");
    assert!(!out.status.success(), "{vars:?} {mode} was accepted");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn star_run_refuses_an_unreadable_or_unknown_star_variable() {
    let f = "frozen-dt";
    assert!(refusal(&[("STAR_REMESH", "yes")], f).contains("STAR_REMESH=yes"));
    assert!(refusal(&[("STAR_REIMERS_ETA", "0.5x")], f)
        .contains("STAR_REIMERS_ETA=0.5x"));
    assert!(refusal(&[("STAR_EDGE_MODE", "a")], f)
        .contains("STAR_EDGE_MODE: unknown STAR_ variable"));
    assert!(refusal(&[("STAR_COMPOSE_QUIET_RULE", "yes")], f)
        .contains("STAR_COMPOSE_QUIET_RULE=yes: use 0 or 1"));
    assert!(refusal(&[("STAR_LOG_L_UPPER", "nan")], f)
        .contains("STAR_LOG_L_UPPER: NaN"));
    // A valid environment fails later, on the missing capture.
    let late = refusal(&[("STAR_REMESH", "1")], f);
    assert!(!late.contains("STAR_"), "{late}");
}

fn timing_header() -> String {
    spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite/timing/inlist_timing_header")
        .display()
        .to_string()
}

#[test]
fn star_run_in_case_mode_refuses_what_the_case_asks_and_the_engine_lacks() {
    let h = timing_header();
    let f = "frozen-dt";
    // `timing` now has zero refused controls (`eps_mdot_factor` and
    // `hot_wind_full_on_t` are both honoured).
    let e =
        refusal(&[("STAR_INLISTS", &h), ("STAR_ALLOW_MISSING", "mesh_*")], f);
    assert!(!e.contains("[eps_mdot_factor]"), "{e}");
    assert!(!e.contains("[hot_wind_full_on_t]"), "{e}");
    assert!(e.contains("mesh_*: nothing in the case is refused"), "{e}");
}

#[test]
fn star_run_exits_nonzero_on_engine_error_and_zero_on_step_limit() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = mesa
        .join("star/test_suite/timing/inlist_timing_header")
        .display()
        .to_string();
    let bin = env!("CARGO_BIN_EXE_star_run");
    let tmp = std::env::temp_dir()
        .join(format!("spyres-star-run-exit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("mkdir");

    // 1. Normal 1-step StepLimit run exits 0.
    let ok_out = tmp.join("ok_step_limit");
    let ok = Command::new(bin)
        .env("STAR_INLISTS", &header)
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", TIMING_DECLARATION)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        .env_remove("STAR_ALLOW_MISSING")
        .args(["-", ok_out.to_str().expect("ok_out"), "control", "1"])
        .output()
        .expect("run step limit");
    assert!(
        ok.status.success(),
        "step-limit run failed: {}",
        String::from_utf8_lossy(&ok.stderr)
    );

    // 2. EngineError after 1 accepted step (step 1 matches timing's step 1:
    // 4.8223318569154442e4 yr; step 2 asks for 1e-6 yr = 31.56 s <
    // min_timestep_limit = 1d3 s) exits non-zero naming the stop reason after
    // writing outputs.
    let timing_dir = mesa.join("star/test_suite/timing");
    std::fs::create_dir_all(tmp.join("src")).expect("mkdir src");
    std::fs::copy(timing_dir.join("standard_zams.mod"), tmp.join("zams.mod"))
        .expect("copy mod");
    std::fs::copy(
        timing_dir.join("inlist_timing_header"),
        tmp.join("inlist_timing_header"),
    )
    .expect("copy header");
    let inlist = std::fs::read_to_string(timing_dir.join("inlist_timing"))
        .expect("read inlist_timing")
        .replacen("&controls", "&controls\n      min_timestep_limit = 1d3", 1);
    std::fs::write(tmp.join("inlist_timing"), inlist)
        .expect("write inlist_timing");
    std::fs::copy(
        timing_dir.join("src/run_star_extras.f90"),
        tmp.join("src/run_star_extras.f90"),
    )
    .expect("copy extras");
    let hist = tmp.join("dt_collapse.data");
    let hdr = (0..6)
        .map(|i| {
            if i == 5 {
                "model_number star_age\n".to_owned()
            } else {
                "hdr\n".to_owned()
            }
        })
        .collect::<String>();
    std::fs::write(
        &hist,
        format!("{hdr}1 4.8223318569154442E+04\n2 4.8223318570154442E+04\n"),
    )
    .expect("write dt history");
    let err_inlist = tmp.join("inlist_timing_header");
    let err_out = tmp.join("err_engine");
    let fail = Command::new(bin)
        .env("STAR_INLISTS", &err_inlist)
        .env("STAR_DT_HISTORY", &hist)
        .env("MESA_DIR", &mesa)
        .env_remove("STAR_START")
        .env_remove("STAR_START_LATE")
        // The copy holds one line more, so the declaration's line numbers
        // no longer match it: accepted by name.
        .env("STAR_ALLOW_MISSING", "CFG_REPLACEMENT_SAME_FILE")
        .args(["-", err_out.to_str().expect("err_out"), "frozen-dt", "2"])
        .output()
        .expect("run collapse");
    assert!(!fail.status.success(), "engine error unexpectedly exited 0");
    let stderr = String::from_utf8_lossy(&fail.stderr);
    assert!(
        stderr.contains("engine error") && stderr.contains("stop:"),
        "expected engine error stop reason in stderr, got: {stderr}"
    );
    assert!(
        err_out.join("run.txt").is_file(),
        "expected run.txt written before exiting non-zero"
    );
    let err_hist = std::fs::read_to_string(err_out.join("LOGS/history.data"))
        .expect("err history.data");
    assert!(
        err_hist
            .lines()
            .any(|l| l.split_whitespace().next() == Some("1")),
        "expected accepted model 1 in history.data before step 2 failed:\n{err_hist}"
    );
    assert!(
        !stderr.contains("no step accepted"),
        "expected post-step (accepted >= 1) failure, got: {stderr}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn user_set_shortcut_emits_warning_and_summary_while_defaults_stay_quiet() {
    use spyres_next_lab::intake::{Class, Line, Report};
    use spyres_next_lab::star_run::{
        format_user_set_shortcut_summary, user_set_shortcuts,
    };
    let report = Report {
        header: std::path::PathBuf::from("inlist"),
        lines: vec![
            Line {
                group: "controls",
                name: "redo_limit".to_owned(),
                value: "-25".to_owned(),
                source: "default".to_owned(),
                class: Class::Shortcut("default shortcut".to_owned()),
            },
            Line {
                group: "controls",
                name: "xa_scale".to_owned(),
                value: "1d-5".to_owned(),
                source: "inlist:42".to_owned(),
                class: Class::Shortcut("Newton scaling floor".to_owned()),
            },
            Line {
                group: "controls",
                name: "mixing_length_alpha".to_owned(),
                value: "1.8d0".to_owned(),
                source: "inlist:10".to_owned(),
                class: Class::Honoured("alpha".to_owned()),
            },
        ],
        allowed: Vec::new(),
        absent: Vec::new(),
        replacements: Vec::new(),
        warnings: Vec::new(),
        live_dangerously: false,
    };
    let warnings = user_set_shortcuts(&report);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(
        warnings[0].contains("WARNING [CFG_SHORTCUT_USER_SET]"),
        "{warnings:?}"
    );
    assert!(warnings[0].contains("xa_scale"), "{warnings:?}");
    assert!(warnings[0].contains("inlist:42"), "{warnings:?}");
    assert!(!warnings[0].contains("redo_limit"), "{warnings:?}");

    let summary =
        format_user_set_shortcut_summary(&report).expect("summary present");
    assert_eq!(summary, "shortcuts (user-set): 1 (controls:xa_scale)");

    let defaults_only = Report {
        lines: vec![report.lines[0].clone()],
        ..report
    };
    assert!(user_set_shortcuts(&defaults_only).is_empty());
    assert!(format_user_set_shortcut_summary(&defaults_only).is_none());
}
