// SPDX-License-Identifier: GPL-3.0-or-later
//! `star_run`'s refusals (`#2225`): unreadable or unknown `STAR_*`
//! variables, and in case mode the controls the engine does not do, an
//! allowance that names nothing refused, and a pattern in place of a name.

use std::process::Command;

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
    // No allowance: every refused control is named.
    let e = refusal(&[("STAR_INLISTS", &h)], f);
    assert!(e.contains("[atm_option]"), "{e}");
    assert!(e.contains("[mesh_dlog_pp_dlogp_extra]"), "{e}");
    // A pattern is not a control name: nothing is refused under it.
    let e = refusal(
        &[("STAR_INLISTS", &h), ("STAR_ALLOW_MISSING", "mesh_dlog_*")],
        f,
    );
    assert!(
        e.contains("mesh_dlog_*: nothing in the case is refused"),
        "{e}"
    );
}
