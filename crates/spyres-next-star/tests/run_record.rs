// SPDX-License-Identifier: GPL-3.0-or-later
//! The run record (review A3, `#2225`): every setting of a run is written
//! with its name, the list of what a run leaves out follows its settings,
//! and `star_run` refuses a `STAR_*` variable it cannot read.

use std::process::Command;

use spyres_next_star::StarConfig;

#[test]
fn every_setting_has_one_line_and_a_changed_setting_changes_its_line() {
    let base = StarConfig::new("basic.net", 0.02, 1.89);
    let names: Vec<&str> = base.settings().iter().map(|(k, _)| *k).collect();
    let mut sorted = names.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), names.len(), "duplicate names: {names:?}");
    let changed = |f: &dyn Fn(&mut StarConfig)| -> Vec<&'static str> {
        let mut c = base.clone();
        f(&mut c);
        base.settings()
            .into_iter()
            .zip(c.settings())
            .filter(|(a, b)| a.1 != b.1)
            .map(|(a, _)| a.0)
            .collect()
    };
    assert_eq!(changed(&|c| c.reimers_eta = 0.5), ["reimers_eta"]);
    assert_eq!(changed(&|c| c.remesh = true), ["remesh"]);
    assert_eq!(changed(&|c| c.zbase = 0.04), ["zbase"]);
    assert_eq!(changed(&|c| c.conv.alpha = 2.0), ["mixing_length_alpha"]);
    assert_eq!(changed(&|c| c.mesa_limits = true), ["mesa_limits"]);
    assert_eq!(
        changed(&|c| c.mesh_boundary_dq = 1e-4),
        ["mesh_boundary_dq"]
    );
    assert_eq!(
        changed(&|c| c.log_l_upper_limit = 0.7),
        ["log_l_upper_limit"]
    );
    assert_eq!(changed(&|c| c.schedule = vec![1.0, 2.0]), ["schedule"]);
}

#[test]
fn the_missing_list_says_whether_this_run_has_winds_and_remeshing() {
    let mut c = StarConfig::new("basic.net", 0.02, 1.89);
    let has = |c: &StarConfig, s: &str| {
        spyres_next_star::missing(c).iter().any(|m| m.contains(s))
    };
    assert!(has(&c, "winds: none in this run"));
    assert!(has(&c, "no remeshing in this run"));
    assert!(has(&c, "lab controller"));
    c.reimers_eta = 0.5;
    c.remesh = true;
    c.mesa_limits = true;
    assert!(has(&c, "Reimers only (eta 0.5)"));
    assert!(!has(&c, "no remeshing in this run"));
    assert!(has(&c, "MESA's timestep limits as transcribed"));
    assert!(has(&c, "Teff_lower_limit"));
}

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
    assert!(refusal(&[("STAR_LOG_L_UPPER", "nan")], f)
        .contains("STAR_LOG_L_UPPER: NaN"));
    // A valid environment fails later, on the missing capture.
    let late = refusal(&[("STAR_REMESH", "1")], f);
    assert!(!late.contains("STAR_"), "{late}");
}
