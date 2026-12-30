// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for `spyres_next_lab::binary_run` (`#2205`, RLOF PR (c)).

use std::fs;
use std::path::PathBuf;

use spyres_next_lab::binary_run::{
    check_binary_extras, parse_args, run_from_inlist, run_with_options,
};

#[test]
fn parse_args_defaults_to_mesa_limits_and_rlof() {
    let args = vec![
        "--zams".to_owned(),
        "zams.data".to_owned(),
        "--out".to_owned(),
        "out".to_owned(),
        "--m1".to_owned(),
        "1.0".to_owned(),
        "--m2".to_owned(),
        "0.8".to_owned(),
        "--period-days".to_owned(),
        "0.5".to_owned(),
    ];
    let opts = parse_args(&args).expect("parse_args");
    assert!(opts.mesa_limits);
    assert!(opts.do_rlof);
    assert!(!opts.stop_on_rlo);
    assert!(opts.max_sep_err.is_none());
    assert!(opts.max_models.is_none());
    assert!((opts.eps_mdot_factor - 1.0).abs() <= 1.0e-15);
    assert!((opts.varcontrol_target - 1.0e-3).abs() <= 1.0e-15);
}

#[test]
fn parse_args_accepts_stop_on_rlo_and_max_sep_err() {
    let args = vec![
        "--inlist".to_owned(),
        "inlist".to_owned(),
        "--out".to_owned(),
        "out".to_owned(),
        "--stop-on-rlo".to_owned(),
        "--max-sep-err".to_owned(),
        "1e-2".to_owned(),
    ];
    let opts = parse_args(&args).expect("parse_args");
    assert!(opts.inlist_mode);
    assert!(opts.stop_on_rlo);
    assert_eq!(opts.max_sep_err, Some(1.0e-2));
}

fn required_zams_path(what: &str) -> Option<PathBuf> {
    if let Ok(mesa_dir) = std::env::var("MESA_DIR") {
        let zams = PathBuf::from(mesa_dir)
            .join("data/star_data/zams_models/zams_z2m2_y28.data");
        if zams.is_file() {
            return Some(zams);
        }
        let skip =
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        assert!(
            skip,
            "{} missing: {what} cannot run; provide MESA_DIR with zams_z2m2_y28.data or set SPYRES_REQUIRE_ZERO_SKIPS=0 to skip",
            zams.display()
        );
        eprintln!("SKIPPED: {} missing, {what} not run", zams.display());
        return None;
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "MESA_DIR unset: {what} cannot run; set it or set SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    eprintln!("SKIPPED: MESA_DIR unset, {what} not run");
    None
}

#[test]
fn binary_run_smoke_writes_history_and_summary() {
    let Some(zams) =
        required_zams_path("binary_run_smoke_writes_history_and_summary")
    else {
        return;
    };
    let out_dir = std::env::temp_dir()
        .join(format!("spyres-binary-run-smoke-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let args = vec![
        "--zams".to_owned(),
        zams.to_string_lossy().into_owned(),
        "--out".to_owned(),
        out_dir.to_string_lossy().into_owned(),
        "--m1".to_owned(),
        "1.0".to_owned(),
        "--m2".to_owned(),
        "0.8".to_owned(),
        "--period-days".to_owned(),
        "0.5".to_owned(),
        "--max-models".to_owned(),
        "3".to_owned(),
    ];
    let opts = parse_args(&args).expect("parse_args");
    let summary = run_with_options(&opts).expect("run_with_options");
    assert_eq!(summary.models, 3);
    assert_eq!(summary.outcome, "max_models");
    assert!(summary.max_m_tot_rel <= 1.0e-14);
    let tsv = fs::read_to_string(out_dir.join("binary_history.tsv"))
        .expect("binary_history.tsv");
    let lines: Vec<&str> = tsv.lines().collect();
    assert_eq!(lines.len(), 4, "expected header + 3 rows");
    assert!(lines[0].starts_with("model\tage_yr\tdt_yr\tP_days\t"));
    let json =
        fs::read_to_string(out_dir.join("summary.json")).expect("summary.json");
    assert!(json.contains("\"controller\": \"mesa_limits=true\""));
    assert!(json.contains("\"do_rlof\": true"));
    let _ = fs::remove_dir_all(&out_dir);
}

/// A case's binary extras file is matched by its bytes: the run must do what
/// the file does, and a file of unknown effect, or none, is refused.
#[test]
fn binary_extras_are_matched_or_refused() {
    let suite =
        spyres_utils::resolve_mesa_test_inputs_dir().join("binary/test_suite");
    let opts = |extra: &[&str]| {
        let mut a = vec!["--inlist", "inlist", "--out", "out"];
        a.extend_from_slice(extra);
        let a: Vec<String> = a.into_iter().map(str::to_owned).collect();
        parse_args(&a).expect("parse_args")
    };
    let gr = suite.join("jdot_gr_check");
    let gr_opts = opts(&["--stop-on-rlo", "--max-sep-err", "1e-2"]);
    assert_eq!(check_binary_extras(&gr, &gr_opts), Ok(()));
    let e = check_binary_extras(&gr, &opts(&[])).unwrap_err();
    assert!(e.contains("stop_on_rlo = true"), "{e}");
    let ml = suite.join("jdot_ml_check");
    assert_eq!(
        check_binary_extras(&ml, &opts(&["--max-sep-err", "1e-4"])),
        Ok(())
    );
    assert!(check_binary_extras(&ml, &gr_opts).is_err());
    for c in [
        "star_plus_point_mass",
        "evolve_both_stars",
        "wind_fed_bhhmxb",
        "double_bh",
    ] {
        assert_eq!(check_binary_extras(&suite.join(c), &opts(&[])), Ok(()));
        assert!(check_binary_extras(&suite.join(c), &gr_opts).is_err());
    }
    let unknown = std::env::temp_dir().join(format!(
        "spyres-binary-unknown-extras-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&unknown);
    fs::create_dir_all(unknown.join("src")).expect("mkdir src");
    fs::write(
        unknown.join("src/run_binary_extras.f90"),
        "! unknown test extras\n",
    )
    .expect("write unknown extras");
    let e = check_binary_extras(&unknown, &opts(&[])).unwrap_err();
    let _ = fs::remove_dir_all(&unknown);
    assert!(e.contains("not known"), "{e}");
    assert!(check_binary_extras(&suite, &opts(&[])).is_err());
}

/// Each counted binary test-suite case starts cleanly from its own `inlist`
/// for 2 models with zero refused keys, guarding against intake regressions.
#[test]
fn counted_binary_cases_start_cleanly_from_inlists() {
    if required_zams_path("counted_binary_cases_start_cleanly_from_inlists")
        .is_none()
    {
        return;
    }
    let suite =
        spyres_utils::resolve_mesa_test_inputs_dir().join("binary/test_suite");
    let cases: [(&str, &[&str]); 4] = [
        ("jdot_ml_check", &["--max-sep-err", "1e-4"]),
        ("jdot_gr_check", &["--stop-on-rlo", "--max-sep-err", "1e-2"]),
        ("star_plus_point_mass", &[]),
        ("evolve_both_stars", &[]),
    ];
    for (case, extra) in cases {
        let inlist = suite.join(case).join("inlist");
        let out_dir = std::env::temp_dir().join(format!(
            "spyres-binary-run-case-{case}-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&out_dir);
        fs::create_dir_all(&out_dir).expect("create temp out dir");
        let mut args = vec![
            "--inlist".to_owned(),
            inlist.to_string_lossy().into_owned(),
            "--out".to_owned(),
            out_dir.to_string_lossy().into_owned(),
            "--max-models".to_owned(),
            "2".to_owned(),
        ];
        args.extend(extra.iter().map(|s| (*s).to_owned()));
        let opts = parse_args(&args).expect("parse_args");
        let (summary, _, _) = run_from_inlist(&opts)
            .unwrap_or_else(|e| panic!("{case} failed to start: {e}"));
        assert_eq!(summary.models, 2, "{case}: expected 2 models");
        let tsv = fs::read_to_string(out_dir.join("binary_history.tsv"))
            .unwrap_or_else(|e| panic!("{case}: missing history TSV: {e}"));
        assert_eq!(
            tsv.lines().count(),
            3,
            "{case}: expected header + 2 history rows"
        );
        let _ = fs::remove_dir_all(&out_dir);
    }
}

#[test]
fn binary_run_cli_double_bh_enforces_replacement_declaration() {
    use std::process::Command;

    let suite =
        spyres_utils::resolve_mesa_test_inputs_dir().join("binary/test_suite");
    let inlist = suite.join("double_bh/inlist_project");
    let decl = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../benchmarks/history_harness/replacements/binary/double_bh.toml",
    );
    let out_dir = std::env::temp_dir()
        .join(format!("spyres-binary-cli-dbh-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out_dir);
    let bin = env!("CARGO_BIN_EXE_binary_run");

    // Without declaration, the built CLI stops on CFG_REPLACEMENT_SAME_FILE.
    let mut cmd = Command::new(bin);
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .arg("--inlist")
        .arg(&inlist)
        .arg("--out")
        .arg(&out_dir)
        .arg("--max-models")
        .arg("1")
        .output()
        .expect("run binary_run");
    assert!(
        !res.status.success(),
        "double_bh must stop without declaration"
    );
    let err = String::from_utf8_lossy(&res.stderr);
    assert!(err.contains("CFG_REPLACEMENT_SAME_FILE"), "{err}");
    assert!(err.contains("roche_min_mdot"), "{err}");

    // With STAR_REPLACEMENTS_FILE, the built CLI passes the replacement check.
    let mut cmd = Command::new(bin);
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    let res = cmd
        .env("STAR_REPLACEMENTS_FILE", &decl)
        .arg("--inlist")
        .arg(&inlist)
        .arg("--out")
        .arg(&out_dir)
        .arg("--max-models")
        .arg("1")
        .output()
        .expect("run binary_run with decl");
    let err = String::from_utf8_lossy(&res.stderr);
    assert!(
        !err.contains("ERROR [CFG_REPLACEMENT_SAME_FILE]"),
        "should clear replacement check with declaration: {err}"
    );
    let _ = fs::remove_dir_all(&out_dir);
}
