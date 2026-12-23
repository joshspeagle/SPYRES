// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration check running `T_tau_gradr` via `examples_extras::TTauGradrExtras`
//! against stored MESA `26.4.1` `history.data`.

use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use spyres_examples_extras::TTauGradrExtras;
use spyres_runner::run_test_suite_case_with_run_record;
use spyres_star::{InlistLoadOptions, StarLogsOptions};

fn default_cache_root() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .expect("HOME must be set when cache env vars are absent");
    home.join(".cache").join("spyres")
}

fn resolve_mesa_dir() -> PathBuf {
    std::env::var_os("MESA_DIR")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || default_cache_root().join("mesa_test_inputs"),
            PathBuf::from,
        )
}

fn resolve_histories_dir() -> PathBuf {
    std::env::var_os("SPYRES_HISTORIES_DIR")
        .filter(|v| !v.is_empty())
        .map_or_else(
            || default_cache_root().join("mesa_histories"),
            PathBuf::from,
        )
}

fn assert_history_matches_mesa_26_4_1(actual_text: &str, ref_text: &str) {
    let actual_lines: Vec<&str> = actual_text.lines().collect();
    let ref_lines: Vec<&str> = ref_text.lines().collect();
    assert_eq!(
        actual_lines.len(),
        ref_lines.len(),
        "history.data line count mismatch"
    );
    for (idx, (act, r)) in actual_lines.iter().zip(ref_lines.iter()).enumerate()
    {
        let line_no = idx + 1;
        if line_no == 3 {
            // Header line 3 carries 5 run-provenance strings (compiler, build,
            // MESA_SDK_version, math_backend, date) that identify the runtime
            // toolchain; version_number and all numeric constants must match
            // MESA 26.4.1 verbatim.
            let act_toks: Vec<&str> = act.split_whitespace().collect();
            let ref_toks: Vec<&str> = r.split_whitespace().collect();
            assert_eq!(act_toks.len(), ref_toks.len(), "header line 3 arity");
            assert_eq!(act_toks[0], ref_toks[0], "version_number mismatch");
            assert_eq!(
                &act_toks[6..],
                &ref_toks[6..],
                "header line 3 numeric constants mismatch"
            );
            continue;
        }
        assert_eq!(
            act.as_bytes(),
            r.as_bytes(),
            "history.data byte mismatch on line {line_no}"
        );
    }
}

#[test]
fn t_tau_gradr_rust_extras_matches_mesa_26_4_1_bytes() {
    let case_dir = resolve_mesa_dir()
        .join("star")
        .join("test_suite")
        .join("T_tau_gradr");
    assert!(
        case_dir.is_dir(),
        "missing T_tau_gradr case directory at {}",
        case_dir.display()
    );
    let ref_hist = resolve_histories_dir()
        .join("runs")
        .join("star")
        .join("T_tau_gradr")
        .join("LOGS")
        .join("history.data");
    assert!(
        ref_hist.is_file(),
        "missing MESA 26.4.1 reference history at {}",
        ref_hist.display()
    );

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    let out_dir = std::env::temp_dir().join(format!(
        "spyres_x5_t_tau_gradr_{}_{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&out_dir).expect("create temp output directory");

    let mut extras = TTauGradrExtras::default();
    let logs_opts = StarLogsOptions {
        output_root: Some(out_dir.as_path()),
        explicit_history_file: None,
        history_interval_override: None,
        write_profiles_override: Some(false),
        save_search_tracks: false,
    };
    let res = run_test_suite_case_with_run_record(
        case_dir.as_path(),
        false,
        None,
        false,
        logs_opts,
        InlistLoadOptions::default(),
        &mut extras,
    );
    let actual_hist_path = out_dir.join("LOGS").join("history.data");
    let run_record_path = out_dir.join("run_record.json");
    let actual_bytes = fs::read(&actual_hist_path);
    let has_run_record = run_record_path.is_file();
    let _ = fs::remove_dir_all(&out_dir);

    let (report, record) = res.expect("T_tau_gradr run succeeds");
    assert!(report.passed, "expected T_tau_gradr report.passed == true");
    assert_eq!(report.total_steps, 50);
    assert_eq!(report.termination_code, "max_model_number");
    assert!(!extras.failed, "T_rms exceeded x_ctrl(1) threshold");
    assert!(
        extras.cycle_count > 0,
        "expected atm_T_tau_relation rotations"
    );
    assert!(has_run_record, "expected run_record.json under output_root");
    assert!(
        record
            .runtime_overrides
            .iter()
            .any(|w| w.rule == "CFG-RTW-002"
                && w.subject == "controls.atm_t_tau_relation"),
        "expected CFG-RTW-002 ExtrasHook record for atm_t_tau_relation"
    );

    let actual_text = String::from_utf8(
        actual_bytes.expect("read generated LOGS/history.data"),
    )
    .expect("generated history.data is UTF-8");
    let ref_text = String::from_utf8(
        fs::read(&ref_hist).expect("read reference history.data"),
    )
    .expect("reference history.data is UTF-8");
    assert_history_matches_mesa_26_4_1(&actual_text, &ref_text);
}
