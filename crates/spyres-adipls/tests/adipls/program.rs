// SPDX-License-Identifier: GPL-3.0-or-later
//! The standalone ADIPLS program `adipls.c.d.x` (`program runadi`,
//! `adipls/adipack.c/adipls/main.c.d.f`; `adipls(0, ierr_param, 1, ...)`,
//! `adipls.c.d.f`) against MESA 26.4.1's own runs of it on MESA's ADIPLS test
//! (`adipls/test`) and six control-variant decks (#1791): standard output,
//! `ttt.adipls.prt`, `fort.9`, `agsm.mesa`, `adipls-status.log`, `obsrot.out`,
//! and `rotker.mesa` byte for byte, and `ttt.adipls.ssm` with word 7 of every
//! record masked (an unset stack word upstream, #1654).
//!
//! References and recipes:
//! `benchmarks/fortran_mesa/adipls_program/`,
//! `benchmarks/fortran_mesa/recipes/adipls_program.toml`,
//! `benchmarks/fortran_mesa/adipls_program_controls/`,
//! `benchmarks/fortran_mesa/recipes/adipls_program_controls.toml`.

use std::path::{Path, PathBuf};

fn reference(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/adipls_program")
        .join(name)
}

fn control_ref(case: &str, name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/adipls_program_controls")
        .join(case)
        .join(name)
}

/// A fresh run directory holding the model file.
fn run_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "spyres_adipls_program_{tag}_{}",
        std::process::id()
    ));
    if dir.exists() {
        std::fs::remove_dir_all(&dir).expect("clear run directory");
    }
    std::fs::create_dir_all(&dir).expect("run directory");
    std::fs::copy(reference("amdl.mesa"), dir.join("amdl.mesa"))
        .expect("copy model");
    dir
}

fn input() -> String {
    std::fs::read_to_string(reference("adipls.c.pruned.in")).expect("input")
}

/// Word 7 of every 56-byte record of a short-summary file set to `0`.
fn mask_ssm_word7(bytes: &[u8]) -> Vec<u8> {
    let mut out = bytes.to_vec();
    for rec in out.chunks_mut(64) {
        rec[4 + 48..4 + 56].fill(0);
    }
    out
}

fn assert_outputs_match_dir(
    got_dir: &Path,
    want_dir: &Path,
    case_label: &str,
    extra_files: &[&str],
) {
    let standard = [
        "stdout.txt",
        "ttt.adipls.prt",
        "fort.9",
        "agsm.mesa",
        "adipls-status.log",
    ];
    for f in standard.iter().chain(extra_files.iter()) {
        let got = std::fs::read(got_dir.join(f)).expect(f);
        let want = std::fs::read(want_dir.join(f)).expect(f);
        assert!(got == want, "{case_label}/{f} differs from MESA 26.4.1's");
    }
    let got_ssm = std::fs::read(got_dir.join("ttt.adipls.ssm")).expect("ssm");
    let want_ssm = std::fs::read(want_dir.join("ttt.adipls.ssm")).expect("ssm");
    assert_eq!(got_ssm.len() % 64, 0);
    assert!(
        got_ssm == mask_ssm_word7(&want_ssm),
        "{case_label}/ttt.adipls.ssm differs from MESA 26.4.1's"
    );
}

fn run_and_verify_control_case(
    case: &str,
    want_ierr: i32,
    extra_inputs: &[(&Path, &str)],
    extra_outputs: &[&str],
) {
    let dir = run_dir(case);
    for (src, dst_name) in extra_inputs {
        std::fs::copy(src, dir.join(dst_name)).expect(dst_name);
    }
    let deck =
        std::fs::read_to_string(control_ref(case, "deck.in")).expect("deck");
    let ierr = spyres_adipls::run_adipls_program(
        &deck,
        dir.clone(),
        Some("stdout.txt"),
    )
    .expect(case);
    assert_eq!(ierr, want_ierr, "{case} ierr mismatch");
    let want_dir = control_ref(case, "");
    assert_outputs_match_dir(&dir, &want_dir, case, extra_outputs);
    std::fs::remove_dir_all(&dir).expect("clean up");
}

#[test]
fn adipls_program_matches_mesa_adipls_test_outputs_byte_for_byte() {
    let dir = run_dir("full");
    let ierr = spyres_adipls::run_adipls_program(
        &input(),
        dir.clone(),
        Some("stdout.txt"),
    )
    .expect("program run");
    assert_eq!(ierr, 0);
    assert_outputs_match_dir(&dir, &reference(""), "adipls_program", &[]);
    std::fs::remove_dir_all(&dir).expect("clean up");
}

#[test]
fn adipls_program_second_parameter_set_matches_mesa_outputs_byte_for_byte() {
    run_and_verify_control_case("second_ok", 0, &[], &[]);
}

#[test]
fn adipls_program_truncated_second_set_exits_zero_and_matches_mesa_bytes() {
    run_and_verify_control_case("second_eof", 0, &[], &[]);
}

#[test]
fn adipls_program_irotkr_11_matches_mesa_outputs_and_rotker_byte_for_byte() {
    let omega = control_ref("irotkr11", "omega.dat");
    run_and_verify_control_case(
        "irotkr11",
        0,
        &[(&omega, "omega.dat")],
        &["obsrot.out", "rotker.mesa"],
    );
}

#[test]
fn adipls_program_itrsig_6_formatted_trial_matches_mesa_outputs_byte_for_byte() {
    let obs = control_ref("itr6", "obs.frq");
    run_and_verify_control_case("itr6", 0, &[(&obs, "obs.frq")], &[]);
}

#[test]
fn adipls_program_itrsig_4_unformatted_trial_matches_mesa_outputs_byte_for_byte()
{
    let trial = reference("ttt.adipls.ssm");
    run_and_verify_control_case("itr4", 0, &[(&trial, "trial.ssm")], &[]);
}

/// `|itrsig| >= 8` reaches past `ctrdsf(3)` (`#169`) and errors explicitly.
#[test]
fn adipls_program_itrsig_8_past_ctrdsf_returns_explicit_error() {
    let oob_dir = run_dir("itr8");
    let mut oob_lines: Vec<String> =
        input().lines().map(str::to_owned).collect();
    oob_lines.insert(5, "10 'obs.frq'".to_string());
    oob_lines[11] = "8, 220, 1, 1, 10".to_string();
    oob_lines[12] = "0, 1, 1, 0".to_string();
    let oob_deck = format!("{}\n", oob_lines.join("\n"));
    let oob_err = spyres_adipls::run_adipls_program(
        &oob_deck,
        oob_dir.clone(),
        Some("stdout.txt"),
    )
    .expect_err("itrsig=8 past ctrdsf(3)");
    assert!(oob_err.to_string().contains("ctrdsf"), "{oob_err}");
    std::fs::remove_dir_all(&oob_dir).expect("clean up");
}

#[test]
fn adipls_program_empty_next_cntrd_exits_minus_1_and_matches_mesa_bytes() {
    run_and_verify_control_case("empty", -1, &[], &[]);
}
