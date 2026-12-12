// SPDX-License-Identifier: GPL-3.0-or-later
//! The standalone ADIPLS program `adipls.c.d.x` (`program runadi`,
//! `adipls/adipack.c/adipls/main.c.d.f`; `adipls(0, ierr_param, 1, ...)`,
//! `adipls.c.d.f`) against MESA 26.4.1's own run of it on MESA's ADIPLS test
//! (`adipls/test`): standard output, `ttt.adipls.prt`, `fort.9`,
//! `agsm.mesa` and `adipls-status.log` byte for byte, and `ttt.adipls.ssm`
//! with word 7 of every record masked (an unset stack word upstream,
//! #1654). References and recipe:
//! `benchmarks/fortran_mesa/adipls_program/`,
//! `benchmarks/fortran_mesa/recipes/adipls_program.toml`.

use std::path::{Path, PathBuf};

fn reference(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/adipls_program")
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
    for f in [
        "stdout.txt",
        "ttt.adipls.prt",
        "fort.9",
        "agsm.mesa",
        "adipls-status.log",
    ] {
        let got = std::fs::read(dir.join(f)).expect(f);
        let want = std::fs::read(reference(f)).expect(f);
        assert!(got == want, "{f} differs from MESA 26.4.1's");
    }
    let got = std::fs::read(dir.join("ttt.adipls.ssm")).expect("ssm");
    let want = std::fs::read(reference("ttt.adipls.ssm")).expect("ssm");
    assert_eq!(got.len() % 64, 0);
    assert!(got == mask_ssm_word7(&want), "ttt.adipls.ssm differs");
    std::fs::remove_dir_all(&dir).expect("clean up");
}

/// A second parameter set after the first is not run: the port runs one
/// set per program run (`adipls.c.d.f:2013, 1072`).
#[test]
fn adipls_program_second_parameter_set_is_an_explicit_error() {
    let dir = run_dir("second");
    let mut text = input();
    text.push_str("mod.osc.int.out\n");
    let err = spyres_adipls::run_adipls_program(&text, dir.clone(), Some("o"))
        .expect_err("second set");
    assert!(err.to_string().contains("second parameter set"), "{err}");
    std::fs::remove_dir_all(&dir).expect("clean up");
}

/// A blank line where label 6 reads the next `cntrd` selects no input:
/// format 103 and the exit with `ierr_param = -1` (`adipls.c.d.f:1095-1098,
/// 483`).
#[test]
fn adipls_program_empty_next_cntrd_ends_with_ierr_param_minus_1() {
    let dir = run_dir("empty");
    let mut text = input();
    text.push('\n');
    let ierr = spyres_adipls::run_adipls_program(&text, dir.clone(), Some("o"))
        .expect("run");
    assert_eq!(ierr, -1);
    let out = std::fs::read_to_string(dir.join("o")).expect("stdout");
    assert!(out.contains("***** Warning. Empty cntrd:"), "{out}");
    assert!(out.ends_with(" return from s/r adipls with ierr_param = -1\n"));
    std::fs::remove_dir_all(&dir).expect("clean up");
}
