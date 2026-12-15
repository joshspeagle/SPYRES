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

/// A truncated second parameter set (only `cntrd`, missing `mod` records)
/// parses cleanly up to EOF and fails with a parse error rather than a blanket
/// control rejection, while a complete second parameter set runs end-to-end
/// reusing the loaded model (`adipls.c.d.f:2013, 1072`).
#[test]
fn adipls_program_runs_second_parameter_set_and_reports_truncated_eof() {
    let dir = run_dir("second_eof");
    let mut text = input();
    text.push_str("mod.osc.int.out\n");
    let err = spyres_adipls::run_adipls_program(&text, dir.clone(), Some("o"))
        .expect_err("truncated second set");
    assert!(err.to_string().contains("unexpected EOF"), "{err}");
    std::fs::remove_dir_all(&dir).expect("clean up");

    let dir2 = run_dir("second_ok");
    let mut two_sets = input();
    two_sets.push_str(
        "osc\n\
         2,0,10,1,0,0,1,1\n\
         1,100,1,1,10\n\
         0,2,2,500\n\
         0,-1,0,-1\n",
    );
    let ierr =
        spyres_adipls::run_adipls_program(&two_sets, dir2.clone(), Some("o"))
            .expect("two parameter sets");
    assert_eq!(ierr, 0);
    let agsm1 = std::fs::read(reference("agsm.mesa")).expect("ref agsm");
    let agsm2 = std::fs::read(dir2.join("agsm.mesa")).expect("two-set agsm");
    assert!(
        agsm2.len() > agsm1.len(),
        "second parameter set appended modes: {} vs {}",
        agsm2.len(),
        agsm1.len()
    );
    let stdout = std::fs::read_to_string(dir2.join("o")).expect("stdout");
    assert!(
        stdout.contains("Start iteration for l =     2.000"),
        "{stdout}"
    );
    assert_eq!(stdout.matches("Exiting adipls").count(), 1, "{stdout}");
    std::fs::remove_dir_all(&dir2).expect("clean up");
}

#[test]
fn adipls_program_irotkr_11_reads_omega_and_dumps_obsrot() {
    let dir = run_dir("irotkr11");
    std::fs::write(
        dir.join("omega.dat"),
        "# r/R omega\n0.0 1.0d-6\n0.5 1.5d-6\n1.0 2.0d-6\n",
    )
    .expect("write omega.dat");
    let mut lines: Vec<String> = input().lines().map(str::to_owned).collect();
    lines.insert(5, "12 'rotker.mesa'".to_string());
    // out record 3 (`irotkr, nprtkr, igm1kr, npgmkr, ispcpr`): set irotkr=11, ispcpr=1
    lines[21] = "11,0,0,0,1".to_string();
    // Solve l=1 so rotational splitting is exercised (`el=1`).
    lines[10] = "1,0,0,1,,,,,,,".to_string();
    let mut deck = lines.join("\n");
    deck.push_str("\nomega.dat\nobsrot.out\n");
    let ierr = spyres_adipls::run_adipls_program(&deck, dir.clone(), Some("o"))
        .expect("irotkr=11 run");
    assert_eq!(ierr, 0);
    let out = std::fs::read_to_string(dir.join("o")).expect("stdout");
    assert!(out.contains("Entering set_rotation"), "{out}");
    assert!(out.contains("Exiting set_rotation"), "{out}");
    let obsrot =
        std::fs::read_to_string(dir.join("obsrot.out")).expect("obsrot.out");
    assert!(
        obsrot.contains("Dump contents of common/cobs_param/"),
        "{obsrot}"
    );
    assert!(obsrot.contains("beta, splitting (microHz)"), "{obsrot}");
    assert!(
        std::fs::metadata(dir.join("rotker.mesa")).unwrap().len() > 0,
        "rotker.mesa should be non-empty"
    );
    std::fs::remove_dir_all(&dir).expect("clean up");
}

#[test]
fn adipls_program_itrsig_reads_formatted_and_unformatted_itrds() {
    // 1. Formatted observed frequencies (`itrsig = 6`) with `/` and `*` in `obs.frq`.
    let dir_f = run_dir("itr6");
    std::fs::write(
        dir_f.join("obs.frq"),
        "# comment\n0 1 1800.0 / slash comment\n2*1 2500.0\n",
    )
    .expect("write obs.frq");
    let mut lines: Vec<String> = input().lines().map(str::to_owned).collect();
    lines.insert(5, "10 'obs.frq'".to_string());
    lines[11] = "6, 220, 1, 1, 10".to_string();
    lines[12] = "0, 1, 1, 0".to_string();
    let deck_f = format!("{}\n", lines.join("\n"));
    let ierr_f =
        spyres_adipls::run_adipls_program(&deck_f, dir_f.clone(), Some("o"))
            .expect("itrsig=6 run");
    assert_eq!(ierr_f, 0);
    let prt =
        std::fs::read_to_string(dir_f.join("ttt.adipls.prt")).expect("prt");
    assert!(prt.contains("l   =   0.0000000"), "{prt}");
    std::fs::remove_dir_all(&dir_f).expect("clean up");

    // 2. Unformatted short summary (`itrsig = 4`) reading `ttt.adipls.ssm` on unit 10.
    let dir_u = run_dir("itr4");
    std::fs::copy(reference("ttt.adipls.ssm"), dir_u.join("trial.ssm"))
        .expect("copy trial.ssm");
    let mut lines_u: Vec<String> = input().lines().map(str::to_owned).collect();
    lines_u.insert(5, "10 'trial.ssm'".to_string());
    lines_u[11] = "4, 220, 1, 1, 10".to_string();
    lines_u[12] = "0, 1, 1, 0".to_string();
    let deck_u = format!("{}\n", lines_u.join("\n"));
    let ierr_u =
        spyres_adipls::run_adipls_program(&deck_u, dir_u.clone(), Some("o"))
            .expect("itrsig=4 run");
    assert_eq!(ierr_u, 0);
    let agsm_u = std::fs::read(dir_u.join("agsm.mesa")).expect("agsm");
    assert!(!agsm_u.is_empty());
    std::fs::remove_dir_all(&dir_u).expect("clean up");

    // 3. `|itrsig| >= 8` reaches past `ctrdsf(3)` (`#169`) and errors explicitly.
    let dir_oob = run_dir("itr8");
    let mut lines_oob: Vec<String> =
        input().lines().map(str::to_owned).collect();
    lines_oob.insert(5, "10 'obs.frq'".to_string());
    lines_oob[11] = "8, 220, 1, 1, 10".to_string();
    lines_oob[12] = "0, 1, 1, 0".to_string();
    let deck_oob = format!("{}\n", lines_oob.join("\n"));
    let err_oob = spyres_adipls::run_adipls_program(
        &deck_oob,
        dir_oob.clone(),
        Some("o"),
    )
    .expect_err("itrsig=8 past ctrdsf(3)");
    assert!(err_oob.to_string().contains("ctrdsf"), "{err_oob}");
    std::fs::remove_dir_all(&dir_oob).expect("clean up");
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
