// SPDX-License-Identifier: GPL-3.0-or-later
//! Built-CLI smoke tests for `W2` hooks (`magnetic_braking` and
//! `jdot_ls_check`) through `case_run` (`#2438`).

use std::process::Command;

#[test]
fn case_run_cli_magnetic_braking_starts_and_honours_hooks() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header =
        inputs.join("star/test_suite/magnetic_braking/inlist_braking_header");
    let out = std::env::temp_dir()
        .join(format!("spyres-w2-cli-mb-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).expect("create out dir");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("STAR_INLISTS", &header)
        .arg("/nonexistent-capture")
        .arg(&out)
        .arg("control")
        .arg("2");
    let res = cmd.output().expect("run case_run");
    let stderr = String::from_utf8_lossy(&res.stderr);
    let stdout = String::from_utf8_lossy(&res.stdout);
    let combined = format!("{stdout}\n{stderr}");
    // All 13 rotation/relax/diffusion keys, use_other_torque, and
    // use_other_timestep_limit are honoured, receipts pass, model 1 completes,
    // and near-ZAMS rotation enters relax_uniform_omega before hitting the
    // explicit pre-existing `conv_premix with rotation is not supported` guard
    // (mixing.rs:546-549).
    assert!(!res.status.success(), "expected conv_premix guard stop");
    assert!(!stderr.contains("CFG_RECEIPT_"), "{stderr}");
    assert!(!stderr.contains("InvalidSetting"), "{stderr}");
    assert!(
        combined.contains("model    1"),
        "expected model 1 to complete:\n{combined}"
    );
    assert!(
        combined.contains("near-ZAMS rotation start"),
        "expected near-ZAMS rotation start:\n{combined}"
    );
    assert!(
        combined.contains("relax_uniform_omega"),
        "expected relax_uniform_omega:\n{combined}"
    );
    assert!(
        combined.contains("conv_premix with rotation is not supported"),
        "expected explicit conv_premix+rotation guard:\n{combined}"
    );
    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn case_run_cli_jdot_ls_check_attaches_hook_declaration() {
    let inputs = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = inputs.join("binary/test_suite/jdot_ls_check/inlist1");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("STAR_INLISTS", &header)
        .env("STAR_CASE_NAME", "jdot_ls_check")
        .args(["/nonexistent-capture", "/nonexistent-out", "frozen-dt", "1"]);
    let res = cmd.output().expect("run case_run");
    assert!(!res.status.success(), "expected missing capture failure");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(
        !stderr.contains("no hook declaration for it is attached"),
        "{stderr}"
    );
    assert!(!stderr.contains("use_other_torque"), "{stderr}");
}
