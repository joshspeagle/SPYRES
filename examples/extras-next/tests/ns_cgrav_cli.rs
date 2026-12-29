// SPDX-License-Identifier: GPL-3.0-or-later
//! Built-CLI smoke tests for `ns_c` and `ns_h` (`use_other_cgrav` and the
//! five `&eos` PC/Skye blend controls exercised through `case_run`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn run_case_cli(
    case: &str,
    header_name: &str,
    decl_rel: Option<&str>,
    expected_honoured: &[&str],
) {
    let mesa_dir =
        PathBuf::from(std::env::var_os("MESA_DIR").unwrap_or_else(|| {
            spyres_utils::resolve_mesa_test_inputs_dir().into()
        }));
    let src_dir = mesa_dir.join("star/test_suite").join(case);
    let header = src_dir.join(header_name);
    if !header.is_file() {
        eprintln!("skipping {case} CLI smoke: missing {}", header.display());
        return;
    }
    let tmp = std::env::temp_dir()
        .join(format!("spyres-ns-cgrav-{case}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    let out_dir = tmp.join("out");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    cmd.arg("-")
        .arg(&out_dir)
        .arg("control")
        .arg("2")
        .current_dir(&src_dir)
        .env("MESA_DIR", &mesa_dir)
        .env("STAR_CASE_NAME", case)
        .env("STAR_INLISTS", &header)
        .env("STAR_START", "mod")
        .env("RAYON_NUM_THREADS", "2")
        .env("OMP_NUM_THREADS", "1")
        .env_remove("STAR_ALLOW_MISSING")
        .env_remove("STAR_LIVE_DANGEROUSLY")
        .env_remove("STAR_REPLACEMENTS_DIR");
    if let Some(rel) = decl_rel {
        let decl = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rel);
        cmd.env("STAR_REPLACEMENTS_FILE", decl);
    } else {
        cmd.env_remove("STAR_REPLACEMENTS_FILE");
    }

    let output = cmd.output().expect("execute case_run");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{case} failed ({}):\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    let intake = fs::read_to_string(out_dir.join("intake.txt"))
        .expect("read intake.txt");
    for key in expected_honoured {
        let lower = intake.to_ascii_lowercase();
        assert!(
            lower.lines().any(|l| {
                let mut cols = l.split('\t');
                cols.next() == Some("read") && cols.nth(1) == Some(*key)
            }),
            "{case} intake.txt missing honoured (`read`) `{key}`:\n{intake}"
        );
    }
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn ns_c_cli_honours_cgrav_and_pc_limits() {
    run_case_cli(
        "ns_c",
        "inlist_to_c_flash_header",
        None,
        &["use_other_cgrav", "logrho1_pc_limit", "logrho2_pc_limit"],
    );
}

#[test]
fn ns_h_cli_honours_cgrav_and_skye_blend_controls() {
    run_case_cli(
        "ns_h",
        "inlist_add_he_layer_header",
        Some("benchmarks/history_harness/replacements/star/ns_h.toml"),
        &[
            "use_other_cgrav",
            "use_simple_skye_blends",
            "logrho_min_for_any_skye",
            "logrho_min_for_all_skye",
        ],
    );
}
