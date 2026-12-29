// SPDX-License-Identifier: GPL-3.0-or-later
//! Built-CLI smoke tests for the W1 hook cases (`#2399`).
//!
//! Invokes the compiled `case_run` binary with no `STAR_ALLOW_MISSING` and no
//! `STAR_LIVE_DANGEROUSLY`, exercising:
//! - `extended_convective_penetration` (`overshoot_scheme(1) = 'other'`,
//!   `warn_run_star_extras = .false.`, `max_steps = 2`), and
//! - `1M_pre_ms_to_wd` (`inlist_start_header`, explicit
//!   `STAR_REPLACEMENTS_FILE`, verifying `run.txt` logs
//!   `replacement declarations:`).

use std::path::PathBuf;
use std::process::Command;

const ONE_M_WD_DECL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/history_harness/replacements/star/1M_pre_ms_to_wd.toml"
);

struct TempOut(PathBuf);

impl TempOut {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir()
            .join(format!("spyres_w1_cli_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp out dir");
        Self(dir)
    }
}

impl Drop for TempOut {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn clean_case_cmd(header: &PathBuf) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("STAR_INLISTS", header);
    cmd
}

#[test]
fn case_run_extended_convective_penetration_two_steps() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header = mesa.join(
        "star/test_suite/extended_convective_penetration/inlist_extended_convective_penetration_header",
    );
    assert!(header.is_file(), "missing {}", header.display());
    let out = TempOut::new("ecp");
    let res = clean_case_cmd(&header)
        .env("MESA_DIR", &mesa)
        .env("STAR_START", "mod")
        .args(["-", out.0.to_str().expect("utf8 path"), "control", "2"])
        .output()
        .expect("case_run executes");
    assert!(
        res.status.success(),
        "extended_convective_penetration failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let run_txt =
        std::fs::read_to_string(out.0.join("run.txt")).expect("run.txt");
    assert!(run_txt.contains("receipts:"), "{run_txt}");
    assert!(
        run_txt.contains(
            "after_evolve says: extended_convective_penetration: end checks not reached"
        ),
        "{run_txt}"
    );
    assert!(!run_txt.contains("GOOD"), "{run_txt}");
    assert!(!run_txt.contains("BAD"), "{run_txt}");
}

#[test]
fn case_run_1m_pre_ms_to_wd_start_logs_replacement_declarations() {
    let mesa = spyres_utils::resolve_mesa_test_inputs_dir();
    let header =
        mesa.join("star/test_suite/1M_pre_ms_to_wd/inlist_start_header");
    assert!(header.is_file(), "missing {}", header.display());
    let out = TempOut::new("1mwd");
    let res = clean_case_cmd(&header)
        .env("MESA_DIR", &mesa)
        .env("STAR_REPLACEMENTS_FILE", ONE_M_WD_DECL)
        .args(["-", out.0.to_str().expect("utf8 path"), "control", "1"])
        .output()
        .expect("case_run executes");
    assert!(
        res.status.success(),
        "1M_pre_ms_to_wd start failed: {}",
        String::from_utf8_lossy(&res.stderr)
    );
    let run_txt =
        std::fs::read_to_string(out.0.join("run.txt")).expect("run.txt");
    assert!(
        run_txt.contains("replacement declarations:"),
        "expected replacement declarations line in run.txt:\n{run_txt}"
    );
}
