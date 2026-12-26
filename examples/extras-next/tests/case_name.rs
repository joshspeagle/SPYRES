// SPDX-License-Identifier: GPL-3.0-or-later
//! `case_run` finds a case's hooks by `STAR_CASE_NAME` when the case
//! files are a copy in a directory of another name (`#2225`), as the start
//! check names the case.

use std::path::{Path, PathBuf};
use std::process::Command;

/// A copy of `c13_pocket`'s inlists and extras in a directory named
/// `copied_case`; removed on drop.
struct CaseCopy(PathBuf);

impl CaseCopy {
    fn new() -> Self {
        let from = spyres_utils::resolve_mesa_test_inputs_dir()
            .join("star/test_suite/c13_pocket");
        let root = std::env::temp_dir()
            .join(format!("spyres_case_name_{}", std::process::id()));
        let to = root.join("copied_case");
        std::fs::create_dir_all(to.join("src")).expect("scratch dir");
        for e in std::fs::read_dir(&from).expect("c13_pocket inputs") {
            let p = e.expect("entry").path();
            let name = p.file_name().expect("name").to_string_lossy();
            if name.starts_with("inlist") || name == "history_columns.list" {
                std::fs::copy(&p, to.join(&*name)).expect("copy");
            }
        }
        std::fs::copy(
            from.join("src/run_star_extras.f90"),
            to.join("src/run_star_extras.f90"),
        )
        .expect("copy extras");
        Self(root)
    }

    fn header(&self) -> PathBuf {
        self.0.join("copied_case/inlist_c13_pocket_header")
    }
}

impl Drop for CaseCopy {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `case_run` on the copy, with `STAR_CASE_NAME` if given; returns its
/// error text (it fails on the case's refusals before any capture).
fn refusal(header: &Path, case_name: Option<&str>) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_case_run"));
    for (k, _) in std::env::vars() {
        if k.starts_with("STAR_") {
            cmd.env_remove(k);
        }
    }
    cmd.env("STAR_INLISTS", header);
    if let Some(n) = case_name {
        cmd.env("STAR_CASE_NAME", n);
    }
    cmd.args(["/nonexistent-capture", "/nonexistent-out", "frozen-dt", "1"]);
    let out = cmd.output().expect("case_run runs");
    assert!(!out.status.success(), "the copy was accepted");
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn a_copied_case_takes_its_hooks_from_star_case_name() {
    let copy = CaseCopy::new();
    let no_hooks = "no hook declaration for it is attached";
    // Under the copy's own directory name there are no hooks: the extras
    // and the part number they read are refused.
    let e = refusal(&copy.header(), None);
    assert!(e.contains(no_hooks), "{e}");
    assert!(e.contains("x_integer_ctrl(1) = 4"), "{e}");
    // Named as the case, its hooks are attached and declare both.
    let e = refusal(&copy.header(), Some("c13_pocket"));
    assert!(!e.contains(no_hooks), "{e}");
    assert!(!e.contains("x_integer_ctrl(1)"), "{e}");
}
