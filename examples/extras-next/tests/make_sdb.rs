// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake and wind-guard tests for `spyres_extras_next::MakeSdb` (`#2225`).

use std::path::PathBuf;

use spyres_extras_next::MakeSdb;
use spyres_next_lab::intake::{extras, CaseConfig, Class};
use spyres_next_star::hooks::StarHooks;

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn case_dir(case: &str) -> PathBuf {
    inputs().join("star/test_suite").join(case)
}

#[test]
fn make_sdb_hook_declaration_clears_intake_and_guards_winds() {
    let hdr = case_dir("make_sdb").join("inlist_make_sdb_header");

    let mut c = CaseConfig::read(&hdr, &inputs()).unwrap();
    assert!(c.report.refused_keys().contains(extras::KEY));

    let hooks = MakeSdb {
        reimers_scaling_factor: 0.0,
    };
    c.apply_declaration(hooks.declaration()).unwrap();
    let extras_class = &c
        .report
        .lines
        .iter()
        .find(|l| l.group == "extras" && l.name == extras::LINE)
        .expect("extras line")
        .class;
    assert!(
        matches!(extras_class, Class::Honoured(_)),
        "{extras_class:?}"
    );
    assert!(
        c.report.refused_keys().is_empty(),
        "refused={:?}",
        c.report.refused_keys()
    );
    hooks.guard_winds().unwrap();

    let nonzero = MakeSdb {
        reimers_scaling_factor: 0.1,
    };
    let err = nonzero.guard_winds().unwrap_err();
    assert!(err.contains("src/run_star_extras.f90:111"), "{err}");
}
