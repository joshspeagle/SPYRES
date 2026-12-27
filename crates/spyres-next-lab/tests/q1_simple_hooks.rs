// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake and hook-declaration checks for the three Q1 simple-hook MESA
//! `26.4.1` star test-suite cases (`make_sdb`, `test_case_template`,
//! `test_memory`).

use std::path::PathBuf;

use spyres_next_lab::intake::{extras, CaseConfig, Class};
use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StartView,
    StepAction,
};

fn case_path(case: &str, file: &str) -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
        .join("star/test_suite")
        .join(case)
        .join(file)
}

fn class_of_extras(c: &CaseConfig) -> &Class {
    &c.report
        .lines
        .iter()
        .find(|l| l.group == "extras" && l.name == extras::LINE)
        .expect("extras line")
        .class
}

/// SHA-256 of `star/test_suite/make_sdb/src/run_star_extras.f90` at MESA
/// `26.4.1`.
const MAKE_SDB_SHA256: &str =
    "eb465cc5c9dc70fbe2325a8afad8868096668a5083ea3199b73cb509200c3746";

/// `make_sdb`'s `x_ctrl` reads in `extras_startup` and `extras_check_model`.
/// With `Reimers_scaling_factor = 0` and `Blocker_scaling_factor = 0` (the
/// case's defaults in `inlist_make_sdb`), both routines are exact no-ops and
/// the `retry` branch at `src/run_star_extras.f90:111` is unreachable.
const MAKE_SDB_CONTROLS: &[ControlDecl] = &[
    ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("extras_startup/extras_check_model"),
        reads: "src/run_star_extras.f90:68, 101",
    },
    ControlDecl {
        name: "x_ctrl(2)",
        usage: ControlUse::Hook("extras_check_model"),
        reads: "src/run_star_extras.f90:102",
    },
];

static MAKE_SDB_DECLARATION: Declaration = Declaration {
    extras_sha256: MAKE_SDB_SHA256,
    controls: MAKE_SDB_CONTROLS,
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Minimal wind-guard hook set for `star/test_suite/make_sdb`.
///
/// Reproduces `extras_startup` and `extras_check_model` as exact no-ops when
/// `Reimers_scaling_factor == 0.0`, and refuses non-zero wind scaling because
/// the retry branch (`src/run_star_extras.f90:111`) and mutable wind hook are
/// not wired.
struct MakeSdbExtras {
    reimers_scaling_factor: f64,
}

impl MakeSdbExtras {
    const fn new(reimers_scaling_factor: f64) -> Self {
        Self {
            reimers_scaling_factor,
        }
    }

    fn guard_winds(&self) -> Result<(), String> {
        if self.reimers_scaling_factor == 0.0 {
            Ok(())
        } else {
            Err(format!(
                "make_sdb extras retry branch (src/run_star_extras.f90:111) \
                 requires Reimers_scaling_factor == 0 (got {})",
                self.reimers_scaling_factor
            ))
        }
    }
}

impl StarHooks for MakeSdbExtras {
    fn declaration(&self) -> &Declaration {
        &MAKE_SDB_DECLARATION
    }

    fn startup(&mut self, _view: &StartView<'_>) -> Result<(), String> {
        self.guard_winds()
    }

    fn check_model(
        &mut self,
        _view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        self.guard_winds().map(|()| StepAction::Continue)
    }
}

#[test]
fn test_case_template_extras_are_honoured_and_zbase_stays_refused() {
    let root = spyres_utils::resolve_mesa_test_inputs_dir();
    for file in ["inlist_start", "inlist_x_header"] {
        let c = CaseConfig::read(&case_path("test_case_template", file), &root)
            .unwrap();
        assert!(
            matches!(class_of_extras(&c), Class::Honoured(_)),
            "{file}: {:?}",
            class_of_extras(&c)
        );
        let refused = c.report.refused_keys();
        // `test_case_template` leaves `Zbase` unset with default
        // `use_Type2_opacities = .true.`, matching MESA's stop at
        // `kap_eval.f90:520-526`.
        assert_eq!(refused.len(), 1, "{file}: refused={refused:?}");
        assert!(refused.contains("zbase"), "{file}: refused={refused:?}");
    }
}

#[test]
fn test_memory_missing_extras_uses_default_with_no_refusals() {
    let root = spyres_utils::resolve_mesa_test_inputs_dir();
    let c =
        CaseConfig::read(&case_path("test_memory", "inlist"), &root).unwrap();
    let line = c
        .report
        .lines
        .iter()
        .find(|l| l.group == "extras" && l.name == extras::LINE)
        .expect("extras line");
    assert_eq!(line.value, "(absent)");
    assert!(matches!(line.class, Class::Honoured(_)), "{:?}", line.class);
    assert!(
        c.report.refused_keys().is_empty(),
        "refused={:?}",
        c.report.refused_keys()
    );
}

#[test]
fn make_sdb_hook_declaration_clears_intake_and_guards_winds() {
    let root = spyres_utils::resolve_mesa_test_inputs_dir();
    let hdr = case_path("make_sdb", "inlist_make_sdb_header");

    let mut c = CaseConfig::read(&hdr, &root).unwrap();
    assert!(c.report.refused_keys().contains("run_star_extras"));

    let hooks = MakeSdbExtras::new(0.0);
    c.apply_declaration(hooks.declaration()).unwrap();
    assert!(
        matches!(class_of_extras(&c), Class::Honoured(_)),
        "{:?}",
        class_of_extras(&c)
    );
    assert!(
        c.report.refused_keys().is_empty(),
        "refused={:?}",
        c.report.refused_keys()
    );
    hooks.guard_winds().unwrap();

    let nonzero = MakeSdbExtras::new(0.1);
    let err = nonzero.guard_winds().unwrap_err();
    assert!(err.contains("src/run_star_extras.f90:111"), "{err}");
}
