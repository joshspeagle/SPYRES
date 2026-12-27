// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake checks for `test_case_template` and `test_memory` (`#2225`, Q1).
//! `make_sdb`'s hook test lives in `examples/extras-next/tests/make_sdb.rs`
//! alongside `spyres_extras_next::MakeSdb`.

use std::path::PathBuf;

use spyres_next_lab::intake::{extras, CaseConfig, Class};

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
fn test_memory_without_extras_stays_refused() {
    let root = spyres_utils::resolve_mesa_test_inputs_dir();
    let c =
        CaseConfig::read(&case_path("test_memory", "inlist"), &root).unwrap();
    assert!(
        matches!(
            class_of_extras(&c),
            Class::Refused { key, .. } if key == extras::KEY
        ),
        "{:?}",
        class_of_extras(&c)
    );
    assert!(c.report.refused_keys().contains(extras::KEY));
}
