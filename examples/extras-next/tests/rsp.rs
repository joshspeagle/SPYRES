// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake-declaration and verdict tests for `spyres_extras_next::RspCase`
//! (`#2407`, M3).

use std::path::PathBuf;

use spyres_extras_next::{CaseValues, RspCase, RspVerdict};
use spyres_next_lab::intake::{extras, CaseConfig, Class};
use spyres_next_star::hooks::StarHooks;

struct StaticVals<'a>(&'a [(&'a str, &'a str)]);

impl CaseValues for StaticVals<'_> {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_owned())
    }
}

fn inputs() -> PathBuf {
    spyres_utils::resolve_mesa_test_inputs_dir()
}

fn case_dir(case: &str) -> PathBuf {
    inputs().join("star/test_suite").join(case)
}

#[test]
fn rsp_case_declarations_clear_intake_on_available_siblings() {
    let cases = [
        ("rsp_Cepheid", "inlist_rsp_Cepheid_header"),
        ("rsp_BEP", "inlist_rsp_BEP_header"),
        ("rsp_Cepheid_6M", "inlist_rsp_Cepheid_header"),
        ("rsp_RR_Lyrae", "inlist_rsp_RR_Lyrae_header"),
        ("rsp_Delta_Scuti", "inlist_rsp_Delta_Scuti_header"),
        ("rsp_Type_II_Cepheid", "inlist_rsp_Type_II_Cepheid_header"),
    ];
    let mut checked = 0_usize;
    for (case, hdr_name) in cases {
        let hdr = case_dir(case).join(hdr_name);
        if !hdr.exists() {
            assert_ne!(case, "rsp_Cepheid", "rsp_Cepheid must exist");
            continue;
        }
        let mut c = CaseConfig::read(&hdr, &inputs()).unwrap();
        assert!(c.report.refused_keys().contains(extras::KEY), "{case}");
        let vals = StaticVals(&[
            ("x_integer_ctrl(1)", "10"),
            ("x_ctrl(1)", "3.92305d0"),
        ]);
        let hooks = RspCase::from_values(case, &vals).unwrap().expect(case);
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
            "{case}: {extras_class:?}"
        );
        assert!(
            c.report.refused_keys().is_empty(),
            "{case}: refused={:?}",
            c.report.refused_keys()
        );
        if case == "rsp_Cepheid" {
            let save_line = c
                .report
                .lines
                .iter()
                .find(|l| {
                    l.group == "star_job"
                        && l.name == "save_model_when_terminate"
                })
                .expect("save_model_when_terminate line");
            match &save_line.class {
                Class::OutputMissing(note) => {
                    assert!(note.contains("not written yet"), "{note}");
                }
                other => {
                    panic!(
                        "expected OutputMissing for save_model_when_terminate, got {other:?}"
                    );
                }
            }
        }
        checked += 1;
    }
    assert!(checked >= 1);
}

#[test]
fn rsp_verdict_checks_energy_and_period_with_case_tolerances() {
    let cepheid = RspCase::from_values(
        "rsp_Cepheid",
        &StaticVals(&[("x_integer_ctrl(1)", "10"), ("x_ctrl(1)", "3.92305d0")]),
    )
    .unwrap()
    .unwrap();
    assert!(matches!(
        cepheid.verdict(3.923_960, -3.865e-10),
        RspVerdict::GoodMatch { .. }
    ));
    assert!(matches!(
        cepheid.verdict(3.923_960, 2.0e-5),
        RspVerdict::BadEnergy { .. }
    ));
    assert!(matches!(
        cepheid.verdict(3.95, -1.0e-9),
        RspVerdict::BadPeriod { .. }
    ));

    let type_ii = RspCase::from_values(
        "rsp_Type_II_Cepheid",
        &StaticVals(&[("x_integer_ctrl(1)", "10"), ("x_ctrl(1)", "1.73724d0")]),
    )
    .unwrap()
    .unwrap();
    assert!(matches!(
        type_ii.verdict(1.76, 5.0e-5),
        RspVerdict::GoodMatch { .. }
    ));
    assert!(matches!(
        type_ii.verdict(1.76, 2.0e-4),
        RspVerdict::BadEnergy { .. }
    ));
    assert!(matches!(
        type_ii.verdict(1.78, 5.0e-5),
        RspVerdict::BadPeriod { .. }
    ));

    let good = cepheid
        .rsp_verdict(3.923_960, Some(3.923_05), -3.865e-10)
        .expect("cepheid good");
    assert!(good.starts_with("good match for period "), "{good}");
    let bad_e = cepheid
        .rsp_verdict(3.923_960, Some(3.923_05), 2.0e-5)
        .expect("cepheid bad energy");
    assert!(bad_e.starts_with("*** BAD rel_run_E_error *** "), "{bad_e}");
    let bad_p = type_ii
        .rsp_verdict(1.78, Some(1.737_24), 5.0e-5)
        .expect("type ii bad period");
    assert!(bad_p.starts_with("*** BAD *** "), "{bad_p}");
    let type_ii_good = type_ii
        .rsp_verdict(1.76, Some(1.737_24), 5.0e-5)
        .expect("type ii good");
    assert!(
        type_ii_good.starts_with("good match for period "),
        "{type_ii_good}"
    );
    let unset = RspCase::from_values(
        "rsp_Cepheid",
        &StaticVals(&[("x_integer_ctrl(1)", "10")]),
    )
    .unwrap()
    .unwrap();
    assert_eq!(unset.rsp_verdict(3.923_960, None, -1.0e-9), None);
}
