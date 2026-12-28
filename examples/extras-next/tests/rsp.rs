// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake-declaration and verdict tests for `spyres_extras_next::RspCase`
//! (`#2407`, M3).

use std::path::PathBuf;

use spyres_extras_next::{
    pchip_eval, CaseValues, RspCase, RspCheck2ndCrossing, RspVerdict,
};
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
        ("rsp_BLAP", "inlist_rsp_BLAP_header"),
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
        if case == "rsp_BLAP" {
            for key in ["use_pc", "use_skye"] {
                let line = c
                    .report
                    .lines
                    .iter()
                    .find(|l| l.group == "eos" && l.name == key)
                    .unwrap_or_else(|| panic!("missing eos {key}"));
                assert!(
                    matches!(line.class, Class::Honoured(_)),
                    "{key}: {:?}",
                    line.class
                );
            }
        }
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
                Class::Honoured(note) => {
                    assert!(note.contains("file_type 32780"), "{note}");
                }
                other => {
                    panic!(
                        "expected Honoured for save_model_when_terminate, got {other:?}"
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

    let save_stage1 =
        RspCase::from_values("rsp_save_and_load_file", &StaticVals(&[]))
            .unwrap()
            .unwrap();
    assert_eq!(save_stage1.rsp_verdict(3.923_960, None, -1.0e-9), None);
}

#[test]
fn rsp_save_and_load_file_declarations_clear_both_stage_headers() {
    let stage1_hdr =
        case_dir("rsp_save_and_load_file").join("inlist_rsp_save_file_header");
    let stage2_hdr =
        case_dir("rsp_save_and_load_file").join("inlist_rsp_load_file_header");

    let mut c1 = CaseConfig::read(&stage1_hdr, &inputs()).unwrap();
    assert!(c1.report.refused_keys().contains(extras::KEY));
    let h1 = RspCase::from_values("rsp_save_and_load_file", &StaticVals(&[]))
        .unwrap()
        .unwrap();
    c1.apply_declaration(h1.declaration()).unwrap();
    assert!(
        !c1.report.refused_keys().contains(extras::KEY),
        "stage1 extras stayed refused"
    );

    let mut c2 = CaseConfig::read(&stage2_hdr, &inputs()).unwrap();
    assert!(c2.report.refused_keys().contains(extras::KEY));
    let h2 = RspCase::from_values(
        "rsp_save_and_load_file",
        &StaticVals(&[("x_integer_ctrl(1)", "10"), ("x_ctrl(1)", "3.92396d0")]),
    )
    .unwrap()
    .unwrap();
    c2.apply_declaration(h2.declaration()).unwrap();
    assert!(
        !c2.report.refused_keys().contains(extras::KEY),
        "stage2 extras stayed refused"
    );
    assert!(
        !c2.report.refused_keys().contains("x_integer_ctrl(1)"),
        "stage2 x_integer_ctrl(1) stayed refused"
    );
    assert!(
        !c2.report.refused_keys().contains("x_ctrl(1)"),
        "stage2 x_ctrl(1) stayed refused"
    );
    let good = h2
        .rsp_verdict(3.923_960, Some(3.923_96), -2.96e-8)
        .expect("stage2 verdict");
    assert!(good.starts_with("good match for period "), "{good}");
}

#[test]
fn rsp_check_2nd_crossing_declaration_and_pchip_interpolation() {
    let hdr = case_dir("rsp_check_2nd_crossing")
        .join("inlist_rsp_check_2nd_crossing_header");
    let mut c = CaseConfig::read(&hdr, &inputs()).unwrap();
    assert!(c.report.refused_keys().contains(extras::KEY));
    assert!(c
        .report
        .refused_keys()
        .contains("use_other_rsp_build_model"));

    let h = RspCheck2ndCrossing::from_values(&StaticVals(&[
        ("x_ctrl(1)", "100d0"),
        ("x_integer_ctrl(1)", "6"),
        ("x_integer_ctrl(2)", "1"),
        ("x_integer_ctrl(3)", "2"),
        ("x_integer_ctrl(4)", "4"),
        ("x_integer_ctrl(5)", "5"),
        ("x_character_ctrl(1)", "'history_logs/history_7M.data'"),
        ("x_character_ctrl(2)", "'7B_2nd_crossing.data'"),
    ]))
    .unwrap();
    c.apply_declaration(h.declaration()).unwrap();
    assert!(
        !c.report.refused_keys().contains(extras::KEY),
        "extras stayed refused"
    );
    assert!(
        !c.report
            .refused_keys()
            .contains("use_other_rsp_build_model"),
        "use_other_rsp_build_model stayed refused"
    );
    assert!(
        c.report.refused_keys().is_empty(),
        "unexpected refusals: {:?}",
        c.report.refused_keys()
    );

    // Steffen PCHIP matches linear data identically (both ascending and
    // descending x) and brackets the zero-crossing root monotonically.
    let xs_asc = [-0.02_f64, -0.01, 0.01, 0.02];
    let ys_asc = [4900.0_f64, 5000.0, 5200.0, 5300.0];
    let r_asc = pchip_eval(&xs_asc, &ys_asc, 0.0).unwrap();
    assert!((r_asc - 5100.0).abs() < 1.0e-12, "r_asc={r_asc}");

    let xs_desc = [0.02_f64, 0.01, -0.01, -0.02];
    let ys_desc = [5800.0_f64, 5900.0, 6100.0, 6200.0];
    let r_desc = pchip_eval(&xs_desc, &ys_desc, 0.0).unwrap();
    assert!((r_desc - 6000.0).abs() < 1.0e-12, "r_desc={r_desc}");

    let xs_red = [-0.027_407, -0.010_597, 0.005_147, 0.021_116];
    let ys_red = [4875.103, 4979.417, 5079.653, 5182.735];
    let r_red = pchip_eval(&xs_red, &ys_red, 0.0).unwrap();
    assert!(
        (4979.417..5079.653).contains(&r_red),
        "red edge out of bracket: {r_red}"
    );
}
