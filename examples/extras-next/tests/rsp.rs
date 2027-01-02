// SPDX-License-Identifier: GPL-3.0-or-later
//! Intake-declaration and verdict tests for `spyres_extras_next::RspCase`
//! (`#2407`, M3).

use std::path::PathBuf;

use spyres_extras_next::{
    apply_gyre_modes, pchip_eval, CaseValues, GyreModeData, RspCase,
    RspCheck2ndCrossing, RspGyre, RspVerdict,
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

    let save_load = RspCase::from_values(
        "rsp_save_and_load_file",
        &StaticVals(&[("x_integer_ctrl(1)", "10"), ("x_ctrl(1)", "3.92305d0")]),
    )
    .unwrap()
    .unwrap();
    assert!(matches!(
        save_load.verdict(3.923_960, -5.0e-6),
        RspVerdict::GoodMatch { .. }
    ));
    assert!(matches!(
        save_load.verdict(3.923_960, 2.0e-5),
        RspVerdict::BadEnergy { .. }
    ));
    assert!(matches!(
        save_load.verdict(3.94, -5.0e-6),
        RspVerdict::BadPeriod { .. }
    ));

    let good = cepheid
        .rsp_verdict(3.923_960, Some(3.923_05), -3.865e-10)
        .expect("cepheid good");
    assert!(good.starts_with("good match for period "), "{good}");
    assert!(
        good.contains("rel_run_E_err") && good.contains("limit 1e-2 d"),
        "{good}"
    );
    let bad_e = cepheid
        .rsp_verdict(3.923_960, Some(3.923_05), 2.0e-5)
        .expect("cepheid bad energy");
    assert!(bad_e.starts_with("*** BAD rel_run_E_error *** "), "{bad_e}");
    assert!(bad_e.contains("limit 1e-5"), "{bad_e}");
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

#[test]
fn rsp_gyre_declaration_clears_intake_and_applies_modes() {
    let hdr = case_dir("rsp_gyre").join("inlist_rsp_gyre_header");
    let mut c = CaseConfig::read(&hdr, &inputs()).unwrap();
    assert!(c.report.refused_keys().contains(extras::KEY));
    assert!(c
        .report
        .refused_keys()
        .contains("use_other_rsp_linear_analysis"));
    let vals =
        StaticVals(&[("x_integer_ctrl(1)", "10"), ("x_ctrl(1)", "1.49298d0")]);
    let hook = RspGyre::from_values(&vals).unwrap();
    c.apply_declaration(hook.declaration()).unwrap();
    assert!(
        c.report.refused_keys().is_empty(),
        "rsp_gyre refused={:?}",
        c.report.refused_keys()
    );
    assert!(hook.uses_rsp_linear_analysis());
    let good = hook
        .rsp_verdict(1.493, Some(1.492_98), -1.0e-8)
        .expect("rsp_gyre verdict");
    assert!(good.starts_with("good match for period "), "{good}");

    let out_dir = std::env::temp_dir()
        .join(format!("spyres-rsp-gyre-test-{}", std::process::id()));
    std::fs::create_dir_all(&out_dir).unwrap();
    let mode =
        |n_pg: i32, freq: f64, freq_im: f64, xi: Vec<f64>| GyreModeData {
            n_pg,
            freq_re: freq,
            freq_im,
            x: vec![0.25, 0.5, 0.75, 1.0],
            xi_r: xi.into_iter().map(|v| (v, 0.0)).collect(),
            xi_h: vec![(0.0, 0.0); 4],
            dw_dx: vec![0.0; 4],
        };
    let modes = [
        mode(1, 0.5, 1.0e-3, vec![0.1, 0.2, 0.4, 1.0]),
        mode(2, 1.0, -2.0e-3, vec![0.1, -0.1, 0.3, 1.0]),
    ];
    // `velkm = 0` keeps velocities strictly zero and picks `mode_idx = 1`.
    let (v0, p0) =
        apply_gyre_modes(5, 1, 0.0, 0.0, 0.0, &modes, &out_dir).unwrap();
    assert_eq!(v0, vec![0.0; 5]);
    assert!((p0 - 1.0).abs() < 1.0e-15);
    assert!(out_dir.join("eigfunc.1.dat").is_file());
    assert!(out_dir.join("eigfunc.2.dat").is_file());
    let gyre_tsv = std::fs::read_to_string(out_dir.join("gyre_modes.tsv"))
        .expect("gyre_modes.tsv written");
    let tsv_lines: Vec<&str> = gyre_tsv.lines().collect();
    assert_eq!(
        tsv_lines[0],
        "n_pg\tfreq_hz\tfreq_im_hz\tperiod_s\tperiod_d\tgrowth_days\tgrowth_rate"
    );
    assert_eq!(tsv_lines.len(), 3);
    let r1: Vec<&str> = tsv_lines[1].split('\t').collect();
    assert_eq!(r1[0], "1");
    let p1_d: f64 = r1[4].parse().expect("period_d");
    assert!((p1_d - 2.0 / 86_400.0).abs() < 1.0e-18);
    let g1_days: f64 = r1[5].parse().expect("growth_days");
    let want_g1_days = 1.0 / (std::f64::consts::TAU * 86_400.0 * 1.0e-3);
    assert!((g1_days - want_g1_days).abs() <= 1.0e-12 * want_g1_days);
    let g1_rate: f64 = r1[6].parse().expect("growth_rate");
    let want_g1_rate = 4.0 * std::f64::consts::PI * 1.0e-3 / 0.5;
    assert!((g1_rate - want_g1_rate).abs() <= 1.0e-14 * want_g1_rate);
    let r2: Vec<&str> = tsv_lines[2].split('\t').collect();
    assert_eq!(r2[0], "2");
    assert_eq!(r2[5], "nan");
    let g2_rate: f64 = r2[6].parse().expect("damped growth_rate");
    let want_g2_rate = 4.0 * std::f64::consts::PI * (-2.0e-3) / 1.0;
    assert!((g2_rate - want_g2_rate).abs() <= 1.0e-14 * want_g2_rate.abs());

    // Non-zero kick scales surface velocity to `1e5 * velkm` cm/s.
    let (v1, p1) =
        apply_gyre_modes(5, 0, 0.0, 0.0, 2.0, &modes, &out_dir).unwrap();
    assert!((p1 - 2.0).abs() < 1.0e-15);
    assert!((v1[0] - 2.0e5).abs() < 1.0e-9);
    assert!((v1[1] - 2.0e5).abs() < 1.0e-9);

    // `n_pg < 1` fails cleanly (#169).
    let bad = [mode(0, 0.5, 0.0, vec![0.1, 0.2, 0.4, 1.0])];
    let err =
        apply_gyre_modes(5, 0, 0.0, 0.0, 0.0, &bad, &out_dir).unwrap_err();
    assert!(err.contains("n_pg=0"), "{err}");
    let _ = std::fs::remove_dir_all(&out_dir);
}
