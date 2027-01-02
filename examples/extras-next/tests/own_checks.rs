// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for the strict end-of-run check rule (`00:24Z`): every check
//! prints `(checked, value, limit, GOOD|BAD)`, treats `0 checked` as `BAD`,
//! and returns `Err` on `BAD` so the run exits non-zero.

use spyres_extras_next::{
    check_accretion_profile, evaluate_checks, CaseValues, Dynamo15M,
    OpMonoCheck, RangeCheck, SemiconvectionCheck, Thermohaline1M,
    WdAccSmallDmCheck, WdDiffusionCheck,
};
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_star::consts::{M_SUN, R_SUN};
use spyres_next_star::hooks::{CheckVerdict, EndDiags, EndView, StarHooks};
use spyres_next_star::mlt::MixClass;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::species::Species;

struct MapValues(&'static [(&'static str, &'static str)]);

impl CaseValues for MapValues {
    fn value(&self, name: &str) -> Option<String> {
        self.0
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_owned())
    }
}

fn minimal_state(nz: usize, m_msun: f64, model_number: u64) -> State {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let dm = vec![m_msun * M_SUN / (nz as f64); nz];
    let mut x = SpeciesMajor::zeros(sp.names().len(), nz);
    for k in 0..nz {
        x.set(sp.h1, k, 0.7);
        x.set(sp.he4, k, 0.28);
        if let Some(c12) = sp.c12 {
            x.set(c12, k, 0.02);
        }
    }
    State {
        dm,
        ln_rho: vec![2.0_f64.ln(); nz],
        ln_t: vec![1.0e7_f64.ln(); nz],
        ln_r: (0..nz)
            .map(|k| ((nz - k) as f64 / nz as f64 * R_SUN).ln())
            .collect(),
        lum: vec![3.828e33; nz],
        u: None,
        vel: None,
        j_rot: None,
        x,
        age: 1.0e7,
        dt: 1.0e5,
        model_number,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        fields: Vec::new(),
    }
}

#[test]
fn evaluate_checks_treats_zero_checked_and_out_of_range_as_bad() {
    let zero = evaluate_checks("case", &[], &[]).expect("ending");
    assert_eq!(zero.verdict, CheckVerdict::Failed);
    let zero_l = zero.lines.last().unwrap();
    assert!(
        zero_l.contains("0 checked") && zero_l.contains("BAD"),
        "{zero_l}"
    );

    let ok = evaluate_checks(
        "case",
        &[RangeCheck {
            name: "q",
            value: 2.0,
            low: 1.0,
            high: 3.0,
        }],
        &[],
    )
    .expect("in range");
    assert_eq!(ok.verdict, CheckVerdict::Passed);
    assert!(ok.lines[0].contains("GOOD"), "{}", ok.lines[0]);

    let bad = evaluate_checks(
        "case",
        &[RangeCheck {
            name: "q",
            value: 4.0,
            low: 1.0,
            high: 3.0,
        }],
        &[],
    )
    .expect("ending");
    assert_eq!(bad.verdict, CheckVerdict::Failed);
    assert!(bad.lines.last().unwrap().contains("BAD"), "{:?}", bad.lines);

    // Any missing required field must also fail the verdict as BAD.
    let miss = evaluate_checks(
        "case",
        &[RangeCheck {
            name: "q",
            value: 2.0,
            low: 1.0,
            high: 3.0,
        }],
        &["missing_field"],
    )
    .expect("ending");
    assert_eq!(miss.verdict, CheckVerdict::Failed);
    let miss_l = miss.lines.last().unwrap();
    assert!(
        miss_l.contains("1 missing") && miss_l.contains("BAD"),
        "{miss_l}"
    );
}

#[test]
fn op_mono_check_good_and_zero_steps_bad() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let s0 = minimal_state(4, 1.4, 0);
    let r0 = Report::new(&s0, &sp, &[], ReportControls::default());
    let mut h = OpMonoCheck;
    let err = h
        .after_evolve(&EndView {
            state: &s0,
            species: &sp,
            report: &r0,
            stop: "init",
            brunt_n2_comp: None,
            end_diags: None,
        })
        .unwrap()
        .expect("ending");
    assert_eq!(err.verdict, CheckVerdict::Failed);
    let err_l = err.lines.last().unwrap();
    assert!(
        err_l.contains("0 checked") && err_l.contains("BAD"),
        "{err_l}"
    );

    let s1 = minimal_state(4, 1.4, 10);
    let r1 = Report::new(&s1, &sp, &[], ReportControls::default());
    let ok = h
        .after_evolve(&EndView {
            state: &s1,
            species: &sp,
            report: &r1,
            stop: "max_model_number",
            brunt_n2_comp: None,
            end_diags: None,
        })
        .unwrap()
        .expect("ending");
    assert_eq!(ok.verdict, CheckVerdict::Passed);
    assert!(ok.lines[0].contains("GOOD"), "{}", ok.lines[0]);
}

#[test]
fn wd_acc_small_dm_profile_good_bad_and_zero_accreted_bad() {
    // 0 accreted mass -> 0 checked -> BAD.
    let zero =
        check_accretion_profile(&[1.0e20; 4], &[0.7; 4], 0.0, 0.7, 0.0, 0.0)
            .expect("ending");
    assert_eq!(zero.verdict, CheckVerdict::Failed);
    let zero_l = zero.lines.last().unwrap();
    assert!(
        zero_l.contains("0 checked") && zero_l.contains("BAD"),
        "{zero_l}"
    );

    // Clean step profile: 10 zones of 1e24 g each; accreted = 4e24 g.
    let dm = vec![1.0e24; 10];
    let mut h1 = vec![0.0; 10];
    for x in &mut h1[..4] {
        *x = 0.7;
    }
    let m0 = 0.0;
    let ok = check_accretion_profile(&dm, &h1, 4.0e24, 0.7, 0.0, m0)
        .expect("clean accretion profile");
    assert_eq!(ok.verdict, CheckVerdict::Passed);
    assert!(ok.lines.last().unwrap().contains("GOOD"), "{:?}", ok.lines);

    // Corrupted accreted layer -> BAD -> Failed verdict (ending preserved).
    h1[0] = 0.2;
    let bad = check_accretion_profile(&dm, &h1, 4.0e24, 0.7, 0.0, m0)
        .expect("ending");
    assert_eq!(bad.verdict, CheckVerdict::Failed);
    assert!(bad.lines.last().unwrap().contains("BAD"), "{:?}", bad.lines);
}

#[test]
fn unconfigured_wd_acc_and_wd_diffusion_and_dynamo_return_bad() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let s = minimal_state(4, 1.0, 5);
    let r = Report::new(&s, &sp, &[], ReportControls::default());
    let view = EndView {
        state: &s,
        species: &sp,
        report: &r,
        stop: "max_steps",
        brunt_n2_comp: None,
        end_diags: None,
    };
    let empty = MapValues(&[]);
    let err_acc = WdAccSmallDmCheck::from_values(&empty)
        .after_evolve(&view)
        .unwrap()
        .expect("ending");
    assert_eq!(err_acc.verdict, CheckVerdict::Failed);
    let acc_l = err_acc.lines.last().unwrap();
    assert!(acc_l.contains("0 checked") && acc_l.contains("BAD"));

    let err_diff = WdDiffusionCheck::from_values(&empty)
        .after_evolve(&view)
        .unwrap()
        .expect("ending");
    assert_eq!(err_diff.verdict, CheckVerdict::Failed);
    let diff_l = err_diff.lines.last().unwrap();
    assert!(diff_l.contains("0 checked") && diff_l.contains("BAD"));

    // The parts that ask for no test end well and say that nothing was
    // checked; the part that asks for it cannot pass on an empty star.
    let prep = Dynamo15M::from_values(&empty)
        .after_evolve(&view)
        .expect("a part without a test ends well")
        .expect("and says so");
    assert_eq!(prep.verdict, CheckVerdict::None);
    assert!(prep.lines[0].contains("0 checked"), "{:?}", prep.lines);
    assert!(!prep.lines[0].contains("GOOD"), "{:?}", prep.lines);
    let err_dyn =
        Dynamo15M::from_values(&MapValues(&[("x_logical_ctrl(1)", ".true.")]))
            .after_evolve(&view)
            .unwrap()
            .expect("ending");
    assert_eq!(err_dyn.verdict, CheckVerdict::Failed);
    assert!(err_dyn.lines.last().unwrap().contains("BAD"));

    let err_th = Thermohaline1M.after_evolve(&view).unwrap().expect("ending");
    assert_eq!(err_th.verdict, CheckVerdict::Failed);
    assert!(err_th.lines.last().unwrap().contains("BAD"));

    let sc_active = MapValues(&[
        ("use_ledoux_criterion", ".true."),
        ("alpha_semiconvection", "1d-1"),
    ]);
    let err_sc = SemiconvectionCheck::from_values(&sc_active)
        .after_evolve(&view)
        .unwrap()
        .expect("ending");
    assert_eq!(err_sc.verdict, CheckVerdict::Failed);
    assert!(err_sc.lines.last().unwrap().contains("BAD"));
}

#[test]
fn semiconvection_guard_skips_verdict_when_disabled() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let mut s20 = minimal_state(20, 0.2, 5);
    s20.ln_t.fill(7.2 * spyres_next_star::consts::LN10);
    s20.ln_rho.fill(1.77 * spyres_next_star::consts::LN10);
    let r20 = Report::new(&s20, &sp, &[], ReportControls::default());
    let mut mt20 = vec![MixClass::None; 20];
    mt20[7] = MixClass::Convective;
    mt20[6] = MixClass::Convective; // bad for semiconvection
    let diags_bad = EndDiags {
        mixing_type: Some(mt20),
        ..EndDiags::default()
    };
    let view = EndView {
        state: &s20,
        species: &sp,
        report: &r20,
        stop: "Lnuc_div_L_zams_limit",
        brunt_n2_comp: None,
        end_diags: Some(&diags_bad),
    };

    // When semiconvection is disabled (`inlist_to_ZAMS`), MESA's check lines
    // stay printed while the ending verdict is `CheckVerdict::None`.
    for inactive in [
        MapValues(&[]),
        MapValues(&[
            ("use_ledoux_criterion", ".false."),
            ("alpha_semiconvection", "0"),
        ]),
        MapValues(&[
            ("use_ledoux_criterion", ".true."),
            ("alpha_semiconvection", "0"),
        ]),
        MapValues(&[
            ("use_ledoux_criterion", ".false."),
            ("alpha_semiconvection", "1d-1"),
        ]),
    ] {
        let prep_sc = SemiconvectionCheck::from_values(&inactive)
            .after_evolve(&view)
            .unwrap()
            .expect("ending");
        assert_eq!(prep_sc.verdict, CheckVerdict::None);
        assert!(prep_sc.lines.iter().any(|l| l.contains("BAD")));
        assert!(prep_sc.lines.last().unwrap().contains("not judged"));
    }
}

#[test]
fn end_diags_wire_wd_diffusion_and_semiconvection_honestly() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    // 20 zones of 0.01 Msun so 0.125/0.135/0.145 Msun hit distinct cells:
    // k=19 -> 0.01, k=7 -> 0.13, k=6 -> 0.14, k=5 -> 0.15 Msun.
    let mut s20 = minimal_state(20, 0.2, 5);
    s20.ln_t.fill(10.0_f64.powf(7.2).ln());
    s20.ln_rho.fill(10.0_f64.powf(1.77).ln());
    let r20 = Report::new(&s20, &sp, &[], ReportControls::default());
    let mut mt20 = vec![MixClass::None; 20];
    mt20[7] = MixClass::Convective;
    mt20[6] = MixClass::Semiconvective;
    mt20[5] = MixClass::None;
    let diags_ok = EndDiags {
        mixing_type: Some(mt20.clone()),
        core_e_over_amu_g: Some(2.0),
        ..EndDiags::default()
    };
    let sc_vals = MapValues(&[
        ("use_Ledoux_criterion", ".true."),
        ("alpha_semiconvection", "1d-1"),
    ]);
    let sc_ok = SemiconvectionCheck::from_values(&sc_vals)
        .after_evolve(&EndView {
            state: &s20,
            species: &sp,
            report: &r20,
            stop: "max_steps",
            brunt_n2_comp: None,
            end_diags: Some(&diags_ok),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(sc_ok.verdict, CheckVerdict::Passed);
    assert!(
        sc_ok.lines.last().unwrap().contains("GOOD"),
        "{:?}",
        sc_ok.lines
    );

    mt20[6] = MixClass::Convective;
    let diags_bad = EndDiags {
        mixing_type: Some(mt20),
        core_e_over_amu_g: Some(2.5),
        ..EndDiags::default()
    };
    let sc_bad = SemiconvectionCheck::from_values(&sc_vals)
        .after_evolve(&EndView {
            state: &s20,
            species: &sp,
            report: &r20,
            stop: "max_steps",
            brunt_n2_comp: None,
            end_diags: Some(&diags_bad),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(sc_bad.verdict, CheckVerdict::Failed);
    assert!(sc_bad.lines.last().unwrap().contains("BAD"));

    let wd_ok = WdDiffusionCheck::from_values(&MapValues(&[(
        "teff_lower_limit",
        "9000",
    )]))
    .after_evolve(&EndView {
        state: &s20,
        species: &sp,
        report: &r20,
        stop: "max_steps",
        brunt_n2_comp: None,
        end_diags: Some(&diags_ok),
    })
    .unwrap()
    .expect("ending");
    assert_eq!(wd_ok.verdict, CheckVerdict::Passed);
    assert!(
        wd_ok.lines.last().unwrap().contains("GOOD"),
        "{:?}",
        wd_ok.lines
    );
    // 1 Lsun at 1 Rsun is ~5778 K (verifies Report::l_surf() * L_SUN units).
    let teff_line = wd_ok
        .lines
        .iter()
        .find(|l| l.contains("Teff ="))
        .expect("Teff line");
    assert!(teff_line.contains("5.77"), "{teff_line}");

    let wd_bad = WdDiffusionCheck::from_values(&MapValues(&[]))
        .after_evolve(&EndView {
            state: &s20,
            species: &sp,
            report: &r20,
            stop: "max_steps",
            brunt_n2_comp: None,
            end_diags: Some(&diags_bad),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(wd_bad.verdict, CheckVerdict::Failed);
    assert!(wd_bad.lines.last().unwrap().contains("BAD"));
}

#[test]
fn end_diags_wire_thermohaline_rotation_checks_honestly() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let nz = 10;
    let mut s = minimal_state(nz, 1.0, 5);
    s.ln_t.fill(10.0_f64.powf(7.2).ln());
    s.ln_rho.fill(10.0_f64.powf(1.2).ln());
    // Differential rotation: fast core (log10 omega = -3.301, inside both
    // [-4, -2] and [-6, -3]) and slow envelope (v_1 ~ 0.70 km/s in [0, 1]).
    let mut j_rot = Vec::with_capacity(nz);
    for k in 0..nz {
        let r = s.ln_r[k].exp();
        let omega = if k >= 5 { 5.0e-4 } else { 1.0e-6 };
        j_rot.push(omega * (2.0 / 3.0) * r * r);
    }
    s.j_rot = Some(j_rot);
    // Make inner 3 cells He-rich so he_core_omega finds a boundary.
    for k in 7..nz {
        s.x.set(sp.h1, k, 0.0);
        s.x.set(sp.he4, k, 0.98);
    }
    let r = Report::new(&s, &sp, &[], ReportControls::default());
    let diags_ok = EndDiags {
        d_st: Some(vec![1.0e4; nz]),
        nu_st: Some(vec![1.0e6; nz]),
        ..EndDiags::default()
    };
    let ok = Thermohaline1M
        .after_evolve(&EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_steps",
            brunt_n2_comp: None,
            end_diags: Some(&diags_ok),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(ok.verdict, CheckVerdict::Passed);
    assert!(ok.lines.last().unwrap().contains("GOOD"), "{:?}", ok.lines);
    assert!(ok.lines.iter().any(|l| l.contains("avg_D_ST_0.24_0.25")));
    assert!(ok.lines.iter().any(|l| l.contains("avg_nu_ST_0.24_0.25")));
    assert!(ok.lines.iter().any(|l| l.contains("log_he_core_omega")));

    let diags_bad = EndDiags {
        d_st: Some(vec![1.0; nz]), // log10 = 0 < 1.0 -> BAD
        nu_st: Some(vec![1.0e6; nz]),
        ..EndDiags::default()
    };
    let bad = Thermohaline1M
        .after_evolve(&EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_steps",
            brunt_n2_comp: None,
            end_diags: Some(&diags_bad),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(bad.verdict, CheckVerdict::Failed);
    assert!(bad.lines.last().unwrap().contains("BAD"));
}

#[test]
fn dynamo_15m_after_evolve_passed_and_failed() {
    let sp = Species::of_net_name("basic.net").expect("basic.net");
    let nz = 14;
    let mut s = minimal_state(nz, 14.0, 5);
    s.ln_t.fill(10.0_f64.powf(7.5).ln());
    s.ln_rho.fill(10.0_f64.powf(2.0).ln());
    s.ln_r = (0..nz)
        .map(|k| if k == 0 { 1.0e3 * R_SUN } else { 1.0e10 }.ln())
        .collect();
    let mut j_rot = vec![1.0e15; nz];
    j_rot[0] = 1.0e18;
    s.j_rot = Some(j_rot);
    for k in 11..nz {
        s.x.set(sp.h1, k, 0.0);
        s.x.set(sp.he4, k, 0.98);
    }
    let r = Report::new(&s, &sp, &[], ReportControls::default());
    let diags_ok = EndDiags {
        d_es: Some(vec![1.0e3; nz]),
        d_st: Some(vec![1.0e6; nz]),
        nu_st: Some(vec![1.0e10; nz]),
        ..EndDiags::default()
    };
    let mut hook =
        Dynamo15M::from_values(&MapValues(&[("x_logical_ctrl(1)", ".true.")]));
    let ok = hook
        .after_evolve(&EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_age",
            brunt_n2_comp: None,
            end_diags: Some(&diags_ok),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(ok.verdict, CheckVerdict::Passed, "{:?}", ok.lines);

    let diags_bad = EndDiags {
        d_es: Some(vec![1.0; nz]), // log10 = 0 < 1.0 -> BAD
        d_st: Some(vec![1.0e6; nz]),
        nu_st: Some(vec![1.0e10; nz]),
        ..EndDiags::default()
    };
    let bad = hook
        .after_evolve(&EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_age",
            brunt_n2_comp: None,
            end_diags: Some(&diags_bad),
        })
        .unwrap()
        .expect("ending");
    assert_eq!(bad.verdict, CheckVerdict::Failed, "{:?}", bad.lines);
}
