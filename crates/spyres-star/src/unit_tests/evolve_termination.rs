// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `evolve/termination.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::evolve::termination::*;
use crate::io::report::{safe_log10, StepReportContext};
use crate::state::model::StarModel;
use spyres_chem::NuclideCatalog;
use spyres_const::{AMU, KERG, M_SUN, R_SUN};
use spyres_const::{L_SUN, SECYER, STANDARD_CGRAV};

fn make_solar_test_model() -> StarModel {
    let cat = NuclideCatalog::builtin_ref();
    let ih1 = cat.get_nuclide_index("h1").expect("h1 nuclide");
    let ihe4 = cat.get_nuclide_index("he4").expect("he4 nuclide");
    let controls = StarControls {
        initial_mass: 1.0,
        initial_z: 0.02,
        zbase: 0.02,
        ..StarControls::default()
    };
    let nz = 4_usize;
    let mut model = StarModel::new(
        nz,
        vec![ih1, ihe4],
        StarJobControls::default(),
        controls,
    );
    model.mstar = M_SUN;
    model.xmstar = M_SUN;
    model.dt = 1000.0 * SECYER;
    for k in 0..nz {
        let frac = (nz - k) as f64 / (nz as f64);
        model.dq[k] = 1.0 / (nz as f64);
        model.q[k] = frac;
        model.dm[k] = M_SUN / (nz as f64);
        model.m[k] = frac * M_SUN;
        model.m_grav[k] = model.m[k];
        model.r[k] = frac * R_SUN;
        model.rmid[k] = (frac - 0.5 / (nz as f64)).max(1.0e-3) * R_SUN;
        model.ln_r[k] = spyres_math::log(model.r[k]);
        model.t[k] = 1.0e4 * (1.0 + k as f64);
        model.ln_t[k] = spyres_math::log(model.t[k]);
        model.rho[k] = 1.0e-4 * (1.0 + k as f64);
        model.lnd[k] = spyres_math::log(model.rho[k]);
        model.peos[k] = 1.0e6;
        model.pgas[k] = 1.0e6;
        model.ln_peos[k] = spyres_math::log(1.0e6);
        model.ln_pgas[k] = spyres_math::log(1.0e6);
        model.ln_s[k] = 20.0;
        model.entropy[k] = spyres_math::exp(20.0) * AMU / KERG;
        model.gamma1[k] = 5.0 / 3.0;
        model.gam[k] = 1.0;
        model.ye[k] = 0.85;
        model.csound[k] = 1.0e6;
        model.opacity[k] = 1.0;
        model.grav[k] = STANDARD_CGRAV * model.m[k] / (model.r[k] * model.r[k]);
        model.lum[k] = L_SUN;
        model.cell_xa_mut(k)[0] = 0.7;
        model.cell_xa_mut(k)[1] = 0.3;
        model.xh_mass[k] = 0.7;
        model.yhe_mass[k] = 0.3;
    }
    model.t_surf = model.t[0];
    model.ln_t_surf_ad.val = model.ln_t[0];
    crate::io::report::do_report_summaries(&mut model)
        .expect("do_report_summaries");
    model
}

#[test]
fn test_log_teff_non_positive_or_non_finite_uses_safe_log10_without_black_body_fallback(
) {
    let base = make_solar_test_model();
    let ctx =
        StepReportContext::compute(&base).expect("StepReportContext::compute");
    assert!(ctx.phot.black_body_t > 3000.0);
    assert!(safe_log10(ctx.phot.black_body_t) > 3.4);

    let safe_zero = safe_log10(0.0);
    assert_eq!(safe_zero.to_bits(), 0xc058_bfff_ffff_ffff);

    let cases = [
        (0.0_f64, 0xc058_bfff_ffff_ffff_u64, safe_zero),
        (-500.0_f64, 0xc058_bfff_ffff_ffff_u64, safe_zero),
        (f64::NAN, (-99.0_f64).to_bits(), -99.0),
        (f64::INFINITY, (-99.0_f64).to_bits(), -99.0),
    ];

    for (teff, expected_bits, expected_val) in cases {
        assert_eq!(safe_log10(teff).to_bits(), expected_bits);

        if teff == f64::INFINITY {
            // `Teff >= Teff_upper_limit` (default `1d99`,
            // `star/defaults/controls.defaults:1445`) precedes the
            // `log_Teff` checks in the cascade
            // (`star/private/do_one_utils.f90:962` before `:1005`).
            let mut m = base.clone();
            m.teff = teff;
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.log_teff_lower_limit = Some(-50.0);
            }).unwrap();
            let out = do_check_limits(&mut m, Some(&ctx), false)
                .expect("Teff_upper_limit check");
            assert!(
                matches!(
                    out,
                    LimitCheckOutcome::Terminate { ref code, .. }
                        if code == "Teff_upper_limit"
                ),
                "teff=inf: expected Teff_upper_limit, got {out:?}"
            );
            continue;
        }

        for lim in [-50.0, 3.0] {
            let mut m = base.clone();
            m.teff = teff;
            m.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.log_teff_lower_limit = Some(lim);
            }).unwrap();
            let out = do_check_limits(&mut m, Some(&ctx), false)
                .expect("log_Teff_lower_limit check");
            assert!(
                matches!(
                    out,
                    LimitCheckOutcome::Terminate { ref code, .. }
                        if code == "log_Teff_lower_limit"
                ),
                "teff={teff:?}, lim={lim}: expected Terminate, got {out:?}"
            );
        }

        // Exact value verification through `compare_to_target`.
        let mut m_exact = base.clone();
        m_exact.teff = teff;
        m_exact.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.when_to_stop_atol = 0.0;
            ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
            ctl_mut.log_teff_lower_limit = Some(expected_val);
        }).unwrap();
        let out_exact = do_check_limits(&mut m_exact, Some(&ctx), false)
            .expect("exact log_Teff match");
        assert!(
            matches!(
                out_exact,
                LimitCheckOutcome::Terminate { ref code, .. }
                    if code == "log_Teff_lower_limit"
            ),
            "teff={teff:?}: exact target hit failed, got {out_exact:?}"
        );

        let mut m_redo = base.clone();
        m_redo.teff = teff;
        m_redo.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.ts_stop.when_to_stop_atol = 0.0;
            ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
            ctl_mut.log_teff_lower_limit = Some(-50.0);
        }).unwrap();
        let out_redo = do_check_limits(&mut m_redo, Some(&ctx), false)
            .expect("redo formatted value");
        let expected_str = format!("value={expected_val:.6e}");
        assert!(
            matches!(
                out_redo,
                LimitCheckOutcome::Redo { ref reason, .. }
                    if reason.contains(&expected_str)
            ),
            "teff={teff:?}: expected '{expected_str}', got {out_redo:?}"
        );

        // Upper limit below log10(black_body_t) must NOT trigger.
        for pass_ctx in [Some(&ctx), None] {
            let mut m_upper = base.clone();
            m_upper.teff = teff;
            m_upper.override_controls_with("test", "test setup", |ctl_mut| {
                ctl_mut.log_teff_upper_limit = Some(3.0);
            }).unwrap();
            let out_upper = do_check_limits(&mut m_upper, pass_ctx, false)
                .expect("log_Teff_upper_limit check");
            assert_eq!(
                out_upper,
                LimitCheckOutcome::KeepGoing,
                "teff={teff:?}: must not trigger upper limit via black_body_t"
            );
        }
    }
}

#[test]
fn test_log_teff_positive_and_teff_limits_match_upstream() {
    let base = make_solar_test_model();
    let ctx =
        StepReportContext::compute(&base).expect("StepReportContext::compute");
    assert!(ctx.phot.black_body_t > 3000.0);

    let expected_log_teff = safe_log10(5777.0);

    // Positive `model.teff` stays within open limits.
    let mut m_keep = base.clone();
    m_keep.teff = 5777.0;
    m_keep.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.log_teff_lower_limit = Some(expected_log_teff - 0.01);
        ctl_mut.log_teff_upper_limit = Some(expected_log_teff + 0.01);
    }).unwrap();
    assert_eq!(
        do_check_limits(&mut m_keep, Some(&ctx), false)
            .expect("keep going within log_teff limits"),
        LimitCheckOutcome::KeepGoing
    );

    // Exact lower and upper `log_Teff` hits with zero stopping tolerance.
    let mut m_lo = base.clone();
    m_lo.teff = 5777.0;
    m_lo.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 0.0;
        ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
        ctl_mut.log_teff_lower_limit = Some(expected_log_teff);
    }).unwrap();
    assert!(matches!(
        do_check_limits(&mut m_lo, Some(&ctx), false)
            .expect("positive log_Teff_lower_limit"),
        LimitCheckOutcome::Terminate { ref code, .. }
            if code == "log_Teff_lower_limit"
    ));

    let mut m_hi = base.clone();
    m_hi.teff = 5777.0;
    m_hi.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 0.0;
        ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
        ctl_mut.log_teff_upper_limit = Some(expected_log_teff);
    }).unwrap();
    assert!(matches!(
        do_check_limits(&mut m_hi, Some(&ctx), false)
            .expect("positive log_Teff_upper_limit"),
        LimitCheckOutcome::Terminate { ref code, .. }
            if code == "log_Teff_upper_limit"
    ));

    // `Teff_lower_limit` / `Teff_upper_limit` also read `model.teff`
    // directly (`star/private/do_one_utils.f90:958-964`).
    for teff in [0.0, -500.0] {
        let mut m_tlo = base.clone();
        m_tlo.teff = teff;
        m_tlo.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.teff_lower_limit = Some(1000.0);
        }).unwrap();
        assert!(matches!(
            do_check_limits(&mut m_tlo, Some(&ctx), false)
                .expect("Teff_lower_limit"),
            LimitCheckOutcome::Terminate { ref code, .. }
                if code == "Teff_lower_limit"
        ));

        let mut m_thi = base.clone();
        m_thi.teff = teff;
        m_thi.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.teff_upper_limit = Some(3000.0);
        }).unwrap();
        assert_eq!(
            do_check_limits(&mut m_thi, Some(&ctx), false)
                .expect("Teff_upper_limit keep going"),
            LimitCheckOutcome::KeepGoing
        );
    }

    let mut m_nan = base.clone();
    m_nan.teff = f64::NAN;
    m_nan.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.teff_lower_limit = Some(1000.0);
        ctl_mut.teff_upper_limit = Some(3000.0);
    }).unwrap();
    assert_eq!(
        do_check_limits(&mut m_nan, Some(&ctx), false)
            .expect("NaN Teff keep going"),
        LimitCheckOutcome::KeepGoing
    );

    let mut m_pos = base.clone();
    m_pos.teff = 5777.0;
    m_pos.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.teff_lower_limit = Some(5777.0);
    }).unwrap();
    assert!(matches!(
        do_check_limits(&mut m_pos, Some(&ctx), false)
            .expect("positive Teff_lower_limit"),
        LimitCheckOutcome::Terminate { ref code, .. }
            if code == "Teff_lower_limit"
    ));

    let mut m_pos_hi = base;
    m_pos_hi.teff = 5777.0;
    m_pos_hi.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.teff_upper_limit = Some(5777.0);
    }).unwrap();
    assert!(matches!(
        do_check_limits(&mut m_pos_hi, Some(&ctx), false)
            .expect("positive Teff_upper_limit"),
        LimitCheckOutcome::Terminate { ref code, .. }
            if code == "Teff_upper_limit"
    ));
}

#[test]
fn test_maxval_do_one_utils_all_nan_returns_quiet_nan_and_folds_maxsd() {
    // `do_one_utils.o` `do_check_limits+0x3120` loads `.LC96 =
    // 0x7FF8000000000000` when no element is `>= -inf`.
    let nans = [f64::NAN, f64::NAN];
    assert_eq!(
        crate::evolve::termination::maxval_do_one_utils(2, |k| nans[k])
            .to_bits(),
        0x7FF8_0000_0000_0000
    );
    // Leading NaN skipped, later NaN keeps the accumulator (`maxsd`).
    let vals = [f64::NAN, 2.0, f64::NAN, 5.0, 3.0];
    assert_eq!(
        crate::evolve::termination::maxval_do_one_utils(5, |k| vals[k])
            .to_bits(),
        5.0_f64.to_bits()
    );
}

#[test]
fn test_maxloc_do_one_utils_first_strict_maximum_and_all_nan_gives_first() {
    let ties = [1.0, 4.0, 4.0, f64::NAN, 2.0];
    assert_eq!(
        crate::evolve::termination::maxloc_do_one_utils(5, |k| ties[k]),
        1
    );
    let lead_nan = [f64::NAN, f64::NEG_INFINITY, f64::NEG_INFINITY];
    assert_eq!(
        crate::evolve::termination::maxloc_do_one_utils(3, |k| lead_nan[k]),
        1
    );
    let all_nan = [f64::NAN, f64::NAN];
    assert_eq!(
        crate::evolve::termination::maxloc_do_one_utils(2, |k| all_nan[k]),
        0
    );
}

#[test]
fn test_redo_halves_model_dt_in_place_like_compare_to_target() {
    // `star/private/do_one_utils.f90:1437`: `s% dt = 0.5d0*s% dt`.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    let dt0 = m.dt;
    m.teff = 5777.0;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 0.0;
        ctl_mut.ts_stop.when_to_stop_rtol = 0.0;
        ctl_mut.teff_lower_limit = Some(6000.0);
    }).unwrap();
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("redo");
    match out {
        LimitCheckOutcome::Redo { dt_new, .. } => {
            assert_eq!(dt_new.to_bits(), (0.5 * dt0).to_bits());
        }
        other => panic!("expected Redo, got {other:?}"),
    }
    assert_eq!(m.dt.to_bits(), (0.5 * dt0).to_bits());
}

#[test]
fn test_rel_run_e_err_with_zero_total_energy_terminates() {
    // `star/private/do_one_utils.f90:713-724` divides without a zero test:
    // `abs(1/0) = inf > max_abs_rel_run_E_err`.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.max_abs_rel_run_e_err = 1.0e-3;
    }).unwrap();
    m.aux.total_energy = 0.0;
    m.aux.cumulative_energy_error = 1.0;
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("check");
    assert!(
        matches!(
            out,
            LimitCheckOutcome::Terminate { ref code, .. }
                if code == "exceeded max abs rel_run_E_err"
        ),
        "got {out:?}"
    );
}

#[test]
fn test_peak_burn_with_zero_csound_at_peak_zone_is_mesa_error() {
    // `star/private/do_one_utils.f90:672-677` divides by `csound(k)` with no
    // positivity test; `conv_vel/0 = inf > 0.75*limit` reaches the
    // `mesa_error` at `:738-745` (#264).
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.dxdt_nuc_factor = 1.0;
        ctl_mut.ts_stop.peak_burn_vconv_div_cs_limit = 1.0e99;
    }).unwrap();
    m.eps_nuc[2] = 1.0e3;
    m.conv_vel[2] = 1.0e5;
    m.csound[2] = 0.0;
    assert!(do_check_limits(&mut m, Some(&ctx), false).is_err());
}

#[test]
fn test_min_pgas_div_p_reads_pgas_not_exp_ln_pgas() {
    // `star/private/do_one_utils.f90:696-700` uses `s% pgas(k)/s% Peos(k)`.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.pgas_div_p_limit_max_q = 1.0;
        ctl_mut.ts_stop.pgas_div_p_limit = 0.6;
        ctl_mut.ts_stop.when_to_stop_atol = 1.0;
    }).unwrap();
    for k in 0..m.nz {
        m.pgas[k] = 0.5 * m.peos[k];
    }
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("check");
    assert!(
        matches!(
            out,
            LimitCheckOutcome::Terminate { ref code, .. }
                if code == "Pgas_div_P_limit"
        ),
        "got {out:?}"
    );
}

#[test]
fn test_species_max_limit_has_no_nonnegative_mass_test() {
    // `star/private/do_one_utils.f90:899`: an absent species gives
    // `get_species_mass = -1`, which still meets a limit of -2.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.star_species_mass_max_limit_iso = String::from("c12");
        ctl_mut.star_species_mass_max_limit = -2.0;
        ctl_mut.ts_stop.when_to_stop_atol = 10.0;
    }).unwrap();
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("check");
    assert!(
        matches!(
            out,
            LimitCheckOutcome::Terminate { ref code, ref reason }
                if code == "star_species_mass_max_limit"
                    && reason == "c12 total mass >= star_species_mass_max_limit"
        ),
        "got {out:?}"
    );
}

#[test]
fn test_fe_core_infall_with_zero_energies_keeps_going() {
    // `star/private/do_one_utils.f90:1101-1114`: `abs(0/0)` is NaN, so the
    // `< hard_limit` test fails and upstream keeps going.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.fe_core_infall_limit = -1.0;
    }).unwrap();
    m.aux.step_hist.error_in_energy_conservation = 0.0;
    m.aux.step_hist.total_energy_end = 0.0;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.hard_limit_for_rel_error_in_energy_conservation = 1.0;
    })
    .unwrap();
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("check");
    assert_eq!(out, LimitCheckOutcome::KeepGoing);
}

#[test]
fn test_unset_center_r_lower_limit_uses_mesa_default_minus_one() {
    // `star/defaults/controls.defaults:1784`: `center_R_lower_limit = -1`.
    let mut m = make_solar_test_model();
    let ctx = StepReportContext::compute(&m).expect("ctx");
    assert!(m.controls.center_r_lower_limit.is_none());
    m.r_center = -4.0;
    m.override_controls_with("test", "test setup", |ctl_mut| {
        ctl_mut.ts_stop.when_to_stop_atol = 10.0;
    }).unwrap();
    let out = do_check_limits(&mut m, Some(&ctx), false).expect("check");
    assert!(
        matches!(
            out,
            LimitCheckOutcome::Terminate { ref code, .. }
                if code == "center_R_lower_limit"
        ),
        "got {out:?}"
    );
}
