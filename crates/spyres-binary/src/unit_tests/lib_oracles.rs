// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `lib.rs`.

use crate::*;
use spyres_autodiff::DualOrder1;
use spyres_const::{MSUN, RSUN, SECYER};

#[test]
fn test_binary_pick_next_timestep_matches_upstream_golden_output() {
    let mut ctrl = BinaryTimestepControls {
        donor_time_step_yr: 10.0,
        max_timestep_sec: 10.0,
        time_delta_coeff: 1.0,
        dt_softening_factor: 0.0,
        rl_relative_gap: [-0.100, 0.0],
        rl_relative_gap_old: [-0.102, 0.0],
        is_point_mass_companion: true,
        fm: -1.0,
        fr: 1.0e-2,
        fr_limit: 1.0e-2,
        fr_dt_limit: 0.0,
        fj: -1.0,
        fa: -1.0,
        fe: -1.0,
        fdm: -1.0,
        ..BinaryTimestepControls::default()
    };
    let (dt1_sec, reason1) =
        binary_pick_next_timestep(&ctrl).expect("finite limits");
    assert_eq!(reason1, B_TLIM_ROCHE);
    assert!((dt1_sec / SECYER - 5.000_000_000_000_004_4).abs() < 1.0e-13);

    ctrl.max_timestep_sec = 10.0;
    ctrl.time_delta_coeff = 0.5;
    let (dt2_sec, reason2) =
        binary_pick_next_timestep(&ctrl).expect("finite limits");
    assert_eq!(reason2, B_TLIM_ROCHE);
    assert!((dt2_sec / SECYER - 2.500_000_000_000_006_7).abs() < 1.0e-13);
}

#[test]
fn test_eval_l2_mass_loss_fraction_matches_upstream_golden_output() {
    let fl2_1 =
        eval_l2_mass_loss_fraction(20.0, 10.0, 0.001, 2.0, 0.1, 1.3 / 2.4);
    assert!(
        (fl2_1 - 8.970_156_414_543_509_8e-1).abs() < 1.0e-12,
        "fl2_1 = {fl2_1:.16e}"
    );

    let fl2_2 =
        eval_l2_mass_loss_fraction(20.0, 10.0, 0.0001, 2.0, 0.1, 1.3 / 2.4);
    assert!(
        (fl2_2 - 2.102_213_402_041_898_1e-1).abs() < 1.0e-12,
        "fl2_2 = {fl2_2:.16e}"
    );

    let fl2_3 = eval_l2_mass_loss_fraction(20.0, 18.0, 0.0, 304.0, 0.1, 0.64);
    assert_eq!(fl2_3, 0.0);
}

#[test]
fn test_eval_rlobe_ad_and_implicit_rlof_solver_match_analytical_oracles() {
    let m1 = 2.0 * MSUN;
    let m2 = 1.2 * MSUN;
    let a = 8.0 * RSUN;
    let ad = eval_rlobe_ad::<3>(
        DualOrder1::independent(m1, 0),
        DualOrder1::independent(m2, 1),
        DualOrder1::independent(a, 2),
    );
    let val = eval_rlobe(m1, m2, a);
    assert!((ad.val - val).abs() / val < 1.0e-15);

    let q = spyres_math::pow(m1 / m2, 1.0 / 3.0);
    let denom = 0.6 * q * q + spyres_math::log1p(q);
    let drl_dq = a
        * (0.98 * q * denom - 0.49 * q * q * (1.2 * q + 1.0 / (1.0 + q)))
        / (denom * denom);
    let drl_dm1_exact = drl_dq * q / (3.0 * m1);
    let drl_dm2_exact = -drl_dq * q / (3.0 * m2);
    assert!((ad.d1[0] - drl_dm1_exact).abs() / drl_dm1_exact.abs() < 1.0e-15);
    assert!((ad.d1[1] - drl_dm2_exact).abs() / drl_dm2_exact.abs() < 1.0e-15);
    assert!((ad.d1[2] - val / a).abs() / (val / a) < 1.0e-15);

    let solver = ImplicitRlofSolver::default();
    let target_mdot = -1.0e-7 * MSUN / SECYER;
    let (mdot_sol, iters, obj) =
        solver.solve_roche_lobe_mdot(-2.0e-8 * MSUN / SECYER, 30, |mdot| {
            0.01 * (1.0 - mdot / target_mdot)
        });
    assert!(iters <= 30);
    assert!(obj.abs() <= solver.tolerance);
    assert!((mdot_sol - target_mdot).abs() / target_mdot.abs() < 1.0e-2);
}

#[test]
fn test_e2e_5_binary_case_runner_rejects_raw_unsupported_controls() {
    let tmp_dir = std::env::temp_dir()
        .join(format!("spyres_bin_unsup_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create synthetic bin dir");
    std::fs::write(
        tmp_dir.join("inlist"),
        "&binary_job\n  evolve_both_stars = .false.\n/\n\
         &binary_controls\n  m1 = 10.0\n  m2 = 8.0\n  initial_period_in_days = 5.0\n/\n",
    )
    .expect("write synthetic binary inlist");
    std::fs::write(
        tmp_dir.join("inlist1"),
        "&star_job\n  echo_at_start = 'hi'\n/\n\
         &controls\n  initial_mass = 10.0\n/\n",
    )
    .expect("write synthetic component inlist1");
    let err = run_binary_test_suite_case(&tmp_dir, Some(4))
        .expect_err("unsupported star control must fail strict binary run");
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let msg = err.to_string();
    assert!(
        matches!(err, spyres_star::StarError::InvalidInput(_))
            && msg.contains("unsupported control")
            && msg.contains("echo_at_start"),
        "unexpected binary case error: {msg}"
    );

    if let Some(bin_suite) =
        spyres_utils::require_mesa_test_input_path("binary/test_suite")
    {
        for (case_name, inlist) in [
            ("double_bh", "inlist1"),
            ("double_bh", "inlist2"),
            ("jdot_gr_check", "inlist1"),
        ] {
            let bundle = spyres_star::InlistBundle::from_file_in_case_dir(
                &bin_suite.join(case_name),
                inlist,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "raw {case_name}/{inlist} must pass strict validation: {e}"
                )
            });
            assert_eq!(
                bundle.validation_report.unsupported_controls.len(),
                0,
                "unexpected unsupported controls in raw {case_name}/{inlist}: {:?}",
                bundle.validation_report.unsupported_controls
            );
        }
    }
}

#[test]
fn test_anomaly_grid_edot_175_186_jdot_mb_and_contact_solver() {
    for n in [8_usize, 9_usize, 16_usize] {
        let (theta, time_co) = build_anomaly_grid(n, 0.4);
        assert_eq!(theta.len(), n);
        assert_eq!(time_co.len(), n);
        assert!((time_co[0]).abs() < 1.0e-15);
        for w in time_co.windows(2) {
            assert!(
                w[1] > w[0] && w[1] < 1.0,
                "non-monotonic time_co for n={n}: {time_co:?}"
            );
        }
    }

    // `#175` & `#186`: `do_jdot_gr` contributes zero `edot`, and `edot_tidal`
    // uses `Ftid_1` on both stars (`binary_edot.f90:93, 171-172`).
    let mut s1 = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.4,
            zbase: 0.02,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("s1");
    spyres_star::io::report::set_phot_info(&mut s1);
    let mut s2 = spyres_star::load_zams_model(
        spyres_star::StarControls {
            initial_mass: 1.1,
            zbase: 0.02,
            ..spyres_star::StarControls::default()
        },
        spyres_star::StarJobControls::default(),
    )
    .expect("s2");
    spyres_star::io::report::set_phot_info(&mut s2);
    let mut ctrl = BinaryInlistControls {
        do_jdot_gr: true,
        do_tidal_circ: false,
        circ_type_1: String::from("Hut_rad"),
        circ_type_2: String::from("Hut_rad"),
        ftid_1: 1.0,
        ftid_2: 7.0,
        ..BinaryInlistControls::default()
    };
    let eb_gr_only = eval_coupled_edot_breakdown(
        &ctrl,
        &s1,
        Some(&s2),
        1,
        s1.mstar,
        s2.mstar,
        6.0 * RSUN,
        period_from_separation(s1.mstar, s2.mstar, 6.0 * RSUN),
        0.3,
    )
    .expect("edot gr only");
    assert_eq!(eb_gr_only.edot_total, 0.0);

    ctrl.do_tidal_circ = true;
    let eb_ftid_7 = eval_coupled_edot_breakdown(
        &ctrl,
        &s1,
        Some(&s2),
        1,
        s1.mstar,
        s2.mstar,
        6.0 * RSUN,
        period_from_separation(s1.mstar, s2.mstar, 6.0 * RSUN),
        0.3,
    )
    .expect("edot ftid_2=7");
    ctrl.ftid_2 = 1.0;
    let eb_ftid_1 = eval_coupled_edot_breakdown(
        &ctrl,
        &s1,
        Some(&s2),
        1,
        s1.mstar,
        s2.mstar,
        6.0 * RSUN,
        period_from_separation(s1.mstar, s2.mstar, 6.0 * RSUN),
        0.3,
    )
    .expect("edot ftid_2=1");
    assert_eq!(
        eb_ftid_7.edot_tidal.to_bits(),
        eb_ftid_1.edot_tidal.to_bits()
    );
    assert!(eb_ftid_1.edot_tidal < 0.0);

    // `#160`: `keep_mb_on` activates MB even when `was_using_mb == false`,
    // `jdot_ls` is zero on `doing_first_model_of_run`, and orbit-averaged
    // `Tout_enhance_wind` integrates over `anomaly_steps`.
    let mut mb_ctrl = BinaryInlistControls {
        keep_mb_on: true,
        jdot_mb_min_qconv_env: 0.99,
        ..BinaryInlistControls::default()
    };
    assert!(check_jdot_mb_conditions(&s1, &mb_ctrl, false).0);
    mb_ctrl.keep_mb_on = false;
    assert!(!check_jdot_mb_conditions(&s1, &mb_ctrl, true).0);

    assert_eq!(
        eval_jdot_ls_with_am_removed(
            true, 2, false, 1.0e50, 0.9e50, -1.0e18, 1.0e32, -1.0e18, 0.0, 0.0,
            0.0, 0.0, 1.0e14
        ),
        0.0
    );
    let w_enh = eval_tout_wind_enhancement_orbit_averaged(
        -1.0e18,
        RSUN,
        3.0 * RSUN,
        1.0e4,
        0.4,
        500,
    );
    assert!(w_enh < -1.0e18 && w_enh.is_finite());

    let jdot_ls_wind = eval_jdot_ls_with_winds(
        1.0e50, 0.9e50, -1.0e18, 1.0e17, 0.5e50, 0.5e50, 0.0, 0.0, 1.0e14,
    );
    assert!((jdot_ls_wind / 1.0e35).abs() < 1.0e-14);

    let jdot_mw =
        eval_jdot_missing_wind(false, 1.0e18, -2.0e18, 1.0, -0.5e18, 1.0e17);
    assert!((jdot_mw - (-0.5e35)).abs() / 0.5e35 < 1.0e-14);
    let jdot_mw_neg =
        eval_jdot_missing_wind(false, -1.0e18, -2.0e18, 0.5, -0.5e18, 1.0e17);
    assert!((jdot_mw_neg - (-1.0e35)).abs() / 1.0e35 < 1.0e-14);

    let solver = ImplicitRlofSolver::default();
    let target_mdot = -2.0e-7 * MSUN / SECYER;
    let q = 0.8_f64;
    let slope_c = spyres_math::pow(q, -0.52);
    let (mdot_c, iters_c, obj_c) =
        solver.solve_contact_mdot(-5.0e-8 * MSUN / SECYER, q, 30, |mdot| {
            let gap_d = 0.02 * (1.0 - 0.5 * mdot / target_mdot);
            let gap_a = 0.01 * slope_c;
            (gap_d, gap_a)
        });
    assert!(iters_c <= 30);
    assert!(obj_c.abs() <= solver.tolerance);
    assert!((mdot_c - target_mdot).abs() / target_mdot.abs() < 1.0e-2);
}

#[test]
fn test_jdot_gr_ml_mb_ls_and_l2_overflow_nan_and_unclamped_bits() {
    use crate::physics::jdot_tides::{
        check_jdot_mb_conditions, eval_jdot_gr, eval_jdot_ls_with_am_removed,
        eval_jdot_ls_with_winds, eval_jdot_mb_magnitude,
        eval_jdot_mb_with_scale_mass, eval_jdot_ml_with_star_masses,
    };
    use crate::physics::orbit::eval_l2_overflow_limit;
    use crate::BinaryInlistControls;
    use spyres_const::{MSUN, RSUN, SECYER};
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    // `#790`: `eval_l2_overflow_limit` removes `m1.max(m2).max(1e-99)` clamp:
    // `m1 = m2 = 0.0` divides `0/0 -> NaN`, and `1e-120 / 2e-119` preserves sub-`1e-99` ratio.
    let l2_zero = eval_l2_overflow_limit(0.0, 0.0);
    assert_eq!(
        l2_zero.to_bits() & 0x7ff0_0000_0000_0000,
        0x7ff0_0000_0000_0000
    );
    assert_ne!(l2_zero.to_bits() & 0x000f_ffff_ffff_ffff, 0);
    let q_tiny = 1.0e-120_f64 / 2.0e-119_f64;
    let l2_want = 0.2985_8997
        * spyres_math::atan(
            1.8353_0121 * spyres_math::pow(q_tiny, 0.3966_1426),
        );
    assert_eq!(
        eval_l2_overflow_limit(1.0e-120, 2.0e-119).to_bits(),
        l2_want.to_bits()
    );
    assert_eq!(
        eval_l2_overflow_limit(2.0e-119, 1.0e-120).to_bits(),
        l2_want.to_bits()
    );

    // `#790`: `jdot_ls` divides directly by `dt` (no `.max(1e-99)`) and returns `+0.0` on exact zero.
    assert_eq!(
        eval_jdot_ls_with_winds(
            10.0, 10.0, 0.0, 0.0, 5.0, 5.0, 0.0, 0.0, 100.0
        )
        .to_bits(),
        0.0_f64.to_bits()
    );
    assert_eq!(
        eval_jdot_ls_with_winds(10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            .to_bits(),
        f64::INFINITY.to_bits()
    );
    let dt_sub = 1.0e-120_f64;
    assert_eq!(
        eval_jdot_ls_with_winds(
            10.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, dt_sub
        )
        .to_bits(),
        (3.0_f64 / dt_sub).to_bits()
    );
    assert_eq!(
        eval_jdot_ls_with_am_removed(
            false, 2, false, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        .to_bits(),
        f64::INFINITY.to_bits()
    );

    // `#1171` item 1: Fortran `-32d0 * ... * j_orb` negates AFTER products/divisions.
    let qnan_pos = f64::from_bits(0x7ff8_0000_0000_0000);
    let gr_nan = eval_jdot_gr(MSUN, 0.8 * MSUN, 10.0 * RSUN, qnan_pos);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(gr_nan.to_bits(), 0xfff8_0000_0000_0000);
    #[cfg(not(target_arch = "x86_64"))]
    assert_ne!(gr_nan.to_bits() & 0x000f_ffff_ffff_ffff, 0);

    // `#1171` item 2: `eval_jdot_ml_with_star_masses` uses `[m1, m2]` (`b%m(1) + b%m(2)`)
    // separately from `m_donor + m_accretor` in the `cct` term (propagating `nan_a`
    // bits where `eval_jdot_ml` with finite `m_donor, m_accretor` remains finite).
    #[cfg(target_arch = "x86_64")]
    {
        let nan_a = std::hint::black_box(f64::from_bits(0xfff8_0000_0000_0011));
        let ml_12 = eval_jdot_ml_with_star_masses(
            MSUN,
            0.8 * MSUN,
            [nan_a, 0.8 * MSUN],
            10.0 * RSUN,
            5.0 * 86400.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0e-8 * MSUN / SECYER,
            1.0,
        );
        let ml_plain = crate::physics::jdot_tides::eval_jdot_ml(
            MSUN,
            0.8 * MSUN,
            10.0 * RSUN,
            5.0 * 86400.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            -1.0e-8 * MSUN / SECYER,
            1.0,
        );
        assert_eq!(ml_12.to_bits(), 0xfff8_0000_0000_0011);
        assert!(ml_plain.is_finite());
    }

    // `eval_jdot_mb_magnitude` + `eval_jdot_mb_with_scale_mass` unary negation sign bit.
    let mag_nan = eval_jdot_mb_magnitude(
        MSUN,
        RSUN,
        2.0 * RSUN,
        5.0 * 86400.0,
        4.0,
        qnan_pos,
        false,
        1.0,
    );
    let mb_nan = eval_jdot_mb_with_scale_mass(
        MSUN,
        RSUN,
        2.0 * RSUN,
        5.0 * 86400.0,
        4.0,
        qnan_pos,
        false,
        1.0,
    );
    assert_eq!(mb_nan.to_bits(), (-mag_nan).to_bits());
    let mb_scale_neg_tiny = eval_jdot_mb_magnitude(
        MSUN,
        RSUN,
        2.0 * RSUN,
        5.0 * 86400.0,
        4.0,
        -1.0e-120,
        true,
        0.5,
    );
    let mb_scale_floor = eval_jdot_mb_magnitude(
        MSUN,
        RSUN,
        2.0 * RSUN,
        5.0 * 86400.0,
        4.0,
        1.0e-99,
        true,
        0.5,
    );
    assert_eq!(mb_scale_neg_tiny.to_bits(), mb_scale_floor.to_bits());

    // `check_jdot_mb_conditions`: `nz == 0` evaluates normally (returns `(false, 0.0)`
    // because `0.0 < min_qconv_env = 1e-6`), and `NaN` `qconv_env` skips `>=`/`<=`
    // range guards (`binary_jdot.f90:230-244`).
    let mut star = load_zams_model(
        StarControls {
            initial_mass: 1.0,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("ZAMS");
    let mut ctrl = BinaryInlistControls {
        magnetic_braking_gamma: 4.0,
        ..BinaryInlistControls::default()
    };
    star.nz = 0;
    let (use_mb_0, qce_0) = check_jdot_mb_conditions(&star, &ctrl, false);
    assert!(!use_mb_0);
    assert_eq!(qce_0.to_bits(), 0.0_f64.to_bits());

    star.nz = 2;
    star.mixing_type = vec![
        spyres_const::MixingType::ConvectiveMixing,
        spyres_const::MixingType::NoMixing,
    ];
    star.q = vec![1.0, 0.99];
    star.dq = vec![f64::NAN, 0.01];
    ctrl.jdot_mb_min_qconv_env = 1.0e-6;
    ctrl.jdot_mb_max_qconv_env = 0.99;
    ctrl.jdot_mb_max_qconv_core = 0.5;
    let (use_mb_nan, _qce_nan) = check_jdot_mb_conditions(&star, &ctrl, false);
    assert!(use_mb_nan);
}
