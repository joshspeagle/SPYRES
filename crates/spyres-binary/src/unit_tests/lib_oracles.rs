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

#[test]
fn test_group_a_b_mesa_min_max_operand_order_and_nan_propagation_bits() {
    use crate::history::columns::parse_binary_history_columns;
    use crate::history::eval::evaluate_binary_history_row;
    use crate::physics::disk::eval_l2_mass_loss_fraction;
    use crate::physics::edd_wind::{
        eval_accreted_material_j, eval_bh_spin, eval_bondi_hoyle_wind_fraction,
        eval_mdot_edd_with_overrides, eval_tout_wind_enhancement,
    };
    use crate::physics::jdot_tides::{
        eval_edot_tidal_hut, eval_k_div_t_convective,
    };
    use crate::physics::mdot::{
        eval_edot_enhancement_isotropic, eval_ritter_mdot_eccentric,
        eval_ritter_mdot_thin,
    };
    use crate::physics::orbit::build_anomaly_grid;
    use crate::system::rlof::{blend_explicit_mdot, set_accretion_composition};
    use crate::system::system::BinaryCompanion;
    use crate::{BinaryInlistControls, BinarySystem};
    use spyres_const::{MSUN, RSUN, SECYER};
    use spyres_math::pow;
    use spyres_star::{
        load_zams_model, MesaCellValue, StarControls, StarError,
        StarJobControls,
    };

    let qnan = f64::from_bits(0x7ff8_0000_0000_002a);

    // `binary/private/binary_disk.f90:151-156` (`binary_disk.o:0xae5`): NaN flows cleanly.
    let l2_nan = eval_l2_mass_loss_fraction(qnan, 1.0, 1.0e-3, 10.0, 0.1, 0.6);
    assert!(l2_nan.is_nan());

    // `binary/private/binary_wind.f90:159` (`binary_wind.o:0x2eb`):
    // `f_min_mesa(pow6(0.5), pow6(r_star/rl))` has `pow6(0.5)` as DST and `pow6(r/rl)` as SRC,
    // so NaN in `r` or `rl` returns `SRC = NaN`.
    let tout_nan_r = eval_tout_wind_enhancement(qnan, 1.0, 1.0e4);
    assert!(tout_nan_r.is_nan());
    let tout_nan_rl = eval_tout_wind_enhancement(1.0, qnan, 1.0e4);
    assert!(tout_nan_rl.is_nan());

    // `binary/private/binary_wind.f90:127` (`binary_wind.o:0x740`):
    // `f_min_mesa(raw, max_frac)` yields `max_frac` when `raw` is NaN and preserves `< 0`.
    let bh_nan_raw = eval_bondi_hoyle_wind_fraction(
        1.0, 1.0, 1.0, 10.0, 0.0, qnan, 0.1, 0.45,
    );
    assert_eq!(bh_nan_raw.to_bits(), 0.45_f64.to_bits());
    let bh_neg = eval_bondi_hoyle_wind_fraction(
        1.0, 1.0, 1.0, 10.0, 0.0, -2.0, 0.1, 0.45,
    );
    assert!(bh_neg < 0.0);

    // `binary/private/binary_mdot.f90:965` (`binary_mdot.o:0x55f..0x567`):
    // `f_min_mesa(f_max_mesa(m_a / m_d, 0.0667), 15.0)` snaps NaN `m_a / m_d` to `0.0667`.
    let (j_nan_q, mode_nan_q) =
        eval_accreted_material_j(1.0 * MSUN, qnan, 1.0 * RSUN, 10.0 * RSUN);
    let min_r_0667 =
        0.0425 * (10.0 * RSUN) * pow(0.0667 + 0.0667 * 0.0667, 0.25);
    assert!(1.0 * RSUN >= min_r_0667);
    assert_eq!(mode_nan_q, 1);
    assert!(j_nan_q.is_nan());
    let (j_small_r_nan_d, mode_small_r) =
        eval_accreted_material_j(qnan, 2.0 * MSUN, 1.0e5, 1.0e12);
    assert_eq!(mode_small_r, 2);
    assert_eq!(
        j_small_r_nan_d.to_bits(),
        (spyres_const::STANDARD_CGRAV * (2.0 * MSUN) * 1.0e5)
            .sqrt()
            .to_bits()
    );

    // `binary/private/binary_mdot.f90:453` (`binary_mdot.o:0x296d`) &
    // `binary/private/binary_history.f90:639-642` (`binary_history.o:0x1440`):
    // `f_min_mesa(sqrt(6)*eq, m_bh)` returns `m_bh` when `eq` is NaN.
    let (_mdot_nan_eq, eta_nan_eq) =
        eval_mdot_edd_with_overrides(5.0 * MSUN, qnan, 0.34, -1.0, -1.0);
    assert!(eta_nan_eq.is_nan());
    assert!(eval_bh_spin(5.0 * MSUN, qnan).is_nan());
    let spin_unclamped = eval_bh_spin(1.0e-3 * MSUN, 5.0 * MSUN);
    assert!(spin_unclamped.is_nan() || spin_unclamped < 0.0);

    // `binary/private/binary_mdot.f90:711-719,865-875`: NaN `m_donor` propagates through q.
    let ritter_nan = eval_ritter_mdot_thin(
        qnan,
        1.0 * MSUN,
        1.0 * RSUN,
        1.1 * RSUN,
        1.0e-7,
        1.0e4,
        5000.0,
        0.6,
        false,
    );
    assert!(ritter_nan.is_nan());
    let ritter_ecc_nan = eval_ritter_mdot_eccentric(
        qnan,
        1.0 * MSUN,
        1.0 * RSUN,
        1.1 * RSUN,
        0.2,
        1.0e-7,
        1.0e4,
        5000.0,
        0.6,
        false,
        8,
    );
    assert!(ritter_ecc_nan.is_nan());

    // `binary/private/binary_edot.f90:155-180` & `binary/private/binary_tides.f90:429` (`binary_tides.o:0x2d5`).
    let edot_nan = eval_edot_tidal_hut(
        1.0e-10,
        1.0 * MSUN,
        1.0 * MSUN,
        1.0 * RSUN,
        10.0 * RSUN,
        qnan,
        1.0e-5,
        1.0e5,
        1.0,
    );
    assert!(edot_nan.is_nan());
    // `f_min_mesa(1.0, pow(...))` has `1.0` as DST and `pow(...)` as SRC, so NaN `omega_surf` yields `NaN`.
    let kt_nan =
        eval_k_div_t_convective(1.0, 0.5, 1.0, 0.5, 1.0, 1.0e6, qnan, 2.0);
    assert!(kt_nan.is_nan());
    let synch_k = eval_k_div_t_convective(
        1.0,
        0.5,
        1.0,
        0.5,
        1.0,
        1.0e6,
        2.0 * std::f64::consts::PI / 1.0e6,
        2.0,
    );
    let inner = 0.5 * 0.5 * (1.0 - 0.25) / 3.0;
    let tau_conv = 0.431 * pow(inner, spyres_const::ONE_THIRD) * SECYER;
    assert_eq!(
        synch_k.to_bits(),
        (2.0 / 21.0 * 1.0 / tau_conv * 0.5).to_bits()
    );

    // `binary/private/binary_edot.f90:188-228`: `e = 0.0` evaluates quadrature (`0.0`); `m_accretor = NaN` yields `NaN`.
    let enh_zero = eval_edot_enhancement_isotropic(
        1.0 * MSUN,
        1.0 * MSUN,
        1.0 * RSUN,
        1.2 * RSUN,
        0.0,
        1.0e-7,
        1.0e4,
        5000.0,
        0.6,
        &[1.0 * RSUN],
        &[1.0e4],
        &[5000.0],
        &[0.6],
        &[5.0 / 3.0],
        false,
        8,
    )
    .expect("e=0 runs quadrature");
    assert_eq!(enh_zero.to_bits(), 0.0_f64.to_bits());
    let enh_nan = eval_edot_enhancement_isotropic(
        1.0 * MSUN,
        qnan,
        1.0 * RSUN,
        1.2 * RSUN,
        0.2,
        1.0e-7,
        1.0e4,
        5000.0,
        0.6,
        &[1.0 * RSUN],
        &[1.0e4],
        &[5000.0],
        &[0.6],
        &[5.0 / 3.0],
        false,
        8,
    )
    .expect("NaN mass flows through quadrature");
    assert!(enh_nan.is_nan());

    // `binary/private/binary_evolve.f90:439-446`: NaN explicit mdot is not swallowed to 0.
    assert!(blend_explicit_mdot(-1.0e-8, qnan, 0.5, 1.0e-3).is_nan());
    assert_eq!(
        blend_explicit_mdot(0.0, 1.0e-8, 0.5, 1.0e-3).to_bits(),
        0.0_f64.to_bits()
    );

    // `binary/private/binary_evolve.f90:127-131`: NaN eccentricity flows in `build_anomaly_grid`.
    let (_th, t_co_nan) = build_anomaly_grid(6, qnan);
    assert!(t_co_nan[1].is_nan());

    // `binary/private/binary_mdot.f90:988-1021` & `binary/private/binary_irradiation.f90:44` (`binary_irradiation.o:0x9c`).
    let mut s1 = load_zams_model(
        StarControls {
            initial_mass: 1.5,
            zbase: 0.02,
            ..StarControls::default()
        },
        StarJobControls::default(),
    )
    .expect("1.5 Msun ZAMS");
    spyres_star::io::report::set_phot_info(&mut s1);
    let mut s2 = s1.clone();
    s1.aux.xa_removed = vec![0.7; s1.species - 1];
    let err_xa = set_accretion_composition(&mut s1, &mut s2, true)
        .expect_err("short xa_removed must fail instead of zero-filling");
    assert!(matches!(err_xa, StarError::InvalidInput(_)));

    let pm_nan =
        BinarySystem::new_point_mass(s1.clone(), 5.0, 2.0, 0.0, true, qnan);
    assert!(pm_nan.controls.initial_bh_spin.is_nan());

    let mut pm_irrad =
        BinarySystem::new_point_mass(s1, 5.0, 2.0, 0.0, true, 0.5);
    pm_irrad.controls.col_depth_for_eps_extra = 10.0;
    pm_irrad.controls.accretion_powered_irradiation = true;
    pm_irrad.controls.max_f_irr = 5.0e12;
    pm_irrad.last_mdot.accretion_luminosity = qnan;
    pm_irrad
        .adjust_irradiation()
        .expect("adjust_irradiation NaN lum");
    assert_eq!(
        pm_irrad.donor.controls.irradiation_flux.to_bits(),
        5.0e12_f64.to_bits()
    );

    // `binary/private/binary_history.f90:559-676`:
    // `obs_mass_ratio` `f_min_mesa(m1/m2, m2/m1)`, `bh_spin`, `period == 0` Inf, `model_twins_flag` on `J_spin_2` / `P_rot_div_P_orb_2`.
    let BinaryCompanion::PointMass { mass_g, .. } = pm_irrad.companion else {
        panic!("expected PointMass companion");
    };
    let [m1_g, m2_g] = pm_irrad.star_masses_g();
    assert!((mass_g - m2_g).abs() < 1.0);
    pm_irrad.donor.controls.rotation_flag = true;
    pm_irrad.period = 0.0;
    pm_irrad.model_twins_flag = true;
    let specs = parse_binary_history_columns(
        "obs_mass_ratio\nbh_spin\nv_orb_1\nv_orb_2\nP_rot_div_P_orb_1\nP_rot_div_P_orb_2\n",
        None,
    )
    .expect("specs");
    let row =
        evaluate_binary_history_row(&pm_irrad, &specs).expect("history row");
    let get = |col: &str| -> f64 {
        row.iter()
            .find_map(|(k, v)| match *v {
                MesaCellValue::Float(x) if k == col => Some(x),
                _ => None,
            })
            .expect(col)
    };
    assert_eq!(get("obs_mass_ratio").to_bits(), (m1_g / m2_g).to_bits());
    assert_eq!(
        get("bh_spin").to_bits(),
        eval_bh_spin(m2_g, pm_irrad.eq_initial_bh_mass).to_bits()
    );
    assert!(get("v_orb_1").is_infinite() && get("v_orb_2").is_infinite());
    assert!(get("P_rot_div_P_orb_1").is_infinite());
    assert_eq!(
        get("P_rot_div_P_orb_2").to_bits(),
        get("P_rot_div_P_orb_1").to_bits()
    );

    let mut ctrl_nan = BinaryInlistControls {
        initial_bh_spin: qnan,
        ..BinaryInlistControls::default()
    };
    assert!(matches!(
        ctrl_nan.validate_values(),
        Err(StarError::InvalidInput(_))
    ));
    let mut ctrl_neg = BinaryInlistControls {
        initial_bh_spin: -0.25,
        ..BinaryInlistControls::default()
    };
    ctrl_neg.validate_values().expect("clamps < 0 to 0");
    assert_eq!(ctrl_neg.initial_bh_spin.to_bits(), 0.0_f64.to_bits());
    let mut ctrl_hi = BinaryInlistControls {
        initial_bh_spin: 1.5,
        ..BinaryInlistControls::default()
    };
    ctrl_hi.validate_values().expect("clamps > 1 to 1");
    assert_eq!(ctrl_hi.initial_bh_spin.to_bits(), 1.0_f64.to_bits());

    let tmp_spin = std::env::temp_dir()
        .join(format!("spyres_bin_nan_spin_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_spin);
    std::fs::create_dir_all(&tmp_spin).expect("mkdir");
    std::fs::write(
        tmp_spin.join("inlist"),
        "&binary_controls\n  initial_bh_spin = NaN\n/\n",
    )
    .expect("write");
    let res_nan_spin = BinaryInlistControls::from_case_dir(&tmp_spin);
    let _ = std::fs::remove_dir_all(&tmp_spin);
    assert!(res_nan_spin.is_err());
}
