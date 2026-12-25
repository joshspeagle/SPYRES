// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact bit-for-bit (`to_bits()`) oracle tests comparing `spyres-next-binary`
//! directly against the frozen `spyres-binary` crate across normal, boundary,
//! regime-switch, eccentric, NaN, and hard-limit inputs.

use spyres_binary::physics::jdot_tides as ref_jdot;
use spyres_binary::physics::mdot as ref_mdot;
use spyres_binary::physics::orbit as ref_orbit;
use spyres_binary::step::timestep as ref_ts;
use spyres_const::{MSUN, RSUN, SECYER};
use spyres_next_binary as next;

fn assert_bits_eq(label: &str, got: f64, expected: f64) {
    assert_eq!(
        got.to_bits(),
        expected.to_bits(),
        "{label}: got {got:.17e} (0x{:016x}), expected {expected:.17e} (0x{:016x})",
        got.to_bits(),
        expected.to_bits()
    );
}

fn to_ref_ts(
    ctrl: &next::BinaryTimestepControls,
) -> ref_ts::BinaryTimestepControls {
    ref_ts::BinaryTimestepControls {
        donor_time_step_yr: ctrl.donor_time_step_yr,
        donor_dt_sec: ctrl.donor_dt_sec,
        max_timestep_sec: ctrl.max_timestep_sec,
        time_delta_coeff: ctrl.time_delta_coeff,
        dt_softening_factor: ctrl.dt_softening_factor,
        rl_relative_gap: ctrl.rl_relative_gap,
        rl_relative_gap_old: ctrl.rl_relative_gap_old,
        angular_momentum_j: ctrl.angular_momentum_j,
        angular_momentum_j_old: ctrl.angular_momentum_j_old,
        separation: ctrl.separation,
        separation_old: ctrl.separation_old,
        eccentricity: ctrl.eccentricity,
        eccentricity_old: ctrl.eccentricity_old,
        env_donor: ctrl.env_donor,
        env_donor_old: ctrl.env_donor_old,
        m: ctrl.m,
        m_old: ctrl.m_old,
        is_point_mass_companion: ctrl.is_point_mass_companion,
        doing_first_model_of_run: ctrl.doing_first_model_of_run,
        ignore_hard_limits_this_step: ctrl.ignore_hard_limits_this_step,
        fm: ctrl.fm,
        fm_limit: ctrl.fm_limit,
        fr: ctrl.fr,
        fr_limit: ctrl.fr_limit,
        fr_dt_limit: ctrl.fr_dt_limit,
        fj: ctrl.fj,
        fa: ctrl.fa,
        fe: ctrl.fe,
        fe_limit: ctrl.fe_limit,
        fdm: ctrl.fdm,
    }
}

fn map_ref_violation(
    v: Option<ref_ts::BinaryHardLimitViolation>,
) -> Option<next::BinaryHardLimitViolation> {
    v.map(|kind| match kind {
        ref_ts::BinaryHardLimitViolation::FjHard => {
            next::BinaryHardLimitViolation::FjHard
        }
        ref_ts::BinaryHardLimitViolation::FmHard => {
            next::BinaryHardLimitViolation::FmHard
        }
        ref_ts::BinaryHardLimitViolation::FrHardDonor => {
            next::BinaryHardLimitViolation::FrHardDonor
        }
        ref_ts::BinaryHardLimitViolation::FrHardAccretor => {
            next::BinaryHardLimitViolation::FrHardAccretor
        }
        ref_ts::BinaryHardLimitViolation::FaHard => {
            next::BinaryHardLimitViolation::FaHard
        }
        ref_ts::BinaryHardLimitViolation::FeHard => {
            next::BinaryHardLimitViolation::FeHard
        }
        ref_ts::BinaryHardLimitViolation::FdmHardDonor => {
            next::BinaryHardLimitViolation::FdmHardDonor
        }
        ref_ts::BinaryHardLimitViolation::FdmHardAccretor => {
            next::BinaryHardLimitViolation::FdmHardAccretor
        }
    })
}

#[test]
fn oracle_orbit_and_roche_lobe_match_frozen_bits() {
    let cases = [
        (1.0 * MSUN, 1.0 * MSUN, 10.0 * RSUN, 0.0),
        (0.05 * MSUN, 10.0 * MSUN, 3.5 * RSUN, 0.15),
        (16.0 * MSUN, 1.4 * MSUN, 80.0 * RSUN, 0.65),
        (1.3 * MSUN, 0.8 * MSUN, 4.2 * RSUN, 0.0),
    ];
    for (m1, m2, sep, ecc) in cases {
        let rl = next::eval_rlobe(m1, m2, sep);
        assert_bits_eq("eval_rlobe", rl, ref_orbit::eval_rlobe(m1, m2, sep));
        for r in [0.5 * rl, rl * (1.0 - ecc), 1.08 * rl] {
            assert_bits_eq(
                "eval_rl_relative_gap",
                next::eval_rl_relative_gap(r, rl, ecc),
                ref_orbit::eval_rl_relative_gap(r, rl, ecc),
            );
        }
        let p = next::period_from_separation(m1, m2, sep);
        assert_bits_eq(
            "period_from_separation",
            p,
            ref_orbit::period_from_separation(m1, m2, sep),
        );
        assert_bits_eq(
            "separation_from_period",
            next::separation_from_period(m1, m2, p),
            ref_orbit::separation_from_period(m1, m2, p),
        );
        let j = next::eval_j_orb(m1, m2, sep, ecc);
        assert_bits_eq(
            "eval_j_orb",
            j,
            ref_orbit::eval_j_orb(m1, m2, sep, ecc),
        );
        assert_bits_eq(
            "separation_from_j_orb",
            next::separation_from_j_orb(m1, m2, j, ecc),
            ref_orbit::separation_from_j_orb(m1, m2, j, ecc),
        );
        assert_bits_eq(
            "eval_l2_overflow_limit",
            next::eval_l2_overflow_limit(m1, m2),
            ref_orbit::eval_l2_overflow_limit(m1, m2),
        );
    }

    // Eccentricity and even/odd anomaly-grid branches.
    for n in [1_usize, 2, 7, 16, 25] {
        for e in [0.0, 0.25, 0.72] {
            let (t_got, u_got) = next::build_anomaly_grid(n, e);
            let (t_ref, u_ref) = ref_orbit::build_anomaly_grid(n, e);
            assert_eq!(t_got.len(), t_ref.len());
            assert_eq!(u_got.len(), u_ref.len());
            for i in 0..t_got.len() {
                assert_bits_eq("theta_co", t_got[i], t_ref[i]);
                assert_bits_eq("time_co", u_got[i], u_ref[i]);
            }
        }
    }

    // NaN ordering on L2 limit.
    let nan = f64::NAN;
    assert_bits_eq(
        "eval_l2_overflow_limit(nan, 1)",
        next::eval_l2_overflow_limit(nan, MSUN),
        ref_orbit::eval_l2_overflow_limit(nan, MSUN),
    );
}

#[test]
fn oracle_ritter_and_kolb_f3_match_frozen_bits() {
    // Spans q clamps (<0.04, <0.5, 1.0, >10, >20), both kolb cap branches,
    // and both circular and eccentric paths.
    let setups = [
        (2.0 * MSUN, 0.05 * MSUN, 1.9 * RSUN, 2.0 * RSUN, 0.0, false),
        (1.0 * MSUN, 0.3 * MSUN, 1.05 * RSUN, 1.0 * RSUN, 0.0, false),
        (1.0 * MSUN, 0.3 * MSUN, 1.05 * RSUN, 1.0 * RSUN, 0.0, true),
        (1.0 * MSUN, 1.0 * MSUN, 0.99 * RSUN, 1.0 * RSUN, 0.2, true),
        (1.0 * MSUN, 12.0 * MSUN, 1.02 * RSUN, 1.0 * RSUN, 0.4, false),
        (1.0 * MSUN, 25.0 * MSUN, 1.02 * RSUN, 1.0 * RSUN, 0.4, true),
    ];
    let rho_surf = 2.0e-7;
    let p_surf = 5.0e4;
    let t_surf = 5800.0;
    let mu_surf = 1.25;

    for (md, ma, rd, rld, ecc, is_kolb) in setups {
        assert_bits_eq(
            "eval_ritter_h",
            next::eval_ritter_h(md, ma, rd, rho_surf, p_surf),
            ref_mdot::eval_ritter_h(md, ma, rd, rho_surf, p_surf),
        );
        assert_bits_eq(
            "eval_ritter_mdot_thin",
            next::eval_ritter_mdot_thin(
                md, ma, rd, rld, rho_surf, p_surf, t_surf, mu_surf, is_kolb,
            ),
            ref_mdot::eval_ritter_mdot_thin(
                md, ma, rd, rld, rho_surf, p_surf, t_surf, mu_surf, is_kolb,
            ),
        );
        for steps in [4_usize, 15, 24] {
            assert_bits_eq(
                "eval_ritter_mdot_eccentric",
                next::eval_ritter_mdot_eccentric(
                    md, ma, rd, rld, ecc, rho_surf, p_surf, t_surf, mu_surf,
                    is_kolb, steps,
                ),
                ref_mdot::eval_ritter_mdot_eccentric(
                    md, ma, rd, rld, ecc, rho_surf, p_surf, t_surf, mu_surf,
                    is_kolb, steps,
                ),
            );
        }
    }

    // NaN clamping semantics in q1/q2.
    assert_bits_eq(
        "eval_ritter_h(nan)",
        next::eval_ritter_h(MSUN, f64::NAN, RSUN, rho_surf, p_surf),
        ref_mdot::eval_ritter_h(MSUN, f64::NAN, RSUN, rho_surf, p_surf),
    );
    assert_bits_eq(
        "eval_ritter_mdot_thin(nan)",
        next::eval_ritter_mdot_thin(
            MSUN,
            f64::NAN,
            RSUN,
            RSUN,
            rho_surf,
            p_surf,
            t_surf,
            mu_surf,
            false,
        ),
        ref_mdot::eval_ritter_mdot_thin(
            MSUN,
            f64::NAN,
            RSUN,
            RSUN,
            rho_surf,
            p_surf,
            t_surf,
            mu_surf,
            false,
        ),
    );

    for g1 in [1.2, 4.0 / 3.0, 5.0 / 3.0, 2.0] {
        assert_bits_eq("kolb_f3", next::kolb_f3(g1), ref_mdot::kolb_f3(g1));
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_four_jdots_and_missing_wind_match_frozen_bits() {
    let md = 1.4 * MSUN;
    let ma = 0.9 * MSUN;
    let sep = 6.5 * RSUN;
    let ecc = 0.22;
    let p = next::period_from_separation(md, ma, sep);
    let j_orb = next::eval_j_orb(md, ma, sep, ecc);

    // 1. jdot_gr (normal + NaN sign-bit flip)
    assert_bits_eq(
        "eval_jdot_gr",
        next::eval_jdot_gr(md, ma, sep, j_orb),
        ref_jdot::eval_jdot_gr(md, ma, sep, j_orb),
    );
    assert_bits_eq(
        "eval_jdot_gr(nan)",
        next::eval_jdot_gr(f64::from_bits(0x7ff8_0000_0000_0012), ma, sep, j_orb),
        ref_jdot::eval_jdot_gr(
            f64::from_bits(0x7ff8_0000_0000_0012),
            ma,
            sep,
            j_orb,
        ),
    );

    // 2. jdot_ml (normal + distinct star_masses_g ordering)
    assert_bits_eq(
        "eval_jdot_ml",
        next::eval_jdot_ml(
            md, ma, sep, p, ecc, -1.0e17, -2.0e16, -5.0e15, -1.0e15, -3.0e16,
            1.5,
        ),
        ref_jdot::eval_jdot_ml(
            md, ma, sep, p, ecc, -1.0e17, -2.0e16, -5.0e15, -1.0e15, -3.0e16,
            1.5,
        ),
    );
    assert_bits_eq(
        "eval_jdot_ml_with_star_masses",
        next::eval_jdot_ml_with_star_masses(
            md,
            ma,
            [ma, md],
            sep,
            p,
            ecc,
            -1.0e17,
            -2.0e16,
            -5.0e15,
            -1.0e15,
            -3.0e16,
            1.2,
        ),
        ref_jdot::eval_jdot_ml_with_star_masses(
            md,
            ma,
            [ma, md],
            sep,
            p,
            ecc,
            -1.0e17,
            -2.0e16,
            -5.0e15,
            -1.0e15,
            -3.0e16,
            1.2,
        ),
    );

    // 3. jdot_mb (unscaled, damped > scale, damped <= scale, floor, NaN)
    for (qconv, scaled, mscale) in [
        (0.05, false, 0.02),
        (0.05, true, 0.02),
        (0.01, true, 0.02),
        (0.0, true, 0.02),
        (-1.0e-5, true, 0.02),
        (f64::NAN, true, 0.02),
    ] {
        assert_bits_eq(
            "eval_jdot_mb_magnitude",
            next::eval_jdot_mb_magnitude(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
                mscale,
            ),
            ref_jdot::eval_jdot_mb_magnitude(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
                mscale,
            ),
        );
        assert_bits_eq(
            "eval_jdot_mb",
            next::eval_jdot_mb(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
            ),
            ref_jdot::eval_jdot_mb(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
            ),
        );
        assert_bits_eq(
            "eval_jdot_mb_with_scale_mass",
            next::eval_jdot_mb_with_scale_mass(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
                mscale,
            ),
            ref_jdot::eval_jdot_mb_with_scale_mass(
                md,
                1.2 * RSUN,
                1.1 * RSUN,
                p,
                4.0,
                qconv,
                scaled,
                mscale,
            ),
        );
    }

    // 4. jdot_ls (plain, with winds, with am_removed branches)
    let dt = 1.0e4 * SECYER;
    assert_bits_eq(
        "eval_jdot_ls",
        next::eval_jdot_ls(1.2e50, 1.15e50, 0.8e50, 0.82e50, dt),
        ref_jdot::eval_jdot_ls(1.2e50, 1.15e50, 0.8e50, 0.82e50, dt),
    );
    assert_bits_eq(
        "eval_jdot_ls_with_winds",
        next::eval_jdot_ls_with_winds(
            1.2e50, 1.15e50, -1.0e16, 2.0e16, 0.8e50, 0.82e50, -2.0e15, 1.5e16,
            dt,
        ),
        ref_jdot::eval_jdot_ls_with_winds(
            1.2e50, 1.15e50, -1.0e16, 2.0e16, 0.8e50, 0.82e50, -2.0e15, 1.5e16,
            dt,
        ),
    );
    for (first, pm_i, twins, mdot_d, mdot_a) in [
        (true, 0_usize, false, -1.0e16, -2.0e15),
        (false, 0, false, -1.0e16, -2.0e15),
        (false, 0, false, 0.0, 1.0e15),
        (false, 2, true, -1.0e16, 0.0),
        (false, 2, false, -1.0e16, 0.0),
    ] {
        assert_bits_eq(
            "eval_jdot_ls_with_am_removed",
            next::eval_jdot_ls_with_am_removed(
                first, pm_i, twins, 1.2e50, 1.15e50, mdot_d, 3.0e48, -4.0e15,
                0.8e50, 0.82e50, mdot_a, 1.0e48, dt,
            ),
            ref_jdot::eval_jdot_ls_with_am_removed(
                first, pm_i, twins, 1.2e50, 1.15e50, mdot_d, 3.0e48, -4.0e15,
                0.8e50, 0.82e50, mdot_a, 1.0e48, dt,
            ),
        );
    }

    // 5. jdot_missing_wind
    for (is_pm, mstar_dot_a) in
        [(true, -1.0e15), (false, -1.0e15), (false, 1.0e15)]
    {
        assert_bits_eq(
            "eval_jdot_missing_wind",
            next::eval_jdot_missing_wind(
                is_pm,
                mstar_dot_a,
                -5.0e16,
                0.3,
                -1.0e15,
                2.5e16,
            ),
            ref_jdot::eval_jdot_missing_wind(
                is_pm,
                mstar_dot_a,
                -5.0e16,
                0.3,
                -1.0e15,
                2.5e16,
            ),
        );
    }
}

#[test]
fn oracle_binary_timestep_and_hard_limits_match_frozen_bits() {
    for code in 0..=8 {
        assert_eq!(
            next::binary_dt_why_str(code),
            ref_ts::binary_dt_why_str(code)
        );
    }

    let base = next::BinaryTimestepControls::default();
    let cases = [
        base.clone(),
        next::BinaryTimestepControls {
            doing_first_model_of_run: true,
            max_timestep_sec: -1.0,
            ..base.clone()
        },
        next::BinaryTimestepControls {
            angular_momentum_j: 0.998e52,
            ..base.clone()
        },
        next::BinaryTimestepControls {
            env_donor: 0.48,
            ..base.clone()
        },
        next::BinaryTimestepControls {
            rl_relative_gap: [-0.01, -0.05],
            rl_relative_gap_old: [-0.15, -0.08],
            ..base.clone()
        },
        next::BinaryTimestepControls {
            separation: 10.3 * RSUN,
            ..base.clone()
        },
        next::BinaryTimestepControls {
            eccentricity: 0.25,
            eccentricity_old: 0.20,
            ..base.clone()
        },
        next::BinaryTimestepControls {
            m: [0.98 * MSUN, 1.02 * MSUN],
            ..base.clone()
        },
        // Disables all soft limits (tests default 1e99 + softening).
        next::BinaryTimestepControls {
            fj: -1.0,
            fm: -1.0,
            fr: -1.0,
            fa: -1.0,
            fe: -1.0,
            fdm: -1.0,
            max_timestep_sec: 1.0e12,
            ..base.clone()
        },
    ];

    for ctrl in &cases {
        let ref_ctrl = to_ref_ts(ctrl);
        let (got_dt, got_why) =
            next::binary_pick_next_timestep(ctrl).expect("valid timestep");
        let (ref_dt, ref_why) =
            ref_ts::binary_pick_next_timestep(&ref_ctrl).expect("ref timestep");
        assert_bits_eq("binary_pick_next_timestep", got_dt, ref_dt);
        assert_eq!(got_why, ref_why);

        assert_eq!(
            next::check_binary_hard_limits(
                ctrl, 0.02, 0.15, 0.001, 0.02, 0.02, 0.01
            ),
            map_ref_violation(ref_ts::check_binary_hard_limits(
                &ref_ctrl, 0.02, 0.15, 0.001, 0.02, 0.02, 0.01
            ))
        );
    }

    // Ignore hard limits branch.
    let ignored = next::BinaryTimestepControls {
        angular_momentum_j: 0.5e52,
        ignore_hard_limits_this_step: true,
        ..base.clone()
    };
    assert_eq!(
        next::check_binary_hard_limits(
            &ignored, 0.02, 0.15, 0.001, 0.02, 0.02, 0.01
        ),
        None
    );

    // NaN in an earlier slot is swallowed by SSE minsd; assert parity.
    let nan_j_ctrl = next::BinaryTimestepControls {
        angular_momentum_j: f64::NAN,
        ..base.clone()
    };
    let (got_dt, got_why) =
        next::binary_pick_next_timestep(&nan_j_ctrl).expect("nan_j parity");
    let (ref_dt, ref_why) =
        ref_ts::binary_pick_next_timestep(&to_ref_ts(&nan_j_ctrl))
            .expect("ref nan_j parity");
    assert_bits_eq("binary_pick_next_timestep(nan_j)", got_dt, ref_dt);
    assert_eq!(got_why, ref_why);

    // NaN in the final minsd operand (`separation`) triggers the error branch.
    let nan_sep_ctrl = next::BinaryTimestepControls {
        separation: f64::NAN,
        ..base
    };
    assert!(next::binary_pick_next_timestep(&nan_sep_ctrl).is_err());
    assert!(
        ref_ts::binary_pick_next_timestep(&to_ref_ts(&nan_sep_ctrl)).is_err()
    );

    assert!(next::BinaryHardLimitViolation::FjHard.reduces_timestep_due_to_j());
    assert!(!next::BinaryHardLimitViolation::FmHard.reduces_timestep_due_to_j());
}
