// SPDX-License-Identifier: GPL-3.0-or-later
//! Oracle tests comparing `spyres-next-binary` against the frozen
//! `spyres-binary` crate on finite in-domain inputs (`to_bits()`), NaN/domain
//! error tests, and independent closed-form checks (Kepler round-trips and
//! Peters 1964 circular gravitational radiation).

use spyres_binary::physics::jdot_tides as ref_jdot;
use spyres_binary::physics::mdot as ref_mdot;
use spyres_binary::physics::orbit as ref_orbit;
use spyres_binary::step::timestep as ref_ts;
use spyres_const::{CLIGHT, MSUN, RSUN, SECYER, STANDARD_CGRAV};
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

fn assert_rel_close(label: &str, got: f64, expected: f64, tol: f64) {
    let denom = expected.abs().max(1.0e-300);
    let rel = (got - expected).abs() / denom;
    assert!(
        rel < tol,
        "{label}: got {got:.17e}, expected {expected:.17e}, rel_err={rel:.3e} >= {tol:.3e}"
    );
}

fn sample_step_state() -> next::BinaryStepState {
    next::BinaryStepState {
        donor_time_step_yr: 10.0,
        donor_dt_sec: 10.0 * SECYER,
        max_timestep_sec: 1.0e99,
        rl_relative_gap: [-0.1, 0.0],
        rl_relative_gap_old: [-0.1, 0.0],
        angular_momentum_j: 1.0e52,
        angular_momentum_j_old: 1.0e52,
        separation: 10.0 * RSUN,
        separation_old: 10.0 * RSUN,
        eccentricity: 0.0,
        eccentricity_old: 0.0,
        env_donor: 0.5,
        env_donor_old: 0.5,
        m: [MSUN, MSUN],
        m_old: [MSUN, MSUN],
        is_point_mass_companion: true,
        doing_first_model_of_run: false,
        ignore_hard_limits_this_step: false,
    }
}

fn to_ref_ts(
    state: &next::BinaryStepState,
    ctrl: &next::BinaryTimestepControls,
) -> ref_ts::BinaryTimestepControls {
    ref_ts::BinaryTimestepControls {
        donor_time_step_yr: state.donor_time_step_yr,
        donor_dt_sec: state.donor_dt_sec,
        max_timestep_sec: state.max_timestep_sec,
        time_delta_coeff: ctrl.time_delta_coeff,
        dt_softening_factor: ctrl.dt_softening_factor,
        rl_relative_gap: state.rl_relative_gap,
        rl_relative_gap_old: state.rl_relative_gap_old,
        angular_momentum_j: state.angular_momentum_j,
        angular_momentum_j_old: state.angular_momentum_j_old,
        separation: state.separation,
        separation_old: state.separation_old,
        eccentricity: state.eccentricity,
        eccentricity_old: state.eccentricity_old,
        env_donor: state.env_donor,
        env_donor_old: state.env_donor_old,
        m: state.m,
        m_old: state.m_old,
        is_point_mass_companion: state.is_point_mass_companion,
        doing_first_model_of_run: state.doing_first_model_of_run,
        ignore_hard_limits_this_step: state.ignore_hard_limits_this_step,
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
        let orbit = next::BinaryOrbit {
            m_donor: m1,
            m_accretor: m2,
            separation: sep,
            eccentricity: ecc,
        };
        let rl = next::eval_rlobe(m1, m2, sep).expect("valid rlobe");
        assert_bits_eq("eval_rlobe", rl, ref_orbit::eval_rlobe(m1, m2, sep));
        for r in [0.5 * rl, rl * (1.0 - ecc), 1.08 * rl] {
            assert_bits_eq(
                "eval_rl_relative_gap",
                next::eval_rl_relative_gap(r, rl, ecc).expect("valid gap"),
                ref_orbit::eval_rl_relative_gap(r, rl, ecc),
            );
        }
        let p =
            next::period_from_separation(m1, m2, sep).expect("valid period");
        assert_bits_eq(
            "period_from_separation",
            p,
            ref_orbit::period_from_separation(m1, m2, sep),
        );
        assert_bits_eq(
            "separation_from_period",
            next::separation_from_period(m1, m2, p).expect("valid sep"),
            ref_orbit::separation_from_period(m1, m2, p),
        );
        let j = next::eval_j_orb(orbit).expect("valid j_orb");
        assert_bits_eq(
            "eval_j_orb",
            j,
            ref_orbit::eval_j_orb(m1, m2, sep, ecc),
        );
        assert_bits_eq(
            "separation_from_j_orb",
            next::separation_from_j_orb(m1, m2, j, ecc)
                .expect("valid sep from j"),
            ref_orbit::separation_from_j_orb(m1, m2, j, ecc),
        );
        assert_bits_eq(
            "eval_l2_overflow_limit",
            next::eval_l2_overflow_limit(m1, m2).expect("valid l2"),
            ref_orbit::eval_l2_overflow_limit(m1, m2),
        );
    }

    // Eccentricity and even/odd anomaly-grid branches.
    for n in [1_usize, 2, 7, 16, 25] {
        for e in [0.0, 0.25, 0.72] {
            let (t_got, u_got) =
                next::build_anomaly_grid(n, e).expect("valid anomaly grid");
            let (t_ref, u_ref) = ref_orbit::build_anomaly_grid(n, e);
            assert_eq!(t_got.len(), t_ref.len());
            assert_eq!(u_got.len(), u_ref.len());
            for i in 0..t_got.len() {
                assert_bits_eq("theta_co", t_got[i], t_ref[i]);
                assert_bits_eq("time_co", u_got[i], u_ref[i]);
            }
        }
    }
}

#[test]
fn oracle_ritter_and_kolb_f3_match_frozen_bits() {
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
        let donor = next::DonorSurfaceState {
            m_donor: md,
            m_accretor: ma,
            r_donor: rd,
            rl_donor: rld,
            rho_surf,
            p_surf,
            t_surf,
            mu_surf,
        };
        assert_bits_eq(
            "eval_ritter_h",
            next::eval_ritter_h(&donor).expect("valid ritter_h"),
            ref_mdot::eval_ritter_h(md, ma, rd, rho_surf, p_surf),
        );
        assert_bits_eq(
            "eval_ritter_mdot_thin",
            next::eval_ritter_mdot_thin(&donor, is_kolb)
                .expect("valid ritter mdot"),
            ref_mdot::eval_ritter_mdot_thin(
                md, ma, rd, rld, rho_surf, p_surf, t_surf, mu_surf, is_kolb,
            ),
        );
        for steps in [4_usize, 15, 24] {
            assert_bits_eq(
                "eval_ritter_mdot_eccentric",
                next::eval_ritter_mdot_eccentric(&donor, ecc, is_kolb, steps)
                    .expect("valid eccentric ritter"),
                ref_mdot::eval_ritter_mdot_eccentric(
                    md, ma, rd, rld, ecc, rho_surf, p_surf, t_surf, mu_surf,
                    is_kolb, steps,
                ),
            );
        }
    }

    for g1 in [1.2, 4.0 / 3.0, 5.0 / 3.0, 2.0] {
        assert_bits_eq(
            "kolb_f3",
            next::kolb_f3(g1).expect("valid gamma1"),
            ref_mdot::kolb_f3(g1),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_four_jdots_and_missing_wind_match_frozen_bits() {
    let orbit = next::BinaryOrbit {
        m_donor: 1.4 * MSUN,
        m_accretor: 0.9 * MSUN,
        separation: 6.5 * RSUN,
        eccentricity: 0.22,
    };
    let p = next::period_from_separation(
        orbit.m_donor,
        orbit.m_accretor,
        orbit.separation,
    )
    .expect("valid period");
    let j_orb = next::eval_j_orb(orbit).expect("valid j_orb");

    // 1. jdot_gr (same bits as frozen kernel on finite inputs)
    assert_bits_eq(
        "eval_jdot_gr",
        next::eval_jdot_gr(orbit, j_orb).expect("valid jdot_gr"),
        ref_jdot::eval_jdot_gr(
            orbit.m_donor,
            orbit.m_accretor,
            orbit.separation,
            j_orb,
        ),
    );

    // 2. jdot_ml
    let rates = next::MassLossRates {
        mdot_sys_tr_donor: -1.0e17,
        mdot_sys_wind_donor: -2.0e16,
        mdot_sys_tr_accretor: -5.0e15,
        mdot_sys_wind_accretor: -1.0e15,
        mdot_sys_cct: -3.0e16,
        gamma_mt: 1.5,
    };
    assert_bits_eq(
        "eval_jdot_ml",
        next::eval_jdot_ml(orbit, p, &rates).expect("valid jdot_ml"),
        ref_jdot::eval_jdot_ml(
            orbit.m_donor,
            orbit.m_accretor,
            orbit.separation,
            p,
            orbit.eccentricity,
            rates.mdot_sys_tr_donor,
            rates.mdot_sys_wind_donor,
            rates.mdot_sys_tr_accretor,
            rates.mdot_sys_wind_accretor,
            rates.mdot_sys_cct,
            rates.gamma_mt,
        ),
    );

    // 3. jdot_mb (unscaled, damped > scale, damped <= scale, floor)
    for (qconv, scaled, mscale) in [
        (0.05, false, 0.02),
        (0.05, true, 0.02),
        (0.01, true, 0.02),
        (0.0, true, 0.02),
        (-1.0e-5, true, 0.02),
        (0.01, true, 0.05),
    ] {
        let mb = next::MagneticBrakingParams {
            m_star: orbit.m_donor,
            r_star: 1.2 * RSUN,
            rl_star: 1.1 * RSUN,
            period: p,
            gamma_mb: 4.0,
            q_conv_env: qconv,
            scale_for_low_qconv_env: scaled,
            mass_frac_for_scale: mscale,
        };
        assert_bits_eq(
            "eval_jdot_mb",
            next::eval_jdot_mb(&mb).expect("valid jdot_mb"),
            ref_jdot::eval_jdot_mb_with_scale_mass(
                mb.m_star,
                mb.r_star,
                mb.rl_star,
                mb.period,
                mb.gamma_mb,
                mb.q_conv_env,
                mb.scale_for_low_qconv_env,
                mb.mass_frac_for_scale,
            ),
        );
    }

    // 4. jdot_ls (all branches of the general spin-orbit formula)
    let dt = 1.0e4 * SECYER;
    for (first, pm_i, twins, mdot_d, mdot_a) in [
        (true, 0_usize, false, -1.0e16, -2.0e15),
        (false, 0, false, -1.0e16, -2.0e15),
        (false, 0, false, 0.0, 1.0e15),
        (false, 2, true, -1.0e16, 0.0),
        (false, 2, false, -1.0e16, 0.0),
    ] {
        let ls = next::SpinOrbitState {
            doing_first_model_of_run: first,
            point_mass_i: pm_i,
            model_twins_flag: twins,
            donor: next::SpinOrbitComponent {
                s_old: 1.2e50,
                s_new: 1.15e50,
                mstar_dot: mdot_d,
                am_removed: 3.0e48,
                mdot_system_wind: -4.0e15,
            },
            accretor: next::SpinOrbitComponent {
                s_old: 0.8e50,
                s_new: 0.82e50,
                mstar_dot: mdot_a,
                am_removed: 1.0e48,
                mdot_system_wind: 0.0,
            },
            dt,
        };
        assert_bits_eq(
            "eval_jdot_ls",
            next::eval_jdot_ls(&ls).expect("valid jdot_ls"),
            ref_jdot::eval_jdot_ls_with_am_removed(
                ls.doing_first_model_of_run,
                ls.point_mass_i,
                ls.model_twins_flag,
                ls.donor.s_old,
                ls.donor.s_new,
                ls.donor.mstar_dot,
                ls.donor.am_removed,
                ls.donor.mdot_system_wind,
                ls.accretor.s_old,
                ls.accretor.s_new,
                ls.accretor.mstar_dot,
                ls.accretor.am_removed,
                ls.dt,
            ),
        );
    }

    // 5. jdot_missing_wind
    for (is_pm, mstar_dot_a) in
        [(true, -1.0e15), (false, -1.0e15), (false, 1.0e15)]
    {
        let mw = next::MissingWindParams {
            is_point_mass: is_pm,
            mstar_dot_accretor: mstar_dot_a,
            mtransfer_rate: -5.0e16,
            fixed_xfer_fraction: 0.3,
            mdot_system_wind_accretor: -1.0e15,
            j_surf_accretor: 2.5e16,
        };
        assert_bits_eq(
            "eval_jdot_missing_wind",
            next::eval_jdot_missing_wind(&mw).expect("valid missing wind"),
            ref_jdot::eval_jdot_missing_wind(
                mw.is_point_mass,
                mw.mstar_dot_accretor,
                mw.mtransfer_rate,
                mw.fixed_xfer_fraction,
                mw.mdot_system_wind_accretor,
                mw.j_surf_accretor,
            ),
        );
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn oracle_binary_timestep_and_hard_limits_match_frozen_bits() {
    for reason in [
        next::BinaryTimestepReason::Companion,
        next::BinaryTimestepReason::RocheLobe,
        next::BinaryTimestepReason::AngularMomentum,
        next::BinaryTimestepReason::EnvelopeMass,
        next::BinaryTimestepReason::Separation,
        next::BinaryTimestepReason::Eccentricity,
        next::BinaryTimestepReason::ComponentMass,
    ] {
        assert_eq!(
            reason.as_mesa_str(),
            ref_ts::binary_dt_why_str(reason.mesa_code())
        );
    }

    let base_state = sample_step_state();
    let default_ctrl = next::BinaryTimestepControls::default();
    let hard_ctrl = next::BinaryTimestepControls {
        fm_hard: 0.02,
        fr_hard: 0.15,
        fj_hard: 0.001,
        fa_hard: 0.02,
        fe_hard: 0.02,
        fdm_hard: 0.01,
        ..default_ctrl
    };
    let disabled_ctrl = next::BinaryTimestepControls {
        fj: -1.0,
        fm: -1.0,
        fr: -1.0,
        fa: -1.0,
        fe: -1.0,
        fdm: -1.0,
        ..default_ctrl
    };

    let cases = [
        (base_state, hard_ctrl),
        (
            next::BinaryStepState {
                doing_first_model_of_run: true,
                max_timestep_sec: -1.0,
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                angular_momentum_j: 0.998e52,
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                env_donor: 0.48,
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                rl_relative_gap: [-0.01, -0.05],
                rl_relative_gap_old: [-0.15, -0.08],
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                separation: 10.3 * RSUN,
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                eccentricity: 0.25,
                eccentricity_old: 0.20,
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                m: [0.98 * MSUN, 1.02 * MSUN],
                ..base_state
            },
            hard_ctrl,
        ),
        (
            next::BinaryStepState {
                max_timestep_sec: 1.0e12,
                ..base_state
            },
            disabled_ctrl,
        ),
    ];

    for (state, ctrl) in &cases {
        let ref_ctrl = to_ref_ts(state, ctrl);
        let (got_dt, got_reason) = next::binary_pick_next_timestep(state, ctrl)
            .expect("valid timestep");
        let (ref_dt, ref_why) =
            ref_ts::binary_pick_next_timestep(&ref_ctrl).expect("ref timestep");
        assert_bits_eq("binary_pick_next_timestep", got_dt, ref_dt);
        assert_eq!(got_reason.mesa_code(), ref_why);

        assert_eq!(
            next::check_binary_hard_limits(state, ctrl)
                .expect("valid hard limits"),
            map_ref_violation(ref_ts::check_binary_hard_limits(
                &ref_ctrl,
                ctrl.fm_hard,
                ctrl.fr_hard,
                ctrl.fj_hard,
                ctrl.fa_hard,
                ctrl.fe_hard,
                ctrl.fdm_hard,
            ))
        );
    }

    let ignored = next::BinaryStepState {
        angular_momentum_j: 0.5e52,
        ignore_hard_limits_this_step: true,
        ..base_state
    };
    assert_eq!(
        next::check_binary_hard_limits(&ignored, &hard_ctrl)
            .expect("ignored hard limits"),
        None
    );

    assert!(next::BinaryHardLimitViolation::FjHard.reduces_timestep_due_to_j());
    assert!(!next::BinaryHardLimitViolation::FmHard.reduces_timestep_due_to_j());
}

#[test]
#[allow(clippy::too_many_lines)]
fn nan_and_invalid_inputs_return_errors() {
    let nan = f64::NAN;
    let valid_orbit = next::BinaryOrbit {
        m_donor: MSUN,
        m_accretor: MSUN,
        separation: 10.0 * RSUN,
        eccentricity: 0.1,
    };
    assert!(next::eval_rlobe(nan, MSUN, 10.0 * RSUN).is_err());
    assert!(next::eval_rlobe(-MSUN, MSUN, 10.0 * RSUN).is_err());
    assert!(next::eval_rl_relative_gap(RSUN, 0.0, 0.0).is_err());
    assert!(next::eval_rl_relative_gap(RSUN, RSUN, 1.0).is_err());
    assert!(next::separation_from_period(MSUN, MSUN, nan).is_err());
    assert!(next::period_from_separation(MSUN, MSUN, 0.0).is_err());
    assert!(next::eval_j_orb(next::BinaryOrbit {
        eccentricity: 1.0,
        ..valid_orbit
    })
    .is_err());
    assert!(next::separation_from_j_orb(MSUN, MSUN, -1.0, 0.0).is_err());
    assert!(next::eval_l2_overflow_limit(nan, MSUN).is_err());
    assert!(next::build_anomaly_grid(8, nan).is_err());

    let valid_donor = next::DonorSurfaceState {
        m_donor: MSUN,
        m_accretor: MSUN,
        r_donor: RSUN,
        rl_donor: RSUN,
        rho_surf: 2.0e-7,
        p_surf: 5.0e4,
        t_surf: 5800.0,
        mu_surf: 1.25,
    };
    assert!(next::eval_ritter_h(&next::DonorSurfaceState {
        m_accretor: nan,
        ..valid_donor
    })
    .is_err());
    assert!(next::eval_ritter_mdot_thin(
        &next::DonorSurfaceState {
            m_accretor: nan,
            ..valid_donor
        },
        false
    )
    .is_err());
    assert!(
        next::eval_ritter_mdot_eccentric(&valid_donor, nan, false, 8).is_err()
    );
    assert!(next::kolb_f3(1.0).is_err());
    assert!(next::kolb_f3(nan).is_err());

    assert!(next::eval_jdot_gr(
        next::BinaryOrbit {
            m_donor: nan,
            ..valid_orbit
        },
        1.0e52
    )
    .is_err());
    assert!(next::eval_jdot_mb(&next::MagneticBrakingParams {
        m_star: MSUN,
        r_star: RSUN,
        rl_star: RSUN,
        period: 1.0e5,
        gamma_mb: 4.0,
        q_conv_env: nan,
        scale_for_low_qconv_env: true,
        mass_frac_for_scale: 0.02,
    })
    .is_err());
    assert!(next::eval_jdot_ls(&next::SpinOrbitState {
        doing_first_model_of_run: false,
        point_mass_i: 0,
        model_twins_flag: false,
        donor: next::SpinOrbitComponent {
            s_old: 1.0e50,
            s_new: 1.0e50,
            mstar_dot: 0.0,
            am_removed: 0.0,
            mdot_system_wind: 0.0,
        },
        accretor: next::SpinOrbitComponent {
            s_old: 1.0e50,
            s_new: 1.0e50,
            mstar_dot: 0.0,
            am_removed: 0.0,
            mdot_system_wind: 0.0,
        },
        dt: 0.0,
    })
    .is_err());
    assert!(next::eval_jdot_missing_wind(&next::MissingWindParams {
        is_point_mass: false,
        mstar_dot_accretor: nan,
        mtransfer_rate: 0.0,
        fixed_xfer_fraction: 0.0,
        mdot_system_wind_accretor: 0.0,
        j_surf_accretor: 0.0,
    })
    .is_err());

    let ctrl = next::BinaryTimestepControls::default();
    let base = sample_step_state();
    assert!(next::binary_pick_next_timestep(
        &next::BinaryStepState {
            angular_momentum_j: nan,
            ..base
        },
        &ctrl
    )
    .is_err());
    assert!(next::binary_pick_next_timestep(
        &next::BinaryStepState {
            separation: nan,
            ..base
        },
        &ctrl
    )
    .is_err());
    assert!(next::check_binary_hard_limits(
        &next::BinaryStepState {
            angular_momentum_j: nan,
            ..base
        },
        &ctrl
    )
    .is_err());
}

#[test]
fn closed_form_kepler_and_peters_gr() {
    let tol = 1.0e-14;
    for (m1, m2, sep, ecc) in [
        (1.0 * MSUN, 1.0 * MSUN, 10.0 * RSUN, 0.0),
        (1.4 * MSUN, 1.4 * MSUN, 3.0 * RSUN, 0.0),
        (10.0 * MSUN, 1.4 * MSUN, 45.0 * RSUN, 0.35),
        (0.6 * MSUN, 0.25 * MSUN, 1.8 * RSUN, 0.62),
    ] {
        let orbit = next::BinaryOrbit {
            m_donor: m1,
            m_accretor: m2,
            separation: sep,
            eccentricity: ecc,
        };
        let j = next::eval_j_orb(orbit).expect("valid j_orb");
        let sep_from_j = next::separation_from_j_orb(m1, m2, j, ecc)
            .expect("valid separation_from_j_orb");
        assert_rel_close("Kepler J(a) round-trip", sep_from_j, sep, tol);

        let p =
            next::period_from_separation(m1, m2, sep).expect("valid period");
        let sep_from_p = next::separation_from_period(m1, m2, p)
            .expect("valid separation_from_period");
        assert_rel_close("Kepler P(a) round-trip", sep_from_p, sep, tol);
    }

    // Peters (1964) circular orbit:
    // da/dt = -(64/5) * G^3 * m1 * m2 * (m1 + m2) / (c^5 * a^3)
    // dJ/da = (1/2) * (J_orb / a)
    // jdot_gr = (da/dt) * (dJ/da)
    for (m1, m2, sep) in [
        (1.4 * MSUN, 1.4 * MSUN, 2.0 * RSUN),
        (10.0 * MSUN, 10.0 * MSUN, 15.0 * RSUN),
        (0.8 * MSUN, 0.5 * MSUN, 0.5 * RSUN),
    ] {
        let orbit = next::BinaryOrbit {
            m_donor: m1,
            m_accretor: m2,
            separation: sep,
            eccentricity: 0.0,
        };
        let j_orb = next::eval_j_orb(orbit).expect("valid j_orb");
        let got = next::eval_jdot_gr(orbit, j_orb).expect("valid jdot_gr");
        let g3 = STANDARD_CGRAV * STANDARD_CGRAV * STANDARD_CGRAV;
        let c5 = CLIGHT * CLIGHT * CLIGHT * CLIGHT * CLIGHT;
        let a3 = sep * sep * sep;
        let da_dt = -(64.0 / 5.0) * g3 * m1 * m2 * (m1 + m2) / (c5 * a3);
        let jdot_peters = 0.5 * (j_orb / sep) * da_dt;
        assert_rel_close(
            "Peters (1964) circular jdot_gr",
            got,
            jdot_peters,
            tol,
        );
    }
}

#[test]
fn orbit_jdot_ml_matches_tauris_vanden_heuvel_2003_analytic() {
    let m0 = [1.0 * MSUN, 1.4 * MSUN];
    let a0_rsun = 2.75;
    let a0_cm = a0_rsun * RSUN;
    let alpha = 0.4;
    let beta = 0.4;
    let delta = 0.19;
    let gamma = 2.0;
    let eps = 1.0 - alpha - beta - delta;

    let mut st = next::BinaryState::from_separation(m0, [0.0, 0.0], a0_cm, 0.0)
        .expect("from_separation");
    let mut ctrl = next::BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: true,
        do_jdot_ls: false,
        mass_transfer_alpha: alpha,
        mass_transfer_beta: beta,
        mass_transfer_delta: delta,
        mass_transfer_gamma: gamma,
        is_point_mass_companion: true,
        ignore_hard_limits_this_step: true,
        ..next::BinaryControls::default()
    };
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    ctrl.timestep.fdm_hard = -1.0;

    let mdot_g_s = -1.0e-7 * MSUN / SECYER;
    let dt_s = 1.0e3 * SECYER;
    let q0 = m0[0] / m0[1];
    let mut max_err = 0.0_f64;

    for _ in 0..200 {
        let m_new =
            [st.m[0] + mdot_g_s * dt_s, st.m[1] - mdot_g_s * eps * dt_s];
        let inp = next::DetachedOrbitInputs {
            m_new,
            r_new: [0.0, 0.0],
            qconv_core: [0.0, 0.0],
            qconv_env: [0.0, 0.0],
            env_mass_msun: [m_new[0] / MSUN, m_new[1] / MSUN],
            dt: dt_s,
        };
        let next::DetachedOrbitStep::Advanced(adv) =
            next::advance_orbit_step_with_rates(
                &st, &inp, &ctrl, mdot_g_s, None, None, true,
            )
            .expect("jdot_ml step")
        else {
            panic!("unexpected negative J");
        };
        st = adv.next;
        assert_eq!(st.jdot_gr, 0.0);
        assert_eq!(st.jdot_mb, 0.0);
        assert!(st.jdot_ml < 0.0);
        let a_exp = next::tauris_vanden_heuvel_2003_separation(
            a0_rsun,
            q0,
            st.m[0] / st.m[1],
            alpha,
            beta,
            delta,
            gamma,
        )
        .expect("tvdh analytic");
        let err = ((a_exp - st.separation / RSUN) / a_exp).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err < 1.0e-4,
        "jdot_ml max relative error vs Tauris & van den Heuvel (2003) eq. 16.20: {max_err:.3e}"
    );
}

#[test]
fn orbit_jdot_gr_matches_peters_1964_analytic() {
    let m0 = [0.5 * MSUN, 0.8 * MSUN];
    let a0_cm = 2.0 * RSUN;
    let mut st = next::BinaryState::from_separation(m0, [0.0, 0.0], a0_cm, 0.0)
        .expect("from_separation");
    let mut ctrl = next::BinaryControls {
        do_jdot_gr: true,
        do_jdot_mb: false,
        do_jdot_ml: true,
        do_jdot_ls: false,
        is_point_mass_companion: true,
        ignore_hard_limits_this_step: true,
        ..next::BinaryControls::default()
    };
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;

    let dt_s = 1.0e6 * SECYER;
    let inp = next::DetachedOrbitInputs {
        m_new: m0,
        r_new: [0.0, 0.0],
        qconv_core: [0.0, 0.0],
        qconv_env: [0.0, 0.0],
        env_mass_msun: [m0[0] / MSUN, m0[1] / MSUN],
        dt: dt_s,
    };
    let mut max_err = 0.0_f64;
    for _ in 0..100 {
        let next::DetachedOrbitStep::Advanced(adv) =
            next::advance_orbit_step_with_rates(
                &st, &inp, &ctrl, 0.0, None, None, true,
            )
            .expect("jdot_gr step")
        else {
            panic!("unexpected negative J");
        };
        st = adv.next;
        assert_eq!(st.jdot_mb, 0.0);
        assert_eq!(st.jdot_ml, 0.0);
        assert!(st.jdot_gr < 0.0);
        let a_exp_cm =
            next::peters_1964_separation_cm(a0_cm, m0[0], m0[1], st.age)
                .expect("peters analytic");
        let err = ((a_exp_cm - st.separation) / a_exp_cm).abs();
        max_err = max_err.max(err);
    }
    assert!(
        max_err < 1.0e-6,
        "jdot_gr max relative error vs Peters (1964): {max_err:.3e}"
    );
}

#[test]
fn orbit_jdot_ls_conserves_total_angular_momentum() {
    let m0 = [1.0 * MSUN, 0.8 * MSUN];
    let p0_s = 86_400.0;
    let mut st = next::BinaryState::from_period(m0, [0.0, 0.0], p0_s, 0.0)
        .expect("from_period");
    let j0 = st.angular_momentum_j;
    let mut ctrl = next::BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: false,
        do_jdot_ls: true,
        is_point_mass_companion: true,
        ignore_hard_limits_this_step: true,
        ..next::BinaryControls::default()
    };
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;

    let dt_s = 1.0e4 * SECYER;
    let mut s_spin = 0.0_f64;
    let ds = 1.0e48;
    let inp = next::DetachedOrbitInputs {
        m_new: m0,
        r_new: [0.0, 0.0],
        qconv_core: [0.0, 0.0],
        qconv_env: [0.0, 0.0],
        env_mass_msun: [m0[0] / MSUN, m0[1] / MSUN],
        dt: dt_s,
    };
    for step in 0..20 {
        let s_new = s_spin + ds;
        let ls = next::SpinOrbitState {
            doing_first_model_of_run: step == 0,
            point_mass_i: 2,
            model_twins_flag: false,
            donor: next::SpinOrbitComponent {
                s_old: s_spin,
                s_new,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            accretor: next::SpinOrbitComponent {
                s_old: 0.0,
                s_new: 0.0,
                mstar_dot: 0.0,
                am_removed: 0.0,
                mdot_system_wind: 0.0,
            },
            dt: dt_s,
        };
        let next::DetachedOrbitStep::Advanced(adv) =
            next::advance_orbit_step_with_rates(
                &st,
                &inp,
                &ctrl,
                0.0,
                None,
                Some(ls),
                true,
            )
            .expect("jdot_ls step")
        else {
            panic!("unexpected negative J");
        };
        st = adv.next;
        if step > 0 {
            s_spin = s_new;
        }
        assert_rel_close(
            "J_orb + S_1 conservation",
            st.angular_momentum_j + s_spin,
            j0,
            1.0e-14,
        );
    }

    // Verify from_separation round-trips from_period cleanly.
    let st_sep =
        next::BinaryState::from_separation(m0, [0.0, 0.0], st.separation, 0.0)
            .expect("from_separation");
    assert_rel_close(
        "from_separation period round-trip",
        st_sep.period,
        st.period,
        1.0e-14,
    );
}

#[test]
fn eval_mdot_edd_matches_frozen_spyres_binary_bits() {
    use spyres_binary::physics::edd_wind as ref_edd;

    let m_bh = 10.0 * MSUN;
    let kappa_surf = 0.34;
    let surface_h1 = 0.70;

    // 1. Electron-scattering default (`use_es_opacity_for_mdot_edd = true`).
    let p_es = next::EddingtonParams {
        m_accretor: m_bh,
        eq_initial_bh_mass: m_bh,
        kappa_surf,
        surface_h1,
        use_es_opacity_for_mdot_edd: true,
        use_this_for_mdot_edd_eta: -1.0,
        use_this_for_mdot_edd_msun_yr: -1.0,
    };
    let got_es = next::eval_mdot_edd(&p_es).expect("eval_mdot_edd es");
    let (want_mdot_es, want_eta_es) = ref_edd::eval_mdot_edd_with_overrides(
        m_bh, m_bh, kappa_surf, -1.0, -1.0,
    );
    assert_bits_eq("mdot_edd eta", got_es.eta, want_eta_es);
    // Reference `eval_mdot_edd_with_overrides` uses kappa_surf; verify exact
    // match on the kappa branch and closed-form ratio on the es branch.
    let p_kap = next::EddingtonParams {
        use_es_opacity_for_mdot_edd: false,
        ..p_es
    };
    let got_kap = next::eval_mdot_edd(&p_kap).expect("eval_mdot_edd kappa");
    assert_bits_eq("mdot_edd kappa", got_kap.mdot_edd, want_mdot_es);
    assert_bits_eq("mdot_edd kappa eta", got_kap.eta, want_eta_es);
    assert_rel_close(
        "mdot_edd es vs kappa scaling",
        got_es.mdot_edd * (0.2 * (1.0 + surface_h1)),
        got_kap.mdot_edd * kappa_surf,
        1.0e-14,
    );

    // 2. Cap accretion rate at Eddington limit and route excess to accretor loss.
    let mdot_try = -5.0 * got_es.mdot_edd;
    let eps = 0.8;
    let (comp_a, excess_a) =
        next::cap_accretion_rate_by_edd(mdot_try, eps, true, got_es.mdot_edd);
    assert_bits_eq("capped comp_mdot_a", comp_a, got_es.mdot_edd);
    assert_rel_close(
        "capped excess_a",
        excess_a,
        mdot_try * eps + got_es.mdot_edd,
        1.0e-15,
    );
    let (uncapped_a, uncapped_ex) =
        next::cap_accretion_rate_by_edd(mdot_try, eps, false, got_es.mdot_edd);
    assert_bits_eq("uncapped comp_mdot_a", uncapped_a, -(mdot_try * eps));
    assert_eq!(uncapped_ex, 0.0);
}

#[test]
fn roche_lobe_solver_handles_detached_and_overflow_steps() {
    let rctrl = next::RlofControls {
        mdot_scheme: next::MdotScheme::RocheLobe,
        implicit_scheme_tolerance: 1.0e-2,
        max_tries_to_achieve: 20,
        ..next::RlofControls::default()
    };
    let mut s = next::ImplicitRitterSolver::new(
        rctrl.clone(),
        rctrl.initial_change_factor,
    );
    assert_eq!(
        s.evaluate_roche_lobe_try(0.0, -0.05),
        next::ImplicitAction::Accept(0.0),
        "detached donor with zero mdot must accept immediately"
    );

    let mut s_ov = next::ImplicitRitterSolver::new(rctrl, 1.5);
    match s_ov.evaluate_roche_lobe_try(0.0, 0.01) {
        next::ImplicitAction::Redo(next_m) => assert!(next_m < 0.0),
        other => panic!("expected Redo on overflow, got {other:?}"),
    }
    assert_eq!(
        s_ov.evaluate_roche_lobe_try(-1.0e-12 * MSUN / SECYER, -0.005),
        next::ImplicitAction::Accept(-1.0e-12 * MSUN / SECYER),
        "gap inside [-tol, 0] must converge"
    );
}

#[test]
fn initial_orbit_sync_and_tidal_sync_conserve_total_j_and_match_frozen_tsync() {
    let m1 = 1.0 * MSUN;
    let m2 = 0.8 * MSUN;
    let r1 = 0.9 * RSUN;
    let p_s = 86_400.0;
    let mut st = next::BinaryState::from_period([m1, m2], [r1, 0.0], p_s, 0.0)
        .expect("from_period");
    let a = st.separation;
    let q = m2 / m1;

    // 1. Initial orbit sync sets omega == 2*pi/P.
    let mut omega = vec![0.0_f64; 4];
    let omega_orb = next::apply_initial_orbit_sync(&mut omega, p_s)
        .expect("initial_orbit_sync");
    assert_rel_close(
        "initial_orbit_sync omega",
        omega_orb,
        2.0 * std::f64::consts::PI / p_s,
        1.0e-15,
    );
    for &w in &omega {
        assert_bits_eq("synchronized omega zone", w, omega_orb);
    }

    // 2. Compare radiative k/T and t_sync against frozen spyres-binary (0 ULP).
    let got_kt_rad = next::eval_k_div_t_rad(m1, q, r1, a).expect("kt_rad");
    let ref_kt_rad = ref_jdot::eval_k_div_t_radiative_q(m1, q, r1, a);
    assert_bits_eq("k_div_t_rad", got_kt_rad, ref_kt_rad);
    let r_gyr_sq = 0.08;
    let got_tsync = next::eval_tsync_sec(got_kt_rad, q, r_gyr_sq, r1, a, 1.0)
        .expect("tsync");
    let ref_tsync = ref_jdot::eval_tsync(ref_kt_rad, q, r_gyr_sq, r1, a, 1.0);
    assert_bits_eq("tsync", got_tsync, ref_tsync);

    // 3. Tidal sync + jdot_ls conserves J_tot = J_orb + S_1 to <= 1e-12.
    let i_rot = vec![0.08 * r1 * r1; 4];
    let dm_bar = vec![0.25 * m1; 4];
    let mut j_rot: Vec<f64> =
        i_rot.iter().map(|&i| 0.3 * omega_orb * i).collect();
    let s0: f64 = j_rot.iter().zip(&dm_bar).map(|(j, dm)| j * dm).sum();
    let j_tot_0 = st.angular_momentum_j + s0;
    let dt_s = 1.0e4 * SECYER;

    let res = next::compute_tidal_sync_step(
        &i_rot,
        &j_rot,
        &dm_bar,
        &next::TidalSyncParams {
            sync_type: next::SyncType::OrbPeriod,
            sync_mode: next::SyncMode::Uniform,
            f_tid: 1.0,
            tidal_reduction: 2.0,
            eccentricity: 0.0,
            period_s: st.period,
            separation_cm: st.separation,
            m_star_g: m1,
            m_companion_g: m2,
            r_phot_cm: r1,
            dt_s,
            doing_first_model_of_run: false,
        },
        None,
    )
    .expect("compute_tidal_sync_step");

    for k in 0..4 {
        j_rot[k] += res.extra_jdot[k] * dt_s;
    }
    let s1: f64 = j_rot.iter().zip(&dm_bar).map(|(j, dm)| j * dm).sum();
    assert_rel_close("s_new vs integrated j_rot", s1, res.s_new, 1.0e-14);
    assert!(res.s_new > res.s_old, "sub-synchronous star must spin up");
    assert!(res.jdot_ls < 0.0, "orbital J must decrease to spin up star");

    let ctrl = next::BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: false,
        do_jdot_ls: true,
        is_point_mass_companion: true,
        ignore_hard_limits_this_step: true,
        ..next::BinaryControls::default()
    };
    let inp = next::DetachedOrbitInputs {
        m_new: [m1, m2],
        r_new: [r1, 0.0],
        qconv_core: [0.0, 0.0],
        qconv_env: [0.0, 0.0],
        env_mass_msun: [1.0, 0.8],
        dt: dt_s,
    };
    let ls = next::SpinOrbitState {
        doing_first_model_of_run: false,
        point_mass_i: 2,
        model_twins_flag: false,
        donor: next::SpinOrbitComponent {
            s_old: res.s_old,
            s_new: res.s_new,
            mstar_dot: 0.0,
            am_removed: 0.0,
            mdot_system_wind: 0.0,
        },
        accretor: next::SpinOrbitComponent {
            s_old: 0.0,
            s_new: 0.0,
            mstar_dot: 0.0,
            am_removed: 0.0,
            mdot_system_wind: 0.0,
        },
        dt: dt_s,
    };
    let next::DetachedOrbitStep::Advanced(adv) =
        next::advance_orbit_step_with_rates(
            &st,
            &inp,
            &ctrl,
            0.0,
            None,
            Some(ls),
            true,
        )
        .expect("tidal ls step")
    else {
        panic!("unexpected negative J");
    };
    st = adv.next;
    assert_rel_close(
        "tidal sync total angular momentum J_orb + S_1 conservation",
        st.angular_momentum_j + s1,
        j_tot_0,
        1.0e-12,
    );
}

#[test]
fn kerr_r_isco_and_eta_match_bardeen_exact_limits() {
    let m_bh = 10.0 * MSUN;

    // Non-spinning Schwarzschild BH: a* = 0 -> r_isco = 6, eta = 1 - sqrt(8/9) ≈ 0.05719
    let (r0, eq0) =
        next::eval_kerr_r_isco_and_eq_mass(m_bh, 0.0).expect("a*=0");
    assert_rel_close("r_isco(0)", r0, 6.0, 1.0e-13);
    assert_rel_close("eq_mass(0)", eq0, m_bh, 1.0e-13);
    let lim0 = next::eval_mdot_edd(&next::EddingtonParams {
        m_accretor: m_bh,
        eq_initial_bh_mass: eq0,
        kappa_surf: 0.34,
        surface_h1: 0.7,
        use_es_opacity_for_mdot_edd: true,
        use_this_for_mdot_edd_eta: -1.0,
        use_this_for_mdot_edd_msun_yr: -1.0,
    })
    .expect("eta(0)");
    assert_rel_close("eta(0)", lim0.eta, 1.0 - (8.0_f64 / 9.0).sqrt(), 1.0e-13);

    // Maximal Kerr BH: a* = 1 (and clamped a* = 2) -> r_isco = 1, eta = 1 - sqrt(1/3) ≈ 0.42265
    let (r1, eq1) =
        next::eval_kerr_r_isco_and_eq_mass(m_bh, 1.0).expect("a*=1");
    let (r2, eq2) =
        next::eval_kerr_r_isco_and_eq_mass(m_bh, 2.0).expect("a*=2 clamped");
    assert_rel_close("r_isco(1)", r1, 1.0, 1.0e-13);
    assert_bits_eq("r_isco clamped(2==1)", r2, r1);
    assert_bits_eq("eq_mass clamped(2==1)", eq2, eq1);
    let lim1 = next::eval_mdot_edd(&next::EddingtonParams {
        m_accretor: m_bh,
        eq_initial_bh_mass: eq1,
        kappa_surf: 0.34,
        surface_h1: 0.7,
        use_es_opacity_for_mdot_edd: true,
        use_this_for_mdot_edd_eta: -1.0,
        use_this_for_mdot_edd_msun_yr: -1.0,
    })
    .expect("eta(1)");
    assert_rel_close("eta(1)", lim1.eta, 1.0 - (1.0_f64 / 3.0).sqrt(), 1.0e-13);
}

#[test]
fn bondi_hoyle_and_kolb_thick_match_frozen_spyres_binary_bits() {
    use spyres_binary::physics::edd_wind as ref_edd;

    let m_d = 20.0 * MSUN;
    let m_a = 10.0 * MSUN;
    let r_d = 8.0 * RSUN;
    let sep = 25.0 * RSUN;
    let ecc = 0.2;
    let alpha_bh = 1.5;
    let beta_bh = 0.125;
    let max_frac = 0.5;

    let got_bh = next::eval_bondi_hoyle_wind_fraction(
        m_d, m_a, r_d, sep, ecc, alpha_bh, beta_bh, max_frac,
    )
    .expect("bhl wind");
    let ref_bh = ref_edd::eval_bondi_hoyle_wind_fraction(
        m_d, m_a, r_d, sep, ecc, alpha_bh, beta_bh, max_frac,
    );
    assert_bits_eq("bondi_hoyle_wind_fraction", got_bh, ref_bh);

    // Kolb & Ritter (1990) optically thick integral vs frozen oracle (0 ULP).
    let rl_d = 7.2 * RSUN;
    let r_prof = [8.0 * RSUN, 7.5 * RSUN, 7.0 * RSUN, 6.5 * RSUN];
    let p_prof = [1.0e4, 5.0e4, 2.0e5, 8.0e5];
    let t_prof = [2.5e4, 3.5e4, 5.0e4, 7.0e4];
    let mu_prof = [0.62, 0.62, 0.62, 0.62];
    let g1_prof = [1.6, 1.62, 1.65, 5.0 / 3.0];

    let got_k = next::eval_kolb_mdot_thick(
        m_d, m_a, rl_d, &r_prof, &p_prof, &t_prof, &mu_prof, &g1_prof,
    )
    .expect("kolb thick");
    let ref_k = ref_mdot::eval_kolb_mdot_thick(
        m_d, m_a, rl_d, &r_prof, &p_prof, &t_prof, &mu_prof, &g1_prof,
    )
    .expect("ref kolb thick");
    assert_bits_eq("eval_kolb_mdot_thick", got_k, ref_k);
    assert!(got_k < 0.0);

    // Radiation-corrected super- and sub-Eddington excess conservation.
    let mdot_edd = 1.0e-7 * MSUN / SECYER;
    let eta = 0.2;
    let (comp_sup, ex_sup, l_sup) = next::cap_accretion_rate_with_radiation(
        -5.0 * mdot_edd,
        1.0,
        0.0,
        true,
        true,
        mdot_edd,
        eta,
    );
    assert_rel_close(
        "super-edd comp_mdot",
        comp_sup,
        mdot_edd * (1.0 - eta),
        1.0e-15,
    );
    assert_rel_close(
        "super-edd excess includes radiated mass",
        ex_sup,
        -5.0 * mdot_edd + mdot_edd - l_sup / (CLIGHT * CLIGHT),
        1.0e-15,
    );
    let (comp_sub, ex_sub, l_sub) = next::cap_accretion_rate_with_radiation(
        -0.5 * mdot_edd,
        1.0,
        0.0,
        true,
        true,
        mdot_edd,
        eta,
    );
    assert_rel_close(
        "sub-edd comp_mdot",
        comp_sub,
        0.5 * mdot_edd * (1.0 - eta),
        1.0e-15,
    );
    assert_rel_close(
        "sub-edd excess equals -L_acc/c^2",
        ex_sub,
        -l_sub / (CLIGHT * CLIGHT),
        1.0e-15,
    );
}
