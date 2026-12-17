// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `physics/mdot_implicit.rs`.

use crate::inlist::controls::BinaryInlistControls;
use spyres_const::{MSUN, SECYER};
use spyres_math::pow;

use crate::physics::mdot_implicit::*;

#[test]
fn test_f3_4_mesa_find0_quadratic_handles_cgs_mdot_scale_and_cubic_modes() {
    let u = MSUN / SECYER;
    let x_lo = -1.0e-5 * u;
    let x_mid = -2.0e-5 * u;
    let x_hi = -3.0e-5 * u;
    let root_q = mesa_find0_quadratic(x_lo, 0.08, x_mid, 0.01, x_hi, -0.09)
        .expect("CGS quadratic root must succeed without 1e-40 cutoff");
    assert!(root_q < x_lo && root_q > x_hi);

    // Compare `solver_type = 'cubic'` vs `'both'` vs `'bisect'` on odd try 3.
    let make_solver = |st: &str| {
        let mut c = BinaryInlistControls {
            mdot_scheme: String::from("roche_lobe"),
            solver_type: String::from(st),
            implicit_scheme_tolerance: 1.0e-4,
            ..BinaryInlistControls::default()
        };
        c.roche_min_mdot = 1.0e-20;
        let mut s = ImplicitMdotSolver::from_controls(&c, 1.5).unwrap();
        let _ = s
            .evaluate_trial("roche_lobe", 1, 20, x_lo, 0.0, 0.04, -0.5, 0.8)
            .unwrap();
        let _ = s
            .evaluate_trial("roche_lobe", 2, 20, x_hi, 0.0, -0.05, -0.5, 0.8)
            .unwrap();
        s
    };
    let mut s_cubic = make_solver("cubic");
    let mut s_both = make_solver("both");
    let mut s_bisect = make_solver("bisect");

    let p_cubic = s_cubic
        .evaluate_trial("roche_lobe", 3, 20, x_mid, 0.0, 0.005, -0.5, 0.8)
        .unwrap();
    let p_both = s_both
        .evaluate_trial("roche_lobe", 3, 20, x_mid, 0.0, 0.005, -0.5, 0.8)
        .unwrap();
    let p_bisect = s_bisect
        .evaluate_trial("roche_lobe", 3, 20, x_mid, 0.0, 0.005, -0.5, 0.8)
        .unwrap();
    // On odd try 3, `both` and `bisect` bisect `[x_mid, x_hi]`, while `cubic` runs `find0_quadratic`.
    assert_eq!(p_both, p_bisect);
    assert_ne!(p_cubic, p_bisect);
}

#[test]
fn test_f3_4_max_tries_plus_one_detachment_and_change_factor_update() {
    let u = MSUN / SECYER;
    let ctrl = BinaryInlistControls {
        mdot_scheme: String::from("roche_lobe"),
        max_tries_to_achieve: 3,
        implicit_scheme_tolerance: 1.0e-3,
        num_tries_for_increase_change_factor: 2,
        change_factor_increase: 1.2,
        max_change_factor: 2.0,
        ..BinaryInlistControls::default()
    };
    let mut solver = ImplicitMdotSolver::from_controls(&ctrl, 1.2).unwrap();

    // Try 1 (`mdot = 0`, overflowing): proposes `-starting_mdot`.
    let a1 = solver
        .evaluate_trial("roche_lobe", 1, 3, 0.0, 0.0, 0.01, -0.5, 0.8)
        .unwrap();
    assert_eq!(
        a1,
        ImplicitStepAction::TryNextMdot(-ctrl.starting_mdot * MSUN / SECYER)
    );
    // Try 2 (unbracketed, `mod(2, 2) == 0`): boosts `change_factor` `1.2 -> 1.44`.
    let a2 = solver
        .evaluate_trial(
            "roche_lobe",
            2,
            3,
            -ctrl.starting_mdot * MSUN / SECYER,
            0.0,
            0.01,
            -0.5,
            0.8,
        )
        .unwrap();
    assert!(matches!(a2, ImplicitStepAction::TryNextMdot(_)));
    assert!((solver.change_factor - 1.44).abs() < 1.0e-12);

    // Try 3 (`num_tries == max_tries_to_achieve`): still proposes a 4th try (`num_tries <= max_tries`).
    let a3 = solver
        .evaluate_trial(
            "roche_lobe",
            3,
            3,
            -ctrl.starting_mdot * MSUN / SECYER * 1.44,
            0.0,
            0.01,
            -0.5,
            0.8,
        )
        .unwrap();
    assert!(matches!(a3, ImplicitStepAction::TryNextMdot(_)));

    // Try 4 (`num_tries == max_tries + 1`): if within tolerance, accepts; if outside, retries.
    let mut solver_fail = solver.clone();
    let a4_ok = solver
        .evaluate_trial(
            "roche_lobe",
            4,
            3,
            -2.0 * ctrl.starting_mdot * u,
            0.0,
            -0.0004,
            -0.5,
            0.8,
        )
        .unwrap();
    assert_eq!(
        a4_ok,
        ImplicitStepAction::Converged(-2.0 * ctrl.starting_mdot * u)
    );
    let a4_fail = solver_fail
        .evaluate_trial(
            "roche_lobe",
            4,
            3,
            -2.0 * ctrl.starting_mdot * u,
            0.0,
            0.01,
            -0.5,
            0.8,
        )
        .unwrap();
    assert_eq!(a4_fail, ImplicitStepAction::ExceededMaxTries);

    // Detachment when `-next_mdot < roche_min_mdot` and `f < 0` returns `Detached` immediately,
    // and try 3 with `-next_mdot >= roche_min_mdot` uses `/ change_factor` (not invented `0.0`).
    let mut s_hi = ImplicitMdotSolver::from_controls(&ctrl, 1.5).unwrap();
    for t in 1..=3_i32 {
        let m_in = -1.0e-10 * u / pow(1.5, f64::from(t - 1));
        let act = s_hi
            .evaluate_trial(
                "roche_lobe",
                t as usize,
                20,
                m_in,
                0.0,
                -0.02,
                -0.5,
                0.8,
            )
            .unwrap();
        let ImplicitStepAction::TryNextMdot(m_out) = act else {
            panic!("expected TryNextMdot on try {t}, got {act:?}");
        };
        assert!(
            m_out < 0.0,
            "try 3 must divide by change_factor rather than jumping to 0"
        );
    }

    // Ritter `min_mdot_for_implicit` returns `Converged(explicit_mdot)` and does not seed `explicit_mdot` on try 1.
    let r_ctrl = BinaryInlistControls::default();
    let mut s_rit = ImplicitMdotSolver::from_controls(&r_ctrl, 1.5).unwrap();
    let exp_tiny = -1.0e-18 * u;
    assert_eq!(
        s_rit
            .evaluate_trial("Ritter", 1, 20, 0.0, exp_tiny, -0.2, -0.5, 0.8)
            .unwrap(),
        ImplicitStepAction::Converged(exp_tiny)
    );
    let exp_active = -1.0e-9 * u;
    assert_eq!(
        s_rit
            .evaluate_trial("Ritter", 1, 20, 0.0, exp_active, 0.0, -0.5, 0.8)
            .unwrap(),
        ImplicitStepAction::TryNextMdot(-r_ctrl.starting_mdot * MSUN / SECYER,)
    );

    // Post-step `change_factor`: unchanged on step 1 or when `mtransfer_rate_old == mtransfer_rate`.
    assert_eq!(
        update_change_factor_after_step(
            true,
            1.5,
            -1.0e-8 * u,
            -2.0e-8 * u,
            &r_ctrl
        ),
        1.5
    );
    assert_eq!(
        update_change_factor_after_step(
            false,
            1.5,
            -1.0e-8 * u,
            -1.0e-8 * u,
            &r_ctrl
        ),
        1.5
    );
    let cf_small_change = update_change_factor_after_step(
        false,
        1.5,
        -1.0e-8 * u,
        -1.01e-8 * u,
        &r_ctrl,
    );
    assert!(
        cf_small_change < 1.5 && cf_small_change >= r_ctrl.min_change_factor
    );
}

#[test]
fn test_unrecognized_solver_type_resolves_only_in_pick_mdot_for_implicit_rlo() {
    let bad_ctrl = BinaryInlistControls {
        mdot_scheme: String::from("roche_lobe"),
        solver_type: String::from("BOTH"),
        implicit_scheme_tolerance: 1.0e-4,
        ..BinaryInlistControls::default()
    };

    // Early exits before `pick_mdot_for_implicit_rlo` must NOT trigger the
    // `"both"` reset flag (`binary_mdot.f90:96-212, 342-348`).
    let mut s_early =
        ImplicitMdotSolver::from_controls(&bad_ctrl, 1.5).unwrap();
    assert_eq!(s_early.solver_mode, ImplicitSolverMode::Both);
    assert_eq!(
        s_early
            .evaluate_trial("roche_lobe", 1, 20, 0.0, 0.0, -0.01, -0.5, 0.8)
            .unwrap(),
        ImplicitStepAction::Detached
    );
    assert!(!s_early.take_reset_solver_type_to_both());

    assert_eq!(
        s_early
            .evaluate_trial("roche_lobe", 1, 20, 0.0, 0.0, -2.5e-5, -0.5, 0.8)
            .unwrap(),
        ImplicitStepAction::Converged(0.0)
    );
    assert!(!s_early.take_reset_solver_type_to_both());

    assert_eq!(
        s_early
            .evaluate_trial("roche_lobe", 21, 20, 0.0, 0.0, 0.01, -0.5, 0.8)
            .unwrap(),
        ImplicitStepAction::ExceededMaxTries
    );
    assert!(!s_early.take_reset_solver_type_to_both());

    // Entering `pick_mdot_for_implicit_rlo` triggers the reset flag once.
    let _ = s_early
        .evaluate_trial("roche_lobe", 1, 20, 0.0, 0.0, 0.01, -0.5, 0.8)
        .unwrap();
    assert!(s_early.take_reset_solver_type_to_both());
    assert!(!s_early.take_reset_solver_type_to_both());

    // Even when `pick_mdot_for_implicit_rlo` fails on unset `f_lo`/`f_hi`,
    // the entry check already resolved `solver_type = "both"`.
    let mut s_err = ImplicitMdotSolver::from_controls(&bad_ctrl, 1.5).unwrap();
    s_err.have_lo = true;
    s_err.have_hi = true;
    s_err.mdot_lo = -1.0e20;
    s_err.mdot_hi = -1.0e18;
    assert!(s_err
        .evaluate_trial("roche_lobe", 2, 20, -1.0e19, 0.0, 0.02, -0.5, 0.8)
        .is_err());
    assert!(s_err.take_reset_solver_type_to_both());
}
