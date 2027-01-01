// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit and frozen-oracle tests for implicit conservative Ritter RLOF
//! (`#2205`, Wave 72 RLOF PR (b)):
//! - Ritter rate and `ImplicitRitterSolver` (`Cubic`, `Bisect`, `Both`)
//!   bit-exact parity against frozen `spyres-binary`;
//! - `removed_surface_x` mass-weighted composition and `update_change_factor`
//!   bit-exact parity;
//! - live two-engine `BinaryDriver` test exercising `enable_redo` +
//!   `set_mass_rate` + `redo`, exact `m1 + m2` conservation to binary64
//!   rounding, redo cleanup on zero/detached return, and
//!   `accretor_overflow_terminate`.

#![allow(clippy::cast_precision_loss, clippy::float_cmp)]

use std::sync::{Arc, Mutex};

use spyres_binary::inlist::controls::BinaryInlistControls;
use spyres_binary::physics::mdot as ref_mdot;
use spyres_binary::physics::mdot_implicit::{
    update_change_factor_after_step as ref_update_change_factor,
    ImplicitMdotSolver as RefImplicitSolver, ImplicitStepAction as RefAction,
};
use spyres_const::{MSUN, PI, RSUN, SECYER, STANDARD_CGRAV};
use spyres_math::exp;
use spyres_next_binary::driver::{BinaryControls, BinaryDriver, BinaryOutcome};
use spyres_next_binary::orbit::{eval_rlobe, separation_from_period};
use spyres_next_binary::ritter::{eval_ritter_mdot_thin, DonorSurfaceState};
use spyres_next_binary::rlof::{
    donor_surface_state, find0, find0_quadratic, removed_surface_x,
    update_change_factor, ImplicitAction, ImplicitRitterSolver,
    ImplicitSolverType, RlofControls,
};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::Engine;
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::physics::{EnergyForm, EpsMdotStepData};
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::wind_mesh::WindMassRule;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;
type EpsSlot = Arc<Mutex<Option<EpsMdotStepData>>>;

fn assert_bits_eq(label: &str, got: f64, want: f64) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: got={got:.17e} ({:#x}) != want={want:.17e} ({:#x})",
        got.to_bits(),
        want.to_bits()
    );
}

fn star_mass(e: &StarEngine) -> f64 {
    e.state().dm.iter().sum::<f64>() + e.state().inner.m
}

fn make_rlof_star(
    mass_msun: f64,
    dt_yr: f64,
) -> (StarEngine, Species, EpsSlot) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.external_mass_change = true;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.eps_mdot_factor = 1.0;
    cfg.schedule = vec![dt_yr * SECYER; 4];

    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(mass_msun).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * SECYER;
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let eps_out = comps
        .physics
        .eps_mdot_out
        .clone()
        .expect("eps_mdot_out slot");
    let sp = Species::of_net_name(&cfg.net_name).expect("species table");
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut eng = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    eng.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (eng, sp, eps_out)
}

#[test]
#[allow(clippy::too_many_lines)]
fn ritter_and_implicit_solver_match_frozen_spyres_binary_bits() {
    let donor = DonorSurfaceState {
        m_donor: 1.0 * MSUN,
        m_accretor: 0.8 * MSUN,
        r_donor: 0.92 * RSUN,
        rl_donor: 0.9195 * RSUN,
        rho_surf: 2.0e-7,
        p_surf: 7.0e4,
        t_surf: 5620.0,
        mu_surf: 1.306,
    };
    let got_r = eval_ritter_mdot_thin(&donor, false).expect("ritter");
    let ref_r = ref_mdot::eval_ritter_mdot_thin(
        donor.m_donor,
        donor.m_accretor,
        donor.r_donor,
        donor.rl_donor,
        donor.rho_surf,
        donor.p_surf,
        donor.t_surf,
        donor.mu_surf,
        false,
    );
    assert_bits_eq("ritter_thin", got_r, ref_r);

    // Check quadratic and secant root finders on a known root x* = -3.0.
    let f = |x: f64| (x + 3.0) * (x - 1.0);
    let q_root = find0_quadratic(-4.0, f(-4.0), -2.5, f(-2.5), -1.0, f(-1.0))
        .expect("quadratic root");
    assert!(
        (q_root - (-3.0)).abs() <= 1.0e-12,
        "quadratic root={q_root:.17e}"
    );
    assert_eq!(find0(-2.0, 1.0, 2.0, 1.0), 0.0);

    // Compare ImplicitRitterSolver step-by-step against frozen
    // spyres-binary::physics::mdot_implicit::ImplicitMdotSolver across all
    // three solver modes.
    let mdot_target = -2.75e-9 * MSUN / SECYER;
    let explicit_curve = |m_try: f64| -> f64 {
        let ratio = (m_try / mdot_target).max(0.0);
        mdot_target * (1.0 - 0.18 * (ratio - 1.0))
    };

    for (mode, ref_name) in [
        (ImplicitSolverType::Both, "both"),
        (ImplicitSolverType::Cubic, "cubic"),
        (ImplicitSolverType::Bisect, "bisect"),
    ] {
        let rctrl = RlofControls {
            solver_type: mode,
            implicit_scheme_tolerance: 1.0e-3,
            max_tries_to_achieve: 40,
            ..RlofControls::default()
        };
        let mut ref_bctrl = BinaryInlistControls {
            mdot_scheme: "Ritter".to_owned(),
            solver_type: ref_name.to_owned(),
            implicit_scheme_tolerance: rctrl.implicit_scheme_tolerance,
            implicit_scheme_tiny_factor: rctrl.implicit_scheme_tiny_factor,
            max_tries_to_achieve: i64::from(rctrl.max_tries_to_achieve),
            initial_change_factor: rctrl.initial_change_factor,
            max_change_factor: rctrl.max_change_factor,
            min_change_factor: rctrl.min_change_factor,
            change_factor_fraction: rctrl.change_factor_fraction,
            implicit_lambda: rctrl.implicit_lambda,
            num_tries_for_increase_change_factor: i64::from(
                rctrl.num_tries_for_increase_change_factor,
            ),
            change_factor_increase: rctrl.change_factor_increase,
            starting_mdot: rctrl.starting_mdot_msun_yr,
            min_mdot_for_implicit: rctrl.min_mdot_for_implicit_msun_yr,
            max_implicit_abs_mdot: rctrl.max_implicit_abs_mdot_msun_yr,
            ..BinaryInlistControls::default()
        };
        let mut got_s = ImplicitRitterSolver::new(
            rctrl.clone(),
            rctrl.initial_change_factor,
        );
        let mut ref_s = RefImplicitSolver::from_controls(
            &ref_bctrl,
            rctrl.initial_change_factor,
        )
        .expect("ref solver");

        let mut m_try = 0.0_f64;
        let mut converged = false;
        for iter in 1..=45_usize {
            let exp_m = explicit_curve(m_try);
            let got_act = got_s.evaluate_try(m_try, exp_m);
            let ref_act = ref_s
                .evaluate_trial(
                    "Ritter",
                    iter,
                    usize::try_from(rctrl.max_tries_to_achieve).expect("u32"),
                    m_try,
                    exp_m,
                    0.0,
                    0.0,
                    0.8,
                )
                .expect("ref evaluate_trial");
            match (got_act, ref_act) {
                (ImplicitAction::Accept(gm), RefAction::Converged(rm)) => {
                    assert_bits_eq(
                        &format!("{ref_name} accept@{iter}"),
                        gm,
                        rm,
                    );
                    converged = true;
                    break;
                }
                (ImplicitAction::Redo(gm), RefAction::TryNextMdot(rm)) => {
                    assert_bits_eq(&format!("{ref_name} redo@{iter}"), gm, rm);
                    m_try = gm;
                }
                (ImplicitAction::Retry, RefAction::ExceededMaxTries) => break,
                (g, r) => {
                    panic!("{ref_name}@{iter} mismatch: got={g:?} ref={r:?}")
                }
            }
            ref_bctrl.change_factor_increase = rctrl.change_factor_increase;
        }
        assert!(converged, "{ref_name} failed to converge");
        assert_bits_eq(
            &format!("{ref_name} change_factor"),
            got_s.change_factor,
            ref_s.change_factor,
        );
    }

    // Verify Retry when max_tries_to_achieve is exceeded on a non-converging curve.
    let mut stuck = ImplicitRitterSolver::new(
        RlofControls {
            max_tries_to_achieve: 3,
            ..RlofControls::default()
        },
        1.5,
    );
    let mut m = -1.0e-12 * MSUN / SECYER;
    let mut hit_retry = false;
    for _ in 0..5 {
        match stuck.evaluate_try(m, -1.0e-2 * MSUN / SECYER) {
            ImplicitAction::Redo(next) => m = next,
            ImplicitAction::Retry => {
                hit_retry = true;
                break;
            }
            ImplicitAction::Accept(v) => panic!("unexpected accept: {v:e}"),
        }
    }
    assert!(hit_retry, "expected Retry past max_tries_to_achieve");
    assert_eq!(
        stuck.evaluate_try(0.0, f64::NEG_INFINITY),
        ImplicitAction::Retry,
        "non-finite explicit_mdot must trigger Retry instead of NaN bracket"
    );

    // Verify update_change_factor matches frozen binary_finish_step bits.
    let rctrl = RlofControls::default();
    let bctrl = BinaryInlistControls::default();
    for (old_cf, m_old, m_new) in [
        (1.5, 0.0, -1.0e-9),
        (1.5, -1.0e-9, -1.0e-9),
        (1.5, -1.0e-9, -2.0e-9),
        (1.3, -2.0e-9, -1.5e-9),
        (1.06, -1.0e-12, -1.0e-6),
    ] {
        let got = update_change_factor(old_cf, m_old, m_new, &rctrl);
        let want =
            ref_update_change_factor(false, old_cf, m_old, m_new, &bctrl);
        assert_bits_eq("update_change_factor", got, want);
    }
}

#[test]
fn removed_surface_x_conserves_multi_zone_composition() {
    let (e, _, _) = make_rlof_star(1.0, 1.0e5);
    let mut st = e.state().clone();
    let ns = st.x.n_species();
    for s in 0..ns {
        st.x.set(
            s,
            0,
            if s == 0 {
                0.70
            } else if s == 2 {
                0.30
            } else {
                0.0
            },
        );
        st.x.set(
            s,
            1,
            if s == 0 {
                0.40
            } else if s == 2 {
                0.60
            } else {
                0.0
            },
        );
    }
    let x_single = removed_surface_x(&st, 0.5 * st.dm[0]);
    assert_bits_eq("single_zone h1", x_single[0], 0.70);
    assert_bits_eq("single_zone he4", x_single[2], 0.30);

    let dm_rem = st.dm[0] + 0.5 * st.dm[1];
    let x_multi = removed_surface_x(&st, dm_rem);
    let want_h1 = (st.dm[0] * 0.70 + 0.5 * st.dm[1] * 0.40) / dm_rem;
    let want_he4 = (st.dm[0] * 0.30 + 0.5 * st.dm[1] * 0.60) / dm_rem;
    assert!((x_multi[0] - want_h1).abs() <= 1.0e-15);
    assert!((x_multi[2] - want_he4).abs() <= 1.0e-15);
    assert!((x_multi.iter().sum::<f64>() - 1.0).abs() <= 1.0e-15);
}

#[test]
#[allow(clippy::too_many_lines)]
fn live_driver_rlof_redo_conserves_mass_and_terminates_on_accretor_overflow() {
    let dt_yr = 1.0e6;
    let (s1, sp1, _eps1) = make_rlof_star(1.5, dt_yr);
    let (s2, sp2, _eps2) = make_rlof_star(1.3, dt_yr);

    let m1_0 = star_mass(&s1);
    let m2_0 = star_mass(&s2);
    let m_tot_0 = m1_0 + m2_0;

    // Measure post-step photospheric radius of the unperturbed toy donor so we
    // can place the orbit right at Roche-lobe grazing (R1 ≈ RL1, finite Ritter
    // rate ~ -1e-12..-1e-7 Msun/yr) rather than overflowing by +28%.
    let (mut probe1, _, _) = make_rlof_star(1.5, dt_yr);
    probe1.step().expect("probe1 step");
    let r1_post = exp(probe1.state().ln_r[0]);
    let q_rl1 = eval_rlobe(m1_0, m2_0, 1.0).expect("rlobe/a");
    let a_init = (r1_post / q_rl1) * 0.9999;
    let p_init = 2.0
        * PI
        * (a_init * a_init * a_init / (STANDARD_CGRAV * m_tot_0)).sqrt();

    let mut ctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: true,
        do_jdot_mb: false,
        max_dt_s: dt_yr * SECYER,
        accretor_overflow_terminate: 0.0,
        ..BinaryControls::default()
    };
    ctrl.rlof = RlofControls {
        implicit_scheme_tolerance: 1.0e-2,
        max_tries_to_achieve: 25,
        starting_mdot_msun_yr: 1.0e-12,
        min_mdot_for_implicit_msun_yr: 1.0e-20,
        ..RlofControls::default()
    };

    let mut drv = BinaryDriver::new(
        s1,
        s2,
        [s_conv(), s_conv()],
        [sp1, sp2],
        p_init,
        0.0,
        ctrl,
    )
    .expect("BinaryDriver");

    let rec = match drv.step().expect("RLOF step") {
        BinaryOutcome::Accepted(r) => r,
        BinaryOutcome::Terminated { reason, .. } => {
            panic!("unexpected early termination: {reason}")
        }
    };
    let ds1 = donor_surface_state(
        drv.star1.state(),
        drv.star1.derived(),
        star_mass(&drv.star1),
        star_mass(&drv.star2),
        exp(drv.star1.state().ln_r[0]),
        drv.state.rl[0],
    )
    .expect("post-step donor_surface_state");
    let ritter1 = eval_ritter_mdot_thin(&ds1, false).expect("ritter1");
    assert!(ritter1.is_finite() && ritter1 < 0.0, "ritter1={ritter1:e}");
    assert!(
        rec.mtransfer_rate < 0.0,
        "expected active RLOF transfer, got {:e}",
        rec.mtransfer_rate
    );
    assert!(
        rec.redos >= 1,
        "expected implicit Ritter loop to perform redo iterations, got redos={}",
        rec.redos
    );
    let m1_1 = star_mass(&drv.star1);
    let m2_1 = star_mass(&drv.star2);
    assert!(m1_1 < m1_0, "donor must lose mass: {m1_1:e} vs {m1_0:e}");
    assert!(m2_1 > m2_0, "accretor must gain mass: {m2_1:e} vs {m2_0:e}");
    let m_tot_rel = ((m1_1 + m2_1) - m_tot_0).abs() / m_tot_0;
    assert!(
        m_tot_rel <= 1.0e-14,
        "total mass must be conserved to binary64 rounding: rel={m_tot_rel:.3e}"
    );
    eprintln!(
        "LIVE_RLOF: redos={} retries={} mdot={:.3e} Msun/yr m_tot_rel={m_tot_rel:.3e} ritter1={:.3e}",
        rec.redos,
        rec.retries,
        rec.mtransfer_rate * SECYER / MSUN,
        ritter1 * SECYER / MSUN
    );

    // Second test: accretor (star 2, 1.5 Msun) overflows its Roche lobe while
    // donor (star 1, 1.3 Msun) remains slightly detached (finite Ritter rate),
    // verifying `accretor_overflow_terminate` fires cleanly after convergence.
    let (t1, tsp1, _) = make_rlof_star(1.3, dt_yr);
    let (t2, tsp2, _) = make_rlof_star(1.5, dt_yr);
    let tm1 = star_mass(&t1);
    let tm2 = star_mass(&t2);
    let q_rl2 = eval_rlobe(tm2, tm1, 1.0).expect("rl2/a");
    let a_acc = 0.999 * r1_post / q_rl2;
    let p_acc = 2.0
        * PI
        * (a_acc * a_acc * a_acc / (STANDARD_CGRAV * (tm1 + tm2))).sqrt();
    let mut tctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: true,
        do_jdot_mb: false,
        max_dt_s: dt_yr * SECYER,
        accretor_overflow_terminate: 0.0,
        ..BinaryControls::default()
    };
    tctrl.rlof.min_mdot_for_implicit_msun_yr = 1.0e-20;
    let sep_check = separation_from_period(tm1, tm2, p_acc).expect("sep");
    assert!(eval_rlobe(tm2, tm1, sep_check).expect("rl2") < r1_post);

    let mut tdrv = BinaryDriver::new(
        t1,
        t2,
        [s_conv(), s_conv()],
        [tsp1, tsp2],
        p_acc,
        0.0,
        tctrl,
    )
    .expect("tight BinaryDriver");
    match tdrv.step().expect("overflow step") {
        BinaryOutcome::Terminated { reason, record } => {
            assert!(
                reason.contains("accretor (star 2) overflowed Roche lobe"),
                "unexpected termination reason: {reason}"
            );
            assert!(record.is_some());
        }
        BinaryOutcome::Accepted(r) => {
            panic!(
                "expected accretor overflow termination, got accepted: {r:?}"
            )
        }
    }
}

fn s_conv() -> spyres_next_star::mlt::Convection {
    StarConfig::new("basic.net", 0.02, 1.89).conv
}

#[test]
fn change_factor_updates_from_boosted_solver_value_at_try_21() {
    let rctrl = RlofControls {
        implicit_scheme_tolerance: 1.0e-3,
        max_tries_to_achieve: 25,
        initial_change_factor: 1.2,
        min_change_factor: 1.05,
        max_change_factor: 1.5,
        num_tries_for_increase_change_factor: 20,
        change_factor_increase: 1.1,
        implicit_lambda: 0.25,
        change_factor_fraction: 0.9,
        ..RlofControls::default()
    };
    let mut solver =
        ImplicitRitterSolver::new(rctrl.clone(), rctrl.initial_change_factor);
    let m_old = -1.0e-12 * MSUN / SECYER;
    let mut m_try = m_old;
    let huge = -1.0e-1 * MSUN / SECYER;

    for iter in 1..=20 {
        match solver.evaluate_try(m_try, huge) {
            ImplicitAction::Redo(next) => {
                if iter < 20 {
                    assert_bits_eq(
                        "unboosted cf",
                        solver.change_factor,
                        rctrl.initial_change_factor,
                    );
                }
                m_try = next;
            }
            other => panic!("iter {iter}: expected Redo, got {other:?}"),
        }
    }
    let boosted = rctrl
        .max_change_factor
        .min(rctrl.change_factor_increase * rctrl.initial_change_factor);
    assert_bits_eq("boosted cf at try 20", solver.change_factor, boosted);

    // Accept on try 21 and confirm update_change_factor uses the boosted
    // solver.change_factor rather than the unboosted start-of-step value.
    let accepted = match solver.evaluate_try(m_try, m_try) {
        ImplicitAction::Accept(m) => m,
        other => panic!("iter 21: expected Accept, got {other:?}"),
    };
    let m_prev_step = accepted / 1.2;
    let from_boosted = update_change_factor(
        solver.change_factor,
        m_prev_step,
        accepted,
        &rctrl,
    );
    let from_old = update_change_factor(
        rctrl.initial_change_factor,
        m_prev_step,
        accepted,
        &rctrl,
    );
    assert!(
        (from_boosted - from_old).abs() > 0.05,
        "boosted ({from_boosted}) must differ from start-of-step ({from_old})"
    );
    let bctrl = BinaryInlistControls {
        implicit_lambda: rctrl.implicit_lambda,
        change_factor_fraction: rctrl.change_factor_fraction,
        min_change_factor: rctrl.min_change_factor,
        max_change_factor: rctrl.max_change_factor,
        ..BinaryInlistControls::default()
    };
    assert_bits_eq(
        "boosted matches frozen binary_finish_step",
        from_boosted,
        ref_update_change_factor(false, boosted, m_prev_step, accepted, &bctrl),
    );
}

#[test]
fn mb_off_transition_resets_change_factor_to_max() {
    use spyres_next_binary::driver::{
        advance_detached_orbit_step, BinaryState, DetachedOrbitInputs,
        DetachedOrbitStep,
    };

    let m = [1.0 * MSUN, 0.8 * MSUN];
    let r = [0.9 * RSUN, 0.7 * RSUN];
    let mut prev = BinaryState::from_period(m, r, 0.5 * 86_400.0, 0.0)
        .expect("BinaryState");
    prev.using_jdot_mb = [true, true];
    prev.change_factor = 1.08;

    let ctrl_donor_only = BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: true,
        include_accretor_mb: false,
        ..BinaryControls::default()
    };
    let inputs_acc_off = DetachedOrbitInputs {
        m_new: m,
        r_new: r,
        // Star 1 stays convective-envelope + radiative-core (MB on);
        // star 2 has no convective envelope (MB off).
        qconv_core: [0.0, 0.0],
        qconv_env: [0.2, 0.0],
        env_mass_msun: [1.0, 0.8],
        dt: 1.0e4 * SECYER,
    };
    let adv_no_reset = match advance_detached_orbit_step(
        &prev,
        &inputs_acc_off,
        &ctrl_donor_only,
    )
    .expect("step acc off without include_accretor_mb")
    {
        DetachedOrbitStep::Advanced(a) => a,
        other @ DetachedOrbitStep::NegativeJ { .. } => {
            panic!("unexpected step result: {other:?}")
        }
    };
    assert!(adv_no_reset.next.using_jdot_mb[0]);
    assert!(!adv_no_reset.next.using_jdot_mb[1]);
    assert_bits_eq(
        "accretor MB off ignored when include_accretor_mb=false",
        adv_no_reset.next.change_factor,
        1.08,
    );

    let ctrl_with_acc = BinaryControls {
        include_accretor_mb: true,
        ..ctrl_donor_only.clone()
    };
    let adv_acc_reset = match advance_detached_orbit_step(
        &prev,
        &inputs_acc_off,
        &ctrl_with_acc,
    )
    .expect("step acc off with include_accretor_mb")
    {
        DetachedOrbitStep::Advanced(a) => a,
        other @ DetachedOrbitStep::NegativeJ { .. } => {
            panic!("unexpected step result: {other:?}")
        }
    };
    assert!(adv_acc_reset.next.using_jdot_mb[0]);
    assert!(!adv_acc_reset.next.using_jdot_mb[1]);
    assert_bits_eq(
        "accretor MB off resets change_factor to max_change_factor",
        adv_acc_reset.next.change_factor,
        ctrl_with_acc.rlof.max_change_factor,
    );

    let inputs_donor_off = DetachedOrbitInputs {
        qconv_env: [0.0, 0.2],
        ..inputs_acc_off
    };
    let adv_donor_reset = match advance_detached_orbit_step(
        &prev,
        &inputs_donor_off,
        &ctrl_donor_only,
    )
    .expect("step donor off")
    {
        DetachedOrbitStep::Advanced(a) => a,
        other @ DetachedOrbitStep::NegativeJ { .. } => {
            panic!("unexpected step result: {other:?}")
        }
    };
    assert!(!adv_donor_reset.next.using_jdot_mb[0]);
    assert_bits_eq(
        "donor MB off resets change_factor to max_change_factor",
        adv_donor_reset.next.change_factor,
        ctrl_donor_only.rlof.max_change_factor,
    );
}

fn engine_state_bits(e: &StarEngine) -> Vec<u64> {
    let s = e.state();
    let mut out = Vec::new();
    for v in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        out.extend(v.iter().map(|x| x.to_bits()));
    }
    for sp in 0..s.x.n_species() {
        out.extend(s.x.species(sp).iter().map(|x| x.to_bits()));
    }
    out.push(s.age.to_bits());
    out.push(s.dt.to_bits());
    out.push(s.model_number);
    for f in &s.fields {
        out.extend(f.values.iter().map(|x| x.to_bits()));
    }
    out
}

#[test]
fn snapshot_and_restore_repeats_rlof_step_bit_for_bit() {
    use spyres_next_engine::engine::{Prepared, TryResult, TryVerdict};
    use spyres_next_engine::mesh::MassRate;

    let dt_yr = 1.0e5;
    let dt_s = dt_yr * SECYER;
    let (mut eng, _, _) = make_rlof_star(1.5, dt_yr);
    let snap = eng.snapshot();

    let run_with_mdot = |e: &mut StarEngine,
                         mdot_msun_yr: f64|
     -> (Vec<u64>, Vec<u64>) {
        let mut plan = match e.prepare_step_at_most(dt_s).expect("prepare") {
            Prepared::Ready(p) => p,
            Prepared::Terminated { reason } => {
                panic!("unexpected termination: {reason}")
            }
        };
        let mdot_g_s = mdot_msun_yr * MSUN / SECYER;
        let xa = removed_surface_x(e.state(), (-mdot_g_s) * dt_s);
        e.set_mass_rate(Some(MassRate {
            mdot: mdot_g_s,
            accreted_x: xa,
            accreted_j: 0.0,
        }))
        .expect("set_mass_rate");
        let verdict = match e.try_step(&mut plan).expect("try_step") {
            TryResult::Finished(terms) => {
                e.assess_try(&mut plan, &terms).expect("assess_try")
            }
            TryResult::Retry { dt, cause } => {
                panic!("unexpected retry at dt={dt:e}: {cause:?}")
            }
        };
        let TryVerdict::Accept(acc) = verdict else {
            panic!("expected Accept on trial mdot={mdot_msun_yr:e}");
        };
        e.commit(plan, acc).expect("commit");
        let ln_p_bits = e
            .derived()
            .eos
            .ln_p
            .val
            .iter()
            .map(|x| x.to_bits())
            .collect();
        (engine_state_bits(e), ln_p_bits)
    };

    // Pass 1: trial mdot_a
    let (state_a1, lnp_a1) = run_with_mdot(&mut eng, -1.0e-9);
    // Restore and run with a different trial mdot_b (must differ!)
    eng.restore(&snap).expect("restore before mdot_b");
    let (state_b, _lnp_b) = run_with_mdot(&mut eng, -5.0e-8);
    assert_ne!(
        state_a1, state_b,
        "distinct trial mdot values must produce distinct stellar states"
    );
    // Restore and repeat mdot_a (must match pass 1 bit for bit!)
    eng.restore(&snap).expect("restore before repeat mdot_a");
    let (state_a2, lnp_a2) = run_with_mdot(&mut eng, -1.0e-9);
    assert_eq!(
        state_a1, state_a2,
        "restored star must repeat mdot step bit for bit (state)"
    );
    assert_eq!(
        lnp_a1, lnp_a2,
        "restored star must repeat mdot step bit for bit (derived ln_p)"
    );
}

#[test]
fn point_mass_driver_evolves_with_snapshot_redo_and_edd_cap() {
    use spyres_next_binary::driver::PointMassDriver;

    let dt_yr = 1.0e6;
    let (s1, sp1, _) = make_rlof_star(1.5, dt_yr);
    let m1_0 = star_mass(&s1);
    let m2_0 = 10.0 * MSUN;

    // Probe post-step radius to start near grazing Roche-lobe overflow.
    let (mut probe1, _, _) = make_rlof_star(1.5, dt_yr);
    probe1.step().expect("probe1 step");
    let r1_post = exp(probe1.state().ln_r[0]);
    let q_rl1 = eval_rlobe(m1_0, m2_0, 1.0).expect("rlobe/a");
    let a_init = (r1_post / q_rl1) * 0.9999;

    let mut ctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: true,
        mass_transfer_alpha: 0.2,
        mass_transfer_beta: 0.1,
        mass_transfer_delta: 0.0,
        mass_transfer_gamma: 0.0,
        limit_retention_by_mdot_edd: true,
        // Force a tiny explicit Eddington cap to exercise excess loss routing.
        use_this_for_mdot_edd_msun_yr: 1.0e-12,
        max_dt_s: dt_yr * SECYER,
        ..BinaryControls::default()
    };
    ctrl.rlof = RlofControls {
        implicit_scheme_tolerance: 1.0e-2,
        max_tries_to_achieve: 25,
        starting_mdot_msun_yr: 1.0e-12,
        min_mdot_for_implicit_msun_yr: 1.0e-20,
        ..RlofControls::default()
    };

    let mut drv = PointMassDriver::new(
        s1,
        s_conv(),
        sp1,
        m2_0,
        None,
        Some(a_init),
        0.0,
        ctrl,
    )
    .expect("PointMassDriver");
    let rec = match drv.step().expect("point-mass RLOF step") {
        BinaryOutcome::Accepted(r) => r,
        BinaryOutcome::Terminated { reason, .. } => {
            panic!("unexpected termination: {reason}")
        }
    };
    assert!(rec.mtransfer_rate < 0.0);
    assert!(rec.redos >= 1, "expected snapshot/restore redo iterations");
    assert!(
        drv.state.jdot_ml < 0.0,
        "expected non-conservative jdot_ml < 0"
    );
    assert!(drv.state.m[0] < m1_0, "donor must lose mass");
    assert!(drv.state.m[1] >= m2_0, "point mass cannot lose mass");
    let max_acc = 1.0e-12 * MSUN / SECYER * rec.dt;
    // `m2_0 = 10 * MSUN` has 1 ULP ~ 2.2e-14 Msun (~2.2e-8 * max_acc), so add
    // absolute float64 addition rounding slack relative to `m2_0`.
    assert!(
        (drv.state.m[1] - m2_0) <= max_acc + 4.0 * m2_0 * f64::EPSILON,
        "accretor gain must respect Eddington cap"
    );
}

#[test]
fn point_mass_driver_explicit_mdot_runs_with_zero_redos() {
    use spyres_next_binary::driver::PointMassDriver;

    let dt_yr = 1.0e5;
    let (s1, sp1, _) = make_rlof_star(1.5, dt_yr);
    let m1_0 = star_mass(&s1);
    let m2_0 = 10.0 * MSUN;
    let q_rl1 = eval_rlobe(m1_0, m2_0, 1.0).expect("rlobe/a");
    let r1_0 = exp(s1.state().ln_r[0]);
    let a_init = (r1_0 / q_rl1) * 1.01;

    let mut ctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: true,
        max_dt_s: dt_yr * SECYER,
        ..BinaryControls::default()
    };
    ctrl.rlof = RlofControls {
        max_tries_to_achieve: 0,
        ..RlofControls::default()
    };

    let mut drv = PointMassDriver::new(
        s1,
        s_conv(),
        sp1,
        m2_0,
        None,
        Some(a_init),
        0.0,
        ctrl,
    )
    .expect("PointMassDriver explicit");
    let rec = match drv.step().expect("explicit step") {
        BinaryOutcome::Accepted(r) => r,
        BinaryOutcome::Terminated { reason, .. } => {
            panic!("unexpected termination: {reason}")
        }
    };
    assert_eq!(rec.redos, 0, "max_tries_to_achieve == 0 must do zero redos");
    assert!(rec.mtransfer_rate.is_finite() && rec.mtransfer_rate <= 0.0);
}

#[test]
fn explicit_mdot_smoothing_and_cap_match_mesa_defaults() {
    use spyres_next_binary::rlof::{
        explicit_mdot_positive_clamps, smooth_and_cap_explicit_mdot,
    };

    let ctrl = RlofControls::default();
    assert_bits_eq("default cur_mdot_frac", ctrl.cur_mdot_frac, 0.5);
    assert_bits_eq(
        "default max_explicit_abs_mdot_msun_yr",
        ctrl.max_explicit_abs_mdot_msun_yr,
        1.0e-7,
    );

    let unit = MSUN / SECYER;
    // Smoothing: 0.5 * (-2e-8) + 0.5 * (-6e-8) = -4e-8 Msun/yr.
    let smoothed =
        smooth_and_cap_explicit_mdot(-2.0e-8 * unit, -6.0e-8 * unit, &ctrl)
            .expect("finite explicit_mdot");
    assert!((smoothed / unit - (-4.0e-8)).abs() <= 1.0e-22);

    // Cap: 0.5 * (-8e-8) + 0.5 * (-9e-7) = -4.9e-7 -> capped at -1e-7 Msun/yr.
    let capped =
        smooth_and_cap_explicit_mdot(-8.0e-8 * unit, -9.0e-7 * unit, &ctrl)
            .expect("finite explicit_mdot");
    assert_bits_eq("explicit cap", capped, -1.0e-7 * unit);

    // Positive finite raw rate clamps to 0.0 and increments the counter.
    let before = explicit_mdot_positive_clamps();
    let pos =
        smooth_and_cap_explicit_mdot(-2.0e-8 * unit, 5.0e-8 * unit, &ctrl)
            .expect("positive finite explicit_mdot clamps to 0");
    assert!((pos / unit - (-1.0e-8)).abs() <= 1.0e-22);
    assert_eq!(explicit_mdot_positive_clamps(), before + 1);

    // Non-finite raw or previous rates return Err (never silently 0.0).
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            smooth_and_cap_explicit_mdot(-2.0e-8 * unit, bad, &ctrl).is_err(),
            "non-finite raw_mdot {bad} must return Err"
        );
        assert!(
            smooth_and_cap_explicit_mdot(bad, -2.0e-8 * unit, &ctrl).is_err(),
            "non-finite prev_mdot {bad} must return Err"
        );
    }
}

#[test]
fn point_mass_redo_with_smooth_remesh_restores_pre_remesh_face_caches() {
    use spyres_next_binary::driver::PointMassDriver;

    let dt_yr = 1.0e6;
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.external_mass_change = true;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.energy_form = EnergyForm::TotalEnergy;
    cfg.eps_mdot_factor = 1.0;
    cfg.remesh = true;
    cfg.mesh_smooth_planner = true;
    cfg.mesh_smooth_delta_scale = 0.72;
    cfg.mesh_smooth_target_ratio_cap = Some(1.25);
    cfg.mixed_faces = Some(spyres_next_star::remesh::MixedFaces::default());
    cfg.schedule = vec![dt_yr * SECYER; 4];

    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * SECYER;
    let build_eng = |st| {
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let gen = Arc::clone(&comps.mesh.generation);
        let pwf = Arc::clone(&comps.mesh.plans_without_face_maps);
        let sp = Species::of_net_name(&cfg.net_name).expect("species table");
        let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
        let mut eng = Engine::new(
            comps,
            NoExtras,
            st,
            cfg.engine_settings(nucls).expect("settings"),
        )
        .expect("engine");
        eng.set_composition_sensitivity(
            cfg.composition_sensitivity()
                .expect("composition sensitivity"),
        )
        .expect("composition sensitivity");
        (eng, sp, gen, pwf)
    };
    let (mut s1, sp1, s1_gen, s1_pwf) = build_eng(start.clone());
    // Step 1 populates `mixed_faces` and leaves a mesh that `smooth_planner`
    // wants to refine on step 2.
    s1.step().expect("seed step to populate mixed_faces");
    let snap_before = s1.snapshot();
    let mesh_counters_of =
        |snap: &spyres_next_engine::engine::EngineSnapshot| {
            snap.components
                .iter()
                .find(|(name, _)| *name == "star-remesh")
                .map(|(_, data)| data[..7].to_vec())
                .expect("star-remesh snapshot")
        };

    // Probe a single `prepare_step_at_most` to record first-try post-remesh
    // layers (`dm`, `ln_r`, `nz`) and mesh counters.
    let (mut probe, _, probe_gen, probe_pwf) = build_eng(start);
    probe.step().expect("probe seed step");
    probe.restore(&snap_before).expect("probe restore");
    let _ = probe
        .prepare_step_at_most(dt_yr * SECYER)
        .expect("probe prepare");
    let nz_try1 = probe.state().n_zones();
    let dm_try1 = probe.state().dm.clone();
    let r_try1 = probe.state().ln_r.clone();
    let gen_try1 = probe_gen.load(std::sync::atomic::Ordering::Relaxed);
    let pwf_try1 = probe_pwf.load(std::sync::atomic::Ordering::Relaxed);
    let counters_before = mesh_counters_of(&snap_before);

    let m1_0 = star_mass(&s1);
    let m2_0 = 10.0 * MSUN;
    let q_rl1 = eval_rlobe(m1_0, m2_0, 1.0).expect("rlobe/a");
    let r1_post = exp(probe.state().ln_r[0]);
    // Set `a_init` slightly wider than pre-step contact so the post-step
    // radius (~+10% in this 1 Myr toy step) produces a moderate overflow
    // that the 25-try implicit RLOF bracket resolves with at most 1 halving.
    let a_init = (r1_post / q_rl1) * 1.095;

    let mut ctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: true,
        mass_transfer_alpha: 0.2,
        mass_transfer_beta: 0.1,
        max_dt_s: dt_yr * SECYER,
        ..BinaryControls::default()
    };
    ctrl.rlof = RlofControls {
        implicit_scheme_tolerance: 1.0e-2,
        max_tries_to_achieve: 25,
        starting_mdot_msun_yr: 1.0e-12,
        min_mdot_for_implicit_msun_yr: 1.0e-20,
        ..RlofControls::default()
    };

    let mut drv = PointMassDriver::new(
        s1,
        s_conv(),
        sp1,
        m2_0,
        None,
        Some(a_init),
        0.0,
        ctrl,
    )
    .expect("PointMassDriver smooth redo");
    // Taking `snap_before` above `prepare_step_at_most` ensures `Redo` does
    // not hit `mixed_faces has N entries for M zones (expected M + 1)` and
    // restores all mesh counters instead of double-incrementing on redos.
    let rec = match drv.step().expect("smooth RLOF step must not mismatch") {
        BinaryOutcome::Accepted(r) => r,
        BinaryOutcome::Terminated { reason, .. } => {
            panic!("unexpected termination: {reason}")
        }
    };
    eprintln!(
        "smooth_redo: redos={} retries={} dt_s={:.3e}",
        rec.redos, rec.retries, rec.dt
    );
    assert!(rec.redos >= 1, "expected at least one RLOF redo");
    assert!(
        rec.retries <= 1,
        "expected at most 1 halving, got {}",
        rec.retries
    );
    assert_eq!(drv.star1.state().n_zones(), nz_try1);
    assert_eq!(
        s1_gen.load(std::sync::atomic::Ordering::Relaxed),
        gen_try1,
        "generation counter must not double-increment across RLOF redos"
    );
    assert_eq!(
        s1_pwf.load(std::sync::atomic::Ordering::Relaxed),
        pwf_try1,
        "plans_without_face_maps must match single first-try prepare"
    );
    // Re-restore `snap_before` and re-run `prepare_step_at_most`: layers and
    // all 7 mesh counters must match the first try element by element.
    drv.star1
        .restore(&snap_before)
        .expect("restore snap_before after redos");
    assert_eq!(
        mesh_counters_of(&drv.star1.snapshot()),
        counters_before,
        "all 7 StarMesh counters must restore to pre-prepare values"
    );
    let _ = drv
        .star1
        .prepare_step_at_most(dt_yr * SECYER)
        .expect("prepare after restore");
    assert_eq!(drv.star1.state().n_zones(), nz_try1);
    assert_eq!(drv.star1.state().dm, dm_try1);
    assert_eq!(drv.star1.state().ln_r, r_try1);
}

#[test]
fn point_mass_driver_records_step_mtransfer_rate_separately_from_accepted_next_rate(
) {
    use spyres_next_binary::driver::PointMassDriver;

    let dt_yr = 1.0e5;
    let (s1, sp1, _) = make_rlof_star(1.5, dt_yr);
    let m1_0 = star_mass(&s1);
    let m2_0 = 10.0 * MSUN;
    let q_rl1 = eval_rlobe(m1_0, m2_0, 1.0).expect("rlobe/a");
    let r1_0 = exp(s1.state().ln_r[0]);
    // Wide detached orbit so explicit Ritter rate is below min_imp and
    // `ImplicitAction::Accept(accepted_mdot)` overwrites `mtransfer_rate`
    // on the first try while `step_mtransfer_rate` keeps `mdot_try`.
    let a_init = (r1_0 / q_rl1) * 3.0;
    let ctrl = BinaryControls {
        do_rlof: true,
        do_jdot_gr: false,
        do_jdot_mb: false,
        do_jdot_ml: false,
        max_dt_s: dt_yr * SECYER,
        ..BinaryControls::default()
    };
    let mut drv = PointMassDriver::new(
        s1,
        s_conv(),
        sp1,
        m2_0,
        None,
        Some(a_init),
        0.0,
        ctrl,
    )
    .expect("PointMassDriver");
    let mdot_try = -9.8e8_f64;
    drv.state.mtransfer_rate = mdot_try;
    let rec = match drv.step().expect("detached RLOF step") {
        BinaryOutcome::Accepted(r) => r,
        BinaryOutcome::Terminated { reason, .. } => {
            panic!("unexpected termination: {reason}")
        }
    };
    assert_eq!(rec.redos, 0);
    assert_eq!(rec.step_mtransfer_rate.to_bits(), mdot_try.to_bits());
    assert_ne!(
        rec.mtransfer_rate.to_bits(),
        mdot_try.to_bits(),
        "ImplicitAction::Accept must overwrite next-step mtransfer_rate"
    );
    assert_eq!(
        drv.state.mtransfer_rate.to_bits(),
        rec.mtransfer_rate.to_bits()
    );
}
