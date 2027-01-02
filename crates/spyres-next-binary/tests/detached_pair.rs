// SPDX-License-Identifier: GPL-3.0-or-later
//! Detached two-star lockstep driver tests (`#2205`, P13 Step 2):
//! - Test 2a: always-on toy `1.5 + 1.3 Msun` ZAMS `StarRecipe` pair (10 steps),
//!   lockstep (`age`, `dt`, `model_number` at 0 ULP), identical to single-star
//!   runs (0 ULP), orbit conservation, GR-only, and magnetic braking vs the
//!   frozen `spyres-binary` kernel (0 ULP).
//! - Test 2c: orbit-isolation check feeding known `(m, r, qconv_core,
//!   qconv_env, dt)` into `advance_detached_orbit_step` (always-on embedded
//!   multi-step reference check + capture-backed when `SPYRES_BINARY_CAPTURE`
//!   is set).
//! - Test 2b: capture-gated end-to-end validation against a captured binary
//!   run (`SPYRES_BINARY_CAPTURE`, honoring `SPYRES_REQUIRE_ZERO_SKIPS`).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use spyres_binary::physics::jdot_tides as ref_jdot;
use spyres_binary::physics::orbit as ref_orbit;
use spyres_const::{CLIGHT, MSUN, RSUN, SECYER, STANDARD_CGRAV};
use spyres_math::{exp10, pow, pow3, pow4, pow5};
use spyres_next_binary::driver::{
    advance_detached_orbit_step, BinaryControls, BinaryDriver,
    BinaryDriverError, BinaryOutcome, BinaryState, DetachedOrbitInputs,
    DetachedOrbitStep, PointMassDriver,
};
use spyres_next_binary::jdot::{
    check_jdot_mb_conditions, eval_jdot_mb, MagneticBrakingLimits,
    MagneticBrakingParams,
};
use spyres_next_binary::rlof::MdotScheme;
use spyres_next_binary::timestep::BinaryTimestepReason;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::binary_diag::conv_core_and_env_q;
use spyres_next_star::mixinfo::MixTable;
use spyres_next_star::mlt::MixClass;
use spyres_next_star::report::{Report, ReportControls};
use spyres_next_star::run::{load_speeds_star, load_start_star_for, Micro};
use spyres_next_star::species::Species;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

const DAY_S: f64 = 86_400.0;

fn state_bits(s: &State) -> Vec<u64> {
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

fn assert_rel(label: &str, got: f64, expected: f64, tol: f64) {
    let denom = expected.abs().max(1.0e-300);
    let rel = (got - expected).abs() / denom;
    assert!(
        rel <= tol,
        "{label}: got={got:.17e}, expected={expected:.17e}, rel={rel:.3e} > {tol:.3e}"
    );
}

fn make_toy_star(
    mass_msun: f64,
    dt_yr: f64,
    schedule_s: Option<Vec<f64>>,
) -> (StarEngine, StarConfig, Species) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    if let Some(sched) = schedule_s {
        cfg.schedule = sched;
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(mass_msun).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * SECYER;
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let sp_table = Species::of_net_name(&cfg.net_name).expect("species table");
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, cfg, sp_table)
}

#[test]
fn binary_diag_conv_q_match_definitions() {
    let (e, cfg, _sp) = make_toy_star(1.5, 1.0e5, None);
    let s = e.state();
    let nz = s.n_zones();

    // Synthetic MixTable: radiative surface cell above qlim, then 2 convective cells;
    // convective centre cell plus 1 more convective cell.
    let mut table = MixTable {
        class: vec![MixClass::None; nz],
        ..MixTable::default()
    };
    table.class[1] = MixClass::Convective;
    table.class[2] = MixClass::Convective;
    table.class[nz - 1] = MixClass::Convective;
    table.class[nz - 2] = MixClass::Convective;
    let total: f64 = s.dm.iter().sum();
    let mut cum = total;
    table.dq = s.dm.iter().map(|dm| dm / total).collect();
    table.q =
        s.dm.iter()
            .map(|dm| {
                let q = cum / total;
                cum -= dm;
                q
            })
            .collect();
    let limits = MagneticBrakingLimits::default();
    // With q[nz - 1] > qlim_for_check_rad_core (1e-3), MESA exits immediately.
    let (core_coarse, env_coarse) = conv_core_and_env_q(
        s,
        e.derived(),
        cfg.conv,
        Some(&table),
        limits.qlim_for_check_rad_core,
        limits.qlim_for_check_conv_env,
    );
    assert_eq!(core_coarse, 0.0);
    assert_rel("qconv_env", env_coarse, table.dq[1] + table.dq[2], 1.0e-15);

    // With q[nz - 1] <= qlim_for_check_rad_core, the core convective walk counts
    // both inner convective cells.
    table.q[nz - 1] = 5.0e-4;
    let (qc, qe) = conv_core_and_env_q(
        s,
        e.derived(),
        cfg.conv,
        Some(&table),
        limits.qlim_for_check_rad_core,
        limits.qlim_for_check_conv_env,
    );
    assert_rel(
        "qconv_core",
        qc,
        table.dq[nz - 1] + table.dq[nz - 2],
        1.0e-15,
    );
    assert_rel("qconv_env", qe, table.dq[1] + table.dq[2], 1.0e-15);

    // Activation limits check.
    assert!(check_jdot_mb_conditions(0.0, 0.05, &limits));
    assert!(!check_jdot_mb_conditions(0.0, 1.0e-8, &limits));
    assert!(!check_jdot_mb_conditions(0.0, 0.995, &limits));
    assert!(!check_jdot_mb_conditions(0.05, 0.05, &limits));
}

fn expected_post_ms_he_core_msun(
    state: &State,
    sp: &Species,
    k_bdy: usize,
) -> f64 {
    let nz = state.n_zones();
    let xmstar: f64 = state.dm.iter().sum();
    let mut cum = xmstar;
    let mut q = Vec::with_capacity(nz);
    let mut dq = Vec::with_capacity(nz);
    for &dm in &state.dm {
        q.push(cum / xmstar);
        dq.push(dm / xmstar);
        cum -= dm;
    }
    let qm1 = q[k_bdy - 1] - 0.5 * dq[k_bdy - 1];
    let q00 = q[k_bdy] - 0.5 * dq[k_bdy];
    // At k_bdy - 1, h1 (0.60) dominates he4 (xy - 0.60).
    // At k_bdy, he4 (xy - 0.02) dominates h1 (0.02).
    let dm1 = state.x.get(sp.he4, k_bdy - 1) - state.x.get(sp.h1, k_bdy - 1);
    let d00 = state.x.get(sp.he4, k_bdy) - state.x.get(sp.h1, k_bdy);
    assert!(dm1 < 0.0 && d00 > 0.0 && (d00.abs() - dm1.abs()).abs() > 0.1);
    let core_q = (qm1 * d00 - q00 * dm1) / (d00 - dm1);
    assert!(core_q > q[nz - 1] && core_q < q[1]);

    let m_center = state.inner.m;
    let expected_he_msun = (m_center + xmstar * core_q) / MSUN;
    let face_he_msun = (m_center + xmstar * q[k_bdy]) / MSUN;
    let mid_he_msun = (m_center + xmstar * 0.5 * (qm1 + q00)) / MSUN;
    assert!(
        (expected_he_msun - face_he_msun).abs() / expected_he_msun > 1.0e-4,
        "interpolated mass must differ from outer-face mass"
    );
    assert!(
        (expected_he_msun - mid_he_msun).abs() / expected_he_msun > 1.0e-4,
        "asymmetric crossing must differ from midpoint average"
    );
    expected_he_msun
}

fn fm_detached_controls() -> BinaryControls {
    let mut ctrl = BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: false,
        ..BinaryControls::default()
    };
    ctrl.timestep.fj = -1.0;
    ctrl.timestep.fa = -1.0;
    ctrl.timestep.fr = -1.0;
    ctrl.timestep.fe = -1.0;
    ctrl.timestep.fdm = -1.0;
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    ctrl.timestep.fdm_hard = -1.0;
    ctrl.timestep.fm = 0.05;
    ctrl.timestep.fm_hard = -1.0;
    ctrl.timestep.fm_limit = 1.0e-3;
    ctrl.timestep.dt_softening_factor = 0.0;
    ctrl
}

fn assert_fm_reacts_to_post_ms_envelope(
    base_state: &BinaryState,
    ctrl: &BinaryControls,
    m1_msun: f64,
) {
    let dt_yr = 1.0e5;
    let delta_env = 0.01;
    let mut prev_post_ms = base_state.clone();
    prev_post_ms.model_number = 1;
    prev_post_ms.max_timestep_sec = 1.0e12;
    let env_post_ms_new = prev_post_ms.env_mass_msun[0] - delta_env;
    let inp_post_ms = DetachedOrbitInputs {
        m_new: prev_post_ms.m,
        r_new: prev_post_ms.r,
        qconv_core: [0.0, 0.0],
        qconv_env: [0.0, 0.0],
        env_mass_msun: [env_post_ms_new, prev_post_ms.env_mass_msun[1]],
        dt: dt_yr * SECYER,
    };
    let DetachedOrbitStep::Advanced(adv_post_ms) =
        advance_detached_orbit_step(&prev_post_ms, &inp_post_ms, ctrl)
            .expect("post-MS orbit step")
    else {
        panic!("unexpected negative J");
    };
    assert_eq!(adv_post_ms.reason, BinaryTimestepReason::EnvelopeMass);
    let expected_dt_post_ms = dt_yr
        / ((delta_env / env_post_ms_new)
            / (ctrl.timestep.fm * ctrl.timestep.time_delta_coeff)
            + 1.0e-99)
        * SECYER;
    assert_rel(
        "fm next_max_timestep_s (post-MS)",
        adv_post_ms.next_max_timestep_s,
        expected_dt_post_ms,
        1.0e-14,
    );

    let mut prev_total = prev_post_ms;
    prev_total.env_mass_msun[0] = m1_msun;
    let inp_total = DetachedOrbitInputs {
        env_mass_msun: [m1_msun - delta_env, prev_total.env_mass_msun[1]],
        ..inp_post_ms
    };
    let DetachedOrbitStep::Advanced(adv_total) =
        advance_detached_orbit_step(&prev_total, &inp_total, ctrl)
            .expect("total-mass orbit step")
    else {
        panic!("unexpected negative J");
    };
    assert!(
        adv_post_ms.next_max_timestep_s < adv_total.next_max_timestep_s,
        "post-MS envelope ({}) must give a tighter fm step than total mass ({})",
        adv_post_ms.next_max_timestep_s,
        adv_total.next_max_timestep_s
    );
}

#[test]
fn post_ms_helium_core_uses_report_interpolation_and_drives_fm() {
    let cfg1 = StarConfig::new("basic.net", 0.02, 1.89);
    let micro1 = Micro::new(&cfg1).expect("microphysics");
    let toy1 = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start1 = zams_model::<Exact>(&toy1).expect("toy model").state;
    start1.dt = 5.0e5 * SECYER;
    let sp1 = Species::of_net_name(&cfg1.net_name).expect("species table");
    let nz = start1.n_zones();
    // Pick the interior cell with the largest dq so the cell-center linear
    // interpolation differs clearly from both the outer face and midpoint.
    let k_bdy = (2..nz - 1)
        .max_by(|&a, &b| start1.dm[a].total_cmp(&start1.dm[b]))
        .expect("interior boundary cell");
    assert!((2..nz - 1).contains(&k_bdy));

    // Preserve cell normalization (keep metals unchanged; redistribute h1 + he4).
    for k in 0..nz {
        let xy = start1.x.get(sp1.h1, k) + start1.x.get(sp1.he4, k);
        let h1 = match (k + 1).cmp(&k_bdy) {
            std::cmp::Ordering::Less => 0.70,
            std::cmp::Ordering::Equal => 0.60,
            std::cmp::Ordering::Greater => 0.02,
        };
        start1.x.set(sp1.h1, k, h1);
        start1.x.set(sp1.he4, k, xy - h1);
    }

    // (a) Report::he_core_mass matches exact hand-computed linear interpolation.
    let expected_he_msun = expected_post_ms_he_core_msun(&start1, &sp1, k_bdy);
    let got_he_msun =
        Report::new(&start1, &sp1, &[], ReportControls::default())
            .he_core_mass()
            .expect("he core mass");
    assert_rel(
        "report he_core_mass",
        got_he_msun,
        expected_he_msun,
        1.0e-14,
    );

    // (b) BinaryDriver populates state.env_mass_msun = star_mass - he_core_mass.
    let comps1 = cfg1.components(
        micro1.eos.clone(),
        micro1.kap.clone(),
        Arc::clone(&micro1.net),
    );
    let nucls1 = nuclides(&species_of_net(&cfg1.net_name).expect("nuclides"));
    let e1 = Engine::new(
        comps1,
        NoExtras,
        start1,
        cfg1.engine_settings(nucls1).expect("settings"),
    )
    .expect("engine 1");
    let (e2, cfg2, sp2) = make_toy_star(1.3, 5.0e5, None);
    let ctrl = fm_detached_controls();
    let drv = BinaryDriver::new(
        e1,
        e2,
        [cfg1.conv, cfg2.conv],
        [sp1, sp2],
        10.0 * DAY_S,
        0.0,
        ctrl.clone(),
    )
    .expect("driver");
    let m1_msun = drv.state.m[0] / MSUN;
    let m2_msun = drv.state.m[1] / MSUN;
    assert!(drv.state.env_mass_msun[0] < m1_msun);
    assert_rel(
        "driver post-MS env_mass_msun[0]",
        drv.state.env_mass_msun[0],
        m1_msun - expected_he_msun,
        1.0e-14,
    );
    assert_eq!(drv.state.env_mass_msun[1], m2_msun);

    // (c) advance_detached_orbit_step feeds env_mass_msun into BinaryStepState::env_donor,
    // so fm reacts to post-MS envelope mass rather than total stellar mass.
    assert_fm_reacts_to_post_ms_envelope(&drv.state, &ctrl, m1_msun);
}

#[test]
fn replace_star1_and_replace_star2_rebind_all_handles() {
    let (e1, cfg1, sp1) = make_toy_star(1.5, 5.0e5, None);
    let (e2, cfg2, sp2) = make_toy_star(1.2, 5.0e5, None);
    let ctrl = fm_detached_controls();
    let mut drv = BinaryDriver::new(
        e1,
        e2,
        [cfg1.conv, cfg2.conv],
        [sp1, sp2],
        10.0 * DAY_S,
        0.0,
        ctrl,
    )
    .expect("driver");
    assert_eq!(drv.species()[0].n(), 8);
    assert_eq!(drv.species()[1].n(), 8);

    let sp_co = Species::of_net_name("co_burn.net").expect("co_burn species");
    let (new_e1, mut new_cfg1, _) = make_toy_star(1.5, 5.0e5, None);
    new_cfg1.set_network("co_burn.net");
    let ts1 = spyres_next_star::rotation::TidalSlot::default();
    let jl1 = spyres_next_star::rotation::JLedger::default();
    let (new_e2, mut new_cfg2, _) = make_toy_star(1.2, 5.0e5, None);
    new_cfg2.set_network("co_burn.net");
    let ts2 = spyres_next_star::rotation::TidalSlot::default();
    let jl2 = spyres_next_star::rotation::JLedger::default();

    drv.replace_star1(
        new_e1,
        sp_co.clone(),
        Some(new_cfg1),
        Some(ts1),
        None,
        Some(jl1),
    );
    assert_eq!(drv.species()[0].n(), sp_co.n());
    assert_eq!(
        drv.wind_configs()[0].as_ref().map(|c| c.net_name.as_str()),
        Some("co_burn.net")
    );
    assert!(drv.tidal_slots()[0].is_some());
    assert!(drv.j_ledgers()[0].is_some());
    assert_eq!(drv.species()[1].n(), 8);

    drv.replace_star2(
        new_e2,
        sp_co.clone(),
        Some(new_cfg2),
        Some(ts2),
        None,
        Some(jl2),
    );
    assert_eq!(drv.species()[1].n(), sp_co.n());
    assert_eq!(
        drv.wind_configs()[1].as_ref().map(|c| c.net_name.as_str()),
        Some("co_burn.net")
    );
    assert!(drv.tidal_slots()[1].is_some());
    assert!(drv.j_ledgers()[1].is_some());
}

#[test]
fn test_2a_toy_pair_lockstep_and_identical_to_single_star_runs() {
    let dt_s = 5.0e5 * SECYER;
    let sched = vec![dt_s; 10];
    let (e1, c1, sp1) = make_toy_star(1.5, 5.0e5, Some(sched.clone()));
    let (e2, c2, sp2) = make_toy_star(1.3, 5.0e5, Some(sched.clone()));
    let (mut s1_ref, _, _) = make_toy_star(1.5, 5.0e5, Some(sched.clone()));
    let (mut s2_ref, _, _) = make_toy_star(1.3, 5.0e5, Some(sched));

    let mut ctrl = BinaryControls {
        do_jdot_gr: false,
        do_jdot_mb: false,
        ..BinaryControls::default()
    };
    ctrl.timestep.fj = -1.0;
    ctrl.timestep.fa = -1.0;
    ctrl.timestep.fr = -1.0;
    ctrl.timestep.fm = -1.0;
    ctrl.timestep.fe = -1.0;
    ctrl.timestep.fdm = -1.0;
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    ctrl.timestep.fdm_hard = -1.0;

    let mut drv = BinaryDriver::new(
        e1,
        e2,
        [c1.conv, c2.conv],
        [sp1, sp2],
        10.0 * DAY_S,
        0.0,
        ctrl,
    )
    .expect("driver");
    let j0 = drv.state.angular_momentum_j;

    for _ in 0..10 {
        let out = drv.step().expect("binary step");
        let BinaryOutcome::Accepted(rec) = out else {
            panic!("unexpected termination: {out:?}");
        };
        assert_eq!(rec.redos, 0);
        assert_eq!(
            drv.star1.state().age.to_bits(),
            drv.star2.state().age.to_bits()
        );
        assert_eq!(
            drv.star1.state().dt.to_bits(),
            drv.star2.state().dt.to_bits()
        );
        assert_eq!(
            drv.star1.state().model_number,
            drv.star2.state().model_number
        );
        assert_rel("j_orb conservation", rec.j_orb, j0, 1.0e-14);

        assert!(matches!(
            s1_ref.step().expect("s1 ref"),
            StepOutcome::Accepted { .. }
        ));
        assert!(matches!(
            s2_ref.step().expect("s2 ref"),
            StepOutcome::Accepted { .. }
        ));
        // Identical to single-star runs (0 ULP).
        assert_eq!(state_bits(drv.star1.state()), state_bits(s1_ref.state()));
        assert_eq!(state_bits(drv.star2.state()), state_bits(s2_ref.state()));
    }
}

#[test]
fn test_2a_asymmetric_caps_stay_in_lockstep_and_retry_rolls_back_both() {
    // Star 2 starts with a smaller dt than star 1; both stay locked at 0 ULP.
    let (e1, c1, sp1) = make_toy_star(1.5, 1.0e6, None);
    let (e2, c2, sp2) = make_toy_star(1.3, 5.0e5, None);
    let ctrl = BinaryControls {
        do_jdot_gr: true,
        do_jdot_mb: false,
        ..BinaryControls::default()
    };
    let mut drv = BinaryDriver::new(
        e1,
        e2,
        [c1.conv, c2.conv],
        [sp1, sp2],
        10.0 * DAY_S,
        0.0,
        ctrl,
    )
    .expect("driver");

    let out = drv.step().expect("step 1");
    let BinaryOutcome::Accepted(rec) = out else {
        panic!("unexpected termination: {out:?}");
    };
    assert_eq!(rec.dt.to_bits(), (5.0e5 * SECYER).to_bits());
    assert_eq!(
        drv.star1.state().age.to_bits(),
        drv.star2.state().age.to_bits()
    );
    assert_eq!(
        drv.star1.state().dt.to_bits(),
        drv.star2.state().dt.to_bits()
    );
    assert_eq!(
        drv.star1.state().model_number,
        drv.star2.state().model_number
    );

    // Trigger an external step cap smaller than current dt.
    let cap_s = 2.5e5 * SECYER;
    let out2 = drv.step_with_cap(Some(cap_s)).expect("step 2 capped");
    let BinaryOutcome::Accepted(rec2) = out2 else {
        panic!("unexpected termination: {out2:?}");
    };
    assert!(
        rec2.dt <= cap_s,
        "capped dt={} > cap={cap_s} (retries={}, reason={:?})",
        rec2.dt,
        rec2.retries,
        rec2.dt_reason
    );
    assert_eq!(
        rec2.dt.to_bits(),
        rec.next_dt.min(cap_s).to_bits(),
        "step 2 dt mismatch (retries={}, prev_next_dt={}, cap={cap_s})",
        rec2.retries,
        rec.next_dt
    );
    assert_eq!(
        drv.star1.state().age.to_bits(),
        drv.star2.state().age.to_bits()
    );
    assert_eq!(
        drv.star1.state().dt.to_bits(),
        drv.star2.state().dt.to_bits()
    );

    // Trigger a binary hard-limit retry rollback (tiny fj_hard forces rollback).
    let prev_model = drv.star1.state().model_number;
    drv.controls.do_jdot_mb = true;
    drv.controls.jdot_mb_limits.min_qconv_env = 0.0;
    drv.controls.jdot_mb_limits.max_qconv_core = 1.0;
    drv.controls.timestep.fj_hard = 1.0e-18;
    drv.controls.timestep.fj = 1.0e-18;
    drv.controls.max_tries = 2;
    let err = drv.step();
    assert!(err.is_err(), "expected TooManyTries on impossible fj_hard");
    // Neither star committed when the binary hard limit rejected.
    assert_eq!(drv.star1.state().model_number, prev_model);
    assert_eq!(drv.star2.state().model_number, prev_model);
}

#[test]
fn test_2a_gr_only_and_mb_kernel_match_frozen_bits_and_shrink_period() {
    // GR-only Peters (1964) check.
    let m = [1.0 * MSUN, 0.8 * MSUN];
    let r = [1.0 * RSUN, 0.75 * RSUN];
    let p0 = 2.0 * DAY_S;
    let mut st = BinaryState::from_period(m, r, p0, 0.0).expect("state");
    let a0 = st.separation;
    let dt = 1.0e5 * SECYER;
    let n_gr_steps = 10;
    let mut ctrl = BinaryControls {
        do_jdot_gr: true,
        do_jdot_mb: false,
        ..BinaryControls::default()
    };
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    let inp = DetachedOrbitInputs {
        m_new: m,
        r_new: r,
        qconv_core: [0.0, 0.0],
        qconv_env: [0.05, 0.05],
        env_mass_msun: [1.0, 0.8],
        dt,
    };
    let mut st_gr = st.clone();
    for _ in 0..n_gr_steps {
        let DetachedOrbitStep::Advanced(adv) =
            advance_detached_orbit_step(&st_gr, &inp, &ctrl).expect("gr step")
        else {
            panic!("unexpected negative J");
        };
        st_gr = adv.next;
    }
    let total_dt = f64::from(n_gr_steps) * dt;
    let beta =
        (64.0 / 5.0) * pow3(STANDARD_CGRAV) * m[0] * m[1] * (m[0] + m[1])
            / pow5(CLIGHT);
    let a_peters = pow(pow4(a0) - 4.0 * beta * total_dt, 0.25);
    assert_rel(
        "GR-only separation vs Peters",
        st_gr.separation,
        a_peters,
        1.0e-13,
    );

    // MB kernel exact 0-ULP match against frozen spyres-binary and shrinking P.
    let mb_params = MagneticBrakingParams {
        m_star: m[0],
        r_star: r[0],
        rl_star: st.rl[0],
        period: st.period,
        gamma_mb: ctrl.magnetic_braking_gamma,
        q_conv_env: 0.01,
        scale_for_low_qconv_env: ctrl.jdot_mb_scale_for_low_qconv_env,
        mass_frac_for_scale: ctrl.jdot_mb_mass_frac_for_scale,
    };
    let got_mb = eval_jdot_mb(&mb_params).expect("mb");
    let ref_mb = ref_jdot::eval_jdot_mb(
        mb_params.m_star,
        mb_params.r_star,
        mb_params.rl_star,
        mb_params.period,
        mb_params.gamma_mb,
        mb_params.q_conv_env,
        mb_params.scale_for_low_qconv_env,
    );
    assert_eq!(got_mb.to_bits(), ref_mb.to_bits());

    ctrl.do_jdot_mb = true;
    for _ in 0..10 {
        let p_prev = st.period;
        let DetachedOrbitStep::Advanced(a) =
            advance_detached_orbit_step(&st, &inp, &ctrl).expect("mb step")
        else {
            panic!("unexpected negative J");
        };
        assert!(a.next.period < p_prev, "period must shrink monotonically");
        st = a.next;
    }
}

#[test]
fn test_2c_embedded_orbit_isolation_matches_frozen_kernels() {
    let m0 = [1.0 * MSUN, 0.8 * MSUN];
    let r0 = [0.95 * RSUN, 0.72 * RSUN];
    let p0 = 3.0 * DAY_S;
    let mut st_next = BinaryState::from_period(m0, r0, p0, 0.0).expect("state");

    // Frozen reference state tracking.
    let mut m_ref = m0;
    let mut a_ref = st_next.separation;
    let mut j_ref = ref_orbit::eval_j_orb(m_ref[0], m_ref[1], a_ref, 0.0);
    let mut p_ref =
        ref_orbit::period_from_separation(m_ref[0], m_ref[1], a_ref);
    let mut roche_ref = [
        ref_orbit::eval_rlobe(m_ref[0], m_ref[1], a_ref),
        ref_orbit::eval_rlobe(m_ref[1], m_ref[0], a_ref),
    ];

    let mut ctrl = BinaryControls::default();
    ctrl.timestep.fj_hard = -1.0;
    ctrl.timestep.fa_hard = -1.0;
    ctrl.timestep.fdm_hard = -1.0;

    for step in 0..10 {
        let dt = (1.0e5 + 1.0e4 * f64::from(step)) * SECYER;
        let m_new = [m0[0], m0[1]];
        let r_new = [
            r0[0] * (1.0 + 1.0e-4 * f64::from(step + 1)),
            r0[1] * (1.0 + 5.0e-5 * f64::from(step + 1)),
        ];
        // Step 0..5: star 1 MB active; star 2 convective core too large (off).
        let qconv_core = [0.0, 0.05];
        let qconv_env = [0.015 + 0.002 * f64::from(step), 0.05];

        let inp = DetachedOrbitInputs {
            m_new,
            r_new,
            qconv_core,
            qconv_env,
            env_mass_msun: [1.0, 0.8],
            dt,
        };
        let DetachedOrbitStep::Advanced(adv) =
            advance_detached_orbit_step(&st_next, &inp, &ctrl).expect("step")
        else {
            panic!("unexpected negative J");
        };

        let jdot_gr = ref_jdot::eval_jdot_gr(m_new[0], m_new[1], a_ref, j_ref);
        let jdot_mb = ref_jdot::eval_jdot_mb(
            m_new[0],
            r_new[0],
            roche_ref[0],
            p_ref,
            ctrl.magnetic_braking_gamma,
            qconv_env[0],
            ctrl.jdot_mb_scale_for_low_qconv_env,
        );
        j_ref += (jdot_gr + jdot_mb) * dt;
        m_ref = m_new;
        a_ref =
            ref_orbit::separation_from_j_orb(m_ref[0], m_ref[1], j_ref, 0.0);
        p_ref = ref_orbit::period_from_separation(m_ref[0], m_ref[1], a_ref);
        roche_ref = [
            ref_orbit::eval_rlobe(m_ref[0], m_ref[1], a_ref),
            ref_orbit::eval_rlobe(m_ref[1], m_ref[0], a_ref),
        ];

        assert_eq!(adv.next.using_jdot_mb, [true, false]);
        assert_rel("j_orb", adv.next.angular_momentum_j, j_ref, 1.0e-12);
        assert_rel("separation", adv.next.separation, a_ref, 1.0e-12);
        assert_rel("period", adv.next.period, p_ref, 1.0e-12);
        st_next = adv.next;
    }
}

fn binary_capture_dir(what: &str) -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SPYRES_BINARY_CAPTURE") {
        return Some(PathBuf::from(dir));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "SPYRES_BINARY_CAPTURE unset: {what} cannot run; set it or set SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: SPYRES_BINARY_CAPTURE unset, {what} not run");
    None
}

fn parse_binary_history(path: &Path) -> Vec<HashMap<String, f64>> {
    let text = fs::read_to_string(path).expect("read binary_history.data");
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines.len() > 6, "binary_history.data too short");
    let cols: Vec<&str> = lines[5].split_whitespace().collect();
    lines[6..]
        .iter()
        .filter(|ln| !ln.trim().is_empty())
        .map(|ln| {
            let vals: Vec<f64> = ln
                .split_whitespace()
                .map(|v| v.parse::<f64>().expect("history float"))
                .collect();
            cols.iter()
                .zip(vals)
                .map(|(&c, v)| (c.to_owned(), v))
                .collect()
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn row_by_model(
    rows: &[HashMap<String, f64>],
    model: u64,
) -> &HashMap<String, f64> {
    rows.iter()
        .find(|r| r["model_number"].round() as u64 == model)
        .unwrap_or_else(|| {
            panic!("model {model} not found in binary_history.data")
        })
}

fn load_captured_star(
    dir: &Path,
    star: usize,
    model: u64,
    schedule: Vec<f64>,
) -> (StarEngine, StarConfig, Species) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.schedule = schedule;
    cfg.conv.option = spyres_next_star::mlt::MltOption::Tdc(
        spyres_next_star::tdc::TdcControls::mesa(cfg.conv.alpha),
    );
    let sp = Species::of_net_name(&cfg.net_name).expect("species");
    let mut state = load_start_star_for(dir, star, model, &sp)
        .expect("load_start_star_for");
    if let Ok(vc) = load_speeds_star(dir, star, model) {
        spyres_next_star::conv_speed::store(&mut state, vc);
    }
    if let Some(first_dt) = cfg.schedule.first().copied() {
        state.dt = first_dt;
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        state,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, cfg, sp)
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_2b_capture_active_mb_zams_and_free_step() {
    let Some(dir) =
        binary_capture_dir("test_2b_capture_active_mb_zams_and_free_step")
    else {
        return;
    };
    let hist =
        parse_binary_history(&dir.join("trace").join("binary_history.data"));

    // --- Active-MB window: models 20 -> 30 (frozen dt schedule) ---
    let sched_mb: Vec<f64> = (21..=30)
        .map(|m| {
            let prev = row_by_model(&hist, m - 1)["age"];
            let cur = row_by_model(&hist, m)["age"];
            (cur - prev) * SECYER
        })
        .collect();
    let r20 = row_by_model(&hist, 20);
    let r30 = row_by_model(&hist, 30);
    let (e1, c1, sp1) = load_captured_star(&dir, 1, 21, sched_mb.clone());
    let (e2, c2, sp2) = load_captured_star(&dir, 2, 21, sched_mb);
    let mut drv = BinaryDriver::new(
        e1,
        e2,
        [c1.conv, c2.conv],
        [sp1, sp2],
        r20["period_days"] * DAY_S,
        r20.get("eccentricity").copied().unwrap_or(0.0),
        BinaryControls::default(),
    )
    .expect("driver");
    assert_rel("mb start age", drv.state.age / SECYER, r20["age"], 1.0e-12);
    let m0_tot = drv.state.m[0] + drv.state.m[1];
    let j20 = drv.state.angular_momentum_j;
    let a20 = drv.state.separation;
    let p20 = drv.state.period;

    let mut max_jorb_err = 0.0_f64;
    let mut max_sep_err = 0.0_f64;
    let mut max_per_err = 0.0_f64;
    let (mut max_jgr_rel, mut max_jmb_rel) = (0.0_f64, 0.0_f64);
    let (mut max_rl1_abs, mut max_rl2_abs) = (0.0_f64, 0.0_f64);
    for m in 21..=30 {
        let rm = row_by_model(&hist, m);
        let BinaryOutcome::Accepted(rec) = drv.step().expect("mb step") else {
            panic!("unexpected termination at model {m}");
        };
        assert_eq!(rec.retries, 0, "unexpected retry at model {m}");
        assert_eq!(rec.using_jdot_mb, [true, false], "model {m}");
        assert_eq!(
            drv.star1.state().age.to_bits(),
            drv.star2.state().age.to_bits(),
            "model {m}"
        );
        let mass_total = drv.state.m[0] + drv.state.m[1];
        assert_rel("mass conservation", mass_total, m0_tot, 1.0e-15);
        assert_rel("j_orb", rec.j_orb, rm["J_orb"], 1.0e-3);
        assert_rel(
            "separation",
            rec.separation,
            rm["binary_separation"] * RSUN,
            1.0e-3,
        );
        assert_rel("period", rec.period / DAY_S, rm["period_days"], 1.0e-3);
        assert_rel("jdot_gr", rec.jdot_gr, rm["jdot_gr"], 1.0e-3);
        assert_rel("jdot_mb", rec.jdot_mb, rm["jdot_mb"], 2.0e-2);
        let rl1_abs =
            (rec.rl_relative_gap[0] - rm["rl_relative_overflow_1"]).abs();
        let rl2_abs =
            (rec.rl_relative_gap[1] - rm["rl_relative_overflow_2"]).abs();
        assert!(
            rl1_abs <= 5.0e-3,
            "model {m}: rl1 got={:.6e} expected={:.6e} diff={rl1_abs:.3e}",
            rec.rl_relative_gap[0],
            rm["rl_relative_overflow_1"],
        );
        assert!(
            rl2_abs <= 5.0e-3,
            "model {m}: rl2 got={:.6e} expected={:.6e} diff={rl2_abs:.3e}",
            rec.rl_relative_gap[1],
            rm["rl_relative_overflow_2"],
        );
        max_jorb_err = max_jorb_err
            .max((rec.j_orb - rm["J_orb"]).abs() / rm["J_orb"].abs());
        max_sep_err = max_sep_err.max(
            (rec.separation - rm["binary_separation"] * RSUN).abs()
                / (rm["binary_separation"] * RSUN).abs(),
        );
        max_per_err = max_per_err.max(
            (rec.period / DAY_S - rm["period_days"]).abs()
                / rm["period_days"].abs(),
        );
        max_jgr_rel = max_jgr_rel
            .max((rec.jdot_gr - rm["jdot_gr"]).abs() / rm["jdot_gr"].abs());
        max_jmb_rel = max_jmb_rel
            .max((rec.jdot_mb - rm["jdot_mb"]).abs() / rm["jdot_mb"].abs());
        max_rl1_abs = max_rl1_abs.max(rl1_abs);
        max_rl2_abs = max_rl2_abs.max(rl2_abs);
    }

    // Change marks over 20 -> 30 (<= 3%).
    let delta_jorb_err = ((drv.state.angular_momentum_j - j20)
        - (r30["J_orb"] - r20["J_orb"]))
        .abs()
        / (r30["J_orb"] - r20["J_orb"]).abs();
    let delta_sep_err = ((drv.state.separation - a20)
        - (r30["binary_separation"] - r20["binary_separation"]) * RSUN)
        .abs()
        / ((r30["binary_separation"] - r20["binary_separation"]) * RSUN).abs();
    let delta_per_err = ((drv.state.period - p20)
        - (r30["period_days"] - r20["period_days"]) * DAY_S)
        .abs()
        / ((r30["period_days"] - r20["period_days"]) * DAY_S).abs();
    assert_rel(
        "delta J_orb",
        drv.state.angular_momentum_j - j20,
        r30["J_orb"] - r20["J_orb"],
        0.03,
    );
    assert_rel(
        "delta a",
        drv.state.separation - a20,
        (r30["binary_separation"] - r20["binary_separation"]) * RSUN,
        0.03,
    );
    assert_rel(
        "delta P",
        drv.state.period - p20,
        (r30["period_days"] - r20["period_days"]) * DAY_S,
        0.03,
    );

    // --- ZAMS startup window: models 1 -> 11 (start of 1 -> 2 is model 2) ---
    let sched_zams: Vec<f64> = (2..=11)
        .map(|m| {
            let prev = row_by_model(&hist, m - 1)["age"];
            let cur = row_by_model(&hist, m)["age"];
            (cur - prev) * SECYER
        })
        .collect();
    let r1 = row_by_model(&hist, 1);
    let (z1, zc1, zsp1) = load_captured_star(&dir, 1, 2, sched_zams.clone());
    let (z2, zc2, zsp2) = load_captured_star(&dir, 2, 2, sched_zams);
    let mut zdrv = BinaryDriver::new(
        z1,
        z2,
        [zc1.conv, zc2.conv],
        [zsp1, zsp2],
        r1["period_days"] * DAY_S,
        r1.get("eccentricity").copied().unwrap_or(0.0),
        BinaryControls::default(),
    )
    .expect("zams driver");
    assert_rel(
        "zams start age",
        zdrv.state.age / SECYER,
        r1["age"],
        1.0e-12,
    );
    let mut max_zams_jgr_rel = 0.0_f64;
    for m in 2..=11 {
        let rm = row_by_model(&hist, m);
        let BinaryOutcome::Accepted(rec) = zdrv.step().expect("zams step")
        else {
            panic!("unexpected termination at model {m}");
        };
        assert_eq!(rec.using_jdot_mb, [false, false], "model {m}");
        assert_eq!(rec.jdot_mb, 0.0, "model {m}");
        assert_rel("jdot_gr zams", rec.jdot_gr, rm["jdot_gr"], 1.0e-3);
        max_zams_jgr_rel = max_zams_jgr_rel
            .max((rec.jdot_gr - rm["jdot_gr"]).abs() / rm["jdot_gr"].abs());
    }

    // --- Free-step coupled 10-step run (20 -> 30, start of 20 -> 21 is model 21) ---
    let (f1, fc1, fsp1) = load_captured_star(&dir, 1, 21, Vec::new());
    let (f2, fc2, fsp2) = load_captured_star(&dir, 2, 21, Vec::new());
    let mut fdrv = BinaryDriver::new(
        f1,
        f2,
        [fc1.conv, fc2.conv],
        [fsp1, fsp2],
        r20["period_days"] * DAY_S,
        r20.get("eccentricity").copied().unwrap_or(0.0),
        BinaryControls::default(),
    )
    .expect("free driver");
    assert_rel("start age", fdrv.state.age / SECYER, r20["age"], 1.0e-12);
    let mut max_free_p_rel = 0.0_f64;
    for _ in 0..10 {
        let BinaryOutcome::Accepted(rec) = fdrv.step().expect("free step")
        else {
            panic!("unexpected termination in free-step run");
        };
        assert_eq!(
            fdrv.star1.state().dt.to_bits(),
            fdrv.star2.state().dt.to_bits()
        );
        let age_yr = rec.age / SECYER;
        if let Some(pair) = hist
            .windows(2)
            .find(|w| w[0]["age"] <= age_yr && age_yr <= w[1]["age"])
        {
            let t = (age_yr - pair[0]["age"])
                / (pair[1]["age"] - pair[0]["age"]).max(1.0e-30);
            let p_interp = pair[0]["period_days"]
                + t * (pair[1]["period_days"] - pair[0]["period_days"]);
            assert_rel(
                "free-step period",
                rec.period / DAY_S,
                p_interp,
                2.0e-3,
            );
            max_free_p_rel = max_free_p_rel
                .max((rec.period / DAY_S - p_interp).abs() / p_interp.abs());
        }
    }
    eprintln!(
        "test_2b worst errors: dJ={delta_jorb_err:.3e} da={delta_sep_err:.3e} dP={delta_per_err:.3e} \
         J={max_jorb_err:.3e} a={max_sep_err:.3e} P={max_per_err:.3e} \
         jgr={max_jgr_rel:.3e} jmb={max_jmb_rel:.3e} \
         rl1={max_rl1_abs:.3e} rl2={max_rl2_abs:.3e} \
         zams_jgr={max_zams_jgr_rel:.3e} free_P={max_free_p_rel:.3e}"
    );
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_2c_capture_orbit_isolation() {
    let Some(dir) = binary_capture_dir("test_2c_capture_orbit_isolation")
    else {
        return;
    };
    let trace = dir.join("trace");
    let bhist = parse_binary_history(&trace.join("binary_history.data"));
    let s1hist =
        parse_binary_history(&trace.join("LOGS1").join("history.data"));
    let s2hist =
        parse_binary_history(&trace.join("LOGS2").join("history.data"));

    let b20 = row_by_model(&bhist, 20);
    let l1_20 = row_by_model(&s1hist, 20);
    let l2_20 = row_by_model(&s2hist, 20);
    let mut st = BinaryState::from_period(
        [b20["star_1_mass"] * MSUN, b20["star_2_mass"] * MSUN],
        [exp10(l1_20["log_R"]) * RSUN, exp10(l2_20["log_R"]) * RSUN],
        b20["period_days"] * DAY_S,
        b20.get("eccentricity").copied().unwrap_or(0.0),
    )
    .expect("initial state");
    st.model_number = 20;
    st.age = b20["age"] * SECYER;
    // Seed exact captured J_orb, separation, and Roche lobes for isolation.
    st.angular_momentum_j = b20["J_orb"];
    st.separation = b20["binary_separation"] * RSUN;
    st.rl = [b20["rl_1"] * RSUN, b20["rl_2"] * RSUN];
    st.rl_relative_gap =
        [b20["rl_relative_overflow_1"], b20["rl_relative_overflow_2"]];

    let ctrl = BinaryControls::default();
    let mut max_jorb_err = 0.0_f64;
    let mut max_sep_err = 0.0_f64;
    let mut max_per_err = 0.0_f64;

    for m in 21..=30 {
        let b_prev = row_by_model(&bhist, m - 1);
        let b_cur = row_by_model(&bhist, m);
        let l1_prev = row_by_model(&s1hist, m - 1);
        let l2_prev = row_by_model(&s2hist, m - 1);
        let l1_cur = row_by_model(&s1hist, m);
        let l2_cur = row_by_model(&s2hist, m);
        let dt = (b_cur["age"] - b_prev["age"]) * SECYER;
        let inp = DetachedOrbitInputs {
            m_new: [b_cur["star_1_mass"] * MSUN, b_cur["star_2_mass"] * MSUN],
            r_new: [
                exp10(l1_cur["log_R"]) * RSUN,
                exp10(l2_cur["log_R"]) * RSUN,
            ],
            qconv_core: [
                l1_prev["mass_conv_core"] / b_prev["star_1_mass"],
                l2_prev["mass_conv_core"] / b_prev["star_2_mass"],
            ],
            qconv_env: [
                l1_prev["conv_mx1_top"] - l1_prev["conv_mx1_bot"],
                l2_prev["conv_mx1_top"] - l2_prev["conv_mx1_bot"],
            ],
            env_mass_msun: [
                b_cur["star_1_mass"] - l1_cur["he_core_mass"],
                b_cur["star_2_mass"] - l2_cur["he_core_mass"],
            ],
            dt,
        };
        let DetachedOrbitStep::Advanced(adv) =
            advance_detached_orbit_step(&st, &inp, &ctrl).expect("orbit step")
        else {
            panic!("unexpected negative J at model {m}");
        };
        assert!(
            adv.hard_limit.is_none(),
            "unexpected hard limit at model {m}: {:?}",
            adv.hard_limit
        );
        assert_eq!(adv.next.using_jdot_mb, [true, false], "model {m}");
        assert_rel(
            "iso j_orb",
            adv.next.angular_momentum_j,
            b_cur["J_orb"],
            1.0e-12,
        );
        assert_rel(
            "iso separation",
            adv.next.separation,
            b_cur["binary_separation"] * RSUN,
            1.0e-12,
        );
        assert_rel(
            "iso period",
            adv.next.period / DAY_S,
            b_cur["period_days"],
            1.0e-12,
        );
        max_jorb_err = max_jorb_err.max(
            (adv.next.angular_momentum_j - b_cur["J_orb"]).abs()
                / b_cur["J_orb"].abs(),
        );
        max_sep_err = max_sep_err.max(
            (adv.next.separation - b_cur["binary_separation"] * RSUN).abs()
                / (b_cur["binary_separation"] * RSUN).abs(),
        );
        max_per_err = max_per_err.max(
            (adv.next.period / DAY_S - b_cur["period_days"]).abs()
                / b_cur["period_days"].abs(),
        );
        st = adv.next;
    }
    eprintln!(
        "test_2c_capture worst errors (m=21..30): J={max_jorb_err:.3e} a={max_sep_err:.3e} P={max_per_err:.3e}"
    );
}

fn load_zams_star(
    zams_path: &Path,
    mass_msun: f64,
    schedule: Vec<f64>,
) -> (StarEngine, StarConfig, Species) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.first_model_of_run = true;
    cfg.schedule = schedule;
    cfg.conv.option = spyres_next_star::mlt::MltOption::Tdc(
        spyres_next_star::tdc::TdcControls::mesa(cfg.conv.alpha),
    );
    let sp = Species::of_net_name(&cfg.net_name).expect("species");
    let spec = spyres_next_star::init_zams::ZamsSpec {
        initial_mass: mass_msun,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: spyres_next_star::init_mod::StartOverrides::default(),
    };
    let loaded =
        spyres_next_star::init_zams::load_zams_file(zams_path, &sp, &spec)
            .expect("load_zams_file");
    let mut state = loaded.state;
    if let Some(first_dt) = cfg.schedule.first().copied() {
        state.dt = first_dt;
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        state,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, cfg, sp)
}

fn log_l_and_log_teff(state: &State) -> (f64, f64) {
    use spyres_next_star::consts::{FOUR_PI, L_SUN, SIGMA_SB};
    let lum = state.lum[0];
    let r = spyres_math::exp(state.ln_r[0]);
    let log_l = spyres_math::log10(lum / L_SUN);
    let log_teff =
        spyres_math::log10(pow(lum / (FOUR_PI * r * r * SIGMA_SB), 0.25));
    (log_l, log_teff)
}

fn rel_diff(got: f64, exp: f64) -> f64 {
    (got - exp).abs() / exp.abs().max(1.0e-300)
}

#[derive(Default)]
struct HrMaxDiff {
    s1_log_l: f64,
    s1_log_teff: f64,
    s2_log_l: f64,
    s2_log_teff: f64,
}

impl HrMaxDiff {
    fn update(
        &mut self,
        star1: (f64, f64),
        ref1: (f64, f64),
        star2: (f64, f64),
        ref2: (f64, f64),
    ) {
        self.s1_log_l = self.s1_log_l.max((star1.0 - ref1.0).abs());
        self.s1_log_teff = self.s1_log_teff.max((star1.1 - ref1.1).abs());
        self.s2_log_l = self.s2_log_l.max((star2.0 - ref2.0).abs());
        self.s2_log_teff = self.s2_log_teff.max((star2.1 - ref2.1).abs());
    }
}

#[test]
#[allow(clippy::too_many_lines)]
fn evolve_both_stars_10_steps_from_init_zams_matches_capture_and_mesa() {
    // Pre-run bounds derived from MESA's own half-mesh + half-step (`Base` vs
    // `F`) spread over m = 1..=11: Star 1 5.68e-4 / 1.61e-4 dex, Star 2
    // 1.16e-3 / 2.98e-4 dex; m = 1 orbit spread 0.0.
    const LOG_L_DEX_TOL: f64 = 2.5e-3;
    const LOG_TEFF_DEX_TOL: f64 = 6.0e-4;
    let Some(dir) = binary_capture_dir(
        "evolve_both_stars_10_steps_from_init_zams_matches_capture_and_mesa",
    ) else {
        return;
    };
    let zams_path = if let Some(d) = std::env::var_os("MESA_DIR") {
        PathBuf::from(d).join("data/star_data/zams_models/zams_z2m2_y28.data")
    } else {
        let skip =
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        assert!(skip, "MESA_DIR unset: cannot locate zams_z2m2_y28.data");
        return;
    };
    assert!(
        zams_path.is_file(),
        "missing ZAMS catalog at {}",
        zams_path.display()
    );

    let trace = dir.join("trace");
    let bhist = parse_binary_history(&trace.join("binary_history.data"));
    let s1hist =
        parse_binary_history(&trace.join("LOGS1").join("history.data"));
    let s2hist =
        parse_binary_history(&trace.join("LOGS2").join("history.data"));

    let r1 = row_by_model(&bhist, 1);
    let r11 = row_by_model(&bhist, 11);
    let sched_2_to_11: Vec<f64> = (2..=11)
        .map(|m| {
            let prev = row_by_model(&bhist, m - 1)["age"];
            let cur = row_by_model(&bhist, m)["age"];
            (cur - prev) * SECYER
        })
        .collect();
    let mut sched_1_to_11 = Vec::with_capacity(11);
    sched_1_to_11.push(r1["age"] * SECYER);
    sched_1_to_11.extend_from_slice(&sched_2_to_11);

    let (z1, zc1, zsp1) =
        load_zams_star(&zams_path, 1.0, sched_1_to_11.clone());
    let (z2, zc2, zsp2) = load_zams_star(&zams_path, 0.8, sched_1_to_11);
    let mut zdrv = BinaryDriver::new(
        z1,
        z2,
        [zc1.conv, zc2.conv],
        [zsp1, zsp2],
        0.5 * DAY_S,
        0.0,
        BinaryControls::default(),
    )
    .expect("init_zams driver");

    let (c1, cc1, csp1) = load_captured_star(&dir, 1, 2, sched_2_to_11.clone());
    let (c2, cc2, csp2) = load_captured_star(&dir, 2, 2, sched_2_to_11);
    let mut cdrv = BinaryDriver::new(
        c1,
        c2,
        [cc1.conv, cc2.conv],
        [csp1, csp2],
        r1["period_days"] * DAY_S,
        r1.get("eccentricity").copied().unwrap_or(0.0),
        BinaryControls::default(),
    )
    .expect("capture driver");

    let assert_hr_mesa =
        |model: u64, star: u8, got: (f64, f64), row: &HashMap<String, f64>| {
            let dl = (got.0 - row["log_L"]).abs();
            let dt = (got.1 - row["log_Teff"]).abs();
            assert!(
                dl <= LOG_L_DEX_TOL,
                "m={model} star {star} |dlogL|={dl:.3e} > {LOG_L_DEX_TOL:.3e}"
            );
            assert!(
            dt <= LOG_TEFF_DEX_TOL,
            "m={model} star {star} |dlogTeff|={dt:.3e} > {LOG_TEFF_DEX_TOL:.3e}"
        );
        };

    // Step 1 (model 0 -> 1) from init_zams.
    let BinaryOutcome::Accepted(zrec1) = zdrv.step().expect("zams step 1")
    else {
        panic!("init_zams driver terminated at step 1");
    };
    assert_eq!(zrec1.retries, 0, "unexpected retry at model 1");
    let zams_orbit1 = (zrec1.j_orb, zrec1.separation, zrec1.period);
    assert_rel("m=1 J_orb vs MESA", zams_orbit1.0, r1["J_orb"], 1.0e-12);
    assert_rel(
        "m=1 separation vs MESA",
        zams_orbit1.1,
        r1["binary_separation"] * RSUN,
        1.0e-12,
    );
    assert_rel(
        "m=1 period vs MESA",
        zams_orbit1.2 / DAY_S,
        r1["period_days"],
        1.0e-12,
    );
    let mut zams_retries = zrec1.retries;
    let mut cap_retries = 0_u32;

    let zams_s1_m1 = log_l_and_log_teff(zdrv.star1.state());
    let zams_s2_m1 = log_l_and_log_teff(zdrv.star2.state());
    let cap_s1_m1 = log_l_and_log_teff(cdrv.star1.state());
    let cap_s2_m1 = log_l_and_log_teff(cdrv.star2.state());
    let l1_m1 = row_by_model(&s1hist, 1);
    let l2_m1 = row_by_model(&s2hist, 1);
    assert_hr_mesa(1, 1, zams_s1_m1, l1_m1);
    assert_hr_mesa(1, 2, zams_s2_m1, l2_m1);
    eprintln!(
        "ZAMS->m1 vs capture: s1 dlogL={:.3e} dlogTeff={:.3e} | \
         s2 dlogL={:.3e} dlogTeff={:.3e} | J={:.3e} a={:.3e} P={:.3e} retries={}",
        zams_s1_m1.0 - cap_s1_m1.0,
        zams_s1_m1.1 - cap_s1_m1.1,
        zams_s2_m1.0 - cap_s2_m1.0,
        zams_s2_m1.1 - cap_s2_m1.1,
        rel_diff(zams_orbit1.0, cdrv.state.angular_momentum_j),
        rel_diff(zams_orbit1.1, cdrv.state.separation),
        rel_diff(zams_orbit1.2, cdrv.state.period),
        zrec1.retries
    );
    eprintln!(
        "ZAMS->m1 vs MESA:    s1 dlogL={:.3e} dlogTeff={:.3e} | \
         s2 dlogL={:.3e} dlogTeff={:.3e} | J={:.3e} a={:.3e} P={:.3e}",
        zams_s1_m1.0 - l1_m1["log_L"],
        zams_s1_m1.1 - l1_m1["log_Teff"],
        zams_s2_m1.0 - l2_m1["log_L"],
        zams_s2_m1.1 - l2_m1["log_Teff"],
        rel_diff(zams_orbit1.0, r1["J_orb"]),
        rel_diff(zams_orbit1.1, r1["binary_separation"] * RSUN),
        rel_diff(zams_orbit1.2 / DAY_S, r1["period_days"])
    );

    let mut max_cap = [0.0_f64; 3];
    let mut max_mesa = [0.0_f64; 4];
    let mut hr_cap = HrMaxDiff::default();
    let mut hr_mesa = HrMaxDiff::default();

    for m in 2..=11 {
        let rm = row_by_model(&bhist, m);
        let l1m = row_by_model(&s1hist, m);
        let l2m = row_by_model(&s2hist, m);
        let BinaryOutcome::Accepted(zr) = zdrv.step().expect("zams step")
        else {
            panic!("init_zams driver terminated at model {m}");
        };
        let BinaryOutcome::Accepted(cr) = cdrv.step().expect("capture step")
        else {
            panic!("capture driver terminated at model {m}");
        };
        zams_retries += zr.retries;
        cap_retries += cr.retries;
        max_cap[0] = max_cap[0].max(rel_diff(zr.j_orb, cr.j_orb));
        max_cap[1] = max_cap[1].max(rel_diff(zr.separation, cr.separation));
        max_cap[2] = max_cap[2].max(rel_diff(zr.period, cr.period));
        max_mesa[0] = max_mesa[0].max(rel_diff(zr.j_orb, rm["J_orb"]));
        max_mesa[1] = max_mesa[1]
            .max(rel_diff(zr.separation, rm["binary_separation"] * RSUN));
        max_mesa[2] =
            max_mesa[2].max(rel_diff(zr.period / DAY_S, rm["period_days"]));
        max_mesa[3] = max_mesa[3].max(rel_diff(zr.jdot_gr, rm["jdot_gr"]));

        let zh1 = log_l_and_log_teff(zdrv.star1.state());
        let zh2 = log_l_and_log_teff(zdrv.star2.state());
        let ch1 = log_l_and_log_teff(cdrv.star1.state());
        let ch2 = log_l_and_log_teff(cdrv.star2.state());
        assert_hr_mesa(m, 1, zh1, l1m);
        assert_hr_mesa(m, 2, zh2, l2m);
        hr_cap.update(zh1, ch1, zh2, ch2);
        hr_mesa.update(
            zh1,
            (l1m["log_L"], l1m["log_Teff"]),
            zh2,
            (l2m["log_L"], l2m["log_Teff"]),
        );
    }

    assert_eq!(zams_retries, 0, "unexpected init_zams retries");
    assert_eq!(cap_retries, 0, "unexpected capture retries");

    let zams_delta = (
        zdrv.state.angular_momentum_j - zams_orbit1.0,
        zdrv.state.separation - zams_orbit1.1,
        zdrv.state.period - zams_orbit1.2,
    );
    let cap_delta = (
        cdrv.state.angular_momentum_j - r1["J_orb"],
        cdrv.state.separation - r1["binary_separation"] * RSUN,
        cdrv.state.period - r1["period_days"] * DAY_S,
    );
    let mesa_delta = (
        r11["J_orb"] - r1["J_orb"],
        (r11["binary_separation"] - r1["binary_separation"]) * RSUN,
        (r11["period_days"] - r1["period_days"]) * DAY_S,
    );

    eprintln!(
        "ZAMS m=2..11 vs capture: dJ={:.3e} da={:.3e} dP={:.3e} | \
         J={:.3e} a={:.3e} P={:.3e} | \
         s1(dlogL={:.3e}, dlogTeff={:.3e}) \
         s2(dlogL={:.3e}, dlogTeff={:.3e}) | \
         retries(zams={zams_retries}, cap={cap_retries})",
        rel_diff(zams_delta.0, cap_delta.0),
        rel_diff(zams_delta.1, cap_delta.1),
        rel_diff(zams_delta.2, cap_delta.2),
        max_cap[0],
        max_cap[1],
        max_cap[2],
        hr_cap.s1_log_l,
        hr_cap.s1_log_teff,
        hr_cap.s2_log_l,
        hr_cap.s2_log_teff,
    );
    eprintln!(
        "ZAMS m=2..11 vs MESA:    dJ={:.3e} da={:.3e} dP={:.3e} | \
         J={:.3e} a={:.3e} P={:.3e} jgr={:.3e} | \
         s1(dlogL={:.3e}, dlogTeff={:.3e}) \
         s2(dlogL={:.3e}, dlogTeff={:.3e})",
        rel_diff(zams_delta.0, mesa_delta.0),
        rel_diff(zams_delta.1, mesa_delta.1),
        rel_diff(zams_delta.2, mesa_delta.2),
        max_mesa[0],
        max_mesa[1],
        max_mesa[2],
        max_mesa[3],
        hr_mesa.s1_log_l,
        hr_mesa.s1_log_teff,
        hr_mesa.s2_log_l,
        hr_mesa.s2_log_teff,
    );

    assert_rel(
        "init_zams delta J vs MESA",
        zams_delta.0,
        mesa_delta.0,
        3.0e-2,
    );
    assert_rel(
        "init_zams delta a vs MESA",
        zams_delta.1,
        mesa_delta.1,
        3.0e-2,
    );
    assert_rel(
        "init_zams delta P vs MESA",
        zams_delta.2,
        mesa_delta.2,
        3.0e-2,
    );
}

fn load_zams_star_mesa_limits(
    zams_path: &Path,
    mass_msun: f64,
) -> (StarEngine, StarConfig, Species) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.first_model_of_run = true;
    cfg.remesh = true;
    cfg.varcontrol_target = 1.0e-3;
    cfg.mesa_limits = true;
    cfg.mesa_controls =
        spyres_next_star::mesa_limits::MesaLimitControls::default();
    cfg.schedule = Vec::new();
    cfg.conv.option = spyres_next_star::mlt::MltOption::Tdc(
        spyres_next_star::tdc::TdcControls::mesa(cfg.conv.alpha),
    );
    let sp = Species::of_net_name(&cfg.net_name).expect("species");
    let spec = spyres_next_star::init_zams::ZamsSpec {
        initial_mass: mass_msun,
        initial_z: 0.02,
        initial_y: 0.28,
        overrides: spyres_next_star::init_mod::StartOverrides::default(),
    };
    let loaded =
        spyres_next_star::init_zams::load_zams_file(zams_path, &sp, &spec)
            .expect("load_zams_file");
    let mut state = loaded.state;
    state.dt = loaded.dt_next.expect("dt_next");
    let micro = Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        state,
        cfg.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, cfg, sp)
}

#[test]
#[allow(clippy::too_many_lines)]
fn evolve_both_stars_mesa_limits_mb_follows_core_rule() {
    const LOG_L_DEX_TOL: f64 = 2.5e-3;
    const LOG_TEFF_DEX_TOL: f64 = 6.0e-4;
    const P_REL_TOL: f64 = 1.0e-3;
    const MAX_MODEL: u64 = 200;

    let Some(dir) = binary_capture_dir(
        "evolve_both_stars_mesa_limits_mb_follows_core_rule",
    ) else {
        return;
    };
    let zams_path = if let Some(d) = std::env::var_os("MESA_DIR") {
        PathBuf::from(d).join("data/star_data/zams_models/zams_z2m2_y28.data")
    } else {
        let skip =
            std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        assert!(skip, "MESA_DIR unset: cannot locate zams_z2m2_y28.data");
        return;
    };
    assert!(
        zams_path.is_file(),
        "missing ZAMS catalog at {}",
        zams_path.display()
    );

    let trace = dir.join("trace");
    let bhist = parse_binary_history(&trace.join("binary_history.data"));
    let s1hist =
        parse_binary_history(&trace.join("LOGS1").join("history.data"));
    let s2hist =
        parse_binary_history(&trace.join("LOGS2").join("history.data"));

    let (e1, c1, sp1) = load_zams_star_mesa_limits(&zams_path, 1.0);
    let (e2, c2, sp2) = load_zams_star_mesa_limits(&zams_path, 0.8);
    eprintln!(
        "controller=mesa_limits=true star1(mesa_limits={}, varcontrol_target={}) \
         star2(mesa_limits={}, varcontrol_target={}) max_model={MAX_MODEL}",
        c1.mesa_limits,
        c1.mesa_controls.varcontrol_target,
        c2.mesa_limits,
        c2.mesa_controls.varcontrol_target,
    );

    let mut ctrl = BinaryControls::default();
    ctrl.timestep.fr = 0.01;
    ctrl.timestep.fr_limit = 1.0e-3;
    ctrl.max_tries = 12;

    let limits = ctrl.jdot_mb_limits;
    let mut drv = BinaryDriver::new(
        e1,
        e2,
        [c1.conv, c2.conv],
        [sp1, sp2],
        0.5 * DAY_S,
        0.0,
        ctrl,
    )
    .expect("driver");

    let t0 = std::time::Instant::now();
    let mut total_retries = 0_u32;
    let mut first_mb_model: Option<u64> = None;
    let mut models_without_mb = 0_u64;
    let mut last_p_days = 0.0_f64;
    let mut last_age_yr = 0.0_f64;
    // Which model turns the braking on is NOT compared with MESA's (17): at
    // these step lengths no code has settled on it. MESA 26.4.1 itself moves
    // the fall of `mass_conv_core` through .01 Msun of this star, run alone,
    // from 10.97 Myr (these steps) to 8.59, 7.45 (half, quarter steps) and
    // 4.70 Myr (1/16 steps, quarter mesh); this engine goes to 4.7 with the
    // same settings (#2462). Checked instead: the braking is on exactly when
    // MESA's rule (`binary/private/binary_jdot.f90`,
    // `check_jdot_mb_conditions`) says so for the star at the start of the
    // step, and the run passes through both states.
    for m in 1..=MAX_MODEL {
        // Start-of-step `(qconv_core, qconv_env)` using the driver's exact rule.
        let (qc1, qe1) = conv_core_and_env_q(
            drv.star1.state(),
            drv.star1.derived(),
            c1.conv,
            None,
            limits.qlim_for_check_rad_core,
            limits.qlim_for_check_conv_env,
        );
        let expect_mb = check_jdot_mb_conditions(qc1, qe1, &limits);
        let BinaryOutcome::Accepted(rec) = drv.step().expect("binary step")
        else {
            panic!("unexpected termination at model {m}");
        };
        total_retries += rec.retries;
        assert_eq!(rec.retries, 0, "unexpected retry at model {m}");
        assert!(!rec.using_jdot_mb[1], "star 2 MB unexpectedly on at m={m}");
        assert_eq!(
            rec.using_jdot_mb[0], expect_mb,
            "star 1 using_jdot_mb mismatch at m={m}: got {} expected {expect_mb} (qc1={qc1:.6e}, qe1={qe1:.6e}, lim={:.3e})",
            rec.using_jdot_mb[0], limits.max_qconv_core
        );
        if expect_mb {
            assert!(
                rec.jdot_mb < 0.0,
                "jdot_mb must be < 0 when MB active at m={m}, got {:.3e}",
                rec.jdot_mb
            );
        } else {
            models_without_mb += 1;
            assert_eq!(
                rec.jdot_mb, 0.0,
                "jdot_mb must be 0.0 when MB inactive at m={m}"
            );
        }
        if rec.using_jdot_mb[0] && first_mb_model.is_none() {
            first_mb_model = Some(m);
        }
        last_p_days = rec.period / DAY_S;
        last_age_yr = rec.age / SECYER;
    }
    let elapsed_s = t0.elapsed().as_secs_f64();
    assert!(
        models_without_mb > 0 && first_mb_model.is_some(),
        "the run must pass from no braking to braking: {models_without_mb} models without, first with {first_mb_model:?}"
    );
    assert_eq!(total_retries, 0, "unexpected retries");

    // Compare final model against MESA Base (direct m=MAX_MODEL + HR sanity).
    let bm = row_by_model(&bhist, MAX_MODEL);
    let s1m = row_by_model(&s1hist, MAX_MODEL);
    let s2m = row_by_model(&s2hist, MAX_MODEL);
    assert_rel(
        "final P_days vs MESA Base",
        last_p_days,
        bm["period_days"],
        P_REL_TOL,
    );
    let h1 = log_l_and_log_teff(drv.star1.state());
    let h2 = log_l_and_log_teff(drv.star2.state());
    assert!(
        (h1.0 - s1m["log_L"]).abs() <= LOG_L_DEX_TOL
            && (h1.1 - s1m["log_Teff"]).abs() <= LOG_TEFF_DEX_TOL,
        "star 1 HR mismatch at m={MAX_MODEL}: got={h1:?} mesa=({}, {})",
        s1m["log_L"],
        s1m["log_Teff"]
    );
    assert!(
        (h2.0 - s2m["log_L"]).abs() <= LOG_L_DEX_TOL
            && (h2.1 - s2m["log_Teff"]).abs() <= LOG_TEFF_DEX_TOL,
        "star 2 HR mismatch at m={MAX_MODEL}: got={h2:?} mesa=({}, {})",
        s2m["log_L"],
        s2m["log_Teff"]
    );
    eprintln!(
        "mb17_test: m={MAX_MODEL} wall_s={elapsed_s:.3} age_myr={:.4} \
         mb_onset={first_mb_model:?} retries={total_retries} \
         P_rel={:.3e} s1_hr=({:+.3e},{:+.3e}) s2_hr=({:+.3e},{:+.3e})",
        last_age_yr / 1.0e6,
        rel_diff(last_p_days, bm["period_days"]),
        h1.0 - s1m["log_L"],
        h1.1 - s1m["log_Teff"],
        h2.0 - s2m["log_L"],
        h2.1 - s2m["log_Teff"],
    );
}

#[test]
fn binary_driver_new_refuses_do_wind_mass_transfer_1_and_varcontrol_mismatch_loudly(
) {
    let (e1, cfg1, sp1) = make_toy_star(1.5, 5.0e5, None);
    let (e2, cfg2, sp2) = make_toy_star(1.2, 5.0e5, None);
    let ctrl = BinaryControls {
        do_wind_mass_transfer_1: true,
        ..fm_detached_controls()
    };
    let err = match BinaryDriver::new(
        e1,
        e2,
        [cfg1.conv, cfg2.conv],
        [sp1, sp2],
        10.0 * DAY_S,
        0.0,
        ctrl,
    ) {
        Ok(_) => panic!(
            "BinaryDriver::new must refuse do_wind_mass_transfer_1 = true"
        ),
        Err(e) => e,
    };
    assert!(
        matches!(err, BinaryDriverError::Config(ref msg) if msg.contains("do_wind_mass_transfer_1")),
        "expected Config error naming do_wind_mass_transfer_1, got {err}"
    );

    // Fail-before check: varcontrol_case_a differing from 1e-3 is refused on
    // BinaryDriver::new, while matching 1e-3 (double_bh) is accepted.
    let (ve1, vcfg1, vsp1) = make_toy_star(1.5, 5.0e5, None);
    let (ve2, vcfg2, vsp2) = make_toy_star(1.2, 5.0e5, None);
    let vc_err_ctrl = BinaryControls {
        varcontrol_case_a: 4.0e-4,
        ..fm_detached_controls()
    };
    let vc_err = match BinaryDriver::new(
        ve1,
        ve2,
        [vcfg1.conv, vcfg2.conv],
        [vsp1, vsp2],
        10.0 * DAY_S,
        0.0,
        vc_err_ctrl,
    ) {
        Ok(_) => panic!(
            "BinaryDriver::new must refuse varcontrol_case_a != varcontrol_target"
        ),
        Err(e) => e,
    };
    assert!(
        matches!(vc_err, BinaryDriverError::Config(ref msg) if msg.contains("varcontrol_case_a")),
        "expected Config error naming varcontrol_case_a, got {vc_err}"
    );

    let (ok1, okc1, oks1) = make_toy_star(1.5, 5.0e5, None);
    let (ok2, okc2, oks2) = make_toy_star(1.2, 5.0e5, None);
    let vc_ok_ctrl = BinaryControls {
        varcontrol_case_a: 1.0e-3,
        varcontrol_case_b: 1.0e-3,
        varcontrol_ms: 1.0e-3,
        varcontrol_post_ms: 1.0e-3,
        ..fm_detached_controls()
    };
    assert!(BinaryDriver::new(
        ok1,
        ok2,
        [okc1.conv, okc2.conv],
        [oks1, oks2],
        10.0 * DAY_S,
        0.0,
        vc_ok_ctrl,
    )
    .is_ok());

    let (pe1, pcfg1, psp1) = make_toy_star(1.5, 5.0e5, None);
    let mut pm_ctrl = BinaryControls {
        do_rlof: true,
        ..fm_detached_controls()
    };
    pm_ctrl.rlof.max_tries_to_achieve = 0;
    pm_ctrl.rlof.mdot_scheme = MdotScheme::Kolb;
    let pm_err = match PointMassDriver::new(
        pe1,
        pcfg1.conv,
        psp1,
        1.0 * MSUN,
        Some(10.0 * DAY_S),
        None,
        0.0,
        pm_ctrl,
    ) {
        Ok(_) => panic!(
            "PointMassDriver::new must refuse explicit non-Ritter mdot_scheme"
        ),
        Err(e) => e,
    };
    assert!(
        matches!(pm_err, BinaryDriverError::Config(ref msg) if msg.contains("Ritter")),
        "expected Config error naming Ritter, got {pm_err}"
    );

    let (pve1, pvcfg1, pvsp1) = make_toy_star(1.5, 5.0e5, None);
    let pm_vc_err = match PointMassDriver::new(
        pve1,
        pvcfg1.conv,
        pvsp1,
        1.0 * MSUN,
        Some(10.0 * DAY_S),
        None,
        0.0,
        BinaryControls {
            varcontrol_ms: 4.0e-4,
            ..fm_detached_controls()
        },
    ) {
        Ok(_) => panic!(
            "PointMassDriver::new must refuse varcontrol_ms != varcontrol_target"
        ),
        Err(e) => e,
    };
    assert!(
        matches!(pm_vc_err, BinaryDriverError::Config(ref msg) if msg.contains("varcontrol_ms")),
        "expected Config error naming varcontrol_ms, got {pm_vc_err}"
    );
}
