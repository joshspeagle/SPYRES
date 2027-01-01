// SPDX-License-Identifier: GPL-3.0-or-later
//! Tests for `StarConfig::external_mass_change`, `Component::on_reject()`
//! cleanup across `WindMesh` / `StarMesh` / `StarStructure`, dynamic per-try
//! `Engine::set_mass_rate` + `redo()`, and frozen `spyres-star` parity for
//! `mdot > 0` accretion with foreign `accreted_x` and `mdot < 0` loss
//! (`#2205`, RLOF PR (a)).

#![allow(clippy::cast_precision_loss, clippy::float_cmp)]

use std::sync::{Arc, Mutex};

use spyres_chem::NuclideCatalog;
use spyres_const::{M_SUN, SECYER};
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::{MassRate, Mesh};
use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
use spyres_next_engine::{Component, Engine};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::consts::LN10;
use spyres_next_star::eps_mdot::{
    eval_eps_mdot, total_energy_profile, AdjustMassRegions, EpsMdotInputs,
};
use spyres_next_star::run::Micro;
use spyres_next_star::wind_mesh::{
    revise_q_and_dq, AdjustMassControls, WindMassRule, WindMesh,
};
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use spyres_star::mesh::adjust_mass::do_adjust_mass_step;
use spyres_star::mesh::eps_mdot::{
    calculate_eps_mdot as ref_calculate_eps_mdot,
    eval_total_energy_profile as ref_eval_total_energy_profile,
    AdjustMassRecord,
};
use spyres_star::{StarControls, StarJobControls, StarModel};

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;
type EpsOutSlot =
    Arc<Mutex<Option<spyres_next_star::physics::EpsMdotStepData>>>;
type AdjRecSlot =
    Arc<Mutex<Option<spyres_next_star::wind_mesh::AdjustMassStepRecord>>>;

fn rel_err(got: f64, want: f64) -> f64 {
    if want == 0.0 {
        got.abs()
    } else {
        (got - want).abs() / want.abs()
    }
}

fn make_windless_engine(
    external_mass_change: bool,
    eps_mdot_factor: f64,
    dt_yr: f64,
) -> (StarEngine, EpsOutSlot, AdjRecSlot, usize) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
    cfg.external_mass_change = external_mass_change;
    cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    cfg.eps_mdot_factor = eps_mdot_factor;
    cfg.schedule = vec![dt_yr * SECYER; 4];
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * SECYER;
    let ns = start.x.n_species();
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let eps_out = comps
        .physics
        .eps_mdot_out
        .clone()
        .expect("eps_mdot_out slot when eps_mdot_factor != 0");
    let adj_rec = comps
        .physics
        .adjust_record
        .clone()
        .expect("adjust_record slot when eps_mdot_factor != 0");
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
    (eng, eps_out, adj_rec, ns)
}

fn species_mass(state: &State, s: usize) -> f64 {
    state
        .dm
        .iter()
        .enumerate()
        .map(|(k, &dm)| dm * state.x.get(s, k))
        .sum()
}

#[test]
fn external_mass_change_toggle_enables_and_refuses_set_mass_rate() {
    let mut cfg_off = StarConfig::new("basic.net", 0.02, 2.0);
    assert!(!cfg_off.external_mass_change);
    assert!(!cfg_off.has_active_winds());
    assert!(cfg_off
        .settings()
        .iter()
        .any(|(k, v)| *k == "external_mass_change" && v == "false"));
    cfg_off.wind_mass_rule = WindMassRule::MesaThreeRegion;
    cfg_off.eps_mdot_factor = 1.0;

    let micro = Micro::new(&cfg_off).expect("microphysics");
    let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let ns = start.x.n_species();
    let comps = cfg_off.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let nucls = nuclides(&species_of_net(&cfg_off.net_name).expect("nuclides"));
    let mut eng_off = Engine::new(
        comps,
        NoExtras,
        start,
        cfg_off.engine_settings(nucls).expect("settings"),
    )
    .expect("engine");
    let mut acc_x = vec![0.0_f64; ns];
    acc_x[0] = 1.0;
    let rate = MassRate {
        mdot: -1.0e-10 * M_SUN / SECYER,
        accreted_x: acc_x,
        accreted_j: 0.0,
    };
    let err = eng_off
        .set_mass_rate(Some(rate.clone()))
        .expect_err("windless recipe without external_mass_change must refuse");
    assert!(
        err.to_string()
            .contains("the recipe has no mass-change stage"),
        "unexpected error: {err}"
    );

    cfg_off.external_mass_change = true;
    assert!(cfg_off
        .settings()
        .iter()
        .any(|(k, v)| *k == "external_mass_change" && v == "true"));
    let (mut eng_on, _, _, _) = make_windless_engine(true, 1.0, 1.0e4);
    eng_on
        .set_mass_rate(Some(rate))
        .expect("external_mass_change enables set_mass_rate");
    eng_on
        .set_mass_rate(None)
        .expect("clearing mass rate succeeds");
}

#[test]
#[allow(clippy::too_many_lines)]
fn redo_cycles_loss_foreign_accretion_zero_and_none_without_stale_state() {
    let dt_yr = 1.0e5;
    let dt_s = dt_yr * SECYER;
    let (mut eng, eps_out, adj_rec, ns) =
        make_windless_engine(true, 1.0, dt_yr);
    let m0: f64 = eng.state().dm.iter().sum();
    let h1_surf_0 = eng.state().x.get(0, 0);
    let he4_surf_0 = eng.state().x.get(2, 0);

    // Foreign He-rich accreted composition (basic.net: h1=0, he3=1, he4=2, c12=3).
    let mut he_rich = vec![0.0_f64; ns];
    he_rich[0] = 0.38;
    he_rich[2] = 0.60;
    he_rich[3] = 0.02;
    let mdot_loss = -1.0e-12 * M_SUN / SECYER;
    let mdot_gain = 1.0e-12 * M_SUN / SECYER;

    let mut plan = match eng.prepare_step().expect("prepare") {
        spyres_next_engine::engine::Prepared::Ready(p) => p,
        spyres_next_engine::engine::Prepared::Terminated { reason } => {
            panic!("terminated: {reason}")
        }
    };
    eng.enable_redo(&mut plan).expect("enable_redo");

    // 1. Loss try (`mdot < 0`).
    eng.set_mass_rate(Some(MassRate {
        mdot: mdot_loss,
        accreted_x: he_rich.clone(),
        accreted_j: 0.0,
    }))
    .expect("set loss");
    match eng.try_step(&mut plan).expect("loss try") {
        spyres_next_engine::engine::TryResult::Finished(_) => {}
        spyres_next_engine::engine::TryResult::Retry { dt, cause } => {
            panic!("loss try retried: dt={dt:e} cause={cause:?}");
        }
    }
    let m_loss: f64 = eng.trial_state().dm.iter().sum();
    assert!(
        rel_err(m_loss, m0 + mdot_loss * dt_s) <= 1.0e-13,
        "loss mass: got={m_loss:.17e} want={:.17e}",
        m0 + mdot_loss * dt_s
    );
    assert!(
        eps_out.lock().expect("lock").is_some(),
        "expected eps_mdot_out populated on loss try"
    );
    assert!(
        adj_rec.lock().expect("lock").is_none(),
        "prepare_structure must consume adjust_record"
    );

    // 2. Redo -> foreign He-rich accretion (`mdot > 0`).
    eng.redo(&mut plan, 8).expect("redo to gain");
    assert!(
        eps_out.lock().expect("lock").is_none(),
        "on_reject must clear eps_mdot_out"
    );
    eng.set_mass_rate(Some(MassRate {
        mdot: mdot_gain,
        accreted_x: he_rich.clone(),
        accreted_j: 0.0,
    }))
    .expect("set gain");
    match eng.try_step(&mut plan).expect("gain try") {
        spyres_next_engine::engine::TryResult::Finished(_) => {}
        spyres_next_engine::engine::TryResult::Retry { dt, cause } => {
            panic!("gain try retried: dt={dt:e} cause={cause:?}");
        }
    }
    let dm_gain = mdot_gain * dt_s;
    let m_gain: f64 = eng.trial_state().dm.iter().sum();
    assert!(
        rel_err(m_gain, m0 + dm_gain) <= 1.0e-13,
        "gain mass: got={m_gain:.17e} want={:.17e}",
        m0 + dm_gain
    );
    assert!(
        eng.trial_state().x.get(2, 0) > he4_surf_0,
        "surface he4 must increase after foreign He-rich accretion"
    );
    let he4_surf_gain = eng.trial_state().x.get(2, 0);
    assert!(
        eng.trial_state().x.get(0, 0) < h1_surf_0,
        "surface h1 must decrease after foreign He-rich accretion"
    );
    assert!(
        eps_out.lock().expect("lock").is_some(),
        "expected eps_mdot_out populated on gain try"
    );
    assert!(eng.products().mass_map.is_some());

    // 3. Redo -> explicit zero rate (`mdot == 0.0`).
    eng.redo(&mut plan, 8).expect("redo to zero");
    assert!(eps_out.lock().expect("lock").is_none());
    eng.set_mass_rate(Some(MassRate {
        mdot: 0.0,
        accreted_x: he_rich.clone(),
        accreted_j: 0.0,
    }))
    .expect("set zero");
    assert!(matches!(
        eng.try_step(&mut plan).expect("zero try"),
        spyres_next_engine::engine::TryResult::Finished(_)
    ));
    let m_zero: f64 = eng.trial_state().dm.iter().sum();
    let x_zero_mass: Vec<f64> = (0..ns)
        .map(|s| species_mass(eng.trial_state(), s))
        .collect();
    let he4_surf_zero = eng.trial_state().x.get(2, 0);
    assert!(
        he4_surf_zero < he4_surf_gain,
        "zero-rate try must not retain enriched surface he4 ({he4_surf_zero} vs {he4_surf_gain})"
    );
    assert!(
        rel_err(m_zero, m0) <= 1.0e-15,
        "zero-rate mass must match m0: got={m_zero:.17e} want={m0:.17e}"
    );
    assert!(
        eps_out.lock().expect("lock").is_none(),
        "zero mdot must leave eps_mdot_out empty"
    );
    assert!(
        eng.products().mass_map.is_none(),
        "zero mdot must leave products.mass_map empty"
    );

    // 4. Redo -> None (`MassChange` stage skipped completely).
    eng.redo(&mut plan, 8).expect("redo to none");
    assert!(eps_out.lock().expect("lock").is_none());
    eng.set_mass_rate(None).expect("clear rate");
    assert!(matches!(
        eng.try_step(&mut plan).expect("none try"),
        spyres_next_engine::engine::TryResult::Finished(_)
    ));
    let m_none: f64 = eng.trial_state().dm.iter().sum();
    assert!(
        rel_err(m_none, m0) <= 1.0e-15,
        "None-rate mass must match m0: got={m_none:.17e} want={m0:.17e}"
    );
    assert!(
        eps_out.lock().expect("lock").is_none(),
        "None rate must leave eps_mdot_out empty"
    );
    assert!(
        adj_rec.lock().expect("lock").is_none(),
        "None rate must leave adjust_record empty"
    );
    assert!(
        eng.products().mass_map.is_none(),
        "None rate must leave products.mass_map empty"
    );
    let mut m_none_sum = 0.0_f64;
    for (s, &want_ms) in x_zero_mass.iter().enumerate() {
        let got_ms = species_mass(eng.trial_state(), s);
        m_none_sum += got_ms;
        let rel_zero = rel_err(got_ms, want_ms);
        assert!(
            rel_zero <= 1.0e-15,
            "species {s} None vs zero-rate mismatch: rel={rel_zero:.3e} got={got_ms:.17e} want={want_ms:.17e}"
        );
    }
    assert!(
        rel_err(m_none_sum, m0) <= 1.0e-14,
        "total species mass sum must match m0: got={m_none_sum:.17e} want={m0:.17e}"
    );
    assert!(
        rel_err(eng.trial_state().x.get(2, 0), he4_surf_zero) <= 1.0e-15,
        "None-rate surface he4 must match zero-rate try"
    );

    // 5. Direct WindMesh::on_reject check clears map, last_revised, and adjust_record.
    let slot = Arc::new(Mutex::new(None));
    let mut wm = WindMesh::new(false)
        .with_rule(WindMassRule::MesaThreeRegion)
        .with_adjust_record(Some(Arc::clone(&slot)));
    let mut st = eng.state().clone();
    let mut work = CostCounters::default();
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut wm,
        &mut st,
        dm_gain,
        &MassRate {
            mdot: mdot_gain,
            accreted_x: he_rich,
            accreted_j: 0.0,
        },
        &mut work,
    )
    .expect("direct change_mass");
    assert!(slot.lock().expect("lock").is_some());
    <WindMesh as Component>::on_reject(&mut wm);
    assert!(slot.lock().expect("lock").is_none());
    assert!(<WindMesh as Mesh<Exact>>::take_mass_map(&mut wm).is_none());
    assert!(wm.take_revised_mesh().is_none());
}

fn synthetic_8sp_state(nz: usize, total_mass: f64) -> State {
    let mut raw = Vec::with_capacity(nz);
    let mut s = 0.0_f64;
    for k in 0..nz {
        let u = (k as f64 + 1.0) / (nz as f64);
        let d = (u * u) * (u * u);
        raw.push(d);
        s += d;
    }
    let dm: Vec<f64> = raw.into_iter().map(|d| d / s * total_mass).collect();
    let mut q = 1.0_f64;
    let mut ln_t = Vec::with_capacity(nz);
    for d in &dm {
        let one_minus_q = (1.0 - q).max(1.0e-10);
        let logt = 3.6 + 0.7 * (Exact::log10(one_minus_q) + 10.0) / 3.0;
        ln_t.push(logt.clamp(3.5, 7.2) * LN10);
        q -= d / total_mass;
    }
    let mut x = SpeciesMajor::zeros(8, nz);
    for k in 0..nz {
        x.set(0, k, 0.70); // h1
        x.set(2, k, 0.28); // he4
        x.set(3, k, 0.02); // c12
    }
    State {
        dm,
        ln_rho: (0..nz).map(|k| -12.0 + 0.02 * (k as f64)).collect(),
        ln_t,
        ln_r: (0..nz).map(|k| 25.0 - 0.005 * (k as f64)).collect(),
        lum: (0..nz).map(|k| 1.0e34 - 1.0e30 * (k as f64)).collect(),
        x,
        inner: InnerBoundary {
            m: 0.0,
            r: 0.0,
            l: 0.0,
        },
        age: 0.0,
        dt: SECYER,
        model_number: 1,
        vel: None,
        u: None,
        j_rot: None,
        fields: Vec::new(),
    }
}

#[allow(clippy::too_many_lines, clippy::similar_names)]
fn check_frozen_parity_case(label: &str, mstar_dot_msun_yr: f64) {
    let nz = 80;
    let old_m = M_SUN;
    let dt_s = SECYER;
    let mdot = mstar_dot_msun_yr * M_SUN / SECYER;
    let delta_m = mdot * dt_s;
    let st = synthetic_8sp_state(nz, old_m);
    let acc_x = [0.02_f64, 0.0, 0.96, 0.02, 0.0, 0.0, 0.0, 0.0]; // foreign He-rich onto [0.70, 0, 0.28, 0.02, ...]

    // 1. Frozen adjust_mass parity.
    let cat = NuclideCatalog::builtin_ref();
    let names = ["h1", "he3", "he4", "c12", "n14", "o16", "ne20", "mg24"];
    let chem_id: Vec<usize> = names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect(n))
        .collect();
    let ns = chem_id.len();
    let mut sc = StarControls {
        zbase: 0.02,
        ..StarControls::default()
    };
    sc.mix_wind.eps_mdot_factor = 1.0;
    sc.mix_wind.eps_mdot_leak_frac_factor = 1.0;
    sc.mix_wind.min_star_mass_for_loss = 0.0;
    if delta_m > 0.0 {
        sc.accrete_same_as_surface = false;
        sc.accrete_given_mass_fractions = true;
        sc.mix_wind.num_accretion_species = 3;
        sc.accretion_species_id =
            vec!["h1".to_owned(), "he4".to_owned(), "c12".to_owned()];
        sc.accretion_species_xa = vec![acc_x[0], acc_x[2], acc_x[3]];
    }
    let mut fm = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    fm.mstar = old_m;
    fm.xmstar = old_m;
    fm.m_center = 0.0;
    fm.dm.clone_from(&st.dm);
    fm.dq = st.dm.iter().map(|d| d / old_m).collect();
    let mut sum_dq = 0.0_f64;
    for k in 0..nz {
        fm.q[k] = 1.0 - sum_dq;
        sum_dq += fm.dq[k];
        fm.ln_t[k] = st.ln_t[k];
        fm.lnd[k] = st.ln_rho[k];
        fm.ln_r[k] = st.ln_r[k];
        fm.rho[k] = Exact::exp(st.ln_rho[k]);
        fm.t[k] = Exact::exp(st.ln_t[k]);
        fm.r[k] = Exact::exp(st.ln_r[k]);
        fm.rmid[k] = fm.r[k];
        fm.lum[k] = st.lum[k];
        fm.energy[k] = 1.0e14;
        fm.peos[k] = 1.0e12;
        fm.cp[k] = 1.0e8;
        fm.grada[k] = 0.4;
        fm.gradt[k] = 0.4;
        for s in 0..ns {
            fm.xa[k * ns + s] = st.x.get(s, k);
        }
    }
    fm.set_m_and_dm();
    fm.m_grav.clone_from(&fm.m);
    let old_q = fm.q.clone();
    let old_dq = fm.dq.clone();
    let old_xmstar = fm.xmstar;
    fm.mstar_dot = mdot;
    do_adjust_mass_step(&mut fm, dt_s).expect("frozen do_adjust_mass_step");
    let new_q = fm.q.clone();
    let new_dq = fm.dq.clone();
    let new_xmstar = fm.xmstar;

    let dom: Vec<usize> = (0..nz).map(|_| 0).collect();
    let rev = revise_q_and_dq(
        &st.dm,
        &st.ln_t,
        &dom,
        delta_m,
        &AdjustMassControls::default(),
    )
    .expect("revise_q_and_dq");
    assert_eq!(rev.k_below_const_q_1based, fm.aux.k_below_const_q);
    assert_eq!(rev.k_b, fm.aux.k_const_mass);
    let max_dm = (0..nz)
        .map(|k| rel_err(rev.dm_target[k], fm.dm[k]))
        .fold(0.0_f64, f64::max);
    let max_dq = (0..nz)
        .map(|k| (rev.dq[k] - fm.dq[k]).abs())
        .fold(0.0_f64, f64::max);
    let max_q = (0..nz)
        .map(|k| (rev.q[k] - fm.q[k]).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_dm <= 1.0e-12, "{label} max_dm={max_dm:e}");
    assert!(max_dq <= 5.0e-14, "{label} max_dq={max_dq:e}");
    assert!(max_q <= 5.0e-14, "{label} max_q={max_q:e}");

    // 2. WindMesh remap mass & per-species conservation (with foreign accreted_x).
    let slot = Arc::new(Mutex::new(None));
    let mut wm = WindMesh::new(false)
        .with_rule(WindMassRule::MesaThreeRegion)
        .with_adjust_record(Some(Arc::clone(&slot)));
    let mut got_st = st.clone();
    let mut work = CostCounters::default();
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut wm,
        &mut got_st,
        delta_m,
        &MassRate {
            mdot,
            accreted_x: acc_x.to_vec(),
            accreted_j: 0.0,
        },
        &mut work,
    )
    .expect("WindMesh change_mass");
    let got_m: f64 = got_st.dm.iter().sum();
    let want_m = old_m + delta_m;
    let m_rel = rel_err(got_m, want_m);
    assert!(m_rel <= 1.0e-13, "{label} mass rel={m_rel:e}");

    let mut max_sp_rel = 0.0_f64;
    for (s, &ax) in acc_x.iter().enumerate() {
        let m_before = species_mass(&st, s);
        let m_after = species_mass(&got_st, s);
        let want = if delta_m > 0.0 {
            m_before + delta_m * ax
        } else {
            m_before + delta_m * st.x.get(s, 0)
        };
        let r = rel_err(m_after, want);
        max_sp_rel = max_sp_rel.max(r);
        assert!(r <= 1.0e-13, "{label} species {s} rel={r:e}");
    }
    if delta_m > 0.0 {
        assert!(
            got_st.x.get(2, 0) > st.x.get(2, 0),
            "{label}: surface he4 must rise with foreign He-rich accretion"
        );
    }

    // 3. Frozen calculate_eps_mdot parity on the adjusted mesh.
    let e_before = vec![1.0e14_f64; nz];
    let e_after = vec![1.05e14_f64; nz];
    let rho: Vec<f64> = st.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
    let t: Vec<f64> = st.ln_t.iter().map(|&v| Exact::exp(v)).collect();
    let peos = vec![1.0e12_f64; nz];
    let cp = vec![1.0e8_f64; nz];
    let grada = vec![0.4_f64; nz];
    let gradt = vec![0.4_f64; nz];

    let outer_frac = rev.frac_sub1[0];
    let mid_frac = rev.frac_sub1[1];
    let inner_frac = rev.frac_sub1[2];

    let te_before =
        total_energy_profile(&st.dm, &st.ln_r, &e_before, None, (0.0, 0.0))
            .expect("te_before");
    let te_after = total_energy_profile(
        &rev.dm_target,
        &st.ln_r,
        &e_after,
        None,
        (0.0, 0.0),
    )
    .expect("te_after");

    let fm_r: Vec<f64> = st.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    fm.q.clone_from(&old_q);
    fm.dq.clone_from(&old_dq);
    fm.xmstar = old_xmstar;
    fm.dm.clone_from(&st.dm);
    fm.m = spyres_next_star::physics::face_masses(&st.dm);
    fm.m_grav.clone_from(&fm.m);
    fm.ln_r.clone_from(&st.ln_r);
    fm.r.clone_from(&fm_r);
    fm.rmid.clone_from(&fm_r);
    fm.energy.clone_from(&e_before);
    let te_before_ref =
        ref_eval_total_energy_profile(&fm).expect("ref te_before");
    let rec_ref = AdjustMassRecord {
        dm_before: st.dm.clone(),
        total_energy_profile_before: te_before_ref,
        outer_frac_sub1: outer_frac,
        mid_frac_sub1: mid_frac,
        inner_frac_sub1: inner_frac,
        k_below_const_q: rev.k_below_const_q_1based,
        k_const_mass: rev.k_const_mass_1based,
    };
    fm.q.clone_from(&new_q);
    fm.dq.clone_from(&new_dq);
    fm.xmstar = new_xmstar;
    fm.dm.clone_from(&rev.dm_target);
    fm.m = spyres_next_star::physics::face_masses(&rev.dm_target);
    fm.m_grav.clone_from(&fm.m);
    fm.ln_r.clone_from(&st.ln_r);
    fm.r.clone_from(&fm_r);
    fm.rmid.clone_from(&fm_r);
    fm.energy.clone_from(&e_after);
    fm.rho.clone_from(&rho);
    fm.t.clone_from(&t);
    fm.peos.clone_from(&peos);
    fm.cp.clone_from(&cp);
    fm.grada.clone_from(&grada);
    fm.gradt.clone_from(&gradt);
    fm.lum.clone_from(&st.lum);
    let te_after_ref =
        ref_eval_total_energy_profile(&fm).expect("ref te_after");
    let max_te_before_rel = (0..nz)
        .map(|k| rel_err(te_before[k], rec_ref.total_energy_profile_before[k]))
        .fold(0.0_f64, f64::max);
    let max_te_after_rel = (0..nz)
        .map(|k| rel_err(te_after[k], te_after_ref[k]))
        .fold(0.0_f64, f64::max);
    let surf_ref =
        ref_calculate_eps_mdot(&mut fm, &rec_ref, dt_s).expect("ref eps_mdot");

    let regions = AdjustMassRegions {
        dm_before: st.dm.clone(),
        total_energy_profile_before: te_before,
        outer_frac_sub1: outer_frac,
        mid_frac_sub1: mid_frac,
        inner_frac_sub1: inner_frac,
        k_below_const_q: rev.k_below_const_q_1based,
        k_const_mass: rev.k_const_mass_1based,
    };
    let out = eval_eps_mdot(&EpsMdotInputs {
        dm_after: &rev.dm_target,
        peos: &peos,
        rho: &rho,
        t: &t,
        cp: &cp,
        grada: &grada,
        gradt: &gradt,
        lum: &st.lum,
        total_energy_profile_after: &te_after,
        regions: &regions,
        mstar_dot: mdot,
        dt: dt_s,
        eps_mdot_factor: 1.0,
        eps_mdot_leak_frac_factor: 1.0,
    })
    .expect("eval_eps_mdot");
    let regions_exact = AdjustMassRegions {
        dm_before: st.dm.clone(),
        total_energy_profile_before: rec_ref
            .total_energy_profile_before
            .clone(),
        outer_frac_sub1: outer_frac,
        mid_frac_sub1: mid_frac,
        inner_frac_sub1: inner_frac,
        k_below_const_q: rev.k_below_const_q_1based,
        k_const_mass: rev.k_const_mass_1based,
    };
    let out_exact_te = eval_eps_mdot(&EpsMdotInputs {
        dm_after: &rev.dm_target,
        peos: &peos,
        rho: &rho,
        t: &t,
        cp: &cp,
        grada: &grada,
        gradt: &gradt,
        lum: &st.lum,
        total_energy_profile_after: &te_after_ref,
        regions: &regions_exact,
        mstar_dot: mdot,
        dt: dt_s,
        eps_mdot_factor: 1.0,
        eps_mdot_leak_frac_factor: 1.0,
    })
    .expect("eval_eps_mdot exact te");
    let mut worst_k = 0usize;
    let mut max_eps_rel = 0.0_f64;
    let mut max_eps_exact_te_rel = 0.0_f64;
    for k in 0..nz {
        let r = rel_err(out.eps_mdot[k], fm.eps_mdot[k]);
        if r > max_eps_rel {
            max_eps_rel = r;
            worst_k = k;
        }
        max_eps_exact_te_rel = max_eps_exact_te_rel
            .max(rel_err(out_exact_te.eps_mdot[k], fm.eps_mdot[k]));
    }
    let ac_rel =
        rel_err(out.mdot_acoustic_surface, surf_ref.mdot_acoustic_surface);
    let ad_rel =
        rel_err(out.mdot_adiabatic_surface, surf_ref.mdot_adiabatic_surface);
    eprintln!(
        "PARITY {label}: kA={} kB={} max_dm_rel={max_dm:.3e} max_dq_abs={max_dq:.3e} max_q_abs={max_q:.3e} mass_rel={m_rel:.3e} max_sp_rel={max_sp_rel:.3e} te_b={max_te_before_rel:.3e} te_a={max_te_after_rel:.3e} max_eps_rel={max_eps_rel:.3e} max_eps_exact_te_rel={max_eps_exact_te_rel:.3e} worst_k={worst_k} ac_rel={ac_rel:.3e} ad_rel={ad_rel:.3e}",
        rev.k_below_const_q_1based, rev.k_const_mass_1based
    );
    assert!(
        max_te_before_rel <= 1.0e-15,
        "{label} max_te_before_rel={max_te_before_rel:e}"
    );
    assert!(
        max_te_after_rel <= 1.0e-15,
        "{label} max_te_after_rel={max_te_after_rel:e}"
    );
    assert!(
        max_eps_exact_te_rel <= 1.0e-13,
        "{label} max_eps_exact_te_rel={max_eps_exact_te_rel:e}"
    );
    assert!(ac_rel <= 1.0e-13, "{label} ac_rel={ac_rel:e}");
    assert!(ad_rel <= 1.0e-13, "{label} ad_rel={ad_rel:e}");
}

#[test]
fn frozen_parity_mdot_gain_foreign_accreted_x_and_loss() {
    check_frozen_parity_case("gain_foreign_he", 1.0e-5);
    check_frozen_parity_case("loss", -1.0e-5);
}

#[test]
fn local_work_eps_mdot_matches_dedt_on_one_mass_loss_step() {
    let dt = 1.0e2 * SECYER;
    let run_one = |energy_form: spyres_next_star::physics::EnergyForm,
                   time_centered: bool,
                   eps_mdot_factor: f64| {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.external_mass_change = true;
        cfg.wind_mass_rule = WindMassRule::MesaThreeRegion;
        cfg.energy_form = energy_form;
        cfg.time_centered_local_work = time_centered;
        cfg.eps_mdot_factor = eps_mdot_factor;
        cfg.winds.mass_change = -1.0e-5;
        cfg.schedule = vec![dt];
        let micro = Micro::new(&cfg).expect("microphysics");
        let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
        let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
        start.dt = dt;
        let prev = start.clone();
        let mut comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        comps.physics.neu_start_shared =
            Some(Arc::clone(&micro.neu_start_shared));
        let eps_out = comps.physics.eps_mdot_out.clone();
        let nucls = nuclides(&species_of_net(&cfg.net_name).expect("nuclides"));
        let ns = start.x.n_species();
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
        let mut acc_x = vec![0.0_f64; ns];
        acc_x[0] = 1.0;
        eng.set_mass_rate(Some(MassRate {
            mdot: -1.0e-5 * M_SUN / SECYER,
            accreted_x: acc_x,
            accreted_j: 0.0,
        }))
        .expect("set_mass_rate");
        let outcome = eng.step().expect("step");
        let eps = eps_out
            .map(|slot| slot.lock().expect("lock").clone().expect("eps_mdot"));
        let _ = outcome;
        (eps, prev, eng.state().clone(), micro)
    };
    let (dedt, prev_dedt, cur_dedt, micro_dedt) = run_one(
        spyres_next_star::physics::EnergyForm::TotalEnergy,
        false,
        1.0,
    );
    let dedt = dedt.expect("dedt eps_mdot");
    let (lw_be, prev_be, cur_be, micro_be) =
        run_one(spyres_next_star::physics::EnergyForm::LocalWork, false, 1.0);
    let lw_be = lw_be.expect("lw_be eps_mdot");
    let (lw_tc, prev_tc, cur_tc, micro_tc) =
        run_one(spyres_next_star::physics::EnergyForm::LocalWork, true, 1.0);
    let lw_tc = lw_tc.expect("lw_tc eps_mdot");
    let (_, prev_off, cur_tc_off, micro_off) =
        run_one(spyres_next_star::physics::EnergyForm::LocalWork, true, 0.0);

    assert!(
        dedt.eps_mdot.iter().any(|&v| v.abs() > 0.0),
        "expected nonzero eps_mdot on mass-loss step"
    );
    for (label, got) in [("LocalWork BE", &lw_be), ("LocalWork TC", &lw_tc)] {
        assert_eq!(got.eps_mdot.len(), dedt.eps_mdot.len(), "{label} len");
        let max_rel = got
            .eps_mdot
            .iter()
            .zip(&dedt.eps_mdot)
            .map(|(&a, &b)| rel_err(a, b))
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel == 0.0,
            "{label} eps_mdot must match TotalEnergy bit-for-bit on the first \
             step (identical post-adjust start), got max_rel={max_rel:e}"
        );
    }

    // 1. Converged state must see `eps_mdot` in the luminosity row.
    let max_dlum_rel = cur_tc
        .lum
        .iter()
        .zip(&cur_tc_off.lum)
        .map(|(&a, &b)| rel_err(a, b))
        .fold(0.0_f64, f64::max);
    let max_dln_t = cur_tc
        .ln_t
        .iter()
        .zip(&cur_tc_off.ln_t)
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    eprintln!(
        "LW_TC eps_mdot=1 vs 0: max_dlum_rel={max_dlum_rel:.3e} \
         max_dln_t={max_dln_t:.3e}"
    );
    assert!(
        max_dlum_rel > 1.0e-6 || max_dln_t > 1.0e-6,
        "LocalWork TC converged state unchanged by eps_mdot_factor: \
         max_dlum_rel={max_dlum_rel:e} max_dln_t={max_dln_t:e}"
    );

    // 2. Compare energy balance across TotalEnergy, LocalWork BE, LocalWork TC
    // (eps_mdot = 1.0) and LocalWork TC (eps_mdot = 0.0).
    let check_bal = |label: &str,
                     prev: &State,
                     cur: &State,
                     micro: &Micro,
                     em: Option<
        &spyres_next_star::physics::EpsMdotStepData,
    >| {
        let (d_prev, _) = micro.evaluate(prev).expect("eval prev");
        let cur_eval = micro.evaluate(cur).expect("eval cur");
        let mut ledger = None;
        let (_err, cons, l_surf) = micro
            .energy_balance_with(
                prev,
                &d_prev,
                cur,
                &cur_eval,
                None,
                cur.dt,
                false,
                None,
                em,
                None,
                &mut ledger,
            )
            .expect("energy_balance_with");
        let cons_rel = cons.abs() / l_surf.abs().max(1.0);
        eprintln!(
            "BAL {label}: cons={cons:.3e} l_surf={l_surf:.3e} cons_rel={cons_rel:.3e}"
        );
        cons_rel
    };
    let _ =
        check_bal("dedt_m1", &prev_dedt, &cur_dedt, &micro_dedt, Some(&dedt));
    let _ = check_bal("lw_be_m1", &prev_be, &cur_be, &micro_be, Some(&lw_be));
    let cons_rel =
        check_bal("lw_tc_m1", &prev_tc, &cur_tc, &micro_tc, Some(&lw_tc));
    let _ = check_bal("lw_tc_m0", &prev_off, &cur_tc_off, &micro_off, None);
    assert!(
        cons_rel <= 1.0e-6,
        "LocalWork TC mass-loss energy balance did not close: cons_rel={cons_rel:e}"
    );
}
