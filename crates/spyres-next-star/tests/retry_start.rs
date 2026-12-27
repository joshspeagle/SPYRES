// SPDX-License-Identifier: GPL-3.0-or-later
//! A rejected try leaves no trace (`#2225`): a retry starts from the
//! microphysics and products the step started with, so a step taken after
//! a rejected try has the bits of the same step taken directly.

use std::sync::Arc;

use spyres_const::{MixingType, SECYER};
use spyres_next_engine::engine::{Prepared, StepPlan, TryResult, TryVerdict};
use spyres_next_engine::error::RetryCause;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_engine::state::State;
use spyres_next_engine::Engine;
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls,
};

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The frozen 16 Msun ZAMS model with the 30 cells outside its core at
/// `X = 0.8`: radiative alone, convective once mixed into the core, so
/// that the core grows over them, as this crate's state.
fn start() -> State {
    let ctrl = StarControls {
        initial_mass: 16.0,
        zbase: 0.02,
        ..StarControls::default()
    };
    let mut m = load_zams_model(ctrl, StarJobControls::default())
        .expect("16 Msun ZAMS");
    set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    let (nz, sp) = (m.nz, m.species);
    let ih = m.iso_names.iter().position(|n| n == "h1").expect("h1");
    let ihe = m.iso_names.iter().position(|n| n == "he4").expect("he4");
    let conv = |m: &spyres_star::StarModel, k: usize| {
        m.mixing_type[k] == MixingType::ConvectiveMixing
    };
    let zams = m.xa.clone();
    let mut last = 0;
    for _ in 0..8 {
        let core_top = (0..nz).rev().find(|&k| !conv(&m, k)).expect("core") + 1;
        if core_top == last {
            break;
        }
        last = core_top;
        m.xa.copy_from_slice(&zams);
        for k in core_top - 30..core_top {
            let dx = m.xa[k * sp + ih] - 0.8;
            m.xa[k * sp + ih] = 0.8;
            m.xa[k * sp + ihe] += dx;
        }
        set_hydro_vars(&mut m, false, false).expect("set_hydro_vars");
    }
    let names = Species::of_net_name("basic.net")
        .expect("basic.net")
        .names()
        .to_vec();
    let mut x = SpeciesMajor::zeros(names.len(), nz);
    for (s, name) in names.iter().enumerate() {
        assert_eq!(&m.iso_names[s], name, "species order");
        for k in 0..nz {
            x.set(s, k, m.xa[k * sp + s]);
        }
    }
    State {
        dm: m.dm[..nz].to_vec(),
        ln_rho: m.lnd[..nz].to_vec(),
        ln_t: m.ln_t[..nz].to_vec(),
        ln_r: m.ln_r[..nz].to_vec(),
        lum: m.lum[..nz].to_vec(),
        x,
        dt: 1e3 * SECYER,
        ..State::default()
    }
}

/// [`start`] under the default convection without predictive mixing, in
/// the local-work energy form or MESA's dedt form.
fn engine(dedt: bool) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    if dedt {
        cfg.start_energy = spyres_next_star::recipe::StartEnergy::Held;
        cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
        cfg.time_centered_local_work = false;
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start(),
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    e
}

fn bits(s: &State) -> Vec<u64> {
    let mut out = Vec::new();
    for v in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        out.extend(v.iter().map(|x| x.to_bits()));
    }
    for sp in 0..s.x.n_species() {
        out.extend(s.x.species(sp).iter().map(|x| x.to_bits()));
    }
    out.extend([s.age.to_bits(), s.dt.to_bits(), s.model_number]);
    for f in &s.fields {
        out.extend(f.values.iter().map(|x| x.to_bits()));
    }
    out
}

fn ready(p: Prepared) -> StepPlan {
    match p {
        Prepared::Ready(plan) => plan,
        Prepared::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

/// One step at half the engine's proposed step, taken directly or after
/// a rejected try at the proposed step; returns the step taken (s).
fn step_of(e: &mut StarEngine, rejected_first: bool) -> f64 {
    let mut p = ready(e.prepare_step().unwrap());
    let dt = 0.5 * p.dt();
    if rejected_first {
        let _ = e.try_step(&mut p).unwrap();
        e.roll_back(
            &mut p,
            dt,
            RetryCause::Budget {
                limiting: None,
                ratio: 2.0,
            },
        )
        .unwrap();
    } else {
        e.lower_plan_dt(&mut p, dt).unwrap();
    }
    assert_eq!(p.dt().to_bits(), dt.to_bits());
    let terms = match e.try_step(&mut p).unwrap() {
        TryResult::Finished(t) => t,
        TryResult::Retry { dt, cause } => panic!("retry at {dt}: {cause:?}"),
    };
    match e.assess_try(&mut p, &terms).unwrap() {
        TryVerdict::Accept(a) => {
            e.commit(p, a).unwrap();
        }
        TryVerdict::Retry { dt, cause } => panic!("retry at {dt}: {cause:?}"),
    }
    dt
}

/// Five steps, each at half the engine's proposed step: taken directly, or
/// after a rejected try at the proposed step. Both runs keep the same bits
/// at every step, in both energy forms.
#[test]
fn a_step_after_a_rejected_try_has_the_bits_of_the_step_taken_directly() {
    for dedt in [false, true] {
        let mut direct = engine(dedt);
        let mut retried = engine(dedt);
        for n in 0..5 {
            let a = step_of(&mut direct, false);
            let b = step_of(&mut retried, true);
            assert_eq!(a.to_bits(), b.to_bits(), "dedt {dedt}: step {n}");
            assert_eq!(
                bits(retried.state()),
                bits(direct.state()),
                "dedt {dedt}: step {n}"
            );
        }
    }
}
