// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective premixing as a stage of the try (`#2225`): it changes the
//! step when on, and a rejected try leaves no trace of it.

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
use spyres_next_star::physics::EnergyForm;
use spyres_next_star::premix::PremixSettings;
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_star::{
    load_zams_model, set_hydro_vars, StarControls, StarJobControls,
};

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The frozen 16 Msun ZAMS model with the 30 cells outside its core at
/// `X = 0.8`: radiative alone, convective once mixed into the core, so
/// that premixing grows the core over them (as in `premix_oracle`), as
/// this crate's state.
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
/// MESA's dedt energy form, premixing on or off.
fn engine(premix: bool) -> StarEngine {
    engine_with(premix, EnergyForm::TotalEnergy)
}

/// [`engine`] with the energy equation written as `form`.
fn engine_with(premix: bool, form: EnergyForm) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    // MESA's premixing and predictive mixing exclude each other; this
    // crate's default runs predictive mixing.
    cfg.predictive.sets.clear();
    // Premixing runs only with MESA's dedt energy form.
    cfg.start_energy = spyres_next_star::recipe::StartEnergy::Held;
    cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    cfg.time_centered_local_work = false;
    cfg.premix = premix.then_some(PremixSettings {
        heating: true,
        lazy: true,
    });
    cfg.energy_form = form;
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

#[test]
fn premixing_changes_the_steps_of_a_star_with_a_convective_core() {
    let mut on = engine(true);
    let mut off = engine(false);
    step_of(&mut on, false);
    step_of(&mut off, false);
    // The band joins the core: its hydrogen rises from 0.8 to the core's.
    let h = |e: &StarEngine| e.state().x.species(0).to_vec();
    let (hon, hoff) = (h(&on), h(&off));
    let moved = (0..hon.len())
        .filter(|&k| (hon[k] - hoff[k]).abs() > 1e-3)
        .count();
    assert!(moved >= 30, "premixing moved hydrogen in {moved} cells");
}

/// A try rejected after premixing, then a try of half its step, gives the
/// bits of starting with the half step, with premixing on and off, at the
/// first step (premixing absorbs about 800 cells in both tries).
///
/// From the second step on the two differ by round-off with premixing off
/// as well (`ln rho` by up to 1.1e-10 relative at the second step), from
/// engine state outside premixing that this test does not cover.
#[test]
fn a_rejected_try_leaves_no_trace_of_premixing() {
    for premix in [false, true] {
        let mut direct = engine(premix);
        let mut retried = engine(premix);
        let a = step_of(&mut direct, false);
        let b = step_of(&mut retried, true);
        assert_eq!(a.to_bits(), b.to_bits(), "premix {premix}");
        assert_eq!(
            bits(retried.state()),
            bits(direct.state()),
            "premix {premix}"
        );
    }
}

#[test]
fn premixing_with_the_local_work_energy_form_is_refused_by_name() {
    let mut e = engine_with(true, EnergyForm::LocalWork);
    let mut p = ready(e.prepare_step().unwrap());
    let err = e.try_step(&mut p).err().expect("a refusal");
    assert!(err.to_string().contains("EnergyForm::LocalWork"), "{err}");
}
