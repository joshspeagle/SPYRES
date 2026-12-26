// SPDX-License-Identifier: GPL-3.0-or-later
//! The alpha rule sees the remeshed start state (`#2225`): MESA sets the
//! mixing information, `alpha_mlt` with it, on the model after the remesh
//! of the step (`evolve.f90:569-632`, `hydro_vars.f90:571-573`).
//!
//! The toy's 1.5 Msun ZAMS model runs with the remesher on until a step
//! begins with a remesh that changes the number of cells. The rule records
//! the cell count and the hydrogen profile of each state it sees; the
//! state it sees for that step must be the engine's remeshed start
//! ([`spyres_next_engine::Engine::remeshed_start`]) in both, and not the
//! state before the remesh.

use std::sync::{Arc, Mutex};

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{AlphaRule, AlphaView};
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The cell count and `X(h1)` bits of each state the rule saw.
type Seen = Arc<Mutex<Vec<(usize, Vec<u64>)>>>;

fn profile(s: &State, h1: usize) -> (usize, Vec<u64>) {
    (
        s.n_zones(),
        (0..s.n_zones()).map(|k| s.x.get(h1, k).to_bits()).collect(),
    )
}

fn engine(seen: &Seen) -> (StarEngine, usize) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    let micro = Micro::new(&cfg).expect("microphysics");
    let h1 = micro.net.species.h1;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 5e5 * YEAR;
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let rec = Arc::clone(seen);
    let rule: AlphaRule = Arc::new(move |v: &AlphaView<'_>| {
        rec.lock()
            .expect("lock")
            .push(profile(v.state, v.species.h1));
        Ok(None)
    });
    spyres_next_star::alpha_mlt::install(
        &mut comps,
        rule,
        Arc::clone(&micro.net.species),
        cfg.conv.alpha,
    );
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    e.set_composition_sensitivity(
        cfg.composition_sensitivity()
            .expect("composition sensitivity"),
    )
    .expect("composition sensitivity");
    (e, h1)
}

#[test]
fn the_rule_sees_the_remeshed_start_state_of_a_step() {
    let seen: Seen = Arc::default();
    let (mut e, h1) = engine(&seen);
    for step in 0..40 {
        let before = profile(e.state(), h1);
        seen.lock().expect("lock").clear();
        match e.step().expect("step") {
            StepOutcome::Accepted { .. } => {}
            StepOutcome::Terminated { reason } => panic!("{reason}"),
        }
        let Some((remeshed, _)) = e.remeshed_start() else {
            continue;
        };
        let remeshed = profile(remeshed, h1);
        if remeshed.0 == before.0 {
            continue;
        }
        let views = seen.lock().expect("lock").clone();
        println!(
            "step {step}: {} cells before, {} after the remesh; {} views",
            before.0,
            remeshed.0,
            views.len()
        );
        assert!(!views.is_empty(), "the rule ran");
        // No wind: every try of the step starts from the remeshed state.
        for v in &views {
            assert_eq!(v.0, remeshed.0, "cell count of the remeshed state");
            assert!(*v == remeshed, "the remeshed hydrogen profile");
        }
        assert_eq!(
            e.state().n_zones(),
            remeshed.0,
            "the step was solved on the remeshed mesh"
        );
        return;
    }
    panic!("no step in 40 changed the number of cells");
}
