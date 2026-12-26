// SPDX-License-Identifier: GPL-3.0-or-later
//! The first step of a run from a saved or new model is not remeshed
//! (`#2225`): MESA sets `doing_first_model_of_run` when it loads or builds
//! the model (`star/private/init.f90:921, 1120`), skips `do_mesh` while it
//! is set (`evolve.f90:1883`) and clears it when that step finishes
//! (`evolve.f90:2366`). A start taken later in a run is remeshed as any
//! step ([`StarConfig::first_model_of_run`] `false`, the default).
//!
//! The toy's 1.5 Msun ZAMS model with the remesher on remeshes its first
//! step when the flag is off (checked, so the test is not vacuous); with
//! the flag on, the first step has no remeshed start and keeps every
//! cell, and the next step remeshes as usual.

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn engine(first_model_of_run: bool) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.first_model_of_run = first_model_of_run;
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 5e5 * YEAR;
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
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
    e
}

fn accept(e: &mut StarEngine) {
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        StepOutcome::Terminated { reason } => panic!("{reason}"),
    }
}

#[test]
fn a_run_from_a_model_keeps_its_mesh_through_the_first_step_only() {
    // Off: the first step is remeshed (the precondition).
    let mut off = engine(false);
    let n0 = off.state().n_zones();
    accept(&mut off);
    let (remeshed, _) = off
        .remeshed_start()
        .expect("with the flag off the first step is remeshed");
    assert_ne!(remeshed.n_zones(), n0, "the first plan changes the cells");

    // On: the first step keeps the model's cells, bit for bit.
    let mut on = engine(true);
    let start_dm = on.state().dm.clone();
    accept(&mut on);
    assert!(on.remeshed_start().is_none(), "no remesh before step one");
    assert_eq!(on.state().n_zones(), n0, "step one keeps every cell");
    assert_eq!(on.state().dm, start_dm, "and every cell mass");

    // The flag clears: a later step is remeshed.
    for _ in 0..40 {
        accept(&mut on);
        if on.remeshed_start().is_some() {
            return;
        }
    }
    panic!("no step in 40 after the first was remeshed");
}
