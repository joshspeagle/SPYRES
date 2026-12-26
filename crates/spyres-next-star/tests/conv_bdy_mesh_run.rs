// SPDX-License-Identifier: GPL-3.0-or-later
//! The remesher's `convective_bdy` mesh function in a run (`#2225`): the
//! toy's 1.5 Msun ZAMS model with the remesher on, stepped alike with the
//! function off (the default) and on with a large weight; with it on the
//! plan resolves the convective core's boundary with more cells, and the
//! setting shows in [`StarConfig::settings`].

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::remesh::ConvBdyFunction;
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn config(conv_bdy: Option<ConvBdyFunction>) -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.mesh_conv_bdy = conv_bdy;
    cfg
}

fn engine(cfg: &StarConfig) -> StarEngine {
    let micro = Micro::new(cfg).expect("microphysics");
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

fn run(cfg: &StarConfig, steps: usize) -> usize {
    let mut e = engine(cfg);
    for _ in 0..steps {
        match e.step().expect("step") {
            StepOutcome::Accepted { .. } => {}
            StepOutcome::Terminated { reason } => panic!("{reason}"),
        }
    }
    e.state().n_zones()
}

#[test]
fn the_convective_bdy_function_adds_cells_at_the_core_boundary() {
    let f = ConvBdyFunction {
        weight: 100.0,
        dq_limit: 0.0,
        min_dt_yrs: 1e-3,
    };
    let on = config(Some(f));
    let shown = on.settings();
    assert!(
        shown
            .iter()
            .any(|(k, v)| *k == "mesh_conv_bdy" && v.contains("100.0")),
        "{shown:?}"
    );
    let n_off = run(&config(None), 6);
    let n_on = run(&on, 6);
    assert!(
        n_on > n_off,
        "cells with the function {n_on}, without {n_off}"
    );
}
