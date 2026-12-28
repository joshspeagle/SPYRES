// SPDX-License-Identifier: GPL-3.0-or-later
//! Regression tests for [`StarConfig::resolve_core_edge`] with
//! [`CoreEdgeUse::WhereItApplies`] across post-resolution config clones.
//!
//! Covers both outcomes:
//! - A rotating config resolved once (`WhereItApplies` -> `Off`) stays valid
//!   and completes an accepted step when cloned with `rotation = None` (as a
//!   pre-rotation evolution leg does).
//! - An unblocked config resolved to on (`core_edge == true`) stays valid and
//!   completes an accepted step when cloned.

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::recipe::CoreEdgeUse;
use spyres_next_star::rotation::StructureRotation;
use spyres_next_star::rotation_mass::JLostControls;
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn start_state() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1.0e5 * YEAR;
    start
}

fn build_engine(cfg: &StarConfig, micro: &Micro, start: State) -> StarEngine {
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        ),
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

#[test]
fn resolved_off_by_rotation_clone_without_rotation_runs_one_step() {
    let mut cfg = StarConfig {
        core_edge_use: CoreEdgeUse::WhereItApplies,
        rotation: Some((
            StructureRotation::default(),
            JLostControls::default(),
        )),
        ..StarConfig::new("basic.net", 0.02, 1.89)
    };
    cfg.predictive.sets.clear();
    let line = cfg.resolve_core_edge();
    assert!(line.expect("run line").contains("off for the whole run"));
    assert!(!cfg.core_edge);
    assert_eq!(cfg.core_edge_use, CoreEdgeUse::Off);
    assert!(cfg.validate_core_edge().is_ok());

    let mut pre_rot = cfg.clone();
    pre_rot.rotation = None;
    assert_eq!(pre_rot.core_edge_use, CoreEdgeUse::Off);
    assert!(pre_rot.validate_core_edge().is_ok());

    let micro = Micro::new(&pre_rot).expect("micro");
    let mut e = build_engine(&pre_rot, &micro, start_state());
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        other => panic!("expected accepted step, got {other:?}"),
    }
}

#[test]
fn resolved_on_clone_validates_and_runs_one_step() {
    let mut cfg = StarConfig {
        core_edge_use: CoreEdgeUse::WhereItApplies,
        ..StarConfig::new("basic.net", 0.02, 1.89)
    };
    cfg.predictive.sets.clear();
    let line = cfg.resolve_core_edge();
    assert!(line
        .expect("run line")
        .contains("core edge where it applies: on"));
    assert!(cfg.core_edge);
    assert!(cfg.validate_core_edge().is_ok());

    let copy = cfg.clone();
    assert!(copy.core_edge);
    assert!(copy.validate_core_edge().is_ok());

    let micro = Micro::new(&copy).expect("micro");
    let mut e = build_engine(&copy, &micro, start_state());
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        other => panic!("expected accepted step, got {other:?}"),
    }
}
