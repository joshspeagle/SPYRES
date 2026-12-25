// SPDX-License-Identifier: GPL-3.0-or-later
//! The response corrector of the split composition solve (`#2226`,
//! [`spyres_next_star::response`]).
//!
//! Its refusal under error control and its stop where the schedule ends.

use std::path::Path;

use spyres_next_engine::state::State;
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::recipe::CorrectorPass;
use spyres_next_star::response::ResponseCorrector;
use spyres_next_star::run::{evolve, load_start};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// The captured model 1 of `SPYRES_STAR_START` when set; otherwise the
/// toy's relaxed 1.5 Msun ZAMS model at a coarser mesh taken through one
/// `1e6` yr step of this star, so it holds this star's microphysics (as in
/// the restart tests), with a next step of `4.8e4` yr.
fn start() -> State {
    std::env::var("SPYRES_STAR_START").map_or_else(
        |_| {
            let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
            let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
            s.dt = 1e6 * YEAR;
            let cfg = StarConfig::new("basic.net", 0.02, 1.89);
            let out =
                evolve::<Exact>(&cfg, s, 0.0, 1, |_, _, _| {}).expect("run");
            let mut s = out.final_state;
            s.dt = 4.8e4 * YEAR;
            s
        },
        |dir| load_start(Path::new(&dir), 1).expect("capture"),
    )
}

#[test]
fn the_response_corrector_is_refused_under_error_control() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.corrector = CorrectorPass::Response(ResponseCorrector::default());
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let e = cfg.engine_settings(species.clone()).expect_err("refused");
    assert!(e.to_string().contains("error control"), "{e}");
    cfg.schedule = vec![1e3 * YEAR];
    assert!(cfg.engine_settings(species.clone()).is_ok());
    cfg.coupled_composition = false;
    let e = cfg.engine_settings(species.clone()).expect_err("refused");
    assert!(e.to_string().contains("coupled"), "{e}");
    cfg.coupled_composition = true;
    cfg.passes = 3;
    let e = cfg.engine_settings(species).expect_err("refused");
    assert!(e.to_string().contains("two passes"), "{e}");
}

#[test]
fn a_run_with_the_response_corrector_stops_where_its_schedule_ends() {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.corrector = CorrectorPass::Response(ResponseCorrector::default());
    let s = start();
    cfg.schedule = vec![s.dt; 3];
    let out = evolve::<Exact>(&cfg, s, 0.0, 10, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len(), 3, "{}", out.stop);
    assert!(out.stop.contains("schedule ended"), "{}", out.stop);
}
