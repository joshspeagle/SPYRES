// SPDX-License-Identifier: GPL-3.0-or-later
//! Overshooting of a hydrogen core whose edge lies inside a cell
//! (`spyres_next_star::edge`), in a short run.
//!
//! A parameter set that adds nothing (`overshoot_scheme = 'none'`) leaves the
//! run bit for bit, with the edge on; an exponential one does not.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::overshoot::{
    BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
};
use spyres_next_star::run::{evolve, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 8;

fn run(scheme: Option<Scheme>) -> RunOutput {
    let toy = ToyConfig::baseline(5.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    cfg.enable_core_edge();
    cfg.overshoot.sets.extend(scheme.map(|scheme| OvershootSet {
        scheme,
        zone_type: ZoneType::Any,
        zone_loc: ZoneLoc::Any,
        bdy_loc: BdyLoc::Any,
        f: 0.014,
        f0: 0.004,
        d0: 0.0,
        delta0: 1.0,
    }));
    let out =
        evolve::<Exact>(&cfg, start, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

/// Structure and composition of the final state, as bits.
fn bits(out: &RunOutput) -> Vec<u64> {
    let s = &out.final_state;
    let mut v: Vec<u64> = [&s.dm, &s.ln_t, &s.ln_rho, &s.ln_r, &s.lum]
        .iter()
        .flat_map(|c| c.iter().map(|x| x.to_bits()))
        .collect();
    for i in 0..s.x.n_species() {
        v.extend(s.x.species(i).iter().map(|x| x.to_bits()));
    }
    v
}

#[test]
fn overshooting_that_adds_nothing_leaves_the_edge_run_bit_for_bit() {
    let (none, off) = (run(None), run(Some(Scheme::None)));
    assert!(bits(&none) == bits(&off), "the runs differ");
    // Not empty: the exponential scheme on the same star changes it.
    let on = run(Some(Scheme::Exponential));
    assert!(bits(&none) != bits(&on), "overshooting did nothing");
}
