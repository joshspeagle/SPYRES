// SPDX-License-Identifier: GPL-3.0-or-later
//! The Newton target holds each step's energy balance (`#2225`).
//!
//! Each structure solve stops when its estimated remaining correction is
//! a tenth of `newton_target` (weighted: `ln rho`, `ln T`, `ln r` absolute,
//! `L` relative). The energy rows are smooth in the unknowns, so the
//! energy error a solve leaves is at least proportional to the correction
//! it leaves: a target 100 times tighter must cut the part of the error
//! set by the solve 100 times or more. Part of the error is not set by
//! the solve (rounding in the balance of nearly cancelling terms, about
//! `3e-15` here at `1e-7`), so the bound asks only for a factor 10.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::recipe::CorrectorPass;
use spyres_next_star::run::{evolve, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 10;

fn config() -> StarConfig {
    StarConfig::new("basic.net", 0.02, 1.89)
}

fn run(newton_target: f64) -> RunOutput {
    let mut cfg = config();
    cfg.newton_target = newton_target;
    // The property of one solve: the default second pass (`#2226`) starts
    // from a converged structure, so both targets end at rounding (2e-15).
    cfg.corrector = CorrectorPass::Off;
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

/// `sum |dt * conservative error|` over the steps, over `|E_total|` at
/// the end (the run record's energy ratio).
fn energy_ratio(o: &RunOutput) -> f64 {
    let sum: f64 = o
        .steps
        .iter()
        .map(|r| (r.dt * r.energy.expect("checked").1).abs())
        .sum();
    sum / o.steps.last().expect("steps").total_energy.abs()
}

#[test]
fn the_default_newton_target_cuts_the_energy_error_tenfold_against_1e_4() {
    let target = config().newton_target;
    assert_eq!(target, 1e-6);
    let (loose, tight) = (energy_ratio(&run(1e-4)), energy_ratio(&run(target)));
    eprintln!("energy ratio: 1e-4 {loose:.3e}, default {tight:.3e}");
    assert!(
        tight.is_finite() && tight <= 0.1 * loose,
        "{loose:e} {tight:e}"
    );
}
