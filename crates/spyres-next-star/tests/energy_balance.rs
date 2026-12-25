// SPDX-License-Identifier: GPL-3.0-or-later
//! The energy check with remeshing (`#2225`).
//!
//! A step that begins with a remesh is balanced from the remapped state,
//! with the microphysics the engine held for it; the remap itself gets its
//! own balance of internal and gravitational energy, mass and species over
//! the cells it changed. A fault in one place lands in its own number:
//! - the structure's nuclear heating off by `1e-4` shows in the steps'
//!   balance and leaves the remaps' alone;
//! - `ln T` of a remapped cell off by `1e-6` after the energy solve, or the
//!   plan's energy target off by `1e-6` (the old cells are evaluated afresh
//!   for the balance, independently of the plan), shows in
//!   the remaps' balance and leaves the steps' alone.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::rowmicro::RowMicro;
use spyres_next_star::run::{evolve, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 10;

fn run(fault: impl Fn(&mut StarConfig)) -> RunOutput {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.row_micro = RowMicro::Fresh;
    fault(&mut cfg);
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

/// Energy radiated over the run (erg).
fn radiated(o: &RunOutput) -> f64 {
    o.steps
        .iter()
        .map(|r| r.dt * r.energy.expect("checked").2)
        .sum()
}

/// Largest `|dt * error|` of a step's conservative balance over the
/// energy radiated in the run.
fn step_error(o: &RunOutput) -> f64 {
    let rad = radiated(o);
    o.steps
        .iter()
        .map(|r| (r.dt * r.energy.expect("checked").1).abs() / rad)
        .fold(0.0, f64::max)
}

/// Largest internal-energy change of a remap over the energy radiated.
fn remap_error(o: &RunOutput) -> f64 {
    let rad = radiated(o);
    o.steps
        .iter()
        .filter_map(|r| r.remap)
        .map(|b| b.d_e_int.abs() / rad)
        .fold(0.0, f64::max)
}

#[test]
fn every_step_is_balanced_also_those_that_begin_with_a_remesh() {
    let o = run(|_| {});
    let remaps = o.steps.iter().filter(|r| r.remap.is_some()).count();
    assert!(remaps > 0, "no remesh: the check is empty");
    for r in &o.steps {
        let e = r.energy.expect("checked");
        assert!(e.1.is_finite(), "model {} not measured", r.model);
    }
    for b in o.steps.iter().filter_map(|r| r.remap) {
        assert!(b.d_mass.abs() < 1e-13, "mass {:e}", b.d_mass);
        assert!(b.d_species < 1e-13, "species {:e}", b.d_species);
    }
}

#[test]
fn a_fault_in_the_structure_heating_lands_in_the_steps_balance_only() {
    let clean = run(|_| {});
    let fault = run(|c| c.structure_eps_nuc_factor = 1.0 + 1e-4);
    let (s0, s1) = (step_error(&clean), step_error(&fault));
    let (r0, r1) = (remap_error(&clean), remap_error(&fault));
    eprintln!("steps {s0:.3e} -> {s1:.3e}; remaps {r0:.3e} -> {r1:.3e}");
    assert!(s1 > 100.0 * s0, "steps {s0:e} -> {s1:e}");
    assert!(r1 < 10.0 * r0.max(1e-15), "remaps {r0:e} -> {r1:e}");
}

#[test]
fn a_fault_in_a_remapped_cells_temperature_lands_in_the_remaps_balance_only() {
    let clean = run(|_| {});
    let fault = run(|c| c.remap_ln_t_fault = 1e-6);
    let (s0, s1) = (step_error(&clean), step_error(&fault));
    let (r0, r1) = (remap_error(&clean), remap_error(&fault));
    eprintln!("steps {s0:.3e} -> {s1:.3e}; remaps {r0:.3e} -> {r1:.3e}");
    assert!(r1 > 100.0 * r0.max(1e-15), "remaps {r0:e} -> {r1:e}");
    assert!(s1 < 10.0 * s0, "steps {s0:e} -> {s1:e}");
}

#[test]
fn a_wrong_energy_target_in_the_plan_lands_in_the_remaps_balance_only() {
    let clean = run(|_| {});
    let fault = run(|c| c.plan_e_fault = 1e-6);
    let (s0, s1) = (step_error(&clean), step_error(&fault));
    let (r0, r1) = (remap_error(&clean), remap_error(&fault));
    eprintln!("steps {s0:.3e} -> {s1:.3e}; remaps {r0:.3e} -> {r1:.3e}");
    assert!(r1 > 100.0 * r0.max(1e-15), "remaps {r0:e} -> {r1:e}");
    assert!(s1 < 10.0 * s0, "steps {s0:e} -> {s1:e}");
    // The part of the target: the planted error itself.
    let target: f64 = fault
        .steps
        .iter()
        .filter_map(|r| r.remap)
        .map(|b| b.d_e_target.abs())
        .fold(0.0, f64::max);
    assert!(target > 0.0, "target part {target:e}");
}
