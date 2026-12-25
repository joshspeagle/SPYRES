// SPDX-License-Identifier: GPL-3.0-or-later
//! The corrector's splitting estimate at a convective boundary (`#2225`).
//!
//! Two burning cells of different hydrogen, coupled by one face. The
//! corrector pass restarts from the step's start composition with the
//! rates at the solved structure, here `ln T` moved by an amount
//! proportional to `dt`. With the first pass's face coefficient held (the
//! default with the corrector, as MESA holds the start-of-step `D`), the
//! estimate falls with `dt`. With the face mixed in the first pass and not
//! in the second (the coefficient re-evaluated at the solved structure,
//! where the boundary moved), the estimate is the jump of the composition
//! across the boundary at every `dt`, and an estimate that does not fall
//! with `dt` cuts the step without end.

use std::sync::Arc;

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::compose::Composer;
use spyres_next_star::species::StarNetwork;

/// Species of `basic.net`, whose state order the literals below follow.
const N_SPECIES: usize = 8;

/// Two cells at `T` 1.5e7 K, `rho` 80, hydrogen 0.70 above and 0.64 below.
fn two_cells(age: f64) -> State {
    let mut xs = SpeciesMajor::zeros(N_SPECIES, 2);
    for (k, h1) in [0.70, 0.64].into_iter().enumerate() {
        let mut x = [h1, 1e-5, 0.0, 2e-4, 1.2e-2, 6e-3, 2e-3, 1e-3];
        x[2] = 1.0 - x.iter().sum::<f64>();
        for (i, v) in x.iter().enumerate() {
            xs.set(i, k, *v);
        }
    }
    State {
        dm: vec![1e30, 1e30],
        ln_rho: vec![80.0_f64.ln(); 2],
        ln_t: vec![1.5e7_f64.ln(); 2],
        ln_r: vec![1e10_f64.ln(); 2],
        lum: vec![1e33; 2],
        x: xs,
        age,
        dt: 1.0,
        ..State::default()
    }
}

/// The splitting estimate of one try of `dt` (s) whose first pass mixes
/// across the face with `a1` and whose corrector pass uses `a2` (g/s).
fn estimate(dt: f64, a1: f64, a2: f64) -> f64 {
    let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
    let mut c = Composer::new(net, 0.01);
    c.corrector = true;
    let mut work = CostCounters::default();
    let mut s = two_cells(1e15);
    c.advance::<Exact>(&mut s, &[0.0, a1, 0.0], dt, &mut work)
        .expect("first pass");
    // The solved structure: ln T moved by 1e-3 per 1e13 s.
    for t in &mut s.ln_t {
        *t += 1e-3 * dt / 1e13;
    }
    c.advance::<Exact>(&mut s, &[0.0, a2, 0.0], dt, &mut work)
        .expect("corrector pass");
    let e = *c.split_error.lock().expect("estimate");
    e
}

#[test]
fn a_held_face_coefficient_gives_a_splitting_estimate_that_falls_with_dt() {
    // Fully mixed in one step: dt a / dm = 1e3 at dt = 1e13 s.
    let a = 1e20;
    let held: Vec<f64> = [1e13, 1e12, 1e11]
        .iter()
        .map(|&dt| estimate(dt, a, a))
        .collect();
    assert!(
        held[1] < 0.2 * held[0] && held[2] < 0.2 * held[1],
        "{held:?}"
    );
    let flipped: Vec<f64> = [1e13, 1e12, 1e11]
        .iter()
        .map(|&dt| estimate(dt, a, 0.0))
        .collect();
    // The jump across the boundary, 0.03 of 0.67, at every dt.
    for e in &flipped {
        assert!(*e > 0.04, "{flipped:?}");
    }
    assert!(flipped[2] > 0.5 * flipped[0], "{flipped:?}");
}
