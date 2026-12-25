// SPDX-License-Identifier: GPL-3.0-or-later
//! The composition solve under MESA's mass-fraction limits (`#2228`).
//!
//! He-3 in a hot hydrogen-burning cell over a long step falls many
//! decades below its start value; the linear Newton step overshoots
//! negative. Strict positivity collapsed the line search here in the
//! 1.3 Msun run; MESA's damping (`Bdomain`) and clean-up (`check1_chem`)
//! let the iterate dip to half the hard limit and clip the result.

use std::sync::Arc;

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_net::provider::CompiledNetwork;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::compose::Composer;
use spyres_next_star::species::N_SPECIES;

/// One cell at `T`, `rho` with mass fractions `x`.
fn cell(t: f64, rho: f64, x: [f64; N_SPECIES]) -> State {
    let mut xs = SpeciesMajor::zeros(N_SPECIES, 1);
    for (i, v) in x.iter().enumerate() {
        xs.set(i, 0, *v);
    }
    State {
        dm: vec![1e30],
        ln_rho: vec![rho.ln()],
        ln_t: vec![t.ln()],
        ln_r: vec![1e10_f64.ln()],
        lum: vec![1e33],
        x: xs,
        dt: 1.0,
        ..State::default()
    }
}

/// Runs one long step of a cell with hydrogen `h1`, where He-3 relaxes
/// from `he3` to an equilibrium decades lower.
fn he3_step(c: &Composer, h1: f64, he3: f64) -> Result<Vec<f64>, String> {
    // h1, he3, he4, c12, n14, o16, ne20, mg24.
    let mut x0 = [h1, he3, 0.0, 2e-4, 1.2e-2, 6e-3, 2e-3, 1e-3];
    x0[2] = 1.0 - x0.iter().sum::<f64>();
    let mut s = cell(2.0e7, 80.0, x0);
    let mut work = CostCounters::default();
    // 1e7 yr: hydrogen changes little, He-3 falls to equilibrium.
    c.advance::<Exact>(&mut s, &[0.0, 0.0], 3.0e14, &mut work)
        .map_err(|e| format!("{e:?}"))?;
    Ok((0..N_SPECIES).map(|i| s.x.get(i, 0)).collect())
}

#[test]
fn he3_far_above_equilibrium_over_a_long_step_converges_non_negative() {
    let net = Arc::new(CompiledNetwork::from_name("basic.net").expect("net"));
    let c = Composer::new(net, 0.01);
    let he3 = 1e-4;
    let x = he3_step(&c, 0.1, he3).expect("converges under MESA's limits");
    assert!(x[1] < 1e-2 * he3, "He-3 {:e}", x[1]);
    let tally = c.safeguards.tally();
    assert_eq!(tally.xa_clean_solves, 1);
    // The converged iterate itself is non-negative and sums to 1 within
    // 1e-12: the clean-up, which would clip and rescale it, moves at most
    // 1e-12 of the cell's mass (in this cell it moves none).
    let moved: f64 = tally.xa_clean_moved_abs.iter().sum();
    assert!(moved <= 1e-12 * 1e30, "moved {moved:e} g");
}
