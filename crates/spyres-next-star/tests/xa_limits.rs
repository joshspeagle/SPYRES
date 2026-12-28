// SPDX-License-Identifier: GPL-3.0-or-later
//! The composition solve under MESA's mass-fraction limits (`#2228`).
//!
//! He-3 in a hot hydrogen-burning cell over a long step falls many
//! decades below its start value; the linear Newton step overshoots
//! negative. Strict positivity collapsed the line search here in the
//! 1.3 Msun run; MESA's damping (`Bdomain`) and clean-up (`check1_chem`)
//! let the iterate dip to half the hard limit and clip the result.

use std::sync::Arc;

use spyres_math::{exp, log};
use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::compose::Composer;
use spyres_next_star::species::StarNetwork;

/// Species of `basic.net`, the network of these tests, whose state order
/// the mass-fraction literals below follow.
const N_SPECIES: usize = 8;

/// One cell at `T`, `rho` with mass fractions `x`.
fn cell(t: f64, rho: f64, x: [f64; N_SPECIES]) -> State {
    let mut xs = SpeciesMajor::zeros(N_SPECIES, 1);
    for (i, v) in x.iter().enumerate() {
        xs.set(i, 0, *v);
    }
    State {
        dm: vec![1e30],
        ln_rho: vec![log(rho)],
        ln_t: vec![log(t)],
        ln_r: vec![log(1e10_f64)],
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
    let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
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

/// One cell of hydrogen-burning composition at `t` (K), `rho` (g cm^-3),
/// `age` (s).
fn burning_cell(t: f64, rho: f64, age: f64) -> State {
    let mut x0 = [0.7, 1e-5, 0.0, 2e-4, 1.2e-2, 6e-3, 2e-3, 1e-3];
    x0[2] = 1.0 - x0.iter().sum::<f64>();
    State {
        age,
        ..cell(t, rho, x0)
    }
}

#[test]
fn a_network_failure_at_a_predicted_state_is_recoverable_and_at_the_start_fatal(
) {
    use spyres_next_engine::error::EngineError;
    let net = Arc::new(StarNetwork::from_name("basic.net").expect("net"));
    let mut work = CostCounters::default();
    // The state of the failure in the timing run with wind (`#2225`):
    // T 5.4e23 K, rho 2.1e27, where the screening is NaN. At the start
    // state itself (no earlier step to extrapolate from) it stops the run:
    // the accepted state is wrong.
    let c = Composer::new(Arc::clone(&net), 0.01);
    let mut s = burning_cell(5.4e23, 2.1e27, 1e15);
    let e = c.advance::<Exact>(&mut s, &[0.0, 0.0], 1e13, &mut work);
    assert!(matches!(e, Err(EngineError::Component { .. })), "{e:?}");
    // The same state reached by the end-of-step extrapolation (ln T up by
    // 2.383 and ln rho by 3.658 over the last step, extrapolated 15 times
    // further: 16 times the change) cuts the step instead.
    let c = Composer::new(net, 0.01);
    let mut s0 = burning_cell(1.5e7, 80.0, 1e15);
    c.advance::<Exact>(&mut s0, &[0.0, 0.0], 1e13, &mut work)
        .expect("a sane first step");
    let (up_t, up_r) = (
        log(5.4e23_f64 / 1.5e7) / 16.0,
        log(2.1e27_f64 / 80.0) / 16.0,
    );
    let mut s1 = burning_cell(1.5e7 * exp(up_t), 80.0 * exp(up_r), 2e15);
    match c.advance::<Exact>(&mut s1, &[0.0, 0.0], 1.5e16, &mut work) {
        Err(EngineError::Solve(e)) => assert!(e.is_recoverable(), "{e:?}"),
        other => panic!("expected a recoverable failure, got {other:?}"),
    }
    assert_eq!(c.safeguards.tally().compose_rejected, [0, 0, 1]);
}
