// SPDX-License-Identifier: GPL-3.0-or-later
//! A composition rejection (MESA's `check1_chem`, `#2228`) taken through
//! the real star's engine: the try is rolled back, the step is cut, and the
//! retry is accepted, starting like any retry from microphysics evaluated
//! afresh at the start state (`#2225`).
//!
//! The toy's ZAMS model takes one `5e5` yr step under MESA's default
//! limits; its second step of `9.7e6` yr has a Newton iterate whose clipped
//! mass fractions sum to a value off 1 by `2.2e-2` to `6.8e-2` in some
//! cell, 43 to 137 times MESA's default `sum_xa_hard_limit` of `5e-4`, so
//! the try is rejected and the halved step of `4.85e6` yr is accepted.
//! The step was chosen by a scan (`#2225`) of second steps from `2e6` to
//! `1.4e7` yr against `Henyey_MLT_y_param` = `0.33333333` (MESA's), `1/3`
//! and `1/3` changed by `1e-6` both ways: at `9.6e6`, `9.7e6` and `9.8e6`
//! yr the step without the sum limit is accepted whole for all four, and
//! the largest sum error at `9.7e6` is the range above. From `9.9e6` yr
//! on, some of the four take a retry without the sum limit too (a mass
//! fraction below `min_xa_hard_limit` in the surface cell), and below
//! `9.3e6` yr no iterate leaves the limit. Without the
//! sum limit the same step is accepted whole: the limit only rejects, and
//! it changes no accepted value. The test fails when the retry flag is
//! taken from the controller's count of tries again, as before the retry
//! fix of `#2225`.

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::run::Micro;
use spyres_next_star::safeguards::Safeguards;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// MESA's default `sum_xa_hard_limit`.
const SUM_LIMIT: f64 = 5e-4;
/// Tight converged `sum_xa_hard_limit` used on step 2 (`9.7e6` yr) after
/// `#2457` stopped rejecting on transient intermediate Newton iterates.
const CONVERGED_SUM_LIMIT: f64 = 1e-12;

fn engine(sum_limit: f64, dt_yr: f64) -> StarEngine {
    engine_and_tally(sum_limit, dt_yr).0
}

/// The engine and the safeguard tally its components count into.
fn engine_and_tally(sum_limit: f64, dt_yr: f64) -> (StarEngine, Safeguards) {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let tally = cfg.safeguards.clone();
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = dt_yr * YEAR;
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    comps
        .transport
        .composer
        .as_mut()
        .expect("burning and mixing in one solve")
        .xa_limits
        .sum_xa_hard_limit = sum_limit;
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
    (e, tally)
}

fn bits(s: &State) -> Vec<u64> {
    let n = s.x.n_species();
    let x = (0..n).flat_map(|i| (0..s.n_zones()).map(move |k| (i, k)));
    s.ln_rho
        .iter()
        .chain(&s.ln_t)
        .chain(&s.ln_r)
        .chain(&s.lum)
        .map(|v| v.to_bits())
        .chain(x.map(|(i, k)| s.x.get(i, k).to_bits()))
        .collect()
}

/// Number of differing entries.
fn differing(a: &[u64], b: &[u64]) -> usize {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).filter(|(x, y)| x != y).count()
}

fn accepted_dt(e: &mut StarEngine) -> f64 {
    match e.step().expect("step") {
        StepOutcome::Accepted { dt, .. } => dt,
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

/// One accepted `5e5` yr step under MESA's default limits, then a
/// snapshot whose next step is `dt_yr`, restored into an engine with the
/// sum limit `sum_limit`.
fn second_step(sum_limit: f64, dt_yr: f64, drop_past: bool) -> StarEngine {
    let mut first = engine(SUM_LIMIT, 5e5);
    let _ = accepted_dt(&mut first);
    let mut snap = first.snapshot();
    snap.state.dt = dt_yr * YEAR;
    if drop_past {
        snap.past.clear();
    }
    let mut e = engine(sum_limit, 5e5);
    e.restore(&snap).expect("restore");
    e
}

#[test]
fn a_composition_rejection_cuts_the_step_and_the_retry_matches_a_first_try_of_the_cut_step(
) {
    // A second step of 9.7e6 yr converges past CONVERGED_SUM_LIMIT once and
    // is accepted at 4.85e6 yr.
    let mut rejected = second_step(CONVERGED_SUM_LIMIT, 9.7e6, false);
    let dt = accepted_dt(&mut rejected);
    assert_eq!(rejected.retries().solve, 1, "{:?}", rejected.retries());
    assert_eq!(dt, 4.85e6 * YEAR);
    // Without the sum limit nothing is rejected: it was a composition
    // rejection.
    let mut loose = second_step(f64::INFINITY, 9.7e6, false);
    assert_eq!(accepted_dt(&mut loose), 9.7e6 * YEAR);
    assert_eq!(loose.retries().solve, 0);
    // The retry starts from the microphysics the step started with (the
    // abandoned try's derived data are replaced by them), so it matches a
    // first try of the cut step bit for bit, with or without past steps to
    // predict from (`#2225`).
    let first = |drop_past| {
        let mut e = second_step(CONVERGED_SUM_LIMIT, 4.85e6, drop_past);
        assert_eq!(accepted_dt(&mut e), dt);
        assert_eq!(e.retries().solve, 0);
        bits(e.state())
    };
    let (untrusted, trusted) = (first(true), first(false));
    assert_eq!(differing(&untrusted, &trusted), 0);
    assert_eq!(differing(&bits(rejected.state()), &trusted), 0);
}

#[test]
fn an_absurd_predicted_temperature_cuts_the_step_instead_of_stopping_the_run() {
    // One 5e5 yr step, then the composer's record of that step's start
    // planted so that the next step of the same length (ratio 1)
    // extrapolates every cell to T 5.4e23 K, rho 2.1e27 g cm^-3, the state
    // of the failure in the timing run with wind (`#2225`), where the
    // network's screening is NaN.
    let mut first = engine(5e-4, 5e5);
    let _ = accepted_dt(&mut first);
    let mut snap = first.snapshot();
    snap.state.dt = 5e5 * YEAR;
    let (lr1, lt1) = (snap.state.ln_rho.clone(), snap.state.ln_t.clone());
    let mem = &mut snap
        .components
        .iter_mut()
        .find(|c| c.0 == "star-convective-mixing")
        .expect("the mixing's composer memory")
        .1;
    // Layout (`Composer::snapshot`): tag, age, n, ln rho[n], n, ln T[n].
    assert_eq!(mem[0], 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = mem[2] as usize;
    assert_eq!(n, lr1.len());
    for k in 0..n {
        mem[3 + k] = 2.0 * lr1[k] - 2.1e27_f64.ln();
        mem[4 + n + k] = 2.0 * lt1[k] - 5.4e23_f64.ln();
    }
    let (mut e, tally) = engine_and_tally(5e-4, 5e5);
    e.restore(&snap).expect("restore");
    let dt = accepted_dt(&mut e);
    assert!(e.retries().solve >= 1, "{:?}", e.retries());
    assert!(
        tally.tally().compose_rejected[2] >= 1,
        "{:?}",
        tally.tally().compose_rejected
    );
    assert!(dt < snap.state.dt);
    // Unplanted, the same step takes no retry.
    let mut unplanted = first.snapshot();
    unplanted.state.dt = 5e5 * YEAR;
    let mut clean = engine(5e-4, 5e5);
    clean.restore(&unplanted).expect("restore");
    let _ = accepted_dt(&mut clean);
    assert_eq!(clean.retries().solve, 0);
}
