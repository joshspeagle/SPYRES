// SPDX-License-Identifier: GPL-3.0-or-later
//! A composition rejection (MESA's `check1_chem`, `#2228`) taken through
//! the real star's engine: the try is rolled back, the step is cut, and the
//! retry is accepted, starting like any retry from microphysics evaluated
//! afresh at the start state (`#2225`).
//!
//! The toy's ZAMS model takes one `5e5` yr step under MESA's default
//! limits; its second step of `1e7` yr has a Newton iterate whose clipped
//! mass fractions sum to a value off 1 by more than `0.1` in some cell,
//! far past MESA's default `sum_xa_hard_limit` of `5e-4` (any limit up to
//! `0.1` rejects it), so the try is rejected and the halved step of `5e6`
//! yr is accepted. Without the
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
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// MESA's default `sum_xa_hard_limit`.
const SUM_LIMIT: f64 = 5e-4;

fn engine(sum_limit: f64, dt_yr: f64) -> StarEngine {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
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
    e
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
fn a_composition_rejection_cuts_the_step_and_the_retry_restarts_from_fresh_microphysics(
) {
    // A second step of 1e7 yr is rejected once and accepted at 5e6 yr.
    let mut rejected = second_step(SUM_LIMIT, 1e7, false);
    let dt = accepted_dt(&mut rejected);
    assert_eq!(rejected.retries().solve, 1, "{:?}", rejected.retries());
    assert_eq!(dt, 5e6 * YEAR);
    // Without the sum limit nothing is rejected: it was a composition
    // rejection.
    let mut loose = second_step(f64::INFINITY, 1e7, false);
    assert_eq!(accepted_dt(&mut loose), 1e7 * YEAR);
    assert_eq!(loose.retries().solve, 0);
    // The retry re-evaluates the microphysics at the start state (the
    // abandoned try left derived data of its own state), so it differs from
    // a first try of the cut step, which starts from the microphysics held
    // from the last accepted step, with or without past steps to predict
    // from. Before `#2225` a retry after a failed solve kept them and
    // matched that first try bit for bit.
    let first = |drop_past| {
        let mut e = second_step(SUM_LIMIT, 5e6, drop_past);
        assert_eq!(accepted_dt(&mut e), dt);
        assert_eq!(e.retries().solve, 0);
        bits(e.state())
    };
    let (untrusted, trusted) = (first(true), first(false));
    assert_eq!(differing(&untrusted, &trusted), 0);
    assert_ne!(differing(&bits(rejected.state()), &trusted), 0);
}
