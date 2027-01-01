// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's predictive mixing in the real star's engine (`#2225`, P3b): the
//! search runs at the start state of each try with that try's step, so a
//! retry searches again with its cut step; a restore continues bit for
//! bit; and the configurations in which it cannot see the start state or
//! keep its coefficients through a try are refused.
//!
//! The star is the toy's relaxed 1.5 Msun ZAMS model at a coarse mesh (the
//! same eight species as `basic.net`, no capture needed), whose convective
//! core is the boundary the search starts from.

use std::sync::{Arc, Mutex};

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::mlt::{Criterion, LedouxMlt};
use spyres_next_star::overshoot::{BdyLoc, ZoneType};
use spyres_next_star::predictive::{PredZoneLoc, Predictive, PredictiveSet};
use spyres_next_star::predictive_trial::LastSearch;
use spyres_next_star::recipe::{BoundaryOrigin, CorrectorPass};
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// MESA's default `sum_xa_hard_limit`.
const SUM_LIMIT: f64 = 5e-4;
/// Tight converged `sum_xa_hard_limit` used on step 2 (`9.7e6` yr) after
/// `#2457` stopped rejecting on transient intermediate Newton iterates.
const CONVERGED_SUM_LIMIT: f64 = 1e-12;

fn start(dt_yr: f64) -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = dt_yr * YEAR;
    s
}

/// The Ledoux criterion with one set at the top of the core, as the
/// `16M_predictive_mix` inlist asks (`'any'`, `'core'`, `'top'`).
fn config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.conv.criterion = Criterion::Ledoux(LedouxMlt::default());
    cfg.predictive = Predictive {
        sets: vec![PredictiveSet::new(
            ZoneType::Any,
            PredZoneLoc::Core,
            BdyLoc::Top,
        )],
        by_name: Vec::new(),
    };
    cfg
}

/// The engine of `cfg` from `start` with the hard limit on the sum of
/// mass fractions `sum_limit`, and the record of its last search.
fn engine(
    cfg: &StarConfig,
    start: State,
    sum_limit: f64,
) -> (StarEngine, Arc<Mutex<LastSearch>>) {
    let micro = Micro::new(cfg).expect("microphysics");
    let mut comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    if let Some(c) = comps.transport.composer.as_mut() {
        c.xa_limits.sum_xa_hard_limit = sum_limit;
    }
    let last = comps
        .transport
        .predictive
        .as_ref()
        .map_or_else(Default::default, |p| Arc::clone(&p.last));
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
    (e, last)
}

fn accepted_dt(e: &mut StarEngine) -> f64 {
    match e.step().expect("step") {
        StepOutcome::Accepted { dt, .. } => dt,
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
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

#[test]
fn a_retry_searches_again_with_its_cut_step() {
    // As in `xa_retry.rs`: after one 5e5 yr step, a 9.7e6 yr step converges
    // past CONVERGED_SUM_LIMIT and is retried at 4.85e6 yr.
    let cfg = config();
    let (mut first, _) = engine(&cfg, start(5e5), SUM_LIMIT);
    let _ = accepted_dt(&mut first);
    let mut snap = first.snapshot();
    snap.state.dt = 9.7e6 * YEAR;
    let (mut e, last) = engine(&cfg, start(5e5), CONVERGED_SUM_LIMIT);
    e.restore(&snap).expect("restore");
    let age = e.state().age;
    let dt = accepted_dt(&mut e);
    assert_eq!(e.retries().solve, 1, "{:?}", e.retries());
    assert_eq!(dt, 4.85e6 * YEAR);
    let l = last.lock().expect("record").clone();
    assert_eq!(l.age_dt, (age, dt), "the last search ran with the cut step");
    assert!(l.trials > 0 && !l.outcomes.is_empty(), "{l:?}");
    // The search of the retry is that of a first try of the cut step.
    let mut cut = first.snapshot();
    cut.state.dt = 4.85e6 * YEAR;
    let (mut f, last_f) = engine(&cfg, start(5e5), CONVERGED_SUM_LIMIT);
    f.restore(&cut).expect("restore");
    assert_eq!(accepted_dt(&mut f), dt);
    assert_eq!(f.retries().solve, 0);
    let lf = last_f.lock().expect("record").clone();
    assert_eq!(lf.outcomes, l.outcomes);
    assert_eq!(lf.trials, l.trials);
}

#[test]
fn restore_continues_bit_identically_with_predictive_mixing() {
    for corrector in [false, true] {
        let mut cfg = config();
        cfg.corrector = if corrector {
            CorrectorPass::HeldD
        } else {
            CorrectorPass::Off
        };
        let (mut a, last) = engine(&cfg, start(1e6), SUM_LIMIT);
        for _ in 0..4 {
            let _ = accepted_dt(&mut a);
        }
        let snap = a.snapshot();
        let steps_a: Vec<u64> =
            (0..3).map(|_| accepted_dt(&mut a).to_bits()).collect();
        let (mut b, _) = engine(&cfg, start(1e6), SUM_LIMIT);
        b.restore(&snap).expect("restore");
        let steps_b: Vec<u64> =
            (0..3).map(|_| accepted_dt(&mut b).to_bits()).collect();
        assert_eq!(steps_a, steps_b, "corrector {corrector}: steps");
        assert_eq!(
            bits(a.state()),
            bits(b.state()),
            "corrector {corrector}: state"
        );
        let l = last.lock().expect("record").clone();
        assert!(l.trials > 0, "corrector {corrector}: no search ran");
        eprintln!("corrector {corrector}: last search {l:?}");
    }
}

/// The error of the first step of `cfg`.
fn refusal(cfg: &StarConfig) -> String {
    let (mut e, _) = engine(cfg, start(1e6), SUM_LIMIT);
    e.step().expect_err("refused").to_string()
}

#[test]
fn predictive_mixing_without_kept_coefficients_or_coupled_composition_is_refused(
) {
    let mut cfg = config();
    cfg.corrector = CorrectorPass::HeldD;
    cfg.keep_first_pass_d = false;
    let msg = refusal(&cfg);
    assert!(msg.contains("keep_first_pass_d"), "{msg}");
    let mut cfg = config();
    cfg.coupled_composition = false;
    let msg = refusal(&cfg);
    assert!(msg.contains("coupled composition"), "{msg}");
}

#[test]
fn a_new_setup_gets_predictive_mixing_at_the_core_top_and_records_its_origin() {
    // The project lead's rule for a new setup that names none (`#2225`):
    // one set at the top of a convective core of any burning type, MESA's
    // default thresholds.
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let want = PredictiveSet {
        bdy_q_min: 0.0,
        bdy_q_max: 1.0,
        superad_thresh: 0.0,
        avoid_reversal: None,
        limit_ingestion: None,
        ..PredictiveSet::new(ZoneType::Any, PredZoneLoc::Core, BdyLoc::Top)
    };
    assert_eq!(cfg.predictive.sets, vec![want]);
    assert_eq!(cfg.boundary_origin, BoundaryOrigin::NewSetupDefault);
    let rule = cfg
        .settings()
        .into_iter()
        .find(|(n, _)| *n == "convective_boundary")
        .expect("a setting")
        .1;
    assert_eq!(
        rule,
        "Schwarzschild with predictive mixing (1 set(s)), from the default \
         of a new setup"
    );
    // It is built, not refused, and its search runs in the first step.
    let (mut e, last) = engine(&cfg, start(1e6), SUM_LIMIT);
    let _ = accepted_dt(&mut e);
    let l = last.lock().expect("record").clone();
    assert!(l.trials > 0 && !l.outcomes.is_empty(), "{l:?}");
    // MESA's own default (no set) is still there to be written out.
    let mut mesa = cfg.clone();
    mesa.predictive = Predictive::default();
    let micro = Micro::new(&mesa).expect("microphysics");
    let comps = mesa.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    assert!(comps.transport.predictive.is_none());
    let rec = config().settings();
    let p = rec
        .iter()
        .find(|(n, _)| *n == "predictive")
        .expect("a setting");
    assert!(p.1.contains("Core") && p.1.contains("Top"), "{}", p.1);
}
