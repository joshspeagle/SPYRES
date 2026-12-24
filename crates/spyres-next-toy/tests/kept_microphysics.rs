// SPDX-License-Identifier: GPL-3.0-or-later
//! Microphysics kept from the last Newton iterate (`#2225`): a restore
//! continues bit for bit, and a retry or a remesh never leaves data of
//! another state behind.
//!
//! With a cache share, the end of a structure solve keeps a zone's data
//! from the last evaluated iterate when their first-order change over the
//! final correction is within the share. These tests run the toy star with
//! that share and check the invariant of the held data after every step:
//! every zone not kept is bit-identical to a fresh evaluation of the
//! accepted state; every kept zone is bit-identical to an evaluation at its
//! recorded inputs, and within its charged bound of the fresh value.

use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::extras::{Extras, HookAction, NoExtras, StepView};
use spyres_next_engine::micro::{BatchKey, EosOut, KapOut, Provider};
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::{Engine, EngineSettings, StepOutcome};
use spyres_next_num::{CostCounters, Exact};
use spyres_next_toy::eos::ToyEos;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::opacity::ToyOpacity;
use spyres_next_toy::physics::thermo_batch;
use spyres_next_toy::{ToyConfig, ToyRecipe};

const MASS: f64 = 16.0;
/// Cache target at `dt_coeff = 1`, equal to the Newton target.
const CACHE: f64 = 1e-5;

/// The toy settings with a cache share of target `CACHE` added; every
/// other source keeps its tolerance.
fn settings(cfg: &ToyConfig) -> EngineSettings {
    let mut s = cfg.engine_settings().expect("settings");
    let add = cfg.dt_coeff * CACHE;
    let base = s.base_tolerance + add;
    for (_, share) in &mut s.shares {
        *share *= s.base_tolerance / base;
    }
    s.shares.push((ErrorSource::Cache, add / base));
    s.base_tolerance = base;
    s
}

fn engine<E: Extras>(
    cfg: &ToyConfig,
    start: &State,
    extras: E,
) -> Engine<Exact, ToyRecipe, E> {
    Engine::new(
        cfg.components::<Exact>(false),
        extras,
        start.clone(),
        settings(cfg),
    )
    .expect("engine")
}

fn step<E: Extras>(e: &mut Engine<Exact, ToyRecipe, E>) {
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn evaluate(s: &State) -> (EosOut, KapOut) {
    let b = thermo_batch(s);
    let key = BatchKey::new(s.model_number, 0);
    let mut w = CostCounters::default();
    let (mut eos, mut kap) = (EosOut::default(), KapOut::default());
    Provider::<Exact>::eval_batch(&ToyEos, key, &b, &mut eos, &mut (), &mut w)
        .expect("eos");
    Provider::<Exact>::eval_batch(
        &ToyOpacity,
        key,
        &b,
        &mut kap,
        &mut (),
        &mut w,
    )
    .expect("opacity");
    (eos, kap)
}

/// The values compared per zone: `ln P`, `e`, `cp`, `grad_ad`, `kappa`
/// and the `ln P` partials.
fn zone_values(eos: &EosOut, kap: &KapOut, k: usize) -> [u64; 7] {
    [
        eos.ln_p.val[k],
        eos.e.val[k],
        eos.cp.val[k],
        eos.grad_ad.val[k],
        kap.kap.val[k],
        eos.ln_p.d_ln_rho[k],
        eos.ln_p.d_ln_t[k],
    ]
    .map(f64::to_bits)
}

/// Checks the invariant of the held data; returns the number of kept
/// zones.
fn check_held(s: &State, d: &Derived) -> usize {
    let nz = s.n_zones();
    assert!(
        d.is_current(nz),
        "held data not current at model {}",
        s.model_number
    );
    let (eos, kap) = evaluate(s);
    let kept: Vec<usize> = (0..nz)
        .filter(|&k| d.kept_inputs.get(k).is_some_and(|v| !v[0].is_nan()))
        .collect();
    let mut at = s.clone();
    for &k in &kept {
        at.ln_rho[k] = d.kept_inputs[k][0];
        at.ln_t[k] = d.kept_inputs[k][1];
    }
    let (eos_at, kap_at) = evaluate(&at);
    for k in 0..nz {
        let held = zone_values(&d.eos, &d.kap, k);
        if kept.contains(&k) {
            assert_eq!(
                held,
                zone_values(&eos_at, &kap_at, k),
                "kept zone {k} differs from its recorded inputs"
            );
            let bound = d.extrapolated[k];
            let floor = 8.0 * f64::EPSILON * eos.ln_p.val[k].abs();
            let dp = (d.eos.ln_p.val[k] - eos.ln_p.val[k]).abs();
            let dk =
                ((d.kap.kap.val[k] - kap.kap.val[k]) / kap.kap.val[k]).abs();
            // First order plus its second-order remainder.
            assert!(
                dp <= 2.0 * bound + floor,
                "zone {k}: ln P off {dp:e}, bound {bound:e}"
            );
            assert!(
                dk <= 2.0 * bound + floor,
                "zone {k}: kappa off {dk:e}, bound {bound:e}"
            );
        } else {
            assert_eq!(
                held,
                zone_values(&eos, &kap, k),
                "zone {k} not kept but differs from the state at model {}",
                s.model_number
            );
        }
    }
    kept.len()
}

/// The held data, without the version stamps (a restore stamps afresh).
fn held(d: &Derived) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?}",
        d.eos, d.kap, d.neu, d.extrapolated, d.kept_inputs
    )
}

#[test]
fn restore_with_kept_zones_continues_bit_identically() {
    let cfg = ToyConfig::baseline(MASS);
    let start = zams_model::<Exact>(&cfg).expect("start").state;
    let (before, after) = (40, 30);

    let mut plain = engine(&cfg, &start, NoExtras);
    for _ in 0..before + after {
        step(&mut plain);
    }

    let mut a = engine(&cfg, &start, NoExtras);
    for _ in 0..before {
        step(&mut a);
    }
    let snap = a.snapshot();
    assert!(!snap.kept.is_empty(), "no kept zones at the snapshot");
    let held_a = held(a.derived());
    for _ in 0..after {
        step(&mut a);
    }

    let mut b = engine(&cfg, &start, NoExtras);
    b.restore(&snap).expect("restore");
    // The toy's next step reads no held data (its physics recomputes the
    // start-of-step terms from the state), so the trajectory alone would
    // not see a restore that re-evaluated kept zones at the state; the
    // held data themselves are what hooks and a real star's start of step
    // read.
    assert_eq!(held(b.derived()), held_a, "restored held data differ");
    assert_eq!(check_held(b.state(), b.derived()), snap.kept.len());
    for _ in 0..after {
        step(&mut b);
    }

    let (sa, sb, sp) = (a.state(), b.state(), plain.state());
    assert_eq!(format!("{sa:?}"), format!("{sb:?}"), "restored run differs");
    assert_eq!(
        format!("{sa:?}"),
        format!("{sp:?}"),
        "snapshot changed the run"
    );
}

/// Rejects the try of the `at`-th `check_model` call once.
struct RejectOnce {
    calls: u32,
    at: u32,
}

impl Extras for RejectOnce {
    fn check_model(&mut self, _view: &StepView<'_>) -> HookAction {
        self.calls += 1;
        if self.calls == self.at {
            HookAction::Reject { dt_factor: 0.5 }
        } else {
            HookAction::Continue
        }
    }
}

#[test]
fn retry_after_a_rejected_try_leaves_no_kept_data_of_the_trial() {
    let cfg = ToyConfig::baseline(MASS);
    let start = zams_model::<Exact>(&cfg).expect("start").state;
    let mut e = engine(&cfg, &start, RejectOnce { calls: 0, at: 25 });
    let mut kept_before = 0;
    for i in 0..40 {
        step(&mut e);
        let kept = check_held(e.state(), e.derived());
        if i == 23 {
            kept_before = kept;
        }
    }
    let w = e.work();
    assert!(w.tries > w.steps, "no retry happened");
    assert!(kept_before > 0, "no kept zones before the rejected try");
}

#[test]
fn remesh_with_kept_zones_refreshes_the_remapped_state() {
    let cfg = ToyConfig::baseline(MASS);
    let start = zams_model::<Exact>(&cfg).expect("start").state;
    let mut e = engine(&cfg, &start, NoExtras);
    let mut remeshed_with_kept = 0;
    let mut kept_prev = check_held(e.state(), e.derived());
    let mut nz_prev = e.state().n_zones();
    for _ in 0..600 {
        step(&mut e);
        let kept = check_held(e.state(), e.derived());
        if e.state().n_zones() != nz_prev && kept_prev > 0 {
            remeshed_with_kept += 1;
        }
        nz_prev = e.state().n_zones();
        kept_prev = kept;
        if remeshed_with_kept >= 3 {
            break;
        }
    }
    assert!(
        remeshed_with_kept >= 3,
        "only {remeshed_with_kept} remeshes after kept zones"
    );
}
