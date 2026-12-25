// SPDX-License-Identifier: GPL-3.0-or-later
//! Restart of the real star with microphysics kept from the last Newton
//! iterate (`#2225`).
//!
//! This star's start of step reads the held microphysics (the mixing's
//! face profile and the structure's neutrino losses), so a restore that
//! re-evaluated kept zones at the state would change the trajectory. The
//! test runs with the starting guess, a cache share and a constant wind,
//! takes a snapshot, continues, restores the snapshot into a fresh engine
//! and continues the same number of steps: the held data after the restore
//! and the final states must be bit-identical, and the same as a run that
//! never took a snapshot.
//!
//! It needs a captured start state: set `SPYRES_STAR_START` to a capture
//! directory of a `basic.net` case (for example the `timing` case's
//! `p1_steps`). Ignored by default for that reason.

use std::path::Path;
use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::MassRate;
use spyres_next_engine::state::Derived;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::recipe::Guess;
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::{StarConfig, StarRecipe};

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn engine(cfg: &StarConfig, micro: &Micro, dir: &Path) -> StarEngine {
    let mut start = load_start(dir, 1).expect("start state");
    start.dt = 4.8e4 * YEAR;
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        cfg.components(micro.eos.clone(), Arc::clone(&micro.net)),
        NoExtras,
        start,
        cfg.engine_settings(species).expect("settings"),
    )
    .expect("engine");
    let n = e.state().x.n_species();
    let x: Vec<f64> = (0..n).map(|i| e.state().x.get(i, 0)).collect();
    let sum: f64 = x.iter().sum();
    e.set_mass_rate(Some(MassRate {
        mdot: -1e-12 * M_SUN / YEAR,
        accreted_x: x.iter().map(|v| v / sum).collect(),
        accreted_j: 0.0,
    }))
    .expect("mass rate");
    e
}

fn step(e: &mut StarEngine) {
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

/// The held data, without the version stamps (a restore stamps afresh).
fn held(d: &Derived) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?}",
        d.eos, d.kap, d.neu, d.extrapolated, d.kept_inputs
    )
}

#[test]
#[ignore = "needs SPYRES_STAR_START, a captured basic.net start state (#2225)"]
fn restore_with_kept_zones_continues_bit_identically_on_the_real_star() {
    let dir = std::env::var("SPYRES_STAR_START")
        .expect("SPYRES_STAR_START: a capture directory");
    let dir = Path::new(&dir);
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.reimers_eta = 0.5; // a mass-change stage; the rate is set above
                           // Diagnostic overrides: SPYRES_STAR_RESTART=plain|pred|cache.
    match std::env::var("SPYRES_STAR_RESTART").as_deref() {
        Ok("plain") => {}
        Ok("pred") => cfg.guess = Guess::Predict,
        Ok("cache") => cfg.cache_target = 1e-6,
        Ok("uncoupled") => cfg.coupled_composition = false,
        Ok("uncoupled-both") => {
            cfg.coupled_composition = false;
            cfg.guess = Guess::Predict;
            cfg.cache_target = 1e-6;
        }
        _ => {
            cfg.guess = Guess::Predict;
            cfg.cache_target = 1e-6;
        }
    }
    let micro = Micro::new(&cfg).expect("microphysics");
    let (before, after) = (6, 5);

    let mut plain = engine(&cfg, &micro, dir);
    for _ in 0..before + after {
        step(&mut plain);
    }

    let mut a = engine(&cfg, &micro, dir);
    for _ in 0..before {
        step(&mut a);
    }
    let snap = a.snapshot();
    assert!(
        cfg.cache_target == 0.0 || !snap.kept.is_empty(),
        "no kept zones at the snapshot"
    );
    let held_a = held(a.derived());
    for _ in 0..after {
        step(&mut a);
    }

    let mut b = engine(&cfg, &micro, dir);
    b.restore(&snap).expect("restore");
    assert_eq!(held(b.derived()), held_a, "restored held data differ");
    for _ in 0..after {
        step(&mut b);
    }

    let (sa, sb, sp) = (a.state(), b.state(), plain.state());
    assert_eq!(diff(sa, sb), "", "restored run differs");
    assert_eq!(diff(sa, sp), "", "snapshot changed the run");
}

/// Fields of two states that differ, with the largest difference.
fn diff(
    a: &spyres_next_engine::state::State,
    b: &spyres_next_engine::state::State,
) -> String {
    let mut out = String::new();
    let mut cmp = |name: &str, x: &[f64], y: &[f64]| {
        let m = x
            .iter()
            .zip(y)
            .map(|(p, q)| (p - q).abs() / p.abs().max(q.abs()).max(1e-300))
            .fold(0.0_f64, f64::max);
        let n = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.to_bits() != q.to_bits())
            .count();
        if n > 0 || x.len() != y.len() {
            out.push_str(&format!(
                "{name}: {n} differ, largest relative {m:.2e}; "
            ));
        }
    };
    cmp("dm", &a.dm, &b.dm);
    cmp("ln_rho", &a.ln_rho, &b.ln_rho);
    cmp("ln_t", &a.ln_t, &b.ln_t);
    cmp("ln_r", &a.ln_r, &b.ln_r);
    cmp("lum", &a.lum, &b.lum);
    for i in 0..a.x.n_species() {
        cmp(&format!("x{i}"), a.x.species(i), b.x.species(i));
    }
    cmp("dt/age", &[a.dt, a.age], &[b.dt, b.age]);
    out
}
