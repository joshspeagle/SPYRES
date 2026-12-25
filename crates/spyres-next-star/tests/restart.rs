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
//! The start state is built in the test from the toy's ZAMS model, so no
//! capture is needed; set `SPYRES_STAR_START` to a capture directory to run
//! the same tests from a captured model ([`start_state`]).

use std::fmt::Write as _;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::MassRate;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::recipe::{Guess, StartEnergy};
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn engine(cfg: &StarConfig, micro: &Micro, start: &State) -> StarEngine {
    let start = start.clone();
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        ),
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

/// One accepted step; returns its step sizes and budget assessment, in
/// full precision, for comparing runs.
fn step(e: &mut StarEngine) -> String {
    match e.step().expect("step") {
        StepOutcome::Accepted {
            dt,
            next_dt,
            assessment,
        } => format!(
            "dt {:x} next {:x} {:?} {:?}",
            dt.to_bits(),
            next_dt.to_bits(),
            assessment.limiting,
            assessment.ratios.map(f64::to_bits)
        ),
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

/// The held data, without the version stamps (a restore stamps afresh).
fn held(d: &Derived) -> String {
    format!(
        "{:?} {:?} {:?} {:?} {:?} {:?} {:?}",
        d.eos,
        d.kap,
        d.neu,
        d.extrapolated,
        d.kept_inputs,
        // Composition records by zone, without the empty padding a run
        // that once kept such a zone carries and a restore does not.
        d.kept_x
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_nan())
            .map(|(i, v)| (i, v.to_bits()))
            .collect::<Vec<_>>(),
        d.comp_bound
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(i, v)| (i, v.to_bits()))
            .collect::<Vec<_>>()
    )
}

/// Runs `before + after` steps without a snapshot, and `before` steps,
/// a snapshot and `after` steps, then restores the snapshot into a fresh
/// engine and runs `after` steps: the held data after the restore, the
/// step sizes and budget ratios of every later step, and the final states
/// must be bit-identical to the run that took the snapshot, and that run
/// the same as the one that took none.
fn check_restart(cfg: &StarConfig) {
    let start = start_state();
    let micro = Micro::new(cfg).expect("microphysics");
    let (before, after) = (6, 5);

    let mut plain = engine(cfg, &micro, start);
    let steps_plain: Vec<String> =
        (0..before + after).map(|_| step(&mut plain)).collect();

    let mut a = engine(cfg, &micro, start);
    for _ in 0..before {
        let _ = step(&mut a);
    }
    let snap = a.snapshot();
    assert!(
        cfg.cache_target == 0.0 || !snap.kept.is_empty(),
        "no kept zones at the snapshot"
    );
    let held_a = held(a.derived());
    let steps_a: Vec<String> = (0..after).map(|_| step(&mut a)).collect();

    let mut b = engine(cfg, &micro, start);
    b.restore(&snap).expect("restore");
    assert_eq!(held(b.derived()), held_a, "restored held data differ");
    let steps_b: Vec<String> = (0..after).map(|_| step(&mut b)).collect();
    assert_eq!(steps_b, steps_a, "restored steps or estimates differ");

    let (sa, sb, sp) = (a.state(), b.state(), plain.state());
    assert_eq!(diff(sa, sb), "", "restored run differs");
    assert_eq!(diff(sa, sp), "", "snapshot changed the run");
    assert_eq!(
        steps_plain[before..],
        steps_a[..],
        "snapshot changed the steps"
    );
}

/// The start state of every test, with a first step of `4.8e4` yr: the
/// captured model 1 of `SPYRES_STAR_START` when set (a `basic.net` case,
/// for example the `timing` case's `p1_steps`); otherwise a small model
/// built here, which needs no capture: the toy's relaxed 1.5 Msun ZAMS
/// model ([`zams_model`], the toy's EOS, opacity and network, same eight
/// species as `basic.net`) at a coarser mesh, taken through one `1e6` yr
/// step of this star (no wind) so it holds this star's microphysics.
fn start_state() -> &'static State {
    static START: OnceLock<State> = OnceLock::new();
    START.get_or_init(|| {
        let mut start = std::env::var("SPYRES_STAR_START").map_or_else(
            |_| {
                let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
                let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
                s.dt = 1e6 * YEAR;
                let cfg = default_config();
                let micro = Micro::new(&cfg).expect("microphysics");
                let mut e = engine(&cfg, &micro, &s);
                e.set_mass_rate(None).expect("no wind");
                let _ = step(&mut e);
                e.state().clone()
            },
            |dir| load_start(Path::new(&dir), 1).expect("capture"),
        );
        start.dt = 4.8e4 * YEAR;
        start
    })
}

/// The recipe's defaults (burning and mixing in one solve), with a wind so
/// the mass-change stage runs (its rate is set in [`engine`]).
fn default_config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.reimers_eta = 0.5;
    cfg
}

#[test]
fn restore_continues_bit_identically_with_the_recipe_defaults() {
    // Reads the composer's start states of the last step (end-of-step
    // rate extrapolation).
    check_restart(&default_config());
}

#[test]
fn restore_with_kept_zones_continues_bit_identically_on_the_real_star() {
    let mut cfg = default_config();
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-6;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_local_error_estimates() {
    // Reads the integrator's and the composer's previous accepted changes.
    let mut cfg = default_config();
    cfg.time_lte = true;
    cfg.burn_lte = true;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_on_a_step_schedule() {
    // Reads the controller's position in the schedule: a restored engine
    // built with the whole schedule must not start it again.
    let mut cfg = default_config();
    cfg.schedule = [1.0, 1.3, 0.8, 1.5, 0.9, 1.2, 1.1, 0.7, 1.4, 1.0, 1.25]
        .iter()
        .map(|f| f * 4.8e4 * YEAR)
        .collect();
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_split_composition() {
    let mut cfg = default_config();
    cfg.coupled_composition = false;
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-6;
    check_restart(&cfg);
}

/// Fields of two states that differ, with the largest difference.
fn diff(a: &State, b: &State) -> String {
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
            let _ =
                write!(out, "{name}: {n} differ, largest relative {m:.2e}; ");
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

#[test]
fn restore_continues_bit_identically_with_the_held_start_energy() {
    // The start-of-step energy comes from the held microphysics (the
    // default), which a restore rebuilds (kept zones at their recorded
    // inputs).
    let mut cfg = default_config();
    assert_eq!(cfg.start_energy, StartEnergy::Held);
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-4;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_the_trial_composition_start_energy() {
    // The former default, kept for comparisons: one EOS batch per try.
    let mut cfg = default_config();
    cfg.start_energy = StartEnergy::TrialComposition;
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-4;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_zones_kept_across_composition_changes(
) {
    // Zones kept across a split stage that changed only their composition
    // are re-evaluated by the structure solve before acceptance, so the
    // snapshot holds none; the run must still continue bit for bit.
    let mut cfg = default_config();
    cfg.start_energy = StartEnergy::Held;
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-4;
    cfg.cache_composition_sensitivity = 56.3;
    check_restart(&cfg);
    // The term was active: the same run without it evaluates more zones.
    let start = start_state();
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut on = engine(&cfg, &micro, start);
    cfg.cache_composition_sensitivity = 0.0;
    let mut off = engine(&cfg, &micro, start);
    for _ in 0..11 {
        let _ = step(&mut on);
        let _ = step(&mut off);
    }
    assert!(
        on.work().provider_zones < off.work().provider_zones,
        "the term kept no zone: {} against {} provider zones",
        on.work().provider_zones,
        off.work().provider_zones
    );
}

#[test]
fn restore_continues_bit_identically_with_remeshing() {
    // The remesher keeps nothing between steps but the wind mesh's state,
    // so a restored engine must remesh exactly as the original did.
    let mut cfg = default_config();
    cfg.remesh = true;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_remeshing_and_the_old_start_energy() {
    let mut cfg = default_config();
    cfg.remesh = true;
    cfg.start_energy = StartEnergy::TrialComposition;
    check_restart(&cfg);
}
