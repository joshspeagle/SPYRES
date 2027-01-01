// SPDX-License-Identifier: GPL-3.0-or-later
//! The alpha rule on each try's own start state (`#2225`): MESA sets the
//! mixing information, `alpha_mlt` with it, after the try's mass change
//! (`evolve.f90:569-632`, `hydro_vars.f90:571-573`), and a retry with a
//! shorter step loses less mass, so the rule sees another state.
//!
//! The setting is `xa_retry.rs`'s composition rejection (the toy's 1.5
//! Msun ZAMS model, a second step of `9.7e6` yr rejected once and accepted
//! at `4.85e6` yr) with a Reimers wind on (full on at any temperature). The rule records the mass of
//! each state it sees. On the second step it must see, in order, the start
//! state (when the structure prepares the step), the first try's state
//! after losing `mdot * 9.7e6` yr, and the retry's after losing
//! `mdot * 4.85e6` yr: three masses, the retry's between the other two,
//! with the losses in the ratio of the steps.

use std::sync::{Arc, Mutex};

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::hooks::{AlphaRule, AlphaView};
use spyres_next_star::overshoot::{
    BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
};
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The masses (g) of the states the rule saw.
type Seen = Arc<Mutex<Vec<f64>>>;

fn mass(s: &State) -> f64 {
    s.dm.iter().sum()
}

/// A rule giving `mixing_length_alpha` at every face (`Ok(None)` would do
/// the same), recording each state's mass.
fn recording(seen: &Seen) -> AlphaRule {
    let seen = Arc::clone(seen);
    Arc::new(move |v: &AlphaView<'_>| {
        seen.lock().expect("lock").push(mass(v.state));
        Ok(Some(vec![v.mixing_length_alpha; v.state.n_zones()]))
    })
}

/// The engine, with the wind rate of its state set as the driver sets it
/// before each step ([`spyres_next_star::run::wind_mass_rate`]).
fn engine(dt_yr: f64, seen: &Seen) -> StarEngine {
    engine_with(dt_yr, recording(seen))
}

/// Tight converged `sum_xa_hard_limit` used on step 2 (`9.7e6` yr) after
/// `#2457` stopped rejecting on transient intermediate Newton iterates.
const CONVERGED_SUM_LIMIT: f64 = 1e-12;

/// [`engine`] with the alpha rule `rule`.
fn engine_with(dt_yr: f64, rule: AlphaRule) -> StarEngine {
    engine_with_sum_limit(dt_yr, rule, CONVERGED_SUM_LIMIT)
}

/// [`engine_with`] with an explicit `sum_xa_hard_limit`.
fn engine_with_sum_limit(
    dt_yr: f64,
    rule: AlphaRule,
    sum_limit: f64,
) -> StarEngine {
    let cfg = config();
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
    spyres_next_star::alpha_mlt::install(
        &mut comps,
        rule,
        Arc::clone(&micro.net.species),
        cfg.conv.alpha,
    );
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
    set_wind(&mut e, &cfg, &micro);
    e
}

fn config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.reimers_eta = 1e1;
    cfg.cool_wind_full_on_t = 1e9;
    // A stage of the mixing that reads the rule's value: the overshoot
    // scale height is limited by the size of the convective core where
    // `alpha_mlt(k) Hp` exceeds it (`overshoot_utils.f90:219`). The
    // structure and its mixing-length theory never read the rule.
    cfg.overshoot.sets = vec![OvershootSet {
        scheme: Scheme::Exponential,
        zone_type: ZoneType::Any,
        zone_loc: ZoneLoc::Core,
        bdy_loc: BdyLoc::Top,
        f: 0.014,
        f0: 0.004,
        d0: 0.0,
        delta0: 1.0,
    }];
    cfg
}

fn set_wind(e: &mut StarEngine, cfg: &StarConfig, micro: &Micro) {
    let rate = spyres_next_star::run::wind_mass_rate(
        cfg,
        e.state(),
        &micro.net.species,
    )
    .expect("wind rate");
    assert!(rate.as_ref().is_some_and(|r| r.mdot < 0.0), "a wind");
    e.set_mass_rate(rate).expect("mass rate");
}

fn accepted_dt(e: &mut StarEngine) -> f64 {
    match e.step().expect("step") {
        StepOutcome::Accepted { dt, .. } => dt,
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

#[test]
fn a_retry_with_a_wind_gives_the_rule_its_own_start_state_after_its_smaller_mass_loss(
) {
    let seen: Seen = Arc::default();
    let mut first = engine(5e5, &seen);
    let _ = accepted_dt(&mut first);
    let mut snap = first.snapshot();
    snap.state.dt = 9.7e6 * YEAR;
    let m0 = mass(&snap.state);
    let mut e = engine(5e5, &seen);
    e.restore(&snap).expect("restore");
    let cfg = config();
    set_wind(&mut e, &cfg, &Micro::new(&cfg).expect("microphysics"));
    seen.lock().expect("lock").clear();
    let dt = accepted_dt(&mut e);
    let solve_retries = e.retries().solve;
    let m = seen.lock().expect("lock").clone();
    println!("retries {:?}, dt {:e} yr", e.retries(), dt / YEAR);
    for (i, x) in m.iter().enumerate() {
        println!("view {i}: M - M0 = {:e} g", x - m0);
    }
    assert_eq!(solve_retries, 1, "the step is retried once");
    assert_eq!(dt, 4.85e6 * YEAR);
    assert_eq!(m.len(), 3, "start, first try, retry: {m:?}");
    assert_eq!(m[0].to_bits(), m0.to_bits(), "the step's start state");
    let (loss1, loss2) = (m0 - m[1], m0 - m[2]);
    assert!(loss1 > 0.0 && loss2 > 0.0, "the wind removes mass");
    assert!(
        loss2 < loss1,
        "the retry loses less: {loss2:e} vs {loss1:e}"
    );
    // The losses scale with the steps (one start-of-step rate, `mdot dt`).
    let ratio = loss1 / loss2;
    assert!((ratio - 2.0).abs() < 1e-6, "loss ratio {ratio}");
    // The accepted state is the retry's mass.
    assert_eq!(mass(e.state()).to_bits(), m[2].to_bits());
}

/// The bits of a state's structure and composition.
fn bits(s: &State) -> Vec<u64> {
    let n = s.x.n_species();
    s.ln_rho
        .iter()
        .chain(&s.ln_t)
        .chain(&s.ln_r)
        .chain(&s.lum)
        .chain(&s.dm)
        .map(|v| v.to_bits())
        .chain(
            (0..n)
                .flat_map(|i| (0..s.n_zones()).map(move |k| (i, k)))
                .map(|(i, k)| s.x.get(i, k).to_bits()),
        )
        .collect()
}

/// The accepted state of the second step (one forced retry, as above)
/// under `rule`, with the start mass `m0` (g) of that step given to the
/// rule through `start_mass` before the step.
fn second_step(rule: AlphaRule, start_mass: &Arc<Mutex<f64>>) -> State {
    let seen: Seen = Arc::default();
    let mut first = engine(5e5, &seen);
    let _ = accepted_dt(&mut first);
    let mut snap = first.snapshot();
    snap.state.dt = 9.7e6 * YEAR;
    *start_mass.lock().expect("lock") = mass(&snap.state);
    let mut e = engine_with(5e5, rule);
    e.restore(&snap).expect("restore");
    let cfg = config();
    set_wind(&mut e, &cfg, &Micro::new(&cfg).expect("microphysics"));
    let dt = accepted_dt(&mut e);
    assert_eq!(e.retries().solve, 1, "one retry: {:?}", e.retries());
    assert_eq!(dt, 4.85e6 * YEAR);
    e.state().clone()
}

/// A rule giving `hi` at every face on a state that lost less than
/// `1.15e29` g since the step's start (the retry, which loses `7.67e28`
/// g) and `lo` on one that lost more (the first try, `1.53e29` g); the
/// start state itself (no loss) also takes `hi`.
fn by_mass(hi: f64, lo: f64, start_mass: &Arc<Mutex<f64>>) -> AlphaRule {
    let m0 = Arc::clone(start_mass);
    Arc::new(move |v: &AlphaView<'_>| {
        let loss = *m0.lock().expect("lock") - mass(v.state);
        let a = if loss < 1.15e29 { hi } else { lo };
        Ok(Some(vec![a; v.state.n_zones()]))
    })
}

#[test]
fn the_retry_is_solved_with_the_alpha_of_its_own_state() {
    let m0 = Arc::new(Mutex::new(0.0));
    let constant = |a: f64| -> AlphaRule {
        Arc::new(move |v: &AlphaView<'_>| Ok(Some(vec![a; v.state.n_zones()])))
    };
    // The first try at 0.01, which leaves the overshoot scale height
    // unlimited, and the retry at 1.89, which limits it by the size of the
    // core, against both tries at one of the two.
    let mixed = bits(&second_step(by_mass(1.89, 0.01, &m0), &m0));
    let at_retry = bits(&second_step(constant(1.89), &m0));
    let at_first = bits(&second_step(constant(0.01), &m0));
    let differing = |a: &[u64], b: &[u64]| {
        assert_eq!(a.len(), b.len());
        a.iter().zip(b).filter(|(x, y)| x != y).count()
    };
    println!(
        "entries differing from the retry-alpha run: {}, from the \
         first-try-alpha run: {} (of {})",
        differing(&mixed, &at_retry),
        differing(&mixed, &at_first),
        mixed.len()
    );
    assert_eq!(
        differing(&mixed, &at_retry),
        0,
        "the accepted try used the retry's alpha"
    );
    assert!(differing(&mixed, &at_first) > 0, "and not the first try's");
}
