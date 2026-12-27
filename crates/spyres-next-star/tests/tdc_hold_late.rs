// SPDX-License-Identifier: GPL-3.0-or-later
//! The default TDC hold (`#2378`, [`spyres_next_star::tdc_hold`]) as a last
//! resort: a solve that converges within 11 iterations keeps every bit of
//! MESA's root choice with the hold on.

use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::conv_speed::MLT_VC;
use spyres_next_star::mlt::MltOption;
use spyres_next_star::tdc::TdcControls;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// The toy 1.5 Msun ZAMS (model 0, no speeds) at a step of `1e4` yr.
fn toy_start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 5e5 * YEAR;
    start
}

/// An engine from `start` under `option`, with `steps_before_use_tdc = n`
/// and the hold `hold`.
fn engine(
    start: State,
    option: Option<MltOption>,
    n: u64,
    hold: bool,
) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.tdc_hold = hold;
    cfg.conv.option = option
        .unwrap_or_else(|| MltOption::Tdc(TdcControls::mesa(cfg.conv.alpha)));
    cfg.steps_before_use_tdc = n;
    let micro = spyres_next_star::run::Micro::new(&cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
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
    e
}

/// The state's bits: structure, composition, age, model number, and with
/// `fields` the next step and every field.
fn bits(s: &State, fields: bool) -> Vec<u64> {
    let mut out = Vec::new();
    for v in [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum] {
        out.extend(v.iter().map(|x| x.to_bits()));
    }
    for sp in 0..s.x.n_species() {
        out.extend(s.x.species(sp).iter().map(|x| x.to_bits()));
    }
    out.push(s.age.to_bits());
    out.push(s.model_number);
    if fields {
        out.push(s.dt.to_bits());
        for f in &s.fields {
            out.extend(f.values.iter().map(|x| x.to_bits()));
        }
    }
    out
}

/// Equal bits, or the first index where they differ.
#[track_caller]
fn same(a: &[u64], b: &[u64], what: &str) {
    if a != b {
        let i = a.iter().zip(b).position(|(x, y)| x != y);
        panic!(
            "{what}: lengths {} and {}, first difference at {i:?}",
            a.len(),
            b.len()
        );
    }
}

#[test]
fn a_solve_within_eleven_iterations_keeps_every_bit_with_the_hold_on() {
    assert!(
        StarConfig::new("basic.net", 0.02, 1.89).tdc_hold,
        "the hold is on by default"
    );
    assert_eq!(
        StarConfig::new("basic.net", 0.02, 1.89).tdc_hold_after_iter,
        10
    );
    // TDC from the second step on, which starts from the first step's
    // 'Cox' speeds, so every later solve has faces with a start speed.
    let mut on = engine(toy_start(), None, 1, true);
    let mut off = engine(toy_start(), None, 1, false);
    for model in 1..=6 {
        let (tries, iters) = (on.work().tries, on.work().iterations);
        if model > 1 {
            let v = &on.state().field(MLT_VC).expect("speeds").values;
            assert!(
                v.iter().any(|x| *x > 0.0),
                "model {model}: no start speed"
            );
        }
        for e in [&mut on, &mut off] {
            assert!(matches!(
                e.step().expect("step"),
                StepOutcome::Accepted { .. }
            ));
        }
        assert_eq!(on.work().tries - tries, 1, "model {model}: one try");
        let n = on.work().iterations - iters;
        // The first step runs 'Cox' (no start speeds, nothing to hold).
        assert!(model == 1 || n < 11, "model {model}: {n} iterations");
        same(
            &bits(on.state(), true),
            &bits(off.state(), true),
            &format!("model {model}: the hold changed a short solve"),
        );
    }
    assert_eq!(on.work(), off.work(), "the hold changed the work");
}
