// SPDX-License-Identifier: GPL-3.0-or-later
//! The swing trigger on the corrector pass (`#2226`,
//! `CorrectorPass::Triggered`): a run whose central
//! temperature does not swing takes the same steps, bit for bit, as a run
//! with the pass off.
//!
//! The star is the toy's relaxed 1.5 Msun ZAMS model at a coarse mesh (the
//! same eight species as `basic.net`, no capture needed).

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::state::State;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::recipe::{CorrectorPass, PASS_TRIGGER_LAMBDA};
use spyres_next_star::remesh::ConvBdyFunction;
use spyres_next_star::run::Micro;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e6 * YEAR;
    s
}

fn engine(cfg: &StarConfig) -> StarEngine {
    let micro = Micro::new(cfg).expect("microphysics");
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        std::sync::Arc::clone(&micro.net),
    );
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let mut e = Engine::new(
        comps,
        NoExtras,
        start(),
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
        .chain([s.age.to_bits(), s.dt.to_bits()])
        .collect()
}

/// Steps of `cfg` from the toy start: each accepted step's size and the
/// final state's bits.
fn run(cfg: &StarConfig, steps: usize) -> (Vec<u64>, Vec<u64>) {
    let mut e = engine(cfg);
    let dts = (0..steps)
        .map(|_| match e.step().expect("step") {
            StepOutcome::Accepted { dt, .. } => dt.to_bits(),
            StepOutcome::Terminated { reason } => {
                panic!("terminated: {reason}")
            }
        })
        .collect();
    (dts, bits(e.state()))
}

#[test]
fn the_pass_on_every_try_is_the_default_and_the_trigger_without_a_swing_changes_no_bit(
) {
    let default = StarConfig::new("basic.net", 0.02, 1.89);
    assert_eq!(default.corrector, CorrectorPass::HeldD);
    let mut on = default.clone();
    on.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
    let mut off = on.clone();
    off.corrector = CorrectorPass::Off;
    let (dt_on, s_on) = run(&on, 8);
    let (dt_off, s_off) = run(&off, 8);
    assert_eq!(dt_on, dt_off, "steps");
    assert!(s_on == s_off, "state differs");
    // The pass itself does change the state: the comparison can fail.
    let mut every = on.clone();
    every.corrector = CorrectorPass::HeldD;
    let (_, s_every) = run(&every, 8);
    assert!(s_every != s_off, "the pass on every try changed nothing");
}

/// The mesh function at convective boundaries reads the boundaries the last
/// transport found: a second pass that the trigger does not run must leave
/// those of the first, or the next remesh places its cells differently.
#[test]
fn a_pass_the_trigger_does_not_run_leaves_the_convective_boundaries_alone() {
    let mut on = StarConfig::new("basic.net", 0.02, 1.89);
    on.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
    on.remesh = true;
    let plain = on.clone();
    on.mesh_conv_bdy = Some(ConvBdyFunction {
        weight: 1.0,
        dq_limit: 3e-5,
        min_dt_yrs: 1e-3,
    });
    let mut off = on.clone();
    off.corrector = CorrectorPass::Off;
    let (dt_on, s_on) = run(&on, 8);
    let (dt_off, s_off) = run(&off, 8);
    assert_eq!(dt_on, dt_off, "steps");
    assert!(s_on == s_off, "state differs");
    // The mesh function acts on this star: the comparison can fail.
    let (_, s_plain) = run(&plain, 8);
    assert!(s_plain != s_off, "the boundaries changed nothing");
}

/// The local-error estimates take the last estimate as the last step's, so
/// a second pass in the same step is refused with them, whichever form it
/// has (`#2226`).
#[test]
fn local_error_estimates_refuse_a_second_pass() {
    let species = nuclides(&species_of_net("basic.net").expect("species"));
    let settings = |time, burn, corrector| {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.time_lte = time;
        cfg.burn_lte = burn;
        cfg.corrector = corrector;
        cfg.engine_settings(species.clone())
    };
    for pass in [
        CorrectorPass::HeldD,
        CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA),
    ] {
        for (time, burn) in [(true, false), (false, true)] {
            let e = settings(time, burn, pass).expect_err("refused");
            assert!(e.to_string().contains("local-error"), "{e}");
        }
        assert!(settings(false, false, pass).is_ok());
    }
    assert!(settings(true, true, CorrectorPass::Off).is_ok());
}

/// Without burning and mixing the second composition solve leaves every
/// mass fraction as the first did, so the first structure solve stands: the
/// run takes the steps of one without a second pass, bit for bit. (On a cold
/// planet the repeated solve failed at every step size.)
#[test]
fn a_second_pass_that_leaves_the_composition_alone_changes_no_bit() {
    let mut every = StarConfig::new("basic.net", 0.02, 1.89);
    every.burn_composition = false;
    every.mix_composition = false;
    every.corrector = CorrectorPass::HeldD;
    let mut off = every.clone();
    off.corrector = CorrectorPass::Off;
    assert_eq!(run(&every, 4), run(&off, 4));
}
