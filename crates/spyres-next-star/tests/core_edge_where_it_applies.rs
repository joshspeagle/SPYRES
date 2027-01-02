// SPDX-License-Identifier: GPL-3.0-or-later
//! The core edge "where it applies" (`spyres_next_star::edge`), in short
//! runs: a case it does not support and a star without a hydrogen core are
//! the plain scheme's bit for bit, and the record's line names the reason.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::glitches::MinDMix;
use spyres_next_star::hooks::{Declaration, StarHooks, TryAction, TryView};
use spyres_next_star::mlt::{Criterion, LedouxMlt};
use spyres_next_star::recipe::{
    CoreEdgeUse, CorrectorPass, PASS_TRIGGER_LAMBDA,
};
use spyres_next_star::run::{evolve, evolve_hooked, RunOutput};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 8;

/// A run of `mass` Msun with settings `set`, and the run record's line.
fn run(
    mass: f64,
    how: CoreEdgeUse,
    set: fn(&mut StarConfig),
) -> (RunOutput, Option<String>) {
    let toy = ToyConfig::baseline(mass).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    set(&mut cfg);
    cfg.core_edge_use = how;
    let line = cfg.resolve_core_edge();
    let _ = cfg.resolve_bdf2_core_h();
    let out =
        evolve::<Exact>(&cfg, start, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    (out, line)
}

/// Structure and composition of the final state, as bits.
fn bits(out: &RunOutput) -> Vec<u64> {
    let s = &out.final_state;
    let mut v: Vec<u64> = [&s.dm, &s.ln_t, &s.ln_rho, &s.ln_r, &s.lum]
        .iter()
        .flat_map(|c| c.iter().map(|x| x.to_bits()))
        .collect();
    for i in 0..s.x.n_species() {
        v.extend(s.x.species(i).iter().map(|x| x.to_bits()));
    }
    v
}

fn floor(c: &mut StarConfig) {
    c.min_d_mix = Some(MinDMix::default());
}

fn semiconvection(c: &mut StarConfig) {
    c.conv.criterion = Criterion::Ledoux(LedouxMlt {
        alpha_semiconvection: 0.1,
        thermohaline_coeff: 0.0,
        ..LedouxMlt::default()
    });
}

fn one_pass(c: &mut StarConfig) {
    c.corrector = CorrectorPass::Off;
}

fn triggered_pass(c: &mut StarConfig) {
    c.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
}

#[test]
fn an_unsupported_case_is_the_plain_scheme_bit_for_bit_and_its_line_says_why() {
    for (set, word) in [
        (floor as fn(&mut StarConfig), "min_D_mix"),
        (semiconvection, "alpha_semiconvection = 0.1"),
        (one_pass, "that pass is off"),
        (triggered_pass, "only triggered"),
    ] {
        let (off, none) = run(5.0, CoreEdgeUse::Off, set);
        assert!(none.is_none());
        let (on, line) = run(5.0, CoreEdgeUse::WhereItApplies, set);
        let line = line.expect("a line");
        assert!(line.contains(word), "{line}");
        assert!(bits(&off) == bits(&on), "{word}: the runs differ");
    }
}

#[test]
fn a_supported_star_has_the_edge_with_a_hydrogen_core_and_only_then() {
    // 5 Msun has a convective core: as asked for by name, not the plain run.
    let off = run(5.0, CoreEdgeUse::Off, |_| {}).0;
    let on = run(5.0, CoreEdgeUse::WhereItApplies, |_| {}).0;
    let named = run(5.0, CoreEdgeUse::Named, |_| {}).0;
    assert!(bits(&on) == bits(&named), "by name differs");
    assert!(bits(&on) != bits(&off), "the edge did nothing");
    // 1 Msun has a radiative centre: the plain run, BDF2 burning off too.
    let off = run(1.0, CoreEdgeUse::Off, |_| {}).0;
    let on = run(1.0, CoreEdgeUse::WhereItApplies, |_| {}).0;
    assert!(bits(&on) == bits(&off), "the edge acted without a core");
}

fn central_h(c: &mut StarConfig) {
    c.bdf2_burn_core_h = true;
}

fn gas(c: &mut StarConfig) {
    c.winds.mass_change = 1e-9;
}

fn gas_central_h(c: &mut StarConfig) {
    gas(c);
    central_h(c);
}

/// The burn's scheme and the edge's word of every step.
fn words(out: &RunOutput) -> Vec<(&'static str, &'static str)> {
    out.steps
        .iter()
        .map(|r| (r.burn_scheme.expect("scheme"), r.core_edge.expect("edge")))
        .collect()
}

#[test]
fn second_order_burning_acts_in_a_radiative_hydrogen_core_too() {
    // 1 Msun has a radiative centre: second order from the second step on.
    let plain = run(1.0, CoreEdgeUse::WhereItApplies, |_| {}).0;
    let all = run(1.0, CoreEdgeUse::WhereItApplies, central_h).0;
    let w = words(&all);
    assert_eq!(w[0], ("no history", "no hydrogen core"));
    assert!(
        w[1..].iter().all(|v| *v == ("bdf2", "no hydrogen core")),
        "{w:?}"
    );
    assert!(bits(&all) != bits(&plain), "second order did nothing");
    // 5 Msun has a convective core in every step: nothing changes.
    let plain = run(5.0, CoreEdgeUse::WhereItApplies, |_| {}).0;
    let all = run(5.0, CoreEdgeUse::WhereItApplies, central_h).0;
    assert!(words(&all).iter().all(|v| v.1 == "edge"), "a step without");
    assert!(bits(&all) == bits(&plain), "the runs differ");
}

static DECLARATION: Declaration = Declaration {
    extras_sha256: "test",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Refuses the first try of the steps that make models `at`.
struct Refuse {
    at: Vec<u64>,
}

impl StarHooks for Refuse {
    fn declaration(&self) -> &Declaration {
        &DECLARATION
    }

    fn redoes(&self) -> bool {
        true
    }

    fn check_try(&mut self, view: &TryView<'_>) -> Result<TryAction, String> {
        let n = self.at.len();
        self.at.retain(|m| *m != view.model_number);
        Ok(if self.at.len() < n {
            TryAction::Redo
        } else {
            TryAction::Keep
        })
    }
}

/// 1 Msun without a hydrogen core, twelve steps from `1e6` yr with the
/// remesher on and second-order burning with central hydrogen, refusing `refuse`
/// tries.
fn long_run(refuse: usize) -> RunOutput {
    let toy = ToyConfig::baseline(1.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    let first = start.model_number + 1;
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    cfg.remesh = true;
    cfg.core_edge_use = CoreEdgeUse::WhereItApplies;
    cfg.bdf2_burn_core_h = true;
    let _ = (cfg.resolve_core_edge(), cfg.resolve_bdf2_core_h());
    let mut hooks = Refuse {
        at: [4, 5, 9][..refuse].iter().map(|k| first + k).collect(),
    };
    let out = evolve_hooked::<Exact>(
        &cfg,
        start,
        0.0,
        12,
        |_, _, _| {},
        Some(&mut hooks),
    )
    .expect("run");
    assert_eq!(out.steps.len(), 12, "stopped early: {}", out.stop);
    assert!(hooks.at.is_empty(), "never refused: {:?}", hooks.at);
    out
}

#[test]
fn a_step_after_a_remesh_and_a_step_tried_again_burn_second_order() {
    let plain = long_run(0);
    let remeshed: Vec<_> = plain
        .steps
        .iter()
        .skip(1)
        .filter(|r| r.remap.is_some())
        .map(|r| r.burn_scheme)
        .collect();
    assert!(!remeshed.is_empty(), "no remesh: the check is empty");
    assert!(
        remeshed.iter().all(|s| *s == Some("bdf2")),
        "after a remesh: {remeshed:?}"
    );
    let again = long_run(3);
    assert_eq!(again.wasted.tries, plain.wasted.tries + 3);
    assert_eq!(words(&again), words(&plain));
    assert!(bits(&again) == bits(&plain), "a refused try left a trace");
}

#[test]
fn without_a_hydrogen_core_a_star_adding_gas_burns_backward_euler_by_name() {
    let plain = run(1.0, CoreEdgeUse::WhereItApplies, gas).0;
    let all = run(1.0, CoreEdgeUse::WhereItApplies, gas_central_h).0;
    let w = words(&all);
    assert!(
        w.iter().all(|v| *v == ("gas added", "no hydrogen core")),
        "{w:?}"
    );
    assert!(bits(&all) == bits(&plain), "the runs differ");
}

#[test]
fn asked_for_by_name_an_unsupported_case_stops_at_a_hydrogen_core() {
    let toy = ToyConfig::baseline(5.0).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e5 * YEAR;
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    floor(&mut cfg);
    cfg.core_edge_use = CoreEdgeUse::Named;
    assert!(cfg
        .resolve_core_edge()
        .expect("a line")
        .contains("min_D_mix"));
    let said = match evolve::<Exact>(&cfg, start, 0.0, STEPS, |_, _, _| {}) {
        Ok(out) => {
            assert!(out.steps.is_empty(), "a step was accepted");
            out.stop.to_string()
        }
        Err(e) => e.to_string(),
    };
    assert!(said.contains("hydrogen core appeared"), "{said}");
    assert!(said.contains("min_D_mix"), "{said}");
}
