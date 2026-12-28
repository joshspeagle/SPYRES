// SPDX-License-Identifier: GPL-3.0-or-later
//! The core edge "where it applies" (`spyres_next_star::edge`), in short
//! runs: a case it does not support and a star without a hydrogen core are
//! the plain scheme's bit for bit, and the record's line names the reason.

use spyres_next_num::Exact;
use spyres_next_star::consts::YEAR;
use spyres_next_star::glitches::MinDMix;
use spyres_next_star::mlt::{Criterion, LedouxMlt};
use spyres_next_star::recipe::{
    CoreEdgeUse, CorrectorPass, PASS_TRIGGER_LAMBDA,
};
use spyres_next_star::run::{evolve, RunOutput};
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
