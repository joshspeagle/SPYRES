// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's `steps_before_use_TDC` (`#2225`): with `N > 0` a step runs
//! `'Cox'` at every face while its start model number is below `N` and TDC
//! after, chosen once per step (`star/private/evolve.f90:390-396`); the
//! `'Cox'` steps write their speeds as MESA's `mlt_vc`
//! (`star/private/turb_info.f90:266, 309`), so the first TDC step starts
//! from them.

use std::sync::Arc;

use spyres_next_engine::engine::{
    Acceptance, Prepared, StepPlan, TryResult, TryVerdict,
};
use spyres_next_engine::error::RetryCause;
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

/// The toy 1.5 Msun ZAMS (model 0, no speeds) at a step of `5e5` yr.
fn toy_start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 5e5 * YEAR;
    start
}

/// An engine from `start` under `option`, with `steps_before_use_tdc = n`.
fn engine(start: State, option: Option<MltOption>, n: u64) -> StarEngine {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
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

fn step(e: &mut StarEngine) {
    assert!(matches!(
        e.step().expect("step"),
        StepOutcome::Accepted { .. }
    ));
}

fn ready(p: Prepared) -> StepPlan {
    match p {
        Prepared::Ready(plan) => plan,
        Prepared::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

fn finished(r: TryResult) -> Vec<spyres_next_engine::budget::EstimatorTerm> {
    match r {
        TryResult::Finished(terms) => terms,
        TryResult::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

fn accepted(v: TryVerdict) -> Acceptance {
    match v {
        TryVerdict::Accept(a) => a,
        TryVerdict::Retry { dt, cause } => {
            panic!("unexpected retry at {dt}: {cause:?}")
        }
    }
}

/// The speeds an accepted step left: present, one per face, finite, not
/// negative, and some faces convective.
fn assert_speeds(s: &State) {
    let v = &s.field(MLT_VC).expect("speeds after a step").values;
    assert_eq!(v.len(), s.n_zones());
    assert!(v.iter().all(|x| x.is_finite() && *x >= 0.0), "{v:?}");
    assert!(v.iter().any(|x| *x > 0.0), "no convective face");
}

#[test]
fn the_step_that_makes_model_n_takes_tdc_exactly_when_n_minus_one_reaches_the_setting(
) {
    // N = 3 from model 0: the steps that make models 1, 2 and 3 run 'Cox'
    // at every face, as a 'Cox' run does, and keep their speeds; the step
    // that makes model 4 (start model 3 >= 3) takes TDC.
    let mut cox = engine(toy_start(), Some(MltOption::Cox), 0);
    let mut n3 = engine(toy_start(), None, 3);
    let mut n4 = engine(toy_start(), None, 4);
    for model in 1..=3 {
        step(&mut cox);
        step(&mut n3);
        step(&mut n4);
        assert_eq!(n3.state().model_number, model);
        same(
            &bits(n3.state(), false),
            &bits(cox.state(), false),
            &format!("model {model}: the switch run is not the 'Cox' run"),
        );
        assert!(cox.state().field(MLT_VC).is_none());
        assert_speeds(n3.state());
        same(&bits(n4.state(), true), &bits(n3.state(), true), "bits");
    }
    step(&mut cox);
    step(&mut n3);
    step(&mut n4);
    assert_ne!(
        bits(n3.state(), false),
        bits(n4.state(), false),
        "model 4: N = 3 took the same step as N = 4"
    );
    same(
        &bits(n4.state(), false),
        &bits(cox.state(), false),
        "model 4: N = 4 left 'Cox'",
    );
    assert_speeds(n3.state());
}

#[test]
fn a_start_beyond_n_takes_tdc_at_once_and_a_start_without_speeds_lacks_them_only_for_its_first_step(
) {
    // A state at model 5 with the speeds of five TDC steps.
    let mut lead = engine(toy_start(), None, 0);
    for _ in 0..5 {
        step(&mut lead);
    }
    let start = lead.state().clone();
    assert_eq!(start.model_number, 5);
    assert_speeds(&start);
    let mut tdc = engine(start.clone(), None, 0);
    let mut n3 = engine(start.clone(), None, 3);
    let mut n9 = engine(start.clone(), None, 9);
    let mut cox = engine(start.clone(), Some(MltOption::Cox), 0);
    step(&mut tdc);
    step(&mut n3);
    step(&mut n9);
    step(&mut cox);
    same(&bits(n3.state(), true), &bits(tdc.state(), true), "bits");
    same(&bits(n9.state(), false), &bits(cox.state(), false), "bits");
    assert_ne!(bits(n3.state(), false), bits(n9.state(), false));

    // The same start without speeds: its first step has none to start
    // from ('Cox' at every face, as MESA before `have_mlt_vc`,
    // evolve.f90:697-700), whatever N; the next has them.
    let mut bare = start;
    bare.fields.retain(|f| f.name != MLT_VC);
    let mut tdc = engine(bare.clone(), None, 0);
    let mut n3 = engine(bare.clone(), None, 3);
    let mut cox = engine(bare, Some(MltOption::Cox), 0);
    step(&mut tdc);
    step(&mut n3);
    step(&mut cox);
    same(&bits(n3.state(), true), &bits(tdc.state(), true), "bits");
    same(&bits(n3.state(), false), &bits(cox.state(), false), "bits");
    assert_speeds(n3.state());
    step(&mut tdc);
    step(&mut n3);
    step(&mut cox);
    same(&bits(n3.state(), true), &bits(tdc.state(), true), "bits");
    assert_ne!(bits(n3.state(), false), bits(cox.state(), false));
}

/// Takes one step of `e` whose first try (at the planned step) is rolled
/// back, checking it left the state as it was, and retried at half of it.
fn retried(e: &mut StarEngine) {
    let before = bits(e.state(), true);
    let mut p = ready(e.prepare_step().expect("prepare"));
    let half = 0.5 * p.dt();
    let _ = finished(e.try_step(&mut p).expect("try"));
    e.roll_back(&mut p, half, RetryCause::Event { name: "test" })
        .expect("roll back");
    same(
        &bits(e.state(), true),
        &before,
        "the rejected try changed the state",
    );
    let t = finished(e.try_step(&mut p).expect("retry"));
    let acc = accepted(e.assess_try(&mut p, &t).expect("assess"));
    e.commit(p, acc).expect("commit");
}

#[test]
fn a_rejected_try_leaves_no_speeds_and_its_retry_keeps_the_step_s_choice() {
    // A retry is compared with the same retry in runs whose choice at that
    // step is known: a 'Cox' run, and N = 4 (still 'Cox' at start model 3).
    let mut cox = engine(toy_start(), Some(MltOption::Cox), 0);
    let mut n3 = engine(toy_start(), None, 3);
    let mut n4 = engine(toy_start(), None, 4);
    for _ in 0..2 {
        step(&mut cox);
        step(&mut n3);
        step(&mut n4);
    }
    // Start model 2, the last 'Cox' step of N = 3: the retry stays 'Cox'.
    for e in [&mut cox, &mut n3, &mut n4] {
        retried(e);
    }
    same(
        &bits(n3.state(), false),
        &bits(cox.state(), false),
        "start model 2: the retry left 'Cox'",
    );
    assert_speeds(n3.state());
    // Start model 3, the first TDC step of N = 3 ('Cox' for N = 4): the
    // retry stays TDC.
    for e in [&mut cox, &mut n3, &mut n4] {
        retried(e);
    }
    same(
        &bits(n4.state(), false),
        &bits(cox.state(), false),
        "start model 3: N = 4 left 'Cox'",
    );
    assert_ne!(
        bits(n3.state(), false),
        bits(n4.state(), false),
        "start model 3: the retry of N = 3 fell back to 'Cox'"
    );
}
