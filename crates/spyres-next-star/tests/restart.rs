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

use spyres_next_engine::engine::EngineSnapshot;
use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::mesh::MassRate;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::compose::SharedScheme;
use spyres_next_star::consts::{M_SUN, YEAR};
use spyres_next_star::recipe::{
    CoreEdgeUse, CorrectorPass, Guess, StartEnergy, PASS_TRIGGER_LAMBDA,
};
use spyres_next_star::response::ResponseCorrector;
use spyres_next_star::run::{load_start, Micro};
use spyres_next_star::snap::Reader;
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
                let mut cfg = default_config();
                // The shared start is a fixture: it does not follow the
                // default pass.
                cfg.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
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
    // The estimates refuse a second pass (`#2226`).
    cfg.corrector = CorrectorPass::Off;
    cfg.burn_lte = true;
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_under_bdf2() {
    // Reads the held energy change and radii of the previous step: the
    // restored engine takes BDF2 on its first step, not backward Euler.
    let mut cfg = default_config();
    cfg.energy_form = spyres_next_star::physics::EnergyForm::TotalEnergy;
    cfg.time_scheme = spyres_next_star::physics::TimeScheme::Bdf2;
    check_restart(&cfg);
    // Not vacuous: the same steps under backward Euler end elsewhere.
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut be_cfg = cfg.clone();
    be_cfg.time_scheme = spyres_next_star::physics::TimeScheme::BackwardEuler;
    let (mut x, mut y) = (
        engine(&cfg, &micro, start_state()),
        engine(&be_cfg, &micro, start_state()),
    );
    for _ in 0..4 {
        let _ = (step(&mut x), step(&mut y));
    }
    assert_ne!(diff(x.state(), y.state()), "", "BDF2 changed nothing");
}

/// Step sizes of the schedule tests, in units of the first step.
const SCHEDULE: [f64; 11] =
    [1.0, 1.3, 0.8, 1.5, 0.9, 1.2, 1.1, 0.7, 1.4, 1.0, 1.25];

#[test]
fn restore_continues_bit_identically_on_a_step_schedule() {
    // Reads the controller's position in the schedule: a restored engine
    // built with the whole schedule must not start it again.
    let mut cfg = default_config();
    cfg.schedule = SCHEDULE.iter().map(|f| f * 4.8e4 * YEAR).collect();
    check_restart(&cfg);
}

#[test]
fn restore_continues_bit_identically_with_split_composition() {
    let mut cfg = default_config();
    cfg.coupled_composition = false;
    // Predictive mixing (the new-setup default) needs the coupled
    // composition: MESA's boundary rule here.
    cfg.predictive = spyres_next_star::predictive::Predictive::default();
    cfg.guess = Guess::Predict;
    cfg.cache_target = 1e-6;
    check_restart(&cfg);
}

/// BDF2 for the burn and mixing (`#2226`, lab departure A'): its start
/// compositions are in the snapshot.
#[test]
fn restore_continues_bit_identically_with_the_bdf2_burn() {
    let mut cfg = default_config();
    cfg.bdf2_burn = true;
    check_restart(&cfg);
}

/// The core edge where it applies, on a 1.2 Msun star that loses its small
/// convective core in the second step and has one again from the third: a
/// restart after any of the first steps, so just before and just after the
/// core's end and its birth, continues bit for bit.
#[test]
fn restore_continues_bit_identically_across_the_core_edges_end_and_birth() {
    check_restart_across_the_core(false);
}

/// The same star, second order with central hydrogen: the burn history
/// lives through the core's end and birth, and through each restart.
#[test]
fn restore_continues_bit_identically_with_central_hydrogen_bdf2() {
    check_restart_across_the_core(true);
}

fn check_restart_across_the_core(central_h: bool) {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.predictive.sets.clear();
    cfg.core_edge_use = CoreEdgeUse::WhereItApplies;
    assert!(cfg.resolve_core_edge().is_some_and(|l| l.contains("on")));
    cfg.bdf2_burn_core_h = central_h;
    assert_eq!(cfg.resolve_bdf2_core_h().is_some(), central_h);
    let toy = ToyConfig::baseline(1.2).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 2e6 * YEAR;
    let micro = Micro::new(&cfg).expect("microphysics");
    let build = || {
        let species =
            nuclides(&species_of_net(&cfg.net_name).expect("species"));
        let comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let word = (
            comps.physics.burn_scheme.clone().expect("a record"),
            comps.transport.edge_record.clone().expect("a record"),
        );
        let mut e: StarEngine = Engine::new(
            comps,
            NoExtras,
            start.clone(),
            cfg.engine_settings(species).expect("settings"),
        )
        .expect("engine");
        e.set_composition_sensitivity(
            cfg.composition_sensitivity().expect("sensitivity"),
        )
        .expect("sensitivity");
        (e, word)
    };
    let run =
        |e: &mut StarEngine, word: &(SharedScheme, SharedScheme), n: usize| {
            (0..n)
                .map(|_| {
                    let said = step(e);
                    let get = |s: &SharedScheme| {
                        s.lock().expect("record").expect("a word")
                    };
                    (said, get(&word.0), get(&word.1))
                })
                .collect::<Vec<_>>()
        };
    const STEPS: usize = 7;
    let (mut plain, word) = build();
    let steps = run(&mut plain, &word, STEPS);
    let edge: Vec<bool> = steps.iter().map(|s| s.2 == "edge").collect();
    assert!(edge.windows(2).any(|w| w[0] && !w[1]), "no end: {edge:?}");
    let birth = edge.windows(2).position(|w| !w[0] && w[1]).expect("birth");
    if central_h {
        // The burn history outlives the core and is there at its birth.
        assert_eq!(steps[0].1, "no history");
        assert!(steps[1..].iter().all(|s| s.1 == "bdf2"), "{steps:?}");
    } else {
        // The new core starts without the old one's burn history.
        assert_eq!(steps[birth + 1].1, "no history");
    }
    for at in 1..STEPS {
        let (mut a, word) = build();
        let _ = run(&mut a, &word, at);
        let snap = a.snapshot();
        let (mut b, word) = build();
        b.restore(&snap).expect("restore");
        assert_eq!(run(&mut b, &word, STEPS - at), steps[at..], "after {at}");
        assert_eq!(diff(plain.state(), b.state()), "", "after {at}");
    }
}

/// The Ledoux criterion with MESA's composition term (`#2225`, P3a).
fn ledoux_config() -> StarConfig {
    let mut cfg = default_config();
    cfg.conv.criterion = spyres_next_star::mlt::Criterion::Ledoux(
        spyres_next_star::mlt::LedouxMlt::default(),
    );
    cfg
}

#[test]
fn restore_continues_bit_identically_under_the_ledoux_criterion() {
    // The held composition term is not part of the snapshot: the restored
    // engine computes it from the restored start state.
    check_restart(&ledoux_config());
}

#[test]
fn the_ledoux_restart_tests_start_from_a_nonzero_composition_term() {
    // Not vacuous: the start state has composition gradients.
    let cfg = ledoux_config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let (d, _) = micro.evaluate(start_state()).expect("evaluate");
    let glc = micro.composition_term(start_state(), &d).expect("term");
    let n = glc.iter().filter(|v| **v != 0.0).count();
    assert!(n >= 10, "only {n} faces with a composition term");
}

#[test]
fn restore_continues_bit_identically_under_ledoux_with_a_corrector_pass() {
    // Two passes per try: the second pass holds the first pass's term.
    let mut cfg = ledoux_config();
    cfg.corrector = CorrectorPass::HeldD;
    cfg.passes = 2;
    cfg.keep_first_pass_d = true;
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
    for (f, g) in a.fields.iter().zip(&b.fields) {
        cmp(f.name, &f.values, &g.values);
    }
    if a.fields.len() != b.fields.len() {
        let _ =
            write!(out, "fields: {} and {}; ", a.fields.len(), b.fields.len());
    }
    out
}

/// Time-dependent convection at MESA's defaults (`#2225`, P4).
fn tdc_config() -> StarConfig {
    let mut cfg = default_config();
    cfg.conv.option = spyres_next_star::mlt::MltOption::Tdc(
        spyres_next_star::tdc::TdcControls::mesa(cfg.conv.alpha),
    );
    cfg
}

#[test]
fn restore_continues_bit_identically_with_time_dependent_convection() {
    // The start speeds are the state's own field, so the snapshot's state
    // carries them; the start state has none, so the first step runs Cox
    // and the field appears at its end (the wind moves the outer faces,
    // which fall back to Cox at every step).
    check_restart(&tdc_config());
}

#[test]
fn restore_continues_bit_identically_with_tdc_and_a_corrector_pass() {
    // Two passes per try: the hook runs after the second, so the speeds
    // come from the final structure; the restart still holds.
    let mut cfg = tdc_config();
    cfg.corrector = CorrectorPass::HeldD;
    cfg.passes = 2;
    cfg.keep_first_pass_d = true;
    check_restart(&cfg);
}

#[test]
fn time_dependent_convection_carries_speeds_and_changes_the_run() {
    // Not vacuous: after the first step the state carries one speed per
    // face, convective faces among them, and the run differs from the
    // Henyey run of the same steps.
    let cfg = tdc_config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut t = engine(&cfg, &micro, start_state());
    let mut h = engine(&default_config(), &micro, start_state());
    assert!(t.state().field("mlt_vc").is_none());
    for _ in 0..3 {
        let _ = (step(&mut t), step(&mut h));
    }
    let v = &t.state().field("mlt_vc").expect("speeds").values;
    assert_eq!(v.len(), t.state().n_zones());
    let n = v.iter().filter(|x| **x > 0.0).count();
    assert!(n >= 10, "only {n} convective faces");
    assert!(h.state().field("mlt_vc").is_none());
    let mut a = t.state().clone();
    a.fields.clear();
    assert_ne!(diff(&a, h.state()), "", "TDC changed nothing");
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

/// The composer's start-state meshes in an engine snapshot: per start
/// state (this step's, the previous step's), whether it is on the current
/// mesh and its cell-centre mass fractions ([`spyres_next_star::compose::Composer::snapshot`]).
fn start_meshes(snap: &EngineSnapshot) -> Vec<(bool, Vec<f64>)> {
    let data = &snap
        .components
        .iter()
        .find(|(n, _)| *n == "star-convective-mixing")
        .expect("mixing component")
        .1;
    let mut r = Reader::new(data);
    for _ in 0..2 {
        if r.tag().expect("start tag") {
            let _ = (r.num(), r.vec(), r.vec());
        }
    }
    if r.tag().expect("change tag") {
        let _ = (r.num(), r.num(), r.pairs());
    }
    if r.tag().expect("previous change tag") {
        let _ = (r.pairs(), r.num());
    }
    let out = (0..2)
        .map(|_| {
            assert!(r.tag().expect("mesh tag"), "start mesh missing");
            (r.tag().expect("current tag"), r.vec().expect("mesh"))
        })
        .collect();
    r.finish().expect("whole snapshot read");
    out
}

/// Checks [`check_restart`] and that the restore is tested where it
/// matters: in the first step after the snapshot the remesher moved cells
/// (the start mesh differs from the snapshot's) and the prediction used
/// the previous start state carried through that remesh onto the new mesh
/// (on the current mesh, the same as this step's start), not one
/// interpolated from the old mesh.
fn check_restart_with_a_carried_start(cfg: &StarConfig) {
    check_restart_with_a_carried_start_at(cfg, 6);
}

fn check_restart_with_a_carried_start_at(cfg: &StarConfig, snap_step: usize) {
    check_restart(cfg);
    let micro = Micro::new(cfg).expect("microphysics");
    let mut e = engine(cfg, &micro, start_state());
    for _ in 0..snap_step {
        let _ = step(&mut e);
    }
    let before = start_meshes(&e.snapshot());
    let _ = step(&mut e);
    let after = start_meshes(&e.snapshot());
    // Mass fractions of the two meshes, compared above the wind's change
    // of a cell's `q` in one step (about its mass loss over the star's
    // mass, 5e-8 here).
    let differ = |p: &[f64], q: &[f64]| {
        p.len() != q.len() || p.iter().zip(q).any(|(a, b)| (a - b).abs() > 1e-6)
    };
    assert!(
        differ(&before[0].1, &after[0].1),
        "no cell moved in the first step after the snapshot"
    );
    assert!(after[1].0, "the previous start state is not on this mesh");
    assert!(
        !differ(&after[1].1, &after[0].1),
        "the previous start was not carried onto this step's mesh"
    );
}

#[test]
fn restore_continues_bit_identically_with_remeshing() {
    // The remesher keeps the mesh functions of the accepted state (the
    // structure's last iterate, `#2225`) and the wind mesh's state in its
    // snapshot, so a restored engine must remesh exactly as the original
    // did. At `mesh_delta_coeff = 1`, 0.7, 0.5 and 0.4 no cell moves in
    // the step after the snapshot (from the seventh step on the mesh
    // holds; 0.5 refined there while the largest cell did not scale with
    // the coefficient); at 0.3 the remesher is still refining there, so
    // the restore is tested across a remesh.
    let mut cfg = default_config();
    // Which step remeshes depends on the trajectory: pinned to the one this
    // setup was chosen on. The default pass is restored across a remesh in
    // `a_remesh_right_after_a_restore_plans_as_the_original_did`.
    cfg.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.3;
    // Under the smooth planner the mesh settles before step 7, so snapshot
    // right after step 2 while cells are still moving.
    check_restart_with_a_carried_start_at(&cfg, 2);
}

#[test]
fn restore_continues_bit_identically_with_remeshing_and_the_response_corrector()
{
    // The response corrector keeps nothing between tries; on a schedule
    // (it is refused under error control), with remeshing, both its second
    // pass and its skip must occur. The steps are long enough for that on
    // the default mesh: at 1e5 yr and below every second pass is skipped
    // since cells split with slopes and by the neighbour ratio. The second
    // pass is off by default (`#2226`); it runs here at its former
    // threshold `1e-4`, without the step control, which would reject the
    // tries the pass is for.
    let mut cfg = default_config();
    cfg.remesh = true;
    cfg.corrector = CorrectorPass::Response(ResponseCorrector {
        second_pass_above: 1e-4,
        reject_est_above: f64::INFINITY,
        reject_clip_above: f64::INFINITY,
        est_order: 0.0,
        ..ResponseCorrector::default()
    });
    cfg.schedule = SCHEDULE.iter().map(|f| f * 2e5 * YEAR).collect();
    check_restart_with_a_carried_start(&cfg);
    let t = cfg.safeguards.tally();
    assert!(
        t.response_passes > 0 && t.response_skipped > 0,
        "second passes run {}, skipped {}",
        t.response_passes,
        t.response_skipped
    );
}

#[test]
fn restore_continues_bit_identically_with_the_response_corrector_step_control()
{
    // The default corrector: no second pass, the step control rejects the
    // tries whose estimated neglected burn energy is over its limit and
    // sets the retry step; the bound lives within one step, so a restore
    // between steps carries nothing of it (`#2226`).
    let mut cfg = default_config();
    cfg.remesh = true;
    // Off-by-default response corrector is refused loudly on a coarse toy start
    // being re-cut by the smooth planner; pin planner to targets (D2 stays on).
    cfg.mesh_smooth_planner = false;
    cfg.mesh_smooth_delta_scale = 1.0;
    cfg.mesh_smooth_target_ratio_cap = None;
    cfg.corrector = CorrectorPass::Response(ResponseCorrector::default());
    cfg.schedule = SCHEDULE.iter().map(|f| f * 2e5 * YEAR).collect();
    check_restart_with_a_carried_start(&cfg);
    let t = cfg.safeguards.tally();
    assert!(
        t.response_rejected > 0 && t.response_passes == 0,
        "tries rejected {}, second passes run {}",
        t.response_rejected,
        t.response_passes
    );
}

/// The remesher's part of a snapshot.
fn mesh_part(snap: &spyres_next_engine::engine::EngineSnapshot) -> Vec<u64> {
    snap.components
        .iter()
        .find(|c| c.0 == "star-remesh")
        .expect("the remesher's snapshot")
        .1
        .iter()
        .map(|v| v.to_bits())
        .collect()
}

#[test]
fn a_remesh_right_after_a_restore_plans_as_the_original_did() {
    // The first step after the restore remeshes, and its plan reads the
    // mesh functions held in the snapshot: they come back bit for bit, and
    // the remapped start, its microphysics and the step are the
    // original's. With the default second pass and with the trigger, each
    // at mesh coefficients whose run remeshes after the third step.
    for (corrector, deltas) in [
        (CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA), &[1.0][..]),
        (CorrectorPass::HeldD, &[0.7, 0.5][..]),
    ] {
        for delta in deltas {
            let mut cfg = default_config();
            cfg.remesh = true;
            cfg.corrector = corrector;
            cfg.mesh_delta_coeff = *delta;
            check_remesh_after_restore(&cfg);
        }
    }
}

#[test]
fn restore_continues_bit_identically_with_mesa_burning_factors_of_the_mesh() {
    // With MESA's burning factors the held mesh functions include the last
    // iterate's burning categories (`#2225`): in the snapshot, and a plan
    // right after a restore reads them as the original's did. The carried
    // start through a remesh does not depend on the factors and is checked
    // without them (`restore_continues_bit_identically_with_remeshing`);
    // here the remeshing step is found by `check_remesh_after_restore`.
    let mut cfg = default_config();
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.5;
    cfg.mesh_burn = Some(spyres_next_star::remesh::BurnFactors::default());
    check_restart(&cfg);
    // Meshes on which the star remeshes after the third step: with MESA's
    // three-region wind rule (`#2382`) it does not at 1.0.
    let nz = start_state().n_zones();
    for delta in [0.7, 0.6, 0.5] {
        cfg.mesh_delta_coeff = delta;
        let n = check_remesh_after_restore(&cfg);
        assert!(
            n > (2 + spyres_next_engine::micro::NUM_EPS_CATEGORIES) * nz / 2,
            "{n} numbers in the remesher's snapshot: no categories held"
        );
    }
}

/// Runs to the first remeshing step after the third, restores the snapshot
/// taken before it into a fresh engine and checks that the restored step
/// plans, remaps and steps as the original; returns the length of the
/// remesher's part of the snapshot.
fn check_remesh_after_restore(cfg: &StarConfig) -> usize {
    let cfg = cfg.clone();
    let start = start_state();
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut a = engine(&cfg, &micro, start);
    // A snapshot before every step, kept from the first step (after the
    // third) that remeshes.
    let mut found = None;
    for n in 0..40 {
        let snap = a.snapshot();
        let st = step(&mut a);
        if n >= 3 && a.remeshed_start().is_some() {
            found = Some((snap, st));
            break;
        }
    }
    let (snap, step_a) = found.expect("no remesh in 40 steps");
    assert!(
        !mesh_part(&snap).is_empty(),
        "no mesh functions in the snapshot: the plan would evaluate"
    );
    let (sa, da) = a.remeshed_start().expect("remeshed");
    let (sa, da) = (sa.clone(), held(da));
    let mut b = engine(&cfg, &micro, start);
    b.restore(&snap).expect("restore");
    assert_eq!(
        mesh_part(&b.snapshot()),
        mesh_part(&snap),
        "restored mesh functions differ"
    );
    let step_b = step(&mut b);
    let (sb, db) = b.remeshed_start().expect("the restored step remeshes");
    assert_eq!(diff(&sa, sb), "", "remapped starts differ");
    assert_eq!(held(db), da, "microphysics after the remesh differ");
    assert_eq!(step_b, step_a, "steps differ");
    assert_eq!(diff(a.state(), b.state()), "", "restored run differs");
    mesh_part(&snap).len()
}

#[test]
fn restore_continues_bit_identically_with_remeshing_and_the_old_start_energy() {
    let mut cfg = default_config();
    cfg.remesh = true;
    cfg.start_energy = StartEnergy::TrialComposition;
    check_restart(&cfg);
}

/// MESA's timestep limits on (`#2226`): the low-pass controller's memory
/// (`dt_old`, `dt_limit_ratio_old`), the hold after a retry and the
/// near-ZAMS gate's `L_nuc / L` must survive a restore.
fn mesa_limits_config(clamps: bool) -> StarConfig {
    let mut cfg = default_config();
    cfg.mesa_limits = true;
    cfg.mesa_controls.varcontrol_target = 1e-4;
    if !clamps {
        // Off, so that the filtered step is taken and its memory shows.
        cfg.mesa_controls.max_timestep_factor = 0.0;
        cfg.mesa_controls.min_timestep_factor = 0.0;
    }
    cfg
}

#[test]
fn restore_continues_bit_identically_with_mesa_limits_at_the_default_clamps() {
    check_restart(&mesa_limits_config(true));
}

#[test]
fn restore_continues_bit_identically_with_mesa_limits_and_the_clamps_off() {
    check_restart(&mesa_limits_config(false));
}

/// Two engines with different stars in one process, stepped alternately,
/// take the same steps as each run alone: no limit state is shared.
#[test]
fn two_stars_stepping_alternately_with_mesa_limits_match_their_solo_runs() {
    let cfg_a = mesa_limits_config(false);
    let mut cfg_b = mesa_limits_config(false);
    cfg_b.mesa_controls.varcontrol_target = 3e-4;
    let micro = Micro::new(&cfg_a).expect("microphysics");
    let start_a = start_state();
    let mut start_b = start_a.clone();
    start_b.dt *= 0.5;
    let n = 6;
    let solo = |cfg: &StarConfig, start: &State| -> Vec<String> {
        let mut e = engine(cfg, &micro, start);
        (0..n).map(|_| step(&mut e)).collect()
    };
    let (solo_a, solo_b) = (solo(&cfg_a, start_a), solo(&cfg_b, &start_b));
    assert_ne!(solo_a, solo_b, "the two stars must differ");
    let mut a = engine(&cfg_a, &micro, start_a);
    let mut b = engine(&cfg_b, &micro, &start_b);
    let (mut alt_a, mut alt_b) = (Vec::new(), Vec::new());
    for _ in 0..n {
        alt_a.push(step(&mut a));
        alt_b.push(step(&mut b));
    }
    assert_eq!(alt_a, solo_a, "star A changed by stepping beside star B");
    assert_eq!(alt_b, solo_b, "star B changed by stepping beside star A");
}

/// MESA's mixing stages on the mixing table (`#2225`, P3a): the glitch
/// removal, exponential overshooting and the `min_D_mix` floor.
fn mixing_stages_config() -> StarConfig {
    use spyres_next_star::overshoot::{
        BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };
    let mut cfg = default_config();
    cfg.glitches = Some(spyres_next_star::glitches::Glitches::default());
    cfg.min_d_mix = Some(spyres_next_star::glitches::MinDMix::default());
    cfg.overshoot.sets = vec![OvershootSet {
        scheme: Scheme::Exponential,
        zone_type: ZoneType::Any,
        zone_loc: ZoneLoc::Any,
        bdy_loc: BdyLoc::Any,
        f: 0.014,
        f0: 0.004,
        d0: 0.0,
        delta0: 1.0,
    }];
    cfg
}

#[test]
fn restore_continues_bit_identically_with_mesa_mixing_stages() {
    check_restart(&mixing_stages_config());
}

/// `steps` accepted steps of `cfg` from the common start: the step
/// records and the final state.
fn run(cfg: &StarConfig, steps: usize) -> (Vec<String>, State) {
    let micro = Micro::new(cfg).expect("microphysics");
    let mut e = engine(cfg, &micro, start_state());
    let s = (0..steps).map(|_| step(&mut e)).collect();
    (s, e.state().clone())
}

#[test]
fn the_mixing_table_with_no_stage_acting_gives_the_plain_run_bit_for_bit() {
    use spyres_next_star::overshoot::{
        BdyLoc, OvershootSet, Scheme, ZoneLoc, ZoneType,
    };
    // An overshoot set that matches no zone (no helium-burning zone):
    // the table path runs and changes nothing.
    let mut cfg = default_config();
    cfg.overshoot.sets = vec![OvershootSet {
        scheme: Scheme::Exponential,
        zone_type: ZoneType::BurnHe,
        zone_loc: ZoneLoc::Any,
        bdy_loc: BdyLoc::Any,
        f: 0.014,
        f0: 0.004,
        d0: 0.0,
        delta0: 1.0,
    }];
    let (sp, plain) = run(&default_config(), 4);
    let (st, table) = run(&cfg, 4);
    assert_eq!(st, sp, "steps differ");
    assert_eq!(diff(&table, &plain), "", "states differ");
    // Not vacuous: with the stages acting, the run differs.
    let (_, acting) = run(&mixing_stages_config(), 4);
    assert_ne!(
        diff(&acting, &plain),
        "",
        "the mixing stages changed nothing"
    );
}

#[test]
fn the_rows_and_the_mixing_evaluate_a_tdc_face_with_the_same_bits() {
    // Condition of the TDC hook (`#2225`): for the same face and state the
    // structure's rows and the mixing coefficients take the same speed,
    // D and gradT. Here both evaluate the state after three TDC steps
    // (with start speeds, a wind moving the outer faces), the rows as the
    // structure prepared for the step, the mixing from the structure's
    // shared start.
    use spyres_next_engine::assembly::RowContributor;
    use spyres_next_engine::physics::Physics;
    use spyres_next_engine::products::StepProducts;
    use spyres_next_num::{CostCounters, Plain, Real};
    let cfg = tdc_config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut e = engine(&cfg, &micro, start_state());
    for _ in 0..3 {
        let _ = step(&mut e);
    }
    let start = e.state().clone();
    assert!(start.field("mlt_vc").is_some());
    // A trial that is not the start (as after a split stage or a pass):
    // its luminosities differ, so a residual scale taken from it would
    // differ from the start's.
    let mut trial = start.clone();
    for l in &mut trial.lum {
        *l *= 1.01;
    }
    let (derived0, _) = micro.evaluate(&start).expect("evaluate");
    let (derived, _) = micro.evaluate(&trial).expect("evaluate");
    let c = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let mut s = c.physics;
    let mut w = CostCounters::default();
    Physics::<Exact>::prepare(&mut s, &start, &derived0, &mut w)
        .expect("prepare");
    RowContributor::<Exact>::prepare_structure(
        &mut s,
        &start,
        &trial,
        &StepProducts::default(),
        start.dt,
        &mut w,
    )
    .expect("prepare structure");
    let rows = s.row_faces::<Exact>(&trial, &derived).expect("row faces");
    let shared = c.transport.tdc_start.as_ref().expect("shared start");
    let steps = spyres_next_star::conv_speed::steps_from(
        Some(shared),
        &trial,
        start.dt,
    );
    let tdc_faces = steps.iter().filter(|s| s.is_some()).count();
    assert!(tdc_faces > start.n_zones() / 2, "{tdc_faces} TDC faces");
    let mix = spyres_next_star::mixing::face_profile_steps::<Exact>(
        &trial,
        &derived,
        cfg.conv,
        &[],
        steps,
        &[],
    )
    .expect("mixing faces");
    let mut convective = 0;
    for (k, r) in rows.iter().enumerate() {
        let m = &mix[k + 1];
        let b = |f: &spyres_next_star::mlt::FaceOut<Plain<Exact>>| {
            [f.grad_t.val(), f.v_c.val(), f.d_mix.val()].map(f64::to_bits)
        };
        assert_eq!(b(&r.1), b(&m.1), "face {}", k + 1);
        assert_eq!(r.2, m.2, "face {}", k + 1);
        convective += usize::from(r.1.v_c.val() > 0.0);
    }
    assert!(convective >= 10, "only {convective} convective faces");
}

#[test]
fn under_tdc_the_history_walks_read_the_speeds_the_structure_solved_with() {
    // The history's face definitions of mass_conv_core and mass_conv_env
    // (the columns without the mixing table, or the `_end` columns) walk
    // the faces that convect. Under TDC they read the state's speeds, the
    // ones the structure solved it with (`#2225`), not 'Cox': with speeds
    // only on the five innermost and the faces 1 to 3, the core is the
    // five innermost cells and the envelope the outer three.
    let cfg = tdc_config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let mut e = engine(&cfg, &micro, start_state());
    for _ in 0..3 {
        let _ = step(&mut e);
    }
    let mut s = e.state().clone();
    let nz = s.n_zones();
    let v: Vec<f64> = (0..nz)
        .map(|k| {
            if (1..=3).contains(&k) || k >= nz - 5 {
                1e4
            } else {
                0.0
            }
        })
        .collect();
    spyres_next_star::conv_speed::store(&mut s, v);
    let eval = micro.evaluate(&s).expect("evaluate");
    let want_core = s.dm[nz - 5..].iter().sum::<f64>() / M_SUN;
    let want_env = s.dm[..3].iter().sum::<f64>() / M_SUN;
    let (windowed, _) = micro
        .history_row(&s, s.dt, &eval, cfg.conv, (0, 0), (true, true))
        .expect("row");
    let whole = spyres_next_star::run::HistoryRow::of_evaluated(
        &micro.net.species,
        &s,
        s.dt,
        &eval,
        cfg.conv,
        &[],
        0,
        0,
    );
    for (what, row) in [("windowed", &windowed), ("whole", &whole)] {
        assert_eq!(row.mass_conv_core.to_bits(), want_core.to_bits(), "{what}");
        assert_eq!(row.mass_conv_env.to_bits(), want_env.to_bits(), "{what}");
    }
    // Not vacuous: 'Cox' (Henyey here) walks other faces on this state.
    let henyey = default_config();
    let (cox, _) = micro
        .history_row(&s, s.dt, &eval, henyey.conv, (0, 0), (true, true))
        .expect("row");
    assert!(
        cox.mass_conv_core != want_core || cox.mass_conv_env != want_env,
        "the speeds walk the same faces as the criterion"
    );
}

/// The recipe's defaults with the mismatch gate on the held-D corrector
/// (`#2226`): the gate keeps its memory within a try only.
fn gated_config() -> StarConfig {
    let mut cfg = default_config();
    cfg.corrector = CorrectorPass::HeldD;
    cfg.keep_first_pass_d = true;
    cfg.mismatch_gate = Some(1e-2);
    cfg
}

#[test]
fn restore_continues_bit_identically_with_the_mismatch_gate() {
    check_restart(&gated_config());
}

#[test]
fn restore_continues_bit_identically_with_the_mismatch_gate_and_remeshing() {
    let mut cfg = gated_config();
    // Which step remeshes depends on the trajectory: pinned to the one this
    // setup was chosen on. The default pass is restored across a remesh in
    // `a_remesh_right_after_a_restore_plans_as_the_original_did`.
    cfg.corrector = CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA);
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.3;
    // Under the smooth planner the mesh settles before step 7, so snapshot
    // right after step 2 while cells are still moving.
    check_restart_with_a_carried_start_at(&cfg, 2);
}

/// The recipe's defaults with the remesher refining (coefficient 0.3) and
/// MESA's `convective_bdy` mesh function at a weight that acts.
fn conv_bdy_config() -> StarConfig {
    let mut cfg = default_config();
    cfg.remesh = true;
    cfg.mesh_delta_coeff = 0.3;
    cfg.mesh_conv_bdy = Some(spyres_next_star::remesh::ConvBdyFunction {
        weight: 100.0,
        dq_limit: 0.0,
        min_dt_yrs: 1e-3,
    });
    cfg
}

#[test]
fn restore_continues_bit_identically_with_the_convective_bdy_mesh_function() {
    // The remesher plans with the boundaries of the last accepted step's
    // mixing; they are part of its snapshot (`#2225`), so a restored
    // engine plans as the original, across a remesh too.
    let cfg = conv_bdy_config();
    check_restart_with_a_carried_start(&cfg);
    let _ = check_remesh_after_restore(&cfg);
}

#[test]
fn the_convective_bdy_restart_test_carries_boundaries_that_change_the_plan() {
    // Not vacuous: the snapshot holds boundaries (its last number, the
    // length of the boundary part, is positive), and a restore whose
    // boundary part is emptied plans differently from the original.
    let cfg = conv_bdy_config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let start = start_state();
    let mut a = engine(&cfg, &micro, start);
    let mut found = None;
    for n in 0..40 {
        let snap = a.snapshot();
        let st = step(&mut a);
        if n >= 3 && a.remeshed_start().is_some() {
            found = Some((snap, st));
            break;
        }
    }
    let (snap, step_a) = found.expect("no remesh in 40 steps");
    let part = snap
        .components
        .iter()
        .find(|c| c.0 == "star-remesh")
        .expect("the remesher's snapshot")
        .1
        .clone();
    let len = *part.last().expect("boundary part length");
    assert!(len > 0.0, "no boundaries in the snapshot");
    let mut emptied = snap.clone();
    for c in &mut emptied.components {
        if c.0 == "star-remesh" {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let keep = c.1.len() - 1 - len as usize;
            c.1.truncate(keep);
            c.1.push(0.0);
        }
    }
    let mut b = engine(&cfg, &micro, start);
    b.restore(&emptied).expect("restore");
    let step_b = step(&mut b);
    let (sa, sb) = (a.state(), b.state());
    assert!(
        step_b != step_a || !diff(sa, sb).is_empty(),
        "the boundaries made no difference to the restored step"
    );
}
