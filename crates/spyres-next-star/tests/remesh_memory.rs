// SPDX-License-Identifier: GPL-3.0-or-later
//! What a remesh does to the memory carried between steps (`#2222`).
//!
//! A remesh changes the number and the identity of the zones, so every
//! per-zone record carried from step to step must be emptied or remapped
//! at that point:
//!
//! - the engine's caches (microphysics kept or extrapolated from earlier
//!   iterates, with their inputs and composition records; the held
//!   factorization; the providers' and rows' working storage) are emptied:
//!   a run must give the same bits as one whose caches were emptied by
//!   [`Engine::clear_caches`] right before each remesh;
//! - the local-error memories of the time and burn estimates are emptied
//!   ([`Component::on_remesh`]): the first estimate after a remesh is a
//!   first step's;
//! - the predictor's past solutions and the composer's start states are
//!   remapped onto the new mesh (covered by the restart tests with
//!   remeshing, `tests/restart.rs`);
//! - the remeshed trajectory is the same on 1 and 4 pool threads.

use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use spyres_next_engine::extras::NoExtras;
use spyres_next_engine::recipe::Component;
use spyres_next_engine::state::State;
use spyres_next_engine::time::Integrator;
use spyres_next_engine::{Engine, StepOutcome};
use spyres_next_micro::{nuclides, species_of_net};
use spyres_next_num::Exact;
use spyres_next_star::compose::Composer;
use spyres_next_star::consts::YEAR;
use spyres_next_star::recipe::CorrectorPass;
use spyres_next_star::run::Micro;
use spyres_next_star::snap::Writer;
use spyres_next_star::time::BeVarcontrol;
use spyres_next_star::{StarConfig, StarRecipe};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

type StarEngine = Engine<Exact, StarRecipe, NoExtras>;

/// Marks a child process and names the test it runs.
const CHILD: &str = "SPYRES_REMESH_MEMORY_CHILD";
/// Accepted steps per run.
const STEPS: usize = 8;

fn config() -> StarConfig {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.mesh_smooth_planner = false;
    cfg.mesh_smooth_delta_scale = 1.0;
    cfg.mesh_smooth_target_ratio_cap = None;
    cfg
}

/// The engine from the toy's ZAMS model, and the remesher's count of
/// remeshes.
fn engine(cfg: &StarConfig, micro: &Micro) -> (StarEngine, Arc<AtomicU64>) {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    start.dt = 1e6 * YEAR;
    let species = nuclides(&species_of_net(&cfg.net_name).expect("species"));
    let comps = cfg.components(
        micro.eos.clone(),
        micro.kap.clone(),
        Arc::clone(&micro.net),
    );
    let generation = Arc::clone(&comps.mesh.generation);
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
    (e, generation)
}

/// The unknowns and composition of `s`, as bits.
fn fingerprint(s: &State) -> String {
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    let x: Vec<u64> = (0..s.x.n_species())
        .flat_map(|i| s.x.species(i).iter().map(|v| v.to_bits()))
        .collect();
    format!(
        "{} {:?} {:?} {:?} {:?} {:?} {:?}",
        s.n_zones(),
        bits(&s.dm),
        bits(&s.ln_rho),
        bits(&s.ln_t),
        bits(&s.ln_r),
        bits(&s.lum),
        x
    )
}

fn step(e: &mut StarEngine) {
    match e.step().expect("step") {
        StepOutcome::Accepted { .. } => {}
        StepOutcome::Terminated { reason } => panic!("terminated: {reason}"),
    }
}

/// Whether the engine holds microphysics kept from an earlier iterate.
fn holds_kept_zones(e: &StarEngine) -> bool {
    let d = e.derived();
    d.extrapolated.iter().any(|b| *b > 0.0)
        || d.kept_inputs.iter().any(|k| k[0].is_finite())
}

#[test]
fn a_remesh_gives_the_same_bits_as_emptying_the_engine_caches_before_it() {
    let cfg = config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let (mut a, gen_a) = engine(&cfg, &micro);
    let mut prints = Vec::new();
    let mut remeshed = Vec::new();
    let mut kept_before_remesh = false;
    for _ in 0..STEPS {
        let (g0, kept) = (gen_a.load(Ordering::Acquire), holds_kept_zones(&a));
        step(&mut a);
        let r = gen_a.load(Ordering::Acquire) != g0;
        kept_before_remesh |= r && kept;
        remeshed.push(r);
        prints.push(fingerprint(a.state()));
    }
    assert!(remeshed.iter().any(|r| *r), "no remesh in {STEPS} steps");
    assert!(
        kept_before_remesh,
        "the caches held no kept zone before any remesh: the check is empty"
    );
    let (mut b, _) = engine(&cfg, &micro);
    for (i, (r, p)) in remeshed.iter().zip(&prints).enumerate() {
        if *r {
            b.clear_caches().expect("clear caches");
        }
        step(&mut b);
        assert!(
            fingerprint(b.state()) == *p,
            "step {i} differs from the run with caches emptied before \
             each remesh"
        );
    }
}

/// Runs `test` of this file in a child process on `threads` pool threads
/// and returns what it printed after `TAG `.
fn child(test: &str, threads: usize, tag: &str) -> String {
    let out = Command::new(std::env::current_exe().expect("test binary"))
        .args(["--exact", test, "--nocapture", "--test-threads=1"])
        .env(CHILD, test)
        .env("SPYRES_NEXT_THREADS", threads.to_string())
        .env("RAYON_NUM_THREADS", threads.to_string())
        .output()
        .expect("child process");
    assert!(
        out.status.success(),
        "child on {threads} threads failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let prefix = format!("{tag} ");
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .find_map(|l| l.strip_prefix(&prefix).map(str::to_owned))
        .expect("child printed its result")
}

const LTE_TEST: &str =
    "after_a_remesh_the_time_and_burn_estimates_start_without_memory";

#[test]
fn after_a_remesh_the_time_and_burn_estimates_start_without_memory() {
    // The diagnostics are process-wide, so the run is a child process.
    if std::env::var(CHILD).as_deref() != Ok(LTE_TEST) {
        let out = child(LTE_TEST, 1, "LTE");
        assert!(out == "ok", "{out}");
        return;
    }
    let mut cfg = config();
    cfg.time_lte = true;
    // The estimates refuse a second pass (`#2226`).
    cfg.corrector = CorrectorPass::Off;
    cfg.burn_lte = true;
    let micro = Micro::new(&cfg).expect("microphysics");
    let (mut e, generation) = engine(&cfg, &micro);
    spyres_next_star::diag::enable(true);
    let first = |recs: &[(&str, String)], key: &str| {
        recs.iter()
            .any(|(k, v)| *k == key && v.starts_with("first step"))
    };
    let (mut after_remesh, mut plain) = (0, 0);
    let mut msg = String::from("ok");
    for i in 0..STEPS {
        let g0 = generation.load(Ordering::Acquire);
        step(&mut e);
        let recs = spyres_next_star::diag::take();
        let (t, b) = (first(&recs, "time"), first(&recs, "burn"));
        if i == 0 {
            continue;
        }
        if generation.load(Ordering::Acquire) == g0 {
            plain += 1;
            if t || b {
                msg = format!(
                    "step {i}: no remesh but time {t} burn {b} had none"
                );
            }
        } else {
            after_remesh += 1;
            if !(t && b) {
                msg = format!(
                    "step {i}: remeshed but time {t} burn {b} used memory"
                );
            }
        }
    }
    if after_remesh == 0 || plain == 0 {
        msg = format!(
            "no comparison: {after_remesh} remeshed and {plain} plain steps"
        );
    }
    println!("\nLTE {msg}");
}

const THREADS_TEST: &str =
    "a_remeshed_trajectory_is_the_same_on_1_and_4_threads";

#[test]
fn a_remeshed_trajectory_is_the_same_on_1_and_4_threads() {
    if std::env::var(CHILD).as_deref() != Ok(THREADS_TEST) {
        let one = child(THREADS_TEST, 1, "FINGERPRINT");
        let four = child(THREADS_TEST, 4, "FINGERPRINT");
        assert!(one == four, "remeshed run differs between 1 and 4 threads");
        assert!(!one.starts_with("0 "), "no remesh in the run");
        return;
    }
    let cfg = config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let (mut e, generation) = engine(&cfg, &micro);
    for _ in 0..STEPS {
        step(&mut e);
    }
    println!(
        "\nFINGERPRINT {} {}",
        generation.load(Ordering::Acquire),
        fingerprint(e.state())
    );
}

#[test]
fn on_remesh_empties_the_varcontrol_local_error_memory() {
    // The run above remeshes only with a change of the zone count, which
    // the estimate also detects by length; a remesh that keeps the count
    // needs the hook. A memory with both entries present becomes a fresh
    // one.
    let mut v = BeVarcontrol::new(true);
    let (x0, x1, x2) = (vec![1.0; 8], vec![1.1; 8], vec![1.25; 8]);
    let w = vec![1.0; 8];
    let _ = v.estimate(&[x0, x1.clone()], &w, 1.0);
    let _ = v.estimate(&[x1, x2], &w, 1.0);
    let fresh = BeVarcontrol::new(true).snapshot();
    assert!(v.snapshot() != fresh, "the memory was not filled");
    v.on_remesh();
    assert!(v.snapshot() == fresh, "the memory survived the remesh");
}

#[test]
fn on_remesh_empties_the_composer_change_memory_and_keeps_its_start_states() {
    let cfg = config();
    let micro = Micro::new(&cfg).expect("microphysics");
    let c = Composer::new(Arc::clone(&micro.net), cfg.x_floor);
    let start = |w: &mut Writer| {
        w.tag(true).num(5.0).vec(&[1.0, 2.0]).vec(&[3.0, 4.0]);
        w.tag(false);
    };
    let mut full = Writer::default();
    start(&mut full);
    full.tag(true)
        .num(5.0)
        .num(1.0)
        .pairs(&[[0.1, 0.2], [0.3, 0.4]]);
    full.tag(true).pairs(&[[0.5, 0.6], [0.7, 0.8]]).num(2.0);
    c.restore(&full.0).expect("restore");
    assert!(c.snapshot() == full.0, "the memory was not filled");
    c.on_remesh();
    let mut emptied = Writer::default();
    start(&mut emptied);
    emptied.tag(false).tag(false);
    assert!(
        c.snapshot() == emptied.0,
        "the change memory survived the remesh, or the start states did not"
    );
}
