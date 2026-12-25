// SPDX-License-Identifier: GPL-3.0-or-later
//! What a remesh reuses instead of evaluating (`#2222`, `#2225`).
//!
//! - The plan takes `ln P`, `e` and `eps_nuc` handed to it by the driver
//!   (the history row's microphysics) for every cell whose inputs match in
//!   every bit, and evaluates the others: with fresh values handed over,
//!   the mesh and the remapped state are its own evaluation's bit for bit.
//! - After the remap the engine moves the microphysics of the cells the
//!   remesh kept. Moving only cells evaluated at their state gives the
//!   full refresh's trajectory bit for bit; moving cache-kept cells too
//!   stays within the cache's own tolerance.

use std::sync::Arc;

use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
use spyres_next_engine::dial::Accuracy;
use spyres_next_engine::mesh::Mesh;
use spyres_next_engine::state::State;
use spyres_next_engine::RemeshRefresh;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::consts::YEAR;
use spyres_next_star::remesh::{PlanInputs, StarMesh};
use spyres_next_star::run::{evolve, Micro, RunOutput};
use spyres_next_star::wind_mesh::WindMesh;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

/// Accepted steps per run.
const STEPS: u64 = 10;

fn start() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    zams_model::<Exact>(&toy).expect("toy model").state
}

/// The unknowns and composition of `s`, as bits.
fn fingerprint(s: &State) -> Vec<u64> {
    let mut v: Vec<u64> = [&s.dm, &s.ln_rho, &s.ln_t, &s.ln_r, &s.lum]
        .iter()
        .flat_map(|f| f.iter().map(|x| x.to_bits()))
        .collect();
    for i in 0..s.x.n_species() {
        v.extend(s.x.species(i).iter().map(|x| x.to_bits()));
    }
    v
}

/// `from` planned and remapped by `mesh` (a plan is expected).
fn remesh(mesh: &mut StarMesh, from: &State) -> State {
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    mesh.controls.delta_coeff = 0.5;
    let plan = <StarMesh as Mesh<Exact>>::plan(mesh, from, &budget)
        .expect("plan")
        .expect("the toy model remeshes");
    let mut to = from.clone();
    <StarMesh as Mesh<Exact>>::remap(
        mesh,
        &plan,
        from,
        &mut to,
        &mut CostCounters::default(),
    )
    .expect("remap");
    to
}

#[test]
fn a_plan_from_handed_inputs_gives_its_own_evaluations_mesh_and_remap() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let s = start();
    let mesh = || {
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    };
    let own = remesh(&mut mesh(), &s);

    let (d, net) = micro.evaluate(&s).expect("evaluate");
    let mut inputs = PlanInputs {
        ln_rho: s.ln_rho.clone(),
        ln_t: s.ln_t.clone(),
        x: s.x.clone(),
        ln_p: d.eos.ln_p.val.clone(),
        e: d.eos.e.val.clone(),
        eps_nuc: net.eps_nuc.val.clone(),
        eps_cats: net.eps_cats.clone(),
        exact: vec![true; s.n_zones()],
    };
    // A cell whose inputs differ in one bit, or whose values are marked
    // as not exact (a shifted row value), is evaluated by the plan, so the
    // wrong values handed for it are never read.
    let k = s.n_zones() / 2;
    inputs.ln_t[k] = f64::from_bits(inputs.ln_t[k].to_bits() + 1);
    let j = k + 3;
    inputs.exact[j] = false;
    for c in [k, j] {
        inputs.ln_p[c] = f64::NAN;
        inputs.e[c] = f64::NAN;
        inputs.eps_nuc[c] = f64::NAN;
    }
    let mut handed = mesh();
    *handed.plan_inputs.lock().expect("slot") = Some(inputs);
    let reused = remesh(&mut handed, &s);
    assert_eq!(handed.plan_cells, (s.n_zones() as u64 - 2, 2));
    assert!(handed.plan_inputs.lock().expect("slot").is_none(), "not taken");
    assert_eq!(fingerprint(&own), fingerprint(&reused));
}

fn run(refresh: RemeshRefresh) -> RunOutput {
    let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
    cfg.remesh = true;
    cfg.remesh_refresh = refresh;
    let mut s = start();
    s.dt = 1e6 * YEAR;
    let out = evolve::<Exact>(&cfg, s, 0.0, STEPS, |_, _, _| {}).expect("run");
    assert_eq!(out.steps.len() as u64, STEPS, "stopped early: {}", out.stop);
    out
}

#[test]
fn moving_the_cells_evaluated_at_their_state_gives_the_full_refresh_bits() {
    let full = run(RemeshRefresh::Full);
    let exact = run(RemeshRefresh::Exact);
    assert_eq!(full.moved_cells, 0);
    assert!(exact.moved_cells > 0, "no cell moved: the check is empty");
    assert_eq!(fingerprint(&full.final_state), fingerprint(&exact.final_state));
    for (a, b) in full.history.iter().zip(&exact.history) {
        assert_eq!(format!("{a:?}"), format!("{b:?}"));
    }
}

#[test]
fn moving_cache_kept_cells_too_stays_within_the_cache_tolerance() {
    let exact = run(RemeshRefresh::Exact);
    let held = run(RemeshRefresh::Held);
    assert!(
        held.moved_cells > exact.moved_cells,
        "held moved {} cells, exact {}",
        held.moved_cells,
        exact.moved_cells
    );
    // The cache keeps data within a relative bound of 1e-4 of the cache
    // share (`StarConfig::cache_target`); the trajectory moves far less.
    for (a, b) in exact.history.iter().zip(&held.history) {
        assert_eq!(a.num_zones, b.num_zones, "model {}", a.model_number);
        let d = (a.log_l - b.log_l).abs();
        assert!(d < 1e-6, "model {}: log L differs by {d:e}", a.model_number);
    }
}
