// SPDX-License-Identifier: GPL-3.0-or-later
//! Conservation of the star's remesh (`#2222`).
//!
//! A remesh of the toy's ZAMS model, refined by a small `mesh_delta_coeff`
//! and then coarsened by a large one, must keep the total mass and the
//! mass of every species to round-off, the internal energy to the energy
//! solve's tolerance, and the protected outer cells bit for bit. A carried
//! vector built from the old state must land on the new mesh with the new
//! state's layout.

use std::sync::Arc;

use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
use spyres_next_engine::dial::Accuracy;
use spyres_next_engine::mesh::Mesh;
use spyres_next_engine::micro::{BatchKey, EosOut, Provider};
use spyres_next_engine::state::{LayoutBuilder, State, StructVar, VarClass};
use spyres_next_micro::OracleEos;
use spyres_next_num::{CostCounters, Exact};
use spyres_next_star::physics::thermo_batch;
use spyres_next_star::remesh::StarMesh;
use spyres_next_star::run::Micro;
use spyres_next_star::wind_mesh::WindMesh;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;

fn internal_energy(eos: &OracleEos, s: &State) -> f64 {
    let mut out = EosOut::default();
    Provider::<Exact>::eval_batch(
        eos,
        BatchKey::new(s.model_number, 0),
        &thermo_batch(s),
        &mut out,
        &mut (),
        &mut CostCounters::default(),
    )
    .expect("eos");
    s.dm.iter().zip(&out.e.val).map(|(m, e)| m * e).sum()
}

/// Remeshes `from` with `delta`; returns the new state, or `None` when
/// the plan keeps every cell.
fn remesh(mesh: &mut StarMesh, from: &State, delta: f64) -> Option<State> {
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    mesh.controls.delta_coeff = delta;
    let plan =
        <StarMesh as Mesh<Exact>>::plan(mesh, from, &budget).expect("plan")?;
    let mut to = from.clone();
    let term = <StarMesh as Mesh<Exact>>::remap(
        mesh,
        &plan,
        from,
        &mut to,
        &mut CostCounters::default(),
    )
    .expect("remap");
    assert!(term.value.is_finite(), "remap estimate {}", term.value);
    assert_eq!(to.n_zones(), plan.dm.len());
    assert_eq!(to.dm, plan.dm);
    to.validate().expect("valid remeshed state");
    Some(to)
}

fn check_conserved(eos: &OracleEos, a: &State, b: &State, protect: usize) {
    let (ma, mb): (f64, f64) = (a.dm.iter().sum(), b.dm.iter().sum());
    assert!(((ma - mb) / ma).abs() <= 1e-15, "mass {ma:e} -> {mb:e}");
    for s in 0..a.x.n_species() {
        let xa: f64 = (0..a.n_zones()).map(|k| a.dm[k] * a.x.get(s, k)).sum();
        let xb: f64 = (0..b.n_zones()).map(|k| b.dm[k] * b.x.get(s, k)).sum();
        assert!(
            (xa - xb).abs() <= 1e-14 * ma,
            "species {s}: {xa:e} -> {xb:e}"
        );
    }
    let (ea, eb) = (internal_energy(eos, a), internal_energy(eos, b));
    assert!(
        ((ea - eb) / ea).abs() <= 1e-12,
        "internal energy {ea:e} -> {eb:e} ({:e})",
        (ea - eb) / ea
    );
    for k in 0..protect {
        assert_eq!(a.dm[k].to_bits(), b.dm[k].to_bits(), "dm of cell {k}");
        assert_eq!(a.ln_t[k].to_bits(), b.ln_t[k].to_bits(), "ln T of {k}");
        assert_eq!(a.ln_r[k].to_bits(), b.ln_r[k].to_bits(), "ln r of {k}");
    }
}

#[test]
fn split_then_merge_conserves_mass_species_and_internal_energy() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    let protect = mesh.controls.protect_outer;
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());

    let fine = remesh(&mut mesh, &start, 0.2).expect("a fine mesh splits");
    assert!(fine.n_zones() > start.n_zones(), "{} cells", fine.n_zones());
    check_conserved(&check_eos, &start, &fine, protect);

    // The carried vector of the old state lands on the new mesh as the
    // reconstruction of that state (the energy solve moves only ln T).
    let mut b = LayoutBuilder::default();
    for v in [
        StructVar::LnRho,
        StructVar::LnT,
        StructVar::LnR,
        StructVar::Lum,
    ] {
        b.push(VarClass::Structure(v)).expect("class");
    }
    let layout = b.build(|n| n);
    let mut x = vec![0.0; start.n_zones() * layout.block_size()];
    layout.gather(&start, &mut x).expect("gather");
    let plan = spyres_next_engine::mesh::MeshPlan {
        dm: fine.dm.clone(),
    };
    let carried =
        <StarMesh as Mesh<Exact>>::remap_vector(&mesh, &plan, &layout, &x)
            .expect("carried vector");
    let mut y = vec![0.0; fine.n_zones() * layout.block_size()];
    layout.gather(&fine, &mut y).expect("gather");
    assert_eq!(carried.len(), y.len());
    for k in 0..fine.n_zones() {
        for i in [0, 2, 3] {
            let j = k * layout.block_size() + i;
            assert_eq!(
                carried[j].to_bits(),
                y[j].to_bits(),
                "zone {k} var {i}"
            );
        }
    }

    let coarse = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    assert!(
        coarse.n_zones() < fine.n_zones(),
        "{} cells",
        coarse.n_zones()
    );
    check_conserved(&check_eos, &fine, &coarse, protect);
}

#[test]
fn a_disabled_mesh_plans_nothing() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        false,
    );
    assert!(remesh(&mut mesh, &start, 0.2).is_none());
}
