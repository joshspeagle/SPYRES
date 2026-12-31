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
use spyres_next_engine::state::{
    LayoutBuilder, SpeciesMajor, State, StructVar, VarClass,
};
use spyres_next_micro::OracleEos;
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::physics::thermo_batch;
use spyres_next_star::remesh::{limited_slope, linear_composition, StarMesh};
use spyres_next_star::run::Micro;
use spyres_next_star::species::Species;
use spyres_next_star::wind_mesh::WindMesh;
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
// The start states come from the toy model, in the toy's species order.
use spyres_next_toy::species::{H1, HE4};

fn internal_energy(eos: &OracleEos, sp: &Species, s: &State) -> f64 {
    let mut out = EosOut::default();
    Provider::<Exact>::eval_batch(
        eos,
        BatchKey::new(s.model_number, 0),
        &thermo_batch(sp, s),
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

fn check_conserved(
    eos: &OracleEos,
    sp: &Species,
    a: &State,
    b: &State,
    protect: usize,
) {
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
    let (ea, eb) = (internal_energy(eos, sp, a), internal_energy(eos, sp, b));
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
    check_conserved(&check_eos, &micro.net.species, &start, &fine, protect);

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
            .expect("consistent")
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
    check_conserved(&check_eos, &micro.net.species, &fine, &coarse, protect);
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

/// The toy model with a hydrogen-poor core inside `m_step` (g): the inner
/// cells move 0.1 of hydrogen into helium-4, and their density rises with
/// the mean molecular weight so that pressure and temperature stay
/// continuous across the step. Returns the state and the first inner cell.
fn with_composition_step(start: &State, m_step: f64) -> (State, usize) {
    let mut s = start.clone();
    let m_face = spyres_next_star::physics::face_masses(&s.dm);
    let k0 = (0..s.n_zones())
        .find(|&k| m_face[k] <= m_step)
        .expect("a cell inside the step");
    let mu = |x: f64, y: f64| 1.0 / (2.0 * x + 0.75 * y + 0.5 * (1.0 - x - y));
    for k in k0..s.n_zones() {
        let (x, y) = (s.x.get(H1, k), s.x.get(HE4, k));
        s.x.set(H1, k, x - 0.1);
        s.x.set(HE4, k, y + 0.1);
        s.ln_rho[k] += Exact::ln(mu(x - 0.1, y + 0.1) / mu(x, y));
    }
    (s, k0)
}

/// Children of old cell `k` in `new`: the new cells whose centres lie in
/// it and are smaller than it.
fn children(old: &State, new: &State, k: usize) -> Vec<usize> {
    let (mo, mn) = (
        spyres_next_star::physics::face_masses(&old.dm),
        spyres_next_star::physics::face_masses(&new.dm),
    );
    (0..new.n_zones())
        .filter(|&j| {
            let c = mn[j] - 0.5 * new.dm[j];
            c < mo[k] && c > mo[k] - old.dm[k] && new.dm[j] < old.dm[k]
        })
        .collect()
}

/// Children next to the step whose density leaves the range of the old
/// densities of the same composition among the parent and its two
/// neighbours, as `(child, ln rho, lo, hi)`.
fn blended_children(
    old: &State,
    new: &State,
    k0: usize,
) -> Vec<(usize, f64, f64, f64)> {
    let mut bad = Vec::new();
    for k in [k0 - 1, k0] {
        let same: Vec<f64> = [k - 1, k, k + 1]
            .into_iter()
            .filter(|&i| (old.x.get(H1, i) > 0.65) == (old.x.get(H1, k) > 0.65))
            .map(|i| old.ln_rho[i])
            .collect();
        let lo = same.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = same.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for j in children(old, new, k) {
            let r = new.ln_rho[j];
            if r < lo - 1e-12 || r > hi + 1e-12 {
                bad.push((j, r, lo, hi));
            }
        }
    }
    bad
}

#[test]
fn split_cells_at_a_composition_step_keep_a_density_of_their_own_composition() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let (stepped, k0) =
        with_composition_step(&start, 0.13 * 1.988_409_870_698_051e33);
    assert!(stepped.x.get(H1, k0 - 1) > 0.65 && stepped.x.get(H1, k0) < 0.65);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    assert!(
        mesh.controls.split_parent_state,
        "the parent's state is the default"
    );
    let new = remesh(&mut mesh, &stepped, 1.0).expect("the step splits");
    for k in [k0 - 1, k0] {
        let n = children(&stepped, &new, k).len();
        assert!(n >= 2, "cell {k} at the step splits ({n} children)");
    }
    let bad = blended_children(&stepped, &new, k0);
    assert!(bad.is_empty(), "children with a blended density: {bad:?}");

    // The interpolation between neighbouring centres blends across the
    // step: the bug this test pins.
    mesh.controls.split_parent_state = false;
    let blended = remesh(&mut mesh, &stepped, 1.0).expect("the step splits");
    assert!(
        !blended_children(&stepped, &blended, k0).is_empty(),
        "interpolated children should leave their composition's range"
    );
}

#[test]
fn an_unreachable_energy_tolerance_is_met_only_at_the_eos_resolution_limit() {
    // With a tolerance of zero no group can converge, so every group of
    // split and merged cells stalls; each must be accepted only within the
    // resolution limit measured at its cells, never above it, and be
    // counted.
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
    let fine = remesh(&mut mesh, &start, 0.2).expect("a fine mesh splits");
    // Split cells keep their parent's state, so their energy is exact;
    // merged cells need the solve.
    mesh.controls.energy_tol = 0.0;
    let coarse = remesh(&mut mesh, &fine, 3.0).expect("a coarse mesh merges");
    assert!(coarse.n_zones() < fine.n_zones());
    let t = mesh.safeguards.tally();
    assert!(t.energy_stalls > 0, "{t:?}");
    assert!(t.energy_stall_max_of_limit <= 1.0, "{t:?}");
    assert!(t.energy_stall_max_rel < 1e-12, "{t:?}");
}

/// Mixed flags per face (`nz + 1`, centre and surface unmixed) for a
/// central mixed region reaching the mass `m_b` (g) from the centre.
fn flags_inside(s: &State, m_b: f64) -> Vec<bool> {
    let mf = spyres_next_star::physics::face_masses(&s.dm);
    let nz = s.n_zones();
    (0..=nz).map(|k| k > 0 && k < nz && mf[k] < m_b).collect()
}

/// Remeshes `s` up to eight times with the flags of a mixed region
/// reaching `m_b`, checking conservation through every remesh; returns
/// the final state.
fn refine_at_boundary(
    mesh: &mut StarMesh,
    eos: &OracleEos,
    sp: &Species,
    s: &State,
    m_b: f64,
) -> State {
    let faces = Arc::new(std::sync::Mutex::new(Vec::new()));
    mesh.mixed_faces = Some(Arc::clone(&faces));
    let protect = mesh.controls.protect_outer;
    let mut cur = s.clone();
    for _ in 0..8 {
        *faces.lock().expect("flags") = flags_inside(&cur, m_b);
        match remesh(mesh, &cur, 1.0) {
            Some(next) => {
                check_conserved(eos, sp, &cur, &next, protect);
                cur = next;
            }
            None => break,
        }
    }
    cur
}

/// The boundary cap (`#2222`): every cell that overlaps the zone of
/// `boundary_width` caps around a mixing boundary ends at most
/// `split_above` times the cap (the remesher splits a cell only above
/// that multiple of its target, so the cap bounds cells to within that
/// hysteresis), mass, species and internal energy are conserved through
/// the splits, and with the cap off the same flags change nothing.
#[test]
fn a_boundary_cap_refines_cells_near_a_mixing_boundary_and_conserves() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());
    let m_b = 0.15 * start.dm.iter().sum::<f64>();
    let largest_in_zone = |s: &State, cap: f64, width: f64| -> f64 {
        let mf = spyres_next_star::physics::face_masses(&s.dm);
        let (a, b) = (m_b - width * cap, m_b + width * cap);
        (0..s.n_zones())
            .filter(|&k| mf[k] - s.dm[k] < b && mf[k] > a)
            .map(|k| s.dm[k])
            .fold(0.0_f64, f64::max)
    };
    let new_mesh = || {
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    };
    let dq = 1e-3;
    let mut mesh = new_mesh();
    mesh.controls.boundary_dq = dq;
    let (split, width) =
        (mesh.controls.split_above, mesh.controls.boundary_width);
    let refined = refine_at_boundary(
        &mut mesh,
        &check_eos,
        &micro.net.species,
        &start,
        m_b,
    );
    let cap = dq * refined.dm.iter().sum::<f64>();
    let largest = largest_in_zone(&refined, cap, width);
    assert!(
        largest <= split * cap,
        "largest cell in the zone {largest:e} g, cap {cap:e} g"
    );
    assert!(refined.n_zones() > start.n_zones());

    // Off: the same flags leave the plain mesh's plan, which keeps a
    // cell above that size in the zone.
    let mut off = new_mesh();
    let with_flags = refine_at_boundary(
        &mut off,
        &check_eos,
        &micro.net.species,
        &start,
        m_b,
    );
    let mut plain = new_mesh();
    let mut s = start.clone();
    for _ in 0..8 {
        match remesh(&mut plain, &s, 1.0) {
            Some(next) => s = next,
            None => break,
        }
    }
    assert_eq!(with_flags.dm, s.dm, "cap off: flags change the mesh");
    assert!(largest_in_zone(&with_flags, cap, width) > split * cap);
}

#[test]
fn a_carried_vector_agrees_with_the_remapped_state_in_cells_the_energy_solve_moved(
) {
    // The predictor's history is carried onto the new mesh by the same
    // reconstruction as the state. In merged cells the state's ln T is
    // then moved by the energy solve; the carried copy of the state's own
    // vector must land on the remapped state there too (to rounding), or
    // the prediction after a remesh disagrees with the start state.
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
    // Merge cells of the start model itself: cells that came from one
    // split would merge back exactly and need no solve. (Without the
    // carried shift, ln T differs here by up to 3.5e-4.)
    let fine = start;
    let coarse = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    assert!(coarse.n_zones() < fine.n_zones());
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
    let mut x = vec![0.0; fine.n_zones() * layout.block_size()];
    layout.gather(&fine, &mut x).expect("gather");
    let plan = spyres_next_engine::mesh::MeshPlan {
        dm: coarse.dm.clone(),
    };
    let carried =
        <StarMesh as Mesh<Exact>>::remap_vector(&mesh, &plan, &layout, &x)
            .expect("consistent")
            .expect("carried vector");
    let mut y = vec![0.0; coarse.n_zones() * layout.block_size()];
    layout.gather(&coarse, &mut y).expect("gather");
    let ulp = |v: f64| f64::from_bits(v.abs().to_bits() + 1) - v.abs();
    for k in 0..coarse.n_zones() {
        for i in 0..4 {
            let j = k * layout.block_size() + i;
            assert!(
                (carried[j] - y[j]).abs() <= 2.0 * ulp(y[j]),
                "zone {k} var {i}: carried {} remapped {}",
                carried[j],
                y[j]
            );
        }
    }
}

#[test]
fn a_carried_composition_lands_on_the_remapped_composition_and_keeps_sum_x() {
    // The BDF2 burn's previous start composition is carried onto the new
    // mesh by the remesher's own reconstruction (`#2226`). A carried copy
    // of the old state's composition must therefore equal the remapped
    // state's composition (then the BDF2 start of equal compositions is
    // the composition itself), for split and for merged cells, and keep
    // sum X = 1 in every cell.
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
    for delta in [0.2, 5.0] {
        let to = remesh(&mut mesh, &start, delta).expect("the plan moves");
        assert_ne!(to.n_zones(), start.n_zones(), "delta {delta}");
        let plan = spyres_next_engine::mesh::MeshPlan { dm: to.dm.clone() };
        let carried = <StarMesh as Mesh<Exact>>::remap_composition(
            &mesh, &plan, &start.x,
        )
        .expect("consistent")
        .expect("carried composition");
        assert_eq!(carried.n_zones(), to.n_zones());
        for k in 0..to.n_zones() {
            let mut sum = 0.0;
            for sp in 0..to.x.n_species() {
                let (c, r) = (carried.get(sp, k), to.x.get(sp, k));
                assert_eq!(
                    c.to_bits(),
                    r.to_bits(),
                    "delta {delta} zone {k} species {sp}: carried {c} \
                     remapped {r}"
                );
                sum += c;
            }
            assert!((sum - 1.0).abs() <= 1e-14, "zone {k}: sum X {sum}");
        }
        // Another composition (0.01 of H1 moved to HE4 everywhere) is
        // carried with its own species masses, not the state's.
        let mut other = start.x.clone();
        for k in 0..start.n_zones() {
            other.set(H1, k, start.x.get(H1, k) - 0.01);
            other.set(HE4, k, start.x.get(HE4, k) + 0.01);
        }
        let moved =
            <StarMesh as Mesh<Exact>>::remap_composition(&mesh, &plan, &other)
                .expect("consistent")
                .expect("carried composition");
        for sp in [H1, HE4] {
            let m0: f64 = (0..start.n_zones())
                .map(|k| start.dm[k] * other.get(sp, k))
                .sum();
            let m1: f64 =
                (0..to.n_zones()).map(|k| to.dm[k] * moved.get(sp, k)).sum();
            assert!(
                ((m1 - m0) / m0).abs() <= 1e-14,
                "species {sp}: {m0} -> {m1}"
            );
        }
        for k in 0..to.n_zones() {
            let sum: f64 =
                (0..to.x.n_species()).map(|sp| moved.get(sp, k)).sum();
            assert!((sum - 1.0).abs() <= 1e-14, "zone {k}: sum X {sum}");
        }
    }
}

#[test]
fn a_carried_vector_with_a_plan_from_another_remesh_is_an_error() {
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
    // Before any remap there is nothing to carry.
    let none = spyres_next_engine::mesh::MeshPlan {
        dm: start.dm.clone(),
    };
    assert!(
        <StarMesh as Mesh<Exact>>::remap_vector(&mesh, &none, &layout, &x)
            .expect("no remap yet")
            .is_none()
    );
    let coarse = remesh(&mut mesh, &start, 5.0).expect("a coarse mesh merges");
    // A plan with another cell count than the last remap's.
    let mut dm = coarse.dm.clone();
    dm.push(dm[dm.len() - 1]);
    let other = spyres_next_engine::mesh::MeshPlan { dm };
    let err =
        <StarMesh as Mesh<Exact>>::remap_vector(&mesh, &other, &layout, &x)
            .expect_err("a plan from another remesh");
    assert!(err.to_string().contains("last remap made"), "{err}");
}

/// Old cells of `old_dm` that the plan `new_dm` splits: the cells holding
/// the centre of a new, smaller cell (both arrays surface first).
fn split_cells(old_dm: &[f64], new_dm: &[f64]) -> Vec<usize> {
    let (mo, mn) = (
        spyres_next_star::physics::face_masses(old_dm),
        spyres_next_star::physics::face_masses(new_dm),
    );
    (0..old_dm.len())
        .filter(|&k| {
            (0..new_dm.len()).any(|j| {
                let c = mn[j] - 0.5 * new_dm[j];
                c < mo[k] && c > mo[k] - old_dm[k] && new_dm[j] < old_dm[k]
            })
        })
        .collect()
}

#[test]
fn a_temperature_jump_near_the_surface_is_split_unless_the_outer_cells_are_protected(
) {
    // A step of 0.3 in ln T between outer cells 9 and 10, as a hydrogen
    // ionization front crossing a coarse outer band (16M_predictive_mix,
    // `#2225`): MESA's mesh splits there; with 20 protected outer cells
    // the remesher could not.
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    for k in 10..start.n_zones() {
        start.ln_t[k] += 0.3;
    }
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    let split_near_jump = |protect: usize| {
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        mesh.controls.protect_outer = protect;
        let plan = <StarMesh as Mesh<Exact>>::plan(&mut mesh, &start, &budget)
            .expect("plan");
        plan.map_or_else(Vec::new, |p| {
            split_cells(&start.dm, &p.dm)
                .into_iter()
                .filter(|k| (8..=11).contains(k))
                .collect()
        })
    };
    let default = StarConfig::new("basic.net", 0.02, 1.89).mesh_protect_outer;
    assert_eq!(default, 1, "only the photosphere's cell is protected");
    assert!(
        !split_near_jump(default).is_empty(),
        "the jump is not split"
    );
    assert!(split_near_jump(20).is_empty(), "protected cells were split");
}

/// MESA's `max_surface_cell_dq` acts on the outermost cell itself,
/// protected or not (`pick_next_dq`, `mesh_plan.f90:633, 698-700`): with
/// a limit far below it, the outer cell splits in two equal halves, and
/// without the limit it is kept (`#2225`).
#[test]
fn a_surface_cell_limit_splits_the_outermost_cell_in_two() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let mesh = || {
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    };
    let fine = remesh(&mut mesh(), &start, 0.2).expect("a fine mesh splits");
    let mass: f64 = fine.dm.iter().sum();
    let outer = fine.dm[0] / mass;
    let delta = 1.0;
    let free = remesh(&mut mesh(), &fine, delta);
    let free_0 = free.as_ref().map_or(fine.dm[0], |f| f.dm[0]);
    assert_eq!(free_0, fine.dm[0], "kept without the limit");
    let mut limited = mesh();
    limited.controls.max_surface_cell_dq = Some(outer / 100.0);
    let lim = remesh(&mut limited, &fine, delta).expect("the limit splits");
    assert_eq!(lim.dm[0], 0.5 * fine.dm[0]);
    assert_eq!(lim.dm[1], 0.5 * fine.dm[0]);
}

/// Remeshes `from` again and again with `mesh`, never evolving it, until
/// a plan keeps every cell; returns the settled state and the number of
/// remeshes that changed it. Panics after `max_rounds`, or as soon as the
/// zone count passes four times its start (at least 4000), so that a
/// runaway fails at once.
fn settle(
    mesh: &mut StarMesh,
    from: &State,
    max_rounds: usize,
) -> (State, usize) {
    let mut s = from.clone();
    for round in 0..max_rounds {
        match remesh(mesh, &s, 1.0) {
            Some(next) => {
                assert!(
                    next.n_zones() <= 4 * from.n_zones().max(1000),
                    "the zone count runs away: {} -> {} zones in remesh {round}",
                    s.n_zones(),
                    next.n_zones()
                );
                s = next;
            }
            None => return (s, round),
        }
    }
    panic!(
        "the zone count has not settled after {max_rounds} remeshes: {} zones",
        s.n_zones()
    );
}

/// Repeated remeshes of one unchanged star settle, whatever MESA's limits
/// on its end cells (`max_surface_cell_dq`, `max_center_cell_dq`) ask
/// (`#2225`). Each settled end cell is at most its limit, or at MESA's
/// floor `max(min_dq_for_split, 2 min_dq)` of the star when the limit is
/// below that (`mesh_plan.f90:160, 476`), and at least `min_dq` (`pick_next_dq`,
/// `:1052, 1075`). The limits are set far below the end cells (below even
/// `min_dq`), just below them, and above them. The star first settles
/// without limits, which takes about 85 remeshes: a split gives both
/// children the parent's values, and with no solve between remeshes the
/// cells next to the steps so made, near `1 - q` of 0.0101 and 0.0266,
/// halve until they reach the `min_dq` floor (see `StarMesh::targets`).
#[test]
fn repeated_remeshes_of_an_unchanged_star_settle_for_any_end_cell_limit() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let mesh = || {
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    };
    let (base, _) = settle(&mut mesh(), &start, 300);
    let mass: f64 = base.dm.iter().sum();
    let nz = base.n_zones();
    let (outer, centre) = (base.dm[0] / mass, base.dm[nz - 1] / mass);
    let defaults = mesh().controls;
    let floor = defaults.min_dq_for_split.max(2.0 * defaults.min_dq);
    for (name, surface, cntr) in [
        ("far below", Some(1e-20), Some(1e-20)),
        ("just below", Some(0.9 * outer), Some(0.9 * centre)),
        ("above", Some(2.0 * outer), Some(2.0 * centre)),
    ] {
        let mut m = mesh();
        m.controls.max_surface_cell_dq = surface;
        m.controls.max_center_cell_dq = cntr;
        let (s, rounds) = settle(&mut m, &base, 80);
        let n = s.n_zones();
        let (o, c) = (s.dm[0] / mass, s.dm[n - 1] / mass);
        println!("{name}: {rounds} remeshes, {nz} -> {n} zones, outer {o:.3e}, centre {c:.3e}");
        assert!(o >= defaults.min_dq && c >= defaults.min_dq, "{name}");
        for (cell, limit) in [(o, surface), (c, cntr)] {
            let limit = limit.expect("a limit");
            assert!(cell <= limit.max(floor), "{name}: {cell} above {limit}");
        }
    }
}

/// `start` with `h1` lowered (and `he4` raised) by a ramp from 0 at face
/// mass `m_hi` to `dx` at `m_lo` and by `dx` inside it, the density moved
/// with the mean molecular weight as in [`with_composition_step`].
/// Returns the state and the cells of the ramp.
fn with_composition_ramp(
    start: &State,
    m_lo: f64,
    m_hi: f64,
    dx: f64,
) -> (State, Vec<usize>) {
    let mut s = start.clone();
    let m_face = spyres_next_star::physics::face_masses(&s.dm);
    let mu = |x: f64, y: f64| 1.0 / (2.0 * x + 0.75 * y + 0.5 * (1.0 - x - y));
    let mut ramp = Vec::new();
    for k in 0..s.n_zones() {
        let mc = m_face[k] - 0.5 * s.dm[k];
        let frac = ((m_hi - mc) / (m_hi - m_lo)).clamp(0.0, 1.0);
        if frac > 0.0 && frac < 1.0 {
            ramp.push(k);
        }
        let (x, y) = (s.x.get(H1, k), s.x.get(HE4, k));
        let d = dx * frac;
        s.x.set(H1, k, x - d);
        s.x.set(HE4, k, y + d);
        s.ln_rho[k] += Exact::ln(mu(x - d, y + d) / mu(x, y));
    }
    (s, ramp)
}

/// MESA's linear reconstruction of the composition in a split cell
/// (`mesh_adjust.f90:255-287` with `get1_lpp`, `:1720-1807`, `#2225`):
/// with `split_linear_x` the children of a cell inside a composition
/// ramp carry `h1` that falls inwards and averages, mass weighted, to
/// the parent's, stay in `[0, 1]` and sum to one, and the star keeps the
/// mass of every species to round-off; by default every child copies the
/// parent's mass fractions, so faces between children have no
/// composition gradient.
#[test]
fn split_cells_in_a_composition_ramp_follow_its_slope_only_when_asked() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let msun = 1.988_409_870_698_051e33;
    let (ramped, ramp) =
        with_composition_ramp(&start, 0.10 * msun, 0.16 * msun, 0.1);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    assert!(!mesh.controls.split_linear_x, "the copy is the default");
    let split_in_ramp = |new: &State| -> Vec<(usize, Vec<usize>)> {
        ramp.iter()
            .filter(|&&k| ramp.contains(&(k - 1)) && ramp.contains(&(k + 1)))
            .map(|&k| (k, children(&ramped, new, k)))
            .filter(|(_, c)| c.len() >= 2)
            .collect()
    };
    let copied = remesh(&mut mesh, &ramped, 0.25).expect("the ramp splits");
    let groups = split_in_ramp(&copied);
    assert!(!groups.is_empty(), "no cell inside the ramp split");
    for (k, c) in &groups {
        for &j in c {
            assert_eq!(
                copied.x.get(H1, j).to_bits(),
                ramped.x.get(H1, *k).to_bits(),
                "child {j} of cell {k} copies the parent"
            );
        }
    }

    mesh.controls.split_linear_x = true;
    let linear = remesh(&mut mesh, &ramped, 0.25).expect("the ramp splits");
    let groups = split_in_ramp(&linear);
    assert!(!groups.is_empty(), "no cell inside the ramp split");
    for (k, c) in &groups {
        let parent = ramped.x.get(H1, *k);
        // Children run from the surface inwards: h1 falls inwards.
        for w in c.windows(2) {
            assert!(
                linear.x.get(H1, w[1]) < linear.x.get(H1, w[0]),
                "cell {k}: h1 of its children does not fall inwards"
            );
        }
        let m: f64 = c.iter().map(|&j| linear.dm[j]).sum();
        let mean: f64 = c
            .iter()
            .map(|&j| linear.dm[j] * linear.x.get(H1, j))
            .sum::<f64>()
            / m;
        assert!(
            (mean - parent).abs() <= 1e-14 * parent,
            "cell {k}: children's mean h1 {mean} against the parent's {parent}"
        );
        for &j in c {
            let sum: f64 =
                (0..linear.x.n_species()).map(|s| linear.x.get(s, j)).sum();
            assert!((sum - 1.0).abs() < 1e-14, "child {j}: sum X = {sum}");
        }
    }
    for j in 0..linear.n_zones() {
        for s in 0..linear.x.n_species() {
            let v = linear.x.get(s, j);
            assert!((0.0..=1.0).contains(&v), "cell {j} species {s}: {v}");
        }
    }
    let total: f64 = ramped.dm.iter().sum();
    let species_mass = |st: &State, s: usize| -> f64 {
        (0..st.n_zones()).map(|k| st.dm[k] * st.x.get(s, k)).sum()
    };
    for s in 0..ramped.x.n_species() {
        let (before, after) =
            (species_mass(&ramped, s), species_mass(&linear, s));
        assert!(
            (after - before).abs() <= 1e-13 * before.abs() + 1e-16 * total,
            "species {s}: mass {before:e} g before, {after:e} g after"
        );
    }
}

/// Mass fractions `rows[s][k]` of three cells as a [`SpeciesMajor`].
fn three_cells(rows: &[[f64; 3]]) -> SpeciesMajor {
    let mut x = SpeciesMajor::zeros(rows.len(), 3);
    for (s, r) in rows.iter().enumerate() {
        for (k, v) in r.iter().enumerate() {
            x.set(s, k, *v);
        }
    }
    x
}

/// `get1_lpp`'s linear branch by hand (`mesh_adjust.f90:1720-1807`) on
/// three cells of unit mass. Species 0, `0.6, 0.3, 0.25`: slopes 0.3 and
/// 0.05 to the neighbours, mean 0.175, whose inner face value 0.2125
/// leaves `[0.25, 0.3]`, so the smaller slope 0.05; species 1 mirrors it
/// with -0.05; species 2, `0.3, 0.2, 0.2`, has a zero slope on one side
/// (an extremum by `sm1 s00 <= 0`), so 0. The slopes sum to zero, the
/// smallest (species 1) becomes minus the others, and `c0` is the cell.
/// The values are those of the same operations in IEEE double.
#[test]
fn the_linear_reconstruction_takes_the_smaller_slope_where_the_mean_leaves_a_face(
) {
    let x = three_cells(&[[0.6, 0.3, 0.25], [0.1, 0.5, 0.55], [0.3, 0.2, 0.2]]);
    let (c0, c1) = linear_composition(&[1.0; 3], &x, 1);
    assert_eq!(c0, vec![0.3, 0.5, 0.2]);
    assert_eq!(
        c1,
        vec![0.049_999_999_999_999_99, -0.049_999_999_999_999_99, 0.0]
    );
    // Where the mean stays inside both faces it is kept: a linear
    // profile's own slope.
    let x = three_cells(&[[0.6, 0.4, 0.2], [0.4, 0.6, 0.8]]);
    let (_, c1) = linear_composition(&[1.0; 3], &x, 1);
    assert_eq!(
        c1,
        vec![0.199_999_999_999_999_98, -0.199_999_999_999_999_98]
    );
}

/// The first and last cells, and a cell at an extremum of every species,
/// take the cell's mass fractions unchanged (`get1_lpp`'s `set_const`).
#[test]
fn the_end_cells_and_an_extremum_keep_the_cell_unchanged() {
    let x = three_cells(&[[0.6, 0.4, 0.2], [0.4, 0.6, 0.8]]);
    for k in [0, 2] {
        let (c0, c1) = linear_composition(&[1.0; 3], &x, k);
        assert_eq!(c0, vec![x.get(0, k), x.get(1, k)], "cell {k}");
        assert_eq!(c1, vec![0.0, 0.0], "cell {k}");
    }
    let x = three_cells(&[[0.6, 0.7, 0.2], [0.4, 0.3, 0.8]]);
    let (c0, c1) = linear_composition(&[1.0; 3], &x, 1);
    assert_eq!(c0, vec![0.7, 0.3]);
    assert_eq!(c1, vec![0.0, 0.0]);
}

/// MESA's last guard (`mesh_adjust.f90:278-286`): species 0, `0.3,
/// 0.003, 0.001`, takes its smaller slope 0.002; four species fall at
/// 0.0019 each; the last two sit at extrema. The slopes sum positive, so
/// the largest (species 0) becomes minus the others, -0.0076, whose face
/// value `0.003 - 0.0038` is negative, and every slope is set to zero.
#[test]
fn a_slope_that_would_take_a_face_below_zero_zeroes_every_slope() {
    let r = [0.1019, 0.1, 0.0981];
    let x = three_cells(&[
        [0.30, 0.003, 0.001],
        r,
        r,
        r,
        r,
        [0.1, 0.497, 0.2],
        [0.1924, 0.1, 0.4066],
    ]);
    let (c0, c1) = linear_composition(&[1.0; 3], &x, 1);
    assert_eq!(c1, vec![0.0; 7]);
    assert_eq!(c0, vec![0.003, 0.1, 0.1, 0.1, 0.1, 0.497, 0.1]);
}

/// A composition linear in mass across cells of unequal mass is
/// reproduced at the centres of `n` equal children of a cell, for `n`
/// from 2 to 5, to rounding.
#[test]
fn a_linear_profile_is_reproduced_in_every_child() {
    let dm = [2.0, 1.0, 3.0];
    let face = [0.0, 2.0, 3.0, 6.0];
    let centre = |k: usize| 0.5 * (face[k] + face[k + 1]);
    // Mass measured from the surface here; X(h) = 0.7 - 0.05 h.
    let h1 = |h: f64| 0.7 - 0.05 * h;
    let x = three_cells(&[
        [h1(centre(0)), h1(centre(1)), h1(centre(2))],
        [
            1.0 - h1(centre(0)),
            1.0 - h1(centre(1)),
            1.0 - h1(centre(2)),
        ],
    ]);
    let (c0, c1) = linear_composition(&dm, &x, 1);
    for n in 2..=5_u32 {
        for j in 0..n {
            // Mass coordinate from the centre: m - m_c = -(h - h_c).
            let h = face[1] + (f64::from(j) + 0.5) * dm[1] / f64::from(n);
            let dm_c = -(h - centre(1));
            let v0 = c0[0] + c1[0] * dm_c;
            let v1 = c0[1] + c1[1] * dm_c;
            assert!((v0 - h1(h)).abs() < 4e-16, "n {n} child {j}: {v0}");
            assert!((v0 + v1 - 1.0).abs() < 4e-16, "n {n} child {j}");
        }
    }
}

/// A trace species next to zero (`1e-10, 1e-12, 0`): the mean slope
/// would take the inner face below zero, so `get1_lpp` takes the smaller
/// slope and the children of a split stay in `[0, 1]`.
#[test]
fn a_trace_species_near_zero_stays_in_zero_one() {
    let x = three_cells(&[
        [0.7, 0.6, 0.5],
        [0.3 - 1e-10, 0.4 - 1e-12, 0.5],
        [1e-10, 1e-12, 0.0],
    ]);
    let (c0, c1) = linear_composition(&[1.0; 3], &x, 1);
    for n in 2..=4_u32 {
        for j in 0..n {
            let dm_c = 0.5 - (f64::from(j) + 0.5) / f64::from(n);
            for s in 0..3 {
                let v = c0[s] + c1[s] * dm_c;
                assert!(
                    (0.0..=1.0).contains(&v),
                    "n {n} child {j} species {s}: {v}"
                );
            }
        }
    }
    assert!(c1[2] > 0.0 && c1[2] <= 1e-12, "trace slope {}", c1[2]);
}

/// EOS output of every cell of `s`.
fn eos_of(eos: &OracleEos, sp: &Species, s: &State) -> EosOut {
    let mut out = EosOut::default();
    Provider::<Exact>::eval_batch(
        eos,
        BatchKey::new(s.model_number, 0),
        &thermo_batch(sp, s),
        &mut out,
        &mut (),
        &mut CostCounters::default(),
    )
    .expect("eos");
    out
}

/// Old cells of `old` split in `new`, with their children (surface
/// first), outside the `protect` outer cells and away from the centre.
fn split_groups(
    old: &State,
    new: &State,
    protect: usize,
) -> Vec<(usize, Vec<usize>)> {
    (protect.max(1)..old.n_zones() - 1)
        .map(|k| (k, children(old, new, k)))
        .filter(|(_, c)| c.len() >= 2)
        .collect()
}

/// The limiter of the split slopes (`get1_lpp`, linear branch,
/// `mesh_adjust.f90:1720-1807`): a linear profile keeps its slope; next
/// to a step the mean of the two slopes would carry the step's value
/// into the face, so the smaller slope, that of the flat side, is
/// taken; an extremum has none.
#[test]
fn the_limited_slope_keeps_a_linear_profile_and_takes_the_flat_side_at_a_step()
{
    // Values 3, 2, 1 at centres 1 g apart: slope 1 per g toward the centre.
    assert_eq!(limited_slope([3.0, 2.0, 1.0], [1.0; 3]), 1.0);
    // Unequal masses on a linear profile: centres 1.5 g and 2.5 g away.
    assert_eq!(limited_slope([3.5, 2.0, -0.5], [2.0, 1.0, 4.0]), 1.0);
    // A step on the inner side: 1.0, 0.99, 0.5 gives slopes 0.01 and 0.49.
    let s = limited_slope([1.0, 0.99, 0.5], [1.0; 3]);
    assert_eq!(s, (1.0_f64 - 0.99) / 1.0);
    assert_eq!(limited_slope([1.0, 2.0, 1.0], [1.0; 3]), 0.0);
}

/// Children of a split with `split_slopes` (`#2225`): their specific
/// volumes sum, mass weighted, to the parent's and set the radii of the
/// internal faces; their energies sum to the parent's; neither leaves
/// the range of the parent and its two neighbours; and the star keeps
/// its mass, species and internal energy.
#[test]
fn split_children_with_slopes_keep_the_parents_volume_and_energy_without_new_extrema(
) {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let msun = 1.988_409_870_698_051e33;
    let (old, _) = with_composition_ramp(&start, 0.10 * msun, 0.16 * msun, 0.1);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    assert!(!mesh.controls.split_slopes, "off by default");
    mesh.controls.split_slopes = true;
    mesh.controls.split_linear_x = true;
    let protect = mesh.controls.protect_outer;
    let new = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    check_conserved(&check_eos, &micro.net.species, &old, &new, protect);
    let (eo, en) = (
        eos_of(&check_eos, &micro.net.species, &old),
        eos_of(&check_eos, &micro.net.species, &new),
    );
    let groups = split_groups(&old, &new, protect);
    assert!(groups.len() > 10, "{} split cells", groups.len());
    let v = |s: &State, k: usize| Exact::exp(-s.ln_rho[k]);
    let cube = |s: &State, k: usize| Exact::exp(3.0 * s.ln_r[k]);
    let mut sloped = 0;
    for (k, c) in &groups {
        let near = [k - 1, *k, k + 1];
        let range = |f: &dyn Fn(usize) -> f64| {
            let vals = near.map(f);
            (
                vals.iter().copied().fold(f64::INFINITY, f64::min),
                vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
            )
        };
        let (vlo, vhi) = range(&|i| v(&old, i));
        let (elo, ehi) = range(&|i| eo.e.val[i]);
        let vol: f64 = c.iter().map(|&j| new.dm[j] * v(&new, j)).sum();
        let want = old.dm[*k] * v(&old, *k);
        assert!(
            ((vol - want) / want).abs() <= 1e-14,
            "cell {k}: children's volume {vol:e} against {want:e}"
        );
        let en_sum: f64 = c.iter().map(|&j| new.dm[j] * en.e.val[j]).sum();
        let en_want = old.dm[*k] * eo.e.val[*k];
        assert!(
            ((en_sum - en_want) / en_want).abs() <= 1e-12,
            "cell {k}: children's energy {en_sum:e} against {en_want:e}"
        );
        // Geometric volume over specific volume: the parent's ratio in
        // every child (radii follow the children's volumes).
        let geo = |s: &State, j: usize| {
            let inner = if j + 1 < s.n_zones() {
                cube(s, j + 1)
            } else {
                0.0
            };
            (cube(s, j) - inner) / (s.dm[j] * v(s, j))
        };
        // Rounding of `r^3` at a face, relative to a cell's `Delta r^3`:
        // `r^3 = exp(3 ln r)` with `ln r` near 25 carries about
        // `3 * 25 eps` of it; large in thin cells.
        let rounding = |s: &State, j: usize| {
            let inner = if j + 1 < s.n_zones() {
                cube(s, j + 1)
            } else {
                0.0
            };
            100.0 * f64::EPSILON * cube(s, j) / (cube(s, j) - inner)
        };
        let parent = geo(&old, *k);
        for &j in c {
            let tol = 1e-13 + rounding(&new, j) + rounding(&old, *k);
            assert!(
                ((geo(&new, j) - parent) / parent).abs() <= tol,
                "child {j} of {k}: geometric over specific volume {:e} against {parent:e}",
                geo(&new, j)
            );
            let (vj, ej) = (v(&new, j), en.e.val[j]);
            assert!(
                vj >= vlo * (1.0 - 1e-14) && vj <= vhi * (1.0 + 1e-14),
                "child {j} of {k}: v {vj:e} outside [{vlo:e}, {vhi:e}]"
            );
            assert!(
                ej >= elo * (1.0 - 1e-12) && ej <= ehi * (1.0 + 1e-12),
                "child {j} of {k}: e {ej:e} outside [{elo:e}, {ehi:e}]"
            );
        }
        if new.ln_rho[c[0]] != new.ln_rho[c[1]] {
            sloped += 1;
        }
    }
    assert!(
        sloped * 2 > groups.len(),
        "{sloped} of {} split cells sloped",
        groups.len()
    );
}

/// Where neighbouring cells differ only in trace amounts of composition,
/// the faces between children of a split must step the pressure as
/// hydrostatic equilibrium does, so that the Brunt `B` there, the
/// composition's share of that step, stays as small as the composition
/// difference (`#2225`). Children that copy the parent's density and
/// temperature step it by the composition alone, about nothing, and `B`
/// reads `-1/chi_T` whatever the difference.
#[test]
fn split_children_with_slopes_step_their_pressure_hydrostatically() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let msun = 1.988_409_870_698_051e33;
    let (old, _) =
        with_composition_ramp(&start, 0.10 * msun, 0.16 * msun, 1e-6);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    mesh.controls.split_linear_x = true;
    let protect = mesh.controls.protect_outer;
    let g = 6.674_30e-8;
    // Ratio of each internal face's pressure step to the hydrostatic one,
    // and whether `P` rises strictly inwards through each group and its
    // neighbours.
    let ratios = |new: &State| -> (Vec<f64>, bool) {
        let e = eos_of(&check_eos, &micro.net.species, new);
        let mf = spyres_next_star::physics::face_masses(&new.dm);
        let mut out = Vec::new();
        let mut monotone = true;
        for (_, c) in split_groups(&old, new, protect) {
            let (a, b) = (c[0] - 1, c[c.len() - 1] + 1);
            for j in a..b {
                monotone &= e.ln_p.val[j] < e.ln_p.val[j + 1];
            }
            for &j in &c[1..] {
                let r = Exact::exp(new.ln_r[j]);
                let p = 0.5
                    * (Exact::exp(e.ln_p.val[j - 1])
                        + Exact::exp(e.ln_p.val[j]));
                let dm_bar = 0.5 * (new.dm[j - 1] + new.dm[j]);
                let hydro = g * mf[j] * dm_bar
                    / (4.0 * std::f64::consts::PI * r * r * r * r * p);
                out.push((e.ln_p.val[j] - e.ln_p.val[j - 1]) / hydro);
            }
        }
        (out, monotone)
    };
    let copied = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    let (rc, _) = ratios(&copied);
    assert!(!rc.is_empty());
    assert!(
        rc.iter().all(|q| q.abs() < 0.05),
        "copied children step P by the composition alone: {rc:?}"
    );
    mesh.controls.split_slopes = true;
    let sloped = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    let (rs, monotone) = ratios(&sloped);
    assert!(monotone, "P does not rise strictly inwards through a split");
    assert!(
        rs.iter().all(|q| (0.5..=1.5).contains(q)),
        "pressure steps against hydrostatic: {rs:?}"
    );
}

/// At a composition step (`#2222`), children with `split_slopes` take
/// the density trend of their own side: the limiter keeps the flat
/// side's slope, so no child moves from its parent by more than the
/// parent differs from its neighbour of the same composition (the
/// interpolation between centres moves them by a share of the step).
#[test]
fn split_children_with_slopes_at_a_composition_step_keep_their_own_sides_density(
) {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let (stepped, k0) =
        with_composition_step(&start, 0.13 * 1.988_409_870_698_051e33);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    mesh.controls.split_slopes = true;
    mesh.controls.split_linear_x = true;
    let new = remesh(&mut mesh, &stepped, 1.0).expect("the step splits");
    for (k, same) in [(k0 - 1, k0 - 2), (k0, k0 + 1)] {
        let c = children(&stepped, &new, k);
        assert!(c.len() >= 2, "cell {k} at the step splits");
        let own = (stepped.ln_rho[k] - stepped.ln_rho[same]).abs();
        let step = (stepped.ln_rho[k0 - 1] - stepped.ln_rho[k0]).abs();
        for j in c {
            let d = (new.ln_rho[j] - stepped.ln_rho[k]).abs();
            assert!(
                d <= own + 1e-12 && d < 0.1 * step,
                "child {j} of {k}: moved {d:e} in ln rho, own trend {own:e}, step {step:e}"
            );
        }
    }
}

/// Children of a split with `split_slopes` in a smooth stratified star
/// (`#2225`): their temperatures lie on the line through the two
/// neighbours' (in mass), within the profile's curvature (the parent's
/// own distance from that line, which bounds the limiter's error). With
/// MESA's potential-energy correction given per child
/// (`mesh_adjust.f90:1474-1478`), `pe_parent - pe_child` rises inward
/// across the parent and heats the inner child against the outer, a
/// temperature sawtooth several times that size.
#[test]
fn split_children_with_slopes_in_a_smooth_star_keep_temperature_on_the_neighbours_line(
) {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let old = zams_model::<Exact>(&toy).expect("toy model").state;
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    mesh.controls.split_slopes = true;
    mesh.controls.split_linear_x = true;
    // The recipe's value, MESA's default
    // (`max_rel_delta_IE_for_mesh_total_energy_balance`).
    mesh.controls.max_rel_delta_ie = 0.05;
    let protect = mesh.controls.protect_outer;
    let new = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    let centre = |s: &State| -> Vec<f64> {
        let mf = spyres_next_star::physics::face_masses(&s.dm);
        mf.iter().zip(&s.dm).map(|(m, d)| m - 0.5 * d).collect()
    };
    let (co, cn) = (centre(&old), centre(&new));
    let groups = split_groups(&old, &new, protect);
    assert!(groups.len() > 10, "{} split cells", groups.len());
    // Each child's distance from the line, less the children's mean
    // distance: the mean moves with the (pooled) energy correction, which
    // is of the order of the curvature of `m / r`, the same for every
    // child; the spread among the children is the sawtooth.
    let mut worst = (0.0_f64, 0);
    for (k, c) in &groups {
        let (a, b) = (k - 1, k + 1);
        let line = |m: f64| {
            old.ln_t[a]
                + (old.ln_t[b] - old.ln_t[a]) * (m - co[a]) / (co[b] - co[a])
        };
        let curvature = (old.ln_t[*k] - line(co[*k])).abs();
        let off: Vec<f64> =
            c.iter().map(|&j| new.ln_t[j] - line(cn[j])).collect();
        let mean = off.iter().sum::<f64>() / off.len() as f64;
        // A floor for cells at an inflection, far below the sawtooth.
        let scale = curvature.max(1e-6);
        for d in &off {
            let ratio = (d - mean).abs() / scale;
            if ratio > worst.0 {
                worst = (ratio, *k);
            }
        }
    }
    assert!(
        worst.0 <= 2.0,
        "children's ln T spread {:.2} curvatures about the neighbours' line (cell {})",
        worst.0,
        worst.1
    );
}

/// The potential-energy correction of a split with `split_slopes` is
/// pooled over the children before it is capped (`#2225`): with a cap
/// that some child's own correction exceeds but no split's mean does,
/// every split still closes its total energy, internal plus potential
/// (the cells' `-G (m_k/r_k + m_{k+1}/r_{k+1}) / 2`), to the energy
/// solve's tolerance. Capping per child would drop the part above the
/// cap from that child alone.
#[test]
fn a_split_with_slopes_closes_its_total_energy_when_one_child_alone_would_hit_the_cap(
) {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let old = zams_model::<Exact>(&toy).expect("toy model").state;
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    mesh.controls.split_slopes = true;
    mesh.controls.split_linear_x = true;
    let protect = mesh.controls.protect_outer;
    let pe = spyres_next_star::physics::cell_specific_pe;
    let eo = eos_of(&check_eos, &micro.net.species, &old);
    let pe_old = pe(&old.dm, &old.ln_r, (old.inner.m, old.inner.r));
    // The children's radii do not depend on the cap: find, for each
    // split, the largest child's and the pooled correction over the
    // parent's energy.
    mesh.controls.max_rel_delta_ie = 1.0;
    let probe = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    let pe_probe = pe(&probe.dm, &probe.ln_r, (probe.inner.m, probe.inner.r));
    let groups = split_groups(&old, &probe, protect);
    let (mut child_max, mut pool_max) = (0.0_f64, 0.0_f64);
    for (k, c) in &groups {
        let dm: f64 = c.iter().map(|&j| probe.dm[j]).sum();
        let pooled: f64 = c
            .iter()
            .map(|&j| probe.dm[j] * (pe_old[*k] - pe_probe[j]))
            .sum::<f64>()
            / dm;
        pool_max = pool_max.max(pooled.abs() / eo.e.val[*k]);
        for &j in c {
            child_max =
                child_max.max((pe_old[*k] - pe_probe[j]).abs() / eo.e.val[*k]);
        }
    }
    assert!(
        pool_max * 4.0 < child_max,
        "pooled {pool_max:e} against one child {child_max:e}"
    );
    mesh.controls.max_rel_delta_ie = (pool_max * child_max).sqrt();
    let new = remesh(&mut mesh, &old, 0.25).expect("a fine mesh splits");
    assert_eq!(new.dm, probe.dm, "the same plan");
    let en = eos_of(&check_eos, &micro.net.species, &new);
    let pe_new = pe(&new.dm, &new.ln_r, (new.inner.m, new.inner.r));
    for (k, c) in &groups {
        let before = old.dm[*k] * (eo.e.val[*k] + pe_old[*k]);
        let after: f64 = c
            .iter()
            .map(|&j| new.dm[j] * (en.e.val[j] + pe_new[j]))
            .sum();
        let scale = old.dm[*k] * eo.e.val[*k];
        assert!(
            ((after - before) / scale).abs() <= 1e-12,
            "split {k}: total energy {before:e} -> {after:e} ({:e} of its internal energy)",
            (after - before) / scale
        );
    }
}

/// Largest ratio of neighbouring cell masses where the larger cell is one
/// the remesher may split (protected cells keep their size), with its
/// place.
fn worst_free_ratio(
    s: &State,
    protect_outer: usize,
    protect_inner: usize,
) -> (f64, usize) {
    let nz = s.n_zones();
    let free = |k: usize| k >= protect_outer && k + protect_inner < nz;
    (0..nz - 1)
        .filter_map(|k| {
            let (a, b) = (s.dm[k], s.dm[k + 1]);
            let big = if a >= b { k } else { k + 1 };
            free(big).then(|| (a.max(b) / a.min(b), k))
        })
        .fold((0.0, 0), |w, v| if v.0 > w.0 { v } else { w })
}

/// MESA's `smooth_new_points` (`mesh_plan.f90:526-600`, `#2225`): with
/// `ratio_splits` a coarse remesh of a fine mesh leaves no free cell more
/// than `max_ratio` times a neighbour, and conserves mass, species and
/// internal energy; without it the same remesh leaves larger jumps.
#[test]
fn ratio_splits_keep_neighbouring_cells_within_the_largest_ratio_only_when_asked(
) {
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
    assert!(!mesh.controls.ratio_splits, "off is the default");
    let (po, pi) = (mesh.controls.protect_outer, mesh.controls.protect_inner);
    let check_eos = OracleEos::new(micro.eos.chem_id().to_vec());
    let fine = remesh(&mut mesh, &start, 0.2).expect("a fine mesh splits");
    // A ratio below the default's 2.5, so that the plan of the toy model
    // breaks it (with 2.5 its worst neighbours differ by 2.3).
    mesh.controls.max_ratio = 1.5;
    let coarse = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    let (off, at) = worst_free_ratio(&coarse, po, pi);
    assert!(
        off > mesh.controls.max_ratio,
        "off: worst ratio {off} at {at}, not a test"
    );

    mesh.controls.ratio_splits = true;
    let smooth = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    let (on, at) = worst_free_ratio(&smooth, po, pi);
    assert!(
        on <= mesh.controls.max_ratio * (1.0 + 1e-12),
        "on: worst ratio {on} at cell {at} (off: {off})"
    );
    assert!(smooth.n_zones() > coarse.n_zones());
    check_conserved(&check_eos, &micro.net.species, &fine, &smooth, po);
}

/// The ratio rule's limits (`#2225`): below `sqrt(2)` a split can call for
/// another next to it, so the plan is an error that names the ratio; and
/// MESA's lower bound on a split cell (`okay_to_split1`,
/// `mesh_plan.f90:474`) refuses every split when set above the cells, the
/// refusals are counted, and the plan is then the plan without the rule.
#[test]
fn ratio_splits_refuse_a_ratio_below_root_two_and_cells_below_the_lower_bound()
{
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
    let fine = remesh(&mut mesh, &start, 0.2).expect("a fine mesh splits");
    mesh.controls.max_ratio = 1.5;
    let off = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");

    mesh.controls.ratio_splits = true;
    mesh.controls.min_dq_for_split = 1.0;
    let before = mesh.stats.ratio_refused;
    let refused = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    assert!(mesh.stats.ratio_refused > before, "no split was refused");
    assert_eq!(refused.dm, off.dm, "a refused rule changes nothing");

    mesh.controls.min_dq_for_split = 1e-14;
    mesh.controls.max_ratio = 1.3;
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    let e = <StarMesh as Mesh<Exact>>::plan(&mut mesh, &fine, &budget)
        .expect_err("a ratio below sqrt(2) is refused");
    assert!(e.to_string().contains("sqrt(2)"), "{e}");
}

#[test]
fn a_face_point_field_moves_with_the_faces_through_a_split_and_a_merge() {
    // MESA's mlt_vc (mesh_adjust.f90:245-248, 812-871): faces the remesh
    // keeps keep their value bit for bit, new faces take the monotone
    // cubic in mass (Steffen's slopes, `interp_1d_pm.f90`), which stays
    // between the values of the two old faces around it (the centre
    // counting as a face of value 0) and never goes negative.
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let mut start = zams_model::<Exact>(&toy).expect("toy model").state;
    let n = start.n_zones();
    // A speed profile with a convective core and envelope and a gap.
    let v: Vec<f64> = (0..n)
        .map(|k| {
            let q = k as f64 / n as f64;
            if q < 0.2 {
                1e5 * q
            } else if q < 0.7 {
                0.0
            } else {
                3e3 * (1.0 - q)
            }
        })
        .collect();
    spyres_next_star::conv_speed::store(&mut start, v.clone());
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    let fine = remesh(&mut mesh, &start, 0.2).expect("a fine mesh splits");
    let check = |a: &State, b: &State| {
        let (fa, fb) = (
            &a.field("mlt_vc").expect("old field").values,
            &b.field("mlt_vc").expect("new field").values,
        );
        assert_eq!(fb.len(), b.n_zones());
        // Faces by mass from the surface.
        let mass = |s: &State| {
            let mut m = vec![0.0; s.n_zones()];
            for k in 1..s.n_zones() {
                m[k] = m[k - 1] + s.dm[k - 1];
            }
            m
        };
        let (ma, mb) = (mass(a), mass(b));
        let (lo, hi) = fa
            .iter()
            .fold((f64::MAX, 0.0_f64), |(l, h), x| (l.min(*x), h.max(*x)));
        let total: f64 = a.dm.iter().sum();
        let mut kept = 0;
        for (j, m) in mb.iter().enumerate() {
            assert!(fb[j] >= 0.0 && fb[j] >= lo.min(0.0) && fb[j] <= hi);
            // The local bracket: old faces i and i + 1 around the new face
            // (the centre, of value 0, closing the last interval), to the
            // round-off of evaluating the cubic.
            let i = ma.iter().rposition(|x| x <= m).expect("face 0 at 0");
            let (f0, f1) = (fa[i], fa.get(i + 1).copied().unwrap_or(0.0));
            let slack = 1e-14 * f0.abs().max(f1.abs());
            assert!(
                fb[j] >= f0.min(f1) - slack && fb[j] <= f0.max(f1) + slack,
                "face {j} at mass {m:e} of {total:e}: {} outside old faces \
                 {i} and {} ({f0:e}, {f1:e})",
                fb[j],
                i + 1
            );
            // An old face (equal mass from the surface to round-off): the
            // outer face of a kept cell, of the first part of a split cell
            // or of a merged group.
            if let Some(k) = ma
                .iter()
                .position(|x| (x - m).abs() <= 1e-13 * mb[mb.len() - 1])
            {
                assert_eq!(fb[j].to_bits(), fa[k].to_bits(), "face {j}");
                kept += 1;
            }
        }
        assert!(kept >= 10, "only {kept} kept faces");
    };
    check(&start, &fine);
    let coarse = remesh(&mut mesh, &fine, 5.0).expect("a coarse mesh merges");
    check(&fine, &coarse);
}

/// MESA's `max_allowed_nz` (`mesh_plan.f90:405, 917`) stops a plan with
/// an error while it is planned, by either planner. The guards that keep
/// the end cells from halving without end are taken off through the
/// controls (`min_dq_for_split = min_dq = 0`, end-cell limits of `1e-300`),
/// so that each remesh splits both end cells again: without a zone limit
/// the zone count keeps growing, and with one the remesh that would pass
/// it fails, naming both numbers. A finer `mesh_delta_coeff` that asks for
/// more cells in one plan than the limit fails in that plan, and `0` sets
/// no limit (`controls.defaults:5759`).
#[test]
fn a_plan_above_max_allowed_nz_stops_with_an_error_while_it_is_planned() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = ToyConfig::baseline(1.5).with_resolution(2.0, 1.0);
    let start = zams_model::<Exact>(&toy).expect("toy model").state;
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    let nz_faces = std::cell::Cell::new(start.n_zones());
    let mesh = |limit: usize, mesa: bool| {
        let mut m = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        m.mesa_planner = mesa;
        // A radiative star for MESA's planner: no convective face.
        m.mesa_faces =
            Some(Arc::new(std::sync::Mutex::new(vec![
                [false, false];
                nz_faces.get()
            ])));
        m.controls.max_allowed_nz = limit;
        m
    };
    assert_eq!(mesh(0, false).controls.max_allowed_nz, 0);
    assert_eq!(
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true
        )
        .controls
        .max_allowed_nz,
        8000,
        "MESA's default"
    );
    let (base, _) = settle(&mut mesh(0, false), &start, 300);
    let nz = base.n_zones();
    nz_faces.set(nz);
    // The end cells halve at every remesh once their guards are off.
    let unguarded = |m: &mut StarMesh| {
        m.controls.min_dq_for_split = 0.0;
        m.controls.min_dq = 0.0;
        m.controls.max_surface_cell_dq = Some(1e-300);
        m.controls.max_center_cell_dq = Some(1e-300);
    };
    let mut free = mesh(0, false);
    unguarded(&mut free);
    let mut counts = vec![nz];
    let mut s = base.clone();
    for _ in 0..12 {
        s = remesh(&mut free, &s, 1.0).expect("a remesh that splits");
        counts.push(s.n_zones());
    }
    let peak = *counts.iter().max().expect("non-empty counts");
    assert!(
        peak > nz,
        "zone counts without a limit never grew: {counts:?}"
    );
    // Pick a limit strictly between `nz` and `peak` so some remesh passes it.
    let limit = nz + (peak - nz) / 2;
    let expected_round = counts
        .iter()
        .position(|&c| c > limit)
        .expect("peak exceeds limit")
        - 1;
    let mut held = mesh(limit, false);
    unguarded(&mut held);
    held.controls.delta_coeff = 1.0;
    let mut s = base.clone();
    let mut failed = None;
    for round in 0..12 {
        match <StarMesh as Mesh<Exact>>::plan(&mut held, &s, &budget) {
            Ok(Some(_)) => {
                s = remesh(&mut held, &s, 1.0).expect("a remesh that splits");
                assert!(s.n_zones() <= limit, "{} zones", s.n_zones());
            }
            Ok(None) => panic!("the unguarded end cells stopped splitting"),
            Err(e) => {
                failed = Some((round, e.to_string()));
                break;
            }
        }
    }
    let (round, e) = failed.expect("the zone limit stops the remeshes");
    assert_eq!(
        round, expected_round,
        "expected limit {limit} to stop at round {expected_round} (counts={counts:?})"
    );
    let expected_plan = counts[expected_round + 1];
    assert!(
        e.contains(&format!(
            "the plan has {expected_plan} cells, above max_allowed_nz {limit}"
        )),
        "{e}"
    );
    // One plan asking for more than the limit, by either planner.
    for mesa in [false, true] {
        let mut m = mesh(nz + 1, mesa);
        m.controls.delta_coeff = 0.3;
        let e = <StarMesh as Mesh<Exact>>::plan(&mut m, &base, &budget)
            .expect_err("a plan above the limit")
            .to_string();
        assert!(e.contains("max_allowed_nz"), "mesa {mesa}: {e}");
        let mut m = mesh(0, mesa);
        m.controls.delta_coeff = 0.3;
        let plan = <StarMesh as Mesh<Exact>>::plan(&mut m, &base, &budget)
            .expect("no limit")
            .expect("a finer mesh");
        assert!(plan.dm.len() > nz + 1, "mesa {mesa}: {}", plan.dm.len());
    }
}
