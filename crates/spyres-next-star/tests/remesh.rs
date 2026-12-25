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
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::physics::thermo_batch;
use spyres_next_star::remesh::StarMesh;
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

/// MESA's `max_surface_cell_dq` limits the outermost target, and the
/// ratio limit grades the cells next to it: with a limit far below the
/// outer cell, the first free cell splits where it is kept without the
/// limit (`#2225`).
#[test]
fn a_surface_cell_limit_splits_the_first_free_cell_below_it() {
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
    let mut limited = mesh();
    limited.controls.max_surface_cell_dq = Some(outer / 100.0);
    let lim = remesh(&mut limited, &fine, delta).expect("the limit splits");
    let k = limited.controls.protect_outer;
    let free_k = free.as_ref().map_or(fine.dm[k], |f| f.dm[k]);
    assert!(
        lim.dm[k] < 0.75 * free_k,
        "first free cell {:e}, without the limit {free_k:e}",
        lim.dm[k]
    );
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
/// the parent's; by default every child copies the parent's mass
/// fractions, so faces between children have no composition gradient.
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
}
