// SPDX-License-Identifier: GPL-3.0-or-later
//! `j_rot` through a try's mass change (`#2225`, rotation slice S2 step
//! 1a): this crate's [`carry_j_rot`] against the frozen engine's
//! `do_adjust_mass` (`star/private/adjust_mass.f90:196-470, 1114-1571`)
//! on the same arrays, bit for bit; the engine path through the star
//! mesh; and the mixing's factors formed on the state entering the mass
//! change, not the one leaving it.

use std::sync::Arc;

use spyres_chem::NuclideCatalog;
use spyres_next_engine::mesh::{MassRate, Mesh};
use spyres_next_engine::recipe::Component;
use spyres_next_engine::state::State;
use spyres_next_num::{CostCounters, Exact, MathPolicy};
use spyres_next_star::consts::{G, YEAR};
use spyres_next_star::mixing::ConvectiveMixing;
use spyres_next_star::physics::face_masses;
use spyres_next_star::remesh::StarMesh;
use spyres_next_star::rotation::{
    gradr_factors, i_rot, w_of_j, w_of_omega, MeshRotation,
    MixingRotationRecord, RotationControls, StructureRotation, TryAdjustJq,
};
use spyres_next_star::rotation_mass::{
    angular_momentum_removed, carry_j_rot, carry_j_rot_with_omega,
    JLostControls, MassChange,
};
use spyres_next_star::run::Micro;
use spyres_next_star::wind_mesh::{WindMassRule, WindMesh};
use spyres_next_star::StarConfig;
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use spyres_star::mesh::adjust_mass::do_adjust_mass_with_dt;
use spyres_star::{StarControls, StarJobControls, StarModel};

/// A 1.5 Msun toy ZAMS state with `j_rot` of uniform rotation at a third
/// of the surface's critical rate (`j = 2/3 r^2 omega`).
fn rotating() -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(1.0, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    s.dt = 1e5 * YEAR;
    let m = face_masses(&s.dm);
    let r: Vec<f64> = s.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    let omega = 0.33 * (G * m[0] / (r[0] * r[0] * r[0])).sqrt();
    s.j_rot = Some(r.iter().map(|r| 2.0 / 3.0 * r * r * omega).collect());
    s
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The frozen engine's `do_adjust_mass` (explicit region bounds
/// `q_below_const_q`, `q_const_mass`, no `eps_mdot`) on `s`, then this
/// crate's [`carry_j_rot`] on the frozen engine's own old and new cell
/// masses: `j_rot` and `adjust_J_q` agree to the bit.
fn against_frozen(s: &State, delta_m: f64, qs: (f64, f64)) -> (f64, usize) {
    let nz = s.n_zones();
    let sp = spyres_next_star::species::Species::of_net_name("basic.net")
        .expect("species");
    let cat = NuclideCatalog::builtin_ref();
    let chem_id: Vec<usize> = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let ns = chem_id.len();
    assert_eq!(ns, s.x.n_species(), "species");
    let sc = StarControls {
        rotation_flag: true,
        ..StarControls::default()
    };
    let mut fm = StarModel::new(nz, chem_id, StarJobControls::default(), sc);
    let old_x: f64 = s.dm.iter().sum();
    let m = face_masses(&s.dm);
    fm.dm.clone_from(&s.dm);
    fm.dq = s.dm.iter().map(|d| d / old_x).collect();
    fm.q = m.iter().map(|v| v / old_x).collect();
    fm.m.clone_from(&m);
    fm.ln_r.clone_from(&s.ln_r);
    fm.r = s.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    fm.cgrav = vec![G; nz];
    for k in 0..nz {
        for j in 0..ns {
            fm.xa[k * ns + j] = s.x.get(j, k);
        }
    }
    let j_old = s.j_rot.clone().expect("j_rot");
    fm.j_rot.clone_from(&j_old);
    fm.omega = vec![0.0; nz];
    fm.xmstar = old_x;
    fm.m_center = 0.0;
    fm.mstar = old_x;
    fm.mstar_old = old_x;
    let old_dm = fm.dm.clone();
    do_adjust_mass_with_dt(&mut fm, delta_m, 0.0, None, qs.0, qs.1)
        .expect("frozen do_adjust_mass");
    let kb = fm.aux.k_const_mass;
    let new_dm: Vec<f64> = (0..nz)
        .map(|k| if k < kb { fm.dm[k] } else { old_dm[k] })
        .collect();
    let mut j = j_old;
    let out = carry_j_rot(
        &mut j,
        &MassChange {
            old_dm: &old_dm,
            new_dm: &new_dm,
            dm: &fm.dm,
            q: &fm.q,
            k_const_mass: kb,
            delta_m,
            old_mstar: old_x,
            new_mstar: fm.mstar,
            m_center: 0.0,
        },
        &JLostControls::default(),
    )
    .expect("ours");
    // The bit-for-bit claim holds only where the `#244` branch never fires
    // (there the frozen engine adds the overshoot and this crate removes
    // it).
    assert_eq!(out.overshoots, 0, "overshoots at delta_m {delta_m:e}");
    for k in 0..nz {
        assert_eq!(
            j[k].to_bits(),
            fm.j_rot[k].to_bits(),
            "j_rot of cell {k}: ours {:e}, frozen {:e}",
            j[k],
            fm.j_rot[k]
        );
    }
    let q = out.adjust_j_q.expect("adjust_J_q set");
    assert_eq!(q.to_bits(), fm.adjust_j_q.to_bits(), "adjust_J_q");
    (q, kb)
}

#[test]
fn j_rot_through_a_mass_loss_is_the_frozen_engines_bit_for_bit() {
    let s = rotating();
    let mstar: f64 = s.dm.iter().sum();
    for (dm, qs) in [
        (-1e-9, (0.9999, 0.999)),
        (-1e-7, (0.999, 0.99)),
        (-1e-5, (0.99, 0.9)),
    ] {
        let (q, kb) = against_frozen(&s, dm * mstar, qs);
        eprintln!(
            "delta_m {dm:e} Mstar: adjust_J_q {q}, k_const_mass {}",
            kb + 1
        );
        assert!(q < 1.0, "adjust_J_lost acted");
    }
}

/// Without `adjust_J_lost` the point-interval average conserves the
/// angular momentum of the material kept, so the star loses exactly
/// `angular_momentum_removed`; with it, `j_rot(1)` per unit of mass lost
/// (`adjust_J_fraction = 1`). Both to rounding.
#[test]
fn the_star_loses_the_removed_angular_momentum_or_the_surface_js_share() {
    let s = rotating();
    let nz = s.n_zones();
    let old_x: f64 = s.dm.iter().sum();
    let delta_m = -1e-7 * old_x;
    let j0 = s.j_rot.clone().expect("j_rot");
    let dmbar = |dm: &[f64]| -> Vec<f64> {
        let mut b: Vec<f64> = (0..nz)
            .map(|k| {
                if k == 0 {
                    dm[0] / 2.0
                } else {
                    dm[k - 1].midpoint(dm[k])
                }
            })
            .collect();
        b[nz - 1] = dm[nz - 2] / 2.0 + dm[nz - 1];
        b
    };
    let total = |dm: &[f64], j: &[f64]| -> f64 {
        dmbar(dm).iter().zip(j).map(|(m, j)| m * j).sum()
    };
    // This crate's three-region mesh gives the new masses.
    let mut wind =
        WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion);
    let mut moved = s.clone();
    moved.j_rot = None;
    let rate = MassRate {
        mdot: -1.0,
        accreted_x: Vec::new(),
        accreted_j: 0.0,
    };
    <WindMesh as Mesh<Exact>>::change_mass(
        &mut wind,
        &mut moved,
        delta_m,
        &rate,
        &mut CostCounters::default(),
    )
    .expect("mass change");
    let rev = wind.last_revised().expect("revised").clone();
    let kb = rev.k_b;
    let new_dm: Vec<f64> = (0..nz)
        .map(|k| if k < kb { rev.dm_target[k] } else { s.dm[k] })
        .collect();
    let new_x = old_x / (old_x / (old_x + delta_m));
    let change = MassChange {
        old_dm: &s.dm,
        new_dm: &new_dm,
        dm: &rev.dm_target,
        q: &rev.q,
        k_const_mass: kb,
        delta_m,
        old_mstar: old_x,
        new_mstar: new_x,
        m_center: 0.0,
    };
    let before = total(&s.dm, &j0);
    let removed = angular_momentum_removed(&s.dm, &j0, delta_m);
    let tol = 1e-13 * before;
    let mut j = j0.clone();
    let off = JLostControls {
        do_adjust: false,
        ..JLostControls::default()
    };
    let out = carry_j_rot(&mut j, &change, &off).expect("no adjust");
    assert_eq!(out.adjust_j_q, None);
    let after = total(&new_dm, &j);
    eprintln!(
        "J {before:e}; removed {removed:e}; kept {after:e} (miss {:e})",
        after - (before - removed)
    );
    assert!((after - (before - removed)).abs() <= tol);
    let mut j = j0.clone();
    carry_j_rot(&mut j, &change, &JLostControls::default()).expect("adjust");
    let lost = (old_x - new_x) * j0[0];
    let after = total(&rev.dm_target, &j);
    eprintln!(
        "with adjust_J_lost: lost {lost:e}, miss {:e}",
        after - (before - lost)
    );
    assert!((after - (before - lost)).abs() <= tol);
    assert!(
        lost > removed,
        "the surface j exceeds the removed layers' mean"
    );
}

#[test]
fn mass_gain_without_accreted_j_requires_omega_fallback_and_matches_mesa() {
    let s = rotating();
    let nz = s.n_zones();
    let mut j = s.j_rot.clone().expect("j_rot");
    let c = MassChange {
        old_dm: &s.dm,
        new_dm: &s.dm,
        dm: &s.dm,
        q: &s.dm,
        k_const_mass: 10,
        delta_m: 1e20,
        old_mstar: 1.0,
        new_mstar: 1.0,
        m_center: 0.0,
    };
    let err = carry_j_rot(&mut j, &c, &JLostControls::default())
        .expect_err("carry_j_rot must refuse mass gain without accreted j");
    assert!(err.contains("carry_j_rot_with_omega"), "{err}");

    let short = &s.dm[..nz - 1];
    let c = MassChange {
        q: short,
        delta_m: -1e20,
        ..c
    };
    let e = carry_j_rot(&mut j, &c, &JLostControls::default()).unwrap_err();
    assert!(e.contains("q for"), "{e}");

    // Constant-omega fallback (`adjust_mass.f90:1199-1205, 1232-1257`):
    // newly added outer shells with distinct radii inherit `omega_surf` and
    // recompute `j_rot(k) = omega_surf * i_rot(r_k, w_k)`.
    let old_dm = vec![10.0, 20.0, 30.0, 40.0];
    let delta_m = 20.0;
    let new_dm = vec![10.0, 20.0, 30.0, 60.0];
    let old_x: f64 = old_dm.iter().sum();
    let new_x: f64 = new_dm.iter().sum();
    let mut q = vec![1.0_f64; new_dm.len()];
    for k in 1..new_dm.len() {
        q[k] = q[k - 1] - new_dm[k - 1] / new_x;
    }
    let r_face = vec![1.20e11, 1.10e11, 1.00e11, 0.90e11];
    let m_face = vec![1.20e33, 1.15e33, 1.05e33, 0.80e33];
    let c_gain = MassChange {
        old_dm: &old_dm,
        new_dm: &new_dm,
        dm: &new_dm,
        q: &q,
        k_const_mass: 3,
        delta_m,
        old_mstar: old_x,
        new_mstar: new_x,
        m_center: 0.0,
    };
    // Exact check for simple_i_rot = true (`i_rot = 2/3 r^2`).
    let simple_ctl = RotationControls {
        simple_i_rot: true,
        ..RotationControls::default()
    };
    let mut j_simple = vec![1.0e17, 1.2e17, 1.4e17, 1.6e17];
    carry_j_rot_with_omega(
        &mut j_simple,
        &c_gain,
        &JLostControls::default(),
        &r_face,
        &m_face,
        &simple_ctl,
        G,
    )
    .expect("simple omega fallback");
    // q = [1.0, 0.9167, 0.75, 0.5], old/new = 100/120 = 0.8333 -> k_b = 2.
    let k_b = q.iter().position(|&qk| qk <= old_x / new_x).expect("k_b");
    let omega_b = j_simple[k_b] / i_rot::<Exact>(r_face[k_b], 0.0, true);
    for k in 0..k_b {
        let omega_k = j_simple[k] / i_rot::<Exact>(r_face[k], 0.0, true);
        assert!(
            (omega_k - omega_b).abs() / omega_b <= 1.0e-12,
            "cell {k}: omega={omega_k:e} vs surf={omega_b:e}"
        );
        assert!(
            (j_simple[k] - j_simple[k_b]).abs() > 0.0,
            "cell {k}: j_rot must scale with r^2, not stay constant"
        );
    }

    // Full Roche `set1_irot(..., .false.)` path matches `w_of_omega`.
    let full_ctl = RotationControls::default();
    let mut j_full = vec![1.0e17, 1.2e17, 1.4e17, 1.6e17];
    carry_j_rot_with_omega(
        &mut j_full,
        &c_gain,
        &JLostControls::default(),
        &r_face,
        &m_face,
        &full_ctl,
        G,
    )
    .expect("full omega fallback");
    let w_b =
        w_of_j::<Exact>(r_face[k_b], m_face[k_b], j_full[k_b], G, &full_ctl);
    let omega_b_full = j_full[k_b] / i_rot::<Exact>(r_face[k_b], w_b, false);
    for k in 0..k_b {
        let w_k = w_of_omega::<Exact>(
            r_face[k],
            m_face[k],
            omega_b_full,
            G,
            &full_ctl,
        );
        let want_j = omega_b_full * i_rot::<Exact>(r_face[k], w_k, false);
        assert!(
            (j_full[k] - want_j).abs() / want_j <= 1.0e-12,
            "cell {k}: j={:e} vs want={want_j:e}",
            j_full[k]
        );
    }
}

#[test]
fn mass_gain_with_use_accreted_material_j_conserves_total_j_and_checks_bdy() {
    let dmbar = |dm: &[f64]| -> Vec<f64> {
        let nz = dm.len();
        let mut b = vec![0.0_f64; nz];
        b[0] = dm[0] / 2.0;
        for k in 1..nz {
            b[k] = (dm[k - 1] + dm[k]) / 2.0;
        }
        b[nz - 1] = dm[nz - 2] / 2.0 + dm[nz - 1];
        b
    };
    let total = |dm: &[f64], j: &[f64]| -> f64 {
        dmbar(dm).iter().zip(j).map(|(m, j)| m * j).sum()
    };
    let mk_q = |dm: &[f64], xmstar: f64| -> Vec<f64> {
        let mut q = vec![1.0_f64; dm.len()];
        for k in 1..dm.len() {
            q[k] = q[k - 1] - dm[k - 1] / xmstar;
        }
        q
    };

    // Case 1: delta_m < new_dm[0] -> k_below_just_added == 2 (1-based).
    let old_dm = vec![10.0, 20.0, 30.0, 40.0];
    let delta_m = 5.0;
    let new_dm = vec![15.0, 20.0, 30.0, 40.0];
    let old_x: f64 = old_dm.iter().sum();
    let new_x: f64 = new_dm.iter().sum();
    let q = mk_q(&new_dm, new_x);
    let j0 = vec![1.0e17, 1.2e17, 1.4e17, 1.6e17];
    let j_acc = 3.0e17;
    let before = total(&old_dm, &j0);
    let mut j = j0.clone();
    let ctrl = JLostControls {
        use_accreted_material_j: true,
        accreted_material_j: Some(j_acc),
        ..JLostControls::default()
    };
    let c = MassChange {
        old_dm: &old_dm,
        new_dm: &new_dm,
        dm: &new_dm,
        q: &q,
        k_const_mass: 1,
        delta_m,
        old_mstar: old_x,
        new_mstar: new_x,
        m_center: 0.0,
    };
    let out = carry_j_rot(&mut j, &c, &ctrl).expect("k=2 gain");
    let expected = before + delta_m * j_acc;
    let after = total(&new_dm, &j);
    assert!((after - expected).abs() / expected <= 1.0e-15);
    assert_eq!(out.j_lost, -(delta_m * j_acc));
    assert_eq!(out.adjust_j_q, Some(1.0));
    assert_eq!(j[0], j[1]);

    // Case 2: interior k_below_just_added > 2 with shifted middle cell.
    let old_dm = vec![10.0, 10.0, 10.0, 20.0, 50.0];
    let delta_m = 25.0;
    let new_dm = vec![10.0, 10.0, 15.0, 40.0, 50.0];
    let old_x: f64 = old_dm.iter().sum();
    let new_x: f64 = new_dm.iter().sum();
    let q = mk_q(&new_dm, new_x);
    let j0 = vec![1.0e17, 1.1e17, 1.3e17, 1.5e17, 1.8e17];
    let before = total(&old_dm, &j0);
    let mut j = j0.clone();
    let c = MassChange {
        old_dm: &old_dm,
        new_dm: &new_dm,
        dm: &new_dm,
        q: &q,
        k_const_mass: 4,
        delta_m,
        old_mstar: old_x,
        new_mstar: new_x,
        m_center: 0.0,
    };
    let out = carry_j_rot(&mut j, &c, &ctrl).expect("interior gain");
    let expected = before + delta_m * j_acc;
    let after = total(&new_dm, &j);
    assert!((after - expected).abs() / expected <= 1.0e-15);
    assert_eq!(out.j_lost, -(delta_m * j_acc));
    // First k_below_just_added - 2 cells carry j_acc verbatim.
    // q = [1.0, 0.92, 0.84, 0.72, 0.40], old/new = 100/125 = 0.80 -> k = 4 (1-based).
    assert_eq!(j[0], j_acc);
    assert_eq!(j[1], j_acc);
    assert_eq!(j[2], j[3]);

    // Case 3: huge negative accreted_material_j forces bdy_j <= 0 -> Err.
    let mut j = j0;
    let bad_ctrl = JLostControls {
        use_accreted_material_j: true,
        accreted_material_j: Some(-1.0e20),
        ..JLostControls::default()
    };
    let err = carry_j_rot(&mut j, &c, &bad_ctrl).unwrap_err();
    assert!(err.contains("bdy_j"), "{err}");

    // Case 4: sub-ULP delta_m giving k_below_just_added == 1 returns Err.
    let tiny_q = vec![1.0, 0.9, 0.8, 0.4, 0.2];
    let c_tiny = MassChange {
        q: &tiny_q,
        delta_m: 1.0e-20,
        old_mstar: 1.0e33,
        new_mstar: 1.0e33,
        ..c
    };
    let mut j = vec![1.0e17; 5];
    let err = carry_j_rot(&mut j, &c_tiny, &ctrl).unwrap_err();
    assert!(err.contains("k_below_just_added = 1"), "{err}");
}

/// The engine path: the star mesh carries `j_rot` through its mass change
/// as [`carry_j_rot`] does, and records the mixing's factors of the state
/// entering it. The mixing, run on the state leaving it, takes those
/// factors: the test fails if they come from the state after the change.
/// Ending the try clears the record; a record of another try is an error.
#[test]
fn the_mixings_factors_are_those_of_the_state_entering_the_mass_change() {
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let rot = StructureRotation::default();
    let record = MixingRotationRecord::default();
    let mut mesh = StarMesh::new(
        WindMesh::new(false).with_rule(WindMassRule::MesaThreeRegion),
        &micro.eos,
        Arc::clone(&micro.net),
        false,
    );
    mesh.rotation = Some(MeshRotation {
        structure: rot,
        j_lost: JLostControls::default(),
        record: record.clone(),
        adjust_j_q: TryAdjustJq::default(),
        ledger: Default::default(),
        omega_function_weight: 0.0,
    });
    let mut mixing = ConvectiveMixing::new(cfg.conv);
    mixing.rotation = Some(rot);
    mixing.rotation_record = Some(record.clone());

    let pre = rotating();
    let delta_m = -1e-6 * pre.dm.iter().sum::<f64>();
    let rate = MassRate {
        mdot: delta_m / pre.dt,
        accreted_x: Vec::new(),
        accreted_j: 0.0,
    };
    let mut post = pre.clone();
    <StarMesh as Mesh<Exact>>::change_mass(
        &mut mesh,
        &mut post,
        delta_m,
        &rate,
        &mut CostCounters::default(),
    )
    .expect("mass change");
    let jq = mesh.rotation.as_ref().expect("rotation").adjust_j_q.clone();
    let (d, q) = jq.get(&post).expect("this try").expect("set");
    assert!(d < 0.0 && q.is_some_and(|q| q < 1.0), "adjust_J_q {q:?}");

    let g_pre = gradr_factors::<Exact>(Some(&rot), &pre).expect("pre");
    let g_post = gradr_factors::<Exact>(Some(&rot), &post).expect("post");
    let moved = (0..pre.n_zones())
        .filter(|&k| g_pre[k].to_bits() != g_post[k].to_bits())
        .count();
    eprintln!(
        "{moved} of {} faces' factors moved by the mass change",
        pre.n_zones()
    );
    assert!(moved > 0, "the change moves the factors");

    let (d, _) = micro.evaluate(&post).expect("microphysics");
    let mut work = CostCounters::default();
    mixing
        .form::<Exact>(&post, &d, post.dt, &mut work)
        .expect("mixing");
    assert_eq!(bits(mixing.gradr_face()), bits(&g_pre), "entering state");
    assert_ne!(bits(mixing.gradr_face()), bits(&g_post));

    // The try ends: without a record (a try with no mass change) the
    // mixing forms them on its own state.
    <StarMesh as Component>::on_reject(&mut mesh);
    assert_eq!(jq.get(&post).expect("cleared"), None, "adjust_J_q cleared");
    mixing
        .form::<Exact>(&post, &d, post.dt, &mut work)
        .expect("mixing");
    assert_eq!(bits(mixing.gradr_face()), bits(&g_post), "own state");

    // A record of another try is refused.
    record.record::<Exact>(&rot, &pre).expect("record");
    let mut retry = post.clone();
    retry.dt *= 0.5;
    let e = mixing
        .form::<Exact>(&retry, &d, retry.dt, &mut work)
        .unwrap_err()
        .to_string();
    assert!(e.contains("another try"), "{e}");
    <StarMesh as Component>::on_accept(&mut mesh, &post);
    assert_eq!(record.read(&retry).expect("cleared"), None);

    // A state carrying `j_rot` reaches a mesh without rotation: refused.
    mesh.rotation = None;
    let mut again = pre.clone();
    let e = <StarMesh as Mesh<Exact>>::change_mass(
        &mut mesh,
        &mut again,
        delta_m,
        &rate,
        &mut CostCounters::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(e.contains("no rotation"), "{e}");
}
