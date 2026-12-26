// SPDX-License-Identifier: GPL-3.0-or-later
//! `j_rot` across a remesh (`#2225`, rotation slice S2 step 1b): MESA's
//! `adjust1_omega` against the frozen engine's `remap_onto_dq` bit for
//! bit, the angular momentum it keeps, the engine's remesher and uniform
//! refinement carrying it, and the inner boundary's mass in the rotation
//! factors.

use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::G;
use spyres_next_star::physics::face_masses;
use spyres_next_star::rotation::{
    enclosed_masses, gradr_factors, HeldRotation, StructureRotation,
};
use spyres_next_star::rotation_mass::{
    adjust_omega, adjust_omega_counted, clip_overshoot,
};
use spyres_next_toy::model::zams_model;
use spyres_next_toy::recipe::ToyConfig;
use spyres_star::mesh::remap::remap_onto_dq;
use spyres_star::{
    load_zams_model, set_hydro_vars, set_rotation_info,
    use_xh_to_update_i_rot_and_j_rot, StarControls, StarJobControls,
};

/// A 1.5 Msun toy ZAMS state with `j_rot` of uniform rotation at a third
/// of the surface's critical rate (`j = 2/3 r^2 omega`).
fn rotating(res: f64) -> State {
    let toy = ToyConfig::baseline(1.5).with_resolution(res, 1.0);
    let mut s = zams_model::<Exact>(&toy).expect("toy model").state;
    let m = face_masses(&s.dm);
    let r: Vec<f64> = s.ln_r.iter().map(|&v| Exact::exp(v)).collect();
    let omega = 0.33 * (G * m[0] / (r[0] * r[0] * r[0])).sqrt();
    s.j_rot = Some(r.iter().map(|r| 2.0 / 3.0 * r * r * omega).collect());
    s
}

/// MESA's point intervals `dqbar` of cells `dq` (`mesh_adjust.f90:
/// 139-152`).
#[allow(clippy::manual_midpoint)] // MESA's formula, `0.5*(a+b)`.
fn dqbar(dq: &[f64]) -> Vec<f64> {
    let n = dq.len();
    let mut b: Vec<f64> = (0..n)
        .map(|k| {
            if k == 0 {
                0.5 * dq[0]
            } else {
                0.5 * (dq[k - 1] + dq[k])
            }
        })
        .collect();
    b[n - 1] = 0.5 * dq[n - 2] + dq[n - 1];
    b
}

/// `sum j dqbar`: the angular momentum `adjust1_omega` keeps.
fn point_j(dq: &[f64], j: &[f64]) -> f64 {
    dqbar(dq).iter().zip(j).map(|(b, j)| b * j).sum()
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The frozen engine's 1 Msun rotating ZAMS model, as its own remesh
/// tests build it (`omega` rising linearly inward from `1e-4` to `2e-4`
/// rad s^-1, `j_rot` from `xh`).
fn frozen_rotating() -> spyres_star::StarModel {
    let mut controls = StarControls {
        rotation_flag: true,
        ..StarControls::default()
    };
    controls.initial_mass = 1.0;
    controls.initial_z = 0.02;
    controls.zbase = 0.02;
    controls.okay_to_remesh = true;
    let mut model = load_zams_model(controls, StarJobControls::default())
        .expect("1 Msun ZAMS");
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    let nz = model.nz;
    #[allow(clippy::cast_precision_loss)]
    for (k, w) in model.omega.iter_mut().enumerate().take(nz) {
        *w = 1.0e-4 * (1.0 + k as f64 / (nz - 1) as f64);
    }
    use_xh_to_update_i_rot_and_j_rot(&mut model);
    set_rotation_info(&mut model, false);
    set_hydro_vars(&mut model, false, false).expect("set_hydro_vars");
    model
}

/// A plan of keeps, splits into two and three, and merges of two and
/// three over all of `dq`: the new `dq` and each new cell's old source
/// (MESA's `comes_from`).
fn mixed_plan(dq: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let (mut out, mut from) = (Vec::new(), Vec::new());
    let mut k = 0;
    let mut i = 0;
    while k < dq.len() {
        match i % 5 {
            1 if k + 1 < dq.len() => {
                out.push(dq[k] + dq[k + 1]);
                from.push(k);
                k += 2;
            }
            3 if k + 2 < dq.len() => {
                out.push(dq[k] + dq[k + 1] + dq[k + 2]);
                from.push(k);
                k += 3;
            }
            2 => {
                out.extend([0.5 * dq[k]; 2]);
                from.extend([k; 2]);
                k += 1;
            }
            4 => {
                let t = dq[k] / 3.0;
                out.extend([t, t, dq[k] - 2.0 * t]);
                from.extend([k; 3]);
                k += 1;
            }
            _ => {
                out.push(dq[k]);
                from.push(k);
                k += 1;
            }
        }
        i += 1;
    }
    (out, from)
}

/// The oracle: the frozen engine's `adjust1_omega` (through
/// `remap_onto_dq`, its whole remesh) on a plan of keeps, splits and
/// merges over every cell of a 1 Msun ZAMS model, and this crate's
/// [`adjust_omega`] on the same old and new `dq` (in `q` units, total 1)
/// give the same `j_rot` to the bit in every cell.
#[test]
fn j_rot_through_a_remesh_of_keeps_splits_and_merges_is_the_frozen_engines_bit_for_bit_outside_the_overshoot_cells(
) {
    let mut model = frozen_rotating();
    let (old_dq, old_j) = (model.dq.clone(), model.j_rot.clone());
    let nz_old = model.nz;
    let (target, from) = mixed_plan(&old_dq);
    // Splits repeat a source and merges skip some.
    assert!(from.windows(2).any(|w| w[0] == w[1]));
    assert!(from.windows(2).any(|w| w[1] > w[0] + 1));
    assert_eq!(*from.last().unwrap(), nz_old - 1);
    remap_onto_dq(&mut model, &target).expect("frozen remesh");
    assert_eq!(model.nz, target.len(), "the frozen engine took the plan");
    // The frozen plan may adjust the tail `dq` (`fix_tail_dq`); the kernel
    // reads the `dq` it took.
    let new_dq = model.dq.clone();
    let (ours, hits) =
        adjust_omega_counted(&old_dq, &new_dq, (1.0, 1.0), &from, &old_j)
            .expect("ours");
    // Departure from MESA (`#244`): where the `dq too large` branch fires
    // the frozen engine adds the overshoot and this crate removes it; those
    // cells are checked against the bound of [`assert_overshoot_cells`],
    // every other cell to the bit.
    assert_eq!(hits.len(), 3, "cells where the branch fires: {hits:?}");
    assert_overshoot_cells(
        &old_dq,
        &new_dq,
        &old_j,
        &ours,
        &model.j_rot,
        &hits,
    );
    let differ: Vec<usize> = (0..ours.len())
        .filter(|&k| !hits.contains(&k))
        .filter(|&k| ours[k].to_bits() != model.j_rot[k].to_bits())
        .collect();
    assert!(
        differ.is_empty(),
        "{} of {} cells differ, first {:?}: ours {:e}, frozen {:e}",
        differ.len(),
        ours.len(),
        differ.first(),
        ours[differ[0]],
        model.j_rot[differ[0]]
    );
    let keep = |v: &[f64]| -> Vec<u64> {
        (0..ours.len())
            .filter(|k| !hits.contains(k))
            .map(|k| v[k].to_bits())
            .collect()
    };
    assert_eq!(keep(&ours), keep(&model.j_rot));
    // Not vacuous: most cells moved.
    let moved = ours
        .iter()
        .zip(&old_j)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert!(2 * moved > nz_old, "{moved} of {nz_old} cells moved");
}

/// Closed forms of [`adjust_omega`] in mass units on a toy star: uniform
/// `j` stays uniform to rounding, and `sum j dmbar` (the angular momentum
/// of MESA's point intervals) is kept to rounding through a refinement
/// and a coarsening.
#[test]
fn adjust_omega_keeps_uniform_j_and_the_point_angular_momentum() {
    let s = rotating(1.0);
    let dm = &s.dm;
    let tot: f64 = dm.iter().sum();
    let (fine, from) = mixed_plan(dm);
    let tf: f64 = fine.iter().sum();
    let uni = vec![3.0e17; dm.len()];
    let u = adjust_omega(dm, &fine, (tot, tf), &from, &uni).expect("uniform");
    assert!(u.iter().all(|v| (v / 3.0e17 - 1.0).abs() < 1e-14), "{u:?}");
    let j = s.j_rot.as_deref().expect("j_rot");
    let jf = adjust_omega(dm, &fine, (tot, tf), &from, j).expect("fine");
    let (j0, j1) = (point_j(dm, j), point_j(&fine, &jf));
    assert!((j1 / j0 - 1.0).abs() < 1e-13, "J {j0:e} -> {j1:e}");
    // Each new j lies within the range of the old.
    let (lo, hi) = j
        .iter()
        .fold((f64::MAX, 0.0_f64), |(a, b), &v| (a.min(v), b.max(v)));
    assert!(jf
        .iter()
        .all(|&v| v >= lo * (1.0 - 1e-14) && v <= hi * (1.0 + 1e-14)));
    // Refusals.
    assert!(adjust_omega(dm, &fine, (tot, tf), &from[1..], j).is_err());
    let mut bad = from.clone();
    bad[0] = dm.len();
    assert!(adjust_omega(dm, &fine, (tot, tf), &bad, j).is_err());
}

/// The engine's remesher (refine, then coarsen) and the uniform
/// refinement carry `j_rot` onto every new cell, keeping `sum j dmbar` to
/// rounding.
#[test]
fn the_remesher_and_the_refinement_carry_j_rot_keeping_the_point_angular_momentum(
) {
    use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
    use spyres_next_engine::dial::Accuracy;
    use spyres_next_engine::mesh::Mesh;
    use spyres_next_star::remesh::StarMesh;
    use spyres_next_star::run::Micro;
    use spyres_next_star::wind_mesh::WindMesh;
    use spyres_next_star::StarConfig;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let start = rotating(2.0);
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    let mut remesh = |from: &State, delta: f64| {
        mesh.controls.delta_coeff = delta;
        let plan = <StarMesh as Mesh<Exact>>::plan(&mut mesh, from, &budget)
            .expect("plan")
            .expect("the mesh changes");
        let mut to = from.clone();
        <StarMesh as Mesh<Exact>>::remap(
            &mut mesh,
            &plan,
            from,
            &mut to,
            &mut spyres_next_num::CostCounters::default(),
        )
        .expect("remap");
        to
    };
    let fine = remesh(&start, 0.2);
    let coarse = remesh(&fine, 5.0);
    let refined =
        spyres_next_star::refine::refine(&start, 2).expect("refinement");
    assert!(fine.n_zones() > start.n_zones());
    assert!(coarse.n_zones() < fine.n_zones());
    for (a, b) in [(&start, &fine), (&fine, &coarse), (&start, &refined)] {
        let (ja, jb) =
            (a.j_rot.as_deref().unwrap(), b.j_rot.as_deref().unwrap());
        assert_eq!(jb.len(), b.n_zones());
        let (j0, j1) = (point_j(&a.dm, ja), point_j(&b.dm, jb));
        assert!((j1 / j0 - 1.0).abs() < 1e-12, "J {j0:e} -> {j1:e}");
    }
}

/// MESA's `w_div_w_roche_jrot` reads `s% m`, which holds the inner
/// boundary's `M_center` (`hydro_rotation.f90:55-97`): the mixing's factors
/// are formed on the face masses plus `M_center`, and a core mass moves
/// them.
#[test]
fn the_rotation_factors_count_the_inner_boundarys_mass() {
    let mut s = rotating(1.0);
    let rot = StructureRotation::default();
    let off = gradr_factors::<Exact>(Some(&rot), &s).expect("no core");
    s.inner.m = 0.1 * s.dm.iter().sum::<f64>();
    let m = enclosed_masses(&s);
    let fm = face_masses(&s.dm);
    assert!(m
        .iter()
        .zip(&fm)
        .all(|(a, b)| a.to_bits() == (b + s.inner.m).to_bits()));
    let on = gradr_factors::<Exact>(Some(&rot), &s).expect("core");
    let j = s.j_rot.as_deref().unwrap();
    let want = HeldRotation::form::<Exact>(&rot, &s.ln_r, &m, j, G)
        .expect("held")
        .gradr_factor()
        .expect("factor");
    assert_eq!(bits(&on), bits(&want));
    assert_ne!(on, off, "the core mass moves the factors");
}

/// `(hi, lo)` with `hi + lo == a + b` exactly (Knuth's two-sum).
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let hi = a + b;
    let bb = hi - a;
    (hi, (a - (hi - bb)) + (b - bb))
}

/// `(sum + w) - target`, exactly (`sum + w` and `target` within a factor 2
/// of each other, so `hi - target` is exact by Sterbenz's lemma).
fn residual(sum: f64, w: f64, target: f64) -> f64 {
    let (hi, lo) = two_sum(sum, w);
    (hi - target) + lo
}

/// `ulp(x)` for positive normal `x`.
fn ulp(x: f64) -> f64 {
    f64::from_bits(x.to_bits() + 1) - x
}

/// Departure from MESA (`#244`), the clip itself: when adding a contained
/// interval `d` to the running sum `s` rounds past the new interval's size
/// `t` (`S = fl(s + d) > t`), the clipped weight `w = fl(d - (S - t))`
/// leaves `s + w` within `ulp(S)` of `t`. Derivation: `S - t` is exact
/// (Sterbenz), so `s + w - t = (s + d - S) + (w - (d - (S - t)))`, two
/// roundings of at most `ulp(S)/2` each (`w <= d <= S`). MESA's weight
/// `fl(d + (S - t))` leaves `2 (S - t)` plus the same two roundings, so at
/// least `2 (S - t) - ulp(S)`. Cases from a seeded search over sums of
/// three to six parts in `[0.5, 1.5)`, `t` summed in the other order.
#[test]
fn a_clipped_overshoot_leaves_the_weights_within_one_ulp_of_the_interval() {
    let mut rng = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        #[allow(clippy::cast_precision_loss)]
        let u = (rng >> 11) as f64 / (1u64 << 53) as f64;
        0.5 + u
    };
    let (mut found, mut mesa_further) = (0, 0);
    for i in 0..200_000 {
        let n = 3 + (i % 4);
        let parts: Vec<f64> = (0..n).map(|_| next()).collect();
        let t = parts.iter().rev().fold(0.0, |a, b| a + b);
        let s: f64 = parts[..n - 1].iter().sum();
        let d = parts[n - 1];
        let (w, sum, hit) = clip_overshoot(d, s, t);
        if !hit {
            continue;
        }
        found += 1;
        assert_eq!(sum.to_bits(), t.to_bits());
        let big = s + d;
        let over = big - t;
        let fixed = residual(s, w, t).abs();
        assert!(fixed <= ulp(big), "fixed {fixed:e} vs ulp {:e}", ulp(big));
        let mesa = residual(s, d - (t - big), t).abs();
        assert!(mesa >= 2.0 * over - ulp(big), "MESA's {mesa:e}");
        mesa_further += usize::from(mesa > fixed);
        if found == 50 {
            break;
        }
    }
    assert_eq!(found, 50, "the search found {found} overshoots");
    eprintln!("#244 clip: MESA's weights further from t in {mesa_further}/50");
}

/// Departure from MESA (`#244`) in the cells where the `dq too large`
/// branch fires: this crate's `j_rot` and the frozen engine's (MESA's,
/// which adds the overshoot `ov` to the weight instead of removing it)
/// differ by `2 ov old_j / dqbar` to first order. Bound on `ov`: the
/// branch fires when the interval coordinates `xout` (running sums over
/// the whole star, total `1`) call an old interval contained while the
/// running sum of the `dqbar` passes the new `dqbar`; each `xout` is off
/// from the exact sum by at most `(n - 1) u` (recursive summation of
/// positive terms below `1`, `u = 2^-53`), and four of them (old and new,
/// both ends) decide containment, so `ov <= 4 (n_old + n_new) u`, plus `m
/// u dqbar` from the running sum of `m <= 8` terms. So
/// `|ours - frozen| <= 2 (4 (n_old + n_new) + 8) u jmax / dqbar_k`. That
/// bound passes 1 relative in a cell as small as the centre one, so the
/// cell's angular momentum is bounded too: `|ours - frozen| dqbar_k <= 2
/// (4 (n_old + n_new) + 8) u jmax`, checked against the star's total
/// `sum old_j old_dqbar`.
fn assert_overshoot_cells(
    old_dq: &[f64],
    new_dq: &[f64],
    old_j: &[f64],
    ours: &[f64],
    frozen: &[f64],
    hits: &[usize],
) {
    let u = f64::EPSILON / 2.0;
    #[allow(clippy::cast_precision_loss)]
    let n = (old_j.len() + new_dq.len()) as f64;
    let jmax = old_j.iter().fold(0.0_f64, |a, &b| a.max(b.abs()));
    let ndqbar = dqbar(new_dq);
    let total: f64 = old_j.iter().zip(dqbar(old_dq)).map(|(j, d)| j * d).sum();
    for &k in hits {
        let d = (ours[k] - frozen[k]).abs();
        let bound = 2.0 * (4.0 * n + 8.0) * u * jmax / ndqbar[k];
        assert!(d <= bound, "cell {k}: {d:e} > {bound:e}");
        let cell = d * ndqbar[k];
        let cell_bound = 2.0 * (4.0 * n + 8.0) * u * jmax;
        assert!(cell <= cell_bound, "cell {k}: J {cell:e} > {cell_bound:e}");
        eprintln!(
            "#244 cell {k}: |delta J_cell| / J = {:e} (bound {:e})",
            cell / total,
            cell_bound / total
        );
        eprintln!(
            "#244 cell {k}: |ours - frozen| / j = {:e} (bound {:e})",
            d / frozen[k].abs(),
            bound / frozen[k].abs()
        );
    }
}

/// The `#244` branch on remeshes of merges: a seeded search over plans of
/// merges of two to six cells on the frozen engine's rotating model finds
/// plans where it fires. There this crate and the frozen engine differ
/// only in those cells, within the bound of [`assert_overshoot_cells`],
/// and a uniform old `j_rot` comes back to `(3 m + 2) u` with `m = 8`
/// (`2 m` roundings in `j_tot`, `m` in the weights' sum, one in the
/// division), where MESA's weights leave it `2 ov / dqbar` off.
#[test]
fn where_the_overshoot_branch_fires_the_fix_moves_only_those_cells() {
    let model0 = frozen_rotating();
    let old_dq = model0.dq.clone();
    let old_j = model0.j_rot.clone();
    let nz = model0.nz;
    let mut rng = 0x2545_f491_4f6c_dd1d_u64;
    let mut plan = None;
    for _ in 0..200 {
        let (mut target, mut from) = (Vec::new(), Vec::new());
        let mut k = 0;
        while k < nz {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            #[allow(clippy::cast_possible_truncation)]
            let g = (2 + (rng % 5) as usize).min(nz - k);
            target.push(old_dq[k..k + g].iter().sum::<f64>());
            from.push(k);
            k += g;
        }
        let (_, hits) =
            adjust_omega_counted(&old_dq, &target, (1.0, 1.0), &from, &old_j)
                .expect("search");
        if !hits.is_empty() {
            plan = Some((target, from));
            break;
        }
    }
    let (target, from) = plan.expect("a plan where the branch fires");
    let mut model = model0.clone();
    remap_onto_dq(&mut model, &target).expect("frozen remesh");
    let new_dq = model.dq.clone();
    let (ours, hits) =
        adjust_omega_counted(&old_dq, &new_dq, (1.0, 1.0), &from, &old_j)
            .expect("ours");
    assert!(
        !hits.is_empty(),
        "the branch fires on the frozen engine's dq"
    );
    assert_overshoot_cells(
        &old_dq,
        &new_dq,
        &old_j,
        &ours,
        &model.j_rot,
        &hits,
    );
    let differ: Vec<usize> = (0..ours.len())
        .filter(|&k| ours[k].to_bits() != model.j_rot[k].to_bits())
        .collect();
    assert!(
        differ.iter().all(|k| hits.contains(k)),
        "cells moved outside the branch: {differ:?} vs {hits:?}"
    );
    let u = f64::EPSILON / 2.0;
    let uni = vec![3.0e17; old_j.len()];
    let (back, _) =
        adjust_omega_counted(&old_dq, &new_dq, (1.0, 1.0), &from, &uni)
            .expect("uniform");
    for (k, v) in back.iter().enumerate() {
        let e = (v / 3.0e17 - 1.0).abs();
        assert!(e <= 26.0 * u, "cell {k}: {e:e}");
    }
    eprintln!(
        "#244 on merges: {} cells hit, {} moved, of {}",
        hits.len(),
        differ.len(),
        ours.len()
    );
}
