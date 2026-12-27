// SPDX-License-Identifier: GPL-3.0-or-later
//! Face velocities eliminated through MESA's radius equation (`#2225`,
//! velocity slice 1): the elimination against the five-unknown system,
//! the kinetic-energy rate, MESA's remesh rule `do_v`, the Newton weight,
//! and the momentum row on captured converged states of a collapsing
//! `20M_pre_ms_to_core_collapse` start capture (`SPYRES_VEL_CAPTURE`).

use std::path::PathBuf;
use std::sync::Arc;

use spyres_next_capture::Capture;
use spyres_next_num::{Exact, MathPolicy, Plain, Real};
use spyres_next_star::consts::{FOUR_PI, G};
use spyres_next_star::dual::Dual;
use spyres_next_star::physics::momentum_row;
use spyres_next_star::velocity::{
    acceleration, acceleration_term, cell_specific_ke, eliminated, expm1,
    from_change, kinetic_energy, kinetic_rate, newton_weight, remap,
};

type D1 = Dual<Exact, 1>;

/// `expm1(x)` by its series, for `|x| < 1e-3` (relative error below
/// `x^6 / 720`).
fn expm1_small(x: f64) -> f64 {
    assert!(x.abs() < 1e-3);
    x * (1.0 + x / 2.0 * (1.0 + x / 3.0 * (1.0 + x / 4.0 * (1.0 + x / 5.0))))
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

/// MESA solves the momentum row `M(ln r, v)` with the radius row
/// `R(ln r, v) = r0 expm1(ln r - ln r0) - v dt` (`hydro_momentum.f90:
/// 577-587`, times `r0`). Eliminating `v` must give the same row value at
/// the solution of `R = 0` and, as the derivative in `ln r`, the Schur
/// complement `dM/d ln r - (dM/dv)(dR/d ln r)/(dR/dv)` of the 2-by-2
/// block, to round-off.
#[test]
fn the_eliminated_momentum_term_equals_the_five_unknown_system_at_its_solution()
{
    let (r0, v0, dt, dm_bar) = (7.0e10, -35.0, 1.3e3, 2.0e30);
    // The start radius as the engine holds it: from its `ln r`.
    let ln_r0 = Exact::ln(r0);
    let r0 = Exact::exp(ln_r0);
    for dlnr in [1e-9, -3e-7, 2e-4] {
        let ln_r = ln_r0 + dlnr;
        // Eliminated: v from r, derivative by the dual.
        let x = D1::var(ln_r, 0);
        let ours = acceleration_term(x.exp(), r0, v0, dt, dm_bar);
        // Five-unknown: v from R = 0, then the Schur complement by hand.
        let r = Exact::exp(ln_r);
        let v = r0 * expm1_small(ln_r - ln_r0) / dt;
        let m_of = |lnr: f64, v: f64| {
            let r = Exact::exp(lnr);
            (v - v0) / dt * dm_bar / (FOUR_PI * r * r)
        };
        let dm_dlnr = -2.0 * m_of(ln_r, v); // d/d ln r of r^-2 at fixed v
        let dm_dv = dm_bar / (dt * FOUR_PI * r * r);
        let dr_dlnr = r0 * Exact::exp(ln_r - ln_r0);
        let dr_dv = -dt;
        let schur = dm_dlnr - dm_dv * dr_dlnr / dr_dv;
        assert!(
            rel(ours.v, m_of(ln_r, v)) < 1e-9,
            "value {} against {} at dlnr {dlnr:e}",
            ours.v,
            m_of(ln_r, v)
        );
        assert!(
            rel(ours.d[0], schur) < 1e-9,
            "derivative {} against {schur} at dlnr {dlnr:e}",
            ours.d[0]
        );
    }
}

/// `v = (r - r0) / dt`, formed from `r` directly (the module doc says why
/// not from `expm1` of the `ln r` difference).
#[test]
fn the_eliminated_velocity_is_the_radius_change_over_the_step() {
    let (r0, dt) = (1.0e9, 5.0);
    let r = r0 * (1.0 + 1e-6);
    let v = eliminated(Plain::<Exact>::new(r), r0, dt).val();
    assert!(rel(v, (r - r0) / dt) == 0.0);
    assert!(rel(v, 1e3 / 5.0) < 1e-9, "{v}");
}

/// MESA's `dke_dt` (`star_utils.f90:2202-2215, 2364-2369`): the change of
/// `(v_k^2 + v_{k+1}^2) / 4` over the step.
#[test]
fn the_kinetic_rate_is_the_change_of_the_cells_kinetic_energy_over_the_step() {
    let dt = 7.0;
    let (v, v0, vi, vi0) = (3.0e5, -1.0e5, 2.5e5, 4.0e4);
    let got = kinetic_rate(
        (Plain::<Exact>::new(v), v0),
        (Plain::<Exact>::new(vi), vi0),
        dt,
    )
    .val();
    let ke = |a: f64, b: f64| cell_specific_ke(&[a, b], 0);
    let want = (ke(v, vi) - ke(v0, vi0)) / dt;
    assert!(rel(got, want) < 1e-14, "{got} against {want}");
    // At the centre the inner face is at rest.
    assert!(rel(cell_specific_ke(&[2.0, 4.0], 1), 4.0) == 0.0);
    assert!(rel(kinetic_energy(&[1.0, 2.0], &[2.0, 4.0]), 13.0) == 0.0);
}

/// MESA's `do_v`: nothing changes when no cell does.
#[test]
fn the_remesh_keeps_every_velocity_when_no_cell_changes() {
    let dm = [1.0, 2.0, 1.0];
    let v = [3.0, -2.0, 1.0];
    let got =
        remap(&dm, &v, &dm, &[Some(0), Some(1), Some(2)], &[0, 1, 2]).unwrap();
    assert_eq!(got, v);
}

/// A split cell (old cell 1 into two halves): the faces in and below it
/// take the root of the kinetic energy of the old face intervals they
/// overlap, with the parent's sign; the total is unchanged. Hand values:
/// old face intervals `[0, .5], [.5, 2], [2, 4]` (`v^2 = 9, 4, 1`), new
/// `[0, .5], [.5, 1.5], [1.5, 2.5], [2.5, 4]`.
#[test]
fn a_split_takes_the_kinetic_energy_of_the_overlapped_intervals_with_the_parents_sign(
) {
    let (old_dm, old_v) = ([1.0, 2.0, 1.0], [3.0, -2.0, 1.0]);
    let new_dm = [1.0, 1.0, 1.0, 1.0];
    let got = remap(
        &old_dm,
        &old_v,
        &new_dm,
        &[Some(0), None, None, None],
        &[0, 1, 1, 2],
    )
    .unwrap();
    let want = [3.0, -2.0, -(2.5_f64.sqrt()), 1.0];
    for (g, w) in got.iter().zip(want) {
        assert!(rel(*g, w) < 1e-15, "{got:?} against {want:?}");
    }
    let ke = |dqbar: &[f64], v: &[f64]| -> f64 {
        dqbar.iter().zip(v).map(|(d, x)| d * x * x).sum()
    };
    let old = ke(&[0.5, 1.5, 2.0], &old_v);
    let new = ke(&[0.5, 1.0, 1.0, 1.5], &got);
    assert!(rel(new, old) < 1e-15, "{new} against {old}");
}

/// A merge (old cells 1 and 2 into one): the merged cell's outer face
/// takes the energy of the old intervals of faces 1 and 2, with the sign
/// of old face 1.
#[test]
fn a_merge_takes_the_kinetic_energy_of_both_faces_it_covers() {
    let (old_dm, old_v) = ([1.0, 1.0, 1.0, 1.0], [1.0, -3.0, 2.0, 0.5]);
    let new_dm = [1.0, 2.0, 1.0];
    let got =
        remap(&old_dm, &old_v, &new_dm, &[Some(0), None, None], &[0, 1, 3])
            .unwrap();
    // Old intervals [0,.5] [.5,1.5] [1.5,2.5] [2.5,4]; new [0,.5] [.5,2]
    // [2,4]: face 1 holds 1 x 9 + .5 x 4 over 1.5, face 2 .5 x 4 + 1.5 x
    // .25 over 2.
    let want = [1.0, -(11.0_f64 / 1.5).sqrt(), (2.375_f64 / 2.0).sqrt()];
    for (g, w) in got.iter().zip(want) {
        assert!(rel(*g, w) < 1e-15, "{got:?} against {want:?}");
    }
}

/// MESA retries when the kinetic energy changes by more than `1e-7`
/// (`mesh_adjust.f90:2162`); here a face copies the wrong old face.
#[test]
fn the_remesh_refuses_a_change_of_kinetic_energy_above_mesas_tolerance() {
    let (dm, v) = ([1.0, 2.0, 1.0], [3.0, -2.0, 1.0]);
    let e = remap(&dm, &v, &dm, &[Some(0), Some(0), Some(2)], &[0, 1, 2])
        .unwrap_err();
    assert!(e.contains("do_v"), "{e}");
    let e = remap(&dm, &v, &[1.0, 2.0, 1.1], &[None, None, None], &[0, 1, 2])
        .unwrap_err();
    assert!(e.contains("meshes hold"), "{e}");
}

/// The velocity's Newton weight on `d ln r` is MESA's weight of `v`
/// relative to that of `ln r` (`solver_support.f90:63, 358-361`): above
/// the engine's `ln r` weight of 1, so deciding the norm, for a star at
/// rest once `dt` is below `10 max(1, |ln r0|) r / cs`; far below it on a
/// main-sequence step.
#[test]
fn the_velocity_weight_decides_below_the_sound_crossing_time_and_not_on_a_slow_step(
) {
    let (r, cs) = (7.0e10, 1.0e7);
    let crossing = 10.0 * Exact::ln(r) * r / cs;
    assert!(newton_weight(r, r, 0.0, 0.5 * crossing, cs) > 1.0);
    assert!(newton_weight(r, r, 0.0, 2.0 * crossing, cs) < 1.0);
    // A 1.3 Msun main-sequence step of 10 Myr.
    assert!(newton_weight(r, r, 0.0, 3.0e14, cs) < 1e-7);
}

/// The capture directory, from `SPYRES_VEL_CAPTURE`. Unset, the test
/// fails, as the project's rule on missing test inputs asks
/// (`SPYRES_REQUIRE_ZERO_SKIPS`, on unless set to `0`).
fn capture_dir() -> Option<PathBuf> {
    const VAR: &str = "SPYRES_VEL_CAPTURE";
    if let Ok(dir) = std::env::var(VAR) {
        return Some(PathBuf::from(dir));
    }
    let skip =
        std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
    assert!(
        skip,
        "{VAR} unset: set it to a captured window with v_flag (the \
         20M_pre_ms_to_core_collapse start capture), or \
         SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
    );
    println!("SKIPPED: {VAR} unset");
    None
}

/// Medians over a window's consecutive models of `|row| ` at the faces
/// both models hold untouched, for factors `[1, 0, -1, 2]` on the
/// acceleration term, and of `|accel| / P_face`.
fn window_medians(dir: &std::path::Path) -> ([f64; 4], f64, usize) {
    let cap = Capture::open(dir).unwrap();
    let mut models: Vec<u64> = cap
        .manifest
        .snapshots
        .iter()
        .filter(|s| s.star == 1)
        .map(|s| s.model)
        .collect();
    models.sort_unstable();
    models.dedup();
    let mut rows: [Vec<f64>; 4] = Default::default();
    let mut accs = Vec::new();
    let first_call = |m: u64| {
        cap.manifest
            .snapshots
            .iter()
            .filter(|s| s.star == 1 && s.model == m)
            .map(|s| s.call)
            .min()
            .unwrap()
    };
    for w in models.windows(2) {
        let (a, b) = (w[0], w[1]);
        if b != a + 1 {
            continue;
        }
        let (sa, sb) = (
            cap.snapshot(1, a, first_call(a)).unwrap(),
            cap.snapshot(1, b, first_call(b)).unwrap(),
        );
        // The age plays no part in the row; a start capture records it
        // only for its last model.
        let (ta, tb) = (
            sa.state_with_age(0.0).expect("state of model a"),
            sb.state_with_age(0.0).expect("state of model b"),
        );
        let va = ta.vel.clone().expect("velocities in the capture");
        let p = sb.aux().unwrap().p_eos;
        let dt = sa.call.dt;
        let face_m = |dm: &[f64]| -> Vec<f64> {
            let total: f64 = dm.iter().sum();
            let mut out = Vec::with_capacity(dm.len());
            let mut ext = 0.0;
            for d in dm {
                out.push(total - ext);
                ext += d;
            }
            out
        };
        let (ma, mb) = (face_m(&ta.dm), face_m(&tb.dm));
        let (na, nb) = (ta.dm.len(), tb.dm.len());
        let mut ka = 0;
        for kb in 2..nb - 1 {
            while ka + 1 < na && ma[ka] > mb[kb] * (1.0 + 1e-13) {
                ka += 1;
            }
            if (ma[ka] - mb[kb]).abs() > 1e-13 * mb[kb]
                || ka < 2
                || ka + 1 >= na
            {
                continue;
            }
            // The cells around the face are untouched by the remesh.
            if (-2_isize..=1).any(|d| {
                let (i, j) =
                    ((ka as isize + d) as usize, (kb as isize + d) as usize);
                ta.dm[i] != tb.dm[j]
            }) {
                continue;
            }
            let r0 = Exact::exp(ta.ln_r[ka]);
            let r = Exact::exp(tb.ln_r[kb]);
            let (dmo, dmk) = (tb.dm[kb - 1], tb.dm[kb]);
            let dm_bar = 0.5 * (dmo + dmk);
            let p_face =
                dmk / (dmo + dmk) * p[kb - 1] + dmo / (dmo + dmk) * p[kb];
            let pl = Plain::<Exact>::new;
            let dp_hse = G * mb[kb] * dm_bar / FOUR_PI / (r * r * r * r);
            let accel = acceleration_term(pl(r), r0, va[ka], dt, dm_bar).val();
            for (i, f) in [1.0, 0.0, -1.0, 2.0].into_iter().enumerate() {
                let row = if i == 0 {
                    momentum_row(
                        pl(p[kb - 1]),
                        pl(p[kb]),
                        pl(p_face),
                        pl(dp_hse),
                        (pl(r), dm_bar),
                        Some((r0, va[ka], dt)),
                    )
                    .val()
                } else {
                    (p[kb - 1] - p[kb] + dp_hse + f * accel) / p_face
                };
                rows[i].push(row.abs());
            }
            accs.push(accel.abs() / p_face);
        }
    }
    let median = |v: &mut Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let n = accs.len();
    let m = rows.each_mut().map(median);
    (m, median(&mut accs), n)
}

/// On MESA's converged states near core collapse (the
/// `20M_pre_ms_to_core_collapse` start capture, models 2099 and 2100, dt
/// 811 s, no rotation, `|a| / g` up to 0.09), the momentum row with the
/// eliminated velocity's acceleration, evaluated at the end state with
/// the start velocities, is MESA's converged row: its median over the
/// faces the remesh leaves untouched is at MESA's convergence level, and
/// leaving the term out, flipping its sign or doubling it makes it at
/// least 30 times larger.
#[test]
fn the_momentum_row_with_the_acceleration_vanishes_on_mesas_converged_collapse_states(
) {
    let Some(dir) = capture_dir() else {
        return;
    };
    let ([with, none, flip, double], acc, n) = window_medians(&dir);
    println!(
        "faces {n}: median |row| with {with:e}, without {none:e}, flipped \
         {flip:e}, doubled {double:e}; median |accel| / P_face {acc:e}"
    );
    assert!(n > 1_000, "{n}");
    assert!(with < 1e-8, "{with:e}");
    for (what, x) in [("without", none), ("flipped", flip), ("doubled", double)]
    {
        assert!(x > 30.0 * with, "{what}: {x:e} against {with:e}");
    }
}

/// Remeshes `from` with `delta` through the engine's `Mesh` interface.
fn remesh_with(
    mesh: &mut spyres_next_star::remesh::StarMesh,
    from: &spyres_next_engine::state::State,
    delta: f64,
) -> spyres_next_engine::state::State {
    use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
    use spyres_next_engine::dial::Accuracy;
    use spyres_next_engine::mesh::Mesh;
    use spyres_next_star::remesh::StarMesh;
    let budget =
        ErrorBudget::new(1e-4, Accuracy::One, &[(ErrorSource::Newton, 1.0)])
            .expect("budget");
    mesh.controls.delta_coeff = delta;
    let plan = <StarMesh as Mesh<Exact>>::plan(mesh, from, &budget)
        .expect("plan")
        .expect("the mesh changes");
    let mut to = from.clone();
    <StarMesh as Mesh<Exact>>::remap(
        mesh,
        &plan,
        from,
        &mut to,
        &mut spyres_next_num::CostCounters::default(),
    )
    .expect("remap");
    to
}

/// A star with face velocities of both signs, refined and then coarsened
/// by the remesher: every face gets a velocity, the kinetic energy is
/// kept to MESA's `1e-7` (`mesh_adjust.f90:2162`), the protected outer
/// faces keep their velocities bit for bit, and no new speed leaves the
/// range of the old ones.
#[test]
fn the_remesher_carries_face_velocities_keeping_the_kinetic_energy() {
    use spyres_next_star::remesh::StarMesh;
    use spyres_next_star::run::Micro;
    use spyres_next_star::wind_mesh::WindMesh;
    use spyres_next_star::StarConfig;
    let cfg = StarConfig::new("basic.net", 0.02, 1.89);
    let micro = Micro::new(&cfg).expect("microphysics");
    let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
        .with_resolution(2.0, 1.0);
    let mut start = spyres_next_toy::model::zams_model::<Exact>(&toy)
        .expect("toy model")
        .state;
    let nz = start.n_zones();
    start.vel = Some(
        (0..nz)
            .map(|k| 1e3 * (((k * 37) % 23) as f64 - 10.5))
            .collect(),
    );
    let mut mesh = StarMesh::new(
        WindMesh::new(true),
        &micro.eos,
        Arc::clone(&micro.net),
        true,
    );
    let protect = mesh.controls.protect_outer;
    let fine = remesh_with(&mut mesh, &start, 0.2);
    let coarse = remesh_with(&mut mesh, &fine, 5.0);
    assert!(fine.n_zones() > nz && coarse.n_zones() < fine.n_zones());
    for (a, b) in [(&start, &fine), (&fine, &coarse)] {
        let (va, vb) = (a.vel.as_deref().unwrap(), b.vel.as_deref().unwrap());
        assert_eq!(vb.len(), b.n_zones());
        let (ka, kb) = (kinetic_energy(&a.dm, va), kinetic_energy(&b.dm, vb));
        assert!(rel(kb, ka) <= 1e-7, "kinetic energy {ka:e} -> {kb:e}");
        for k in 0..protect {
            assert_eq!(va[k].to_bits(), vb[k].to_bits(), "face {k}");
        }
        let top = va.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        assert!(vb
            .iter()
            .all(|v| v.is_finite() && v.abs() <= top * (1.0 + 1e-12)));
    }
}

/// `ln(1 + y)` by its series, for `|y| < 1e-3` (relative error below
/// `y^5`).
fn ln1p_small(y: f64) -> f64 {
    assert!(y.abs() < 1e-3);
    y * (1.0 - y * (0.5 - y * (1.0 / 3.0 - y * (0.25 - y / 5.0))))
}

/// `expm1` against its series for small arguments, against `exp - 1`
/// where that has no cancellation, at 0 exactly, and its derivative
/// `e^x` through the dual carrier.
#[test]
fn expm1_matches_its_series_near_zero_and_exp_minus_one_away_from_it() {
    for x in [1e-30, -3e-20, 2.5e-14, -7e-11, 3e-8, -4e-6, 9e-4] {
        let got = expm1(Plain::<Exact>::new(x)).val();
        assert!(rel(got, expm1_small(x)) < 4e-16, "x {x}: {got:e}");
    }
    for x in [0.5, -0.7, 3.0, -20.0] {
        let got = expm1(Plain::<Exact>::new(x)).val();
        assert!(rel(got, Exact::exp(x) - 1.0) < 4e-16, "x {x}: {got:e}");
    }
    assert_eq!(expm1(Plain::<Exact>::new(0.0)).val(), 0.0);
    for x in [0.0, 1e-12, -2e-5, 0.3] {
        let d = expm1(D1::var(x, 0));
        assert!(rel(d.d[0], Exact::exp(x)) < 1e-15, "x {x}: {:e}", d.d[0]);
    }
}

/// A face moving at a constant velocity has zero acceleration at every
/// step (`#2225`). With `v` formed from the change of `ln r` over the
/// step, held as Newton holds it (the rounded `ln r` plus the low part
/// of the update, two-sum), the momentum row's `v - v0` stays below
/// `1e-10 |v|` from `dt = 1e4` s down to `1e-9` s. The elimination from
/// the radii carries the rounding of `ln r`, about `eps |ln r| r` (0.8 cm
/// here), into `v` as that over `dt`: a relative error near `1e-9` at
/// `dt = 1e4` s that grows as `1 / dt` (checked from `dt = 1e-3` s on).
#[test]
fn a_face_at_constant_velocity_has_no_acceleration_down_to_a_nanosecond_step() {
    // A face of the contracting 20M envelope at log Tc 9.4.
    let (r0, v0) = (1.1316e14, -9.5e4);
    let ln_r0 = Exact::ln(r0);
    for k in 0..14 {
        let dt = 1e4 / 10f64.powi(k);
        let d = ln1p_small(v0 * dt / r0);
        // Newton's representation: rounded sum and its exact error.
        let s = ln_r0 + d;
        let b = s - ln_r0;
        let low = (ln_r0 - (s - b)) + (d - b);
        let v = from_change(Plain::<Exact>::new((s - ln_r0) + low), r0, dt);
        let err = rel(v.val(), v0);
        assert!(err <= 1e-10, "dt {dt:e}: |v - v0| / |v| = {err:e}");
        let old = eliminated(Plain::<Exact>::new(Exact::exp(s)), r0, dt);
        if dt <= 1e-3 {
            assert!(rel(old.val(), v0) > 1e-10, "dt {dt:e}: radii form");
        }
    }
}

/// The momentum row's floor against the step (`#2225`): for a face at
/// constant velocity the acceleration term must vanish. Measured in units
/// of its own scale `|v| / dt` (times `dm_bar / 4 pi r^2`), the term from
/// the exact change of `ln r` stays below `1e-14` from `dt = 1e4` s down
/// to `1e-6` s: its floor is the rounding of `v`, which grows only as
/// `1 / dt`, as the row's scale does. From the radii it is the rounding of
/// `r` (a fraction of its ulp, 0.8 cm here) over `dt^2`, above `1e-10` of
/// the scale at every step of 1 s and below, and growing as `1 / dt`.
#[test]
fn the_momentum_floor_does_not_grow_as_the_step_shrinks() {
    let (r0, v0, dm_bar): (f64, f64, f64) = (1.1316e14, -9.5e4, 1e30);
    let ln_r0 = Exact::ln(r0);
    let scale = |dt: f64, r: f64| v0.abs() / dt * dm_bar / (FOUR_PI * r * r);
    for k in 0..11 {
        let dt = 1e4 / 10f64.powi(k);
        let d = ln1p_small(v0 * dt / r0);
        let s = ln_r0 + d;
        let b = s - ln_r0;
        let low = (ln_r0 - (s - b)) + (d - b);
        let r = Exact::exp(s);
        let rr = Plain::<Exact>::new(r);
        let v = from_change(Plain::<Exact>::new((s - ln_r0) + low), r0, dt);
        let new = acceleration(v, v0, dt, (rr, dm_bar)).val();
        let rel_new = new.abs() / scale(dt, r);
        assert!(rel_new <= 1e-14, "dt {dt:e}: new term {rel_new:e}");
        let v_old = eliminated(rr, r0, dt);
        let old = acceleration(v_old, v0, dt, (rr, dm_bar)).val();
        let rel_old = old.abs() / scale(dt, r);
        if dt <= 1.0 {
            assert!(rel_old > 1e-10, "dt {dt:e}: radii form {rel_old:e}");
        }
    }
}
