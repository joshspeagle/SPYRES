// SPDX-License-Identifier: GPL-3.0-or-later
//! Face velocities (MESA's `v_flag`, `#2225`), eliminated through the
//! radius equation.
//!
//! **Elimination.** MESA solves for `v` at each face, with the radius
//! equation `expm1(ln r - ln r0) = v dt / r0`
//! (`star/private/hydro_momentum.f90:577-587`; without velocity time
//! centring, which the intake refuses, `evolve.f90:386-389`). Here `v` is
//! not an unknown: `v = (r - r0) / dt` from the face's end radius `r` and
//! its start radius `r0` at the same mass coordinate, so the block stays
//! four by four. `r - r0` is formed from `r = exp(ln r)` directly: the
//! Newton iterate holds `ln r` absolutely, so `r0 expm1(ln r - ln r0)`
//! would carry the rounding of `ln r` (about `|ln r| eps`) into the
//! difference, where `r - r0` carries `eps r`.
//!
//! **Where `v` enters.** The momentum row gains the acceleration
//! `a = (v - v0) / dt` (`hydro_momentum.f90:401-419, 440`) times
//! `dm_bar / (4 pi r^2)`; the surface row does not, since MESA's default
//! outer boundary (`set_Psurf_BC`, `hydro_eqns.f90:757-797`) takes no
//! acceleration. The `dedt` energy row gains the rate of the cell's
//! specific kinetic energy `(v_k^2 + v_{k+1}^2) / 4`, with `v = 0` at the
//! centre (`star_utils.f90:2184-2221`, `get_dke_dt_dpe_dt` at
//! `:2342-2370`), formed as `(v - v0)(v + v0)` per face. The face work
//! needs no change: MESA's `A v` (`hydro_energy.f90:804-806`) with `v`
//! eliminated is `A (r - r0) / dt`, the work the total-energy form
//! already has.
//!
//! **Newton norm.** MESA counts the correction of `v` in its norm with
//! weight `1 / (0.1 cs_start + |v|)` (`star/private/solver_support.f90:
//! 358-361`, `include_v_in_correction_limits`, default on), applied to
//! the solver's scaled correction `dv / max(1, |v_start|)`, as for `ln r`
//! `d ln r / max(1, |ln r_start|)` with weight 1 (`solver_support.f90:63`,
//! `x_scale`; `star_solver.f90:966`, `dx = x_scale soln`). With `v`
//! eliminated, `dv = (r / dt) d ln r`; the engine's `ln r` weight (1)
//! stands for MESA's `1 / max(1, |ln r_start|)`, so the velocity's weight
//! on `d ln r` is MESA's ratio of the two, and the face's `ln r` weight is
//! raised to it where it is larger ([`newton_weight`]).
//!
//! **Remesh.** [`remap`] is MESA's `do_v` (`mesh_adjust.f90:2116-2360`):
//! a face whose cell and the cell above are unchanged keeps its velocity;
//! every other face takes the root of the kinetic energy of the old
//! face-centred mass intervals it overlaps, with the sign of the old
//! velocity at the outer face of the cell it comes from, and the total
//! kinetic energy must agree to `1e-7`.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy, Real};

use crate::consts::FOUR_PI;

/// Applies a part's request for face velocities (`change_v_flag` or
/// `change_initial_v_flag` with `new_v_flag`) to the start state, as
/// MESA's `set_v_flag` does (`star/private/set_flags.f90`): a state that
/// already agrees keeps its velocities, a state without them gets `v = 0`
/// (cm/s) at every face, and a state asked to have none loses them.
/// `None` asks for no change.
pub fn apply_v_flag(want: Option<bool>, start: &mut State) {
    match want {
        Some(true) if start.vel.is_none() => {
            start.vel = Some(vec![0.0; start.ln_r.len()]);
        }
        Some(false) => start.vel = None,
        _ => {}
    }
}

/// MESA's tolerance on the relative change of the total kinetic energy in
/// a remesh (`mesh_adjust.f90:2162`).
pub const REMAP_KE_TOLERANCE: f64 = 1e-7;

/// The fraction of the start sound speed in MESA's velocity correction
/// weight (`solver_support.f90:333`, `frac`).
pub const WEIGHT_CS_FRACTION: f64 = 0.1;

/// End-of-step face velocity (cm s^-1) from the face's end radius `r`
/// (cm), its start radius `r0` at the same mass coordinate (cm) and the
/// step `dt` (s): `(r - r0) / dt`.
#[inline]
pub fn eliminated<R: Real>(r: R, r0: f64, dt: f64) -> R {
    (r - R::cst(r0)) / R::cst(dt)
}

/// The momentum row's acceleration term at a face (dyn cm^-2): `a dm_bar /
/// (4 pi r^2)`, `a = (v - v0) / dt`, with `v` [`eliminated`] from `r` and
/// `r0`, the start velocity `v0` (cm s^-1) and the face's mass `dm_bar =
/// (dm_{k-1} + dm_k) / 2` (g). Added to the hydrostatic row's
/// `P_{k-1} - P_k + G m dm_bar / (4 pi r^4)`; MESA's row is its negative,
/// `(other + grav) dm/A - dP` with `other = -a`
/// (`hydro_momentum.f90:125-145, 440`).
#[inline]
pub fn acceleration_term<R: Real>(
    r: R,
    r0: f64,
    v0: f64,
    dt: f64,
    dm_bar: f64,
) -> R {
    acceleration(eliminated(r, r0, dt), v0, dt, (r, dm_bar))
}

/// [`acceleration_term`] from the face's end velocity `v` (cm s^-1): `(v -
/// v0) / dt dm_bar / (4 pi r^2)` at radius `r` (cm).
#[inline]
pub fn acceleration<R: Real>(
    v: R,
    v0: f64,
    dt: f64,
    (r, dm_bar): (R, f64),
) -> R {
    let c = R::cst;
    let a = (v - c(v0)) / c(dt);
    a * c(dm_bar / FOUR_PI) / (r * r)
}

/// End-of-step face velocity (cm s^-1) from the change `dln` of the face's
/// `ln r` over the step, its start radius `r0` (cm) and the step `dt` (s):
/// `r0 expm1(dln) / dt`, MESA's radius equation
/// (`hydro_momentum.f90:577-587`). Inside a Newton solve `dln` is known
/// beyond the rounding of `ln r` (the iterate's low parts), so `v` has no
/// floor of `eps r / dt` and a shorter step does not make the
/// acceleration noisier (`#2225`).
#[inline]
pub fn from_change<R: Real>(dln: R, r0: f64, dt: f64) -> R {
    R::cst(r0) * expm1(dln) / R::cst(dt)
}

/// `e^x - 1` without the cancellation of `exp(x) - 1` near 0, in Kahan's
/// form `(u - 1) x / ln u` with `u = e^x`, and `x` itself where `u = 1`
/// exactly (Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd
/// ed., 2002, section 1.14.1), with the policy's `exp` and `ln`.
#[inline]
pub fn expm1<R: Real>(x: R) -> R {
    let c = R::cst;
    let u = x.exp();
    let w = u - c(1.0);
    let one = (w * w).lt(c(f64::MIN_POSITIVE));
    let ln_u = R::select(one, c(1.0), u.ln());
    R::select(one, x, w * x / ln_u)
}

/// Rate of a cell's specific kinetic energy (erg g^-1 s^-1) from the end
/// and start velocities of its outer face, `(v, v0)`, and of its inner
/// face, `(w, w0)` (zero at the centre), over `dt` (s):
/// `[(v - v0)(v + v0) + (w - w0)(w + w0)] / (4 dt)`, MESA's
/// `dke_dt` (`star_utils.f90:2202-2215, 2364-2369`) without the
/// difference of squares.
#[inline]
pub fn kinetic_rate<R: Real>(
    (v, v0): (R, f64),
    (w, w0): (R, f64),
    dt: f64,
) -> R {
    let c = R::cst;
    ((v - c(v0)) * (v + c(v0)) + (w - c(w0)) * (w + c(w0))) / c(4.0 * dt)
}

/// Specific kinetic energy of cell `k` (erg g^-1) from the face
/// velocities `vel` (surface first, cm s^-1): `(v_k^2 + v_{k+1}^2) / 4`,
/// zero below the inner face (MESA's `v_center`, set to 0 with the flag,
/// `set_flags.f90:68`).
#[must_use]
pub fn cell_specific_ke(vel: &[f64], k: usize) -> f64 {
    let v_in = vel.get(k + 1).copied().unwrap_or(0.0);
    0.25 * (vel[k] * vel[k] + v_in * v_in)
}

/// Total kinetic energy (erg) of cells `dm` (g) with face velocities
/// `vel`: `sum dm_k (v_k^2 + v_{k+1}^2) / 4`.
#[must_use]
pub fn kinetic_energy(dm: &[f64], vel: &[f64]) -> f64 {
    dm.iter()
        .enumerate()
        .map(|(k, m)| m * cell_specific_ke(vel, k))
        .sum()
}

/// The Newton weight of a face's `ln r` correction that counts the
/// eliminated velocity's correction as MESA counts `v`'s, relative to the
/// engine's `ln r` weight of 1: `(r / dt) max(1, |ln r0|) / (max(1, |v0|)
/// (0.1 cs0 + |v|))`, with the face's end radius `r` (cm), start radius
/// `r0` (cm), start velocity `v0` (cm s^-1), the step `dt` (s) and the
/// start sound speed `cs0` of the cell below the face (cm s^-1), MESA's
/// `csound_start(k)` (module doc, **Newton norm**).
#[must_use]
pub fn newton_weight(r: f64, r0: f64, v0: f64, dt: f64, cs0: f64) -> f64 {
    let v = (r - r0) / dt;
    let scale_r = Exact::ln(r0).abs().max(1.0);
    let scale_v = v0.abs().max(1.0);
    (r / dt) * scale_r / (scale_v * (WEIGHT_CS_FRACTION * cs0 + v.abs()))
}

/// Face velocities on a remeshed mesh, MESA's `do_v`
/// (`mesh_adjust.f90:2116-2360`). `old_dm` and `old_v` are the old cell
/// masses (g) and face velocities, `new_dm` the new cell masses (same
/// total), `copy[k]` the old face whose velocity new face `k` keeps
/// (`Some` when its cell and the cell above are unchanged: MESA's
/// `unchanged_type` test at `:2207-2216`), and `comes_from[k]` the old
/// cell new cell `k` comes from (a kept or merged cell's first old cell, a
/// split cell's parent).
///
/// Each other face takes `sqrt(KE / dqbar)` with `KE` the kinetic energy
/// `v^2 dqbar` of the old face intervals it overlaps, per unit mass: the
/// face interval of face `k` runs from the middle of cell `k - 1` to the
/// middle of cell `k` (from the surface for face 0, to the centre for
/// the last face), MESA's `dqbar` and `xout` (`:139-167`). Its sign is
/// that of the old velocity at the outer face of `comes_from[k]`
/// (`:2359`).
///
/// # Errors
///
/// When the lengths disagree, the totals of `old_dm` and `new_dm` differ
/// by more than `1e-12` of the mass, a copied face has no old face, or
/// the total kinetic energy changes by more than [`REMAP_KE_TOLERANCE`]
/// of the new total: MESA retries the step there (`failed in
/// mesh_adjust do_v`, `:2162`); this engine stops, as its remesh is not
/// retried.
pub fn remap(
    old_dm: &[f64],
    old_v: &[f64],
    new_dm: &[f64],
    copy: &[Option<usize>],
    comes_from: &[usize],
) -> Result<Vec<f64>, String> {
    let (no, nn) = (old_dm.len(), new_dm.len());
    if old_v.len() != no
        || copy.len() != nn
        || comes_from.len() != nn
        || no == 0
        || nn == 0
    {
        return Err("velocity remap: lengths disagree".into());
    }
    let (m_old, m_new): (f64, f64) = (old_dm.iter().sum(), new_dm.iter().sum());
    if (m_old - m_new).abs() > 1e-12 * m_old {
        return Err(format!(
            "velocity remap: the meshes hold {m_old:e} g and {m_new:e} g"
        ));
    }
    let (dqbar_old, out_old) = face_intervals(old_dm);
    let (dqbar_new, out_new) = face_intervals(new_dm);
    let mut v = vec![0.0; nn];
    // First old interval that can overlap the next new one.
    let mut lo = 0;
    for k in 0..nn {
        if let Some(o) = copy[k] {
            v[k] = *old_v.get(o).ok_or_else(|| {
                format!("velocity remap: copied face {k} has no old face {o}")
            })?;
            continue;
        }
        let (a, b) = (out_new[k], out_new[k] + dqbar_new[k]);
        while lo + 1 < no && out_old[lo] + dqbar_old[lo] <= a {
            lo += 1;
        }
        let mut ke = 0.0;
        let mut kk = lo;
        while kk < no && out_old[kk] < b {
            let top = out_old[kk].max(a);
            let bot = (out_old[kk] + dqbar_old[kk]).min(b);
            if bot > top {
                ke += (bot - top) * old_v[kk] * old_v[kk];
            }
            kk += 1;
        }
        let from = comes_from[k];
        if from >= no {
            return Err(format!(
                "velocity remap: new cell {k} comes from old cell {from} of {no}"
            ));
        }
        let speed = (ke / dqbar_new[k]).sqrt();
        v[k] = if old_v[from] < 0.0 { -speed } else { speed };
    }
    let total = |dqbar: &[f64], v: &[f64]| -> f64 {
        dqbar.iter().zip(v).map(|(d, x)| d * x * x).sum()
    };
    let (ke_old, ke_new) = (total(&dqbar_old, old_v), total(&dqbar_new, &v));
    if (ke_old - ke_new).abs() > REMAP_KE_TOLERANCE * ke_new {
        return Err(format!(
            "velocity remap failed in do_v: kinetic energy {ke_old:e} erg \
             before and {ke_new:e} erg after, beyond {REMAP_KE_TOLERANCE:e} \
             (mesh_adjust.f90:2162; MESA retries the step there, this \
             engine stops)"
        ));
    }
    Ok(v)
}

/// MESA's face intervals of cells `dm` (`mesh_adjust.f90:139-167`): the
/// mass of each face's interval, `(dm_{k-1} + dm_k) / 2` (`dm_0 / 2` at the
/// surface, `dm_{n-2} / 2 + dm_{n-1}` at the last face), and the exterior
/// mass of its outer end (g).
fn face_intervals(dm: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = dm.len();
    let mut dqbar: Vec<f64> = (0..n)
        .map(|k| {
            if k == 0 {
                0.5 * dm[0]
            } else {
                0.5 * (dm[k - 1] + dm[k])
            }
        })
        .collect();
    if n > 1 {
        dqbar[n - 1] = 0.5 * dm[n - 2] + dm[n - 1];
    } else {
        dqbar[0] = dm[0];
    }
    let mut out = vec![0.0; n];
    for k in 1..n {
        out[k] = out[k - 1] + dqbar[k - 1];
    }
    (dqbar, out)
}

#[cfg(test)]
mod tests {
    use super::apply_v_flag;
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};

    fn state(vel: Option<Vec<f64>>) -> State {
        State {
            dm: vec![1.0; 3],
            ln_rho: vec![0.0; 3],
            ln_t: vec![0.0; 3],
            ln_r: vec![0.0; 3],
            lum: vec![0.0; 3],
            vel,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 3),
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        }
    }

    #[test]
    fn a_v_flag_request_starts_at_rest_keeps_existing_velocities_or_drops_them()
    {
        let v = Some(vec![1.0, -2.0, 3.0]);
        for (want, before, after) in [
            (Some(true), None, Some(vec![0.0; 3])),
            (Some(true), v.clone(), v.clone()),
            (Some(false), v.clone(), None),
            (Some(false), None, None),
            (None, v.clone(), v.clone()),
            (None, None, None),
        ] {
            let mut s = state(before);
            apply_v_flag(want, &mut s);
            assert_eq!(s.vel, after, "{want:?}");
        }
    }
}
