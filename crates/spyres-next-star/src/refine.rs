// SPDX-License-Identifier: GPL-3.0-or-later
//! Crude uniform mesh refinement of a state, for resolution tests.
//!
//! Splits every cell into `n` cells of equal mass. Face quantities (`r`,
//! `L`) are interpolated linearly in mass (`r^3`, which is linear in mass
//! at constant density, and `L`) between the cell's two faces; `ln rho` and
//! `ln T` linearly in mass between neighbouring cell centres (held at the
//! end values beyond the outermost and innermost centres); the composition
//! is copied (so every species' mass is conserved exactly and steps stay
//! sharp). The result is close to, but not exactly in, hydrostatic and
//! thermal balance on the new mesh; the first structure solve absorbs the
//! difference, and its start-of-step energy carries an interpolation
//! error into the first step's `eps_grav`.

use spyres_next_engine::state::{SpeciesMajor, State};

use spyres_next_num::{Exact, MathPolicy};

use crate::physics::face_masses;
use crate::StarError;

/// `state` with every cell split into `n` cells of equal mass.
///
/// # Errors
/// `n == 0`, or a state with velocities, rotation or extra fields.
pub fn refine(state: &State, n: usize) -> Result<State, StarError> {
    refine_cells(state, &vec![n; state.n_zones()])
}

/// `state` with the cells whose mass range overlaps `[m_lo, m_hi]` (g,
/// mass coordinate from the centre) split into cells of at most `dm_max`
/// (g); other cells unchanged. A static band for resolution probes, with
/// no grading at its ends.
///
/// # Errors
/// `dm_max <= 0`, or a state [`refine`] rejects.
pub fn refine_band(
    state: &State,
    m_lo: f64,
    m_hi: f64,
    dm_max: f64,
) -> Result<State, StarError> {
    if dm_max.is_nan() || dm_max <= 0.0 {
        return Err(StarError::Model("refine_band: dm_max > 0".into()));
    }
    let mf = face_masses(&state.dm);
    let n: Vec<usize> = (0..state.n_zones())
        .map(|k| {
            let (top, bot) = (mf[k], mf[k] - state.dm[k]);
            if top > m_lo && bot < m_hi {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let n = (state.dm[k] / dm_max).ceil() as usize;
                n.max(1)
            } else {
                1
            }
        })
        .collect();
    refine_cells(state, &n)
}

/// `state` with cell `k` split into `n[k]` cells of equal mass.
///
/// # Errors
/// A zero count, a count vector of the wrong length, or a state with
/// velocities, rotation or extra fields.
pub fn refine_cells(
    state: &State,
    counts: &[usize],
) -> Result<State, StarError> {
    if counts.len() != state.n_zones()
        || counts.contains(&0)
        || state.vel.is_some()
        || state.j_rot.is_some()
        || !state.fields.is_empty()
    {
        return Err(StarError::Model(
            "refine: n >= 1 and a plain state required".into(),
        ));
    }
    let nz = state.n_zones();
    let mf = face_masses(&state.dm);
    let mc: Vec<f64> = (0..nz).map(|k| mf[k] - 0.5 * state.dm[k]).collect();
    // Cell-centre interpolation in mass (mc decreases with k).
    let centre = |v: &[f64], m: f64| -> f64 {
        if m >= mc[0] {
            return v[0];
        }
        if m <= mc[nz - 1] {
            return v[nz - 1];
        }
        let k = mc.partition_point(|&x| x > m); // mc[k] <= m < mc[k-1]
        let f = (m - mc[k]) / (mc[k - 1] - mc[k]);
        v[k] + f * (v[k - 1] - v[k])
    };
    let nn: usize = counts.iter().sum();
    let mut out = State {
        dm: Vec::with_capacity(nn),
        ln_rho: Vec::with_capacity(nn),
        ln_t: Vec::with_capacity(nn),
        ln_r: Vec::with_capacity(nn),
        lum: Vec::with_capacity(nn),
        vel: None,
        j_rot: None,
        x: SpeciesMajor::zeros(state.x.n_species(), nn),
        age: state.age,
        dt: state.dt,
        model_number: state.model_number,
        inner: state.inner,
        fields: Vec::new(),
    };
    for k in 0..nz {
        let n = counts[k];
        let (r_out, l_out) = (Exact::exp(state.ln_r[k]), state.lum[k]);
        let (r_in, l_in) = if k + 1 < nz {
            (Exact::exp(state.ln_r[k + 1]), state.lum[k + 1])
        } else {
            (state.inner.r, state.inner.l)
        };
        #[allow(clippy::cast_precision_loss)]
        let sub = state.dm[k] / n as f64;
        for j in 0..n {
            #[allow(clippy::cast_precision_loss)]
            let f = j as f64 / n as f64; // 0 at the outer face, 1 at the inner
            let cube = |r: f64| r * r * r;
            let r3 = cube(r_out) + f * (cube(r_in) - cube(r_out));
            out.dm.push(sub);
            out.ln_r.push(Exact::ln(r3) / 3.0);
            out.lum.push(l_out + f * (l_in - l_out));
            #[allow(clippy::cast_precision_loss)]
            let m = mf[k] - (j as f64 + 0.5) * sub;
            out.ln_rho.push(centre(&state.ln_rho, m));
            out.ln_t.push(centre(&state.ln_t, m));
            for s in 0..state.x.n_species() {
                out.x.set(s, out.dm.len() - 1, state.x.get(s, k));
            }
        }
    }
    Ok(out)
}
