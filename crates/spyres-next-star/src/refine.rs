// SPDX-License-Identifier: GPL-3.0-or-later
//! Crude uniform mesh refinement of a state, for resolution tests.
//!
//! Splits every cell into `n` cells of equal mass. Face quantities (`r`,
//! `L`) are interpolated linearly in mass (`r^3`, which is linear in mass
//! at constant density, and `L`) between the cell's two faces; `ln rho` and
//! `ln T` linearly in mass between neighbouring cell centres (held at the
//! end values beyond the outermost and innermost centres); the composition
//! is copied (so every species' mass is conserved exactly and steps stay
//! sharp), and `j_rot` is averaged over the new point intervals as MESA's
//! remesh does ([`crate::rotation_mass::adjust_omega`]). The result is close to, but not exactly in, hydrostatic and
//! thermal balance on the new mesh; the first structure solve absorbs the
//! difference, and its start-of-step energy carries an interpolation
//! error into the first step's `eps_grav`.

use spyres_next_engine::state::{RemapPolicy, SpeciesMajor, State, ZoneField};

use spyres_next_num::{Exact, MathPolicy};

use crate::physics::face_masses;
use crate::StarError;

/// `state` with every cell split into `n` cells of equal mass.
///
/// # Errors
/// `n == 0`, or a state with velocities or fields other than
/// face points (moved as the remesher moves them,
/// [`crate::conv_speed::remap_faces`]).
pub fn refine(state: &State, n: usize) -> Result<State, StarError> {
    if n == 0
        || state.vel.is_some()
        || state
            .fields
            .iter()
            .any(|f| f.policy != RemapPolicy::FacePoint)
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
    let nn = nz * n;
    let mut out = State {
        dm: Vec::with_capacity(nn),
        ln_rho: Vec::with_capacity(nn),
        ln_t: Vec::with_capacity(nn),
        ln_r: Vec::with_capacity(nn),
        lum: Vec::with_capacity(nn),
        vel: None,
        u: None,
        j_rot: None,
        x: SpeciesMajor::zeros(state.x.n_species(), nn),
        age: state.age,
        dt: state.dt,
        model_number: state.model_number,
        inner: state.inner,
        fields: Vec::new(),
    };
    for k in 0..nz {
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
                out.x.set(s, k * n + j, state.x.get(s, k));
            }
        }
    }
    if let Some(j) = &state.j_rot {
        let parents: Vec<usize> = (0..nn).map(|i| i / n).collect();
        let totals = (state.dm.iter().sum(), out.dm.iter().sum());
        out.j_rot = Some(
            crate::rotation_mass::adjust_omega(
                &state.dm, &out.dm, totals, &parents, j,
            )
            .map_err(StarError::Model)?,
        );
    }
    let same: Vec<Option<usize>> =
        (0..nn).map(|i| (i % n == 0).then_some(i / n)).collect();
    for f in &state.fields {
        let values = crate::conv_speed::remap_faces(
            &state.dm, &f.values, &out.dm, &same,
        )
        .map_err(StarError::Model)?;
        out.fields.push(ZoneField {
            name: f.name,
            owner: f.owner,
            policy: f.policy,
            values,
        });
    }
    Ok(out)
}
