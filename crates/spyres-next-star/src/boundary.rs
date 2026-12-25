// SPDX-License-Identifier: GPL-3.0-or-later
//! Lab probe (`#2222`): a self-consistent convective-core boundary.
//!
//! Not MESA's default rule; a physics choice left to the project lead.
//! Starting from the centre-connected convective core (faces with
//! `D > 0` from the centre outwards), the cell above the core's top face
//! joins the core if, after mixing its composition with the core's
//! (mass-weighted), `grad_rad > grad_ad` still holds at its new top face
//! and at every face added so far, all evaluated with the mixed
//! composition. The search stops at the first failure. Faces that join get
//! the mixing-length `D` at the mixed composition. This is close to MESA's
//! predictive mixing (`star/private/predictive_mix.f90`) with
//! `predictive_superad_thresh = 0`; like it, it sets only `D`.

use spyres_next_engine::state::{SpeciesMajor, State};
use spyres_next_num::{MathPolicy, Plain, Real};

use crate::mlt::{Convection, FaceOut};
use crate::physics::{face_convection, face_masses, CellData};
use crate::run::Micro;
use crate::StarError;

/// Most cells the core may gain in one call.
const MAX_ADDED: usize = 400;

/// Extends the convective core of `state` by the self-consistent rule,
/// writing the new faces' convection into `prof` (as from
/// [`crate::mixing::face_profile`]). Returns the number of cells added.
///
/// With `check_top_face` the trial cell's own top face must also be
/// convective at the mixed composition (variant b). Without it only the
/// faces inside the extended core are tested, both sides at the mixed
/// composition: the boundary face judged from the convective side
/// (variant b'), the trial cell's top face stays as it is.
///
/// # Errors
/// When the microphysics fails on a trial composition.
pub fn extend_core<P: MathPolicy>(
    state: &State,
    micro: &Micro,
    conv: Convection,
    check_top_face: bool,
    prof: &mut [(f64, FaceOut<Plain<P>>)],
) -> Result<usize, StarError> {
    let nz = state.n_zones();
    if nz < 3 || prof[nz - 1].1.d_mix.val() <= 0.0 {
        return Ok(0);
    }
    // Top face of the core: the first radiative face going outwards.
    let mut kt = nz - 1;
    while kt >= 1 && prof[kt].1.d_mix.val() > 0.0 {
        kt -= 1;
    }
    if kt < 2 {
        return Ok(0);
    }
    let ns = state.x.n_species();
    let mf = face_masses(&state.dm);
    let mut xm = vec![0.0; ns];
    let mut mass = 0.0;
    for k in kt..nz {
        for (s, v) in xm.iter_mut().enumerate() {
            *v += state.dm[k] * state.x.get(s, k);
        }
        mass += state.dm[k];
    }
    let mut added = 0;
    let mut c = kt - 1; // trial cell
    while c >= 1 && added < MAX_ADDED {
        for (s, v) in xm.iter_mut().enumerate() {
            *v += state.dm[c] * state.x.get(s, c);
        }
        mass += state.dm[c];
        // Cells c-1 (unchanged) ..= kt (mixed).
        let lo = c - 1;
        let n = kt - lo + 1;
        let mut x = SpeciesMajor::zeros(ns, n);
        for j in 0..n {
            for (s, xs) in xm.iter().enumerate() {
                let v = if j == 0 {
                    state.x.get(s, lo)
                } else {
                    xs / mass
                };
                x.set(s, j, v);
            }
        }
        let mini = State {
            dm: state.dm[lo..=kt].to_vec(),
            ln_rho: state.ln_rho[lo..=kt].to_vec(),
            ln_t: state.ln_t[lo..=kt].to_vec(),
            ln_r: state.ln_r[lo..=kt].to_vec(),
            lum: state.lum[lo..=kt].to_vec(),
            vel: None,
            j_rot: None,
            x,
            age: state.age,
            dt: state.dt,
            model_number: state.model_number,
            inner: state.inner,
            fields: Vec::new(),
        };
        let (d, _) = micro.evaluate(&mini)?;
        let cells = CellData {
            trial: &mini,
            derived: &d,
            net: None,
        };
        let first = if check_top_face { c } else { c + 1 };
        let mut faces = Vec::with_capacity(n - 1);
        for f in first..=kt {
            let j = f - lo;
            let (_, out) = face_convection(
                &cells.plain::<P>(j - 1),
                &cells.plain::<P>(j),
                state.dm[f - 1],
                state.dm[f],
                mf[f],
                conv,
            );
            if out.d_mix.val() <= 0.0 {
                if std::env::var("STAR_BOUNDARY_DEBUG").is_ok() {
                    eprintln!(
                        "boundary: model {} kt {kt} m_top {:.5} added {added} failed face {f} (trial cell {c}) grad_rad {:.6} old d_mix {:.3e}",
                        state.model_number,
                        mf[kt] / crate::consts::M_SUN,
                        out.grad_rad.val(),
                        prof[f].1.d_mix.val()
                    );
                }
                return Ok(added);
            }
            faces.push(out);
        }
        for (f, out) in (first..=kt).zip(faces) {
            prof[f].1 = out;
        }
        added += 1;
        c -= 1;
    }
    Ok(added)
}
