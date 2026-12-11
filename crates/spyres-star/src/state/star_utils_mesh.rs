// SPDX-License-Identifier: GPL-3.0-or-later
//! Mesh bookkeeping routines of `star/private/star_utils.f90:635-776` as
//! upstream defines them: `set_m_and_dm`, `set_dm_bar`, `set_qs` and
//! `set_xqs`.
//!
//! The [`StarModel`] methods of the same names (`mesh/mesh.rs`) combine
//! several of these for the live step and keep their own conventions; the
//! functions here are the routines themselves. Cells are 0-based (upstream's
//! `k - 1`).

use crate::controls::StarError;
use crate::state::model::StarModel;

/// `set_m_and_dm` (`star/private/star_utils.f90:635-648`):
/// `m(k) = M_center + q(k)*xmstar`, then `dm(k) = dq(k)*xmstar`, for every
/// cell. A cell with `dm <= 0` or a non-finite `m + dm` stops the run only
/// with `stop_for_bad_nums`; otherwise upstream writes a line and goes on.
///
/// # Panics
/// With `stop_for_bad_nums` and a bad cell, where upstream stops with
/// `mesa_error` (`star_utils.f90:645`).
pub fn set_m_and_dm(model: &mut StarModel) {
    for k in 0..model.nz {
        model.m[k] = model.m_center + model.q[k] * model.xmstar;
        model.dm[k] = model.dq[k] * model.xmstar;
        let bad = model.dm[k] <= 0.0 || !(model.m[k] + model.dm[k]).is_finite();
        assert!(
            !(bad && model.controls.stop_for_bad_nums),
            "mesa_error: set_m_and_dm at k = {} (dm = {:e}, m = {:e}; \
             star/private/star_utils.f90:645)",
            k + 1,
            model.dm[k],
            model.m[k]
        );
    }
}

/// `set_dm_bar(s, nz, dm, dm_bar)` (`star/private/star_utils.f90:651-666`):
/// `dm_bar(k) = (dm(k-1) + dm(k))/2` inside, `dm(1)/2` at the surface and
/// `dm(nz-1)/2 + dm(nz)` at the centre (the RSP form
/// `(dm(nz-1) + dm(nz))/2` with `rsp_flag` or `RSP2_flag`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for `nz < 2`, where the centre cell
/// reads `dm(0)`, before the array (`#169`), or when `dm` or `dm_bar` is
/// shorter than `nz`.
pub fn set_dm_bar(
    model: &StarModel,
    nz: usize,
    dm: &[f64],
    dm_bar: &mut [f64],
) -> Result<(), StarError> {
    if nz < 2 || dm.len() < nz || dm_bar.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "set_dm_bar: nz = {nz} with dm (len {}) and dm_bar (len {}); the \
             centre cell reads dm(nz-1), which needs nz >= 2 inside the \
             arrays (star/private/star_utils.f90:660-664; #169)",
            dm.len(),
            dm_bar.len()
        )));
    }
    for k in 1..nz - 1 {
        dm_bar[k] = 0.5 * (dm[k - 1] + dm[k]);
    }
    dm_bar[0] = 0.5 * dm[0];
    dm_bar[nz - 1] = if model.controls.rsp_flag || model.controls.rsp2_flag {
        0.5 * (dm[nz - 2] + dm[nz - 1])
    } else {
        0.5 * dm[nz - 2] + dm[nz - 1]
    };
    Ok(())
}

/// `set_qs(s, nz, q, dq, ierr)` (`star/private/star_utils.f90:712-752`):
/// `normalize_dqs` first when `do_normalize_dqs_as_part_of_set_qs`, then
/// `q(1) = 1`, `q(k) = q(k-1) - dq(k-1)`; only if some `q` leaves `[0, 1]`
/// are they redone as surface-inward and center-outward sums meeting at the
/// largest cell.
///
/// # Errors
/// Returns the `normalize_dqs` error for a non-positive `dq`.
pub fn set_qs(
    model: &StarModel,
    nz: usize,
    q: &mut [f64],
    dq: &mut [f64],
) -> Result<(), StarError> {
    if model.controls.do_normalize_dqs_as_part_of_set_qs {
        crate::mesh::mesh::normalize_dqs_slice(&mut dq[..nz])?;
    }
    crate::mesh::mesh::set_qs_slice(&mut q[..nz], &dq[..nz]);
    Ok(())
}

/// `set_xqs(nz, xq, dq, ierr)` (`star/private/star_utils.f90:755-776`):
/// `xq(1) = 0`, `xq(k) = xq(k-1) + dq(k-1)` for `k = 2..nz-1`, and
/// `xq(nz) = 1 - dq(nz)`; when that falls below `xq(nz-1)`, `xq(nz)` becomes
/// `xq(nz-1) + dq(nz-1)` and `dq(nz) = 1 - xq(nz)`.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when the corrected `dq(nz)` is not
/// positive (upstream `ierr = -1`), and for `nz < 2` or arrays shorter than
/// `nz`, where upstream reads `xq(0)` or past the arrays (`#169`).
pub fn set_xqs(
    nz: usize,
    xq: &mut [f64],
    dq: &mut [f64],
) -> Result<(), StarError> {
    if nz < 2 || xq.len() < nz || dq.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "set_xqs: nz = {nz} with xq (len {}) and dq (len {}); the centre \
             test reads xq(nz-1), which needs nz >= 2 inside the arrays \
             (star/private/star_utils.f90:769; #169)",
            xq.len(),
            dq.len()
        )));
    }
    xq[0] = 0.0;
    for k in 1..nz - 1 {
        xq[k] = xq[k - 1] + dq[k - 1];
    }
    xq[nz - 1] = 1.0 - dq[nz - 1];
    if xq[nz - 1] < xq[nz - 2] {
        xq[nz - 1] = xq[nz - 2] + dq[nz - 2];
        dq[nz - 1] = 1.0 - xq[nz - 1];
        if dq[nz - 1] <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "set_xqs: dq(nz) <= 0 after the centre correction, ierr = -1 \
                 (star/private/star_utils.f90:772-774)",
            )));
        }
    }
    Ok(())
}

/// `set_rv_info(s,k)` (`star/private/star_utils.f90:2972-2985`): the face
/// velocity of the work term, `vc(k) = (v_start(k) + v(k))/2` with velocity
/// time centering, `v(k)` without, and `0` when `v_flag` is off.
///
/// Upstream calls it from `set_vars_for_solver` and `set_basic_vars`
/// (`star/private/solver_support.f90:1079`, `hydro_vars.f90:745`) and reads
/// `vc(k)` in `eval1_A_times_v_face_ad` (`hydro_energy.f90:805`); the live
/// work term evaluates the same expression in place, so this store is not
/// yet read.
pub fn set_rv_info(model: &mut StarModel, k: usize) {
    if model.aux.vc.len() < model.nz {
        model.aux.vc.resize(model.nz, 0.0);
    }
    model.aux.vc[k] = if model.controls.v_flag {
        if model.controls.using_velocity_time_centering {
            0.5 * (model.v_start[k] + model.v[k])
        } else {
            model.v[k]
        }
    } else {
        0.0
    };
}
