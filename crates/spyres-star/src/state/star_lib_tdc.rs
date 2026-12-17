// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation `j_rot_flag` toggling helper from `star/private/set_flags.f90`
//! (`set_j_rot_flag` `:648-715`).

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Unwired per-model `j_rot_flag` state corresponding to `s% j_rot_flag` and
/// `s% i_j_rot` until `controls::VarLayout` wires `j_rot_flag` in PR-b.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct JRotFlagState {
    /// Whether `j_rot` is a hydro solver variable (`j_rot_flag`).
    pub j_rot_flag: bool,
    /// 0-based `i_j_rot` row index inside `xh` when `j_rot_flag` is true.
    pub i_j_rot: Option<usize>,
}

fn delete_xh_row(buf: &mut Vec<f64>, nz: usize, old_nvar: usize, row: usize) {
    if buf.len() < nz * old_nvar || old_nvar == 0 || row >= old_nvar {
        return;
    }
    let new_nvar = old_nvar - 1;
    let mut next = vec![0.0_f64; nz * new_nvar];
    for k in 0..nz {
        let src = &buf[k * old_nvar..(k + 1) * old_nvar];
        let dst = &mut next[k * new_nvar..(k + 1) * new_nvar];
        dst[..row].copy_from_slice(&src[..row]);
        dst[row..].copy_from_slice(&src[(row + 1)..]);
    }
    *buf = next;
}

fn insert_xh_row(buf: &mut Vec<f64>, nz: usize, old_nvar: usize, row: usize) {
    if buf.len() < nz * old_nvar {
        return;
    }
    let new_nvar = old_nvar + 1;
    let mut next = vec![0.0_f64; nz * new_nvar];
    for k in 0..nz {
        let src = &buf[k * old_nvar..(k + 1) * old_nvar];
        let dst = &mut next[k * new_nvar..(k + 1) * new_nvar];
        dst[..row].copy_from_slice(&src[..row]);
        dst[row] = 0.0;
        dst[(row + 1)..].copy_from_slice(&src[row..]);
    }
    *buf = next;
}

/// Toggles `j_rot` as a hydro variable on `model`, inserting or deleting its
/// slot across `xh` and `xh_start` and refreshing layout counts
/// (`set_j_rot_flag` in `star/private/set_flags.f90:648-715`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `j_rot_flag` is inconsistent with
/// `state.i_j_rot`.
pub fn set_j_rot_flag(
    model: &mut StarModel,
    state: &mut JRotFlagState,
    j_rot_flag: bool,
) -> Result<(), StarError> {
    if state.j_rot_flag == j_rot_flag {
        return Ok(());
    }
    let nz = model.nz;
    let old_nvar = model.layout.nvar_hydro;
    if j_rot_flag {
        let row = old_nvar;
        insert_xh_row(&mut model.xh, nz, old_nvar, row);
        insert_xh_row(&mut model.xh_start, nz, old_nvar, row);
        // NOTE(PR-b): StarModel omits `xh_old`; update it too once wired.
        state.j_rot_flag = true;
        state.i_j_rot = Some(row);
        model.layout.nvar_hydro = old_nvar + 1;
    } else {
        let row = state.i_j_rot.ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "set_j_rot_flag(false): missing i_j_rot slot (#169)",
            ))
        })?;
        delete_xh_row(&mut model.xh, nz, old_nvar, row);
        delete_xh_row(&mut model.xh_start, nz, old_nvar, row);
        // NOTE(PR-b): StarModel omits `xh_old`; update it too once wired.
        state.j_rot_flag = false;
        state.i_j_rot = None;
        model.layout.nvar_hydro = old_nvar - 1;
    }
    model.layout.nvar_total = model.layout.nvar_hydro + model.species;
    if model.species > 0 && model.layout.nvar_hydro != old_nvar {
        model.set_prev_mesh_species_or_nvar_hydro_changed(true);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}
