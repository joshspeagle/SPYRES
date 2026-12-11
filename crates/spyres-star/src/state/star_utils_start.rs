// SPDX-License-Identifier: GPL-3.0-or-later
//! The start-of-step markers: `reset_starting_vectors`
//! (`star/private/star_utils.f90:1563-1580`) and the latch that
//! `set_basic_vars` applies to them (`star/private/hydro_vars.f90:719-745`).
//!
//! Upstream resets the markers in `set_vars` (`hydro_vars.f90:80`) and at the
//! start of every try (`evolve.f90:333`), and the next `set_basic_vars`
//! copies the current state into every start value still holding a marker.

use crate::state::model::StarModel;

/// The `-1d99` marker of an unset start value
/// (`star/private/star_utils.f90:1568-1578`).
pub const START_UNSET: f64 = -1.0e99;

fn mark(v: &mut Vec<f64>, nz: usize) {
    if v.len() < nz {
        v.resize(nz, START_UNSET);
    }
    v[..nz].fill(START_UNSET);
}

/// `reset_starting_vectors` (`star/private/star_utils.f90:1563-1580`): sets
/// `T_start`, `r_start`, `rmid_start`, `v_start`, `u_start`, `lnd_start`,
/// `lnT_start`, `csound_start`, `rho_start`, `alpha_RTI_start` and
/// `dPdr_dRhodr_info` of every cell to `-1d99`.
///
/// `erad_start`, `opacity_start` and `w_start`, which upstream resets too,
/// are the RSP and RSP2 start values here (`RspState`); the RSP solver and
/// `save_start_values` (`star/private/struct_burn_mix.f90:328, 331-333`) set them,
/// and nothing reads them between the reset and those stores.
pub fn reset_starting_vectors(model: &mut StarModel) {
    let nz = model.nz;
    mark(&mut model.aux.t_start, nz);
    mark(&mut model.aux.r_start, nz);
    mark(&mut model.aux.rmid_start, nz);
    mark(&mut model.v_start, nz);
    mark(&mut model.u_start, nz);
    mark(&mut model.lnd_start, nz);
    mark(&mut model.ln_t_start, nz);
    mark(&mut model.aux.csound_start, nz);
    mark(&mut model.aux.rho_start, nz);
    mark(&mut model.aux.alpha_rti_start, nz);
    crate::hydro::rti::reset_dpdr_drhodr_info(model);
}

/// The start-value latch of `set_basic_vars` for 0-based cells
/// `nzlo..nzhi_excl` (`star/private/hydro_vars.f90:719-745`): each start value
/// still holding its marker takes the current value (`lnd_start` with
/// `rho_start`, `T_start` with `lnT_start`, `v_start`, `u_start`,
/// `alpha_RTI_start`, `r_start`), then `set_rv_info`.
///
/// The RSP `RSP_w_start` latch (`hydro_vars.f90:737-742`) is the RSP
/// solver's; the RSP solver does not use this layout.
pub fn latch_start_values(
    model: &mut StarModel,
    nzlo: usize,
    nzhi_excl: usize,
) {
    let nz = model.nz;
    for v in [
        &mut model.lnd_start,
        &mut model.ln_t_start,
        &mut model.v_start,
        &mut model.u_start,
    ] {
        if v.len() < nz {
            v.resize(nz, START_UNSET);
        }
    }
    for v in [
        &mut model.aux.rho_start,
        &mut model.aux.t_start,
        &mut model.aux.alpha_rti_start,
        &mut model.aux.r_start,
    ] {
        if v.len() < nz {
            v.resize(nz, START_UNSET);
        }
    }
    for k in nzlo..nzhi_excl {
        if model.lnd_start[k] < -1.0e90 {
            model.lnd_start[k] = model.lnd[k];
            model.aux.rho_start[k] = model.rho[k];
        }
        if model.aux.t_start[k] < 0.0 {
            model.aux.t_start[k] = model.t[k];
            model.ln_t_start[k] = model.ln_t[k];
        }
        if model.controls.v_flag && model.v_start[k] < -1.0e90 {
            model.v_start[k] = model.v[k];
        }
        if model.controls.u_flag && model.u_start[k] < -1.0e90 {
            model.u_start[k] = model.u[k];
        }
        if model.controls.rti_flag && model.aux.alpha_rti_start[k] < -1.0e90 {
            model.aux.alpha_rti_start[k] = model.aux.alpha_rti[k];
        }
        if model.aux.r_start[k] < 0.0 {
            model.aux.r_start[k] = model.r[k];
        }
        crate::state::star_utils_mesh::set_rv_info(model, k);
    }
}
