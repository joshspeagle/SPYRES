// SPDX-License-Identifier: GPL-3.0-or-later
//! Routines from upstream `star/private/star_utils.f90` that act on the
//! whole structure at the start of a step.
//!
//! Corresponds to:
//! - `star/private/star_utils.f90:429-440` (`get_r_from_xh`)
//! - `star/private/star_utils.f90:575-587` (`store_rho_in_xh`)
//! - `star/private/star_utils.f90:606-632` (`use_xh_to_set_rho_to_dm_div_dV`)

use spyres_const::FOUR_THIRDS_PI;

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Cell at which [`use_xh_to_set_rho_to_dm_div_dv`] found a non-positive
/// density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonPositiveRho {
    /// Zero-based cell index (`k - 1` in upstream's numbering).
    pub k: usize,
    /// Density `dm / dV` in g cm^-3 that failed the `rho > 0` test.
    pub rho: f64,
}

/// Resets every cell's density to its mass divided by its volume.
///
/// The radii are the independent variables of the structure, so this makes
/// `ln rho` consistent with them and with the cell masses before the step
/// is solved. Upstream calls it from `prepare_for_new_step` whenever
/// `set_rho_to_dm_div_dV` is true and neither `u_flag` nor `RSP_flag` is
/// set (`star/private/evolve.f90:1854-1857`).
///
/// The loop runs from the centre outward in upstream's order
/// (`star/private/star_utils.f90:617-630`): `rL` is the previous face
/// radius, starting at `R_center`, `rR = exp(xh(i_lnR,k))`,
/// `dV = four_thirds_pi*(rR*rR*rR - rL*rL*rL)`, and `lnd(k) = log(dm(k)/dV)`.
///
/// Args:
///     model: Star model whose `xh` `lnR` slots (`ln(r/cm)`, `nz` cells), `dm` (g,
///         `len = nz`) and `r_center` (cm) are read, and whose `lnd`
///         (`ln(rho / g cm^-3)`, `len = nz`) and the `lnd` slot of `xh` are
///         overwritten.
///
/// Returns:
///     `Ok(())` when every cell has `rho > 0`.
///
/// Errors:
///     [`NonPositiveRho`] at the first cell, counting from the centre, where
///     `dm / dV <= 0`. Upstream returns `ierr = -1` there, leaving the cells
///     already visited updated, and `prepare_for_new_step` terminates the
///     run with `result_reason = nonzero_ierr`.
pub fn use_xh_to_set_rho_to_dm_div_dv(
    model: &mut StarModel,
) -> Result<(), NonPositiveRho> {
    let nz = model.nz;
    let nvar = model.layout.nvar_hydro;
    let i_lnd = model.layout.i_lnd;
    let i_lnr = model.layout.i_lnr;
    // `if (i_lnd == 0 .or. i_lnR == 0) return` (`star_utils.f90:614`):
    // `set_var_info` always numbers `lnd` and `lnR` first
    // (`star/private/alloc.f90:2313-2315`), so the test never returns.
    let mut r_r = model.r_center;
    for k in (0..nz).rev() {
        let r_l = r_r;
        // `rR = get_r_from_xh(s,k)` (`star_utils.f90:619`).
        r_r = spyres_math::exp(model.xh[k * nvar + i_lnr]);
        let dm = model.dm[k];
        let dv = FOUR_THIRDS_PI * (r_r * r_r * r_r - r_l * r_l * r_l);
        let rho = dm / dv;
        if rho <= 0.0 {
            return Err(NonPositiveRho { k, rho });
        }
        // `store_rho_in_xh` (`star/private/star_utils.f90:576-588, 628`)
        // writes the primary variable; `lnd` is what the following
        // `set_vars_if_needed` unpacks from it (`evolve.f90:1891`,
        // `hydro_vars.f90:224-226`). Both are stored so a later `unpack_xh`
        // (as after `do_conv_premix`, `evolve.f90:613-616`) keeps this
        // density instead of the previous step's.
        let lnd = spyres_math::log(rho);
        model.lnd[k] = lnd;
        model.xh[k * nvar + i_lnd] = lnd;
    }
    Ok(())
}

/// Applies [`use_xh_to_set_rho_to_dm_div_dv`] as `prepare_for_new_step`
/// does at the start of a new step (`star/private/evolve.f90:1854-1857`).
///
/// It does nothing unless `set_rho_to_dm_div_dV` is set and neither `u_flag`
/// nor `RSP_flag` is. Upstream calls it once per step, on the first try,
/// after the `dt` checks and before the remesh (`evolve.f90:1882-1889`) and
/// `new_generation` (`evolve.f90:1895`), so the state a retry or redo
/// restores already carries the reset density.
///
/// Args:
///     model: Star model at the start of a step, before remeshing.
///
/// Errors:
///     [`StarError::Terminated`] with a `nonzero_ierr` reason when a cell has
///     `dm / dV <= 0`: `prepare_for_new_step`'s `failed` returns `terminate`
///     with `result_reason = nonzero_ierr` (`evolve.f90:1946-1956`).
pub fn set_rho_to_dm_div_dv_for_new_step(
    model: &mut StarModel,
) -> Result<(), StarError> {
    if !model.controls.set_rho_to_dm_div_dv
        || model.controls.u_flag
        || model.controls.rsp_flag
    {
        return Ok(());
    }
    use_xh_to_set_rho_to_dm_div_dv(model).map_err(|e| StarError::Terminated {
        model_number: model.model_number,
        reason: format!(
            "nonzero_ierr: use_xh_to_set_rho_to_dm_div_dV: rho = {:e} <= 0 \
             at k = {}",
            e.rho,
            e.k + 1
        ),
    })
}
