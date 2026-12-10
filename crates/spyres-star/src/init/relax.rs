// SPDX-License-Identifier: GPL-3.0-or-later
//! Model changes applied while a run starts (`star/job/run_star_support.f90`):
//! `set_uniform_initial_composition` and uniform rotation
//! (`star_set_uniform_omega`). The relaxes that evolve the model are in
//! `crate::relax_driver` and `crate::relax_mass_comp`.

use crate::controls::{StarError, StarJobControls};
pub use crate::init::relax_comp::{
    cell_center_xq, parse_angular_momentum_profile_str,
    parse_entropy_profile_str, parse_entropy_profile_with_eos_str,
    EntropyProfileSource, RelaxScalarInterpolant, ScalarProfile,
};
pub use crate::init::relax_mass_comp::{
    do_relax_angular_momentum, RelaxAngularMomentumConfig,
};
use crate::state::model::StarModel;

/// `set_uniform_initial_composition` (`star/job/run_star_support.f90:2198-2234`):
/// replaces every zone's mass fractions with the uniform mixture that
/// `star_set_standard_composition` builds from `initial_h1`, `initial_h2`,
/// `initial_he3`, `initial_he4` and `initial_zfracs`
/// (`star/private/adjust_xyz.f90:891-907`, `get_xa_for_standard_metals` at
/// `adjust_xyz.f90:991-1093`, `set_composition` at `adjust_xyz.f90:849-888`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `get_xa_for_standard_metals`
/// fails or the mass fractions do not add to 1 within `1e-6`
/// (`adjust_xyz.f90:871-876`).
pub fn set_uniform_initial_composition(
    model: &mut StarModel,
    job: &StarJobControls,
) -> Result<(), StarError> {
    let xa = crate::mesh::accretion_xa::standard_metals_xa(
        &model.chem_id,
        &model.controls.mix_wind,
        job.initial_h1,
        job.initial_h2,
        job.initial_he3,
        job.initial_he4,
        job.initial_zfracs,
        job.dump_missing_metals_into_heaviest,
    )
    .map_err(|e| {
        StarError::InvalidInput(format!("set_uniform_initial_composition: {e}"))
    })?;
    let species = model.species;
    if xa.len() != species {
        return Err(StarError::InvalidInput(String::from(
            "set_composition requires number of species to match current model",
        )));
    }
    if (1.0 - xa.iter().sum::<f64>()).abs() > 1.0e-6 {
        return Err(StarError::InvalidInput(String::from(
            "set_composition requires new mass fractions to add to 1",
        )));
    }
    for k in 0..model.nz {
        model.cell_xa_mut(k).copy_from_slice(&xa);
    }
    model.aux.need_to_setvars = true;
    Ok(())
}

/// Applies solid-body rotation $\Omega_k = \Omega_0$, computes shell-corrected
/// $i_{\mathrm{rot},k}$ and $j_{\mathrm{rot},k} = i_{\mathrm{rot},k}\Omega_0$,
/// and updates Roche distortion factors (`set_uniform_omega` in
/// `star/private/hydro_rotation.f90:492-535`).
///
/// Upstream does not set `rotation_flag`; with it off, `set_rotation_info`
/// returns at once (`:545`).
pub fn apply_uniform_rotation(model: &mut StarModel, omega_0: f64) {
    let nz = model.nz;
    if nz == 0 {
        return;
    }
    if model.omega.len() != nz {
        model.omega.resize(nz, 0.0);
    }
    if model.j_rot.len() != nz {
        model.j_rot.resize(nz, 0.0);
    }
    model.omega[..nz].fill(omega_0);
    // `fp_rot(k) = 0d0` and `ft_rot(k) = 0d0` clear the `auto_diff` values
    // and partials (`hydro_rotation.f90:503-507`).
    for v in [
        &mut model.aux.fp_rot,
        &mut model.aux.ft_rot,
        &mut model.aux.d_fp_rot_dlnr,
        &mut model.aux.d_ft_rot_dlnr,
        &mut model.aux.d_fp_rot_dw_div_wc,
        &mut model.aux.d_ft_rot_dw_div_wc,
    ] {
        v.resize(nz, 0.0);
        v.fill(0.0);
    }
    crate::hydro::rotation::use_xh_to_update_i_rot_and_j_rot(model);
    // `hydro_rotation.f90:509-531` zeroes `w_div_w_crit_roche`, `r_polar`,
    // `r_equatorial`, the angular-momentum mixing viscosities/sigmas, and the rotational mixing
    // arrays. Note `D_omega` is not zeroed here (`relax.f90:1307` zeroes it
    // when `do_relax_uniform_omega` finishes).
    let aux = &mut model.aux;
    for v in [
        &mut aux.w_div_wc,
        &mut aux.r_polar,
        &mut aux.r_equatorial,
        &mut aux.am_nu_rot,
        &mut aux.am_nu_non_rot,
        &mut aux.am_nu_omega,
        &mut aux.am_nu_j,
        &mut aux.am_sig_omega,
        &mut aux.am_sig_j,
        &mut aux.rotmix.domega_dlnr,
        &mut aux.rotmix.richardson_number,
        &mut aux.mixing.d_mix_non_rotation,
        &mut aux.rotmix.d_visc,
        &mut aux.rotmix.d_dsi,
        &mut aux.rotmix.d_sh,
        &mut aux.rotmix.d_ssi,
        &mut aux.rotmix.d_es,
        &mut aux.rotmix.d_gsf,
        &mut aux.rotmix.d_st,
        &mut aux.rotmix.nu_st,
        &mut aux.rotmix.omega_shear,
        &mut aux.rotmix.dynamo_b_r,
        &mut aux.rotmix.dynamo_b_phi,
    ] {
        v.resize(nz, 0.0);
        v.fill(0.0);
    }
    crate::hydro::rotation::set_rotation_info(model, false);
    // `s% need_to_setvars = .true.` (`hydro_rotation.f90:534`).
    model.aux.need_to_setvars = true;
}
