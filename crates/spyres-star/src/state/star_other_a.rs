// SPDX-License-Identifier: GPL-3.0-or-later
//! Default/null hook implementations for `star/other/other_accreting_state.f90`
//! through `star/other/other_j_for_adjust_j_lost.f90` (unwired PR-a2 batch).

use crate::controls::StarError;
use crate::inlist::runner::ExtrasDirective;
use crate::state::model::StarModel;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Default accreting-state hook returning zeroed `(total_specific_energy,
/// accretion_pressure, accretion_density)` (`null_other_accreting_state` in
/// `star/other/other_accreting_state.f90:33-42`).
#[must_use]
pub const fn null_other_accreting_state(_model: &StarModel) -> (f64, f64, f64) {
    (0.0, 0.0, 0.0)
}

/// Default no-op mass-loss adjustment hook (`null_other_adjust_mdot` in
/// `star/other/other_adjust_mdot.f90:31-36`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_adjust_mdot(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op `adjust_mlt_gradT_fraction` hook
/// (`default_other_adjust_mlt_gradT_fraction` in
/// `star/other/other_adjust_mlt_gradt_fraction.f90:30-38`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_adjust_mlt_gradt_fraction(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op post-mixing-info hook (`default_other_after_set_mixing_info` in
/// `star/other/other_after_set_mixing_info.f90:26-32`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_after_set_mixing_info(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op post-solver-setmatrix hook
/// (`default_other_after_solver_setmatrix` in
/// `star/other/other_after_solver_setmatrix.f90:26-30`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_after_solver_setmatrix(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default post-`struct_burn_mix` hook returning [`ExtrasDirective::KeepGoing`]
/// (`null_other_after_struct_burn_mix` in
/// `star/other/other_after_struct_burn_mix.f90:32-39`).
#[must_use]
pub const fn null_other_after_struct_burn_mix(
    _model: &StarModel,
    _dt: f64,
) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

/// Default no-op angular-momentum mixing hook (`null_other_am_mixing` in
/// `star/other/other_am_mixing.f90:33-39`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_am_mixing(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op astero frequency-correction hook
/// (`default_other_astero_freq_corr` in
/// `star/other/other_astero_freq_corr.f90:30-40`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_astero_freq_corr(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default pre-`struct_burn_mix` hook returning [`ExtrasDirective::KeepGoing`]
/// (`null_other_before_struct_burn_mix` in
/// `star/other/other_before_struct_burn_mix.f90:32-39`).
#[must_use]
pub const fn null_other_before_struct_burn_mix(
    _model: &StarModel,
    _dt: f64,
) -> ExtrasDirective {
    ExtrasDirective::KeepGoing
}

/// Default Brunt-Vaisala hook zeroing `model.brunt_n2[..model.nz]`
/// (`default_other_brunt` in `star/other/other_brunt.f90:30-39`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `model.brunt_n2.len() < model.nz`
/// (`#169`).
pub fn default_other_brunt(model: &mut StarModel) -> Result<(), StarError> {
    let nz = model.nz;
    if model.brunt_n2.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "default_other_brunt: brunt_n2 len {} < nz={nz} \
             (star/other/other_brunt.f90:38; #169)",
            model.brunt_n2.len()
        )));
    }
    model.brunt_n2[..nz].fill(0.0);
    Ok(())
}

/// Default no-op Brunt-smoothing hook (`null_other_brunt_smoothing` in
/// `star/other/other_brunt_smoothing.f90:30-37`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_brunt_smoothing(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op initial-model builder hook (`default_other_build_initial_model`
/// in `star/other/other_build_initial_model.f90:30-38`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_build_initial_model(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op convective-gap closure hook (`null_other_close_gaps` in
/// `star/other/other_close_gaps.f90:31-38`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_close_gaps(
    _model: &mut StarModel,
    _mix_type: i32,
    _min_gap: f64,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op `D_mix` hook (`null_other_D_mix` in
/// `star/other/other_d_mix.f90:30-35`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_d_mix(_model: &mut StarModel) -> Result<(), StarError> {
    Ok(())
}

/// Default element-diffusion hook zeroing `model.aux.edv`
/// (`null_other_diffusion` in `star/other/other_diffusion.f90:30-43`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub fn null_other_diffusion(
    model: &mut StarModel,
    _dt: f64,
) -> Result<(), StarError> {
    model.aux.edv.fill(0.0);
    Ok(())
}

/// Default no-op atomic-diffusion Burgers coefficient hook
/// (`null_other_diffusion_coefficients` in
/// `star/other/other_diffusion_coefficients.f90:47-57`).
#[allow(clippy::too_many_arguments)]
pub const fn null_other_diffusion_coefficients(
    _model: &StarModel,
    _k: usize,
    _nc: usize,
    _m: usize,
    _rho: f64,
    _t: f64,
    _a: &[f64],
    _x: &[f64],
    _z: &[f64],
    _c: &[f64],
    _charge: &[f64],
    _na: &[f64],
    _d_diff: &mut [f64],
    _k_diff: &mut [f64],
    _z_diff: &mut [f64],
    _z_diff1: &mut [f64],
    _z_diff2: &mut [f64],
    _ath: &mut [f64],
) {
}

/// Default diffusion-factor hook filling `extra_diffusion_factor` (`1..=num_classes`,
/// `1..=nz`) with `1.0` (`default_other_diffusion_factor` in
/// `star/other/other_diffusion_factor.f90:30-47`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `extra_diffusion_factor` is shorter
/// than `num_classes * model.nz` (`#169`).
pub fn default_other_diffusion_factor(
    model: &StarModel,
    extra_diffusion_factor: &mut [f64],
) -> Result<(), StarError> {
    let num_classes = if model.controls.diffusion.diffusion_use_full_net {
        model.species
    } else {
        model.controls.diffusion.diffusion_num_classes
    };
    let need = num_classes.saturating_mul(model.nz);
    if extra_diffusion_factor.len() < need {
        return Err(StarError::InvalidInput(format!(
            "default_other_diffusion_factor: buffer len {} < \
             num_classes*nz={need} (star/other/other_diffusion_factor.f90:46; \
             #169)",
            extra_diffusion_factor.len()
        )));
    }
    extra_diffusion_factor[..need].fill(1.0);
    Ok(())
}

/// Default no-op explicit extra-energy hook (`default_other_energy` in
/// `star/other/other_energy.f90:30-42`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_energy(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op implicit extra-energy hook (`default_other_energy_implicit` in
/// `star/other/other_energy_implicit.f90:30-43`).
///
/// # Errors
/// Never returns an error in the default implementation (`ierr = 0`).
pub const fn default_other_energy_implicit(
    _model: &mut StarModel,
) -> Result<(), StarError> {
    Ok(())
}

/// Default no-op gravitational-energy hook (`null_other_eps_grav` in
/// `star/other/other_eps_grav.f90:30-45`).
///
/// # Errors
/// Never returns an error in the default null implementation (`ierr = 0`).
pub const fn null_other_eps_grav(
    _model: &mut StarModel,
    _k: usize,
    _dt: f64,
) -> Result<(), StarError> {
    Ok(())
}

/// Default `other_eval_fp_ft` sentinel reporting `no implementation` (`ierr = -1`)
/// without writing `fp`, `ft`, `r_polar`, or `r_equatorial`
/// (`null_other_eval_fp_ft` in `star/other/other_eval_fp_ft.f90:30-47`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
#[allow(clippy::too_many_arguments)]
pub fn null_other_eval_fp_ft(
    _model: &StarModel,
    _k: usize,
    _xm: f64,
    _r: f64,
    _rho: f64,
    _aw: f64,
    _fp: &mut StarAdOrder1,
    _ft: &mut StarAdOrder1,
    _r_polar: &mut f64,
    _r_equatorial: &mut f64,
    _report_ierr: bool,
) -> Result<(), StarError> {
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_eval_fp_ft \
         (star/other/other_eval_fp_ft.f90:43-45)",
    )))
}

/// Default `other_eval_i_rot` sentinel zeroing `i_rot` and aborting
/// (`null_other_eval_i_rot` in `star/other/other_eval_i_rot.f90:30-42`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `stop`.
pub fn null_other_eval_i_rot(
    _model: &StarModel,
    _k: usize,
    _r00: f64,
    _w_div_w_crit_roche: f64,
    i_rot: &mut StarAdOrder1,
) -> Result<(), StarError> {
    *i_rot = StarAdOrder1::ZERO;
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_eval_i_rot \
         (star/other/other_eval_i_rot.f90:39-40)",
    )))
}

/// Default radiative-gradient factor hook filling `gradr_factor[..model.nz]`
/// with `1.0` (`null_other_gradr_factor` in
/// `star/other/other_gradr_factor.f90:30-42`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `gradr_factor.len() < model.nz` (`#169`).
pub fn null_other_gradr_factor(
    model: &StarModel,
    gradr_factor: &mut [f64],
) -> Result<(), StarError> {
    let nz = model.nz;
    if gradr_factor.len() < nz {
        return Err(StarError::InvalidInput(format!(
            "null_other_gradr_factor: gradr_factor len {} < nz={nz} \
             (star/other/other_gradr_factor.f90:40; #169)",
            gradr_factor.len()
        )));
    }
    gradr_factor[..nz].fill(1.0);
    Ok(())
}

/// Default `other_j_for_adjust_J_lost` sentinel assigning `-1d99` and
/// returning `ierr = -1` (`null_other_j_for_adjust_J_lost` in
/// `star/other/other_j_for_adjust_j_lost.f90:32-41`).
///
/// # Errors
/// Always returns [`StarError::InvalidInput`] matching upstream `ierr = -1`.
pub fn null_other_j_for_adjust_j_lost(
    _model: &StarModel,
    _starting_j_rot_surf: f64,
    j_for_mass_loss: &mut f64,
) -> Result<(), StarError> {
    *j_for_mass_loss = -1.0e99;
    Err(StarError::InvalidInput(String::from(
        "no implementation for other_j_for_adjust_J_lost \
         (star/other/other_j_for_adjust_j_lost.f90:38-40)",
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use spyres_chem::NuclideCatalog;

    fn mini_model(nz: usize) -> StarModel {
        let h1 = NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .expect("h1");
        StarModel::new(
            nz,
            vec![h1],
            StarJobControls::default(),
            StarControls::default(),
        )
    }

    #[test]
    fn other_a_null_and_default_hooks_smoke() {
        let mut m = mini_model(4);
        assert_eq!(null_other_accreting_state(&m), (0.0, 0.0, 0.0));
        assert!(null_other_adjust_mdot(&mut m).is_ok());
        assert!(default_other_adjust_mlt_gradt_fraction(&mut m).is_ok());
        assert!(default_other_after_set_mixing_info(&mut m).is_ok());
        assert!(default_other_after_solver_setmatrix(&mut m).is_ok());
        assert_eq!(
            null_other_after_struct_burn_mix(&m, 1.0),
            ExtrasDirective::KeepGoing
        );
        assert!(null_other_am_mixing(&mut m).is_ok());
        assert!(default_other_astero_freq_corr(&mut m).is_ok());
        assert_eq!(
            null_other_before_struct_burn_mix(&m, 1.0),
            ExtrasDirective::KeepGoing
        );

        m.brunt_n2.fill(5.0);
        default_other_brunt(&mut m).expect("brunt");
        assert!(m.brunt_n2.iter().all(|&v| v == 0.0));

        assert!(null_other_brunt_smoothing(&mut m).is_ok());
        assert!(default_other_build_initial_model(&mut m).is_ok());
        assert!(null_other_close_gaps(&mut m, 1, 0.0).is_ok());
        assert!(null_other_d_mix(&mut m).is_ok());

        m.aux.edv.fill(2.0);
        null_other_diffusion(&mut m, 1.0).expect("diffusion");
        assert!(m.aux.edv.iter().all(|&v| v == 0.0));

        let mut dummy_mat = [0.0; 1];
        null_other_diffusion_coefficients(
            &m,
            0,
            1,
            1,
            1.0,
            1.0,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut dummy_mat,
            &mut [],
            &mut [],
            &mut [],
            &mut [],
            &mut [],
        );

        let mut dfac = vec![0.0; 20];
        default_other_diffusion_factor(&m, &mut dfac).expect("dfac");
        assert!(dfac.iter().all(|&v| (v - 1.0).abs() < 1.0e-12));

        assert!(default_other_energy(&mut m).is_ok());
        assert!(default_other_energy_implicit(&mut m).is_ok());
        assert!(null_other_eps_grav(&mut m, 0, 1.0).is_ok());

        let mut fp = StarAdOrder1::ZERO;
        let mut ft = StarAdOrder1::ZERO;
        let mut rp = 0.0;
        let mut re = 0.0;
        assert!(null_other_eval_fp_ft(
            &m, 0, 1.0, 1.0, 1.0, 0.0, &mut fp, &mut ft, &mut rp, &mut re,
            false,
        )
        .is_err());

        let mut i_rot = StarAdOrder1::constant(1.0);
        assert!(null_other_eval_i_rot(&m, 0, 1.0, 0.0, &mut i_rot).is_err());
        assert_eq!(i_rot.val, 0.0);

        let mut gradr = vec![0.0; 4];
        null_other_gradr_factor(&m, &mut gradr).expect("gradr");
        assert_eq!(gradr, [1.0; 4]);

        let mut jml = 0.0;
        assert!(null_other_j_for_adjust_j_lost(&m, 1.0, &mut jml).is_err());
        assert_eq!(jml, -1.0e99);
    }
}
