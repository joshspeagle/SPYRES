// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired MESA `26.4.1` rotation angular-momentum flux helper ported verbatim:
//! - `compute_j_fluxes_and_extra_jdot`
//!   (`star/private/hydro_rotation.f90:808-872`)

use spyres_autodiff::DualOrder1;
use spyres_const::PI;

use crate::controls::output::maybe_report_ierr;
use crate::controls::StarError;
use crate::inlist::runner::StarExtras;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    I_LND_00, I_LNR_00, I_LNR_P1, I_W_DIV_WC_00, I_W_DIV_WC_P1,
    NUM_STAR_AD_VARS,
};

/// 0-based derivative index for `j_rot(k)` in [`JFluxOrder1`]
/// (`i_jrot_00`, `star/private/auto_diff_support.f90:1345-1352`).
pub const I_JROT_00: usize = NUM_STAR_AD_VARS;

/// 0-based derivative index for `j_rot(k+1)` in [`JFluxOrder1`]
/// (`i_jrot_p1`, `star/private/auto_diff_support.f90:1354-1363`).
pub const I_JROT_P1: usize = NUM_STAR_AD_VARS + 1;

/// Number of directional derivative slots in [`JFluxOrder1`] (`24` standard
/// star variables plus `j_rot_00` and `j_rot_p1`).
pub const NUM_JFLUX_AD_VARS: usize = NUM_STAR_AD_VARS + 2;

/// First-order automatic-differentiation value carrying all 24 standard
/// [`crate::state::star_ad::StarAdOrder1`] partials plus `j_rot(k)` and
/// `j_rot(k+1)` (`auto_diff_real_star_order1` with rotation slots).
pub type JFluxOrder1 = DualOrder1<NUM_JFLUX_AD_VARS>;

fn jflux_var(val: f64, slot: usize, deriv: f64) -> JFluxOrder1 {
    let mut d1 = [0.0_f64; NUM_JFLUX_AD_VARS];
    d1[slot] = deriv;
    JFluxOrder1::new(val, d1)
}

fn wrap_r_00_jflux(model: &StarModel, k: usize) -> JFluxOrder1 {
    jflux_var(model.r[k], I_LNR_00, model.r[k])
}

fn wrap_r_p1_jflux(model: &StarModel, k: usize) -> JFluxOrder1 {
    if k + 1 < model.nz {
        jflux_var(model.r[k + 1], I_LNR_P1, model.r[k + 1])
    } else {
        JFluxOrder1::constant(model.r_center)
    }
}

fn wrap_d_00_jflux(model: &StarModel, k: usize) -> JFluxOrder1 {
    jflux_var(model.rho[k], I_LND_00, model.rho[k])
}

/// `s% i_rot(k)` with its `lnR_00` and `w_div_wc_00` partials
/// (`star/private/hydro_rotation.f90:221-222`).
fn wrap_i_rot_00_jflux(model: &StarModel, k: usize) -> JFluxOrder1 {
    let mut out =
        jflux_var(model.aux.i_rot[k], I_LNR_00, model.aux.d_i_rot_dlnr[k]);
    out.d1[I_W_DIV_WC_00] = model.aux.d_i_rot_dw_div_wc[k];
    out
}

fn wrap_i_rot_p1_jflux(model: &StarModel, k: usize) -> JFluxOrder1 {
    if k + 1 < model.nz {
        // `shift_p1(s% i_rot(k+1))`.
        let mut out = jflux_var(
            model.aux.i_rot[k + 1],
            I_LNR_P1,
            model.aux.d_i_rot_dlnr[k + 1],
        );
        out.d1[I_W_DIV_WC_P1] = model.aux.d_i_rot_dw_div_wc[k + 1];
        out
    } else {
        JFluxOrder1::default()
    }
}

fn wrap_omega_00_jflux(
    model: &StarModel,
    k: usize,
    i_rot00: JFluxOrder1,
) -> JFluxOrder1 {
    let jrot_00 = jflux_var(model.j_rot[k], I_JROT_00, 1.0);
    jrot_00 / i_rot00
}

fn wrap_omega_p1_jflux(
    model: &StarModel,
    k: usize,
    i_rotp1: JFluxOrder1,
) -> JFluxOrder1 {
    if k + 1 < model.nz {
        let jrot_p1 = jflux_var(model.j_rot[k + 1], I_JROT_P1, 1.0);
        jrot_p1 / i_rotp1
    } else {
        JFluxOrder1::default()
    }
}

/// Evaluates explicit torque sources (`other_torque`, `binary_other_torque`) and
/// the automatic-differentiated specific angular momentum fluxes `j_flux(1:nz)`
/// (`compute_j_fluxes_and_extra_jdot` in
/// `star/private/hydro_rotation.f90:808-872`).
///
/// Zeroes `model.aux.am_nu_omega` when `am_d_mix_factor == 0.0`, clears and
/// populates `model.aux.extra_jdot` via active torque hooks, and returns
/// `j_flux[0..nz]` with `j_flux[nz - 1] = 0.0`.
///
/// # Errors
/// Returns [`StarError`] if model arrays are shorter than `model.nz` or if
/// `other_torque` / `binary_other_torque` returns an error.
pub fn compute_j_fluxes_and_extra_jdot(
    model: &mut StarModel,
    extras: &mut dyn StarExtras,
) -> Result<Vec<JFluxOrder1>, StarError> {
    let nz = model.nz;
    if nz == 0 {
        return Ok(Vec::new());
    }
    if model.r.len() < nz
        || model.rho.len() < nz
        || model.dm.len() < nz
        || model.j_rot.len() < nz
        || model.aux.i_rot.len() < nz
        || model.aux.d_i_rot_dlnr.len() < nz
    {
        return Err(StarError::InvalidInput(format!(
            "compute_j_fluxes_and_extra_jdot: arrays shorter than nz={nz} \
             (star/private/hydro_rotation.f90:808-872)"
        )));
    }
    model.aux.am_nu_omega.resize(nz, 0.0);
    model.aux.extra_jdot.resize(nz, 0.0);

    if model.controls.mix_wind.am_d_mix_factor == 0.0 {
        model.aux.am_nu_omega[..nz].fill(0.0);
    }

    model.aux.extra_jdot[..nz].fill(0.0);
    if model.controls.use_other_torque {
        if let Err(err) = extras.apply_other_torque(model) {
            maybe_report_ierr(model.controls.output.report_ierr, &err);
            return Err(err);
        }
    }
    if let Some(hook) = model.aux.binary_other_torque.clone() {
        if let Err(err) = hook.apply(model) {
            maybe_report_ierr(model.controls.output.report_ierr, &err);
            return Err(err);
        }
    }

    let pi2_div4 = spyres_math::pow2(PI) / 4.0;
    let mut j_flux = vec![JFluxOrder1::default(); nz];
    for k in 0..(nz - 1) {
        let r00 = wrap_r_00_jflux(model, k);
        let rp1 = wrap_r_p1_jflux(model, k);
        let rho00 = wrap_d_00_jflux(model, k);

        let i_rot00 = wrap_i_rot_00_jflux(model, k);
        let i_rotp1 = wrap_i_rot_p1_jflux(model, k);

        let omega00 = wrap_omega_00_jflux(model, k, i_rot00);
        let omegap1 = wrap_omega_p1_jflux(model, k, i_rotp1);

        // Upstream `real * auto_diff` (`(-pi2_div4) * pow4(r00+rp1)`,
        // `star/private/hydro_rotation.f90:859`) scales derivatives by
        // `-pi2_div4` directly rather than running `DualOrder1 * DualOrder1`,
        // preserving signed `-0.0` on `jf_d_jr00` when `am_nu_omega == 0`
        // (#1577).
        let part1 = (-pi2_div4 * (r00 + rp1).pow4())
            * rho00.pow2()
            * (i_rot00 + i_rotp1)
            * (model.aux.am_nu_omega[k] + model.aux.am_nu_omega[k + 1]);
        j_flux[k] = part1 * (omega00 - omegap1) / model.dm[k];
    }
    j_flux[nz - 1] = JFluxOrder1::default();
    Ok(j_flux)
}

/// `j_flux(k)` in the 33-slot layout of `auto_diff_real_star_order1`
/// (`star/private/auto_diff_support.f90`): the standard partials through
/// [`crate::solver::auto_diff_unwired::star24_to_star33`] and the
/// `j_rot_00`/`j_rot_p1` partials into their slots. Forward-mode partials
/// are computed slot by slot, so the values are those of an evaluation in
/// the 33-slot type.
#[must_use]
pub fn jflux_to_star33(
    j: &JFluxOrder1,
) -> spyres_autodiff::AutoDiffRealStarOrder1 {
    use crate::solver::auto_diff_unwired::{
        star24_to_star33, I33_JROT_00, I33_JROT_P1,
    };
    let mut d1 = [0.0_f64; NUM_STAR_AD_VARS];
    d1.copy_from_slice(&j.d1[..NUM_STAR_AD_VARS]);
    let mut out =
        star24_to_star33(&crate::state::star_ad::StarAdOrder1::new(j.val, d1));
    out.d1[I33_JROT_00] = j.d1[I_JROT_00];
    out.d1[I33_JROT_P1] = j.d1[I_JROT_P1];
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};
    use crate::inlist::runner::DefaultStarExtras;

    #[test]
    fn smoke_compute_j_fluxes_and_extra_jdot() {
        let mut model = StarModel::new(
            3,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.am_d_mix_factor = 1.0;
        }).unwrap();
        model.r = vec![3.0e10, 2.0e10, 1.0e10];
        model.rho = vec![1.0e-3, 1.0e-2, 1.0e-1];
        model.dm = vec![1.0e30, 1.0e30, 1.0e30];
        model.aux.i_rot = vec![6.0e20, 3.0e20, 1.0e20];
        model.aux.d_i_rot_dlnr = vec![1.2e21, 6.0e20, 2.0e20];
        model.j_rot = vec![6.0e15, 6.0e15, 3.0e15];
        model.aux.am_nu_omega = vec![1.0e12, 2.0e12, 1.0e12];

        let mut extras = DefaultStarExtras;
        let jf =
            compute_j_fluxes_and_extra_jdot(&mut model, &mut extras).unwrap();
        assert_eq!(jf.len(), 3);
        assert!(jf[0].val > 0.0);
        assert!(jf[0].d1[I_JROT_00] < 0.0);
        assert!(jf[0].d1[I_JROT_P1] > 0.0);
        assert_eq!(jf[2], JFluxOrder1::default());

        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.am_d_mix_factor = 0.0;
        }).unwrap();
        let jf_zero =
            compute_j_fluxes_and_extra_jdot(&mut model, &mut extras).unwrap();
        assert_eq!(jf_zero[0].val, 0.0);
        assert!(model.aux.am_nu_omega.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_1577_j_fluxes_zero_viscosity_preserves_signed_zero_jf_d_jr00() {
        let mut model = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        model.override_controls_with("test", "test setup", |ctl_mut| {
            ctl_mut.mix_wind.am_d_mix_factor = 0.0;
        }).unwrap();
        model.r = vec![3.0e10, 2.0e10];
        model.rho = vec![1.0e-3, 1.0e-2];
        model.dm = vec![1.0e30, 1.0e30];
        model.aux.i_rot = vec![1.0e20, 1.0e20];
        model.aux.d_i_rot_dlnr = vec![2.0e20, 2.0e20];
        model.aux.am_nu_omega = vec![1.0e12, 1.0e12];

        let mut extras = DefaultStarExtras;
        // omega00 > omegap1 -> val = -0.0 and d1[I_JROT_00] = -0.0
        model.j_rot = vec![2.0e15, 1.0e15];
        let jf_pos_diff =
            compute_j_fluxes_and_extra_jdot(&mut model, &mut extras).unwrap();
        assert_eq!(jf_pos_diff[0].val.to_bits(), (-0.0_f64).to_bits());
        assert_eq!(
            jf_pos_diff[0].d1[I_JROT_00].to_bits(),
            (-0.0_f64).to_bits()
        );

        // omega00 < omegap1 -> val = +0.0 and d1[I_JROT_00] = +0.0
        model.j_rot = vec![1.0e15, 2.0e15];
        let jf_neg_diff =
            compute_j_fluxes_and_extra_jdot(&mut model, &mut extras).unwrap();
        assert_eq!(jf_neg_diff[0].val.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            jf_neg_diff[0].d1[I_JROT_00].to_bits(),
            0.0_f64.to_bits()
        );
    }
}
