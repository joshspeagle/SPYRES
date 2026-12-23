// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `binary/private/binary_ce.f90` (`CE_init`,
//! `CE_rlo_mdot`, `CE_binary_evolve_step`, `CE_binary_finish_step`).

use spyres_autodiff::f_min_mesa;
use spyres_const::{AVO, EV2ERG, MSUN, SECYER, STANDARD_CGRAV};
use spyres_interp1d::{interp_pm, interp_value, CubicCoeffs};
use spyres_math::{exp, log};
use spyres_star::{
    center_avg_x_by_name, surface_avg_x_by_name, StarError, StarModel,
};

use crate::inlist::controls::BinaryInlistControls;
use crate::physics::orbit::eval_rlobe;
use crate::step::extras::{BinaryExtras, BinaryExtrasAction};
use crate::system::jdot::star_photosphere_radius_cm;
use crate::system::system::{BinaryCompanion, BinarySystem};

/// Common-envelope controls from `binary/defaults/binary_controls.defaults:1265-1443`
/// and `use_other_CE_*` dispatch flags.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct BinaryCeControls {
    /// Common-envelope orbital efficiency $\alpha_{\mathrm{CE}}$ (`CE_alpha`, default `1.0`).
    pub ce_alpha: f64,
    /// Common-envelope thermal efficiency $\alpha_{\mathrm{th}}$ (`CE_alpha_th`, default `1.0`).
    pub ce_alpha_th: f64,
    /// Core-energy efficiency $\alpha_{\mathrm{core}}$ (`CE_alpha_core`, default `0.0`).
    pub ce_alpha_core: f64,
    /// Maximum imposed CE mass-loss rate in $M_\odot\,\mathrm{yr}^{-1}$ (`CE_mass_loss_rate_high`, default `1e-1`).
    pub ce_mass_loss_rate_high: f64,
    /// Minimum imposed CE mass-loss rate in $M_\odot\,\mathrm{yr}^{-1}$ (`CE_mass_loss_rate_low`, default `1e-6`).
    pub ce_mass_loss_rate_low: f64,
    /// Relative Roche-lobe detachment threshold (`CE_rel_rlo_for_detachment`, default `0.02`).
    pub ce_rel_rlo_for_detachment: f64,
    /// Years spent detached before terminating CE (`CE_years_detached_to_terminate`, default `0.1`).
    pub ce_years_detached_to_terminate: f64,
    /// Abundance difference threshold terminating CE (`CE_xa_diff_to_terminate`, default `0.01`).
    pub ce_xa_diff_to_terminate: f64,
    /// Terminate when stripped core overflows its Roche lobe (`CE_terminate_when_core_overflows`, default `true`).
    pub ce_terminate_when_core_overflows: bool,
    /// Minimum orbital period in minutes during CE (`CE_min_period_in_minutes`, default `5.0`).
    pub ce_min_period_in_minutes: f64,
    /// Recombination energy weight for H II -> H I (`CE_energy_factor_HII_toHI`, default `1.0`).
    pub ce_energy_factor_hii_to_hi: f64,
    /// Recombination energy weight for He II -> He I (`CE_energy_factor_HeII_toHeI`, default `1.0`).
    pub ce_energy_factor_heii_to_hei: f64,
    /// Recombination energy weight for He III -> He II (`CE_energy_factor_HeIII_toHeII`, default `1.0`).
    pub ce_energy_factor_heiii_to_heii: f64,
    /// Molecular hydrogen dissociation energy weight (`CE_energy_factor_H2`, default `0.0`).
    pub ce_energy_factor_h2: f64,
    /// Prescribed envelope structure parameter $\lambda_{\mathrm{CE}}$ when $> 0$ (`CE_fixed_lambda`, default `-1.0`).
    pub ce_fixed_lambda: f64,
    /// Dispatch `other_CE_init` hook (`use_other_CE_init`).
    pub use_other_ce_init: bool,
    /// Dispatch `other_CE_rlo_mdot` hook (`use_other_CE_rlo_mdot`).
    pub use_other_ce_rlo_mdot: bool,
    /// Dispatch `other_CE_binary_evolve_step` hook (`use_other_CE_binary_evolve_step`).
    pub use_other_ce_binary_evolve_step: bool,
    /// Dispatch `other_CE_binary_finish_step` hook (`use_other_CE_binary_finish_step`).
    pub use_other_ce_binary_finish_step: bool,
}

impl Default for BinaryCeControls {
    fn default() -> Self {
        Self {
            ce_alpha: 1.0,
            ce_alpha_th: 1.0,
            ce_alpha_core: 0.0,
            ce_mass_loss_rate_high: 1.0e-1,
            ce_mass_loss_rate_low: 1.0e-6,
            ce_rel_rlo_for_detachment: 0.02,
            ce_years_detached_to_terminate: 1.0e-1,
            ce_xa_diff_to_terminate: 0.01,
            ce_terminate_when_core_overflows: true,
            ce_min_period_in_minutes: 5.0,
            ce_energy_factor_hii_to_hi: 1.0,
            ce_energy_factor_heii_to_hei: 1.0,
            ce_energy_factor_heiii_to_heii: 1.0,
            ce_energy_factor_h2: 0.0,
            ce_fixed_lambda: -1.0,
            use_other_ce_init: false,
            use_other_ce_rlo_mdot: false,
            use_other_ce_binary_evolve_step: false,
            use_other_ce_binary_finish_step: false,
        }
    }
}

/// Persistent common-envelope runtime state stored on `binary_info`
/// (`binary/public/binary_data.inc` + `binary/private/binary_ce.f90`).
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct BinaryCeState {
    /// Whether `CE_init` has initialized CE interpolants (`CE_init`).
    pub ce_init: bool,
    /// Whether donor switching is frozen during CE (`keep_donor_fixed`).
    pub keep_donor_fixed: bool,
    /// Number of CE events undergone by star 1 (`CE_num1`).
    pub ce_num1: usize,
    /// Number of CE events undergone by star 2 (`CE_num2`).
    pub ce_num2: usize,
    /// Binding energy recorded when star 1 is donor (`CE_Ebind1`, erg).
    pub ce_ebind1: f64,
    /// Binding energy recorded when star 2 is donor (`CE_Ebind2`, erg).
    pub ce_ebind2: f64,
    /// Envelope structure parameter $\lambda_{\mathrm{CE},1}$ (`CE_lambda1`).
    pub ce_lambda1: f64,
    /// Envelope structure parameter $\lambda_{\mathrm{CE},2}$ (`CE_lambda2`).
    pub ce_lambda2: f64,
    /// Cumulative years spent detached during active CE (`CE_years_detached`, yr).
    pub ce_years_detached: f64,
    /// Donor radius at CE onset (`CE_initial_radius`, cm).
    pub ce_initial_radius: f64,
    /// Separation at CE onset (`CE_initial_separation`, cm).
    pub ce_initial_separation: f64,
    /// Donor mass at CE onset (`CE_initial_Mdonor`, g).
    pub ce_initial_mdonor: f64,
    /// Accretor mass at CE onset (`CE_initial_Maccretor`, g).
    pub ce_initial_maccretor: f64,
    /// Donor stellar age at CE onset (`CE_initial_age`, yr).
    pub ce_initial_age: f64,
    /// Donor model number at CE onset (`CE_initial_model_number`).
    pub ce_initial_model_number: usize,
    /// Binary age at CE onset (`CE_b_initial_age`, yr).
    pub ce_b_initial_age: f64,
    /// Binary model number at CE onset (`CE_b_initial_model_number`).
    pub ce_b_initial_model_number: usize,
    /// Number of zones in stored CE profiles (`CE_nz`).
    pub ce_nz: usize,
    /// Donor mass grid $m(k)$ at CE onset (`CE_m`, g).
    pub ce_m: Vec<f64>,
    /// Steffen spline coefficients for $\exp(\ln s)$ (`CE_entropy`).
    pub ce_entropy: Vec<CubicCoeffs>,
    /// Steffen spline coefficients for inward-cumulative internal energy (`CE_U_in`, erg).
    pub ce_u_in: Vec<CubicCoeffs>,
    /// Steffen spline coefficients for outward-cumulative internal energy (`CE_U_out`, erg).
    pub ce_u_out: Vec<CubicCoeffs>,
    /// Steffen spline coefficients for inward-cumulative gravitational energy (`CE_Omega_in`, erg).
    pub ce_omega_in: Vec<CubicCoeffs>,
    /// Steffen spline coefficients for outward-cumulative gravitational energy (`CE_Omega_out`, erg).
    pub ce_omega_out: Vec<CubicCoeffs>,
}

/// Optional `other_CE_*` callbacks matching `binary_def`'s `other_CE_*` procedure pointers.
pub trait BinaryCeOtherHooks {
    /// Custom `other_CE_init` (`binary_ce.f90:59-62`).
    fn other_ce_init(
        &mut self,
        _sys: &mut BinarySystem,
        _ce: &mut BinaryCeState,
        _restart: bool,
    ) -> Result<(), StarError> {
        Ok(())
    }
    /// Custom `other_CE_rlo_mdot` (`binary_ce.f90:211-214`).
    fn other_ce_rlo_mdot(
        &mut self,
        _sys: &mut BinarySystem,
    ) -> Result<f64, StarError> {
        Ok(-1.0e-99)
    }
    /// Custom `other_CE_binary_evolve_step` (`binary_ce.f90:238-241`).
    fn other_ce_binary_evolve_step(
        &mut self,
        _sys: &mut BinarySystem,
        _ce: &mut BinaryCeState,
    ) -> BinaryExtrasAction {
        BinaryExtrasAction::KeepGoing
    }
    /// Custom `other_CE_binary_finish_step` (`binary_ce.f90:338-341`).
    fn other_ce_binary_finish_step(
        &mut self,
        _sys: &mut BinarySystem,
        _ce: &mut BinaryCeState,
    ) -> BinaryExtrasAction {
        BinaryExtrasAction::KeepGoing
    }
}

/// Initializes a common-envelope phase on `sys` and `ce`, computing adjusted
/// recombination/dissociation internal energy and outward/inward cumulative
/// energy Steffen splines (`CE_init`, `binary/private/binary_ce.f90:35-198`).
///
/// Upstream preserves hardcoded ionization fractions (`frac_HI = 0`,
/// `frac_HeI = 0`, `avg_charge_He = 2`) at `:106-117` and checks `op_err` after
/// all five `interp_pm` calls (`:185-194`); here all five spline calls are
/// checked cleanly via [`interp_pm`].
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `donor` arrays have inconsistent
/// length, `adjusted_energy(k)` lies outside `[0, energy(k)]` (`:131-135`),
/// or `interp_pm` fails (`:190-194`).
pub fn ce_init(
    sys: &mut BinarySystem,
    ce_ctrl: &BinaryCeControls,
    ce: &mut BinaryCeState,
    restart: bool,
    other: Option<&mut dyn BinaryCeOtherHooks>,
) -> Result<(), StarError> {
    if ce_ctrl.use_other_ce_init {
        if let Some(hook) = other {
            return hook.other_ce_init(sys, ce, restart);
        }
        return Ok(());
    }

    sys.donor.with_internal_controls_diff(
        "binary_ce:ce_init:donor_disable_mix_nuc",
        "binary/private/binary_ce.f90:65-75",
        |c| {
            c.mix_factor = 0.0;
            c.dxdt_nuc_factor = 0.0;
        },
    );
    if sys.point_mass_i == 0 {
        if let BinaryCompanion::Star(ref mut acc) = sys.companion {
            acc.with_internal_controls_diff(
                "binary_ce:ce_init:acc_disable_mix_nuc",
                "binary/private/binary_ce.f90:65-75",
                |c| {
                    c.mix_factor = 0.0;
                    c.dxdt_nuc_factor = 0.0;
                },
            );
        }
    }

    if sys.donor_i == 1 {
        ce.ce_num1 += 1;
    } else {
        ce.ce_num2 += 1;
    }

    // `binary/private/binary_ce.f90:79`: `b% keep_donor_fixed` is the
    // `&binary_controls` value the donor switch reads.
    sys.sync_internal_binary_control_bool(
        "binary_ce:keep_donor_fixed:l79",
        "binary/private/binary_ce.f90:79",
        "keep_donor_fixed",
        true,
        |c| c.keep_donor_fixed,
        |c, v| c.keep_donor_fixed = v,
    );
    ce.keep_donor_fixed = true;
    ce.ce_init = true;

    if !restart {
        ce.ce_years_detached = 0.0;
        let s: &StarModel = &sys.donor;
        let nz = s.nz;
        if nz < 2
            || s.xh_mass.len() < nz
            || s.yhe_mass.len() < nz
            || s.energy.len() < nz
            || s.ln_s.len() < nz
            || s.m.len() < nz
            || s.dm.len() < nz
            || s.dm_bar.len() < nz
            || s.r.len() < nz
        {
            return Err(StarError::InvalidInput(format!(
                "CE_init: donor array lengths insufficient for nz={nz}"
            )));
        }

        let mut adjusted_energy = vec![0.0_f64; nz];
        for k in 0..nz {
            let frac_hi = 0.0_f64;
            let frac_hii = 1.0 - frac_hi;
            let frac_hei = 0.0_f64;
            let avg_charge_he = 2.0_f64;
            let frac_heii = 2.0 - 2.0 * frac_hei - avg_charge_he;
            let frac_heiii = 1.0 - frac_heii - frac_hei;

            let rec_energy_hii_to_hi =
                AVO * 13.59843449 * frac_hii * EV2ERG * s.xh_mass[k];
            let diss_energy_h2 = AVO * 4.52 / 2.0 * EV2ERG * s.xh_mass[k];
            let rec_energy_heii_to_hei = AVO
                * 24.58738880
                * (frac_heii + frac_heiii)
                * EV2ERG
                * s.yhe_mass[k]
                / 4.0;
            let rec_energy_heiii_to_heii =
                AVO * 54.4177650 * frac_heiii * EV2ERG * s.yhe_mass[k] / 4.0;

            adjusted_energy[k] = s.energy[k]
                - (1.0 - ce_ctrl.ce_energy_factor_hii_to_hi)
                    * rec_energy_hii_to_hi
                - (1.0 - ce_ctrl.ce_energy_factor_heii_to_hei)
                    * rec_energy_heii_to_hei
                - (1.0 - ce_ctrl.ce_energy_factor_heiii_to_heii)
                    * rec_energy_heiii_to_heii
                - (1.0 - ce_ctrl.ce_energy_factor_h2) * diss_energy_h2;

            if adjusted_energy[k] < 0.0 || adjusted_energy[k] > s.energy[k] {
                return Err(StarError::InvalidInput(format!(
                    "CE_init: Error when computing adjusted energy at k={}: \
                     s%energy={} adjusted_energy={}",
                    k + 1,
                    s.energy[k],
                    adjusted_energy[k]
                )));
            }
        }

        let ce_m = s.m[..nz].to_vec();
        let mut entropy_vals = vec![0.0_f64; nz];
        for k in 0..nz {
            entropy_vals[k] = exp(s.ln_s[k]);
        }

        let mut u_out_vals = vec![0.0_f64; nz];
        let mut omega_out_vals = vec![0.0_f64; nz];
        u_out_vals[0] = adjusted_energy[0] * s.dm[0];
        omega_out_vals[0] = -STANDARD_CGRAV * s.m[0] * s.dm_bar[0] / s.r[0];
        for k in 1..nz {
            u_out_vals[k] = u_out_vals[k - 1] + adjusted_energy[k] * s.dm[k];
            omega_out_vals[k] = omega_out_vals[k - 1]
                - STANDARD_CGRAV * s.m[k] * s.dm_bar[k] / s.r[k];
        }

        let mut u_in_vals = vec![0.0_f64; nz];
        let mut omega_in_vals = vec![0.0_f64; nz];
        u_in_vals[nz - 1] = adjusted_energy[nz - 1] * s.dm[nz - 1];
        omega_in_vals[nz - 1] =
            -STANDARD_CGRAV * s.m[nz - 1] * s.dm_bar[nz - 1] / s.r[nz - 1];
        for k in (0..(nz - 1)).rev() {
            u_in_vals[k] = u_in_vals[k + 1] + adjusted_energy[k] * s.dm[k];
            omega_in_vals[k] = omega_in_vals[k + 1]
                - STANDARD_CGRAV * s.m[k] * s.dm_bar[k] / s.r[k];
        }

        ce.ce_initial_radius = star_photosphere_radius_cm(s)?;
        ce.ce_initial_separation = sys.separation;
        ce.ce_initial_mdonor = sys.donor.mstar;
        ce.ce_initial_maccretor = sys.accretor_mass_g();
        ce.ce_initial_age = s.star_age;
        ce.ce_initial_model_number = s.model_number;
        ce.ce_b_initial_age = sys.binary_age_yr;
        ce.ce_b_initial_model_number = sys.model_number;
        ce.ce_nz = nz;

        let map_interp_err =
            |label: &str, e: spyres_interp1d::Interp1dError| {
                StarError::InvalidInput(format!(
                    "CE_init: Error while creating {label} interpolant: {e}"
                ))
            };
        ce.ce_entropy = interp_pm(&ce_m, &entropy_vals)
            .map_err(|e| map_interp_err("entropy", e))?;
        ce.ce_u_in = interp_pm(&ce_m, &u_in_vals)
            .map_err(|e| map_interp_err("U_in", e))?;
        ce.ce_u_out = interp_pm(&ce_m, &u_out_vals)
            .map_err(|e| map_interp_err("U_out", e))?;
        ce.ce_omega_in = interp_pm(&ce_m, &omega_in_vals)
            .map_err(|e| map_interp_err("Omega_in", e))?;
        ce.ce_omega_out = interp_pm(&ce_m, &omega_out_vals)
            .map_err(|e| map_interp_err("Omega_out", e))?;
        ce.ce_m = ce_m;
    }

    Ok(())
}

/// Computes the imposed common-envelope Roche-lobe mass-loss rate
/// $\dot{M}_{\mathrm{CE}}$ ($\mathrm{g\,s^{-1}}$)
/// (`CE_rlo_mdot`, `binary/private/binary_ce.f90:200-227`).
///
/// # Errors
/// Propagates hook errors or missing donor photosphere radius errors.
pub fn ce_rlo_mdot(
    sys: &mut BinarySystem,
    ce_ctrl: &BinaryCeControls,
    other: Option<&mut dyn BinaryCeOtherHooks>,
) -> Result<f64, StarError> {
    if ce_ctrl.use_other_ce_rlo_mdot {
        if let Some(hook) = other {
            return hook.other_ce_rlo_mdot(sys);
        }
        return Ok(-1.0e-99);
    }

    let r_d = star_photosphere_radius_cm(&sys.donor)?;
    let rl_d = sys.rl[0];
    let exp_factor =
        -log(ce_ctrl.ce_mass_loss_rate_low / ce_ctrl.ce_mass_loss_rate_high);
    if r_d - rl_d > 0.0 {
        Ok(-MSUN / SECYER * ce_ctrl.ce_mass_loss_rate_high)
    } else if r_d - rl_d < -ce_ctrl.ce_rel_rlo_for_detachment * rl_d {
        Ok(-MSUN / SECYER * ce_ctrl.ce_mass_loss_rate_low)
    } else {
        Ok(-MSUN / SECYER
            * ce_ctrl.ce_mass_loss_rate_high
            * exp(exp_factor * (r_d - rl_d)
                / (rl_d * ce_ctrl.ce_rel_rlo_for_detachment)))
    }
}

/// Advances the common-envelope orbit and binding energy for one accepted
/// stellar step (`CE_binary_evolve_step`,
/// `binary/private/binary_ce.f90:229-328`).
///
/// Upstream evaluates `Ecore` and `Ecore_i` at `:262-272` without adding a
/// `CE_alpha_core` term to `Ebind` (`:273`); that formula is preserved verbatim.
///
/// # Errors
/// Returns [`StarError`] if spline evaluation or separation update fails.
pub fn ce_binary_evolve_step(
    sys: &mut BinarySystem,
    ce_ctrl: &BinaryCeControls,
    ce: &mut BinaryCeState,
    other: Option<&mut dyn BinaryCeOtherHooks>,
) -> Result<BinaryExtrasAction, StarError> {
    if ce_ctrl.use_other_ce_binary_evolve_step {
        if let Some(hook) = other {
            return Ok(hook.other_ce_binary_evolve_step(sys, ce));
        }
        return Ok(BinaryExtrasAction::KeepGoing);
    }

    let d_idx = usize::from(sys.donor_i != 1);
    let a_idx = 1 - d_idx;
    sys.last_mdot.mdot_system_wind[d_idx] =
        sys.donor.mstar_dot - sys.mtransfer_rate;
    sys.last_mdot.mdot_system_wind[a_idx] = if sys.point_mass_i == 0 {
        match &sys.companion {
            BinaryCompanion::Star(acc) => acc.mstar_dot,
            BinaryCompanion::PointMass { .. } => 0.0,
        }
    } else {
        0.0
    };
    sys.jdot = 0.0;
    sys.last_jdot.jdot_mb = 0.0;
    sys.last_jdot.jdot_gr = 0.0;
    sys.last_jdot.jdot_ml = 0.0;
    sys.last_jdot.jdot_missing_wind = 0.0;
    sys.last_jdot.jdot_extra = 0.0;
    sys.last_jdot.jdot_ls = 0.0;
    sys.last_jdot.jdot_total = 0.0;

    let m0 = sys.donor.m[0];
    let (lambda, ebind) = if ce_ctrl.ce_fixed_lambda < 0.0 {
        let mut ecore = 0.0_f64;
        for k in 0..sys.donor.nz {
            ecore += sys.donor.energy[k] * sys.donor.dm[k]
                - STANDARD_CGRAV * sys.donor.m[k] * sys.donor.dm_bar[k]
                    / sys.donor.r[k];
        }
        let map_val_err = |label: &str, e: spyres_interp1d::Interp1dError| {
            StarError::InvalidInput(format!(
                "CE_binary_evolve_step: {label} interp_value failed: {e}"
            ))
        };
        let u_removed = interp_value(&ce.ce_m, &ce.ce_u_out, m0)
            .map_err(|e| map_val_err("U_out", e))?;
        let omega_removed = interp_value(&ce.ce_m, &ce.ce_omega_out, m0)
            .map_err(|e| map_val_err("Omega_out", e))?;
        let u_inold = interp_value(&ce.ce_m, &ce.ce_u_in, m0)
            .map_err(|e| map_val_err("U_in", e))?;
        let omega_inold = interp_value(&ce.ce_m, &ce.ce_omega_in, m0)
            .map_err(|e| map_val_err("Omega_in", e))?;
        let ecore_i = u_inold + omega_inold;
        let _ = ecore_i;
        let _ = ecore;
        let ebind_val = ce_ctrl.ce_alpha_th * u_removed + omega_removed;
        let lambda_val = -(STANDARD_CGRAV
            * ce.ce_initial_mdonor
            * (ce.ce_initial_mdonor - m0))
            / (ebind_val * ce.ce_initial_radius);
        (lambda_val, ebind_val)
    } else {
        let lambda_val = ce_ctrl.ce_fixed_lambda;
        let ebind_val = -(STANDARD_CGRAV
            * ce.ce_initial_mdonor
            * (ce.ce_initial_mdonor - m0))
            / (lambda_val * ce.ce_initial_radius);
        (lambda_val, ebind_val)
    };

    if sys.donor_i == 1 {
        ce.ce_ebind1 = ebind;
        ce.ce_lambda1 = lambda;
    } else {
        ce.ce_ebind2 = ebind;
        ce.ce_lambda2 = lambda;
    }

    let initial_eorb =
        -STANDARD_CGRAV * ce.ce_initial_mdonor * ce.ce_initial_maccretor
            / (2.0 * ce.ce_initial_separation);
    let separation =
        -ce_ctrl.ce_alpha * STANDARD_CGRAV * m0 * ce.ce_initial_maccretor
            / (2.0 * (ebind + ce_ctrl.ce_alpha * initial_eorb));

    let masses = sys.star_masses_g();
    sys.star_b_m_g[d_idx] = sys.donor.mstar;
    if sys.point_mass_i == 0 {
        sys.star_b_m_g[a_idx] = masses[a_idx];
    }
    sys.star_b_r_cm[0] = if sys.point_mass_i == 1 {
        0.0
    } else {
        let s1 = sys
            .star_ref(1)
            .ok_or_else(|| StarError::InvalidInput("missing star 1".into()))?;
        star_photosphere_radius_cm(s1)?
    };
    sys.star_b_r_cm[1] = if sys.point_mass_i == 2 {
        0.0
    } else {
        let s2 = sys
            .star_ref(2)
            .ok_or_else(|| StarError::InvalidInput("missing star 2".into()))?;
        star_photosphere_radius_cm(s2)?
    };

    let target_sep = f_min_mesa(ce.ce_initial_separation, separation);
    sys.set_separation_eccentricity(target_sep, sys.eccentricity)?;

    sys.model_number += 1;
    let time_step_yr = sys.donor.dt / SECYER;
    sys.binary_age_yr += time_step_yr;

    let r_d = sys.star_b_r_cm[d_idx];
    let rl_d = sys.rl[0];
    if r_d - rl_d < 0.0 {
        ce.ce_years_detached += time_step_yr;
    } else {
        ce.ce_years_detached = 0.0;
    }

    Ok(BinaryExtrasAction::KeepGoing)
}

/// Evaluates common-envelope detachment and termination conditions after a step
/// (`CE_binary_finish_step`, `binary/private/binary_ce.f90:330-408`).
///
/// # Errors
/// Returns [`StarError`] if donor/accretor abundances or radii cannot be read.
pub fn ce_binary_finish_step(
    sys: &mut BinarySystem,
    ce_ctrl: &BinaryCeControls,
    ce: &mut BinaryCeState,
    other: Option<&mut dyn BinaryCeOtherHooks>,
) -> Result<BinaryExtrasAction, StarError> {
    if ce_ctrl.use_other_ce_binary_finish_step {
        if let Some(hook) = other {
            return Ok(hook.other_ce_binary_finish_step(sys, ce));
        }
        return Ok(BinaryExtrasAction::KeepGoing);
    }

    let r_d = star_photosphere_radius_cm(&sys.donor)?;
    let rl_d = sys.rl[0];
    let mut terminate_ce = false;
    if (r_d - rl_d) / (rl_d * ce_ctrl.ce_rel_rlo_for_detachment) < -1.0
        || ce.ce_years_detached > ce_ctrl.ce_years_detached_to_terminate
    {
        terminate_ce = true;
    }

    if terminate_ce {
        sys.ce_flag = false;
        sys.mtransfer_rate = 0.0;
        sys.donor.with_internal_controls_diff(
            "binary_ce:ce_step:donor_restore_mix_nuc",
            "binary/private/binary_ce.f90:352-363",
            |c| {
                c.mix_factor = 1.0;
                c.dxdt_nuc_factor = 1.0;
            },
        );
        sys.donor.aux.step_hist.timestep_hold =
            i64::try_from(sys.donor.model_number).unwrap_or(i64::MAX);
        if sys.point_mass_i == 0 {
            if let BinaryCompanion::Star(ref mut acc) = sys.companion {
                acc.with_internal_controls_diff(
                    "binary_ce:ce_step:acc_restore_mix_nuc",
                    "binary/private/binary_ce.f90:352-363",
                    |c| {
                        c.mix_factor = 1.0;
                        c.dxdt_nuc_factor = 1.0;
                    },
                );
                acc.aux.step_hist.timestep_hold =
                    i64::try_from(acc.model_number).unwrap_or(i64::MAX);
            }
        }
        sys.sync_internal_binary_control_bool(
            "binary_ce:keep_donor_fixed:l364",
            "binary/private/binary_ce.f90:364",
            "keep_donor_fixed",
            false,
            |c| c.keep_donor_fixed,
            |c, v| c.keep_donor_fixed = v,
        );
        ce.keep_donor_fixed = false;
    }

    let center_h1 = center_avg_x_by_name(&sys.donor, "h1")?;
    let surface_h1 = surface_avg_x_by_name(&sys.donor, "h1");
    let center_he4 = center_avg_x_by_name(&sys.donor, "he4")?;
    let surface_he4 = surface_avg_x_by_name(&sys.donor, "he4");
    let h_diff = (center_h1 - surface_h1).abs();
    let he_diff = (center_he4 - surface_he4).abs();
    if h_diff < ce_ctrl.ce_xa_diff_to_terminate
        && he_diff < ce_ctrl.ce_xa_diff_to_terminate
    {
        return Ok(BinaryExtrasAction::Terminate(String::from(
            "Central and surface abundances below CE_xa_diff_to_terminate",
        )));
    }

    if ce_ctrl.ce_terminate_when_core_overflows {
        let m_a = sys.accretor_mass_g();
        for k in 0..sys.donor.nz {
            let h_k = (center_h1 - sys.donor.xh_mass[k]).abs();
            let he_k = (center_he4 - sys.donor.yhe_mass[k]).abs();
            if h_k < ce_ctrl.ce_xa_diff_to_terminate
                && he_k < ce_ctrl.ce_xa_diff_to_terminate
            {
                let rlobe = eval_rlobe(sys.donor.m[k], m_a, sys.separation);
                if sys.donor.r[k] > rlobe {
                    return Ok(BinaryExtrasAction::Terminate(String::from(
                        "CE_terminate_when_core_overflows",
                    )));
                }
                break;
            }
        }
    }

    if sys.period < ce_ctrl.ce_min_period_in_minutes * 60.0 {
        return Ok(BinaryExtrasAction::Terminate(String::from(
            "Orbital period is below CE_min_period_in_minutes",
        )));
    }

    Ok(BinaryExtrasAction::KeepGoing)
}

impl From<&BinaryInlistControls> for BinaryCeControls {
    fn from(c: &BinaryInlistControls) -> Self {
        Self {
            ce_alpha: c.ce_alpha,
            ce_alpha_th: c.ce_alpha_th,
            ce_alpha_core: c.ce_alpha_core,
            ce_mass_loss_rate_high: c.ce_mass_loss_rate_high,
            ce_mass_loss_rate_low: c.ce_mass_loss_rate_low,
            ce_rel_rlo_for_detachment: c.ce_rel_rlo_for_detachment,
            ce_years_detached_to_terminate: c.ce_years_detached_to_terminate,
            ce_xa_diff_to_terminate: c.ce_xa_diff_to_terminate,
            ce_terminate_when_core_overflows: c
                .ce_terminate_when_core_overflows,
            ce_min_period_in_minutes: c.ce_min_period_in_minutes,
            ce_energy_factor_hii_to_hi: c.ce_energy_factor_hii_tohi,
            ce_energy_factor_heii_to_hei: c.ce_energy_factor_heii_tohei,
            ce_energy_factor_heiii_to_heii: c.ce_energy_factor_heiii_toheii,
            ce_energy_factor_h2: c.ce_energy_factor_h2,
            ce_fixed_lambda: c.ce_fixed_lambda,
            use_other_ce_init: c.use_other_ce_init,
            use_other_ce_rlo_mdot: c.use_other_ce_rlo_mdot,
            use_other_ce_binary_evolve_step: c.use_other_ce_binary_evolve_step,
            use_other_ce_binary_finish_step: c.use_other_ce_binary_finish_step,
        }
    }
}

impl BinarySystem {
    /// `CE_init` on this binary's state `self.ce`
    /// (`binary/private/binary_ce.f90:35-198`).
    ///
    /// # Errors
    /// Propagates [`ce_init`] errors.
    pub(crate) fn run_ce_init(
        &mut self,
        restart: bool,
        extras: &mut dyn BinaryExtras,
    ) -> Result<(), StarError> {
        let ctrl = BinaryCeControls::from(self.controls.get());
        let mut ce = std::mem::take(&mut self.ce);
        let r = ce_init(self, &ctrl, &mut ce, restart, extras.ce_other_hooks());
        self.ce = ce;
        r
    }

    /// `CE_rlo_mdot` (`binary/private/binary_ce.f90:200-227`).
    ///
    /// # Errors
    /// Propagates [`ce_rlo_mdot`] errors.
    pub(crate) fn eval_ce_rlo_mdot(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<f64, StarError> {
        let ctrl = BinaryCeControls::from(self.controls.get());
        ce_rlo_mdot(self, &ctrl, extras.ce_other_hooks())
    }

    /// `CE_binary_evolve_step` (`binary/private/binary_ce.f90:229-328`).
    ///
    /// # Errors
    /// Propagates [`ce_binary_evolve_step`] errors.
    pub(crate) fn ce_evolve_step(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<BinaryExtrasAction, StarError> {
        let ctrl = BinaryCeControls::from(self.controls.get());
        let mut ce = std::mem::take(&mut self.ce);
        let r = ce_binary_evolve_step(
            self,
            &ctrl,
            &mut ce,
            extras.ce_other_hooks(),
        );
        self.ce = ce;
        r
    }

    /// `CE_binary_finish_step` (`binary/private/binary_ce.f90:330-408`).
    ///
    /// # Errors
    /// Propagates [`ce_binary_finish_step`] errors.
    pub(crate) fn ce_finish_step(
        &mut self,
        extras: &mut dyn BinaryExtras,
    ) -> Result<BinaryExtrasAction, StarError> {
        let ctrl = BinaryCeControls::from(self.controls.get());
        let mut ce = std::mem::take(&mut self.ce);
        let r = ce_binary_finish_step(
            self,
            &ctrl,
            &mut ce,
            extras.ce_other_hooks(),
        );
        self.ce = ce;
        r
    }
}

#[cfg(test)]
mod tests {
    use spyres_const::{MSUN, RSUN};
    use spyres_star::io::report::set_phot_info;
    use spyres_star::{load_zams_model, StarControls, StarJobControls};

    use super::{
        ce_binary_evolve_step, ce_binary_finish_step, ce_init, ce_rlo_mdot,
        BinaryCeControls, BinaryCeState,
    };
    use crate::step::extras::BinaryExtrasAction;
    use crate::system::system::BinarySystem;

    #[test]
    fn smoke_binary_ce_lifecycle() {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 8.0,
                zbase: 0.02,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        donor.dt = 1.0e7;

        let mut sys =
            BinarySystem::new_point_mass(donor, 1.4, 10.0, 0.0, false, 0.0);
        sys.separation = 180.0 * RSUN;
        sys.rl = [0.5 * sys.donor.r[0], 40.0 * RSUN];
        let _ = MSUN;

        let ce_ctrl = BinaryCeControls::default();
        let mut ce = BinaryCeState::default();
        ce_init(&mut sys, &ce_ctrl, &mut ce, false, None).unwrap();
        assert!(ce.ce_init);
        assert_eq!(ce.ce_num1, 1);

        let mdot = ce_rlo_mdot(&mut sys, &ce_ctrl, None).unwrap();
        assert!(mdot < 0.0);

        let act =
            ce_binary_evolve_step(&mut sys, &ce_ctrl, &mut ce, None).unwrap();
        assert_eq!(act, BinaryExtrasAction::KeepGoing);

        let fin =
            ce_binary_finish_step(&mut sys, &ce_ctrl, &mut ce, None).unwrap();
        assert!(matches!(
            fin,
            BinaryExtrasAction::KeepGoing | BinaryExtrasAction::Terminate(_)
        ));
    }

    #[test]
    fn ce_init_and_finish_step_assert_all_control_writes() {
        let mut donor = load_zams_model(
            StarControls {
                initial_mass: 8.0,
                zbase: 0.02,
                mix_factor: 0.5,
                dxdt_nuc_factor: 0.5,
                ..StarControls::default()
            },
            StarJobControls::default(),
        )
        .unwrap();
        set_phot_info(&mut donor);
        donor.dt = 1.0e7;
        let accretor = donor.clone();

        let bctrl = crate::inlist::controls::BinaryInlistControls {
            evolve_both_stars: true,
            m1_msun: donor.mstar / MSUN,
            m2_msun: accretor.mstar / MSUN,
            initial_period_in_days: 10.0,
            initial_eccentricity: 0.0,
            mdot_scheme: String::from("roche_lobe"),
            terminate_if_initial_overflow: false,
            keep_donor_fixed: false,
            ..crate::inlist::controls::BinaryInlistControls::default()
        };
        let mut sys =
            BinarySystem::from_controls_two_stars(donor, accretor, bctrl)
                .unwrap();
        sys.separation = 180.0 * RSUN;
        sys.rl = [0.5 * sys.donor.r[0], 40.0 * RSUN];
        assert!(!sys.controls.get().keep_donor_fixed);

        let ce_ctrl = BinaryCeControls::default();
        let mut ce = BinaryCeState::default();
        ce_init(&mut sys, &ce_ctrl, &mut ce, false, None).unwrap();
        assert_eq!(sys.donor.controls.mix_factor.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            sys.donor.controls.dxdt_nuc_factor.to_bits(),
            0.0_f64.to_bits()
        );
        let acc_after_init = sys.star_ref(2).unwrap();
        assert_eq!(
            acc_after_init.controls.dxdt_nuc_factor.to_bits(),
            0.0_f64.to_bits()
        );
        assert!(sys.controls.get().keep_donor_fixed);
        assert!(ce.keep_donor_fixed);

        sys.ce_flag = true;
        ce.ce_years_detached = ce_ctrl.ce_years_detached_to_terminate + 1.0;
        let _ =
            ce_binary_finish_step(&mut sys, &ce_ctrl, &mut ce, None).unwrap();
        assert_eq!(sys.donor.controls.mix_factor.to_bits(), 1.0_f64.to_bits());
        assert_eq!(
            sys.donor.controls.dxdt_nuc_factor.to_bits(),
            1.0_f64.to_bits()
        );
        let acc_after_fin = sys.star_ref(2).unwrap();
        assert_eq!(
            acc_after_fin.controls.dxdt_nuc_factor.to_bits(),
            1.0_f64.to_bits()
        );
        assert!(!sys.controls.get().keep_donor_fixed);
        assert!(!ce.keep_donor_fixed);
    }
}
