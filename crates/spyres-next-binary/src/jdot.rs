// SPDX-License-Identifier: GPL-3.0-or-later
//! Orbital angular-momentum loss kernels: gravitational radiation
//! (`jdot_gr`), mass loss (`jdot_ml`), magnetic braking (`jdot_mb`),
//! spin-orbit coupling (`jdot_ls`), and missing accretor wind torque
//! (`jdot_missing_wind`).
//!
//! On finite in-domain inputs, each kernel produces the same bits as the
//! frozen `spyres-binary::physics::jdot_tides` kernel (from MESA
//! `binary/private/binary_jdot.f90`). Masses are in `g`, radii and
//! separations in `cm`, periods and timesteps in `s`, mass-loss rates in
//! `g s^-1` (`<= 0` for system losses), angular momenta in `g cm^2 s^-1`, and
//! torques in `g cm^2 s^-2`.

use spyres_const::{
    CLIGHT, MSUN, ONE_THIRD, PI, PI4, RSUN, SECYER, STANDARD_CGRAV,
};
use spyres_math::{exp, pow, pow2, pow4, pow5};

use crate::orbit::BinaryOrbit;
use crate::{
    require_eccentricity, require_finite, require_non_negative,
    require_positive, BinaryKernelError,
};

/// System mass-loss rates (`g s^-1`, typically `<= 0`) and circumbinary
/// toroid radius parameter for `eval_jdot_ml`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassLossRates {
    /// Non-conservative mass-transfer loss from the donor's vicinity
    /// (`g s^-1`).
    pub mdot_sys_tr_donor: f64,
    /// Stellar wind loss escaping from the donor (`g s^-1`).
    pub mdot_sys_wind_donor: f64,
    /// Non-conservative mass-transfer loss from the accretor's vicinity
    /// (`g s^-1`).
    pub mdot_sys_tr_accretor: f64,
    /// Stellar wind loss escaping from the accretor (`g s^-1`).
    pub mdot_sys_wind_accretor: f64,
    /// Mass loss from a circumbinary coplanar toroid (`g s^-1`).
    pub mdot_sys_cct: f64,
    /// Dimensionless circumbinary toroid radius (`gamma_mt`).
    pub gamma_mt: f64,
}

/// Parameters for Rappaport, Verbunt & Joss (1983) magnetic braking with
/// optional Podsiadlowski et al. (2002) low-convective-envelope damping.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticBrakingParams {
    /// Star mass (`g`).
    pub m_star: f64,
    /// Star radius (`cm`).
    pub r_star: f64,
    /// Star Roche-lobe radius (`cm`).
    pub rl_star: f64,
    /// Orbital period (`s`).
    pub period: f64,
    /// Magnetic-braking index `gamma_mb` (dimensionless).
    pub gamma_mb: f64,
    /// Convective-envelope mass fraction `q_conv_env` (dimensionless).
    pub q_conv_env: f64,
    /// Whether to apply low-convective-envelope exponential damping.
    pub scale_for_low_qconv_env: bool,
    /// Damping mass-fraction scale (dimensionless; Podsiadlowski et al. 2002
    /// uses `0.02`).
    pub mass_frac_for_scale: f64,
}

/// Activation limits for Rappaport, Verbunt & Joss (1983) magnetic braking
/// (`binary/defaults/binary_controls.defaults:972-991`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MagneticBrakingLimits {
    /// Minimum convective-envelope mass fraction (`jdot_mb_min_qconv_env`).
    pub min_qconv_env: f64,
    /// Maximum convective-envelope mass fraction (`jdot_mb_max_qconv_env`).
    pub max_qconv_env: f64,
    /// Maximum convective-core mass fraction (`jdot_mb_max_qconv_core`).
    pub max_qconv_core: f64,
    /// Mass-coordinate threshold for the radiative-core check
    /// (`jdot_mb_qlim_for_check_rad_core`).
    pub qlim_for_check_rad_core: f64,
    /// Mass-coordinate threshold for the convective-envelope check
    /// (`jdot_mb_qlim_for_check_conv_env`).
    pub qlim_for_check_conv_env: f64,
}

impl Default for MagneticBrakingLimits {
    fn default() -> Self {
        Self {
            min_qconv_env: 1.0e-6,
            max_qconv_env: 0.99,
            max_qconv_core: 1.0e-2,
            qlim_for_check_rad_core: 1.0e-3,
            qlim_for_check_conv_env: 0.999,
        }
    }
}

/// Evaluates whether magnetic braking applies given `(qconv_core, qconv_env)`
/// (`binary/private/binary_jdot.f90:230-244`).
#[must_use]
pub fn check_jdot_mb_conditions(
    qconv_core: f64,
    qconv_env: f64,
    limits: &MagneticBrakingLimits,
) -> bool {
    if qconv_env < limits.min_qconv_env {
        return false;
    }
    if qconv_env > limits.max_qconv_env {
        return false;
    }
    if qconv_core > limits.max_qconv_core {
        return false;
    }
    true
}

/// Per-component spin and angular-momentum-loss state for `eval_jdot_ls`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinOrbitComponent {
    /// Start-of-step total spin angular momentum (`g cm^2 s^-1`).
    pub s_old: f64,
    /// End-of-step total spin angular momentum (`g cm^2 s^-1`).
    pub s_new: f64,
    /// Total component mass-change rate (`g s^-1`).
    pub mstar_dot: f64,
    /// Angular momentum removed during the step (`g cm^2 s^-1`, `>= 0`).
    pub am_removed: f64,
    /// System wind mass-loss rate (`g s^-1`; applied on the donor branch).
    pub mdot_system_wind: f64,
}

/// Binary spin-orbit coupling step state for `eval_jdot_ls`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpinOrbitState {
    /// Whether this is the first evolutionary model of the run.
    pub doing_first_model_of_run: bool,
    /// Point-mass component index (`0` for two stars, `1` or `2` otherwise).
    pub point_mass_i: usize,
    /// Whether star 2 is modeled as a twin of star 1.
    pub model_twins_flag: bool,
    /// Donor component spin-change state.
    pub donor: SpinOrbitComponent,
    /// Accretor component spin-change state.
    pub accretor: SpinOrbitComponent,
    /// Step duration (`s`).
    pub dt: f64,
}

/// Parameters for `eval_jdot_missing_wind`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MissingWindParams {
    /// Whether the accretor is treated as a point mass.
    pub is_point_mass: bool,
    /// Accretor mass-change rate (`g s^-1`).
    pub mstar_dot_accretor: f64,
    /// Binary mass-transfer rate (`g s^-1`).
    pub mtransfer_rate: f64,
    /// Fixed mass-transfer efficiency `1 - alpha - beta - delta`
    /// (dimensionless).
    pub fixed_xfer_fraction: f64,
    /// System wind loss rate from the accretor (`g s^-1`).
    pub mdot_system_wind_accretor: f64,
    /// Specific angular momentum at the accretor surface (`cm^2 s^-1`).
    pub j_surf_accretor: f64,
}

/// Evaluates gravitational-wave orbital angular-momentum loss `jdot_gr`
/// (`g cm^2 s^-2`) matching `default_jdot_gr`
/// (`binary/private/binary_jdot.f90:95-111`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses or separation are
/// non-positive or any input is non-finite.
pub fn eval_jdot_gr(
    orbit: BinaryOrbit,
    j_orb: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(orbit.m_donor, "orbit.m_donor")?;
    require_positive(orbit.m_accretor, "orbit.m_accretor")?;
    require_positive(orbit.separation, "orbit.separation")?;
    require_finite(j_orb, "j_orb")?;
    let bs4 = pow4(orbit.separation);
    let clight5 = pow5(CLIGHT);
    let cgrav3 = (STANDARD_CGRAV * STANDARD_CGRAV) * STANDARD_CGRAV;
    let num = (((32.0 * cgrav3) * orbit.m_accretor) * orbit.m_donor)
        * (orbit.m_accretor + orbit.m_donor);
    let den = (5.0 * clight5) * bs4;
    Ok(-((num / den) * j_orb))
}

/// Evaluates orbital angular-momentum loss due to mass loss from the system
/// `jdot_ml` (`g cm^2 s^-2`) following Tauris & van den Heuvel (2006)
/// (`default_jdot_ml`, `binary_jdot.f90:113-134`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses, separation, or
/// period are non-positive, eccentricity is outside `[0, 1)`, or any input is
/// non-finite.
pub fn eval_jdot_ml(
    orbit: BinaryOrbit,
    period: f64,
    rates: &MassLossRates,
) -> Result<f64, BinaryKernelError> {
    require_positive(orbit.m_donor, "orbit.m_donor")?;
    require_positive(orbit.m_accretor, "orbit.m_accretor")?;
    require_positive(orbit.separation, "orbit.separation")?;
    require_eccentricity(orbit.eccentricity, "orbit.eccentricity")?;
    require_positive(period, "period")?;
    require_finite(rates.mdot_sys_tr_donor, "rates.mdot_sys_tr_donor")?;
    require_finite(rates.mdot_sys_wind_donor, "rates.mdot_sys_wind_donor")?;
    require_finite(rates.mdot_sys_tr_accretor, "rates.mdot_sys_tr_accretor")?;
    require_finite(
        rates.mdot_sys_wind_accretor,
        "rates.mdot_sys_wind_accretor",
    )?;
    require_finite(rates.mdot_sys_cct, "rates.mdot_sys_cct")?;
    require_finite(rates.gamma_mt, "rates.gamma_mt")?;

    let m_tot = orbit.m_accretor + orbit.m_donor;
    let ecc_fac = (1.0 - pow2(orbit.eccentricity)).sqrt();
    let donor_term = ((((rates.mdot_sys_tr_donor
        + rates.mdot_sys_wind_donor)
        * pow2((orbit.m_accretor / m_tot) * orbit.separation))
        * 2.0)
        * PI
        / period)
        * ecc_fac;
    let accretor_term = ((((rates.mdot_sys_tr_accretor
        + rates.mdot_sys_wind_accretor)
        * pow2((orbit.m_donor / m_tot) * orbit.separation))
        * 2.0)
        * PI
        / period)
        * ecc_fac;
    let cct_term = (rates.mdot_sys_cct * rates.gamma_mt)
        * ((STANDARD_CGRAV * m_tot) * orbit.separation).sqrt();
    Ok((donor_term + accretor_term) + cct_term)
}

/// Evaluates Rappaport, Verbunt & Joss (1983, `ApJ` 275, 713) magnetic-braking
/// orbital angular-momentum loss `jdot_mb` (`g cm^2 s^-2`) with configurable
/// Podsiadlowski et al. (2002) low-convective-envelope damping
/// (`binary_jdot.f90:247-328`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m_star <= 0`, `period <= 0`,
/// `r_star < 0`, `rl_star < 0`, or any parameter is non-finite.
pub fn eval_jdot_mb(
    params: &MagneticBrakingParams,
) -> Result<f64, BinaryKernelError> {
    require_positive(params.m_star, "params.m_star")?;
    require_non_negative(params.r_star, "params.r_star")?;
    require_non_negative(params.rl_star, "params.rl_star")?;
    require_positive(params.period, "params.period")?;
    require_finite(params.gamma_mb, "params.gamma_mb")?;
    require_finite(params.q_conv_env, "params.q_conv_env")?;
    require_finite(params.mass_frac_for_scale, "params.mass_frac_for_scale")?;

    let rsun4 = pow4(RSUN);
    let omega = 2.0 * PI / params.period;
    let omega3 = omega * omega * omega;
    let jdot_scale = if params.scale_for_low_qconv_env {
        if params.q_conv_env > params.mass_frac_for_scale {
            1.0
        } else {
            exp(
                -(params.mass_frac_for_scale / params.q_conv_env.max(1.0e-99))
                    + 1.0,
            )
        }
    } else {
        1.0
    };
    let mag = 3.8e-30
        * params.m_star
        * rsun4
        * pow(params.r_star.min(params.rl_star) / RSUN, params.gamma_mb)
        * omega3
        * jdot_scale;
    Ok(-mag)
}

/// Evaluates `default_jdot_ls` (`binary_jdot.f90:136-174`), returning `0.0` on
/// `doing_first_model_of_run`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `dt <= 0` or any numeric
/// field is non-finite.
pub fn eval_jdot_ls(state: &SpinOrbitState) -> Result<f64, BinaryKernelError> {
    require_positive(state.dt, "state.dt")?;
    require_finite(state.donor.s_old, "state.donor.s_old")?;
    require_finite(state.donor.s_new, "state.donor.s_new")?;
    require_finite(state.donor.mstar_dot, "state.donor.mstar_dot")?;
    require_finite(state.donor.am_removed, "state.donor.am_removed")?;
    require_finite(
        state.donor.mdot_system_wind,
        "state.donor.mdot_system_wind",
    )?;
    require_finite(state.accretor.s_old, "state.accretor.s_old")?;
    require_finite(state.accretor.s_new, "state.accretor.s_new")?;
    require_finite(state.accretor.mstar_dot, "state.accretor.mstar_dot")?;
    require_finite(state.accretor.am_removed, "state.accretor.am_removed")?;

    if state.doing_first_model_of_run {
        return Ok(0.0);
    }
    let mut jdot_ls = 0.0_f64;
    let mut delta_j = state.donor.s_old - state.donor.s_new;
    if state.donor.mstar_dot < 0.0 {
        delta_j -= state.donor.am_removed
            * (state.donor.mdot_system_wind / state.donor.mstar_dot).abs();
    }
    jdot_ls += delta_j;
    if state.point_mass_i == 0 {
        delta_j = state.accretor.s_old - state.accretor.s_new;
        if state.accretor.mstar_dot < 0.0 {
            delta_j -= state.accretor.am_removed;
        }
        jdot_ls += delta_j;
    } else if state.model_twins_flag {
        jdot_ls += jdot_ls;
    }
    Ok(jdot_ls / state.dt)
}

/// Evaluates the missing wind spin angular-momentum torque on the accretor
/// `jdot_missing_wind` (`g cm^2 s^-2`; `binary_jdot.f90:176-199`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any numeric field is
/// non-finite.
pub fn eval_jdot_missing_wind(
    params: &MissingWindParams,
) -> Result<f64, BinaryKernelError> {
    require_finite(params.mstar_dot_accretor, "params.mstar_dot_accretor")?;
    require_finite(params.mtransfer_rate, "params.mtransfer_rate")?;
    require_finite(params.fixed_xfer_fraction, "params.fixed_xfer_fraction")?;
    require_finite(
        params.mdot_system_wind_accretor,
        "params.mdot_system_wind_accretor",
    )?;
    require_finite(params.j_surf_accretor, "params.j_surf_accretor")?;

    if params.is_point_mass {
        return Ok(0.0);
    }
    let mdot_missing = if params.mstar_dot_accretor < 0.0 {
        params.mtransfer_rate * params.fixed_xfer_fraction
    } else {
        params.mdot_system_wind_accretor
    };
    Ok(mdot_missing * params.j_surf_accretor)
}

/// Evaluates the Peters (1964) analytic circular-orbit separation `a(t)` (`cm`)
/// under gravitational radiation alone:
/// `beta = (64/5) * G^3 * m1 * m2 * (m1 + m2) / c^5`,
/// `a(t) = (a0^4 - 4 * beta * t)^(1/4)`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses or `a0_cm` are
/// non-positive, `age_s < 0`, any input is non-finite, or the binary has
/// already merged (`a0^4 - 4 * beta * t <= 0`).
pub fn peters_1964_separation_cm(
    a0_cm: f64,
    m1_g: f64,
    m2_g: f64,
    age_s: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(a0_cm, "a0_cm")?;
    require_positive(m1_g, "m1_g")?;
    require_positive(m2_g, "m2_g")?;
    require_non_negative(age_s, "age_s")?;
    let g3 = (STANDARD_CGRAV * STANDARD_CGRAV) * STANDARD_CGRAV;
    let c5 = pow5(CLIGHT);
    let beta = (64.0 / 5.0) * g3 * m1_g * m2_g * (m1_g + m2_g) / c5;
    let rem = pow4(a0_cm) - 4.0 * beta * age_s;
    if !(rem.is_finite() && rem > 0.0) {
        return Err(BinaryKernelError::InvalidInput("peters_1964_merged"));
    }
    Ok(pow(rem, 0.25))
}

/// Evaluates the Tauris & van den Heuvel (2003, eq. 16.20) analytic orbital
/// separation `a(q)` (same length unit as `a0`) for constant
/// non-conservative mass-transfer fractions `(alpha, beta, delta)` and
/// circumbinary toroid radius parameter `gamma`.
///
/// Uses `epsilon = 1 - alpha - beta - delta` (the accreted fraction).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `a0`, `q0`, or `q` are
/// non-positive, any fraction is non-finite, or `epsilon` is `0` or `1`.
pub fn tauris_vanden_heuvel_2003_separation(
    a0: f64,
    q0: f64,
    q: f64,
    alpha: f64,
    beta: f64,
    delta: f64,
    gamma: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(a0, "a0")?;
    require_positive(q0, "q0")?;
    require_positive(q, "q")?;
    require_finite(alpha, "alpha")?;
    require_finite(beta, "beta")?;
    require_finite(delta, "delta")?;
    require_finite(gamma, "gamma")?;
    let eps = 1.0 - alpha - beta - delta;
    let one_m_eps = 1.0 - eps;
    if !(eps > 0.0 && one_m_eps > 0.0) {
        return Err(BinaryKernelError::InvalidInput("mass_transfer_epsilon"));
    }
    let term1 = pow(q / q0, 2.0 * (alpha + gamma * delta - 1.0));
    let term2 =
        pow((q + 1.0) / (q0 + 1.0), (-alpha - beta + delta) / one_m_eps);
    let exp3 = 3.0
        + 2.0
            * (alpha * eps * eps
                + beta
                + gamma * delta * one_m_eps * one_m_eps)
            / (eps * one_m_eps);
    let term3 = pow((eps * q + 1.0) / (eps * q0 + 1.0), exp3);
    Ok(a0 * term1 * term2 * term3)
}

/// Parameters for the Podsiadlowski, Rappaport & Han (2003, MNRAS 341, 385)
/// Eddington accretion-rate limit (`binary/private/binary_mdot.f90:428-493`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EddingtonParams {
    /// Point-mass accretor mass (`g`).
    pub m_accretor: f64,
    /// Equivalent zero-spin black-hole mass (`g`; equals initial accretor
    /// mass when `initial_bh_spin == 0`).
    pub eq_initial_bh_mass: f64,
    /// Donor surface opacity (`cm^2 g^-1`, used when
    /// `use_es_opacity_for_mdot_edd` is `false`).
    pub kappa_surf: f64,
    /// Donor surface hydrogen mass fraction (used when
    /// `use_es_opacity_for_mdot_edd` is `true`).
    pub surface_h1: f64,
    /// Use electron-scattering opacity `0.2 * (1 + X_surf)` instead of
    /// `kappa_surf` (`use_es_opacity_for_mdot_edd`, default `true`).
    pub use_es_opacity_for_mdot_edd: bool,
    /// Override radiative efficiency `eta` when `> 0`
    /// (`use_this_for_mdot_edd_eta`).
    pub use_this_for_mdot_edd_eta: f64,
    /// Override Eddington rate (`Msun yr^-1`) when `> 0`
    /// (`use_this_for_mdot_edd`).
    pub use_this_for_mdot_edd_msun_yr: f64,
}

/// Result of [`eval_mdot_edd`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EddingtonLimit {
    /// Eddington accretion rate (`g s^-1`, `>= 0`).
    pub mdot_edd: f64,
    /// Radiative efficiency `eta` (dimensionless).
    pub eta: f64,
}

/// Computes the Eddington accretion rate (`g s^-1`) and radiative efficiency
/// `eta` matching MESA `26.4.1` `eval_mdot_edd`
/// (`binary/private/binary_mdot.f90:428-493`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses are non-positive, the
/// active opacity is non-positive, or any computed quantity is non-finite or
/// negative.
pub fn eval_mdot_edd(
    params: &EddingtonParams,
) -> Result<EddingtonLimit, BinaryKernelError> {
    require_positive(params.m_accretor, "params.m_accretor")?;
    require_positive(params.eq_initial_bh_mass, "params.eq_initial_bh_mass")?;
    require_finite(
        params.use_this_for_mdot_edd_eta,
        "params.use_this_for_mdot_edd_eta",
    )?;
    require_finite(
        params.use_this_for_mdot_edd_msun_yr,
        "params.use_this_for_mdot_edd_msun_yr",
    )?;

    let eta = if params.use_this_for_mdot_edd_eta > 0.0 {
        params.use_this_for_mdot_edd_eta
    } else {
        let m_ratio = params
            .m_accretor
            .min(6.0_f64.sqrt() * params.eq_initial_bh_mass)
            / (3.0 * params.eq_initial_bh_mass);
        1.0 - (1.0 - pow2(m_ratio)).sqrt()
    };
    if !(eta.is_finite() && eta > 0.0) {
        return Err(BinaryKernelError::InvalidInput("mdot_edd_eta"));
    }

    let mdot_edd = if params.use_this_for_mdot_edd_msun_yr > 0.0 {
        params.use_this_for_mdot_edd_msun_yr * (MSUN / SECYER)
    } else {
        let kappa = if params.use_es_opacity_for_mdot_edd {
            require_finite(params.surface_h1, "params.surface_h1")?;
            0.2 * (1.0 + params.surface_h1)
        } else {
            require_positive(params.kappa_surf, "params.kappa_surf")?;
            params.kappa_surf
        };
        if !(kappa.is_finite() && kappa > 0.0) {
            return Err(BinaryKernelError::InvalidInput("mdot_edd_kappa"));
        }
        let denom = CLIGHT * kappa * eta;
        PI4 * STANDARD_CGRAV * params.m_accretor / denom
    };
    if !(mdot_edd.is_finite() && mdot_edd >= 0.0) {
        return Err(BinaryKernelError::InvalidInput("mdot_edd"));
    }
    Ok(EddingtonLimit { mdot_edd, eta })
}

/// Applies the optional Eddington retention cap to a point-mass accretor
/// (`binary/private/binary_mdot.f90:580-619`).
///
/// Returns `(component_mdot_accretor, excess_lost_from_accretor)` in `g s^-1`,
/// where `component_mdot_accretor >= 0` is retained by the point mass and
/// `excess_lost_from_accretor <= 0` is ejected from the accretor's vicinity.
#[must_use]
pub fn cap_accretion_rate_by_edd(
    mtransfer_rate: f64,
    fixed_xfer_fraction: f64,
    limit_retention_by_mdot_edd: bool,
    mdot_edd: f64,
) -> (f64, f64) {
    if mtransfer_rate >= 0.0 {
        return (0.0, 0.0);
    }
    let actual_mtransfer_rate = mtransfer_rate * fixed_xfer_fraction;
    let mut comp_mdot = -actual_mtransfer_rate;
    if limit_retention_by_mdot_edd && comp_mdot > mdot_edd {
        comp_mdot = mdot_edd;
    }
    let excess = actual_mtransfer_rate + comp_mdot;
    (comp_mdot, excess)
}

/// Computes the Bardeen, Press & Teukolsky (1972, eq. 2.21) Kerr innermost
/// stable circular orbit radius `r_isco` (dimensionless, in units of
/// `G M / c^2`) and equivalent zero-spin BH mass `eq_initial_bh_mass` (`g`;
/// Bardeen 1970), matching MESA `26.4.1` `binary_evolve.f90:144-160`.
///
/// Clamps `initial_bh_spin` to `[0, 1]` before evaluation.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m_bh_g <= 0` or either
/// argument is non-finite.
pub fn eval_kerr_r_isco_and_eq_mass(
    m_bh_g: f64,
    initial_bh_spin: f64,
) -> Result<(f64, f64), BinaryKernelError> {
    require_positive(m_bh_g, "m_bh_g")?;
    require_finite(initial_bh_spin, "initial_bh_spin")?;
    let a_star = initial_bh_spin.clamp(0.0, 1.0);
    let a2 = pow2(a_star);
    let z1 = 1.0
        + pow(1.0 - a2, ONE_THIRD)
            * (pow(1.0 + a_star, ONE_THIRD) + pow(1.0 - a_star, ONE_THIRD));
    let z2 = (3.0 * a2 + pow2(z1)).sqrt();
    let rad = ((3.0 - z1) * (3.0 + z1 + 2.0 * z2)).max(0.0);
    let r_isco = 3.0 + z2 - rad.sqrt();
    let eq_mass = m_bh_g * (r_isco / 6.0).sqrt();
    Ok((r_isco, eq_mass))
}

/// Evaluates the Hurley, Tout & Pols (2002, MNRAS 329, 897 Eqs. 6, 8, 9)
/// Bondi-Hoyle-Lyttleton wind transfer fraction matching MESA `26.4.1`
/// `binary_wind.f90:114-127` and frozen
/// `spyres-binary::physics::edd_wind::eval_bondi_hoyle_wind_fraction`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses, radii, separation,
/// or `wind_bh_beta` are non-positive, eccentricity is outside `[0, 1)`, or
/// any input is non-finite.
#[allow(clippy::too_many_arguments)]
pub fn eval_bondi_hoyle_wind_fraction(
    m_donor_g: f64,
    m_accretor_g: f64,
    r_donor_cm: f64,
    separation_cm: f64,
    eccentricity: f64,
    wind_bh_alpha: f64,
    wind_bh_beta: f64,
    max_wind_transfer_fraction: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m_donor_g, "m_donor_g")?;
    require_positive(m_accretor_g, "m_accretor_g")?;
    require_positive(r_donor_cm, "r_donor_cm")?;
    require_positive(separation_cm, "separation_cm")?;
    require_eccentricity(eccentricity, "eccentricity")?;
    require_non_negative(wind_bh_alpha, "wind_bh_alpha")?;
    require_positive(wind_bh_beta, "wind_bh_beta")?;
    require_non_negative(
        max_wind_transfer_fraction,
        "max_wind_transfer_fraction",
    )?;

    let v_orb =
        (STANDARD_CGRAV * (m_donor_g + m_accretor_g) / separation_cm).sqrt();
    let v_wind =
        (2.0 * wind_bh_beta * STANDARD_CGRAV * m_donor_g / r_donor_cm).sqrt();
    let raw = wind_bh_alpha
        / pow2(separation_cm)
        / (2.0 * (1.0 - pow2(eccentricity)).sqrt())
        * pow2(STANDARD_CGRAV * m_accretor_g / pow2(v_wind))
        * pow(1.0 + pow2(v_orb / v_wind), -1.5);
    Ok(raw.min(max_wind_transfer_fraction))
}

/// Applies Eddington capping and optional rest-mass radiation correction to a
/// point-mass accretor combining RLOF and wind transfer
/// (`binary/private/binary_mdot.f90:580-620`).
///
/// Returns `(component_mdot_accretor, excess_lost_from_accretor, l_acc)` in
/// CGS (`g s^-1`, `g s^-1 <= 0`, `erg s^-1`).
#[must_use]
pub fn cap_accretion_rate_with_radiation(
    mtransfer_rate: f64,
    fixed_xfer_fraction: f64,
    mdot_wind_transfer_donor: f64,
    limit_retention_by_mdot_edd: bool,
    use_radiation_corrected_transfer_rate: bool,
    mdot_edd: f64,
    mdot_edd_eta: f64,
) -> (f64, f64, f64) {
    let actual_mtransfer_rate =
        mtransfer_rate * fixed_xfer_fraction + mdot_wind_transfer_donor;
    if actual_mtransfer_rate >= 0.0 {
        return (0.0, 0.0, 0.0);
    }
    let mut comp_mdot = -actual_mtransfer_rate;
    if limit_retention_by_mdot_edd && comp_mdot > mdot_edd {
        comp_mdot = mdot_edd;
    }
    let l_acc = mdot_edd_eta * comp_mdot * CLIGHT * CLIGHT;
    if use_radiation_corrected_transfer_rate {
        comp_mdot *= 1.0 - mdot_edd_eta;
    }
    let excess = actual_mtransfer_rate + comp_mdot;
    (comp_mdot, excess, l_acc)
}
