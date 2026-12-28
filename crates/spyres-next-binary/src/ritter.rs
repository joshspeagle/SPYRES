// SPDX-License-Identifier: GPL-3.0-or-later
//! Ritter (1988) optically thin Roche-lobe overflow mass-transfer kernels,
//! pressure scale-height ratio, eccentric phase averaging, and Kolb & Ritter
//! (1990) `F_3(Gamma_1)`.
//!
//! On finite in-domain inputs, each routine produces the same bits as the
//! frozen `spyres-binary::physics::mdot` kernel (from MESA
//! `binary/private/binary_mdot.f90`), preserving the separate circular and
//! eccentric multiply orders (`crates/spyres-binary/src/physics/mdot.rs:85-95`).
//! Masses are in `g`, radii and scale heights in `cm`, densities in
//! `g cm^-3`, pressures in `dyn cm^-2`, temperatures in `K`, mean molecular
//! weight `mu_surf` dimensionless, and mass-transfer rates in `g s^-1`
//! (`<= 0`).

use spyres_const::{KERG, MP, PI, STANDARD_CGRAV};
use spyres_math::{cos, exp, log10, pow, pow2, pow3};

use crate::orbit::build_anomaly_grid;
use crate::{require_eccentricity, require_positive, BinaryKernelError};

/// Donor stellar and Roche-lobe surface state for Ritter (1988) mass transfer
/// (all CGS units unless noted).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DonorSurfaceState {
    /// Donor mass (`g`).
    pub m_donor: f64,
    /// Accretor mass (`g`).
    pub m_accretor: f64,
    /// Donor photospheric radius (`cm`).
    pub r_donor: f64,
    /// Donor Roche-lobe radius (`cm`).
    pub rl_donor: f64,
    /// Surface density (`g cm^-3`).
    pub rho_surf: f64,
    /// Surface pressure (`dyn cm^-2`).
    pub p_surf: f64,
    /// Surface temperature (`K`).
    pub t_surf: f64,
    /// Mean molecular weight at the surface (dimensionless).
    pub mu_surf: f64,
}

fn validate_donor_h(
    donor: &DonorSurfaceState,
) -> Result<(), BinaryKernelError> {
    require_positive(donor.m_donor, "donor.m_donor")?;
    require_positive(donor.m_accretor, "donor.m_accretor")?;
    require_positive(donor.r_donor, "donor.r_donor")?;
    require_positive(donor.rho_surf, "donor.rho_surf")?;
    require_positive(donor.p_surf, "donor.p_surf")
}

fn validate_donor_full(
    donor: &DonorSurfaceState,
) -> Result<(), BinaryKernelError> {
    validate_donor_h(donor)?;
    require_positive(donor.rl_donor, "donor.rl_donor")?;
    require_positive(donor.t_surf, "donor.t_surf")?;
    require_positive(donor.mu_surf, "donor.mu_surf")
}

/// Evaluates the Ritter (1988, `A&A` 202, 93) optically thin Roche-lobe
/// overflow mass-transfer rate `mdot_thin <= 0` (`g s^-1`).
///
/// When `is_kolb_scheme` is `true` and `donor.r_donor > donor.rl_donor`, caps
/// the exponential factor at unity so it joins continuously onto the Kolb &
/// Ritter (1990) optically thick branch (`binary_mdot.f90:685-727`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any field in `donor` is
/// non-positive or non-finite.
pub fn eval_ritter_mdot_thin(
    donor: &DonorSurfaceState,
    is_kolb_scheme: bool,
) -> Result<f64, BinaryKernelError> {
    validate_donor_full(donor)?;
    let v_th = (KERG * donor.t_surf / (MP * donor.mu_surf)).sqrt();
    let q = donor.m_accretor / donor.m_donor;
    let q1 = q.clamp(0.5, 10.0);
    let f1 = 1.23 + 0.5 * log10(q1);
    let c = 2.0 * PI / exp(0.5);
    let rl3 = donor.rl_donor * donor.rl_donor * donor.rl_donor;
    let mdot0 = c * v_th * v_th * v_th * rl3 / (STANDARD_CGRAV * donor.m_donor)
        * donor.rho_surf
        * f1;

    let hr = eval_ritter_h(donor)?;
    let ritter_exponent = (donor.r_donor - donor.rl_donor) / hr;

    if is_kolb_scheme && ritter_exponent > 0.0 {
        Ok(-mdot0)
    } else {
        Ok(-mdot0 * exp(ritter_exponent))
    }
}

/// Evaluates the Ritter pressure scale height `H_R = H_P / gamma(q)` (`cm`;
/// `binary/private/binary_mdot.f90:704-714, 859-869`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m_donor`, `m_accretor`,
/// `r_donor`, `rho_surf`, or `p_surf` is non-positive or non-finite.
pub fn eval_ritter_h(
    donor: &DonorSurfaceState,
) -> Result<f64, BinaryKernelError> {
    validate_donor_h(donor)?;
    let grav = STANDARD_CGRAV * donor.m_donor / pow2(donor.r_donor);
    let hp = donor.p_surf / (grav * donor.rho_surf);
    let q = donor.m_accretor / donor.m_donor;
    let q2 = q.clamp(0.04, 20.0);
    let log_q2 = log10(q2);
    let gamma_q = if q2 < 1.0 {
        0.954 + 0.025 * log_q2 - 0.038 * pow2(log_q2)
    } else {
        0.954 + 0.039 * log_q2 + 0.114 * pow2(log_q2)
    };
    Ok(hp / gamma_q)
}

/// Evaluates one eccentric phase point using the frozen eccentric multiply
/// order (`crates/spyres-binary/src/physics/mdot.rs:85-95`) so both circular
/// and eccentric paths match the frozen kernel at 0 ULP.
fn ritter_mdot_thin_eccentric_phase(
    donor: &DonorSurfaceState,
    is_kolb_scheme: bool,
) -> Result<f64, BinaryKernelError> {
    let v_th = (KERG * donor.t_surf / (MP * donor.mu_surf)).sqrt();
    let q = donor.m_accretor / donor.m_donor;
    let q1 = q.clamp(0.5, 10.0);
    let f1 = 1.23 + 0.5 * log10(q1);
    let c = 2.0 * PI / exp(0.5);
    let mdot0 =
        c * pow3(v_th) * donor.rl_donor * donor.rl_donor * donor.rl_donor
            / (STANDARD_CGRAV * donor.m_donor)
            * donor.rho_surf
            * f1;

    let hr = eval_ritter_h(donor)?;
    let ritter_exponent = (donor.r_donor - donor.rl_donor) / hr;

    if is_kolb_scheme && ritter_exponent > 0.0 {
        Ok(-mdot0)
    } else {
        Ok(-mdot0 * exp(ritter_exponent))
    }
}

/// Evaluates the phase-averaged Ritter (1988) optically thin mass-transfer
/// rate `mdot_thin <= 0` (`g s^-1`) over an eccentric orbit using trapezoidal
/// integration across `anomaly_steps` true-anomaly points
/// (`binary_mdot.f90:833-896`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any field in `donor` is
/// non-positive or non-finite, or if `eccentricity` is outside `[0, 1)`.
pub fn eval_ritter_mdot_eccentric(
    donor: &DonorSurfaceState,
    eccentricity: f64,
    is_kolb_scheme: bool,
    anomaly_steps: usize,
) -> Result<f64, BinaryKernelError> {
    validate_donor_full(donor)?;
    require_eccentricity(eccentricity, "eccentricity")?;
    if eccentricity == 0.0 {
        return eval_ritter_mdot_thin(donor, is_kolb_scheme);
    }
    let (theta_co, time_co) = build_anomaly_grid(anomaly_steps, eccentricity)?;
    let n = theta_co.len();
    let one_m_e2 = 1.0 - eccentricity * eccentricity;
    let mut mdot_prev = 0.0_f64;
    let mut dm = 0.0_f64;
    for i in 0..n {
        let rl_i =
            donor.rl_donor * one_m_e2 / (1.0 + eccentricity * cos(theta_co[i]));
        let phase_donor = DonorSurfaceState {
            rl_donor: rl_i,
            ..*donor
        };
        let mdot_i =
            ritter_mdot_thin_eccentric_phase(&phase_donor, is_kolb_scheme)?;
        if i > 0 {
            #[allow(clippy::manual_midpoint)]
            {
                dm +=
                    0.5 * (mdot_prev + mdot_i) * (time_co[i] - time_co[i - 1]);
            }
        }
        mdot_prev = mdot_i;
    }
    Ok(dm)
}

/// Evaluates `F_3(Gamma_1) = sqrt(Gamma_1) * (2 / (Gamma_1 + 1))^((Gamma_1 + 1) / (2 * Gamma_1 - 2))`
/// (dimensionless) used in the Kolb & Ritter (1990) optically thick integrand
/// (`binary/private/binary_mdot.f90:744, 750`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `gamma1 <= 1.0` or is
/// non-finite.
#[inline]
pub fn kolb_f3(gamma1: f64) -> Result<f64, BinaryKernelError> {
    if !gamma1.is_finite() || gamma1 <= 1.0 {
        return Err(BinaryKernelError::InvalidInput("gamma1"));
    }
    let g = gamma1;
    Ok(g.sqrt() * pow(2.0 / (g + 1.0), (g + 1.0) / (2.0 * g - 2.0)))
}

/// Evaluates the Kolb & Ritter (1990, A&A 236, 385 eq. A17) optically thick
/// Roche-lobe overflow contribution `mdot_thick <= 0` (`g s^-1`), matching
/// MESA `26.4.1` `binary_mdot.f90:730-795` and frozen
/// `spyres-binary::physics::mdot::eval_kolb_mdot_thick`.
///
/// Profiles are ordered surface-to-center (`index 0` is the outer zone).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if profile lengths disagree,
/// any required input is non-positive/non-finite, or the Roche-lobe radius
/// lies below the innermost zone.
#[allow(clippy::too_many_arguments)]
pub fn eval_kolb_mdot_thick(
    m_donor: f64,
    m_accretor: f64,
    rl_donor: f64,
    r_profile: &[f64],
    p_profile: &[f64],
    t_profile: &[f64],
    mu_profile: &[f64],
    gamma1_profile: &[f64],
) -> Result<f64, BinaryKernelError> {
    require_positive(m_donor, "m_donor")?;
    require_positive(m_accretor, "m_accretor")?;
    require_positive(rl_donor, "rl_donor")?;
    let nz = r_profile.len();
    if nz == 0
        || p_profile.len() != nz
        || t_profile.len() != nz
        || mu_profile.len() != nz
        || gamma1_profile.len() != nz
    {
        return Err(BinaryKernelError::InvalidInput("kolb_profile_lengths"));
    }
    if r_profile[0] <= rl_donor {
        return Ok(0.0);
    }
    let mut i = 0_usize;
    while i < nz && r_profile[i] > rl_donor {
        i += 1;
    }
    if i >= nz {
        return Err(BinaryKernelError::InvalidInput(
            "kolb_roche_lobe_below_inner_zone",
        ));
    }
    let index_r = i - 1;
    let mut mdot_thick = 0.0_f64;
    for k in 0..index_r {
        let f3 = kolb_f3(gamma1_profile[k])?;
        let v_th = (KERG * t_profile[k] / (MP * mu_profile[k])).sqrt();
        mdot_thick += f3 * v_th * (p_profile[k + 1] - p_profile[k]);
    }
    let f3 = kolb_f3(gamma1_profile[index_r])?;
    let v_th = (KERG * t_profile[index_r] / (MP * mu_profile[index_r])).sqrt();
    let dr = r_profile[index_r] - r_profile[index_r + 1];
    let d_p = (r_profile[index_r] - rl_donor) / dr
        * (p_profile[index_r + 1] - p_profile[index_r]);
    mdot_thick += f3 * v_th * d_p;

    let q = m_accretor / m_donor;
    let q_temp = q.clamp(0.5, 10.0);
    let f1 = 1.23 + 0.5 * log10(q_temp);
    Ok(-2.0 * PI * f1 * rl_donor * rl_donor * rl_donor
        / (STANDARD_CGRAV * m_donor)
        * mdot_thick)
}

/// Evaluates the combined Kolb & Ritter (1990) circular mass-transfer rate
/// `mdot_thin + mdot_thick <= 0` (`g s^-1`; `binary_mdot.f90:653-657`).
///
/// # Errors
/// Returns [`BinaryKernelError`] if either the optically thin or optically
/// thick branch rejects its inputs.
pub fn eval_kolb_mdot(
    donor: &DonorSurfaceState,
    r_profile: &[f64],
    p_profile: &[f64],
    t_profile: &[f64],
    mu_profile: &[f64],
    gamma1_profile: &[f64],
) -> Result<f64, BinaryKernelError> {
    let thin = eval_ritter_mdot_thin(donor, true)?;
    let thick = eval_kolb_mdot_thick(
        donor.m_donor,
        donor.m_accretor,
        donor.rl_donor,
        r_profile,
        p_profile,
        t_profile,
        mu_profile,
        gamma1_profile,
    )?;
    Ok(thin + thick)
}
