// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary orbital mechanics, Eggleton (1983) Roche-lobe geometry, Kepler
//! relations, and eccentric true-anomaly time grids.
//!
//! On finite in-domain inputs, each routine produces the same bits as the
//! frozen `spyres-binary::physics::orbit` kernel (from MESA
//! `binary/private/binary_utils.f90` and `binary/private/binary_evolve.f90`).
//! All masses are in `g`, radii/separations in `cm`, periods in `s`, angular
//! momenta in `g cm^2 s^-1`, and eccentricities dimensionless.

use spyres_const::{ONE_THIRD, PI, STANDARD_CGRAV};
use spyres_math::{atan, cos, log1p, pow, pow2, sin, tan};

use crate::{
    require_eccentricity, require_non_negative, require_positive,
    BinaryKernelError,
};

/// Binary orbital parameters in CGS units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BinaryOrbit {
    /// Donor star mass (`g`).
    pub m_donor: f64,
    /// Accretor / companion mass (`g`).
    pub m_accretor: f64,
    /// Semi-major axis / orbital separation (`cm`).
    pub separation: f64,
    /// Orbital eccentricity (dimensionless, in `[0, 1)`).
    pub eccentricity: f64,
}

/// Evaluates the Eggleton (1983, `ApJ` 268, 368) Roche-lobe radius `R_{L,1}`
/// (`cm`) for a star of mass `m1` (`g`) with companion mass `m2` (`g`) at
/// orbital separation `a` (`cm`).
///
/// Matches `eval_rlobe` in `binary/private/binary_utils.f90:204-212`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m1 <= 0`, `m2 <= 0`,
/// `a < 0`, or any argument is non-finite.
pub fn eval_rlobe(m1: f64, m2: f64, a: f64) -> Result<f64, BinaryKernelError> {
    require_positive(m1, "m1")?;
    require_positive(m2, "m2")?;
    require_non_negative(a, "a")?;
    let q = pow(m1 / m2, ONE_THIRD);
    Ok(a * 0.49 * q * q / (0.6 * q * q + log1p(q)))
}

/// Evaluates the dimensionless relative Roche-lobe gap at periastron:
/// `(r - rl * (1 - e)) / rl / (1 - e)`.
///
/// Negative values indicate detachment; non-negative values indicate
/// Roche-lobe overflow at periastron. Preserves upstream's two separate
/// divisions (`binary_utils.f90:195-198`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `r < 0`, `rl <= 0`,
/// `eccentricity` is outside `[0, 1)`, or any argument is non-finite.
pub fn eval_rl_relative_gap(
    r: f64,
    rl: f64,
    eccentricity: f64,
) -> Result<f64, BinaryKernelError> {
    require_non_negative(r, "r")?;
    require_positive(rl, "rl")?;
    require_eccentricity(eccentricity, "eccentricity")?;
    Ok((r - rl * (1.0 - eccentricity)) / rl / (1.0 - eccentricity))
}

/// Computes orbital separation `a` (`cm`) from orbital period `period` (`s`)
/// and component masses `m1`, `m2` (`g`) via Kepler's third law
/// (`binary_utils.f90:153-155`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any argument is non-positive
/// or non-finite.
pub fn separation_from_period(
    m1: f64,
    m2: f64,
    period: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m1, "m1")?;
    require_positive(m2, "m2")?;
    require_positive(period, "period")?;
    let p_over_2pi = period / (2.0 * PI);
    let gm = STANDARD_CGRAV * (m1 + m2);
    Ok(pow(gm * pow2(p_over_2pi), ONE_THIRD))
}

/// Computes orbital period `P` (`s`) from orbital separation `separation`
/// (`cm`) and component masses `m1`, `m2` (`g`) via Kepler's third law
/// (`binary_utils.f90:174-176`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any argument is non-positive
/// or non-finite.
pub fn period_from_separation(
    m1: f64,
    m2: f64,
    separation: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m1, "m1")?;
    require_positive(m2, "m2")?;
    require_positive(separation, "separation")?;
    let a3 = separation * separation * separation;
    let gm = STANDARD_CGRAV * (m1 + m2);
    Ok(2.0 * PI * (a3 / gm).sqrt())
}

/// Computes orbital angular momentum `J_orb` (`g cm^2 s^-1`) from `orbit`
/// (`binary_utils.f90:190-191`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if masses or separation are
/// non-positive, eccentricity is outside `[0, 1)`, or any field is non-finite.
pub fn eval_j_orb(orbit: BinaryOrbit) -> Result<f64, BinaryKernelError> {
    require_positive(orbit.m_donor, "orbit.m_donor")?;
    require_positive(orbit.m_accretor, "orbit.m_accretor")?;
    require_positive(orbit.separation, "orbit.separation")?;
    require_eccentricity(orbit.eccentricity, "orbit.eccentricity")?;
    let one_minus_e2 = 1.0 - orbit.eccentricity * orbit.eccentricity;
    let factor = STANDARD_CGRAV * orbit.separation * one_minus_e2
        / (orbit.m_donor + orbit.m_accretor);
    Ok(orbit.m_donor * orbit.m_accretor * factor.sqrt())
}

/// Computes orbital separation `a` (`cm`) from orbital angular momentum
/// `j_orb` (`g cm^2 s^-1`), masses `m1`, `m2` (`g`), and eccentricity
/// `eccentricity`, preserving left-to-right division order
/// (`binary_evolve.f90:354-355`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m1 <= 0`, `m2 <= 0`,
/// `j_orb < 0`, `eccentricity` is outside `[0, 1)`, or any input is
/// non-finite.
pub fn separation_from_j_orb(
    m1: f64,
    m2: f64,
    j_orb: f64,
    eccentricity: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m1, "m1")?;
    require_positive(m2, "m2")?;
    require_non_negative(j_orb, "j_orb")?;
    require_eccentricity(eccentricity, "eccentricity")?;
    let j_over_m1m2 = j_orb / (m1 * m2);
    Ok(j_over_m1m2 * j_over_m1m2 * (m1 + m2) / STANDARD_CGRAV * 1.0
        / (1.0 - eccentricity * eccentricity))
}

/// Evaluates the Marchant et al. (2016) critical relative Roche-lobe overflow
/// gap for outer `L_2` overflow (dimensionless; `binary_evolve.f90:479-484`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `m1 <= 0`, `m2 <= 0`, or
/// either mass is non-finite.
pub fn eval_l2_overflow_limit(
    m1: f64,
    m2: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m1, "m1")?;
    require_positive(m2, "m2")?;
    let q = if m1 > m2 { m2 / m1 } else { m1 / m2 };
    Ok(0.2985_8997 * atan(1.8353_0121 * pow(q, 0.3966_1426)))
}

/// Constructs the true-anomaly grid `theta_co` in `[0, 2*pi)` (`rad`) and
/// normalized orbital time grid `time_co` in `[0, 1)` (dimensionless) for
/// eccentric phase-integrated mass transfer (`binary_evolve.f90:122-135,
/// 343-351`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `eccentricity` is outside
/// `[0, 1)` or non-finite.
#[allow(clippy::cast_precision_loss)]
pub fn build_anomaly_grid(
    anomaly_steps: usize,
    eccentricity: f64,
) -> Result<(Vec<f64>, Vec<f64>), BinaryKernelError> {
    require_eccentricity(eccentricity, "eccentricity")?;
    let n = anomaly_steps.max(2);
    let mut theta_co = Vec::with_capacity(n);
    let mut time_co = Vec::with_capacity(n);
    let e = eccentricity;
    let sqrt_factor = ((1.0 - e) / (1.0 + e)).sqrt();
    let e_sqrt_1me2 = e * (1.0 - e * e).sqrt();

    for i in 0..n {
        let theta = 2.0 * PI * (i as f64) / (n as f64);
        theta_co.push(theta);
        let t_norm = (2.0 * atan(sqrt_factor * tan(theta / 2.0))
            - e_sqrt_1me2 * sin(theta) / (1.0 + e * cos(theta)))
            / 2.0
            / PI;
        time_co.push(t_norm);
    }
    if n.is_multiple_of(2) {
        let mid_twice = time_co[n / 2] * 2.0;
        for t in &mut time_co[(n / 2 + 1)..n] {
            *t += mid_twice;
        }
    } else {
        for t in &mut time_co {
            if *t < -1.0e-15 {
                *t += 1.0;
            } else if *t < 0.0 {
                *t = 0.0;
            }
        }
    }
    Ok((theta_co, time_co))
}
