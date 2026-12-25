// SPDX-License-Identifier: GPL-3.0-or-later
//! Ritter (1988) optically thin Roche-lobe overflow mass-transfer kernels,
//! pressure scale-height ratio, eccentric phase averaging, and Kolb & Ritter
//! (1990) `F_3(Gamma_1)`.
//!
//! Matches `spyres-binary::physics::mdot` (from MESA
//! `binary/private/binary_mdot.f90`) bit for bit. Masses are in `g`, radii
//! and scale heights in `cm`, densities in `g cm^-3`, pressures in
//! `dyn cm^-2`, temperatures in `K`, mean molecular weight `mu_surf`
//! dimensionless, and mass-transfer rates in `g s^-1` (`<= 0`).

use spyres_const::{KERG, MP, PI, STANDARD_CGRAV};
use spyres_math::{cos, exp, f_max_mesa, f_min_mesa, log10, pow, pow2, pow3};

use crate::orbit::build_anomaly_grid;

/// Evaluates the Ritter (1988, A&A 202, 93) optically thin Roche-lobe overflow
/// mass-transfer rate `mdot_thin <= 0` (`g s^-1`).
///
/// When `is_kolb_scheme` is `true` and `r_donor > rl_donor`, caps the
/// exponential factor at unity so it joins continuously onto the Kolb & Ritter
/// (1990) optically thick branch (`binary_mdot.f90:685-727`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[must_use]
pub fn eval_ritter_mdot_thin(
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    rl_donor: f64,
    rho_surf: f64,
    p_surf: f64,
    t_surf: f64,
    mu_surf: f64,
    is_kolb_scheme: bool,
) -> f64 {
    ritter_mdot_thin_kernel(
        m_donor,
        m_accretor,
        r_donor,
        rl_donor,
        rho_surf,
        p_surf,
        t_surf,
        mu_surf,
        is_kolb_scheme,
        false,
    )
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn ritter_mdot_thin_kernel(
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    rl_donor: f64,
    rho_surf: f64,
    p_surf: f64,
    t_surf: f64,
    mu_surf: f64,
    is_kolb_scheme: bool,
    eccentric_order: bool,
) -> f64 {
    let v_th = (KERG * t_surf / (MP * mu_surf)).sqrt();
    let q = m_accretor / m_donor;
    // Operand order matches `binary_mdot.o:0xa81..0xa85` (circular) and
    // `binary_mdot.o:0x21f3..0x2209` (eccentric) for SSE NaN parity.
    let q1 = if eccentric_order {
        f_min_mesa(f_max_mesa(0.5, q), 10.0)
    } else {
        f_min_mesa(10.0, f_max_mesa(0.5, q))
    };
    let f1 = 1.23 + 0.5 * log10(q1);
    let c = 2.0 * PI / exp(0.5);
    let mdot0 = if eccentric_order {
        c * pow3(v_th) * rl_donor * rl_donor * rl_donor
            / (STANDARD_CGRAV * m_donor)
            * rho_surf
            * f1
    } else {
        let rl3 = rl_donor * rl_donor * rl_donor;
        c * v_th * v_th * v_th * rl3 / (STANDARD_CGRAV * m_donor)
            * rho_surf
            * f1
    };

    let hr = eval_ritter_h(m_donor, m_accretor, r_donor, rho_surf, p_surf);
    let ritter_exponent = (r_donor - rl_donor) / hr;

    if is_kolb_scheme && ritter_exponent > 0.0 {
        -mdot0
    } else {
        -mdot0 * exp(ritter_exponent)
    }
}

/// Evaluates the Ritter pressure scale height `H_R = H_P / gamma(q)` (`cm`;
/// `binary/private/binary_mdot.f90:704-714, 859-869`).
#[must_use]
pub fn eval_ritter_h(
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    rho_surf: f64,
    p_surf: f64,
) -> f64 {
    let grav = STANDARD_CGRAV * m_donor / pow2(r_donor);
    let hp = p_surf / (grav * rho_surf);
    let q = m_accretor / m_donor;
    // `maxsd 0.04, q` then `minsd 20.0, ...` for SSE NaN parity.
    let q2 = f_min_mesa(f_max_mesa(q, 0.04), 20.0);
    let log_q2 = log10(q2);
    let gamma_q = if q2 < 1.0 {
        0.954 + 0.025 * log_q2 - 0.038 * pow2(log_q2)
    } else {
        0.954 + 0.039 * log_q2 + 0.114 * pow2(log_q2)
    };
    hp / gamma_q
}

/// Evaluates the phase-averaged Ritter (1988) optically thin mass-transfer
/// rate `mdot_thin <= 0` (`g s^-1`) over an eccentric orbit using trapezoidal
/// integration across `anomaly_steps` true-anomaly points
/// (`binary_mdot.f90:833-896`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[must_use]
pub fn eval_ritter_mdot_eccentric(
    m_donor: f64,
    m_accretor: f64,
    r_donor: f64,
    rl_donor: f64,
    eccentricity: f64,
    rho_surf: f64,
    p_surf: f64,
    t_surf: f64,
    mu_surf: f64,
    is_kolb_scheme: bool,
    anomaly_steps: usize,
) -> f64 {
    if eccentricity <= 0.0 {
        return eval_ritter_mdot_thin(
            m_donor,
            m_accretor,
            r_donor,
            rl_donor,
            rho_surf,
            p_surf,
            t_surf,
            mu_surf,
            is_kolb_scheme,
        );
    }
    let (theta_co, time_co) = build_anomaly_grid(anomaly_steps, eccentricity);
    let n = theta_co.len();
    let one_m_e2 = 1.0 - eccentricity * eccentricity;
    let mut mdot_prev = 0.0_f64;
    let mut dm = 0.0_f64;
    for i in 0..n {
        let rl_i = rl_donor * one_m_e2 / (1.0 + eccentricity * cos(theta_co[i]));
        let mdot_i = ritter_mdot_thin_kernel(
            m_donor,
            m_accretor,
            r_donor,
            rl_i,
            rho_surf,
            p_surf,
            t_surf,
            mu_surf,
            is_kolb_scheme,
            true,
        );
        if i > 0 {
            #[allow(clippy::manual_midpoint)]
            {
                dm += 0.5 * (mdot_prev + mdot_i) * (time_co[i] - time_co[i - 1]);
            }
        }
        mdot_prev = mdot_i;
    }
    dm
}

/// Evaluates `F_3(Gamma_1) = sqrt(Gamma_1) * (2 / (Gamma_1 + 1))^((Gamma_1 + 1) / (2 * Gamma_1 - 2))`
/// (dimensionless) used in the Kolb & Ritter (1990) optically thick integrand
/// (`binary/private/binary_mdot.f90:744, 750`).
#[inline]
#[must_use]
pub fn kolb_f3(gamma1: f64) -> f64 {
    let g = gamma1;
    g.sqrt() * pow(2.0 / (g + 1.0), (g + 1.0) / (2.0 * g - 2.0))
}
