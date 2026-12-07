// SPDX-License-Identifier: GPL-3.0-only
//! GYRE tidal coefficients (`tide/tidal_coeff_m.fypp`): the tidal potential,
//! secular-evolution coefficients, Hansen coefficients and "orbital
//! quadrature".
//!
//! `x**n` with a variable integer `n` is `__powidf2` ([`powi_var`]), with a
//! constant `n` a GCC multiplication chain ([`powi_const`]), and
//! `real**real` the glibc `pow` of the reference build
//! ([`spyres_math::libm_pow`]). `hansen_X_RQ` and `orbit_quad_RQ` need
//! libquadmath `cosq`, `sinq`, `atan2q` and `acosq`, which are not ported.

use crate::constants::GyreConstants;
use crate::crmath::atan2;
use crate::grid::fmax;
use crate::model::EvolModel;
use crate::orbit_par_m::OrbitPar;
use crate::powi::{powi_const, powi_var};
use crate::special_m::spherical_y;
use crate::GyreError;

/// `TOL = 1E-12_RD` (`tidal_coeff_m.fypp:32`).
const TOL: f64 = 1e-12;

/// `N_MAX = 2**24` of `orbit_quad` (`:493`).
const N_MAX: i32 = 1 << 24;

/// `freq_scale(units, ml)` for an evolutionary model
/// (`common/freq_m.fypp:104-150`).
///
/// # Errors
///
/// `Invalid frequency units` for units other than `HZ`, `UHZ`,
/// `RAD_PER_SEC`, `CYC_PER_DAY`, `NONE` and `CRITICAL`.
fn freq_scale_model(
    units: &str,
    ml: &EvolModel,
    k: &GyreConstants,
) -> Result<f64, GyreError> {
    let base = || -> Result<f64, GyreError> {
        Ok((k.g_gravity * ml.m_star / powi_const(ml.r_star, 3)?).sqrt())
    };
    Ok(match units {
        "HZ" => base()? / k.math.twopi,
        "UHZ" => base()? * 1e6 / k.math.twopi,
        "RAD_PER_SEC" => base()?,
        "CYC_PER_DAY" => base()? * 86400.0 / k.math.twopi,
        "NONE" => 1.0,
        "CRITICAL" => (27.0_f64 / 8.0).sqrt(),
        _ => return Err(GyreError::Abort("Invalid frequency units")),
    })
}

/// `tidal_Phi_T` (`:68-95`): the tidal forcing potential at `x`, in units
/// of `G*M/R`.
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`tidal_r_a`].
pub fn tidal_phi_t(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    x: f64,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let r_a = tidal_r_a(ml, k, or_p)?;
    let eps_t = powi_const(r_a, 3)? * or_p.q;
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    Ok(-(eps_t * cbar * powi_var(x, l)))
}

/// `tidal_dPhi_T` (`:99-127`): the gradient `dPhi_T/dx`.
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`tidal_r_a`].
pub fn tidal_dphi_t(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    x: f64,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let r_a = tidal_r_a(ml, k, or_p)?;
    let eps_t = powi_const(r_a, 3)? * or_p.q;
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    Ok(-(eps_t * cbar * f64::from(l) * powi_var(x, l - 1)))
}

/// `tidal_Omega_orb` (`:131-145`): the dimensionless orbital frequency.
///
/// # Errors
///
/// Invalid frequency units.
pub fn tidal_omega_orb(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
) -> Result<f64, GyreError> {
    Ok(or_p.omega_orb / freq_scale_model(&or_p.omega_orb_units, ml, k)?)
}

/// `tidal_R_a` (`:149-167`): the ratio of the stellar radius to the
/// semi-major axis.
///
/// # Errors
///
/// Errors of [`tidal_omega_orb`].
pub fn tidal_r_a(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
) -> Result<f64, GyreError> {
    let omega_orb = tidal_omega_orb(ml, k, or_p)?;
    Ok(spyres_math::libm_pow(
        powi_const(omega_orb, 2)? / (1.0 + or_p.q),
        1.0 / 3.0,
    ))
}

/// `tidal_cbar` (`:171-195`): the tidal potential coefficient.
///
/// # Errors
///
/// Errors of [`hansen_x`], [`tidal_r_a`] and [`spherical_y`].
pub fn tidal_cbar(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let r_a = tidal_r_a(ml, k, or_p)?;
    let x_1 = hansen_x(or_p, -(l + 1), -m, -kk)?;
    // REAL(CONJG(Y)) is the real part of Y.
    let y = spherical_y(l, m, k.math.halfpi, 0.0, k.math.pi)?;
    Ok((4.0 * k.math.pi / f64::from(2 * l + 1))
        * powi_var(r_a, l - 2)
        * y.re
        * x_1)
}

/// `tidal_Gbar_1` (`:199-237`).
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`hansen_x`].
pub fn tidal_gbar_1(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    let y = spherical_y(l, m, k.math.halfpi, 0.0, k.math.pi)?.re;
    let x_1m1 = hansen_x(or_p, -(l + 1), -m - 1, -kk)?;
    let x_1p1 = hansen_x(or_p, -(l + 1), -m + 1, -kk)?;
    let x_2m1 = hansen_x(or_p, -(l + 2), -m - 1, -kk)?;
    let x_2p1 = hansen_x(or_p, -(l + 2), -m + 1, -kk)?;
    let e = or_p.e;
    let e2 = powi_const(e, 2)?;
    Ok(cbar
        * y
        * (0.5 * f64::from(l + 1) * (x_2m1 + x_2p1)
            + 0.5 * f64::from(m) * (x_2m1 - x_2p1)
            + 0.5 * f64::from(m) / (1.0 - e2) * (x_1m1 - x_1p1))
        * (1.0 - e2).sqrt()
        / e)
}

/// `tidal_Gbar_2` (`:241-276`).
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`hansen_x`].
pub fn tidal_gbar_2(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    let y = spherical_y(l, m, k.math.halfpi, 0.0, k.math.pi)?.re;
    let x_2m1 = hansen_x(or_p, -(l + 2), -m - 1, -kk)?;
    let x_2p1 = hansen_x(or_p, -(l + 2), -m + 1, -kk)?;
    let x_3 = hansen_x(or_p, -(l + 3), -m, -kk)?;
    let e = or_p.e;
    let e2 = powi_const(e, 2)?;
    Ok(-2.0
        * cbar
        * y
        * (0.5 * f64::from(l + 1) * e * (x_2m1 - x_2p1)
            + f64::from(m) * (1.0 - e2) * x_3)
        / (1.0 - e2).sqrt())
}

/// `tidal_Gbar_3` (`:280-318`).
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`hansen_x`].
pub fn tidal_gbar_3(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    let y = spherical_y(l, m, k.math.halfpi, 0.0, k.math.pi)?.re;
    let x_1 = hansen_x(or_p, -(l + 1), -m, -kk)?;
    let x_2m1 = hansen_x(or_p, -(l + 2), -m - 1, -kk)?;
    let x_2p1 = hansen_x(or_p, -(l + 2), -m + 1, -kk)?;
    let x_3 = hansen_x(or_p, -(l + 3), -m, -kk)?;
    let e = or_p.e;
    let e2 = powi_const(e, 2)?;
    Ok(-cbar
        * y
        * (0.5 * f64::from(l + 1) * e * (x_2m1 - x_2p1)
            + f64::from(m) * (1.0 - e2) * x_3
            - f64::from(m) * x_1)
        * (1.0 - e2).sqrt()
        / e)
}

/// `tidal_Gbar_4` (`:322-346`).
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`tidal_r_a`].
pub fn tidal_gbar_4(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    let r_a = tidal_r_a(ml, k, or_p)?;
    Ok(f64::from(m * (2 * l + 1)) / (4.0 * k.math.pi)
        * powi_var(r_a, 2 - l)
        * powi_const(cbar, 2)?)
}

/// `tidal_Gbar_E` (`:350-374`).
///
/// # Errors
///
/// Errors of [`tidal_cbar`] and [`tidal_r_a`].
pub fn tidal_gbar_e(
    ml: &EvolModel,
    k: &GyreConstants,
    or_p: &OrbitPar,
    l: i32,
    m: i32,
    kk: i32,
) -> Result<f64, GyreError> {
    let cbar = tidal_cbar(ml, k, or_p, l, m, kk)?;
    let r_a = tidal_r_a(ml, k, or_p)?;
    Ok(f64::from(2 * l + 1) / (4.0 * k.math.pi)
        * powi_var(r_a, 2 - l)
        * powi_const(cbar, 2)?)
}

/// `hansen_X` (`:378-434`): the Hansen coefficient `X_nmk`.
///
/// # Errors
///
/// `too many iterations` or CRMATH `atan2` errors from [`orbit_quad`].
pub fn hansen_x(
    or_p: &OrbitPar,
    n: i32,
    m: i32,
    k: i32,
) -> Result<f64, GyreError> {
    let e = or_p.e;
    if powi_const(e, 2)? > f64::EPSILON {
        let s = fmax(powi_var(1.0 - e, -n - 2), powi_var(1.0 + e, -n - 2));
        let (pi, twopi) = (pi_twopi().0, pi_twopi().1);
        let f = |ua: f64, ma: f64, e: f64| -> f64 {
            // hansen_X_f_ (`:417-432`)
            crate::intrinsics::cos(f64::from(m) * ua - f64::from(k) * ma)
                / (s * powi_var(1.0 + e * crate::intrinsics::cos(ua), n + 2))
        };
        let quad = orbit_quad(&f, e, TOL, Some(2 * k.abs()), pi)?;
        Ok(
            spyres_math::libm_pow(1.0 - powi_const(e, 2)?, f64::from(n) + 1.5)
                / twopi
                * s
                * quad,
        )
    } else if m == k {
        Ok(1.0)
    } else {
        Ok(0.0)
    }
}

/// `PI` and `TWOPI` of `init_math`.
fn pi_twopi() -> (f64, f64) {
    let c = crate::math_m::MathConstants::init();
    (c.pi, c.twopi)
}

/// `hansen_X_RQ` (`:438-494`).
///
/// # Errors
///
/// Always [`GyreError::Unported`]: it evaluates `cos`, `sin`, `atan2` and
/// `acos` in quadruple precision (libquadmath).
pub fn hansen_x_rq(
    _or_p: &OrbitPar,
    _n: i32,
    _m: i32,
    _k: i32,
) -> Result<f64, GyreError> {
    Err(GyreError::Unported {
        what: "hansen_X_RQ (libquadmath cosq, sinq, atan2q)",
        at: "tide/tidal_coeff_m.fypp:438-494",
    })
}

/// `orbit_quad` (`:498-603`): the integral over the true anomaly of an
/// even function `f(ua, Ma, e)`, by repeated refinement; `pi` is `PI`.
///
/// # Errors
///
/// `too many iterations` (`@:ASSERT`) or CRMATH `atan2` errors.
pub fn orbit_quad(
    f: &dyn Fn(f64, f64, f64) -> f64,
    e: f64,
    tol: f64,
    n_min: Option<i32>,
    pi: f64,
) -> Result<f64, GyreError> {
    let mut n: i32 = 1;
    let mut i = pi * (f(0.0, 0.0, e) + f(pi, pi, e)) / 2.0;
    let e_fac = ((1.0 - e) * (1.0 + e)).sqrt();
    let anomaly = |ua: f64| -> Result<f64, GyreError> {
        let ea = atan2(e_fac * crate::intrinsics::sin(ua), e + crate::intrinsics::cos(ua))?;
        Ok(ea - e * crate::intrinsics::sin(ea))
    };
    loop {
        let mut s = 0.0_f64;
        for j in 1..=n {
            let two_n = f64::from(2 * n);
            let jj = f64::from(2 * j);
            for off in [1.5, 1.0, 0.5] {
                let ua = pi * (jj - off) / two_n;
                let ma = anomaly(ua)?;
                s += f(ua, ma, e);
            }
        }
        let d_i = pi * s / f64::from(4 * n) - 0.75 * i;
        i += d_i;
        n *= 4;
        if n > N_MAX {
            return Err(GyreError::Assert("too many iterations"));
        }
        let d_i_conv = fmax(tol, 2.0 * f64::EPSILON);
        if d_i.abs() < d_i_conv {
            if let Some(nm) = n_min {
                if n >= nm {
                    break;
                }
            } else {
                break;
            }
        }
    }
    Ok(2.0 * i)
}

/// `orbit_quad_RQ` (`:607-712`).
///
/// # Errors
///
/// Always [`GyreError::Unported`]: quadruple-precision trigonometry
/// (libquadmath) is not ported.
pub fn orbit_quad_rq() -> Result<f64, GyreError> {
    Err(GyreError::Unported {
        what: "orbit_quad_RQ (libquadmath cosq, sinq, atan2q, acosq)",
        at: "tide/tidal_coeff_m.fypp:607-712",
    })
}
