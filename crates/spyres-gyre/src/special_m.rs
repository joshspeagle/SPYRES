// SPDX-License-Identifier: GPL-3.0-only
//! GYRE special functions (`math/special_m.fypp`): factorials, associated
//! Legendre functions and spherical harmonics.

// `!(abs(x) <= 1)` keeps upstream's NaN behaviour, and the products keep
// upstream's operand order.
#![allow(clippy::neg_cmp_op_on_partial_ord, clippy::assign_op_pattern)]

use crate::crmath::exp_c;
use crate::fcomplex::Cplx;
use crate::powi::powi_var;
use crate::GyreError;

/// `factorial(n)` (`gyre/gyre/src/math/special_m.fypp:47-62`):
/// `GAMMA(REAL(n+1, RD))`.
///
/// gfortran evaluates the `GAMMA` intrinsic with the C library's `tgamma`,
/// so this is glibc 2.39 `tgamma` ([`spyres_math::glibc::tgamma`]), which
/// is not the exact factorial from `n = 12` on. `@:ASSERT_DEBUG(n >= 0)` is
/// compiled out of the reference build, so a negative `n` reaches `tgamma`
/// (a pole for `n = -1`, the default NaN below); `n + 1` wraps as the
/// compiled integer addition does.
///
/// # Errors
///
/// None; the `Result` keeps the signature its callers use.
#[allow(clippy::unnecessary_wraps)]
pub fn factorial(n: i32) -> Result<f64, GyreError> {
    Ok(spyres_math::glibc::tgamma(f64::from(n.wrapping_add(1))))
}

/// Integer `2**k` (default integer kind, wrapping like the compiled code;
/// a negative exponent gives 0).
fn int_pow2(k: i32) -> i32 {
    u32::try_from(k).map_or(0, |e| 2_i32.wrapping_pow(e))
}

/// `(-1)**am` for an integer `am`.
fn int_pow_m1(am: i32) -> i32 {
    if am % 2 == 0 {
        1
    } else {
        -1
    }
}

/// `double_factorial(n)` (`special_m.fypp:66-97`).
///
/// # Errors
///
/// Errors of [`factorial`].
pub fn double_factorial(n: i32) -> Result<f64, GyreError> {
    if n == 0 {
        Ok(1.0)
    } else if n % 2 == 0 {
        let k = n / 2;
        Ok(f64::from(int_pow2(k)) * factorial(k)?)
    } else {
        let k = (n + 1) / 2;
        Ok(factorial(2 * k)? / (f64::from(int_pow2(k)) * factorial(k)?))
    }
}

/// `legendre_P(l, m, x)` (`special_m.fypp:101-159`): the associated
/// Legendre function with the Condon-Shortley phase.
///
/// # Errors
///
/// `Invalid x` (`@:ASSERT(abs(x) <= 1)`, `:117`) or errors of
/// [`factorial`].
pub fn legendre_p(l: i32, m: i32, x: f64) -> Result<f64, GyreError> {
    if !(x.abs() <= 1.0) {
        return Err(GyreError::Assert("Invalid x"));
    }
    let am = m.abs();
    let mut p;
    if am > l || l < 0 {
        p = 0.0;
    } else {
        let y = ((1.0 - x) * (1.0 + x)).sqrt();
        p = f64::from(int_pow_m1(am))
            * double_factorial(2 * am - 1)?
            * powi_var(y, am);
        if l > am {
            let mut p_1 = p;
            p = x * f64::from(2 * am + 1) * p_1;
            for k in (am + 2)..=l {
                let p_2 = p_1;
                p_1 = p;
                p = (f64::from(2 * k - 1) * x * p_1
                    - f64::from(k + am - 1) * p_2)
                    / f64::from(k - am);
            }
        }
    }
    if m < 0 {
        p = f64::from(int_pow_m1(am)) * factorial(l - am)? / factorial(l + am)?
            * p;
    }
    Ok(p)
}

/// `spherical_Y(l, m, theta, phi)` (`special_m.fypp:163-180`); `pi` is
/// `PI` from `init_math`.
///
/// # Errors
///
/// Errors of [`legendre_p`] and [`factorial`].
pub fn spherical_y(
    l: i32,
    m: i32,
    theta: f64,
    phi: f64,
    pi: f64,
) -> Result<Cplx, GyreError> {
    let norm = (f64::from(2 * l + 1) / (4.0 * pi) * factorial(l - m)?
        / factorial(l + m)?)
    .sqrt();
    let p = norm * legendre_p(l, m, spyres_math::cos(theta))?;
    Ok(Cplx::real_mul(p, exp_c(Cplx::new(0.0, f64::from(m) * phi))))
}
