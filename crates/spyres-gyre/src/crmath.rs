// SPDX-License-Identifier: GPL-3.0-only
//! CRMATH 1.2 composites that GYRE 8.1 and the SDK LAPACK call, built only
//! from `spyres-math` primitives.
//!
//! Sources: `crmath_r_dp.f90` and `crmath_c_dp.f90` of CRMATH 1.2 (git commit
//! `3820ff0532fa88137086d56c383cb23a5cef14b2`, the version vendored by the MESA
//! SDK `26.6.1`). Each routine follows the Fortran operation order; the
//! complex products use the gfortran expansions of [`crate::fcomplex`].
//! The real elementary functions route through `spyres-math`, whose
//! strict mode calls the same `crlibm` entry points as CRMATH (`log_rz`,
//! `exp_rd`, `cos_rz`, `sin_rz`, `atan_rz`, `acos_rd`).

use crate::fcomplex::Cplx;
use crate::GyreNumError;

/// CRMATH `HALFPI_DP` (`crmath.f90:30`, `1.5707963267948966192_DP`).
pub const HALFPI_DP: f64 = f64::from_bits(0x3FF9_21FB_5444_2D18);
/// CRMATH `PI_DP` (`crmath.f90:28`, `3.1415926535897932385_DP`).
pub const PI_DP: f64 = f64::from_bits(0x4009_21FB_5444_2D18);

/// CRMATH `hypot_r_r_dp_` (`crmath_r_dp.f90:187-202`).
#[must_use]
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    spyres_math::hypot(x, y)
}

/// CRMATH `atan2_r_r_dp_` (`crmath_r_dp.f90:296-311`).
///
/// This is CRMATH's own octant formula over `atan_rz`, which differs from
/// the Fortran intrinsic `atan2` that `spyres_math::atan2` reproduces.
///
/// # Errors
///
/// [`GyreNumError::Atan2Undefined`] when `x = y = 0` (or either is NaN):
/// upstream falls through every branch and returns an unset result
/// (`#169`, deferred `#196`).
///
/// Operand order follows the reference object (`crmath_r_dp.o` in the MESA
/// SDK `libcrmath.a`, `atan2_r_r_dp_`): `divsd` with `y` in the destination
/// for `y / x` (`+0xd6`, `+0x12c`) and `x` in the destination for `x / y`
/// (`+0xf6`, `+0x150`), so `±Inf / ±Inf` gives the `x86_64` default NaN on
/// every machine (`#165`); `subsd` with the constant `±HALFPI_DP` in the
/// destination (`+0x11a`, `+0x170`) and `addsd` with `atan` in the
/// destination (`+0x140`).
#[allow(clippy::float_cmp)]
pub fn atan2(y: f64, x: f64) -> Result<f64, GyreNumError> {
    use spyres_math::{f_add_mesa, f_div_mesa, f_sub_mesa};
    if x > 0.0 {
        Ok(spyres_math::atan(f_div_mesa(y, x)))
    } else if y > 0.0 {
        Ok(f_sub_mesa(HALFPI_DP, spyres_math::atan(f_div_mesa(x, y))))
    } else if y < 0.0 {
        Ok(f_sub_mesa(-HALFPI_DP, spyres_math::atan(f_div_mesa(x, y))))
    } else if x < 0.0 {
        Ok(f_add_mesa(spyres_math::atan(f_div_mesa(y, x)), PI_DP))
    } else {
        Err(GyreNumError::Atan2Undefined { y, x })
    }
}

/// CRMATH `abs_c_dp_` (`crmath_c_dp.f90:111-117`): `hypot(re, im)`.
#[must_use]
#[inline]
pub fn abs_c(z: Cplx) -> f64 {
    hypot(z.re, z.im)
}

/// CRMATH `sqrt_c_dp_` (`crmath_c_dp.f90:65-107`).
#[must_use]
#[allow(clippy::float_cmp)]
pub fn sqrt_c(z: Cplx) -> Cplx {
    if z.im == 0.0 {
        if z.re < 0.0 {
            Cplx::new(0.0, spyres_math::f_sqrt_mesa(-z.re).copysign(z.im))
        } else {
            Cplx::new(spyres_math::f_sqrt_mesa(z.re), 0.0_f64.copysign(z.im))
        }
    } else if z.re == 0.0 {
        let r =
            spyres_math::f_sqrt_mesa(spyres_math::f_mul_mesa(0.5, z.im.abs()));
        Cplx::new(r, r.copysign(z.im))
    } else {
        let d = hypot(z.re, z.im);
        let (r, s) = if z.re > 0.0 {
            let r = spyres_math::f_sqrt_mesa(spyres_math::f_add_mesa(
                spyres_math::f_mul_mesa(0.5, d),
                spyres_math::f_mul_mesa(0.5, z.re),
            ));
            let s =
                spyres_math::f_div_mesa(spyres_math::f_mul_mesa(0.5, z.im), r);
            (r, s)
        } else {
            let s = spyres_math::f_sqrt_mesa(spyres_math::f_sub_mesa(
                spyres_math::f_mul_mesa(0.5, d),
                spyres_math::f_mul_mesa(0.5, z.re),
            ));
            let r =
                spyres_math::f_div_mesa(spyres_math::f_mul_mesa(0.5, z.im), s)
                    .abs();
            (r, s)
        };
        Cplx::new(r, s.copysign(z.im))
    }
}

/// CRMATH `exp_c_dp_` (`crmath_c_dp.f90:45-51`):
/// `exp(re) * CMPLX(cos(im), sin(im))`.
#[must_use]
#[inline]
pub fn exp_c(z: Cplx) -> Cplx {
    let e = spyres_math::exp(z.re);
    Cplx::real_mul(e, Cplx::new(spyres_math::cos(z.im), spyres_math::sin(z.im)))
}

/// CRMATH `log_c_dp_` (`crmath_c_dp.f90:21-27`):
/// `CMPLX(log(abs(z)), atan2(im, re))`.
///
/// # Errors
///
/// [`GyreNumError::Atan2Undefined`] for `z = 0`.
pub fn log_c(z: Cplx) -> Result<Cplx, GyreNumError> {
    let lr = spyres_math::log(abs_c(z));
    Ok(Cplx::new(lr, atan2(z.im, z.re)?))
}

/// CRMATH `atan_c_dp_` (`crmath_c_dp.f90:177-183`, CRMATH 1.2):
/// `I*log((I + x)/(I - x))/2`, in the SSE operand order of the SDK's
/// `crmath_c_dp.o` (`__crmath_MOD_atan_c_dp_`): Smith's division branching
/// on `|Im(I - x)| > |Re(I - x)|` (`comisd`/`jbe`, NaN taking the second
/// branch), the product with `I` kept with its zero terms, and the division
/// by 2 as a multiplication by 0.5.
///
/// # Errors
///
/// Errors of [`log_c`].
pub fn atan_c(x: Cplx) -> Result<Cplx, GyreNumError> {
    use spyres_math::{
        f_add_mesa as add, f_div_mesa as div, f_mul_mesa as mul,
        f_sub_mesa as sub,
    };
    let (nr, ni) = (add(0.0, x.re), add(1.0, x.im));
    let (dr, di) = (sub(0.0, x.re), sub(1.0, x.im));
    let q = if di.abs() > dr.abs() {
        let r = div(dr, di);
        let den = add(mul(r, dr), di);
        Cplx::new(div(add(mul(r, nr), ni), den), div(sub(mul(r, ni), nr), den))
    } else {
        let r = div(di, dr);
        let den = add(mul(di, r), dr);
        Cplx::new(div(add(nr, mul(r, ni)), den), div(sub(ni, mul(r, nr)), den))
    };
    let l = log_c(q)?;
    // I*log(...): (0*lr - 1*li, 0*li + 1*lr) as (lr*0 - li, li*0 + lr)
    let z_re = sub(mul(l.re, 0.0), l.im);
    let z_im = add(mul(l.im, 0.0), l.re);
    // (...)/2 with the real divisor widened: (z_re + z_im*0)/2, (z_im - z_re*0)/2
    Ok(Cplx::new(
        mul(add(mul(z_im, 0.0), z_re), 0.5),
        mul(0.5, sub(z_im, mul(z_re, 0.0))),
    ))
}

#[cfg(test)]
mod tests {
    use super::atan2;
    use spyres_math::{with_numerics_mode, NumericsMode};

    #[test]
    fn atan2_of_two_infinities_gives_the_x86_default_nan() {
        with_numerics_mode(NumericsMode::Strict, || {
            let inf = f64::INFINITY;
            // `y / x` (x > 0) and `x / y` (y > 0, y < 0) are `Inf / Inf`.
            for (y, x) in [(inf, inf), (-inf, inf), (inf, -inf), (-inf, -inf)] {
                assert_eq!(
                    atan2(y, x).unwrap().to_bits(),
                    0xFFF8_0000_0000_0000,
                    "atan2({y}, {x})"
                );
            }
        });
    }
}
