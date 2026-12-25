// SPDX-License-Identifier: GPL-3.0-or-later
//! Math policies used by the prototype kernels.
//!
//! [`NetMath`] extends [`MathPolicy`] with the roots the screening kernel
//! needs. `Exact` gives the bits of correctly rounded `pow` through
//! `spyres_next_num::roots`; [`PolyFast`] uses
//! the plain-arithmetic polynomials of `spyres_next_num::poly`.

use spyres_next_num::{poly, roots, Arithmetic, Exact, MathPolicy};

/// A math policy with cube roots.
pub trait NetMath: MathPolicy {
    /// `x^(1/3)`, `x > 0`.
    fn cbrt(x: f64) -> f64;
    /// `x^(-1/3)`, `x > 0`.
    fn rcbrt(x: f64) -> f64;
}

impl NetMath for Exact {
    /// crlibm `pow(x, 1/3)` bits by [`roots::cbrt_rn`] (`#2228`).
    #[inline]
    fn cbrt(x: f64) -> f64 {
        roots::cbrt_rn(x)
    }
    /// crlibm `pow(x, -1/3)` bits by [`roots::rcbrt_rn`] (`#2228`).
    #[inline]
    fn rcbrt(x: f64) -> f64 {
        roots::rcbrt_rn(x)
    }
}

/// Prototype `fast` policy: polynomial `exp` and Newton roots in plain
/// arithmetic, correctly rounded `ln`, `log10` and `pow` (not on the hot
/// path).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PolyFast;

impl MathPolicy for PolyFast {
    const ARITHMETIC: Arithmetic = Arithmetic::Fast;
    #[inline]
    fn exp(x: f64) -> f64 {
        poly::exp(x)
    }
    #[inline]
    fn ln(x: f64) -> f64 {
        Exact::ln(x)
    }
    #[inline]
    fn log10(x: f64) -> f64 {
        Exact::log10(x)
    }
    #[inline]
    fn pow(x: f64, y: f64) -> f64 {
        Exact::pow(x, y)
    }
    #[inline]
    fn mul_add(a: f64, b: f64, c: f64) -> f64 {
        a * b + c
    }
}

impl NetMath for PolyFast {
    #[inline]
    fn cbrt(x: f64) -> f64 {
        poly::cbrt(x)
    }
    #[inline]
    fn rcbrt(x: f64) -> f64 {
        poly::rcbrt(x)
    }
}
