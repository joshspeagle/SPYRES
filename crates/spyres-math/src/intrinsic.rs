// SPDX-License-Identifier: GPL-3.0-or-later
//! Alternative `INTRINSIC` math backend (`math/public/math_lib_intrinsic.f90`).
//!
//! MESA's active runtime defaults to `CRMATH` (`crate::scalar_ops` and
//! `crate::trig`). This unwired module transcribes MESA's alternative
//! Fortran-intrinsic backend (`MATH_BACKEND = "INTRINSIC"`) line-for-line
//! over Rust `f64` platform intrinsics via `crate::fast_ops`.

use std::sync::OnceLock;

use spyres_const::PI;

use crate::fast_ops;
use crate::pre_z::pre_z;

/// Upstream backend identifier (`math/public/math_lib_intrinsic.f90:32`).
pub const MATH_BACKEND: &str = "INTRINSIC";

/// Cached `ln(10.0)` initialized by `math_init`
/// (`math/public/math_lib_intrinsic.f90:91, 128`).
static LN10_M: OnceLock<f64> = OnceLock::new();

#[inline]
fn ln10_m() -> f64 {
    *LN10_M.get_or_init(|| fast_ops::ln(10.0))
}

/// Initialize the intrinsic backend cache and precomputed integer power table
/// (`math_init` in `math/public/math_lib_intrinsic.f90:126-132`).
pub fn math_init() {
    let _ = ln10_m();
    let _ = pre_z(1);
}

/// Domain-safe square root `SQRT(MAX(x, 0.0))`
/// (`safe_sqrt_` in `math/public/math_lib_intrinsic.f90:135-142`).
#[must_use]
#[inline]
pub fn safe_sqrt_(x: f64) -> f64 {
    (if x < 0.0 { 0.0 } else { x }).sqrt()
}

/// Domain-safe natural logarithm returning `-99.0` for non-finite `x` and
/// `LOG(MAX(1e-99, x))` otherwise
/// (`safe_log_` in `math/public/math_lib_intrinsic.f90:145-160`).
#[must_use]
#[inline]
pub fn safe_log_(x: f64) -> f64 {
    if x.is_finite() {
        fast_ops::ln(if x < 1.0e-99 { 1.0e-99 } else { x })
    } else {
        -99.0
    }
}

/// Domain-safe base-10 logarithm returning `-99.0` for non-finite `x` and
/// `LOG10(MAX(1e-99, x))` otherwise
/// (`safe_log10_` in `math/public/math_lib_intrinsic.f90:163-178`).
#[must_use]
#[inline]
pub fn safe_log10_(x: f64) -> f64 {
    if x.is_finite() {
        fast_ops::log10(if x < 1.0e-99 { 1.0e-99 } else { x })
    } else {
        -99.0
    }
}

/// Shifted natural logarithm `LOG(1.0 + x)`
/// (`log1p_` in `math/public/math_lib_intrinsic.f90:181-188`).
#[must_use]
#[inline]
pub fn log1p_(x: f64) -> f64 {
    fast_ops::ln(1.0 + x)
}

/// Base-2 logarithm `LOG(x) / LOG(2.0)`
/// (`log2_` in `math/public/math_lib_intrinsic.f90:191-198`).
#[must_use]
#[inline]
pub fn log2_(x: f64) -> f64 {
    fast_ops::ln(x) / fast_ops::ln(2.0)
}

/// Base-10 exponential matching `exp10_`
/// (`math/public/math_lib_intrinsic.f90:201-227`).
///
/// Exact integer powers use repeated multiplication by `10.0` (with reciprocal
/// when negative, capped at `400` iterations where IEEE-754 `f64` overflows to
/// `+inf` / underflows to `+0.0`); non-integer or out-of-range inputs evaluate
/// `EXP(x * ln10_m)`.
#[must_use]
#[inline]
#[allow(clippy::float_cmp)]
pub fn exp10_(x: f64) -> f64 {
    if x.is_finite()
        && x == x.floor()
        && (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x)
    {
        #[allow(clippy::cast_possible_truncation)]
        let ix = x as i32;
        let steps = ix.unsigned_abs().min(400);
        let mut exp10_x = 1.0_f64;
        for _ in 0..steps {
            exp10_x *= 10.0_f64;
        }
        if ix < 0 {
            1.0_f64 / exp10_x
        } else {
            exp10_x
        }
    } else {
        fast_ops::exp(x * ln10_m())
    }
}

/// Shifted exponential `EXP(x) - 1.0`
/// (`expm1_` in `math/public/math_lib_intrinsic.f90:230-237`).
#[must_use]
#[inline]
pub fn expm1_(x: f64) -> f64 {
    fast_ops::exp(x) - 1.0
}

/// Integer exponentiation `x ** iy`
/// (`pow_i_` in `math/public/math_lib_intrinsic.f90:240-248`).
#[must_use]
#[inline]
pub fn pow_i_(x: f64, iy: i32) -> f64 {
    fast_ops::powi(x, iy)
}

/// Real exponentiation `x ** y`
/// (`pow_r_` in `math/public/math_lib_intrinsic.f90:251-259`).
#[must_use]
#[inline]
pub fn pow_r_(x: f64, y: f64) -> f64 {
    fast_ops::powf(x, y)
}

/// Cosine of `x * PI` (`cospi_` in `math/public/math_lib_intrinsic.f90:262-269`).
#[must_use]
#[inline]
pub fn cospi_(x: f64) -> f64 {
    fast_ops::cos(x * PI)
}

/// Sine of `x * PI` (`sinpi_` in `math/public/math_lib_intrinsic.f90:272-279`).
#[must_use]
#[inline]
pub fn sinpi_(x: f64) -> f64 {
    fast_ops::sin(x * PI)
}

/// Tangent of `x * PI`
/// (`tanpi_` in `math/public/math_lib_intrinsic.f90:282-289`).
#[must_use]
#[inline]
pub fn tanpi_(x: f64) -> f64 {
    fast_ops::tan(x * PI)
}

/// Inverse cosine divided by `PI`
/// (`acospi_` in `math/public/math_lib_intrinsic.f90:292-299`).
#[must_use]
#[inline]
pub fn acospi_(x: f64) -> f64 {
    fast_ops::acos(x) / PI
}

/// Inverse sine divided by `PI`
/// (`asinpi_` in `math/public/math_lib_intrinsic.f90:302-309`).
#[must_use]
#[inline]
pub fn asinpi_(x: f64) -> f64 {
    fast_ops::asin(x) / PI
}

/// Inverse tangent divided by `PI`
/// (`atanpi_` in `math/public/math_lib_intrinsic.f90:312-319`).
#[must_use]
#[inline]
pub fn atanpi_(x: f64) -> f64 {
    fast_ops::atan(x) / PI
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke_intrinsic_backend_evaluates_all_routines() {
        math_init();
        assert_eq!(MATH_BACKEND, "INTRINSIC");
        assert_eq!(safe_sqrt_(-4.0), 0.0);
        assert_eq!(safe_sqrt_(9.0), 3.0);
        assert_eq!(safe_log_(f64::NAN), -99.0);
        assert_eq!(safe_log10_(f64::INFINITY), -99.0);
        assert!((safe_log10_(100.0) - 2.0).abs() < 1.0e-15);
        assert!((safe_log_(1.0) - 0.0).abs() < 1.0e-15);
        assert!((log1p_(0.0) - 0.0).abs() < 1.0e-15);
        assert!((log2_(8.0) - 3.0).abs() < 1.0e-14);
        assert_eq!(exp10_(3.0), 1000.0);
        assert_eq!(exp10_(-2.0), 0.01);
        assert!((exp10_(0.5) - 10.0_f64.sqrt()).abs() < 1.0e-14);
        assert!((expm1_(0.0) - 0.0).abs() < 1.0e-15);
        assert_eq!(pow_i_(2.0, 5), 32.0);
        assert!((pow_r_(9.0, 0.5) - 3.0).abs() < 1.0e-14);
        assert!((cospi_(1.0) + 1.0).abs() < 1.0e-15);
        assert!((sinpi_(0.5) - 1.0).abs() < 1.0e-15);
        assert!(tanpi_(0.0).abs() < 1.0e-15);
        assert!(acospi_(1.0).abs() < 1.0e-15);
        assert!((asinpi_(1.0) - 0.5).abs() < 1.0e-15);
        assert!((atanpi_(1.0) - 0.25).abs() < 1.0e-15);
    }
}
