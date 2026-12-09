//! The floating-point kind an `interp_1d` routine runs in: `f64`
//! (`real(dp)`) or `f32` (default `real`, the `_sg` files).

use std::ops::{Add, Div, Mul, Neg, Sub};

/// `real(dp)` or default `real` arithmetic. Every operation is a single
/// IEEE-754 operation of that width; there is no fused multiply-add.
pub trait Real:
    Copy
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// `true` for default `real` (the `_sg` files), where a few lines differ
    /// from the `dp` files.
    const IS_SINGLE: bool;
    /// `true` for `type(auto_diff_real_2var_order1)` (the `_autodiff` files),
    /// where a few lines differ from the `dp` files.
    const IS_AD: bool = false;
    /// A real assigned to a variable of this kind (`f(3,nx) = 0d0`). Equal to
    /// [`Real::c`] except for the autodiff kind, where the stored value is
    /// a full `auto_diff` variable and later arithmetic on it is
    /// dual-with-dual rather than dual-with-real.
    #[must_use]
    #[inline]
    fn zero() -> Self {
        Self::int(0)
    }
    /// A literal. Dyadic literals (`0.5`, `1.5`, `2`) are exact in both
    /// kinds; the one non-dyadic literal, `tiny = 1e-20`, is unused.
    fn c(x: f64) -> Self;
    /// An integer converted to this kind (`3*x`, `2*x`).
    fn int(i: i32) -> Self;
    /// The value as `f64` (exact for both kinds), for diagnostics.
    #[must_use]
    fn to_f64(self) -> f64;
    /// `sqrt(x)` (`SQRT`/`DSQRT`: one correctly rounded IEEE operation).
    #[must_use]
    fn sqrt(self) -> Self;
    /// `abs(x)`.
    #[must_use]
    fn abs(self) -> Self;
    /// `sign(1d0, x)` / `sign(1.0, x)` / `dsign(1d0, x)` under gfortran
    /// `-fno-sign-zero`: `0.0` and `-0.0` both yield `+1`, while nonzero and
    /// negative NaN yield `copysign(1.0, x)`.
    #[must_use]
    fn sign1(self) -> Self;
    /// `min(a, b)` as `if (a < b) a else b` (the `minsd` order, `b` on a
    /// NaN operand).
    #[inline]
    fn min2(a: Self, b: Self) -> Self {
        if a < b {
            a
        } else {
            b
        }
    }
    /// `max(a, b)` as `if (a > b) a else b`.
    #[inline]
    fn max2(a: Self, b: Self) -> Self {
        if a > b {
            a
        } else {
            b
        }
    }
    /// Strictly IEEE-ordered addition matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        self + rhs
    }
    /// Strictly IEEE-ordered subtraction matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        self - rhs
    }
    /// Strictly IEEE-ordered multiplication matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        self * rhs
    }
    /// Strictly IEEE-ordered division matching x86 MESA SSE NaN propagation.
    #[must_use]
    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        self / rhs
    }
}

impl Real for f64 {
    const IS_SINGLE: bool = false;
    #[inline]
    fn c(x: f64) -> Self {
        x
    }
    #[inline]
    fn int(i: i32) -> Self {
        f64::from(i)
    }
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn sqrt(self) -> Self {
        spyres_autodiff::f_sqrt_mesa(self)
    }
    #[inline]
    fn add_strict(self, rhs: Self) -> Self {
        spyres_autodiff::f_add_mesa(self, rhs)
    }
    #[inline]
    fn sub_strict(self, rhs: Self) -> Self {
        spyres_autodiff::f_sub_mesa(self, rhs)
    }
    #[inline]
    fn mul_strict(self, rhs: Self) -> Self {
        spyres_autodiff::f_mul_mesa(self, rhs)
    }
    #[inline]
    fn div_strict(self, rhs: Self) -> Self {
        spyres_autodiff::f_div_mesa(self, rhs)
    }
    #[inline]
    fn abs(self) -> Self {
        f64::abs(self)
    }
    #[inline]
    fn sign1(self) -> Self {
        // MESA compiles with -fno-sign-zero, so gfortran SIGN(1d0, -0d0) returns +1.0
        // (e.g. interp_1d/private/interp_1d_misc.f90:613).
        if self == 0.0 {
            1.0
        } else {
            f64::copysign(1.0, self)
        }
    }
}

impl Real for f32 {
    const IS_SINGLE: bool = true;
    #[inline]
    #[allow(clippy::cast_possible_truncation)]
    fn c(x: f64) -> Self {
        x as f32
    }
    #[inline]
    #[allow(clippy::cast_precision_loss)]
    fn int(i: i32) -> Self {
        i as f32
    }
    #[inline]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        f32::sqrt(self)
    }
    #[inline]
    fn abs(self) -> Self {
        f32::abs(self)
    }
    #[inline]
    fn sign1(self) -> Self {
        // MESA compiles with -fno-sign-zero, so gfortran SIGN(1.0, -0.0) returns +1.0
        // (e.g. interp_1d/private/interp_1d_pm_sg.f90:284,295).
        if self == 0.0 {
            1.0
        } else {
            f32::copysign(1.0, self)
        }
    }
}
