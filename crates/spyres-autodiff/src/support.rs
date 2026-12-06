// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar helpers used by the translated `auto_diff` routines.
//!
//! `sgn` and `heaviside` follow `auto_diff/private/support_functions.f90:48-68`
//! at MESA `26.4.1`. `f_abs` and `f_sqrt` stand for Fortran `Abs` and `sqrt`,
//! while `f_max`, `f_min`, `f_max_mesa`, `f_min_mesa`, and `f_add_mesa` emulate
//! `gfortran`'s SSE2 `maxsd`/`minsd`/`addsd` lowering (`DECISIONS #108`, `#1148`,
//! `#1176`, `#1250`).

/// `sgn` (`support_functions.f90:48-57`): `-1`, `0` or `1`; a `NaN` argument
/// takes the last branch.
#[inline]
#[must_use]
pub(crate) fn sgn(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        1.0
    }
}

/// `Heaviside` (`support_functions.f90:59-68`): `0`, `0.5` at zero, `1`; a
/// `NaN` argument takes the last branch.
#[inline]
#[must_use]
pub fn heaviside(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else if x == 0.0 {
        0.5
    } else {
        1.0
    }
}

/// Fortran `Abs` of a real.
#[inline]
#[must_use]
pub(crate) fn f_abs(x: f64) -> f64 {
    x.abs()
}

/// Fortran `sqrt` of a real (IEEE correctly rounded).
#[inline]
#[must_use]
pub(crate) fn f_sqrt(x: f64) -> f64 {
    x.sqrt()
}

/// Fortran `Max(dst, src)` matching MESA `26.4.1` `libauto_diff.a`
/// (`maxsd dst, src`; `DECISIONS #108`, `#1148`, `#1176`).
///
/// Uses `if dst > src { dst } else { src }` rather than `f64::max` so hardware
/// `maxsd`/`minsd` NaN and `+-0.0` tie behavior (returning `src` when either
/// operand is `NaN` or on zero ties) is preserved without LLVM `maxnum` CSE.
#[inline]
#[must_use]
pub fn f_max_mesa(dst: f64, src: f64) -> f64 {
    if dst > src {
        dst
    } else {
        src
    }
}

/// Fortran `Min(dst, src)` matching MESA `26.4.1` `libauto_diff.a`
/// (`minsd dst, src`; `DECISIONS #108`, `#1148`, `#1176`).
#[inline]
#[must_use]
pub fn f_min_mesa(dst: f64, src: f64) -> f64 {
    if dst < src {
        dst
    } else {
        src
    }
}

/// Fortran `dst + src` matching MESA `26.4.1` SSE2 `addsd src, dst` NaN
/// precedence when both operands are `NaN` (`DECISIONS #108`, `#1250`).
///
/// Selects `dst` first on `NaN`, then `src`, avoiding LLVM commutative `fadd`
/// and `(-a)*x + b*y -> b*y - a*x` rewrites that drop `dst`'s `NaN` sign bit.
#[inline]
#[must_use]
pub fn f_add_mesa(dst: f64, src: f64) -> f64 {
    if dst.is_nan() {
        dst
    } else if src.is_nan() {
        src
    } else {
        dst + src
    }
}

/// Fortran `Max(a, b)` for `order2_gen`/`order3_gen` (`maxsd dst=a, src=b`).
#[inline]
#[must_use]
pub(crate) fn f_max(a: f64, b: f64) -> f64 {
    f_max_mesa(a, b)
}

/// Fortran `Min(a, b)` for `order2_gen`/`order3_gen` (`DECISIONS #108`, `#1176`:
/// GCC emits swapped `minsd dst=b, src=a` in `2var_order2` and `2var_order3`).
#[inline]
#[must_use]
pub(crate) fn f_min(a: f64, b: f64) -> f64 {
    f_min_mesa(b, a)
}
