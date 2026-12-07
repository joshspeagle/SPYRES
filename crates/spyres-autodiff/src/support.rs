// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar helpers used by the translated `auto_diff` routines.
//!
//! `sgn` and `heaviside` follow `auto_diff/private/support_functions.f90:48-68`
//! at MESA `26.4.1`. `f_abs` and `f_sqrt` stand for Fortran `Abs` and `sqrt`,
//! while `f_max`, `f_min`, `f_max_mesa`, `f_min_mesa`, and `f_add_mesa` emulate
//! `gfortran`'s SSE2 `maxsd`/`minsd`/`addsd` lowering (`#1148`,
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

pub use spyres_math::{f_add_mesa, f_max_mesa, f_min_mesa};

/// Fortran `Max(a, b)` for `order2_gen`/`order3_gen` (`maxsd dst=a, src=b`).
#[inline]
#[must_use]
pub(crate) fn f_max(a: f64, b: f64) -> f64 {
    f_max_mesa(a, b)
}

/// Fortran `Min(a, b)` for `order2_gen`/`order3_gen` (`#1148`, `#1176`:
/// GCC emits swapped `minsd dst=b, src=a` in `2var_order2` and `2var_order3`).
#[inline]
#[must_use]
pub(crate) fn f_min(a: f64, b: f64) -> f64 {
    f_min_mesa(b, a)
}
