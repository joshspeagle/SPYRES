// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar helpers used by the translated `auto_diff` routines.
//!
//! `sgn` and `heaviside` follow `auto_diff/private/support_functions.f90:48-68`
//! at MESA `26.4.1`. `f_abs` and `f_sqrt` stand for Fortran `Abs` and `sqrt`,
//! while `f_max`, `f_min`, `f_max_mesa`, `f_min_mesa`, and `f_add_mesa` emulate
//! `gfortran`'s SSE2 `maxsd`/`minsd`/`addsd` lowering (`#1148`,
//! `#1176`, `#1250`). The mixed integer/real helpers of the same file
//! (`int_real_pow`, `int_int_pow`, `log_int`, `max_*_int`, `min_*_int`) follow
//! `support_functions.o` of the MESA `26.4.1` build (`#1301`).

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
/// (`maxsd dst, src`; `#1148`, `#1176`).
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
/// (`minsd dst, src`; `#1148`, `#1176`).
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
/// precedence when both operands are `NaN` (`#1148`, `#1250`).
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

/// Fortran `Min(a, b)` for `order2_gen`/`order3_gen` (`#1148`, `#1176`:
/// GCC emits swapped `minsd dst=b, src=a` in `2var_order2` and `2var_order3`).
#[inline]
#[must_use]
pub(crate) fn f_min(a: f64, b: f64) -> f64 {
    f_min_mesa(b, a)
}

/// `int_real_pow` (`support_functions.f90`): `pow(real(x), y)`.
#[inline]
#[must_use]
pub fn int_real_pow(x: i32, y: f64) -> f64 {
    spyres_math::pow(f64::from(x), y)
}

/// Failure of [`int_int_pow`] where upstream divides an integer by zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroToNegativePower;

/// `int_int_pow` (`support_functions.f90`): `z = x**y` with integer `x`,
/// `y`, converted to `real(dp)`. The build calls `_gfortran_pow_i4_i4`
/// (`libgfortran/generated/pow_i4_i4.c` of GCC 15.2.0, lines 33-69): `1` for
/// `y = 0`; for `y < 0`, `1` if `x = 1`, `+-1` if `x = -1` by the parity of
/// `y`, `0` otherwise; for `y > 0` square-and-multiply on the unsigned
/// exponent, with the 32-bit products wrapping as the machine's do.
///
/// # Errors
///
/// [`ZeroToNegativePower`] for `x = 0` with `y < 0`: upstream evaluates
/// `1 / x` with `x = 0` there, which is undefined (deferred issue pending).
#[inline]
pub fn int_int_pow(x: i32, y: i32) -> Result<f64, ZeroToNegativePower> {
    let mut x = x;
    let mut pow: i32 = 1;
    if y != 0 {
        if y < 0 {
            let r = if x == 1 {
                1
            } else if x == -1 {
                if y & 1 != 0 {
                    -1
                } else {
                    1
                }
            } else if x == 0 {
                return Err(ZeroToNegativePower);
            } else {
                0
            };
            return Ok(f64::from(r));
        }
        let mut u = y.cast_unsigned();
        loop {
            if u & 1 != 0 {
                pow = pow.wrapping_mul(x);
            }
            u >>= 1;
            if u != 0 {
                x = x.wrapping_mul(x);
            } else {
                break;
            }
        }
    }
    Ok(f64::from(pow))
}

/// `log_int` (`support_functions.f90`): `log(real(x))`.
#[inline]
#[must_use]
pub fn log_int(x: i32) -> f64 {
    spyres_math::log(f64::from(x))
}

/// `max_real_int`: `if (x > y) then z = x else z = y` with `y` converted
/// (`support_functions.o` `maxsd` with `x` as destination).
#[inline]
#[must_use]
pub fn max_real_int(x: f64, y: i32) -> f64 {
    let y = f64::from(y);
    if x > y {
        x
    } else {
        y
    }
}

/// `max_int_real`: `if (x > y) then z = x else z = y` with `x` converted.
#[inline]
#[must_use]
pub fn max_int_real(x: i32, y: f64) -> f64 {
    let x = f64::from(x);
    if x > y {
        x
    } else {
        y
    }
}

/// `min_int_real`: `if (x < y) then z = x else z = y` with `x` converted.
#[inline]
#[must_use]
pub fn min_int_real(x: i32, y: f64) -> f64 {
    let x = f64::from(x);
    if x < y {
        x
    } else {
        y
    }
}

/// `min_real_int`: `if (x < y) then z = x else z = y` with `y` converted.
#[inline]
#[must_use]
pub fn min_real_int(x: f64, y: i32) -> f64 {
    let y = f64::from(y);
    if x < y {
        x
    } else {
        y
    }
}
