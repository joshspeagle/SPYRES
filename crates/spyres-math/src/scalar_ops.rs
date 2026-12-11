// SPDX-License-Identifier: GPL-3.0-or-later
//! Scalar elementary, logarithmic, exponential, power, and FMA dispatch ops
//! (`math/public/math_lib_crmath.f90`, `math/public/math_lib_intrinsic.f90`,
//! `math/private/math_pown.f90`, `#165`).

use spyres_const::LN10;

use crate::crlibm;
use crate::fast_ops;
use crate::glibc;
use crate::mode::{is_strict, numerics_mode};
use crate::pre_z::pre_z;
use crate::sse_ops::{
    f_add_mesa, f_div_mesa, f_max_mesa, f_mul_mesa, f_sqrt_mesa,
};

/// Upstream MESA `MATH_BACKEND` constant (`math/public/math_lib_crmath.f90:34`).
pub const MATH_BACKEND: &str = "CRMATH";

/// Minimum positive floor applied by [`safe_log`] and [`safe_log10`]
/// (`math/public/math_lib_crmath.f90:139,157`).
pub const SAFE_LOG_FLOOR: f64 = 1.0e-99;

/// Fallback value returned by [`safe_log`] and [`safe_log10`] on non-finite
/// input (`math/public/math_lib_crmath.f90:135,153`).
pub const SAFE_LOG_BAD_RETURN: f64 = -99.0;

/// Exact IEEE-754 bit pattern of `ln10_m = log_rz(10.0_dp)` initialized by
/// `math_init` (`math/public/math_lib_crmath.f90:111`).
const LN10_CRMATH: f64 = f64::from_bits(0x4002_6bb1_bbb5_5515);

/// Initialize the math subsystem matching MESA's `math_init`
/// (`math/public/math_lib_crmath.f90:107-115`).
///
/// Calls `crlibm_init()`, ensures `numerics_mode` is initialized, and
/// populates the integer power lookup table `pre_z()`.
pub fn math_init() {
    let _ = crlibm::crlibm_init();
    let _ = numerics_mode();
    let _ = pre_z(1);
}

/// Evaluate `a * b + c` as two separate roundings in `NumericsMode::Strict`
/// and via hardware/software `f64::mul_add` in `NumericsMode::Fast` (`#165`).
///
/// In strict mode a NaN created from non-NaN arguments (`0 * Inf`,
/// `Inf - Inf`) is the `x86_64` default NaN `0xFFF8_0000_0000_0000` on every
/// machine (`#165`).
#[must_use]
#[inline]
pub fn fma(a: f64, b: f64, c: f64) -> f64 {
    if is_strict() {
        // No reference object: `a * b + c` in text order, the product in the
        // destination of the addition, so a NaN created by `0 * Inf` wins
        // over a NaN `c` as on `x86_64` (`#165`).
        f_add_mesa(f_mul_mesa(a, b), c)
    } else {
        fast_ops::mul_add(a, b, c)
    }
}

/// Compute the domain-safe square root $\sqrt{\max(x, 0)}$ matching
/// `math/public/math_lib_crmath.f90:118-125` (`gfortran` compiles
/// `max(x, 0._dp)` to `maxsd (%rdi), %xmm0` before `sqrtsd`, keeping `-0.0`
/// and quieting any NaN operand).
#[must_use]
#[inline]
pub fn safe_sqrt(x: f64) -> f64 {
    if x.is_nan() {
        f64::from_bits(x.to_bits() | 0x0008_0000_0000_0000)
    } else {
        f_max_mesa(0.0, x).sqrt()
    }
}

/// Compute the domain-safe natural logarithm $\ln(\max(10^{-99}, x))$ matching
/// `math/public/math_lib_crmath.f90:128-143`.
#[must_use]
#[inline]
pub fn safe_log(x: f64) -> f64 {
    if !x.is_finite() {
        return SAFE_LOG_BAD_RETURN;
    }
    log(f_max_mesa(x, SAFE_LOG_FLOOR))
}

/// Compute the domain-safe base-10 logarithm $\log_{10}(\max(10^{-99}, x))$
/// matching `math/public/math_lib_crmath.f90:146-161`.
///
/// # Examples
/// ```
/// use spyres_math::safe_log10;
///
/// assert_eq!(safe_log10(10.0), 1.0);
/// assert_eq!(safe_log10(0.0).to_bits(), 0xc058_bfff_ffff_ffff);
/// assert_eq!(safe_log10(f64::NAN), -99.0);
/// ```
#[must_use]
#[inline]
pub fn safe_log10(x: f64) -> f64 {
    if !x.is_finite() {
        return SAFE_LOG_BAD_RETURN;
    }
    log10(f_max_mesa(x, SAFE_LOG_FLOOR))
}

/// Evaluate `log_rz` unconditionally on the `Strict` (`CRMATH`) backend
/// (`math/public/math_lib_crmath.f90:65`, `crmath_r_dp.f90:127`) without
/// reading or mutating the process-wide `NumericsMode`.
#[must_use]
#[inline]
pub fn log_strict(x: f64) -> f64 {
    crlibm::log_rz(x)
}

/// Compute the natural logarithm $\ln(x)$ (`math/public/math_lib_crmath.f90:65`,
/// `crmath_r_dp.f90:127`).
#[must_use]
#[inline]
pub fn log(x: f64) -> f64 {
    if is_strict() {
        log_strict(x)
    } else {
        fast_ops::ln(x)
    }
}

/// Compute the base-10 logarithm $\log_{10}(x)$
/// (`math/public/math_lib_crmath.f90:67`, `crmath_r_dp.f90:157`).
#[must_use]
#[inline]
pub fn log10(x: f64) -> f64 {
    if is_strict() {
        crlibm::log10_rz(x)
    } else {
        fast_ops::log10(x)
    }
}

/// Compute the shifted natural logarithm $\ln(1 + x)$
/// (`math/public/math_lib_crmath.f90:69`, `crmath_r_dp.f90:137`).
#[must_use]
#[inline]
pub fn log1p(x: f64) -> f64 {
    if is_strict() {
        crlibm::log1p_rz(x)
    } else {
        fast_ops::ln_1p(x)
    }
}

/// Compute the base-2 logarithm $\log_{2}(x)$
/// (`math/public/math_lib_crmath.f90:70`, `crmath_r_dp.f90:147`).
#[must_use]
#[inline]
pub fn log2(x: f64) -> f64 {
    if is_strict() {
        crlibm::log2_rz(x)
    } else {
        fast_ops::log2(x)
    }
}

/// Compute the natural exponential $e^{x}$
/// (`math/public/math_lib_crmath.f90:71`, `crmath_r_dp.f90:167`).
#[must_use]
#[inline]
pub fn exp(x: f64) -> f64 {
    if is_strict() {
        crlibm::exp_rd(x)
    } else {
        fast_ops::exp(x)
    }
}

/// Compute the shifted exponential $e^{x} - 1$
/// (`math/public/math_lib_crmath.f90:73`, `crmath_r_dp.f90:177`).
#[must_use]
#[inline]
pub fn expm1(x: f64) -> f64 {
    if is_strict() {
        crlibm::expm1_rz(x)
    } else {
        fast_ops::exp_m1(x)
    }
}

/// Compute the base-10 exponential $10^{x}$ matching MESA's `exp10_`
/// (`math/public/math_lib_crmath.f90:164-190`).
#[must_use]
#[inline]
#[allow(clippy::float_cmp)]
pub fn exp10(x: f64) -> f64 {
    if is_strict() {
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
            crlibm::exp_rd(x * LN10_CRMATH)
        }
    } else {
        fast_ops::exp(x * LN10)
    }
}

/// Compute the Euclidean hypotenuse $\sqrt{x^{2} + y^{2}}$ matching `CRMATH`'s
/// `hypot_r_r_dp_` (`crmath_r_dp.f90:187-202`) in `NumericsMode::Strict` and
/// `f64::hypot` in `NumericsMode::Fast`.
///
/// Strict mode follows the reference object's operand order
/// (`crmath_r_dp.o`, `hypot_r_r_dp_+0x26..0x3a` and `+0x4c..0x60`): `divsd`
/// with the numerator in the destination, `r * r + 1`, and `mulsd` with the
/// larger magnitude in the destination, so `|x| == |y| == Inf` gives
/// `Inf / Inf`, the `x86_64` default NaN (`#165`).
#[must_use]
#[inline]
pub fn hypot(x: f64, y: f64) -> f64 {
    if is_strict() {
        let ax = x.abs();
        let ay = y.abs();
        // `r * r` is `mulsd %xmm1,%xmm1` (`+0x22a`, `+0x250`), `sqrtsd` at
        // `+0x236` and `+0x25c` (`crmath_r_dp.o`, `hypot_r_r_dp_`): `r * r`
        // has one NaN operand at most and `r * r + 1 >= 1`, so neither can
        // create a NaN, but they are routed so every step carries the SSE
        // rule (`#165`).
        if ax > ay {
            let r = f_div_mesa(y, x);
            f_mul_mesa(ax, f_sqrt_mesa(f_add_mesa(f_mul_mesa(r, r), 1.0_f64)))
        } else if ay == 0.0_f64 {
            0.0_f64
        } else {
            let r = f_div_mesa(x, y);
            f_mul_mesa(ay, f_sqrt_mesa(f_add_mesa(f_mul_mesa(r, r), 1.0_f64)))
        }
    } else {
        fast_ops::hypot(x, y)
    }
}

/// Evaluate `pow_r_` unconditionally on the `Strict` (`CRMATH`) backend
/// (`math/public/math_lib_crmath.f90:220-255`) without reading or mutating the
/// process-wide `NumericsMode`.
#[must_use]
#[inline]
#[allow(clippy::float_cmp)]
pub fn pow_strict(x: f64, y: f64) -> f64 {
    if x == 0.0_f64 {
        0.0_f64
    } else if y.is_finite() && y == y.floor() && y.abs() < 100.0_f64 {
        #[allow(clippy::cast_possible_truncation)]
        let iy = y as i32;
        let mut pow_x = 1.0_f64;
        for _ in 0..iy.unsigned_abs() {
            pow_x *= x;
        }
        if iy < 0 {
            1.0_f64 / pow_x
        } else {
            pow_x
        }
    } else {
        // `mulsd 0x8(%rsp),%xmm0` with `log(x)` in the destination
        // (`math_lib_crmath.o`, `pow_r_+0xd4`): `log(1) * ±Inf` and a NaN
        // from `log_rz` of a negative `x` give the `x86_64` default NaN
        // (`#165`).
        crlibm::exp_rd(f_mul_mesa(crlibm::log_rz(x), y))
    }
}

/// Raise `x` to a floating-point power $x^{y}$ matching MESA's `pow_r_`
/// (`math/public/math_lib_crmath.f90:220-255`) in `NumericsMode::Strict`.
#[must_use]
#[inline]
pub fn pow(x: f64, y: f64) -> f64 {
    if is_strict() {
        pow_strict(x, y)
    } else {
        fast_ops::powf(x, y)
    }
}

/// Evaluate `pow_i_` unconditionally on the `Strict` (`CRMATH`) backend,
/// rejecting `iy == i32::MIN` where Fortran `ABS(iy)` invokes signed integer
/// overflow UB (`math/public/math_lib_crmath.f90:193-217`, `#169`).
///
/// # Errors
/// Returns `Err` when `iy == i32::MIN` (`math/public/math_lib_crmath.f90:209`).
#[inline]
#[allow(clippy::float_cmp)]
pub fn try_powi_strict(x: f64, iy: i32) -> Result<f64, String> {
    if iy == i32::MIN {
        return Err(format!(
            "pow_i_ exponent {iy} (i32::MIN) overflows Fortran ABS(iy) \
             (math/public/math_lib_crmath.f90:209, #169)"
        ));
    }
    if x == 0.0_f64 {
        return Ok(0.0_f64);
    }
    // Under MESA's `-O2`, `pow_x = 1._dp; do i = 1, ABS(iy): pow_x = pow_x * x`
    // (`math/public/math_lib_crmath.f90:207-211`) peels the first odd factor as
    // `pow_x = x` without `1.0 * x`, preserving signaling NaNs when `iy == 1`.
    if iy == 1 {
        return Ok(x);
    }
    let n = iy.unsigned_abs();
    let mut pow_x = 1.0_f64;
    if x == 1.0_f64 {
        pow_x = 1.0_f64;
    } else if x == -1.0_f64 {
        pow_x = if (n & 1) == 0 { 1.0_f64 } else { -1.0_f64 };
    } else {
        for step in 0..n {
            let next = pow_x * x;
            if next.to_bits() == pow_x.to_bits() {
                pow_x = next;
                break;
            }
            if (next == 0.0_f64 || !next.is_finite()) && x < 0.0_f64 {
                let remaining = n - step - 1;
                pow_x = if (remaining & 1) == 1 { -next } else { next };
                break;
            }
            pow_x = next;
        }
    }
    if iy < 0 {
        Ok(1.0_f64 / pow_x)
    } else {
        Ok(pow_x)
    }
}

/// Evaluate `pow_i_` unconditionally on the `Strict` (`CRMATH`) backend
/// (`math/public/math_lib_crmath.f90:193-217`; `powi_strict(0.0, 0) == 0.0`)
/// without reading or mutating the process-wide `NumericsMode`.
///
/// # Panics
/// Panics if [`try_powi_strict`] returns an error (`iy == i32::MIN`, `#169`).
#[must_use]
#[inline]
pub fn powi_strict(x: f64, iy: i32) -> f64 {
    try_powi_strict(x, iy).unwrap_or_else(|e| panic!("{e}"))
}

/// Checked integer exponentiation $x^{n}$ matching MESA's `pow_i_`
/// (`math/public/math_lib_crmath.f90:193-217`; `#169` on `i32::MIN`) in
/// `NumericsMode::Strict`.
///
/// # Errors
/// Returns `Err` when `iy == i32::MIN` (`math/public/math_lib_crmath.f90:209`).
#[inline]
pub fn try_powi(x: f64, iy: i32) -> Result<f64, String> {
    if is_strict() {
        try_powi_strict(x, iy)
    } else if iy == i32::MIN {
        Err(format!(
            "pow_i_ exponent {iy} (i32::MIN) overflows Fortran ABS(iy) \
             (math/public/math_lib_crmath.f90:209, #169)"
        ))
    } else {
        Ok(fast_ops::powi(x, iy))
    }
}

/// Raise `x` to an integer power $x^{n}$ matching MESA's `pow_i_`
/// (`math/public/math_lib_crmath.f90:193-217`; note `powi(0.0, 0) == 0.0`) in
/// `NumericsMode::Strict`.
///
/// # Panics
/// Panics if [`try_powi`] returns an error (`iy == i32::MIN`, `#169`).
#[must_use]
#[inline]
pub fn powi(x: f64, iy: i32) -> f64 {
    try_powi(x, iy).unwrap_or_else(|e| panic!("{e}"))
}

/// Raise `x` to a Fortran `**` integer power (`x ** m`, GCC `__powidf2` binary
/// squaring where `0.0 ** 0 == 1.0`, `#165` Item 10b).
#[must_use]
#[inline]
pub fn powi_f90(mut x: f64, m: i32) -> f64 {
    if is_strict() {
        let mut n: u32 = m.unsigned_abs();
        let mut y: f64 = if (n & 1) != 0 { x } else { 1.0_f64 };
        n >>= 1;
        while n != 0 {
            x *= x;
            if (n & 1) != 0 {
                y *= x;
            }
            n >>= 1;
        }
        if m < 0 {
            1.0_f64 / y
        } else {
            y
        }
    } else {
        fast_ops::powi(x, m)
    }
}

/// Compute the reciprocal $x^{-1} = 1 / x$ (`math/private/math_pown.f90:64-71`).
#[must_use]
#[inline]
pub fn powm1(x: f64) -> f64 {
    1.0_f64 / x
}

/// Compute $x^{2}$ via explicit multiplication (`math/private/math_pown.f90:74-81`).
#[must_use]
#[inline]
pub fn pow2(x: f64) -> f64 {
    x * x
}

/// Compute $x^{3}$ via explicit multiplication (`math/private/math_pown.f90:84-91`).
#[must_use]
#[inline]
pub fn pow3(x: f64) -> f64 {
    x * x * x
}

/// Compute $x^{4}$ via explicit multiplication (`math/private/math_pown.f90:94-101`).
#[must_use]
#[inline]
pub fn pow4(x: f64) -> f64 {
    x * x * x * x
}

/// Compute $x^{5}$ via explicit multiplication (`math/private/math_pown.f90:104-111`).
#[must_use]
#[inline]
pub fn pow5(x: f64) -> f64 {
    x * x * x * x * x
}

/// Compute $x^{6}$ via explicit multiplication (`math/private/math_pown.f90:114-121`).
#[must_use]
#[inline]
pub fn pow6(x: f64) -> f64 {
    x * x * x * x * x * x
}

/// Compute $x^{7}$ via explicit multiplication (`math/private/math_pown.f90:124-131`).
#[must_use]
#[inline]
pub fn pow7(x: f64) -> f64 {
    x * x * x * x * x * x * x
}

/// Compute $x^{8}$ via explicit multiplication (`math/private/math_pown.f90:134-141`).
#[must_use]
#[inline]
pub fn pow8(x: f64) -> f64 {
    x * x * x * x * x * x * x * x
}

/// Compute $\ln(x)$ via `crlibm::log_rn` (round-to-nearest) in
/// `NumericsMode::Strict` for upstream MESA `26.4.1` call sites that bypass
/// `math_lib` into Fortran's `dlog`/`log` intrinsic (`#198`; `100.00%` bit
/// match on `10,067` vectors vs `61.92%` for `log_rz`).
#[must_use]
#[inline]
pub fn intrinsic_log(x: f64) -> f64 {
    if is_strict() {
        crlibm::log_rn(x)
    } else {
        fast_ops::ln(x)
    }
}

/// Compute $\ln(x)$ as the MESA `26.4.1` reference build's glibc 2.39 `log`
/// does (`glibc::log`) in `NumericsMode::Strict`, for the upstream call
/// sites that bypass `math_lib` into Fortran's `dlog`/`log` intrinsic (`#198`,
/// `#198`). glibc's `log` is not correctly rounded, so `crlibm`'s
/// [`intrinsic_log`] differs from the reference build on about 1 in 1,000
/// arguments near 1. Removed in `v0.2.0`, when the libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_log(x: f64) -> f64 {
    if is_strict() {
        glibc::log(x)
    } else {
        fast_ops::ln(x)
    }
}

/// Compute $\log_{10}(x)$ as the MESA `26.4.1` reference build's glibc 2.39
/// `log10` does (`glibc::log10`) in `NumericsMode::Strict`, for the
/// upstream call sites that bypass `math_lib` into Fortran's `dlog10`/`log10`
/// intrinsic (`#198`; `crlibm`'s [`intrinsic_log10`] misses
/// 16 and 24 of the 10,067 `dlog10` and `intrinsic_log10` reference vectors).
/// Removed in `v0.2.0`, when the libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_log10(x: f64) -> f64 {
    if is_strict() {
        glibc::log10(x)
    } else {
        fast_ops::log10(x)
    }
}

/// Compute $\log_{10}(x)$ via `crlibm::log10_rn` (round-to-nearest) in
/// `NumericsMode::Strict` for upstream MESA `26.4.1` call sites that bypass
/// `math_lib` into Fortran's `dlog10`/`log10` intrinsic (`#198`; `99.84%` /
/// `99.76%` bit match with `max_ulp = 1` vs `62.84%` / `61.45%` for `log10_rz`).
#[must_use]
#[inline]
pub fn intrinsic_log10(x: f64) -> f64 {
    if is_strict() {
        crlibm::log10_rn(x)
    } else {
        fast_ops::log10(x)
    }
}

/// Compute $\exp(x)$ as the MESA `26.4.1` reference build's glibc 2.39 `exp`
/// does (`glibc::exp`) in `NumericsMode::Strict`, for the upstream call
/// sites that bypass `math_lib` into Fortran's `exp` intrinsic (`#198`,
/// `#198`). Removed in `v0.2.0`, when the libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_exp(x: f64) -> f64 {
    if is_strict() {
        glibc::exp(x)
    } else {
        fast_ops::exp(x)
    }
}

/// Compute $x^{y}$ as the MESA `26.4.1` reference build's glibc 2.39 `pow`
/// does (`glibc::pow`) in `NumericsMode::Strict`, for the upstream call
/// sites where Fortran's `real(dp) ** real(dp)` operator compiles to a `pow`
/// call (`#198`; `crlibm`'s [`intrinsic_pow`] misses 3 of
/// the 10,294 `intrinsic_pow` reference vectors). Removed in `v0.2.0`, when
/// the libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_pow(x: f64, y: f64) -> f64 {
    if is_strict() {
        glibc::pow(x, y)
    } else {
        fast_ops::powf(x, y)
    }
}

/// Compute $\sqrt{x^{2} + y^{2}}$ (`cabs(x + i y)`) as the MESA `26.4.1`
/// reference build's glibc 2.39 `cabs` / `hypot` does (`glibc::hypot`) in
/// `NumericsMode::Strict`, for upstream `abs(complex(dp))` calls compiled to
/// `cabs` in `star/private/rsp_lina.f90` (`#823`, `#198`; `CRMATH`'s
/// [`hypot`] differs on ~37% of general inputs). Removed in `v0.2.0`, when the
/// libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_hypot(x: f64, y: f64) -> f64 {
    if is_strict() {
        glibc::hypot(x, y)
    } else {
        fast_ops::hypot(x, y)
    }
}

/// Compute $\sin(x)$ as the MESA `26.4.1` reference build's glibc 2.39 `sin`
/// does (`glibc::sin`) in `NumericsMode::Strict`, for the upstream call sites
/// that bypass `math_lib` into Fortran's `sin` intrinsic (`#1301`). Removed in
/// `v0.2.0`, when the libm pin is lifted.
#[must_use]
#[inline]
pub fn libm_sin(x: f64) -> f64 {
    if is_strict() {
        glibc::sin(x)
    } else {
        fast_ops::sin(x)
    }
}

/// Compute $\cos(x)$ as the reference build's glibc 2.39 `cos` does
/// (`glibc::cos`) in `NumericsMode::Strict` (`#1301`; see [`libm_sin`]).
#[must_use]
#[inline]
pub fn libm_cos(x: f64) -> f64 {
    if is_strict() {
        glibc::cos(x)
    } else {
        fast_ops::cos(x)
    }
}

/// Compute $\tan(x)$ as the reference build's glibc 2.39 `tan` does
/// (`glibc::tan`) in `NumericsMode::Strict` (`#1301`; see [`libm_sin`]).
#[must_use]
#[inline]
pub fn libm_tan(x: f64) -> f64 {
    if is_strict() {
        glibc::tan(x)
    } else {
        fast_ops::tan(x)
    }
}

/// Compute $\arctan(x)$ as the reference build's glibc 2.39 `atan` does
/// (`glibc::atan`) in `NumericsMode::Strict` (`#1301`; see [`libm_sin`]).
#[must_use]
#[inline]
pub fn libm_atan(x: f64) -> f64 {
    if is_strict() {
        glibc::atan(x)
    } else {
        fast_ops::atan(x)
    }
}

/// Compute $\operatorname{atan2}(y, x)$ as the reference build's glibc 2.39
/// `atan2` does (`glibc::atan2`) in `NumericsMode::Strict` (`#1301`; see
/// [`libm_sin`]).
#[must_use]
#[inline]
pub fn libm_atan2(y: f64, x: f64) -> f64 {
    if is_strict() {
        glibc::atan2(y, x)
    } else {
        fast_ops::atan2(y, x)
    }
}

/// Compute `sincos(x)`, the pair $(\sin x, \cos x)$, as the reference build's
/// glibc 2.39 `sincos` does (`glibc::sincos`) in `NumericsMode::Strict`
/// (`#1301`; see [`libm_sin`]). `sincos` is its own routine: its `do_sin` and
/// `do_cos` are inlined, so its results are not always those of `sin` and
/// `cos`.
#[must_use]
#[inline]
pub fn libm_sincos(x: f64) -> (f64, f64) {
    if is_strict() {
        glibc::sincos(x)
    } else {
        fast_ops::sin_cos(x)
    }
}

/// Compute $\ln(1 + x)$ as the reference build's glibc 2.39 `log1p` does
/// (`glibc::log1p`) in `NumericsMode::Strict` (`#1301`; see [`libm_sin`]).
#[must_use]
#[inline]
pub fn libm_log1p(x: f64) -> f64 {
    if is_strict() {
        glibc::log1p(x)
    } else {
        fast_ops::ln_1p(x)
    }
}

/// Compute the complex logarithm `clog(re + i im)` as the reference build's
/// glibc 2.39 `clog` does (`glibc::clog`) in `NumericsMode::Strict`
/// (`#1301`; see [`libm_sin`]). Returns `(real, imaginary)`.
#[must_use]
#[inline]
pub fn libm_clog(re: f64, im: f64) -> (f64, f64) {
    if is_strict() {
        glibc::clog(re, im)
    } else {
        (
            fast_ops::ln(fast_ops::hypot(re, im)),
            fast_ops::atan2(im, re),
        )
    }
}

/// Compute the complex exponential `cexp(re + i im)` as the reference build's
/// glibc 2.39 `cexp` does (`glibc::cexp`) in `NumericsMode::Strict`
/// (`#1301`; see [`libm_sin`]). Returns `(real, imaginary)`.
#[must_use]
#[inline]
pub fn libm_cexp(re: f64, im: f64) -> (f64, f64) {
    if is_strict() {
        glibc::cexp(re, im)
    } else {
        let e = fast_ops::exp(re);
        let (s, c) = fast_ops::sin_cos(im);
        (e * c, e * s)
    }
}

/// Compute the complex power `cpow(x, c)` as the reference build's glibc 2.39
/// `cpow` does (`glibc::cpow`, `cexp (c * clog (x))`) in
/// `NumericsMode::Strict` (`#1301`; see [`libm_sin`]), for the Fortran
/// `complex ** complex` upstream compiles to a `cpow` call (GYRE `wave_m`).
/// `x` and `c` are `(real, imaginary)` pairs, and so is the result.
#[must_use]
#[inline]
pub fn libm_cpow(x: (f64, f64), c: (f64, f64)) -> (f64, f64) {
    if is_strict() {
        glibc::cpow(x, c)
    } else {
        let (lr, li) = libm_clog(x.0, x.1);
        libm_cexp(c.0 * lr - c.1 * li, c.0 * li + c.1 * lr)
    }
}

/// Compute $\exp(x)$ via `crlibm::exp_rn` (round-to-nearest) in
/// `NumericsMode::Strict` for upstream MESA `26.4.1` call sites that bypass
/// `math_lib` into Fortran's `exp` intrinsic (`#198`; `100.00%` bit match on
/// `10,067` vectors vs `50.57%` for `exp_rd`).
#[must_use]
#[inline]
pub fn intrinsic_exp(x: f64) -> f64 {
    if is_strict() {
        crlibm::exp_rn(x)
    } else {
        fast_ops::exp(x)
    }
}

/// Compute $x^{y}$ via `crlibm::pow_rn` (round-to-nearest) in
/// `NumericsMode::Strict` for upstream MESA `26.4.1` call sites that bypass
/// `math_lib` into Fortran's `real(dp) ** real(dp)` operator (`#198`; `99.97%`
/// bit match with `max_ulp = 1` on `10,294` vectors vs `41.27%` and
/// `max_ulp = 1,493` for `pow_r_`).
#[must_use]
#[inline]
pub fn intrinsic_pow(x: f64, y: f64) -> f64 {
    if is_strict() {
        crlibm::pow_rn(x, y)
    } else {
        fast_ops::powf(x, y)
    }
}
