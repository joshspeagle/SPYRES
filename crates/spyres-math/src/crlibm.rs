// SPDX-License-Identifier: GPL-3.0-or-later
//! The `crlibm` entry points as the MESA `26.4.1` reference build evaluates
//! them on `x86_64`, including the bits of a NaN `crlibm` creates (`#165`).
//!
//! The vendored C code creates a NaN from non-NaN input with an invalid
//! operation such as `(x-x)/0` or `0.0/0.0`. The result is the CPU's default
//! NaN: `0xFFF8_0000_0000_0000` from SSE2 on `x86_64`, which is what MESA
//! writes, but `0x7FF8_0000_0000_0000` from `aarch64` (and from a C compiler
//! that folds the constant). Strict mode reproduces the `x86_64` bits on every
//! machine (`#165`, decision of 2026-12-08), so each wrapper below replaces a
//! NaN result of non-NaN arguments with the `x86_64` default NaN.
//!
//! A NaN argument is left to propagate through the C code: every `crlibm`
//! special-case path used here returns `x + x`, `y + y`, `(x-x)/0` or a fixed
//! `0xFFF8_0000_0000_0000` for a NaN argument, which give the same bits on
//! `x86_64` and on `aarch64` without default-NaN mode.
//!
//! Every strict-mode call into `spyres_crlibm_sys` goes through this module,
//! and each wrapper cites the `crlibm` line that creates its NaN.

use crate::sse_ops::X86_DEFAULT_NAN;

/// Returns the `crlibm` result `r`, or the `x86_64` default NaN when `r` is a
/// NaN that `crlibm` created (no argument was a NaN, `args_nan == false`).
#[inline]
fn x86_nan(args_nan: bool, r: f64) -> f64 {
    if r.is_nan() && !args_nan {
        f64::from_bits(X86_DEFAULT_NAN)
    } else {
        r
    }
}

/// Defines a one-argument wrapper over the `spyres_crlibm_sys` function of the
/// same name with the `x86_64` NaN rule applied.
macro_rules! unary {
    ($(#[$doc:meta])* $name:ident) => {
        $(#[$doc])*
        #[must_use]
        #[inline]
        pub(crate) fn $name(x: f64) -> f64 {
            x86_nan(x.is_nan(), spyres_crlibm_sys::$name(x))
        }
    };
}

/// `crlibm_init()` (`crmath.f90:36`); returns `0`.
#[inline]
pub(crate) fn crlibm_init() -> u64 {
    spyres_crlibm_sys::crlibm_init()
}

unary!(
    /// `log_rz`; NaN for `x < 0` at `csrc/log.c:640` (`(x-x)/0`).
    log_rz
);
unary!(
    /// `log10_rz`; NaN for `x < 0` at `csrc/log.c:2091` (`(x-x)/0`).
    log10_rz
);
unary!(
    /// `log2_rz`; NaN for `x < 0` at `csrc/log.c:1348` (`(x-x)/0`).
    log2_rz
);
unary!(
    /// `log1p_rz`; NaN for `x < -1` at `csrc/log1p.c:1053` (`(x-x)/0.0`).
    log1p_rz
);
unary!(
    /// `log_rn`; NaN for `x < 0` at `csrc/log.c:102` (`(x-x)/0`).
    log_rn
);
unary!(
    /// `log10_rn`; NaN for `x < 0` at `csrc/log.c:1531` (`(x-x)/0`).
    log10_rn
);
unary!(
    /// `asin_rz`; NaN for `|x| > 1` at `csrc/asincos.c:1188` (`(x-x)/0.0`).
    asin_rz
);
unary!(
    /// `acos_rd`; NaN for `|x| > 1` at `csrc/asincos.c:1989` (`(x-x)/0.0`).
    acos_rd
);
unary!(
    /// `acospi_rd`; NaN for `|x| > 1` at `csrc/asincos.c:2542` (`(x-x)/0.0`).
    acospi_rd
);
unary!(
    /// `asinpi_rz`; NaN for `|x| > 1` at `csrc/asincos.c:4309` (`(x-x)/0.0`).
    asinpi_rz
);
unary!(
    /// `sin_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigo_fast.c:751`, which the rule leaves unchanged.
    sin_rz
);
unary!(
    /// `cos_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigo_fast.c:965`, which the rule leaves unchanged.
    cos_rz
);
unary!(
    /// `tan_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigo_fast.c:1194`, which the rule leaves unchanged.
    tan_rz
);
unary!(
    /// `sinpi_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigpi.c:583`, which the rule leaves unchanged.
    sinpi_rz
);
unary!(
    /// `cospi_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigpi.c:841`, which the rule leaves unchanged.
    cospi_rz
);
unary!(
    /// `tanpi_rz`; `±Inf` gives the constant `0xFFF8_0000_0000_0000` at
    /// `csrc/trigpi.c:1134`, which the rule leaves unchanged.
    tanpi_rz
);
unary!(
    /// `exp_rd`; no path creates a NaN from a non-NaN argument.
    exp_rd
);
unary!(
    /// `exp_rn`; no path creates a NaN from a non-NaN argument.
    exp_rn
);
unary!(
    /// `expm1_rz`; no path creates a NaN from a non-NaN argument.
    expm1_rz
);
unary!(
    /// `atan_rz`; no path creates a NaN from a non-NaN argument.
    atan_rz
);
unary!(
    /// `atan_rn`; no path creates a NaN from a non-NaN argument.
    atan_rn
);
unary!(
    /// `atanpi_rz`; no path creates a NaN from a non-NaN argument.
    atanpi_rz
);
unary!(
    /// `cosh_rz`; no path creates a NaN from a non-NaN argument.
    cosh_rz
);
unary!(
    /// `sinh_rz`; no path creates a NaN from a non-NaN argument.
    sinh_rz
);

/// `pow_rn`; NaN for `x < 0` with non-integer finite `y` at `csrc/pow.c:964`
/// (`0.0/0.0`).
#[must_use]
#[inline]
pub(crate) fn pow_rn(x: f64, y: f64) -> f64 {
    x86_nan(x.is_nan() || y.is_nan(), spyres_crlibm_sys::pow_rn(x, y))
}

#[cfg(test)]
mod tests {
    use super::{acos_rd, log1p_rz, log_rz, pow_rn, sin_rz};

    const X86: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn invalid_arguments_give_the_x86_default_nan() {
        assert_eq!(log_rz(-1.0).to_bits(), X86);
        assert_eq!(log_rz(f64::NEG_INFINITY).to_bits(), X86);
        assert_eq!(log1p_rz(-2.0).to_bits(), X86);
        assert_eq!(acos_rd(2.0).to_bits(), X86);
        assert_eq!(pow_rn(-2.0, 0.5).to_bits(), X86);
        assert_eq!(sin_rz(f64::INFINITY).to_bits(), X86);
    }

    #[test]
    fn a_nan_argument_propagates_quieted_with_its_payload() {
        let payload = f64::from_bits(0x7FF8_0000_0000_1234);
        assert_eq!(log_rz(payload).to_bits(), 0x7FF8_0000_0000_1234);
        let neg = f64::from_bits(0xFFF8_0000_0000_5678);
        assert_eq!(log_rz(neg).to_bits(), 0xFFF8_0000_0000_5678);
        let snan = f64::from_bits(0x7FF4_0000_0000_0000);
        assert_eq!(log_rz(snan).to_bits(), 0x7FFC_0000_0000_0000);
        assert_eq!(pow_rn(payload, 0.5).to_bits(), 0x7FF8_0000_0000_1234);
    }
}
