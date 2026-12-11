// SPDX-License-Identifier: GPL-3.0-or-later
//! Strict-mode NaN bits are MESA `26.4.1`'s `x86_64` bits on every machine
//! (`#165`, decision of 2026-12-08).
//!
//! A NaN created by an invalid operation on non-NaN arguments is the `x86_64`
//! SSE default NaN `0xFFF8_0000_0000_0000`; `aarch64` creates
//! `0x7FF8_0000_0000_0000`, so each assertion on a created NaN fails there
//! unless strict mode selects the `x86_64` bits explicitly. A NaN argument
//! propagates quieted with its sign and payload, as SSE2 propagates it.
//! Assertions compare exact bits (`to_bits()`).

use spyres_math::{
    acos, acosh, asin, asinh, atan2, atanh, fma, hypot, intrinsic_log,
    intrinsic_pow, log, log10, log1p, pow, tanh, with_numerics_mode,
    NumericsMode,
};

const X86_DEFAULT_NAN: u64 = 0xFFF8_0000_0000_0000;

fn strict<R>(f: impl FnOnce() -> R) -> R {
    with_numerics_mode(NumericsMode::Strict, f)
}

#[test]
fn pow_of_negative_base_and_log_of_negative_give_the_x86_default_nan() {
    strict(|| {
        // The math R2 oracle row `POW_R(-2^-1022, 0.5)`: `log_rz` of a
        // negative argument (`crlibm` `log.c:640`), then `exp_rd`.
        let min_normal = f64::from_bits(0x0010_0000_0000_0000);
        assert_eq!(pow(-min_normal, 0.5).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(log(-1.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(log(f64::NEG_INFINITY).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(log10(-1.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(log1p(-2.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(asin(2.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(acos(-2.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(intrinsic_log(-1.0).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(intrinsic_pow(-2.0, 0.5).to_bits(), X86_DEFAULT_NAN);
    });
}

#[test]
fn invalid_operations_in_crmath_composites_give_the_x86_default_nan() {
    strict(|| {
        // `log(1) * Inf` in `pow_r_` (`math_lib_crmath.o`, `pow_r_+0xd4`).
        assert_eq!(pow(1.0, f64::INFINITY).to_bits(), X86_DEFAULT_NAN);
        // `Inf / Inf` in `tanh_r_dp_`, `atanh_r_dp_` and `hypot_r_r_dp_`.
        assert_eq!(tanh(f64::INFINITY).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(atanh(f64::INFINITY).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(
            hypot(f64::INFINITY, f64::NEG_INFINITY).to_bits(),
            X86_DEFAULT_NAN
        );
        // `sqrt` of a negative in `acosh_r_dp_`, `Inf + -Inf` in `asinh_r_dp_`.
        assert_eq!(acosh(0.5).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(asinh(f64::NEG_INFINITY).to_bits(), X86_DEFAULT_NAN);
        assert_eq!(fma(0.0, f64::INFINITY, 1.0).to_bits(), X86_DEFAULT_NAN);
    });
}

#[test]
fn a_nan_argument_with_a_payload_propagates_unchanged() {
    strict(|| {
        for bits in [0x7FF8_0000_0000_1234_u64, 0xFFF8_0000_0000_5678] {
            let nan = f64::from_bits(bits);
            assert_eq!(log(nan).to_bits(), bits);
            assert_eq!(pow(nan, 0.5).to_bits(), bits);
            assert_eq!(pow(2.0, nan).to_bits(), bits);
            assert_eq!(intrinsic_pow(nan, 0.5).to_bits(), bits);
            assert_eq!(asin(nan).to_bits(), bits);
            assert_eq!(acosh(nan).to_bits(), bits);
            assert_eq!(fma(nan, 2.0, 1.0).to_bits(), bits);
        }
        // A signalling NaN (the `-finit-real=snan` value, `#1491`) is quieted.
        let snan = f64::from_bits(0x7FF4_0000_0000_0000);
        assert_eq!(log(snan).to_bits(), 0x7FFC_0000_0000_0000);
    });
}

#[test]
fn fma_keeps_the_created_product_nan_over_a_nan_addend() {
    strict(|| {
        // `0 * Inf` creates `0xFFF8..` in the destination of the addition,
        // which wins over the addend's NaN on `x86_64` (`aarch64` would
        // return the first quiet NaN, the same here, or the signalling one).
        let snan = f64::from_bits(0x7FF4_0000_0000_0001);
        assert_eq!(fma(0.0, f64::INFINITY, snan).to_bits(), X86_DEFAULT_NAN);
        let qnan = f64::from_bits(0x7FF8_0000_0000_0002);
        assert_eq!(fma(0.0, f64::INFINITY, qnan).to_bits(), X86_DEFAULT_NAN);
    });
}

#[test]
fn atan2_returns_the_glibc_quieted_nan_argument_x_first() {
    strict(|| {
        // glibc `e_atan2.c:68-82`: NaN `x` -> `x + y`, else NaN `y` -> `y + y`.
        let x = f64::from_bits(0x7FF4_0000_0000_0011);
        let y = f64::from_bits(0xFFF8_0000_0000_0022);
        assert_eq!(atan2(y, x).to_bits(), 0x7FFC_0000_0000_0011);
        assert_eq!(atan2(y, 1.0).to_bits(), 0xFFF8_0000_0000_0022);
        assert_eq!(atan2(1.0, x).to_bits(), 0x7FFC_0000_0000_0011);
    });
}
