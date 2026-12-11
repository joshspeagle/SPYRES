// SPDX-License-Identifier: GPL-3.0-or-later
//! Golden parity and property-based tests for `spyres-autodiff`.
//!
//! Verifies MESA's `auto_diff/test/src/test_auto_diff.f90` cases across
//! `AutoDiffReal1VarOrder1`, `AutoDiffReal2VarOrder1`,
//! `AutoDiffReal4VarOrder1`, `AutoDiffRealStarOrder1`, and
//! `AutoDiffReal2VarOrder2` to `<= 1e-14`, plus `proptest` central
//! finite-difference and chain-rule checks.

#![allow(
    clippy::approx_constant,
    clippy::cast_precision_loss,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::similar_names
)]

use proptest::prelude::*;
use spyres_autodiff::{
    AutoDiffReal1VarOrder1, AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder2,
    AutoDiffReal4VarOrder1, AutoDiffRealStarOrder1,
};
use spyres_const::{LN10, PI};
use spyres_math::{cos, cosh, exp, log, pow2, sin, sinh, tan, tanh};
use spyres_testing::assert_values_match;

/// Numerical parity tolerance for first- and second-order automatic
/// differentiation tests.
const TOL: f64 = 1.0e-14;

/// Assert elementwise parity within `rtol` and `atol`.
fn assert_allclose(actual: &[f64], expected: &[f64], rtol: f64, atol: f64) {
    assert_values_match(actual, expected, rtol, atol, "autodiff_tests")
        .expect("autodiff_tests parity mismatch");
}

/// Assert primal and two partial derivatives on [`AutoDiffReal2VarOrder1`].
fn check_2var_order1(z: AutoDiffReal2VarOrder1, val: f64, d1: f64, d2: f64) {
    assert_allclose(&[z.val, z.d1[0], z.d1[1]], &[val, d1, d2], TOL, TOL);
}

/// Verify binary arithmetic, `max`, `min`, `dim`, and `pow` on
/// [`AutoDiffReal2VarOrder1`] against `test_auto_diff.f90`.
#[test]
fn test_auto_diff_2var_order1_binary_operators_match_mesa_test_suite() {
    // Addition with dual and scalar operands.
    let x = AutoDiffReal2VarOrder1::new(1.0, [1.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(2.0, [1.0, 0.0]);
    check_2var_order1(x + y, 3.0, 2.0, 0.0);
    check_2var_order1(x + 2.0, 3.0, 1.0, 0.0);
    check_2var_order1(2.0 + x, 3.0, 1.0, 0.0);

    // Multiplication and division with dual and scalar operands.
    let x = AutoDiffReal2VarOrder1::new(3.0, [1.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(2.0, [0.0, 1.0]);
    check_2var_order1(x * y, 6.0, 2.0, 3.0);
    check_2var_order1(x * 2.0, 6.0, 2.0, 0.0);
    check_2var_order1(2.0 * x, 6.0, 2.0, 0.0);
    check_2var_order1(x / y, 1.5, 0.5, -0.75);
    check_2var_order1(x / 2.0, 1.5, 0.5, 0.0);

    // Subtraction with dual and scalar operands.
    let x = AutoDiffReal2VarOrder1::new(1.0, [1.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(5.0, [0.0, 2.0]);
    check_2var_order1(x - y, -4.0, 1.0, -2.0);
    check_2var_order1(x - 1.0, 0.0, 1.0, 0.0);

    // Extrema (`max`, `min`) and positive difference (`dim`) subgradients.
    let x = AutoDiffReal2VarOrder1::new(1.0, [1.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(2.0, [0.0, 2.0]);
    check_2var_order1(x.max(y), 2.0, 0.0, 2.0);
    check_2var_order1(x.max_scalar(2.0), 2.0, 0.0, 0.0);
    check_2var_order1(x.max_scalar(0.0), 1.0, 1.0, 0.0);
    check_2var_order1(x.min(y), 1.0, 1.0, 0.0);
    check_2var_order1(x.min_scalar(2.0), 1.0, 1.0, 0.0);
    check_2var_order1(x.min_scalar(0.0), 0.0, 0.0, 0.0);

    let x = AutoDiffReal2VarOrder1::new(2.0, [2.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(1.0, [0.0, 1.0]);
    check_2var_order1(x.dim(y), 1.0, 2.0, -1.0);
    check_2var_order1(y.dim(x), 0.0, 0.0, 0.0);
    check_2var_order1(x.dim_scalar(1.0), 1.0, 2.0, 0.0);

    // Binary power x^y where both base and exponent carry derivatives.
    let x = AutoDiffReal2VarOrder1::new(2.0, [1.0, 0.0]);
    let y = AutoDiffReal2VarOrder1::new(2.0, [0.0, 1.0]);
    check_2var_order1(x.pow(y), 4.0, 4.0, 4.0 * log(2.0));
}

/// Verify unary elementary and domain-safe operators on
/// [`AutoDiffReal2VarOrder1`] against `test_auto_diff.f90`.
#[test]
fn test_auto_diff_2var_order1_unary_operators_match_mesa_test_suite() {
    // Exponentials, absolute value, negation, and logarithms at x = 1.
    let x1 = AutoDiffReal2VarOrder1::new(1.0, [1.0, 0.0]);
    check_2var_order1(x1.exp(), exp(1.0), exp(1.0), 0.0);
    check_2var_order1(x1.abs(), 1.0, 1.0, 0.0);
    check_2var_order1((-x1).abs(), 1.0, 1.0, 0.0);
    check_2var_order1(-x1, -1.0, -1.0, 0.0);
    check_2var_order1(x1.log(), 0.0, 1.0, 0.0);
    check_2var_order1(x1.safe_log(), 0.0, 1.0, 0.0);

    // `safe_sqrt_self` and `safe_log10_self` guard the value only. Upstream's
    // derivative expressions (`q1 = 0.5*q0*powm1(x)` and
    // `q1 = powm1(ln10)*powm1(x)` in
    // `auto_diff/private/auto_diff_real_2var_order1_module.f90`) are
    // evaluated as written, so they are `NaN` or infinite at `x == 0`.
    let x0 = AutoDiffReal2VarOrder1::new(0.0, [1.0, 0.0]);
    let sqrt0 = x0.safe_sqrt();
    assert_eq!(sqrt0.val, 0.0);
    assert_eq!(sqrt0.d1[0].to_bits(), 0xFFF8_0000_0000_0000);
    assert_eq!(sqrt0.d1[1].to_bits(), 0xFFF8_0000_0000_0000);
    let x_neg = AutoDiffReal2VarOrder1::new(-4.0, [1.0, 0.0]);
    check_2var_order1(x_neg.safe_sqrt(), 0.0, 0.0, 0.0);
    let log0 = x0.safe_log10();
    assert_allclose(&[log0.val], &[-99.0], TOL, TOL);
    assert_eq!(log0.d1[0], f64::INFINITY);
    assert_eq!(log0.d1[1].to_bits(), 0xFFF8_0000_0000_0000);

    // Trigonometric and hyperbolic functions at x = pi.
    let x_pi = AutoDiffReal2VarOrder1::new(PI, [1.0, 0.0]);
    check_2var_order1(x_pi.sin(), sin(PI), cos(PI), 0.0);
    check_2var_order1(x_pi.cos(), cos(PI), -sin(PI), 0.0);
    check_2var_order1(x_pi.tan(), tan(PI), 1.0 / pow2(cos(PI)), 0.0);
    check_2var_order1(x_pi.sinh(), sinh(PI), cosh(PI), 0.0);
    check_2var_order1(x_pi.cosh(), cosh(PI), sinh(PI), 0.0);
    check_2var_order1(x_pi.tanh(), tanh(PI), 1.0 / pow2(cosh(PI)), 0.0);

    // Inverse trigonometric and hyperbolic functions at x = 0.5 and x = 2.0.
    let x_half = AutoDiffReal2VarOrder1::new(0.5, [1.0, 0.0]);
    check_2var_order1(
        x_half.asin(),
        spyres_math::asin(0.5_f64),
        2.0 / 3.0_f64.sqrt(),
        0.0,
    );
    check_2var_order1(
        x_half.acos(),
        spyres_math::acos(0.5_f64),
        -2.0 / 3.0_f64.sqrt(),
        0.0,
    );
    check_2var_order1(x_half.atan(), spyres_math::atan(0.5_f64), 0.8, 0.0);
    check_2var_order1(
        x_half.atanh(),
        spyres_math::atanh(0.5_f64),
        4.0 / 3.0,
        0.0,
    );

    // Fixed integer powers pow2..pow8 and scalar base/exponent powers.
    let x2 = AutoDiffReal2VarOrder1::new(2.0, [1.0, 0.0]);
    check_2var_order1(
        x2.asinh(),
        spyres_math::asinh(2.0_f64),
        1.0 / 5.0_f64.sqrt(),
        0.0,
    );
    check_2var_order1(
        x2.acosh(),
        spyres_math::acosh(2.0_f64),
        1.0 / 3.0_f64.sqrt(),
        0.0,
    );
    check_2var_order1(x2.pow3(), 8.0, 12.0, 0.0);
    check_2var_order1(x2.pow4(), 16.0, 32.0, 0.0);
    check_2var_order1(x2.pow6(), 64.0, 192.0, 0.0);
    check_2var_order1(x2.pow7(), 128.0, 448.0, 0.0);
    check_2var_order1(x2.pow8(), 256.0, 1024.0, 0.0);
    check_2var_order1(x2.rpow(exp(1.0)), exp(2.0), exp(2.0), 0.0);
    check_2var_order1(x2.rpow(2.0), 4.0, 4.0 * log(2.0), 0.0);

    let x3 = AutoDiffReal2VarOrder1::new(3.0, [1.0, 0.0]);
    check_2var_order1(x3.pow2(), 9.0, 6.0, 0.0);
    check_2var_order1(x3.pow5(), 243.0, 405.0, 0.0);

    let x4 = AutoDiffReal2VarOrder1::new(4.0, [1.0, 0.0]);
    check_2var_order1(x4.powf(0.5), 2.0, 0.25, 0.0);
    check_2var_order1(x4.powi(2), 16.0, 8.0, 0.0);

    let x10 = AutoDiffReal2VarOrder1::new(10.0, [1.0, 0.0]);
    check_2var_order1(x10.log10(), 1.0, 1.0 / (10.0 * LN10), 0.0);
    check_2var_order1(x10.safe_log10(), 1.0, 1.0 / (10.0 * LN10), 0.0);
}

/// Verify `N = 1`, `N = 4`, and `N = 33` (`AutoDiffRealStarOrder1`) dual
/// specializations.
#[test]
fn test_auto_diff_1var_4var_and_star_order1_propagate_partials_correctly() {
    // Single-variable quotient and chain rule.
    let u = AutoDiffReal1VarOrder1::independent(2.0, 0);
    let fu = (u.pow3() + u.exp()) / u;
    let expected_val = (8.0 + exp(2.0)) / 2.0;
    let expected_d1 = (2.0 * (12.0 + exp(2.0)) - (8.0 + exp(2.0))) / 4.0;
    assert_allclose(
        &[fu.val, fu.d1[0]],
        &[expected_val, expected_d1],
        TOL,
        TOL,
    );

    // Four-variable gradient propagation.
    let a = AutoDiffReal4VarOrder1::independent(1.5, 0);
    let b = AutoDiffReal4VarOrder1::independent(2.5, 1);
    let c = AutoDiffReal4VarOrder1::independent(-0.5, 2);
    let d = AutoDiffReal4VarOrder1::independent(0.25, 3);
    let q = a * b + c.exp() - d.sinpi();
    assert_allclose(
        &q.d1,
        &[
            2.5,
            1.5,
            spyres_math::exp(-0.5_f64),
            -PI * spyres_math::cos(0.25 * PI),
        ],
        TOL,
        TOL,
    );

    // 33-variable stellar structure gradient propagation.
    let mut star_sum = AutoDiffRealStarOrder1::constant(0.0);
    for idx in 0..15 {
        let xi = AutoDiffRealStarOrder1::independent(1.0 + idx as f64, idx);
        star_sum = star_sum + xi.pow2();
    }
    for (idx, &d1_val) in star_sum.d1.iter().enumerate().take(15) {
        let expected = 2.0 * (1.0 + idx as f64);
        assert_allclose(&[d1_val], &[expected], TOL, TOL);
    }
    for &d1_val in &star_sum.d1[15..33] {
        assert_eq!(d1_val, 0.0);
    }
}

/// Verify bivariate second-order Hessian propagation and directional
/// differentiation (`differentiate_1`, `differentiate_2`).
#[test]
fn test_auto_diff_2var_order2_hessian_and_differentiate_match_exact_calculus() {
    let x = AutoDiffReal2VarOrder2::var1(1.2);
    let y = AutoDiffReal2VarOrder2::var2(0.7);
    let f = (x * y).exp() + x.pow3() / y.sin();

    // Closed-form analytical first and second partial derivatives.
    let xv = 1.2_f64;
    let yv = 0.7_f64;
    let exy = spyres_math::exp(xv * yv);
    let sy = spyres_math::sin(yv);
    let cy = spyres_math::cos(yv);

    let expected_val = exy + spyres_math::pow3(xv) / sy;
    let expected_dx = yv * exy + 3.0 * spyres_math::pow2(xv) / sy;
    let expected_dy = xv * exy - spyres_math::pow3(xv) * cy / (sy * sy);
    let expected_dxx = yv * yv * exy + 6.0 * xv / sy;
    let expected_dxy =
        exy * (1.0 + xv * yv) - 3.0 * spyres_math::pow2(xv) * cy / (sy * sy);
    let expected_dyy = xv * xv * exy
        + spyres_math::pow3(xv) * (1.0 + cy * cy) / (sy * sy * sy);

    assert_allclose(
        &[
            f.val,
            f.d1val1,
            f.d1val2,
            f.d2val1,
            f.d1val1_d1val2,
            f.d2val2,
        ],
        &[
            expected_val,
            expected_dx,
            expected_dy,
            expected_dxx,
            expected_dxy,
            expected_dyy,
        ],
        TOL,
        TOL,
    );

    // Directional derivative extraction.
    let df_dx = f.differentiate_1();
    assert_allclose(
        &[df_dx.val, df_dx.d1val1, df_dx.d1val2],
        &[expected_dx, expected_dxx, expected_dxy],
        TOL,
        TOL,
    );
    let df_dy = f.differentiate_2();
    assert_allclose(
        &[df_dy.val, df_dy.d1val1, df_dy.d1val2],
        &[expected_dy, expected_dxy, expected_dyy],
        TOL,
        TOL,
    );
}

proptest! {
    /// Property check that [`AutoDiffReal2VarOrder2`] agrees with central
    /// first and second finite differences across `(0.25, 0.85)^2`.
    #[test]
    fn test_order2_elementary_chain_matches_finite_differences(
        xv in 0.25_f64..0.85_f64,
        yv in 0.25_f64..0.85_f64
    ) {
        let eval_hyper =
            |x: AutoDiffReal2VarOrder2, y: AutoDiffReal2VarOrder2| {
                x.sinpi() * y.cospi()
                    + x.safe_sqrt() * y.log1p()
                    + x.exp10() / (y.cosh() + 1.0)
                    + x.atanh() * y.asin()
            };

        let z = eval_hyper(
            AutoDiffReal2VarOrder2::var1(xv),
            AutoDiffReal2VarOrder2::var2(yv),
        );
        // Step h = 1e-4 balances O(h^2) truncation error and O(eps / h^2)
        // roundoff error for central second differences.
        let h = 1.0e-4;
        let f00 = z.val;
        let fpx = eval_hyper(
            AutoDiffReal2VarOrder2::constant(xv + h),
            AutoDiffReal2VarOrder2::constant(yv),
        ).val;
        let fmx = eval_hyper(
            AutoDiffReal2VarOrder2::constant(xv - h),
            AutoDiffReal2VarOrder2::constant(yv),
        ).val;
        let fpy = eval_hyper(
            AutoDiffReal2VarOrder2::constant(xv),
            AutoDiffReal2VarOrder2::constant(yv + h),
        ).val;
        let fmy = eval_hyper(
            AutoDiffReal2VarOrder2::constant(xv),
            AutoDiffReal2VarOrder2::constant(yv - h),
        ).val;

        let fd_dx = (fpx - fmx) / (2.0 * h);
        let fd_dy = (fpy - fmy) / (2.0 * h);
        let fd_dxx = (fpx - 2.0 * f00 + fmx) / (h * h);
        let fd_dyy = (fpy - 2.0 * f00 + fmy) / (h * h);

        prop_assert!((z.d1val1 - fd_dx).abs() < 1.0e-6);
        prop_assert!((z.d1val2 - fd_dy).abs() < 1.0e-6);
        prop_assert!((z.d2val1 - fd_dxx).abs() < 1.0e-5);
        prop_assert!((z.d2val2 - fd_dyy).abs() < 1.0e-5);
    }
}

/// Regression test (`#165` R2): `expm1` near zero must evaluate `spyres_math::expm1(x)`
/// rather than `exp(x) - 1.0` so small inputs do not suffer catastrophic cancellation.
#[test]
fn test_expm1_avoids_catastrophic_cancellation_near_zero() {
    let x0 = 1.0e-17_f64;
    let d1 = AutoDiffReal1VarOrder1::independent(x0, 0).expm1();
    let d2 = AutoDiffReal2VarOrder2::var1(x0).expm1();
    let expected_val = spyres_math::expm1(x0);
    let expected_deriv = spyres_math::exp(x0);

    assert_ne!(d1.val, 0.0);
    assert_eq!(d1.val.to_bits(), expected_val.to_bits());
    assert_eq!(d1.d1[0].to_bits(), expected_deriv.to_bits());

    assert_ne!(d2.val, 0.0);
    assert_eq!(d2.val.to_bits(), expected_val.to_bits());
    assert_eq!(d2.d1val1.to_bits(), expected_deriv.to_bits());
    assert_eq!(d2.d2val1.to_bits(), expected_deriv.to_bits());
}
