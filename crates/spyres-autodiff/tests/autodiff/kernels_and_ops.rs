// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted branch, kernel, operator, and serde coverage tests for
//! `spyres-autodiff` (`COV3c-1`, Refs #345).

use std::fmt;

use serde::de::{self, DeserializeSeed, SeqAccess, Visitor};
use serde::ser::SerializeTuple;
use serde::{Deserialize, Serialize, Serializer};
use spyres_autodiff::kernels::{
    binary_pow, unary_abs, unary_acos, unary_acosh, unary_acospi, unary_asin,
    unary_asinh, unary_asinpi, unary_atan, unary_atanh, unary_atanpi, unary_cos,
    unary_cosh, unary_cospi, unary_exp, unary_exp10, unary_expm1, unary_log,
    unary_log10, unary_log1p, unary_log2, unary_pow_scalar, unary_powm1,
    unary_pown, unary_rpow_scalar, unary_safe_log, unary_safe_log10,
    unary_safe_sqrt, unary_sign, unary_sin, unary_sinh, unary_sinpi, unary_sqrt,
    unary_tan, unary_tanh, unary_tanpi,
};
use spyres_autodiff::kernels3::{
    unary3_pown, unary3_safe_log, unary3_safe_log10, unary3_safe_sqrt,
};
use spyres_autodiff::{
    arrays_have_nan, AutoDiffReal1VarOrder1, AutoDiffReal2VarOrder1,
    AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3,
};
use spyres_const::{LN10, LN2, PI};
use spyres_math::{
    acos, acosh, asin, asinh, atan, atanh, cos, cosh, cospi, exp, exp10, expm1,
    f_sqrt_mesa, log, log10, log1p, log2, pow, sin, sinh, sinpi, tan, tanh, tanpi,
};

fn pow_u32(base: f64, exp_n: u32) -> f64 {
    let mut out = 1.0;
    for _ in 0..exp_n {
        out *= base;
    }
    out
}

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn assert_unary_kernel(
    name: &str,
    kernel: fn(f64) -> (f64, f64, f64),
    x_val: f64,
    exp_val: f64,
    exp_d1: f64,
    exp_d2: f64,
    tol: f64,
) {
    let (val, d1, d2) = kernel(x_val);
    assert_near(val, exp_val, tol, &format!("{name}.val"));
    assert_near(d1, exp_d1, tol, &format!("{name}.d1"));
    assert_near(d2, exp_d2, tol, &format!("{name}.d2"));
}

fn assert_unary_pown_order(order: u32) {
    let x_val = 1.35_f64;
    let nf = f64::from(order);
    let (f_val, d1_val, d2_val) = unary_pown(x_val, order);
    assert_near(
        f_val,
        pow_u32(x_val, order),
        1.0e-13,
        &format!("pown({order}).val"),
    );
    assert_near(
        d1_val,
        nf * pow_u32(x_val, order - 1),
        1.0e-12,
        &format!("pown({order}).d1"),
    );
    assert_near(
        d2_val,
        nf * (nf - 1.0) * pow_u32(x_val, order - 2),
        1.0e-11,
        &format!("pown({order}).d2"),
    );
}

fn assert_unary3_pown_order(order: u32) {
    let x_val = 1.3_f64;
    let nf = f64::from(order);
    let (f_val, d1_val, d2_val, d3_val) = unary3_pown(x_val, order);
    assert_near(
        f_val,
        pow_u32(x_val, order),
        1.0e-13,
        &format!("pown3({order}).val"),
    );
    assert_near(
        d1_val,
        nf * pow_u32(x_val, order - 1),
        1.0e-12,
        &format!("pown3({order}).d1"),
    );
    assert_near(
        d2_val,
        nf * (nf - 1.0) * pow_u32(x_val, order - 2),
        1.0e-11,
        &format!("pown3({order}).d2"),
    );
    let d3_exp = if order >= 3 {
        nf * (nf - 1.0) * (nf - 2.0) * pow_u32(x_val, order - 3)
    } else {
        0.0
    };
    assert_near(d3_val, d3_exp, 1.0e-10, &format!("pown3({order}).d3"));
}

fn order1_2var_linear_expr() -> AutoDiffReal2VarOrder1 {
    let var_x = AutoDiffReal2VarOrder1::independent(2.0, 0);
    let var_y = AutoDiffReal2VarOrder1::independent(3.0, 1);
    var_x * 2.0 + var_y
}

fn order1_1var_pair() -> (AutoDiffReal1VarOrder1, AutoDiffReal1VarOrder1) {
    (
        AutoDiffReal1VarOrder1::independent(2.5, 0),
        AutoDiffReal1VarOrder1::independent(4.0, 0),
    )
}

fn order1_2var_pair() -> (AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1) {
    (
        AutoDiffReal2VarOrder1::independent(2.5, 0),
        AutoDiffReal2VarOrder1::independent(4.0, 1),
    )
}

fn order2_pair() -> (AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder2) {
    (
        AutoDiffReal2VarOrder2::var1(2.5),
        AutoDiffReal2VarOrder2::var2(4.0),
    )
}

fn order3_pair() -> (AutoDiffReal2VarOrder3, AutoDiffReal2VarOrder3) {
    (
        AutoDiffReal2VarOrder3::new(2.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        AutoDiffReal2VarOrder3::new(4.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )
}

// --- Smooth unary kernels: exact closed-form analytic derivatives ---

#[test]
fn kernel_unary_sqrt_matches_analytic_derivatives() {
    let x = 0.7;
    let s = f_sqrt_mesa(x);
    assert_unary_kernel("sqrt", unary_sqrt, x, s, 0.5 / s, -0.25 / (x * s), 1.0e-13);
}

#[test]
fn kernel_unary_exp_matches_analytic_derivatives() {
    let x = 0.4;
    let e = exp(x);
    let (v, d1, d2) = unary_exp(x);
    assert_eq!(v.to_bits(), e.to_bits());
    assert_eq!(d1.to_bits(), e.to_bits());
    assert_eq!(d2.to_bits(), e.to_bits());
}

#[test]
fn kernel_unary_expm1_matches_analytic_derivatives() {
    let x = 0.4;
    let (v, d1, d2) = unary_expm1(x);
    assert_eq!(v.to_bits(), expm1(x).to_bits());
    assert_eq!(d1.to_bits(), exp(x).to_bits());
    assert_eq!(d2.to_bits(), exp(x).to_bits());
}

#[test]
fn kernel_unary_exp10_matches_analytic_derivatives() {
    let x = 0.3;
    let e = exp10(x);
    assert_unary_kernel(
        "exp10",
        unary_exp10,
        x,
        e,
        e * LN10,
        e * LN10 * LN10,
        1.0e-13,
    );
}

#[test]
fn kernel_unary_powm1_matches_analytic_derivatives() {
    let x = 1.7;
    assert_unary_kernel(
        "powm1",
        unary_powm1,
        x,
        1.0 / x,
        -1.0 / (x * x),
        2.0 / (x * x * x),
        1.0e-14,
    );
}

#[test]
fn kernel_unary_log_matches_analytic_derivatives() {
    let x = 1.6;
    assert_unary_kernel(
        "log",
        unary_log,
        x,
        log(x),
        1.0 / x,
        -1.0 / (x * x),
        1.0e-14,
    );
}

#[test]
fn kernel_unary_log1p_matches_analytic_derivatives() {
    let x = 0.4;
    let u = 1.0 + x;
    assert_unary_kernel(
        "log1p",
        unary_log1p,
        x,
        log1p(x),
        1.0 / u,
        -1.0 / (u * u),
        1.0e-14,
    );
}

#[test]
fn kernel_unary_log10_matches_analytic_derivatives() {
    let x = 1.6;
    assert_unary_kernel(
        "log10",
        unary_log10,
        x,
        log10(x),
        1.0 / (x * LN10),
        -1.0 / (x * x * LN10),
        1.0e-14,
    );
}

#[test]
fn kernel_unary_log2_matches_analytic_derivatives() {
    let x = 1.6;
    assert_unary_kernel(
        "log2",
        unary_log2,
        x,
        log2(x),
        1.0 / (x * LN2),
        -1.0 / (x * x * LN2),
        1.0e-14,
    );
}

#[test]
fn kernel_unary_sin_matches_analytic_derivatives() {
    let x = 0.6;
    let (s, c) = (sin(x), cos(x));
    let (v, d1, d2) = unary_sin(x);
    assert_eq!(v.to_bits(), s.to_bits());
    assert_eq!(d1.to_bits(), c.to_bits());
    assert_eq!(d2.to_bits(), (-s).to_bits());
}

#[test]
fn kernel_unary_cos_matches_analytic_derivatives() {
    let x = 0.6;
    let (s, c) = (sin(x), cos(x));
    let (v, d1, d2) = unary_cos(x);
    assert_eq!(v.to_bits(), c.to_bits());
    assert_eq!(d1.to_bits(), (-s).to_bits());
    assert_eq!(d2.to_bits(), (-c).to_bits());
}

#[test]
fn kernel_unary_tan_matches_analytic_derivatives() {
    let x = 0.4;
    let t = tan(x);
    let c = cos(x);
    let sec2 = 1.0 / (c * c);
    assert_unary_kernel(
        "tan",
        unary_tan,
        x,
        t,
        sec2,
        2.0 * t * sec2,
        1.0e-13,
    );
}

#[test]
fn kernel_unary_sinpi_matches_analytic_derivatives() {
    let x = 0.2;
    let (s, c) = (sinpi(x), cospi(x));
    assert_unary_kernel(
        "sinpi",
        unary_sinpi,
        x,
        s,
        PI * c,
        -(PI * PI) * s,
        1.0e-13,
    );
}

#[test]
fn kernel_unary_cospi_matches_analytic_derivatives() {
    let x = 0.2;
    let (s, c) = (sinpi(x), cospi(x));
    assert_unary_kernel(
        "cospi",
        unary_cospi,
        x,
        c,
        -PI * s,
        -(PI * PI) * c,
        1.0e-13,
    );
}

#[test]
fn kernel_unary_tanpi_matches_analytic_derivatives() {
    let x = 0.15;
    let t = tanpi(x);
    let c = cospi(x);
    let sec2 = 1.0 / (c * c);
    assert_unary_kernel(
        "tanpi",
        unary_tanpi,
        x,
        t,
        PI * sec2,
        2.0 * PI * PI * t * sec2,
        1.0e-12,
    );
}

#[test]
fn kernel_unary_sinh_matches_analytic_derivatives() {
    let x = 0.5;
    let (sh, ch) = (sinh(x), cosh(x));
    let (v, d1, d2) = unary_sinh(x);
    assert_eq!(v.to_bits(), sh.to_bits());
    assert_eq!(d1.to_bits(), ch.to_bits());
    assert_eq!(d2.to_bits(), sh.to_bits());
}

#[test]
fn kernel_unary_cosh_matches_analytic_derivatives() {
    let x = 0.5;
    let (sh, ch) = (sinh(x), cosh(x));
    let (v, d1, d2) = unary_cosh(x);
    assert_eq!(v.to_bits(), ch.to_bits());
    assert_eq!(d1.to_bits(), sh.to_bits());
    assert_eq!(d2.to_bits(), ch.to_bits());
}

#[test]
fn kernel_unary_tanh_matches_analytic_derivatives() {
    let x = 0.5;
    let th = tanh(x);
    let ch = cosh(x);
    let sech2 = 1.0 / (ch * ch);
    assert_unary_kernel(
        "tanh",
        unary_tanh,
        x,
        th,
        sech2,
        -2.0 * th * sech2,
        1.0e-13,
    );
}

#[test]
fn kernel_unary_asin_matches_analytic_derivatives() {
    let x = 0.4;
    let omx2 = 1.0 - x * x;
    let sq = f_sqrt_mesa(omx2);
    assert_unary_kernel(
        "asin",
        unary_asin,
        x,
        asin(x),
        1.0 / sq,
        x / (omx2 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_acos_matches_analytic_derivatives() {
    let x = 0.4;
    let omx2 = 1.0 - x * x;
    let sq = f_sqrt_mesa(omx2);
    assert_unary_kernel(
        "acos",
        unary_acos,
        x,
        acos(x),
        -1.0 / sq,
        -x / (omx2 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_atan_matches_analytic_derivatives() {
    let x = 0.6;
    let opx2 = 1.0 + x * x;
    assert_unary_kernel(
        "atan",
        unary_atan,
        x,
        atan(x),
        1.0 / opx2,
        -2.0 * x / (opx2 * opx2),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_asinpi_matches_analytic_derivatives() {
    let x = 0.4;
    let omx2 = 1.0 - x * x;
    let sq = f_sqrt_mesa(omx2);
    assert_unary_kernel(
        "asinpi",
        unary_asinpi,
        x,
        asin(x) / PI,
        1.0 / (PI * sq),
        x / (PI * omx2 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_acospi_matches_analytic_derivatives() {
    let x = 0.4;
    let omx2 = 1.0 - x * x;
    let sq = f_sqrt_mesa(omx2);
    assert_unary_kernel(
        "acospi",
        unary_acospi,
        x,
        acos(x) / PI,
        -1.0 / (PI * sq),
        -x / (PI * omx2 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_atanpi_matches_analytic_derivatives() {
    let x = 0.6;
    let opx2 = 1.0 + x * x;
    assert_unary_kernel(
        "atanpi",
        unary_atanpi,
        x,
        atan(x) / PI,
        1.0 / (PI * opx2),
        -2.0 * x / (PI * opx2 * opx2),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_asinh_matches_analytic_derivatives() {
    let x = 0.7;
    let x2p1 = x * x + 1.0;
    let sq = f_sqrt_mesa(x2p1);
    assert_unary_kernel(
        "asinh",
        unary_asinh,
        x,
        asinh(x),
        1.0 / sq,
        -x / (x2p1 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_acosh_matches_analytic_derivatives() {
    let x = 1.7;
    let x2m1 = x * x - 1.0;
    let sq = f_sqrt_mesa(x2m1);
    assert_unary_kernel(
        "acosh",
        unary_acosh,
        x,
        acosh(x),
        1.0 / sq,
        -x / (x2m1 * sq),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_atanh_matches_analytic_derivatives() {
    let x = 0.4;
    let omx2 = 1.0 - x * x;
    assert_unary_kernel(
        "atanh",
        unary_atanh,
        x,
        atanh(x),
        1.0 / omx2,
        2.0 * x / (omx2 * omx2),
        1.0e-13,
    );
}

#[test]
fn kernel_unary_pow_scalar_matches_analytic_derivatives() {
    let (pf, pd1, pd2) = unary_pow_scalar(1.7, 2.5);
    assert_near(pf, pow(1.7, 2.5), 1.0e-13, "pow_scalar.val");
    assert_near(pd1, 2.5 * pow(1.7, 1.5), 1.0e-12, "pow_scalar.d1");
    assert_near(pd2, 2.5 * 1.5 * pow(1.7, 0.5), 1.0e-12, "pow_scalar.d2");
}

#[test]
fn kernel_unary_rpow_scalar_matches_analytic_derivatives() {
    let base = 2.3_f64;
    let expo = 1.4_f64;
    let (rf, rd1, rd2) = unary_rpow_scalar(base, expo);
    let ln_b = log(base);
    let val = pow(base, expo);
    assert_near(rf, val, 1.0e-13, "rpow_scalar.val");
    assert_near(rd1, val * ln_b, 1.0e-12, "rpow_scalar.d1");
    assert_near(rd2, val * ln_b * ln_b, 1.0e-12, "rpow_scalar.d2");
}

// --- Sign, abs, safe-domain guards, pown, and binary_pow kernels ---

#[test]
fn kernel_unary_sign_positive_returns_one_with_zero_derivatives() {
    assert_eq!(unary_sign(2.5), (1.0, 0.0, 0.0));
}

#[test]
fn kernel_unary_sign_negative_returns_minus_one_with_zero_derivatives() {
    assert_eq!(unary_sign(-2.5), (-1.0, 0.0, 0.0));
}

#[test]
fn kernel_unary_abs_positive_returns_value_with_plus_one_slope() {
    assert_eq!(unary_abs(2.5), (2.5, 1.0, 0.0));
}

#[test]
fn kernel_unary_abs_negative_returns_negated_value_with_minus_one_slope() {
    assert_eq!(unary_abs(-2.5), (2.5, -1.0, 0.0));
}

#[test]
fn kernel_unary_safe_sqrt_positive_matches_analytic_derivatives() {
    let (v, d1, d2) = unary_safe_sqrt(2.25);
    assert_near(v, 1.5, 1.0e-14, "safe_sqrt(+).val");
    assert_near(d1, 1.0 / 3.0, 1.0e-14, "safe_sqrt(+).d1");
    assert_near(d2, -0.25 / (2.25 * 1.5), 1.0e-14, "safe_sqrt(+).d2");
}

#[test]
fn kernel_unary_safe_sqrt_zero_returns_zeros() {
    assert_eq!(unary_safe_sqrt(0.0), (0.0, 0.0, 0.0));
}

#[test]
fn kernel_unary_safe_sqrt_negative_returns_zeros() {
    assert_eq!(unary_safe_sqrt(-1.0), (0.0, 0.0, 0.0));
}

#[test]
fn kernel_unary_safe_sqrt_nan_propagates_nan() {
    let (vn, d1n, d2n) = unary_safe_sqrt(f64::NAN);
    assert!(vn.is_nan() && d1n.is_nan() && d2n.is_nan());
}

#[test]
fn kernel_unary_safe_log_active_matches_analytic_derivatives() {
    let (lv, ld1, ld2) = unary_safe_log(2.5);
    assert_near(lv, log(2.5), 1.0e-14, "safe_log(+).val");
    assert_near(ld1, 0.4, 1.0e-14, "safe_log(+).d1");
    assert_near(ld2, -0.16, 1.0e-14, "safe_log(+).d2");
}

#[test]
fn kernel_unary_safe_log_zero_clamps_with_zero_derivatives() {
    let (c0, cd1, cd2) = unary_safe_log(0.0);
    assert!(c0.is_finite() && c0 < -100.0);
    assert_eq!((cd1, cd2), (0.0, 0.0));
}

#[test]
fn kernel_unary_safe_log_negative_clamps_with_zero_derivatives() {
    let (c0, _, _) = unary_safe_log(0.0);
    assert_eq!(unary_safe_log(-1.0), (c0, 0.0, 0.0));
}

#[test]
fn kernel_unary_safe_log_nan_clamps_with_zero_derivatives() {
    let (nan_val, nan_d1, nan_d2) = unary_safe_log(f64::NAN);
    assert!(nan_val.is_finite() && (nan_d1, nan_d2) == (0.0, 0.0));
}

#[test]
fn kernel_unary_safe_log10_active_matches_analytic_derivatives() {
    let (l10, d1_10, d2_10) = unary_safe_log10(2.5);
    assert_near(l10, log10(2.5), 1.0e-14, "safe_log10(+).val");
    assert_near(d1_10, 1.0 / (2.5 * LN10), 1.0e-14, "safe_log10(+).d1");
    assert_near(d2_10, -1.0 / (6.25 * LN10), 1.0e-14, "safe_log10(+).d2");
}

#[test]
fn kernel_unary_safe_log10_zero_clamps_with_zero_derivatives() {
    let (c10, c10_d1, c10_d2) = unary_safe_log10(0.0);
    assert!(c10.is_finite() && c10 < -50.0);
    assert_eq!((c10_d1, c10_d2), (0.0, 0.0));
}

#[test]
fn kernel_unary_safe_log10_negative_clamps_with_zero_derivatives() {
    let (c10, _, _) = unary_safe_log10(0.0);
    assert_eq!(unary_safe_log10(-2.0), (c10, 0.0, 0.0));
}

#[test]
fn kernel_unary_safe_log10_nan_clamps_with_zero_derivatives() {
    let (l10_nan, d1_nan, d2_nan) = unary_safe_log10(f64::NAN);
    assert!(l10_nan.is_finite() && (d1_nan, d2_nan) == (0.0, 0.0));
}

#[test]
fn kernel_unary_pown_order2_matches_exact_derivatives() {
    assert_unary_pown_order(2);
}

#[test]
fn kernel_unary_pown_order3_matches_exact_derivatives() {
    assert_unary_pown_order(3);
}

#[test]
fn kernel_unary_pown_order4_matches_exact_derivatives() {
    assert_unary_pown_order(4);
}

#[test]
fn kernel_unary_pown_order5_matches_exact_derivatives() {
    assert_unary_pown_order(5);
}

#[test]
fn kernel_unary_pown_order6_matches_exact_derivatives() {
    assert_unary_pown_order(6);
}

#[test]
fn kernel_unary_pown_order7_matches_exact_derivatives() {
    assert_unary_pown_order(7);
}

#[test]
fn kernel_unary_pown_order8_matches_exact_derivatives() {
    assert_unary_pown_order(8);
}

#[test]
fn kernel_unary_pown_order9_falls_back_to_exact_derivatives() {
    assert_unary_pown_order(9);
}

#[test]
fn kernel_binary_pow_positive_base_matches_analytic_partials() {
    let x_val = 1.7_f64;
    let y_val = 2.3_f64;
    let (primal, dx, dy, dxx, dxy, dyy) = binary_pow(x_val, y_val);
    let ln_x = log(x_val);
    let v_pow = pow(x_val, y_val);
    assert_near(primal, v_pow, 1.0e-13, "binary_pow.f");
    assert_near(dx, y_val * pow(x_val, y_val - 1.0), 1.0e-12, "binary_pow.fx");
    assert_near(dy, v_pow * ln_x, 1.0e-12, "binary_pow.fy");
    assert_near(
        dxx,
        y_val * (y_val - 1.0) * pow(x_val, y_val - 2.0),
        1.0e-12,
        "binary_pow.fxx",
    );
    assert_near(
        dxy,
        pow(x_val, y_val - 1.0) * (1.0 + y_val * ln_x),
        1.0e-12,
        "binary_pow.fxy",
    );
    assert_near(dyy, v_pow * ln_x * ln_x, 1.0e-12, "binary_pow.fyy");
}

// --- Third-order kernels ---

#[test]
fn kernel3_unary_safe_sqrt_negative_returns_zeros() {
    assert_eq!(unary3_safe_sqrt(-1.0), (0.0, 0.0, 0.0, 0.0));
}

#[test]
fn kernel3_unary_safe_sqrt_nan_propagates_nan() {
    let (sn, sd1, sd2, sd3) = unary3_safe_sqrt(f64::NAN);
    assert!(sn.is_nan() && sd1.is_nan() && sd2.is_nan() && sd3.is_nan());
}

#[test]
fn kernel3_unary_safe_log_zero_clamps_with_zero_derivatives() {
    let (cl, cl1, cl2, cl3) = unary3_safe_log(0.0);
    assert!(cl.is_finite() && cl < -100.0);
    assert_eq!((cl1, cl2, cl3), (0.0, 0.0, 0.0));
}

#[test]
fn kernel3_unary_safe_log10_zero_clamps_with_zero_derivatives() {
    let (cl10, cl10_1, cl10_2, cl10_3) = unary3_safe_log10(0.0);
    assert!(cl10.is_finite() && cl10 < -50.0);
    assert_eq!((cl10_1, cl10_2, cl10_3), (0.0, 0.0, 0.0));
}

#[test]
fn kernel3_unary_pown_order2_matches_exact_derivatives() {
    assert_unary3_pown_order(2);
}

#[test]
fn kernel3_unary_pown_order3_matches_exact_derivatives() {
    assert_unary3_pown_order(3);
}

#[test]
fn kernel3_unary_pown_order4_matches_exact_derivatives() {
    assert_unary3_pown_order(4);
}

#[test]
fn kernel3_unary_pown_order5_matches_exact_derivatives() {
    assert_unary3_pown_order(5);
}

#[test]
fn kernel3_unary_pown_order6_matches_exact_derivatives() {
    assert_unary3_pown_order(6);
}

#[test]
fn kernel3_unary_pown_order7_matches_exact_derivatives() {
    assert_unary3_pown_order(7);
}

#[test]
fn kernel3_unary_pown_order8_matches_exact_derivatives() {
    assert_unary3_pown_order(8);
}

#[test]
fn kernel3_unary_pown_order9_falls_back_to_exact_derivatives() {
    assert_unary3_pown_order(9);
}

// --- Support NaN reduction checks ---

#[test]
fn support_arrays_have_nan_small_finite_returns_false() {
    assert!(!arrays_have_nan(1.0, &[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]));
}

#[test]
fn support_arrays_have_nan_small_init_nan_returns_true() {
    assert!(arrays_have_nan(
        f64::NAN,
        &[1.0, 2.0, 3.0],
        &[4.0, 5.0, 6.0],
    ));
}

#[test]
fn support_arrays_have_nan_small_lhs_nan_returns_true() {
    assert!(arrays_have_nan(
        1.0,
        &[1.0, f64::NAN, 3.0],
        &[4.0, 5.0, 6.0],
    ));
}

#[test]
fn support_arrays_have_nan_small_rhs_nan_returns_true() {
    assert!(arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0],
        &[4.0, 5.0, f64::NAN],
    ));
}

#[test]
fn support_arrays_have_nan_large_finite_returns_false() {
    assert!(!arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
}

#[test]
fn support_arrays_have_nan_large_init_nan_returns_true() {
    assert!(arrays_have_nan(
        f64::NAN,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
}

#[test]
fn support_arrays_have_nan_large_chunk_nan_returns_true() {
    assert!(arrays_have_nan(
        1.0,
        &[1.0, f64::NAN, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
}

#[test]
fn support_arrays_have_nan_large_lhs_tail_nan_returns_true() {
    assert!(arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, f64::NAN],
        &[6.0, 7.0, 8.0, 9.0, 10.0],
    ));
}

#[test]
fn support_arrays_have_nan_large_rhs_tail_nan_returns_true() {
    assert!(arrays_have_nan(
        1.0,
        &[1.0, 2.0, 3.0, 4.0, 5.0],
        &[6.0, 7.0, 8.0, 9.0, f64::NAN],
    ));
}

// --- Serde test doubles & helpers ---

#[derive(Debug)]
struct SerError(String);

impl fmt::Display for SerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SerError {}

impl serde::ser::Error for SerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

impl de::Error for SerError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self(msg.to_string())
    }
}

struct VecTupleSerializer {
    buf: Vec<f64>,
}

impl Serializer for &mut VecTupleSerializer {
    type Ok = ();
    type Error = SerError;
    type SerializeSeq = serde::ser::Impossible<(), SerError>;
    type SerializeTuple = Self;
    type SerializeTupleStruct = serde::ser::Impossible<(), SerError>;
    type SerializeTupleVariant = serde::ser::Impossible<(), SerError>;
    type SerializeMap = serde::ser::Impossible<(), SerError>;
    type SerializeStruct = serde::ser::Impossible<(), SerError>;
    type SerializeStructVariant = serde::ser::Impossible<(), SerError>;

    fn serialize_f64(self, v: f64) -> Result<Self::Ok, Self::Error> {
        self.buf.push(v);
        Ok(())
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self::SerializeTuple, Self::Error> {
        Ok(self)
    }

    fn serialize_bool(self, _v: bool) -> Result<(), Self::Error> {
        Err(SerError("unexpected bool".into()))
    }
    fn serialize_i8(self, _v: i8) -> Result<(), Self::Error> {
        Err(SerError("unexpected i8".into()))
    }
    fn serialize_i16(self, _v: i16) -> Result<(), Self::Error> {
        Err(SerError("unexpected i16".into()))
    }
    fn serialize_i32(self, _v: i32) -> Result<(), Self::Error> {
        Err(SerError("unexpected i32".into()))
    }
    fn serialize_i64(self, _v: i64) -> Result<(), Self::Error> {
        Err(SerError("unexpected i64".into()))
    }
    fn serialize_u8(self, _v: u8) -> Result<(), Self::Error> {
        Err(SerError("unexpected u8".into()))
    }
    fn serialize_u16(self, _v: u16) -> Result<(), Self::Error> {
        Err(SerError("unexpected u16".into()))
    }
    fn serialize_u32(self, _v: u32) -> Result<(), Self::Error> {
        Err(SerError("unexpected u32".into()))
    }
    fn serialize_u64(self, _v: u64) -> Result<(), Self::Error> {
        Err(SerError("unexpected u64".into()))
    }
    fn serialize_f32(self, _v: f32) -> Result<(), Self::Error> {
        Err(SerError("unexpected f32".into()))
    }
    fn serialize_char(self, _v: char) -> Result<(), Self::Error> {
        Err(SerError("unexpected char".into()))
    }
    fn serialize_str(self, _v: &str) -> Result<(), Self::Error> {
        Err(SerError("unexpected str".into()))
    }
    fn serialize_bytes(self, _v: &[u8]) -> Result<(), Self::Error> {
        Err(SerError("unexpected bytes".into()))
    }
    fn serialize_none(self) -> Result<(), Self::Error> {
        Err(SerError("unexpected none".into()))
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _v: &T) -> Result<(), Self::Error> {
        Err(SerError("unexpected some".into()))
    }
    fn serialize_unit(self) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit".into()))
    }
    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit_struct".into()))
    }
    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected unit_variant".into()))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected newtype_struct".into()))
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _value: &T,
    ) -> Result<(), Self::Error> {
        Err(SerError("unexpected newtype_variant".into()))
    }
    fn serialize_seq(self, _len: Option<usize>) -> Result<Self::SerializeSeq, Self::Error> {
        Err(SerError("unexpected seq".into()))
    }
    fn serialize_tuple_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleStruct, Self::Error> {
        Err(SerError("unexpected tuple_struct".into()))
    }
    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeTupleVariant, Self::Error> {
        Err(SerError("unexpected tuple_variant".into()))
    }
    fn serialize_map(self, _len: Option<usize>) -> Result<Self::SerializeMap, Self::Error> {
        Err(SerError("unexpected map".into()))
    }
    fn serialize_struct(
        self,
        _name: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStruct, Self::Error> {
        Err(SerError("unexpected struct".into()))
    }
    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _variant_index: u32,
        _variant: &'static str,
        _len: usize,
    ) -> Result<Self::SerializeStructVariant, Self::Error> {
        Err(SerError("unexpected struct_variant".into()))
    }
}

impl SerializeTuple for &mut VecTupleSerializer {
    type Ok = ();
    type Error = SerError;

    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<(), Self::Error> {
        value.serialize(&mut **self)
    }

    fn end(self) -> Result<Self::Ok, Self::Error> {
        Ok(())
    }
}

struct F64Deserializer(f64);

impl<'de> de::Deserializer<'de> for F64Deserializer {
    type Error = SerError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        visitor.visit_f64(self.0)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

struct SliceSeqDeserializer<'a> {
    items: &'a [f64],
    pos: usize,
    as_unit: bool,
}

impl<'de> SeqAccess<'de> for &mut SliceSeqDeserializer<'_> {
    type Error = SerError;

    fn next_element_seed<T: DeserializeSeed<'de>>(
        &mut self,
        seed: T,
    ) -> Result<Option<T::Value>, Self::Error> {
        if self.pos >= self.items.len() {
            return Ok(None);
        }
        let val = self.items[self.pos];
        self.pos += 1;
        seed.deserialize(F64Deserializer(val)).map(Some)
    }
}

impl<'de> de::Deserializer<'de> for &mut SliceSeqDeserializer<'_> {
    type Error = SerError;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
        if self.as_unit {
            visitor.visit_unit()
        } else {
            visitor.visit_seq(self)
        }
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
        bytes byte_buf option unit unit_struct newtype_struct seq tuple
        tuple_struct map struct enum identifier ignored_any
    }
}

fn deserialize_order1_2var(items: &[f64], as_unit: bool) -> Result<AutoDiffReal2VarOrder1, SerError> {
    let mut de = SliceSeqDeserializer {
        items,
        pos: 0,
        as_unit,
    };
    AutoDiffReal2VarOrder1::deserialize(&mut de)
}

// --- Order 1 constructors, aliases, and serde ---

#[test]
fn order1_zero_initializes_zero_value_and_partials() {
    let zero_dual = AutoDiffReal2VarOrder1::zero();
    assert_eq!(zero_dual.val, 0.0);
    assert_eq!(zero_dual.d1, [0.0, 0.0]);
}

#[test]
fn order1_default_initializes_zero_value_and_partials() {
    let default_dual = AutoDiffReal2VarOrder1::default();
    assert_eq!(default_dual.val, 0.0);
    assert_eq!(default_dual.d1, [0.0, 0.0]);
}

#[test]
fn order1_from_scalar_sets_val_with_zero_partials() {
    let const_dual = AutoDiffReal2VarOrder1::from(3.5);
    assert_eq!(const_dual.val, 3.5);
    assert_eq!(const_dual.d1, [0.0, 0.0]);
}

#[test]
fn order1_ln_alias_matches_natural_log_and_d1val_accessors() {
    let ln_dual = order1_2var_linear_expr().ln();
    assert_near(ln_dual.val, log(7.0), 1.0e-14, "ln.val");
    assert_near(ln_dual.d1val1(), 2.0 / 7.0, 1.0e-14, "ln.d1val1");
    assert_near(ln_dual.d1val2(), 1.0 / 7.0, 1.0e-14, "ln.d1val2");
}

#[test]
fn order1_recip_alias_matches_reciprocal_and_derivative() {
    let rec = order1_2var_linear_expr().recip();
    assert_near(rec.val, 1.0 / 7.0, 1.0e-14, "recip.val");
    assert_near(rec.d1val1(), -2.0 / 49.0, 1.0e-14, "recip.d1val1");
    assert_near(rec.d1val2(), -1.0 / 49.0, 1.0e-14, "recip.d1val2");
}

#[test]
fn order1_apply_unary_sin_propagates_chain_rule() {
    let sin_dual = order1_2var_linear_expr().apply_unary(unary_sin);
    assert_near(sin_dual.val, sin(7.0), 1.0e-14, "apply_unary.val");
    assert_near(sin_dual.d1val1(), 2.0 * cos(7.0), 1.0e-14, "apply_unary.d1val1");
    assert_near(sin_dual.d1val2(), cos(7.0), 1.0e-14, "apply_unary.d1val2");
}

#[test]
fn order1_serialize_writes_val_and_partials_as_tuple() {
    let orig = AutoDiffReal2VarOrder1::new(1.5, [-2.25, 4.75]);
    let mut ser = VecTupleSerializer { buf: Vec::new() };
    orig.serialize(&mut ser).expect("serialize succeeds");
    assert_eq!(ser.buf, vec![1.5, -2.25, 4.75]);
}

#[test]
fn order1_deserialize_valid_tuple_restores_val_and_partials() {
    let back = deserialize_order1_2var(&[1.5, -2.25, 4.75], false).expect("deserialize succeeds");
    assert_eq!(back.val, 1.5);
    assert_eq!(back.d1, [-2.25, 4.75]);
}

#[test]
fn order1_deserialize_empty_sequence_returns_error() {
    assert!(deserialize_order1_2var(&[], false).is_err());
}

#[test]
fn order1_deserialize_truncated_sequence_returns_error() {
    assert!(deserialize_order1_2var(&[1.5], false).is_err());
}

#[test]
fn order1_deserialize_non_sequence_reports_expected_tuple_message() {
    let err = deserialize_order1_2var(&[], true).expect_err("non-seq should fail");
    assert!(err.to_string().contains("DualOrder1<2> tuple of 3 f64s"));
}

// --- Order 2 methods ---

#[test]
fn order2_make_binary_operator_matches_direct_pow() {
    let var_x = AutoDiffReal2VarOrder2::var1(1.7);
    let var_y = AutoDiffReal2VarOrder2::var2(2.3);
    let (primal, dx, dy, dxx, dxy, dyy) = binary_pow(var_x.val, var_y.val);
    let combined = var_x.make_binary_operator(var_y, primal, dx, dy, dxx, dxy, dyy);
    let direct = var_x.pow(var_y);
    assert_near(combined.val, direct.val, 1.0e-13, "make_binary.val");
    assert_near(combined.d1val1, direct.d1val1, 1.0e-12, "make_binary.d1x");
    assert_near(combined.d1val2, direct.d1val2, 1.0e-12, "make_binary.d1y");
    assert_near(combined.d2val1, direct.d2val1, 1.0e-11, "make_binary.d2x");
    assert_near(
        combined.d1val1_d1val2,
        direct.d1val1_d1val2,
        1.0e-11,
        "make_binary.d1xy",
    );
    assert_near(combined.d2val2, direct.d2val2, 1.0e-11, "make_binary.d2y");
}

#[test]
fn order2_apply_unary_exp_propagates_chain_rule() {
    let var_x = AutoDiffReal2VarOrder2::var1(1.7);
    let var_y = AutoDiffReal2VarOrder2::var2(2.3);
    let exp_dual = (var_x - var_y).apply_unary(unary_exp);
    let e_val = exp(1.7_f64 - 2.3_f64);
    assert_near(exp_dual.val, e_val, 1.0e-14, "order2.apply_unary.val");
    assert_near(exp_dual.d1val1, e_val, 1.0e-14, "order2.apply_unary.d1x");
    assert_near(exp_dual.d1val2, -e_val, 1.0e-14, "order2.apply_unary.d1y");
}

#[test]
fn order2_from_scalar_sets_val_with_zero_partials() {
    let const_dual = AutoDiffReal2VarOrder2::from(2.5);
    assert_eq!(const_dual.val, 2.5);
    assert_eq!(const_dual.d1val1, 0.0);
    assert_eq!(const_dual.d1val2, 0.0);
    assert_eq!(const_dual.d2val1, 0.0);
    assert_eq!(const_dual.d1val1_d1val2, 0.0);
    assert_eq!(const_dual.d2val2, 0.0);
}

#[test]
fn order2_pow4_matches_analytic_derivatives() {
    let x = AutoDiffReal2VarOrder2::var1(1.7);
    let out = x.pow4();
    assert_near(out.val, pow_u32(1.7, 4), 1.0e-13, "pow4.val");
    assert_near(out.d1val1, 4.0 * pow_u32(1.7, 3), 1.0e-12, "pow4.d1");
    assert_near(out.d2val1, 12.0 * pow_u32(1.7, 2), 1.0e-12, "pow4.d2");
}

#[test]
fn order2_pow6_matches_analytic_derivatives() {
    let x = AutoDiffReal2VarOrder2::var1(1.7);
    let out = x.pow6();
    assert_near(out.val, pow_u32(1.7, 6), 1.0e-12, "pow6.val");
    assert_near(out.d1val1, 6.0 * pow_u32(1.7, 5), 1.0e-11, "pow6.d1");
    assert_near(out.d2val1, 30.0 * pow_u32(1.7, 4), 1.0e-11, "pow6.d2");
}

#[test]
fn order2_pow7_matches_analytic_derivatives() {
    let x = AutoDiffReal2VarOrder2::var1(1.7);
    let out = x.pow7();
    assert_near(out.val, pow_u32(1.7, 7), 1.0e-12, "pow7.val");
    assert_near(out.d1val1, 7.0 * pow_u32(1.7, 6), 1.0e-11, "pow7.d1");
    assert_near(out.d2val1, 42.0 * pow_u32(1.7, 5), 1.0e-11, "pow7.d2");
}

#[test]
fn order2_pow8_matches_analytic_derivatives() {
    let x = AutoDiffReal2VarOrder2::var1(1.7);
    let out = x.pow8();
    assert_near(out.val, pow_u32(1.7, 8), 1.0e-11, "pow8.val");
    assert_near(out.d1val1, 8.0 * pow_u32(1.7, 7), 1.0e-11, "pow8.d1");
    assert_near(out.d2val1, 56.0 * pow_u32(1.7, 6), 1.0e-10, "pow8.d2");
}

#[test]
fn order2_dim_positive_difference_returns_difference_and_partials() {
    let var_x = AutoDiffReal2VarOrder2::var1(1.7);
    let var_y = AutoDiffReal2VarOrder2::var2(2.3);
    let out = var_y.dim(var_x);
    assert_near(out.val, 0.6, 1.0e-14, "dim.val");
    assert_near(out.d1val1, -1.0, 1.0e-14, "dim.d1x");
    assert_near(out.d1val2, 1.0, 1.0e-14, "dim.d1y");
}

#[test]
fn order2_dim_scalar_positive_difference_preserves_partials() {
    let var_y = AutoDiffReal2VarOrder2::var2(2.3);
    let out = var_y.dim_scalar(1.5);
    assert_near(out.val, 0.8, 1.0e-14, "dim_scalar.val");
    assert_near(out.d1val2, 1.0, 1.0e-14, "dim_scalar.d1y");
}

#[test]
fn order2_dim_real_self_positive_difference_negates_partials() {
    let var_x = AutoDiffReal2VarOrder2::var1(1.7);
    let out = AutoDiffReal2VarOrder2::dim_real_self(3.0, var_x);
    assert_near(out.val, 1.3, 1.0e-14, "dim_real_self.val");
    assert_near(out.d1val1, -1.0, 1.0e-14, "dim_real_self.d1x");
}

// --- Generated comparison, assignment, and integer overloads ---

#[test]
fn order1_1var_neq_overloads_detect_unequal_primals() {
    let (a, b) = order1_1var_pair();
    assert!(a.neq_self(&b));
    assert!(AutoDiffReal1VarOrder1::neq_real_dp_self(1.0, &a));
    assert!(a.neq_self_real_dp(1.0));
    assert!(AutoDiffReal1VarOrder1::neq_int_self(1, &a));
    assert!(a.neq_self_int(1));
}

#[test]
fn order1_1var_greater_overloads_compare_primals() {
    let (a, b) = order1_1var_pair();
    assert!(b.greater_self(&a));
    assert!(AutoDiffReal1VarOrder1::greater_real_dp_self(3.0, &a));
    assert!(a.greater_self_real_dp(2.0));
    assert!(AutoDiffReal1VarOrder1::greater_int_self(3, &a));
    assert!(a.greater_self_int(2));
}

#[test]
fn order1_1var_less_overloads_compare_primals() {
    let (a, b) = order1_1var_pair();
    assert!(a.less_self(&b));
    assert!(AutoDiffReal1VarOrder1::less_real_dp_self(2.0, &a));
    assert!(a.less_self_real_dp(3.0));
    assert!(AutoDiffReal1VarOrder1::less_int_self(2, &a));
    assert!(a.less_self_int(3));
}

#[test]
fn order1_1var_leq_overloads_compare_primals() {
    let (a, b) = order1_1var_pair();
    assert!(a.leq_self(&b));
    assert!(AutoDiffReal1VarOrder1::leq_real_dp_self(2.5, &a));
    assert!(a.leq_self_real_dp(2.5));
    assert!(AutoDiffReal1VarOrder1::leq_int_self(2, &a));
    assert!(a.leq_self_int(3));
}

#[test]
fn order1_1var_geq_overloads_compare_primals() {
    let (a, b) = order1_1var_pair();
    assert!(b.geq_self(&a));
    assert!(AutoDiffReal1VarOrder1::geq_real_dp_self(3.0, &a));
    assert!(a.geq_self_real_dp(2.5));
    assert!(AutoDiffReal1VarOrder1::geq_int_self(3, &a));
    assert!(a.geq_self_int(2));
}

#[test]
fn order1_1var_max_int_overloads_return_larger_primal() {
    let (a, _) = order1_1var_pair();
    assert_eq!(a.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal1VarOrder1::max_int_self(2, a).val, 2.5);
}

#[test]
fn order1_1var_min_int_overloads_return_smaller_primal() {
    let (a, _) = order1_1var_pair();
    assert_eq!(a.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal1VarOrder1::min_int_self(3, a).val, 2.5);
}

#[test]
fn order1_1var_assign_from_int_resets_to_scalar_dual() {
    let (mut a, _) = order1_1var_pair();
    a.assign_from_int(7);
    assert_eq!(a.val, 7.0);
    assert_eq!(a.d1, [0.0]);
}

#[test]
fn order1_2var_neq_overloads_detect_unequal_primals() {
    let (a, b) = order1_2var_pair();
    assert!(a.neq_self(&b));
    assert!(AutoDiffReal2VarOrder1::neq_real_dp_self(1.0, &a));
    assert!(a.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder1::neq_int_self(1, &a));
    assert!(a.neq_self_int(1));
}

#[test]
fn order1_2var_greater_overloads_compare_primals() {
    let (a, b) = order1_2var_pair();
    assert!(b.greater_self(&a));
    assert!(AutoDiffReal2VarOrder1::greater_real_dp_self(3.0, &a));
    assert!(a.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder1::greater_int_self(3, &a));
    assert!(a.greater_self_int(2));
}

#[test]
fn order1_2var_less_overloads_compare_primals() {
    let (a, b) = order1_2var_pair();
    assert!(a.less_self(&b));
    assert!(AutoDiffReal2VarOrder1::less_real_dp_self(2.0, &a));
    assert!(a.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder1::less_int_self(2, &a));
    assert!(a.less_self_int(3));
}

#[test]
fn order1_2var_leq_overloads_compare_primals() {
    let (a, b) = order1_2var_pair();
    assert!(a.leq_self(&b));
    assert!(AutoDiffReal2VarOrder1::leq_real_dp_self(2.5, &a));
    assert!(a.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder1::leq_int_self(2, &a));
    assert!(a.leq_self_int(3));
}

#[test]
fn order1_2var_geq_overloads_compare_primals() {
    let (a, b) = order1_2var_pair();
    assert!(b.geq_self(&a));
    assert!(AutoDiffReal2VarOrder1::geq_real_dp_self(3.0, &a));
    assert!(a.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder1::geq_int_self(3, &a));
    assert!(a.geq_self_int(2));
}

#[test]
fn order1_2var_max_int_overloads_return_larger_primal() {
    let (a, _) = order1_2var_pair();
    assert_eq!(a.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder1::max_int_self(2, a).val, 2.5);
}

#[test]
fn order1_2var_min_int_overloads_return_smaller_primal() {
    let (a, _) = order1_2var_pair();
    assert_eq!(a.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder1::min_int_self(3, a).val, 2.5);
}

#[test]
fn order1_2var_dim_int_overloads_return_clamped_difference() {
    let (a, _) = order1_2var_pair();
    assert_eq!(a.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder1::dim_int_self(4, a).val, 1.5);
}

#[test]
fn order1_2var_assign_from_real_dp_resets_to_scalar_dual() {
    let (mut a, _) = order1_2var_pair();
    a.assign_from_real_dp(9.0);
    assert_eq!(a.val, 9.0);
    assert_eq!(a.d1, [0.0, 0.0]);
}

#[test]
fn order2_neq_overloads_detect_unequal_primals() {
    let (a, b) = order2_pair();
    assert!(a.neq_self(&b));
    assert!(AutoDiffReal2VarOrder2::neq_real_dp_self(1.0, &a));
    assert!(a.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder2::neq_int_self(1, &a));
    assert!(a.neq_self_int(1));
}

#[test]
fn order2_greater_overloads_compare_primals() {
    let (a, b) = order2_pair();
    assert!(b.greater_self(&a));
    assert!(AutoDiffReal2VarOrder2::greater_real_dp_self(3.0, &a));
    assert!(a.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder2::greater_int_self(3, &a));
    assert!(a.greater_self_int(2));
}

#[test]
fn order2_less_overloads_compare_primals() {
    let (a, b) = order2_pair();
    assert!(a.less_self(&b));
    assert!(AutoDiffReal2VarOrder2::less_real_dp_self(2.0, &a));
    assert!(a.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder2::less_int_self(2, &a));
    assert!(a.less_self_int(3));
}

#[test]
fn order2_leq_overloads_compare_primals() {
    let (a, b) = order2_pair();
    assert!(a.leq_self(&b));
    assert!(AutoDiffReal2VarOrder2::leq_real_dp_self(2.5, &a));
    assert!(a.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::leq_int_self(2, &a));
    assert!(a.leq_self_int(3));
}

#[test]
fn order2_geq_overloads_compare_primals() {
    let (a, b) = order2_pair();
    assert!(b.geq_self(&a));
    assert!(AutoDiffReal2VarOrder2::geq_real_dp_self(3.0, &a));
    assert!(a.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::geq_int_self(3, &a));
    assert!(a.geq_self_int(2));
}

#[test]
fn order2_max_int_overloads_return_larger_primal() {
    let (a, _) = order2_pair();
    assert_eq!(a.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder2::max_int_self(2, a).val, 2.5);
}

#[test]
fn order2_min_int_overloads_return_smaller_primal() {
    let (a, _) = order2_pair();
    assert_eq!(a.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder2::min_int_self(3, a).val, 2.5);
}

#[test]
fn order2_dim_int_overloads_return_clamped_difference() {
    let (a, _) = order2_pair();
    assert_eq!(a.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder2::dim_int_self(4, a).val, 1.5);
}

#[test]
fn order2_assign_from_self_copies_all_components() {
    let (mut a, b) = order2_pair();
    a.assign_from_self(b);
    assert_eq!(a.val, 4.0);
    assert_eq!(a.d1val2, 1.0);
}

#[test]
fn order2_assign_from_real_dp_resets_to_scalar_hyperdual() {
    let (mut a, _) = order2_pair();
    a.assign_from_real_dp(5.0);
    assert_eq!(a.val, 5.0);
    assert_eq!(a.d1val1, 0.0);
}

#[test]
fn order2_assign_from_int_resets_to_scalar_hyperdual() {
    let (mut a, _) = order2_pair();
    a.assign_from_int(6);
    assert_eq!(a.val, 6.0);
    assert_eq!(a.d1val1, 0.0);
}

#[test]
fn order3_equal_overloads_detect_matching_primals() {
    let (a, b) = order3_pair();
    assert!(a.equal_self(&a));
    assert!(AutoDiffReal2VarOrder3::equal_real_dp_self(2.5, &a));
    assert!(a.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::equal_int_self(4, &b));
    assert!(b.equal_self_int(4));
}

#[test]
fn order3_neq_overloads_detect_unequal_primals() {
    let (a, b) = order3_pair();
    assert!(a.neq_self(&b));
    assert!(AutoDiffReal2VarOrder3::neq_real_dp_self(1.0, &a));
    assert!(a.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder3::neq_int_self(1, &a));
    assert!(a.neq_self_int(1));
}

#[test]
fn order3_greater_overloads_compare_primals() {
    let (a, b) = order3_pair();
    assert!(b.greater_self(&a));
    assert!(AutoDiffReal2VarOrder3::greater_real_dp_self(3.0, &a));
    assert!(a.greater_self_real_dp(2.0));
    assert!(AutoDiffReal2VarOrder3::greater_int_self(3, &a));
    assert!(a.greater_self_int(2));
}

#[test]
fn order3_less_overloads_compare_primals() {
    let (a, b) = order3_pair();
    assert!(a.less_self(&b));
    assert!(AutoDiffReal2VarOrder3::less_real_dp_self(2.0, &a));
    assert!(a.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder3::less_int_self(2, &a));
    assert!(a.less_self_int(3));
}

#[test]
fn order3_leq_overloads_compare_primals() {
    let (a, b) = order3_pair();
    assert!(a.leq_self(&b));
    assert!(AutoDiffReal2VarOrder3::leq_real_dp_self(2.5, &a));
    assert!(a.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::leq_int_self(2, &a));
    assert!(a.leq_self_int(3));
}

#[test]
fn order3_geq_overloads_compare_primals() {
    let (a, b) = order3_pair();
    assert!(b.geq_self(&a));
    assert!(AutoDiffReal2VarOrder3::geq_real_dp_self(3.0, &a));
    assert!(a.geq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::geq_int_self(3, &a));
    assert!(a.geq_self_int(2));
}

#[test]
fn order3_add_int_overloads_shift_primal_value() {
    let (a, _) = order3_pair();
    assert_eq!(a.add_self_int(2).val, 4.5);
    assert_eq!(AutoDiffReal2VarOrder3::add_int_self(2, a).val, 4.5);
}

#[test]
fn order3_sub_int_overloads_subtract_primal_value() {
    let (a, _) = order3_pair();
    assert_eq!(a.sub_self_int(1).val, 1.5);
    assert_eq!(AutoDiffReal2VarOrder3::sub_int_self(5, a).val, 2.5);
}

#[test]
fn order3_mul_int_overloads_scale_primal_value() {
    let (a, _) = order3_pair();
    assert_eq!(a.mul_self_int(2).val, 5.0);
    assert_eq!(AutoDiffReal2VarOrder3::mul_int_self(2, a).val, 5.0);
}

#[test]
fn order3_div_int_overloads_divide_primal_value() {
    let (a, _) = order3_pair();
    assert_eq!(a.div_self_int(2).val, 1.25);
    assert_near(
        AutoDiffReal2VarOrder3::div_int_self(5, a).val,
        2.0,
        1.0e-14,
        "div_int_self",
    );
}

#[test]
fn order3_pow_int_overloads_match_power_values() {
    let (a, _) = order3_pair();
    assert_near(a.pow_self_int(2).val, 6.25, 1.0e-13, "pow_self_int");
    assert_near(
        AutoDiffReal2VarOrder3::pow_int_self(2, a).val,
        pow(2.0, 2.5),
        1.0e-13,
        "pow_int_self",
    );
}

#[test]
fn order3_max_int_overloads_return_larger_primal() {
    let (a, _) = order3_pair();
    assert_eq!(a.max_self_int(3).val, 3.0);
    assert_eq!(AutoDiffReal2VarOrder3::max_int_self(2, a).val, 2.5);
}

#[test]
fn order3_min_int_overloads_return_smaller_primal() {
    let (a, _) = order3_pair();
    assert_eq!(a.min_self_int(2).val, 2.0);
    assert_eq!(AutoDiffReal2VarOrder3::min_int_self(3, a).val, 2.5);
}

#[test]
fn order3_dim_int_overloads_return_clamped_difference() {
    let (a, _) = order3_pair();
    assert_eq!(a.dim_self_int(2).val, 0.5);
    assert_eq!(AutoDiffReal2VarOrder3::dim_int_self(4, a).val, 1.5);
}

#[test]
fn order3_assign_from_self_copies_all_components() {
    let (mut a, b) = order3_pair();
    a.assign_from_self(b);
    assert_eq!(a.val, 4.0);
    assert_eq!(a.d1val2, 1.0);
}

#[test]
fn order3_assign_from_real_dp_resets_to_scalar_hyperdual() {
    let (mut a, _) = order3_pair();
    a.assign_from_real_dp(5.0);
    assert_eq!(a.val, 5.0);
    assert_eq!(a.d1val1, 0.0);
}

#[test]
fn order3_assign_from_int_resets_to_scalar_hyperdual() {
    let (mut a, _) = order3_pair();
    a.assign_from_int(6);
    assert_eq!(a.val, 6.0);
    assert_eq!(a.d1val1, 0.0);
}
