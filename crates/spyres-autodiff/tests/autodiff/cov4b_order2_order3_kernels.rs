// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical derivative, operator, domain-branch, and overload coverage tests
//! for `spyres-autodiff` (`order2`, `order2_gen`, `order2_ops`, `order3_gen`,
//! `overloads_gen`, `kernels`, `kernels3`, `support`) (Refs #345).

#![allow(
    clippy::float_cmp,
    clippy::needless_pass_by_value,
    clippy::similar_names
)]

use spyres_autodiff::kernels::{
    unary_abs, unary_acosh, unary_asin, unary_asinh, unary_asinpi, unary_atan,
    unary_atanh, unary_atanpi, unary_cos, unary_exp10, unary_expm1,
    unary_log10, unary_log1p, unary_log2, unary_pow_scalar, unary_powm1,
    unary_pown, unary_sin, unary_sinh, unary_sinpi, unary_sqrt,
};
use spyres_autodiff::kernels3::{
    unary3_abs, unary3_acos, unary3_acospi, unary3_asin, unary3_atanh,
    unary3_atanpi, unary3_cos, unary3_cospi, unary3_exp, unary3_expm1,
    unary3_log, unary3_log2, unary3_pow_scalar, unary3_powm1, unary3_safe_log,
    unary3_safe_sqrt, unary3_sin, unary3_sinh, unary3_sinpi, unary3_tan,
    unary3_tanh, unary3_tanpi,
};
use spyres_autodiff::{
    int_real_pow, log_int, max_int_real, max_real_int, min_int_real,
    min_real_int, AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3,
};
use spyres_const::{LN10, LN2, PI};
use spyres_math::{
    acos, acosh, asin, asinh, atan, atanh, cos, cosh, exp, expm1, log, log10,
    log1p, log2, pow, sin, sinh, tan, tanh, SAFE_LOG_FLOOR,
};

fn assert_rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = 1.0_f64.max(expected.abs());
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= tol,
        "{label}: actual={actual:.16e}, expected={expected:.16e}, rel={err:.3e} > tol={tol:.3e}"
    );
}

fn assert_unary_order2(
    label: &str,
    kernel: fn(f64) -> (f64, f64, f64),
    x: f64,
    want: (f64, f64, f64),
    tol: f64,
) {
    let (val, d1, d2) = kernel(x);
    assert_rel(val, want.0, tol, &format!("{label}.v"));
    assert_rel(d1, want.1, tol, &format!("{label}.d1"));
    assert_rel(d2, want.2, tol, &format!("{label}.d2"));
}

fn assert_unary_order3(
    label: &str,
    kernel: fn(f64) -> (f64, f64, f64, f64),
    x: f64,
    want: (f64, f64, f64, f64),
    tol: f64,
) {
    let (val, d1, d2, d3) = kernel(x);
    assert_rel(val, want.0, tol, &format!("{label}.v"));
    assert_rel(d1, want.1, tol, &format!("{label}.d1"));
    assert_rel(d2, want.2, tol, &format!("{label}.d2"));
    assert_rel(d3, want.3, tol, &format!("{label}.d3"));
}

fn assert_unary_order2_pown(exponent: u32) {
    let nf = f64::from(exponent);
    let (val, d1, d2) = unary_pown(1.3, exponent);
    assert_rel(val, pow(1.3, nf), 1e-14, &format!("pown({exponent}).v"));
    assert_rel(
        d1,
        nf * pow(1.3, nf - 1.0),
        1e-14,
        &format!("pown({exponent}).d1"),
    );
    assert_rel(
        d2,
        nf * (nf - 1.0) * pow(1.3, nf - 2.0),
        1e-14,
        &format!("pown({exponent}).d2"),
    );
}

fn assert_jet2_close(
    got: AutoDiffReal2VarOrder2,
    want: AutoDiffReal2VarOrder2,
    tol: f64,
    label: &str,
) {
    assert_rel(got.val, want.val, tol, &format!("{label}.val"));
    assert_rel(got.d1val1, want.d1val1, tol, &format!("{label}.d1val1"));
    assert_rel(got.d1val2, want.d1val2, tol, &format!("{label}.d1val2"));
    assert_rel(got.d2val1, want.d2val1, tol, &format!("{label}.d2val1"));
    assert_rel(
        got.d1val1_d1val2,
        want.d1val1_d1val2,
        tol,
        &format!("{label}.d1val1_d1val2"),
    );
    assert_rel(got.d2val2, want.d2val2, tol, &format!("{label}.d2val2"));
}

fn assert_jet3_close(
    got: AutoDiffReal2VarOrder3,
    want: AutoDiffReal2VarOrder3,
    tol: f64,
    label: &str,
) {
    assert_rel(got.val, want.val, tol, &format!("{label}.val"));
    assert_rel(got.d1val1, want.d1val1, tol, &format!("{label}.d1val1"));
    assert_rel(got.d1val2, want.d1val2, tol, &format!("{label}.d1val2"));
    assert_rel(got.d2val1, want.d2val1, tol, &format!("{label}.d2val1"));
    assert_rel(
        got.d1val1_d1val2,
        want.d1val1_d1val2,
        tol,
        &format!("{label}.d1val1_d1val2"),
    );
    assert_rel(got.d2val2, want.d2val2, tol, &format!("{label}.d2val2"));
    assert_rel(got.d3val1, want.d3val1, tol, &format!("{label}.d3val1"));
    assert_rel(
        got.d2val1_d1val2,
        want.d2val1_d1val2,
        tol,
        &format!("{label}.d2val1_d1val2"),
    );
    assert_rel(
        got.d1val1_d2val2,
        want.d1val1_d2val2,
        tol,
        &format!("{label}.d1val1_d2val2"),
    );
    assert_rel(got.d3val2, want.d3val2, tol, &format!("{label}.d3val2"));
}

/// Independent textbook 2nd-order chain rule:
/// given $u(x,y)$ and scalar $(f(u), f'(u), f''(u))$, returns $f(u(x,y))$.
fn chain_rule_order2(
    u: AutoDiffReal2VarOrder2,
    f0: f64,
    f1: f64,
    f2: f64,
) -> AutoDiffReal2VarOrder2 {
    AutoDiffReal2VarOrder2::new(
        f0,
        f1 * u.d1val1,
        f1 * u.d1val2,
        f2 * u.d1val1 * u.d1val1 + f1 * u.d2val1,
        f2 * u.d1val1 * u.d1val2 + f1 * u.d1val1_d1val2,
        f2 * u.d1val2 * u.d1val2 + f1 * u.d2val2,
    )
}

/// Independent textbook Faà di Bruno 3rd-order chain rule:
/// given $u(x,y)$ and scalar $(f(u), f'(u), f''(u), f'''(u))$, returns $f(u(x,y))$.
fn chain_rule_order3(
    u: AutoDiffReal2VarOrder3,
    f0: f64,
    f1: f64,
    f2: f64,
    f3: f64,
) -> AutoDiffReal2VarOrder3 {
    let ux = u.d1val1;
    let uy = u.d1val2;
    let uxx = u.d2val1;
    let uxy = u.d1val1_d1val2;
    let uyy = u.d2val2;
    AutoDiffReal2VarOrder3::new(
        f0,
        f1 * ux,
        f1 * uy,
        f2 * ux * ux + f1 * uxx,
        f2 * ux * uy + f1 * uxy,
        f2 * uy * uy + f1 * uyy,
        f3 * ux * ux * ux + 3.0 * f2 * ux * uxx + f1 * u.d3val1,
        f3 * ux * ux * uy
            + f2 * (2.0 * ux * uxy + uxx * uy)
            + f1 * u.d2val1_d1val2,
        f3 * ux * uy * uy
            + f2 * (2.0 * uy * uxy + ux * uyy)
            + f1 * u.d1val1_d2val2,
        f3 * uy * uy * uy + 3.0 * f2 * uy * uyy + f1 * u.d3val2,
    )
}

fn nontrivial_seed2(val: f64) -> AutoDiffReal2VarOrder2 {
    AutoDiffReal2VarOrder2::new(val, 0.37, -0.53, 0.21, -0.14, 0.29)
}

fn nontrivial_seed3(val: f64) -> AutoDiffReal2VarOrder3 {
    AutoDiffReal2VarOrder3::new(
        val, 0.37, -0.53, 0.21, -0.14, 0.29, 0.11, -0.07, 0.09, -0.13,
    )
}

fn order2_distinct_pair() -> (AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder2) {
    (
        nontrivial_seed2(1.3),
        AutoDiffReal2VarOrder2::new(-0.9, 0.41, 0.17, -0.09, 0.23, -0.31),
    )
}

fn order2_ordered_pair() -> (AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder2) {
    (nontrivial_seed2(2.5), nontrivial_seed2(4.0))
}

fn order3_ordered_pair() -> (AutoDiffReal2VarOrder3, AutoDiffReal2VarOrder3) {
    (nontrivial_seed3(2.5), nontrivial_seed3(4.0))
}

// --- Support int/real helpers ---

#[test]
fn support_int_real_pow_positive_base_matches_pow() {
    assert_rel(
        int_real_pow(3, 2.5),
        pow(3.0, 2.5),
        1e-15,
        "int_real_pow_pos",
    );
}

#[test]
fn support_int_real_pow_negative_base_integer_exponent_matches_exact_power() {
    assert_rel(int_real_pow(-2, 3.0), -8.0, 1e-15, "int_real_pow_neg");
}

#[test]
fn support_log_int_positive_matches_natural_log() {
    assert_rel(log_int(8), log(8.0), 1e-15, "log_int");
}

#[test]
fn support_max_real_int_real_greater_returns_real() {
    assert_eq!(max_real_int(4.25, 3).to_bits(), 4.25_f64.to_bits());
}

#[test]
fn support_max_real_int_int_greater_returns_int() {
    assert_eq!(max_real_int(2.25, 5).to_bits(), 5.0_f64.to_bits());
}

#[test]
fn support_max_real_int_nan_lhs_returns_int() {
    assert_eq!(max_real_int(f64::NAN, 3).to_bits(), 3.0_f64.to_bits());
}

#[test]
fn support_max_int_real_int_greater_returns_int() {
    assert_eq!(max_int_real(5, 2.5).to_bits(), 5.0_f64.to_bits());
}

#[test]
fn support_max_int_real_real_greater_returns_real() {
    assert_eq!(max_int_real(2, 4.5).to_bits(), 4.5_f64.to_bits());
}

#[test]
fn support_max_int_real_nan_rhs_propagates_nan() {
    assert_eq!(max_int_real(3, f64::NAN).to_bits(), f64::NAN.to_bits());
}

#[test]
fn support_min_int_real_int_smaller_returns_int() {
    assert_eq!(min_int_real(2, 4.5).to_bits(), 2.0_f64.to_bits());
}

#[test]
fn support_min_int_real_real_smaller_returns_real() {
    assert_eq!(min_int_real(6, 4.5).to_bits(), 4.5_f64.to_bits());
}

#[test]
fn support_min_int_real_nan_rhs_propagates_nan() {
    assert_eq!(min_int_real(3, f64::NAN).to_bits(), f64::NAN.to_bits());
}

#[test]
fn support_min_real_int_real_smaller_returns_real() {
    assert_eq!(min_real_int(1.25, 3).to_bits(), 1.25_f64.to_bits());
}

#[test]
fn support_min_real_int_int_smaller_returns_int() {
    assert_eq!(min_real_int(4.25, 3).to_bits(), 3.0_f64.to_bits());
}

#[test]
fn support_min_real_int_nan_lhs_returns_int() {
    assert_eq!(min_real_int(f64::NAN, 3).to_bits(), 3.0_f64.to_bits());
}

// --- Second-order scalar unary kernels ---

#[test]
fn scalar_unary_order2_abs_negative_returns_negated_value_and_minus_one_slope()
{
    assert_eq!(unary_abs(-3.5), (3.5, -1.0, 0.0));
}

#[test]
fn scalar_unary_order2_abs_zero_returns_zero_value_and_zero_slope() {
    assert_eq!(unary_abs(0.0), (0.0, 0.0, 0.0));
}

#[test]
fn scalar_unary_order2_abs_positive_returns_value_and_plus_one_slope() {
    assert_eq!(unary_abs(4.25), (4.25, 1.0, 0.0));
}

#[test]
fn scalar_unary_order2_sqrt_positive_matches_closed_form() {
    let x = 2.25_f64;
    let s = x.sqrt();
    assert_unary_order2(
        "sqrt",
        unary_sqrt,
        x,
        (1.5, 0.5 / s, -0.25 / (x * s)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_expm1_matches_closed_form() {
    let e_v = exp(0.7);
    assert_unary_order2(
        "expm1",
        unary_expm1,
        0.7,
        (expm1(0.7), e_v, e_v),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_exp10_matches_closed_form() {
    let e10 = pow(10.0, 0.4);
    assert_unary_order2(
        "exp10",
        unary_exp10,
        0.4,
        (e10, e10 * LN10, e10 * LN10 * LN10),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_powm1_nonzero_matches_closed_form() {
    let x_inv = 1.6_f64;
    assert_unary_order2(
        "powm1",
        unary_powm1,
        x_inv,
        (
            1.0 / x_inv,
            -1.0 / (x_inv * x_inv),
            2.0 / (x_inv * x_inv * x_inv),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_log1p_matches_closed_form() {
    assert_unary_order2(
        "log1p",
        unary_log1p,
        0.6,
        (log1p(0.6), 1.0 / 1.6, -1.0 / (1.6 * 1.6)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_log10_matches_closed_form() {
    assert_unary_order2(
        "log10",
        unary_log10,
        2.5,
        (log10(2.5), 1.0 / (2.5 * LN10), -1.0 / (6.25 * LN10)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_log2_matches_closed_form() {
    assert_unary_order2(
        "log2",
        unary_log2,
        3.2,
        (log2(3.2), 1.0 / (3.2 * LN2), -1.0 / (3.2 * 3.2 * LN2)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_sin_matches_closed_form() {
    let th = 0.8_f64;
    assert_unary_order2(
        "sin",
        unary_sin,
        th,
        (sin(th), cos(th), -sin(th)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_cos_matches_closed_form() {
    let th = 0.8_f64;
    assert_unary_order2(
        "cos",
        unary_cos,
        th,
        (cos(th), -sin(th), -cos(th)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_sinpi_matches_closed_form() {
    let u = 0.25_f64;
    assert_unary_order2(
        "sinpi",
        unary_sinpi,
        u,
        (sin(PI * u), PI * cos(PI * u), -PI * PI * sin(PI * u)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_sinh_matches_closed_form() {
    assert_unary_order2(
        "sinh",
        unary_sinh,
        0.9,
        (sinh(0.9), cosh(0.9), sinh(0.9)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_asin_interior_matches_closed_form() {
    let a = 0.45_f64;
    let sq = (1.0 - a * a).sqrt();
    assert_unary_order2(
        "asin",
        unary_asin,
        a,
        (asin(a), 1.0 / sq, a / ((1.0 - a * a) * sq)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_asinpi_interior_matches_closed_form() {
    let a = 0.45_f64;
    let sq = (1.0 - a * a).sqrt();
    assert_unary_order2(
        "asinpi",
        unary_asinpi,
        a,
        (asin(a) / PI, 1.0 / (PI * sq), a / (PI * (1.0 - a * a) * sq)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_atan_matches_closed_form() {
    let op = 1.0 + 0.75 * 0.75;
    assert_unary_order2(
        "atan",
        unary_atan,
        0.75,
        (atan(0.75), 1.0 / op, -1.5 / (op * op)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_atanpi_matches_closed_form() {
    let op = 1.0 + 0.75 * 0.75;
    assert_unary_order2(
        "atanpi",
        unary_atanpi,
        0.75,
        (atan(0.75) / PI, 1.0 / (PI * op), -1.5 / (PI * op * op)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_asinh_matches_closed_form() {
    let sq_ash = (1.0_f64 + 0.8 * 0.8).sqrt();
    assert_unary_order2(
        "asinh",
        unary_asinh,
        0.8,
        (
            asinh(0.8),
            1.0 / sq_ash,
            -0.8 / ((1.0 + 0.8 * 0.8) * sq_ash),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_acosh_domain_matches_closed_form() {
    let y_ac = 1.75_f64;
    let sq_ach = (y_ac * y_ac - 1.0).sqrt();
    assert_unary_order2(
        "acosh",
        unary_acosh,
        y_ac,
        (
            acosh(y_ac),
            1.0 / sq_ach,
            -y_ac / ((y_ac * y_ac - 1.0) * sq_ach),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_atanh_interior_matches_closed_form() {
    let z_ath = 0.55_f64;
    let omz2 = 1.0 - z_ath * z_ath;
    assert_unary_order2(
        "atanh",
        unary_atanh,
        z_ath,
        (atanh(z_ath), 1.0 / omz2, 2.0 * z_ath / (omz2 * omz2)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order2_pown_order2_matches_power_rule() {
    assert_unary_order2_pown(2);
}

#[test]
fn scalar_unary_order2_pown_order3_matches_power_rule() {
    assert_unary_order2_pown(3);
}

#[test]
fn scalar_unary_order2_pown_order4_matches_power_rule() {
    assert_unary_order2_pown(4);
}

#[test]
fn scalar_unary_order2_pown_order5_matches_power_rule() {
    assert_unary_order2_pown(5);
}

#[test]
fn scalar_unary_order2_pown_order6_matches_power_rule() {
    assert_unary_order2_pown(6);
}

#[test]
fn scalar_unary_order2_pown_order7_matches_power_rule() {
    assert_unary_order2_pown(7);
}

#[test]
fn scalar_unary_order2_pown_order8_matches_power_rule() {
    assert_unary_order2_pown(8);
}

#[test]
fn scalar_unary_order2_pown_order10_fallback_matches_power_rule() {
    assert_unary_order2_pown(10);
}

#[test]
fn scalar_unary_order2_pow_scalar_matches_closed_form() {
    let (ps_v, ps_d1, ps_d2) = unary_pow_scalar(1.7, 2.75);
    assert_rel(ps_v, pow(1.7, 2.75), 1e-15, "pow_scalar.v");
    assert_rel(ps_d1, 2.75 * pow(1.7, 1.75), 1e-15, "pow_scalar.d1");
    assert_rel(ps_d2, 2.75 * 1.75 * pow(1.7, 0.75), 1e-15, "pow_scalar.d2");
}

// --- Third-order scalar unary kernels ---

#[test]
fn scalar_unary_order3_abs_negative_returns_negated_value_and_minus_one_slope()
{
    assert_eq!(unary3_abs(-2.5), (2.5, -1.0, 0.0, 0.0));
}

#[test]
fn scalar_unary_order3_abs_positive_returns_value_and_plus_one_slope() {
    assert_eq!(unary3_abs(2.5), (2.5, 1.0, 0.0, 0.0));
}

#[test]
fn scalar_unary_order3_safe_sqrt_negative_returns_zeros() {
    assert_eq!(unary3_safe_sqrt(-1.0), (0.0, 0.0, 0.0, 0.0));
}

#[test]
fn scalar_unary_order3_safe_sqrt_nan_propagates_nan() {
    assert!(unary3_safe_sqrt(f64::NAN).0.is_nan());
}

#[test]
fn scalar_unary_order3_safe_sqrt_positive_matches_closed_form() {
    assert_unary_order3(
        "safe_sqrt3",
        unary3_safe_sqrt,
        4.0,
        (2.0, 0.25, -1.0 / 32.0, 3.0 / 256.0),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_exp_matches_closed_form() {
    let e0 = exp(0.6);
    assert_unary_order3("exp3", unary3_exp, 0.6, (e0, e0, e0, e0), 1e-15);
}

#[test]
fn scalar_unary_order3_expm1_matches_closed_form() {
    let e0 = exp(0.6);
    assert_unary_order3(
        "expm1_3",
        unary3_expm1,
        0.6,
        (expm1(0.6), e0, e0, e0),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_powm1_nonzero_matches_closed_form() {
    assert_unary_order3(
        "powm1_3",
        unary3_powm1,
        2.0,
        (0.5, -0.25, 0.25, -0.375),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_log_positive_matches_closed_form() {
    assert_unary_order3(
        "log3",
        unary3_log,
        2.5,
        (log(2.5), 0.4, -0.16, 0.128),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_safe_log_below_floor_clamps_with_zero_derivatives() {
    let (slc, sld1, sld2, sld3) = unary3_safe_log(0.5 * SAFE_LOG_FLOOR);
    assert_rel(slc, log(SAFE_LOG_FLOOR), 1e-15, "safe_log3_clamped.v");
    assert_eq!((sld1, sld2, sld3), (0.0, 0.0, 0.0));
}

#[test]
fn scalar_unary_order3_safe_log_active_matches_closed_form() {
    assert_unary_order3(
        "safe_log3_active",
        unary3_safe_log,
        2.5,
        (log(2.5), 0.4, -0.16, 0.128),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_log2_positive_matches_closed_form() {
    assert_unary_order3(
        "log2_3",
        unary3_log2,
        4.0,
        (
            2.0,
            1.0 / (4.0 * LN2),
            -1.0 / (16.0 * LN2),
            2.0 / (64.0 * LN2),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_sin_matches_closed_form() {
    let th = 0.7_f64;
    assert_unary_order3(
        "sin3",
        unary3_sin,
        th,
        (sin(th), cos(th), -sin(th), -cos(th)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_cos_matches_closed_form() {
    let th = 0.7_f64;
    assert_unary_order3(
        "cos3",
        unary3_cos,
        th,
        (cos(th), -sin(th), -cos(th), sin(th)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_tan_matches_closed_form() {
    let th = 0.7_f64;
    let t = tan(th);
    let sec2 = 1.0 + t * t;
    assert_unary_order3(
        "tan3",
        unary3_tan,
        th,
        (t, sec2, 2.0 * t * sec2, 2.0 * sec2 * (3.0 * t * t + 1.0)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_sinpi_matches_closed_form() {
    let u = 0.2_f64;
    assert_unary_order3(
        "sinpi3",
        unary3_sinpi,
        u,
        (
            sin(PI * u),
            PI * cos(PI * u),
            -PI * PI * sin(PI * u),
            -PI * PI * PI * cos(PI * u),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_cospi_matches_closed_form() {
    let u = 0.2_f64;
    assert_unary_order3(
        "cospi3",
        unary3_cospi,
        u,
        (
            cos(PI * u),
            -PI * sin(PI * u),
            -PI * PI * cos(PI * u),
            PI * PI * PI * sin(PI * u),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_tanpi_matches_closed_form() {
    let u = 0.2_f64;
    let tp = tan(PI * u);
    let sp2 = 1.0 + tp * tp;
    assert_unary_order3(
        "tanpi3",
        unary3_tanpi,
        u,
        (
            tp,
            PI * sp2,
            2.0 * PI * PI * tp * sp2,
            2.0 * PI * PI * PI * sp2 * (3.0 * tp * tp + 1.0),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_sinh_matches_closed_form() {
    assert_unary_order3(
        "sinh3",
        unary3_sinh,
        0.8,
        (sinh(0.8), cosh(0.8), sinh(0.8), cosh(0.8)),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_tanh_matches_closed_form() {
    let thp = tanh(0.6);
    let sech2 = 1.0 - thp * thp;
    assert_unary_order3(
        "tanh3",
        unary3_tanh,
        0.6,
        (
            thp,
            sech2,
            -2.0 * thp * sech2,
            -2.0 * sech2 * (1.0 - 3.0 * thp * thp),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_asin_interior_matches_closed_form() {
    let a = 0.4_f64;
    let om = 1.0 - a * a;
    let sq = om.sqrt();
    assert_unary_order3(
        "asin3",
        unary3_asin,
        a,
        (
            asin(a),
            1.0 / sq,
            a / (om * sq),
            (1.0 + 2.0 * a * a) / (om * om * sq),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_acos_interior_matches_closed_form() {
    let a = 0.4_f64;
    let om = 1.0 - a * a;
    let sq = om.sqrt();
    assert_unary_order3(
        "acos3",
        unary3_acos,
        a,
        (
            acos(a),
            -1.0 / sq,
            -a / (om * sq),
            -(1.0 + 2.0 * a * a) / (om * om * sq),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_acospi_interior_matches_closed_form() {
    let a = 0.4_f64;
    let om = 1.0 - a * a;
    let sq = om.sqrt();
    assert_unary_order3(
        "acospi3",
        unary3_acospi,
        a,
        (
            acos(a) / PI,
            -1.0 / (PI * sq),
            -a / (PI * om * sq),
            -(1.0 + 2.0 * a * a) / (PI * om * om * sq),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_atanpi_matches_closed_form() {
    let x_at = 0.7_f64;
    let op = 1.0 + x_at * x_at;
    assert_unary_order3(
        "atanpi3",
        unary3_atanpi,
        x_at,
        (
            atan(x_at) / PI,
            1.0 / (op * PI),
            -2.0 * x_at / (op * op * PI),
            (6.0 * x_at * x_at - 2.0) / (op * op * op * PI),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_atanh_interior_matches_closed_form() {
    let x_th = 0.45_f64;
    let omt = 1.0 - x_th * x_th;
    assert_unary_order3(
        "atanh3",
        unary3_atanh,
        x_th,
        (
            atanh(x_th),
            1.0 / omt,
            2.0 * x_th / (omt * omt),
            (6.0 * x_th * x_th + 2.0) / (omt * omt * omt),
        ),
        1e-15,
    );
}

#[test]
fn scalar_unary_order3_pow_scalar_matches_closed_form() {
    let (psv, psd1, psd2, psd3) = unary3_pow_scalar(1.6, 2.5);
    assert_rel(psv, pow(1.6, 2.5), 1e-15, "pow_scalar3.v");
    assert_rel(psd1, 2.5 * pow(1.6, 1.5), 1e-15, "pow_scalar3.d1");
    assert_rel(psd2, 2.5 * 1.5 * pow(1.6, 0.5), 1e-15, "pow_scalar3.d2");
    assert_rel(
        psd3,
        2.5 * 1.5 * 0.5 * pow(1.6, -0.5),
        1e-15,
        "pow_scalar3.d3",
    );
}

// --- Second-order unary methods and operator builders ---

#[test]
fn order2_safe_sqrt_positive_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let sq = u_pos.val.sqrt();
    assert_jet2_close(
        u_pos.safe_sqrt(),
        chain_rule_order2(u_pos, sq, 0.5 / sq, -0.25 / (u_pos.val * sq)),
        1e-13,
        "order2.safe_sqrt",
    );
}

#[test]
fn order2_exp_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let ev = exp(u_pos.val);
    assert_jet2_close(
        u_pos.exp(),
        chain_rule_order2(u_pos, ev, ev, ev),
        1e-13,
        "order2.exp",
    );
}

#[test]
fn order2_exp10_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let e10 = pow(10.0, u_pos.val);
    assert_jet2_close(
        u_pos.exp10(),
        chain_rule_order2(u_pos, e10, e10 * LN10, e10 * LN10 * LN10),
        1e-13,
        "order2.exp10",
    );
}

#[test]
fn order2_powm1_nonzero_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let inv = 1.0 / u_pos.val;
    assert_jet2_close(
        u_pos.powm1(),
        chain_rule_order2(u_pos, inv, -inv * inv, 2.0 * inv * inv * inv),
        1e-13,
        "order2.powm1",
    );
}

#[test]
fn order2_log_positive_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let inv = 1.0 / u_pos.val;
    assert_jet2_close(
        u_pos.log(),
        chain_rule_order2(u_pos, log(u_pos.val), inv, -inv * inv),
        1e-13,
        "order2.log",
    );
}

#[test]
fn order2_safe_log_active_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let inv = 1.0 / u_pos.val;
    assert_jet2_close(
        u_pos.safe_log(),
        chain_rule_order2(u_pos, log(u_pos.val), inv, -inv * inv),
        1e-13,
        "order2.safe_log",
    );
}

#[test]
fn order2_safe_log10_active_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let inv = 1.0 / u_pos.val;
    let iln10 = 1.0 / LN10;
    assert_jet2_close(
        u_pos.safe_log10(),
        chain_rule_order2(
            u_pos,
            log10(u_pos.val),
            iln10 * inv,
            -iln10 * inv * inv,
        ),
        1e-13,
        "order2.safe_log10",
    );
}

#[test]
fn order2_sinh_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    assert_jet2_close(
        u_pos.sinh(),
        chain_rule_order2(
            u_pos,
            sinh(u_pos.val),
            cosh(u_pos.val),
            sinh(u_pos.val),
        ),
        1e-13,
        "order2.sinh",
    );
}

#[test]
fn order2_cosh_matches_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    assert_jet2_close(
        u_pos.cosh(),
        chain_rule_order2(
            u_pos,
            cosh(u_pos.val),
            sinh(u_pos.val),
            cosh(u_pos.val),
        ),
        1e-13,
        "order2.cosh",
    );
}

#[test]
fn order2_sinpi_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let sp = sin(PI * u_unit.val);
    let cp = cos(PI * u_unit.val);
    assert_jet2_close(
        u_unit.sinpi(),
        chain_rule_order2(u_unit, sp, PI * cp, -PI * PI * sp),
        1e-13,
        "order2.sinpi",
    );
}

#[test]
fn order2_cospi_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let sp = sin(PI * u_unit.val);
    let cp = cos(PI * u_unit.val);
    assert_jet2_close(
        u_unit.cospi(),
        chain_rule_order2(u_unit, cp, -PI * sp, -PI * PI * cp),
        1e-13,
        "order2.cospi",
    );
}

#[test]
fn order2_tanpi_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let tp = tan(PI * u_unit.val);
    let sp2 = 1.0 + tp * tp;
    assert_jet2_close(
        u_unit.tanpi(),
        chain_rule_order2(u_unit, tp, PI * sp2, 2.0 * PI * PI * tp * sp2),
        1e-13,
        "order2.tanpi",
    );
}

#[test]
fn order2_asin_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let (as0, as1, as2) = unary_asin(u_unit.val);
    assert_jet2_close(
        u_unit.asin(),
        chain_rule_order2(u_unit, as0, as1, as2),
        1e-13,
        "order2.asin",
    );
}

#[test]
fn order2_atan_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let (at0, at1, at2) = unary_atan(u_unit.val);
    assert_jet2_close(
        u_unit.atan(),
        chain_rule_order2(u_unit, at0, at1, at2),
        1e-13,
        "order2.atan",
    );
}

#[test]
fn order2_atanpi_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let (atp0, atp1, atp2) = unary_atanpi(u_unit.val);
    assert_jet2_close(
        u_unit.atanpi(),
        chain_rule_order2(u_unit, atp0, atp1, atp2),
        1e-13,
        "order2.atanpi",
    );
}

#[test]
fn order2_atanh_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let (ath0, ath1, ath2) = unary_atanh(u_unit.val);
    assert_jet2_close(
        u_unit.atanh(),
        chain_rule_order2(u_unit, ath0, ath1, ath2),
        1e-13,
        "order2.atanh",
    );
}

#[test]
fn order2_acospi_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let (_, as1, as2) = unary_asin(u_unit.val);
    assert_jet2_close(
        u_unit.acospi(),
        chain_rule_order2(u_unit, acos(u_unit.val) / PI, -as1 / PI, -as2 / PI),
        1e-13,
        "order2.acospi",
    );
}

#[test]
fn order2_apply_unary_expm1_matches_expm1_method() {
    let x1 = AutoDiffReal2VarOrder2::var1(1.2);
    let x2 = AutoDiffReal2VarOrder2::var2(0.8);
    let via_apply = (x1 + x2).apply_unary(unary_expm1);
    assert_jet2_close(
        via_apply,
        (x1 + x2).expm1(),
        1e-14,
        "order2.apply_unary",
    );
}

#[test]
fn order2_make_binary_operator_matches_quadratic_expression() {
    let a = AutoDiffReal2VarOrder2::var1(1.5) * 0.7
        + AutoDiffReal2VarOrder2::var2(0.6);
    let b =
        AutoDiffReal2VarOrder2::var1(0.4) + AutoDiffReal2VarOrder2::var2(1.1);
    let via_bin = a.make_binary_operator(
        b,
        a.val * b.val + a.val * a.val,
        b.val + 2.0 * a.val,
        a.val,
        2.0,
        1.0,
        0.0,
    );
    assert_jet2_close(via_bin, a * b + a.pow2(), 1e-14, "order2.make_binop");
}

// --- Second-order arithmetic, powers, and minmax ---

#[test]
fn order2_neg_negates_value_and_partials() {
    let (x, _) = order2_distinct_pair();
    let neg_x = -x;
    assert_eq!(neg_x.val, -x.val);
    assert_eq!(neg_x.d1val1, -x.d1val1);
    assert_eq!(neg_x.d2val2, -x.d2val2);
}

#[test]
fn order2_add_sums_value_and_mixed_partial() {
    let (x, y) = order2_distinct_pair();
    let sum = x + y;
    assert_rel(sum.val, x.val + y.val, 1e-15, "add.val");
    assert_rel(
        sum.d1val1_d1val2,
        x.d1val1_d1val2 + y.d1val1_d1val2,
        1e-15,
        "add.d12",
    );
}

#[test]
fn order2_sub_subtracts_value_and_second_partial() {
    let (x, y) = order2_distinct_pair();
    let diff = x - y;
    assert_rel(diff.val, x.val - y.val, 1e-15, "sub.val");
    assert_rel(diff.d2val1, x.d2val1 - y.d2val1, 1e-15, "sub.d21");
}

#[test]
fn order2_mul_div_roundtrip_recovers_original_jet() {
    let (x, y) = order2_distinct_pair();
    let prod = x * y;
    let quot = prod / y;
    assert_jet2_close(quot, x, 1e-13, "mul_div_roundtrip");
}

#[test]
fn order2_pow2_matches_self_product() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow2(), x * x, 1e-14, "pow2");
}

#[test]
fn order2_pow3_matches_pow2_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow3(), x.pow2() * x, 1e-14, "pow3");
}

#[test]
fn order2_pow4_matches_pow3_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow4(), x.pow3() * x, 1e-13, "pow4");
}

#[test]
fn order2_pow5_matches_pow4_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow5(), x.pow4() * x, 1e-13, "pow5");
}

#[test]
fn order2_pow6_matches_pow5_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow6(), x.pow5() * x, 1e-13, "pow6");
}

#[test]
fn order2_pow7_matches_pow6_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow7(), x.pow6() * x, 1e-13, "pow7");
}

#[test]
fn order2_pow8_matches_pow7_times_self() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.pow8(), x.pow7() * x, 1e-13, "pow8");
}

#[test]
fn order2_powi_positive_matches_pow3() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.powi(3), x.pow3(), 1e-13, "powi(3)");
}

#[test]
fn order2_powi_negative_matches_reciprocal_pow2() {
    let (x, _) = order2_distinct_pair();
    assert_jet2_close(x.powi(-2), 1.0 / x.pow2(), 1e-13, "powi(-2)");
}

#[test]
fn order2_max_lhs_greater_returns_lhs() {
    let (x, y) = order2_distinct_pair();
    assert_jet2_close(x.max(y), x, 1e-15, "max(x>y)");
}

#[test]
fn order2_max_rhs_greater_returns_rhs() {
    let (x, y) = order2_distinct_pair();
    assert_jet2_close(y.max(x), x, 1e-15, "max(y<x)");
}

#[test]
fn order2_min_rhs_smaller_returns_rhs() {
    let (x, y) = order2_distinct_pair();
    assert_jet2_close(x.min(y), y, 1e-15, "min(x>y)");
}

#[test]
fn order2_min_lhs_smaller_returns_lhs() {
    let (x, y) = order2_distinct_pair();
    assert_jet2_close(y.min(x), y, 1e-15, "min(y<x)");
}

// --- Third-order methods, powers, abs, and dim ---

#[test]
fn order3_safe_sqrt_positive_matches_chain_rule() {
    let u_pos = nontrivial_seed3(1.65);
    let sq = u_pos.val.sqrt();
    assert_jet3_close(
        u_pos.safe_sqrt(),
        chain_rule_order3(
            u_pos,
            sq,
            0.5 / sq,
            -0.25 / (u_pos.val * sq),
            0.375 / (u_pos.val * u_pos.val * sq),
        ),
        1e-12,
        "order3.safe_sqrt",
    );
}

#[test]
fn order3_powm1_nonzero_matches_chain_rule() {
    let u_pos = nontrivial_seed3(1.65);
    let (pm0, pm1, pm2, pm3) = unary3_powm1(u_pos.val);
    assert_jet3_close(
        u_pos.powm1(),
        chain_rule_order3(u_pos, pm0, pm1, pm2, pm3),
        1e-12,
        "order3.powm1",
    );
}

#[test]
fn order3_safe_log_active_matches_chain_rule() {
    let u_pos = nontrivial_seed3(1.65);
    let inv = 1.0 / u_pos.val;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    assert_jet3_close(
        u_pos.safe_log(),
        chain_rule_order3(u_pos, log(u_pos.val), inv, -inv2, 2.0 * inv3),
        1e-12,
        "order3.safe_log",
    );
}

#[test]
fn order3_safe_log10_active_matches_chain_rule() {
    let u_pos = nontrivial_seed3(1.65);
    let inv = 1.0 / u_pos.val;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    let iln10 = 1.0 / LN10;
    assert_jet3_close(
        u_pos.safe_log10(),
        chain_rule_order3(
            u_pos,
            log10(u_pos.val),
            iln10 * inv,
            -iln10 * inv2,
            2.0 * iln10 * inv3,
        ),
        1e-12,
        "order3.safe_log10",
    );
}

#[test]
fn order3_acosh_domain_matches_chain_rule() {
    let ach_y = nontrivial_seed3(1.85);
    let ach_x2 = ach_y.val * ach_y.val;
    let ach_q = ach_x2 - 1.0;
    let ach_sq = ach_q.sqrt();
    assert_jet3_close(
        ach_y.acosh(),
        chain_rule_order3(
            ach_y,
            acosh(ach_y.val),
            1.0 / ach_sq,
            -ach_y.val / (ach_q * ach_sq),
            (1.0 + 2.0 * ach_x2) / (ach_q * ach_q * ach_sq),
        ),
        1e-12,
        "order3.acosh",
    );
}

#[test]
fn order3_pow5_matches_pow4_times_self() {
    let u_pos = nontrivial_seed3(1.65);
    assert_jet3_close(u_pos.pow5(), u_pos.pow4() * u_pos, 1e-12, "o3.pow5");
}

#[test]
fn order3_pow6_matches_pow5_times_self() {
    let u_pos = nontrivial_seed3(1.65);
    assert_jet3_close(u_pos.pow6(), u_pos.pow5() * u_pos, 1e-12, "o3.pow6");
}

#[test]
fn order3_cospi_matches_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (cp0, cp1, cp2, cp3) = unary3_cospi(u_unit.val);
    assert_jet3_close(
        u_unit.cospi(),
        chain_rule_order3(u_unit, cp0, cp1, cp2, cp3),
        1e-12,
        "order3.cospi",
    );
}

#[test]
fn order3_asin_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (as0, as1, as2, as3) = unary3_asin(u_unit.val);
    assert_jet3_close(
        u_unit.asin(),
        chain_rule_order3(u_unit, as0, as1, as2, as3),
        1e-12,
        "order3.asin",
    );
}

#[test]
fn order3_acospi_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (acp0, acp1, acp2, acp3) = unary3_acospi(u_unit.val);
    assert_jet3_close(
        u_unit.acospi(),
        chain_rule_order3(u_unit, acp0, acp1, acp2, acp3),
        1e-12,
        "order3.acospi",
    );
}

#[test]
fn order3_atanpi_matches_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (atp0, atp1, atp2, atp3) = unary3_atanpi(u_unit.val);
    assert_jet3_close(
        u_unit.atanpi(),
        chain_rule_order3(u_unit, atp0, atp1, atp2, atp3),
        1e-12,
        "order3.atanpi",
    );
}

#[test]
fn order3_atanh_interior_matches_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (ath0, ath1, ath2, ath3) = unary3_atanh(u_unit.val);
    assert_jet3_close(
        u_unit.atanh(),
        chain_rule_order3(u_unit, ath0, ath1, ath2, ath3),
        1e-12,
        "order3.atanh",
    );
}

#[test]
fn order3_abs_negative_negates_value_and_partials() {
    let neg_u = nontrivial_seed3(-1.2);
    let expected_abs_neg = AutoDiffReal2VarOrder3::new(
        -neg_u.val,
        -neg_u.d1val1,
        -neg_u.d1val2,
        -neg_u.d2val1,
        -neg_u.d1val1_d1val2,
        -neg_u.d2val2,
        -neg_u.d3val1,
        -neg_u.d2val1_d1val2,
        -neg_u.d1val1_d2val2,
        -neg_u.d3val2,
    );
    assert_jet3_close(neg_u.abs(), expected_abs_neg, 1e-15, "o3.abs_neg");
}

#[test]
fn order3_abs_positive_preserves_value_and_partials() {
    let u_pos = nontrivial_seed3(1.65);
    assert_jet3_close(u_pos.abs(), u_pos, 1e-15, "o3.abs_pos");
}

#[test]
fn order3_abs_nan_propagates_nan() {
    assert!(AutoDiffReal2VarOrder3::constant(f64::NAN)
        .abs()
        .val
        .is_nan());
}

#[test]
fn order3_dim_lhs_greater_returns_difference() {
    let u_pos = nontrivial_seed3(1.65);
    let y_small = nontrivial_seed3(0.45);
    assert_jet3_close(u_pos.dim(y_small), u_pos - y_small, 1e-14, "o3.dim_gt");
}

#[test]
fn order3_dim_lhs_smaller_returns_zero() {
    let u_pos = nontrivial_seed3(1.65);
    let y_small = nontrivial_seed3(0.45);
    assert_jet3_close(
        y_small.dim(u_pos),
        AutoDiffReal2VarOrder3::constant(0.0),
        1e-14,
        "o3.dim_lt",
    );
}

// --- Second-order overload comparisons, integer minmax, and assignments ---

#[test]
fn order2_equal_overloads_detect_matching_primals() {
    let (a2, b2) = order2_ordered_pair();
    assert!(a2.equal_self(&a2));
    assert!(a2.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::equal_real_dp_self(2.5, &a2));
    assert!(AutoDiffReal2VarOrder2::equal_int_self(4, &b2));
    assert!(b2.equal_self_int(4));
}

#[test]
fn order2_neq_overloads_detect_unequal_primals() {
    let (a2, b2) = order2_ordered_pair();
    assert!(a2.neq_self(&b2));
    assert!(a2.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder2::neq_real_dp_self(1.0, &a2));
    assert!(a2.neq_self_int(3));
    assert!(AutoDiffReal2VarOrder2::neq_int_self(3, &a2));
}

#[test]
fn order2_greater_overloads_compare_primals() {
    let (a2, b2) = order2_ordered_pair();
    assert!(b2.greater_self(&a2));
    assert!(b2.greater_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::greater_real_dp_self(5.0, &b2));
    assert!(b2.greater_self_int(3));
    assert!(AutoDiffReal2VarOrder2::greater_int_self(5, &b2));
}

#[test]
fn order2_less_overloads_compare_primals() {
    let (a2, b2) = order2_ordered_pair();
    assert!(a2.less_self(&b2));
    assert!(a2.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder2::less_real_dp_self(1.0, &a2));
    assert!(a2.less_self_int(3));
    assert!(AutoDiffReal2VarOrder2::less_int_self(1, &a2));
}

#[test]
fn order2_leq_overloads_compare_primals() {
    let (a2, _) = order2_ordered_pair();
    assert!(a2.leq_self(&a2));
    assert!(a2.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::leq_real_dp_self(2.5, &a2));
    assert!(a2.leq_self_int(3));
    assert!(AutoDiffReal2VarOrder2::leq_int_self(2, &a2));
}

#[test]
fn order2_geq_overloads_compare_primals() {
    let (a2, b2) = order2_ordered_pair();
    assert!(b2.geq_self(&a2));
    assert!(b2.geq_self_real_dp(4.0));
    assert!(AutoDiffReal2VarOrder2::geq_real_dp_self(4.0, &b2));
    assert!(b2.geq_self_int(4));
    assert!(AutoDiffReal2VarOrder2::geq_int_self(5, &b2));
}

#[test]
fn order2_max_self_int_lhs_greater_preserves_full_jet() {
    let (a2, _) = order2_ordered_pair();
    assert_jet2_close(a2.max_self_int(2), a2, 1e-15, "o2.max_self_int");
}

#[test]
fn order2_max_int_self_int_greater_returns_constant_jet() {
    let (a2, _) = order2_ordered_pair();
    assert_jet2_close(
        AutoDiffReal2VarOrder2::max_int_self(5, a2),
        AutoDiffReal2VarOrder2::constant(5.0),
        1e-15,
        "o2.max_int_self",
    );
}

#[test]
fn order2_min_self_int_lhs_smaller_preserves_full_jet() {
    let (a2, _) = order2_ordered_pair();
    assert_jet2_close(a2.min_self_int(5), a2, 1e-15, "o2.min_self_int");
}

#[test]
fn order2_min_int_self_int_smaller_returns_constant_jet() {
    let (a2, _) = order2_ordered_pair();
    assert_jet2_close(
        AutoDiffReal2VarOrder2::min_int_self(1, a2),
        AutoDiffReal2VarOrder2::constant(1.0),
        1e-15,
        "o2.min_int_self",
    );
}

#[test]
fn order2_assign_from_real_dp_sets_scalar_value_and_zeros_derivatives() {
    let (mut a2, _) = order2_ordered_pair();
    a2.assign_from_real_dp(7.5);
    assert_eq!(a2.val, 7.5);
    assert_eq!(a2.d1val1, 0.0);
}

#[test]
fn order2_assign_from_int_sets_scalar_value_and_zeros_derivatives() {
    let (mut a2, _) = order2_ordered_pair();
    a2.assign_from_int(-6);
    assert_eq!(a2.val, -6.0);
    assert_eq!(a2.d1val1, 0.0);
}

#[test]
fn order2_assign_from_self_copies_all_components() {
    let mut a2 = AutoDiffReal2VarOrder2::constant(2.5);
    let (_, b2) = order2_ordered_pair();
    a2.assign_from_self(b2);
    assert_eq!(a2.val, b2.val);
    assert_eq!(a2.d2val2, b2.d2val2);
}

// --- Third-order overload comparisons, integer minmax, and assignments ---

#[test]
fn order3_equal_overloads_detect_matching_primals() {
    let (a3, b3) = order3_ordered_pair();
    assert!(a3.equal_self(&a3));
    assert!(a3.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::equal_real_dp_self(2.5, &a3));
    assert!(b3.equal_self_int(4));
    assert!(AutoDiffReal2VarOrder3::equal_int_self(4, &b3));
}

#[test]
fn order3_neq_overloads_detect_unequal_primals() {
    let (a3, b3) = order3_ordered_pair();
    assert!(a3.neq_self(&b3));
    assert!(a3.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder3::neq_real_dp_self(1.0, &a3));
    assert!(a3.neq_self_int(3));
    assert!(AutoDiffReal2VarOrder3::neq_int_self(3, &a3));
}

#[test]
fn order3_greater_overloads_compare_primals() {
    let (a3, b3) = order3_ordered_pair();
    assert!(b3.greater_self(&a3));
    assert!(b3.greater_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::greater_real_dp_self(5.0, &b3));
    assert!(b3.greater_self_int(3));
    assert!(AutoDiffReal2VarOrder3::greater_int_self(5, &b3));
}

#[test]
fn order3_less_overloads_compare_primals() {
    let (a3, b3) = order3_ordered_pair();
    assert!(a3.less_self(&b3));
    assert!(a3.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder3::less_real_dp_self(1.0, &a3));
    assert!(a3.less_self_int(3));
    assert!(AutoDiffReal2VarOrder3::less_int_self(1, &a3));
}

#[test]
fn order3_leq_overloads_compare_primals() {
    let (a3, _) = order3_ordered_pair();
    assert!(a3.leq_self(&a3));
    assert!(a3.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::leq_real_dp_self(2.5, &a3));
    assert!(a3.leq_self_int(3));
    assert!(AutoDiffReal2VarOrder3::leq_int_self(2, &a3));
}

#[test]
fn order3_geq_overloads_compare_primals() {
    let (a3, b3) = order3_ordered_pair();
    assert!(b3.geq_self(&a3));
    assert!(b3.geq_self_real_dp(4.0));
    assert!(AutoDiffReal2VarOrder3::geq_real_dp_self(4.0, &b3));
    assert!(b3.geq_self_int(4));
    assert!(AutoDiffReal2VarOrder3::geq_int_self(5, &b3));
}

#[test]
fn order3_max_self_int_lhs_greater_preserves_full_jet() {
    let (a3, _) = order3_ordered_pair();
    assert_jet3_close(a3.max_self_int(2), a3, 1e-15, "o3.max_self_int");
}

#[test]
fn order3_max_int_self_int_greater_returns_constant_jet() {
    let (a3, _) = order3_ordered_pair();
    assert_jet3_close(
        AutoDiffReal2VarOrder3::max_int_self(5, a3),
        AutoDiffReal2VarOrder3::constant(5.0),
        1e-15,
        "o3.max_int_self",
    );
}

#[test]
fn order3_min_self_int_lhs_smaller_preserves_full_jet() {
    let (a3, _) = order3_ordered_pair();
    assert_jet3_close(a3.min_self_int(5), a3, 1e-15, "o3.min_self_int");
}

#[test]
fn order3_min_int_self_int_smaller_returns_constant_jet() {
    let (a3, _) = order3_ordered_pair();
    assert_jet3_close(
        AutoDiffReal2VarOrder3::min_int_self(1, a3),
        AutoDiffReal2VarOrder3::constant(1.0),
        1e-15,
        "o3.min_int_self",
    );
}

#[test]
fn order3_assign_from_real_dp_sets_scalar_value_and_zeros_derivatives() {
    let (mut a3, _) = order3_ordered_pair();
    a3.assign_from_real_dp(6.25);
    assert_eq!(a3.val, 6.25);
    assert_eq!(a3.d3val1, 0.0);
}

#[test]
fn order3_assign_from_int_sets_scalar_value_and_zeros_derivatives() {
    let (mut a3, _) = order3_ordered_pair();
    a3.assign_from_int(-9);
    assert_eq!(a3.val, -9.0);
    assert_eq!(a3.d3val1, 0.0);
}

#[test]
fn order3_assign_from_self_copies_all_components() {
    let mut a3 = AutoDiffReal2VarOrder3::constant(2.5);
    let (_, b3) = order3_ordered_pair();
    a3.assign_from_self(b3);
    assert_eq!(a3.val, b3.val);
    assert_eq!(a3.d3val2, b3.d3val2);
}
