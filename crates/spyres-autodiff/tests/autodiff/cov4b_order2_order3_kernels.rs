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

#[test]
fn support_int_real_helpers_match_exact_semantics() {
    assert_rel(
        int_real_pow(3, 2.5),
        pow(3.0, 2.5),
        1e-15,
        "int_real_pow_pos",
    );
    assert_rel(int_real_pow(-2, 3.0), -8.0, 1e-15, "int_real_pow_neg");
    assert_rel(log_int(8), log(8.0), 1e-15, "log_int");

    assert_eq!(max_real_int(4.25, 3).to_bits(), 4.25_f64.to_bits());
    assert_eq!(max_real_int(2.25, 5).to_bits(), 5.0_f64.to_bits());
    assert_eq!(max_real_int(f64::NAN, 3).to_bits(), 3.0_f64.to_bits());

    assert_eq!(max_int_real(5, 2.5).to_bits(), 5.0_f64.to_bits());
    assert_eq!(max_int_real(2, 4.5).to_bits(), 4.5_f64.to_bits());
    assert_eq!(max_int_real(3, f64::NAN).to_bits(), f64::NAN.to_bits());

    assert_eq!(min_int_real(2, 4.5).to_bits(), 2.0_f64.to_bits());
    assert_eq!(min_int_real(6, 4.5).to_bits(), 4.5_f64.to_bits());
    assert_eq!(min_int_real(3, f64::NAN).to_bits(), f64::NAN.to_bits());

    assert_eq!(min_real_int(1.25, 3).to_bits(), 1.25_f64.to_bits());
    assert_eq!(min_real_int(4.25, 3).to_bits(), 3.0_f64.to_bits());
    assert_eq!(min_real_int(f64::NAN, 3).to_bits(), 3.0_f64.to_bits());
}

#[test]
fn scalar_unary_order2_exp_log_trig_kernels_match_closed_form() {
    assert_eq!(unary_abs(-3.5), (3.5, -1.0, 0.0));
    assert_eq!(unary_abs(0.0), (0.0, 0.0, 0.0));
    assert_eq!(unary_abs(4.25), (4.25, 1.0, 0.0));

    let x = 2.25_f64;
    let s = x.sqrt();
    let (sv, sd1, sd2) = unary_sqrt(x);
    assert_rel(sv, 1.5, 1e-15, "sqrt.v");
    assert_rel(sd1, 0.5 / s, 1e-15, "sqrt.d1");
    assert_rel(sd2, -0.25 / (x * s), 1e-15, "sqrt.d2");

    let e_v = exp(0.7);
    let (ev, ed1, ed2) = unary_expm1(0.7);
    assert_rel(ev, expm1(0.7), 1e-15, "expm1.v");
    assert_rel(ed1, e_v, 1e-15, "expm1.d1");
    assert_rel(ed2, e_v, 1e-15, "expm1.d2");

    let e10 = pow(10.0, 0.4);
    let (e10v, e10d1, e10d2) = unary_exp10(0.4);
    assert_rel(e10v, e10, 1e-15, "exp10.v");
    assert_rel(e10d1, e10 * LN10, 1e-15, "exp10.d1");
    assert_rel(e10d2, e10 * LN10 * LN10, 1e-15, "exp10.d2");

    let x_inv = 1.6_f64;
    let (pv, pd1, pd2) = unary_powm1(x_inv);
    assert_rel(pv, 1.0 / x_inv, 1e-15, "powm1.v");
    assert_rel(pd1, -1.0 / (x_inv * x_inv), 1e-15, "powm1.d1");
    assert_rel(pd2, 2.0 / (x_inv * x_inv * x_inv), 1e-15, "powm1.d2");

    let (l1v, l1d1, l1d2) = unary_log1p(0.6);
    assert_rel(l1v, log1p(0.6), 1e-15, "log1p.v");
    assert_rel(l1d1, 1.0 / 1.6, 1e-15, "log1p.d1");
    assert_rel(l1d2, -1.0 / (1.6 * 1.6), 1e-15, "log1p.d2");

    let (l10v, l10d1, l10d2) = unary_log10(2.5);
    assert_rel(l10v, log10(2.5), 1e-15, "log10.v");
    assert_rel(l10d1, 1.0 / (2.5 * LN10), 1e-15, "log10.d1");
    assert_rel(l10d2, -1.0 / (6.25 * LN10), 1e-15, "log10.d2");

    let (l2v, l2d1, l2d2) = unary_log2(3.2);
    assert_rel(l2v, log2(3.2), 1e-15, "log2.v");
    assert_rel(l2d1, 1.0 / (3.2 * LN2), 1e-15, "log2.d1");
    assert_rel(l2d2, -1.0 / (3.2 * 3.2 * LN2), 1e-15, "log2.d2");

    let th = 0.8_f64;
    let (s_v, s_d1, s_d2) = unary_sin(th);
    assert_rel(s_v, sin(th), 1e-15, "sin.v");
    assert_rel(s_d1, cos(th), 1e-15, "sin.d1");
    assert_rel(s_d2, -sin(th), 1e-15, "sin.d2");

    let (c_v, c_d1, c_d2) = unary_cos(th);
    assert_rel(c_v, cos(th), 1e-15, "cos.v");
    assert_rel(c_d1, -sin(th), 1e-15, "cos.d1");
    assert_rel(c_d2, -cos(th), 1e-15, "cos.d2");

    let u = 0.25_f64;
    let (sp_v, sp_d1, sp_d2) = unary_sinpi(u);
    assert_rel(sp_v, sin(PI * u), 1e-15, "sinpi.v");
    assert_rel(sp_d1, PI * cos(PI * u), 1e-15, "sinpi.d1");
    assert_rel(sp_d2, -PI * PI * sin(PI * u), 1e-15, "sinpi.d2");

    let (sh_v, sh_d1, sh_d2) = unary_sinh(0.9);
    assert_rel(sh_v, sinh(0.9), 1e-15, "sinh.v");
    assert_rel(sh_d1, cosh(0.9), 1e-15, "sinh.d1");
    assert_rel(sh_d2, sinh(0.9), 1e-15, "sinh.d2");
}

#[test]
fn scalar_unary_order2_inverse_and_pow_kernels_match_closed_form() {
    let a = 0.45_f64;
    let sq = (1.0 - a * a).sqrt();
    let (as_v, as_d1, as_d2) = unary_asin(a);
    assert_rel(as_v, asin(a), 1e-15, "asin.v");
    assert_rel(as_d1, 1.0 / sq, 1e-15, "asin.d1");
    assert_rel(as_d2, a / ((1.0 - a * a) * sq), 1e-15, "asin.d2");

    let (asp_v, asp_d1, asp_d2) = unary_asinpi(a);
    assert_rel(asp_v, asin(a) / PI, 1e-15, "asinpi.v");
    assert_rel(asp_d1, as_d1 / PI, 1e-15, "asinpi.d1");
    assert_rel(asp_d2, as_d2 / PI, 1e-15, "asinpi.d2");

    let (at_v, at_d1, at_d2) = unary_atan(0.75);
    assert_rel(at_v, atan(0.75), 1e-15, "atan.v");
    assert_rel(at_d1, 1.0 / (1.0 + 0.75 * 0.75), 1e-15, "atan.d1");
    assert_rel(
        at_d2,
        -1.5 / ((1.0 + 0.75 * 0.75) * (1.0 + 0.75 * 0.75)),
        1e-15,
        "atan.d2",
    );

    let (atp_v, atp_d1, atp_d2) = unary_atanpi(0.75);
    assert_rel(atp_v, at_v / PI, 1e-15, "atanpi.v");
    assert_rel(atp_d1, at_d1 / PI, 1e-15, "atanpi.d1");
    assert_rel(atp_d2, at_d2 / PI, 1e-15, "atanpi.d2");

    let sq_ash = (1.0_f64 + 0.8 * 0.8).sqrt();
    let (ash_v, ash_d1, ash_d2) = unary_asinh(0.8);
    assert_rel(ash_v, asinh(0.8), 1e-15, "asinh.v");
    assert_rel(ash_d1, 1.0 / sq_ash, 1e-15, "asinh.d1");
    assert_rel(
        ash_d2,
        -0.8 / ((1.0 + 0.8 * 0.8) * sq_ash),
        1e-15,
        "asinh.d2",
    );

    let y_ac = 1.75_f64;
    let sq_ach = (y_ac * y_ac - 1.0).sqrt();
    let (ach_v, ach_d1, ach_d2) = unary_acosh(y_ac);
    assert_rel(ach_v, acosh(y_ac), 1e-15, "acosh.v");
    assert_rel(ach_d1, 1.0 / sq_ach, 1e-15, "acosh.d1");
    assert_rel(
        ach_d2,
        -y_ac / ((y_ac * y_ac - 1.0) * sq_ach),
        1e-15,
        "acosh.d2",
    );

    let z_ath = 0.55_f64;
    let omz2 = 1.0 - z_ath * z_ath;
    let (ath_v, ath_d1, ath_d2) = unary_atanh(z_ath);
    assert_rel(ath_v, atanh(z_ath), 1e-15, "atanh.v");
    assert_rel(ath_d1, 1.0 / omz2, 1e-15, "atanh.d1");
    assert_rel(ath_d2, 2.0 * z_ath / (omz2 * omz2), 1e-15, "atanh.d2");

    for n in [2_u32, 3, 4, 5, 6, 7, 8, 10] {
        let nf = f64::from(n);
        let (pn_v, pn_d1, pn_d2) = unary_pown(1.3, n);
        assert_rel(pn_v, pow(1.3, nf), 1e-14, "pown.v");
        assert_rel(pn_d1, nf * pow(1.3, nf - 1.0), 1e-14, "pown.d1");
        assert_rel(
            pn_d2,
            nf * (nf - 1.0) * pow(1.3, nf - 2.0),
            1e-14,
            "pown.d2",
        );
    }

    let (ps_v, ps_d1, ps_d2) = unary_pow_scalar(1.7, 2.75);
    assert_rel(ps_v, pow(1.7, 2.75), 1e-15, "pow_scalar.v");
    assert_rel(ps_d1, 2.75 * pow(1.7, 1.75), 1e-15, "pow_scalar.d1");
    assert_rel(ps_d2, 2.75 * 1.75 * pow(1.7, 0.75), 1e-15, "pow_scalar.d2");
}

#[test]
fn scalar_unary_order3_exp_log_trig_kernels_match_closed_form() {
    assert_eq!(unary3_abs(-2.5), (2.5, -1.0, 0.0, 0.0));
    assert_eq!(unary3_abs(2.5), (2.5, 1.0, 0.0, 0.0));

    assert_eq!(unary3_safe_sqrt(-1.0), (0.0, 0.0, 0.0, 0.0));
    assert!(unary3_safe_sqrt(f64::NAN).0.is_nan());
    let (ssv, ssd1, ssd2, ssd3) = unary3_safe_sqrt(4.0);
    assert_rel(ssv, 2.0, 1e-15, "safe_sqrt3.v");
    assert_rel(ssd1, 0.25, 1e-15, "safe_sqrt3.d1");
    assert_rel(ssd2, -1.0 / 32.0, 1e-15, "safe_sqrt3.d2");
    assert_rel(ssd3, 3.0 / 256.0, 1e-15, "safe_sqrt3.d3");

    let e0 = exp(0.6);
    let (ev, ed1, ed2, ed3) = unary3_exp(0.6);
    assert_rel(ev, e0, 1e-15, "exp3.v");
    assert_rel(ed1, e0, 1e-15, "exp3.d1");
    assert_rel(ed2, e0, 1e-15, "exp3.d2");
    assert_rel(ed3, e0, 1e-15, "exp3.d3");

    let (emv, emd1, emd2, emd3) = unary3_expm1(0.6);
    assert_rel(emv, expm1(0.6), 1e-15, "expm1_3.v");
    assert_rel(emd1, e0, 1e-15, "expm1_3.d1");
    assert_rel(emd2, e0, 1e-15, "expm1_3.d2");
    assert_rel(emd3, e0, 1e-15, "expm1_3.d3");

    let (pmv, pmd1, pmd2, pmd3) = unary3_powm1(2.0);
    assert_rel(pmv, 0.5, 1e-15, "powm1_3.v");
    assert_rel(pmd1, -0.25, 1e-15, "powm1_3.d1");
    assert_rel(pmd2, 0.25, 1e-15, "powm1_3.d2");
    assert_rel(pmd3, -0.375, 1e-15, "powm1_3.d3");

    let (lv, ld1, ld2, ld3) = unary3_log(2.5);
    assert_rel(lv, log(2.5), 1e-15, "log3.v");
    assert_rel(ld1, 0.4, 1e-15, "log3.d1");
    assert_rel(ld2, -0.16, 1e-15, "log3.d2");
    assert_rel(ld3, 0.128, 1e-15, "log3.d3");

    let (slc, sld1, sld2, sld3) = unary3_safe_log(0.5 * SAFE_LOG_FLOOR);
    assert_rel(slc, log(SAFE_LOG_FLOOR), 1e-15, "safe_log3_clamped.v");
    assert_eq!((sld1, sld2, sld3), (0.0, 0.0, 0.0));
    let (slv, sd1, sd2, sd3) = unary3_safe_log(2.5);
    assert_rel(slv, log(2.5), 1e-15, "safe_log3_active.v");
    assert_rel(sd1, 0.4, 1e-15, "safe_log3_active.d1");
    assert_rel(sd2, -0.16, 1e-15, "safe_log3_active.d2");
    assert_rel(sd3, 0.128, 1e-15, "safe_log3_active.d3");

    let (l2v, l2d1, l2d2, l2d3) = unary3_log2(4.0);
    assert_rel(l2v, 2.0, 1e-15, "log2_3.v");
    assert_rel(l2d1, 1.0 / (4.0 * LN2), 1e-15, "log2_3.d1");
    assert_rel(l2d2, -1.0 / (16.0 * LN2), 1e-15, "log2_3.d2");
    assert_rel(l2d3, 2.0 / (64.0 * LN2), 1e-15, "log2_3.d3");

    let th = 0.7_f64;
    let (sv, sd1, sd2, sd3) = unary3_sin(th);
    assert_rel(sv, sin(th), 1e-15, "sin3.v");
    assert_rel(sd1, cos(th), 1e-15, "sin3.d1");
    assert_rel(sd2, -sin(th), 1e-15, "sin3.d2");
    assert_rel(sd3, -cos(th), 1e-15, "sin3.d3");

    let (cv, cd1, cd2, cd3) = unary3_cos(th);
    assert_rel(cv, cos(th), 1e-15, "cos3.v");
    assert_rel(cd1, -sin(th), 1e-15, "cos3.d1");
    assert_rel(cd2, -cos(th), 1e-15, "cos3.d2");
    assert_rel(cd3, sin(th), 1e-15, "cos3.d3");

    let t = tan(th);
    let sec2 = 1.0 + t * t;
    let (tv, td1, td2, td3) = unary3_tan(th);
    assert_rel(tv, t, 1e-15, "tan3.v");
    assert_rel(td1, sec2, 1e-15, "tan3.d1");
    assert_rel(td2, 2.0 * t * sec2, 1e-15, "tan3.d2");
    assert_rel(td3, 2.0 * sec2 * (3.0 * t * t + 1.0), 1e-15, "tan3.d3");
}

#[test]
fn scalar_unary_order3_inverse_hyperbolic_and_pow_kernels_match_closed_form() {
    let u = 0.2_f64;
    let (spv, spd1, spd2, spd3) = unary3_sinpi(u);
    assert_rel(spv, sin(PI * u), 1e-15, "sinpi3.v");
    assert_rel(spd1, PI * cos(PI * u), 1e-15, "sinpi3.d1");
    assert_rel(spd2, -PI * PI * sin(PI * u), 1e-15, "sinpi3.d2");
    assert_rel(spd3, -PI * PI * PI * cos(PI * u), 1e-15, "sinpi3.d3");

    let (cpv, cpd1, cpd2, cpd3) = unary3_cospi(u);
    assert_rel(cpv, cos(PI * u), 1e-15, "cospi3.v");
    assert_rel(cpd1, -PI * sin(PI * u), 1e-15, "cospi3.d1");
    assert_rel(cpd2, -PI * PI * cos(PI * u), 1e-15, "cospi3.d2");
    assert_rel(cpd3, PI * PI * PI * sin(PI * u), 1e-15, "cospi3.d3");

    let tp = tan(PI * u);
    let sp2 = 1.0 + tp * tp;
    let (tpv, tpd1, tpd2, tpd3) = unary3_tanpi(u);
    assert_rel(tpv, tp, 1e-15, "tanpi3.v");
    assert_rel(tpd1, PI * sp2, 1e-15, "tanpi3.d1");
    assert_rel(tpd2, 2.0 * PI * PI * tp * sp2, 1e-15, "tanpi3.d2");
    assert_rel(
        tpd3,
        2.0 * PI * PI * PI * sp2 * (3.0 * tp * tp + 1.0),
        1e-15,
        "tanpi3.d3",
    );

    let (shv, shd1, shd2, shd3) = unary3_sinh(0.8);
    assert_rel(shv, sinh(0.8), 1e-15, "sinh3.v");
    assert_rel(shd1, cosh(0.8), 1e-15, "sinh3.d1");
    assert_rel(shd2, sinh(0.8), 1e-15, "sinh3.d2");
    assert_rel(shd3, cosh(0.8), 1e-15, "sinh3.d3");

    let thp = tanh(0.6);
    let sech2 = 1.0 - thp * thp;
    let (thv, thd1, thd2, thd3) = unary3_tanh(0.6);
    assert_rel(thv, thp, 1e-15, "tanh3.v");
    assert_rel(thd1, sech2, 1e-15, "tanh3.d1");
    assert_rel(thd2, -2.0 * thp * sech2, 1e-15, "tanh3.d2");
    assert_rel(
        thd3,
        -2.0 * sech2 * (1.0 - 3.0 * thp * thp),
        1e-15,
        "tanh3.d3",
    );

    let a = 0.4_f64;
    let om = 1.0 - a * a;
    let sq = om.sqrt();
    let (asv, asd1, asd2, asd3) = unary3_asin(a);
    assert_rel(asv, asin(a), 1e-15, "asin3.v");
    assert_rel(asd1, 1.0 / sq, 1e-15, "asin3.d1");
    assert_rel(asd2, a / (om * sq), 1e-15, "asin3.d2");
    assert_rel(
        asd3,
        (1.0 + 2.0 * a * a) / (om * om * sq),
        1e-15,
        "asin3.d3",
    );

    let (acv, acd1, acd2, acd3) = unary3_acos(a);
    assert_rel(acv, acos(a), 1e-15, "acos3.v");
    assert_rel(acd1, -asd1, 1e-15, "acos3.d1");
    assert_rel(acd2, -asd2, 1e-15, "acos3.d2");
    assert_rel(acd3, -asd3, 1e-15, "acos3.d3");

    let (acpv, acpd1, acpd2, acpd3) = unary3_acospi(a);
    assert_rel(acpv, acos(a) / PI, 1e-15, "acospi3.v");
    assert_rel(acpd1, acd1 / PI, 1e-15, "acospi3.d1");
    assert_rel(acpd2, acd2 / PI, 1e-15, "acospi3.d2");
    assert_rel(acpd3, acd3 / PI, 1e-15, "acospi3.d3");

    let x_at = 0.7_f64;
    let op = 1.0 + x_at * x_at;
    let (atpv, atpd1, atpd2, atpd3) = unary3_atanpi(x_at);
    assert_rel(atpv, atan(x_at) / PI, 1e-15, "atanpi3.v");
    assert_rel(atpd1, 1.0 / (op * PI), 1e-15, "atanpi3.d1");
    assert_rel(atpd2, -2.0 * x_at / (op * op * PI), 1e-15, "atanpi3.d2");
    assert_rel(
        atpd3,
        (6.0 * x_at * x_at - 2.0) / (op * op * op * PI),
        1e-15,
        "atanpi3.d3",
    );

    let x_th = 0.45_f64;
    let omt = 1.0 - x_th * x_th;
    let (athv, athd1, athd2, athd3) = unary3_atanh(x_th);
    assert_rel(athv, atanh(x_th), 1e-15, "atanh3.v");
    assert_rel(athd1, 1.0 / omt, 1e-15, "atanh3.d1");
    assert_rel(athd2, 2.0 * x_th / (omt * omt), 1e-15, "atanh3.d2");
    assert_rel(
        athd3,
        (6.0 * x_th * x_th + 2.0) / (omt * omt * omt),
        1e-15,
        "atanh3.d3",
    );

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

#[test]
fn order2_exp_log_hyperbolic_methods_match_chain_rule() {
    let u_pos = nontrivial_seed2(1.4);
    let sq = u_pos.val.sqrt();
    assert_jet2_close(
        u_pos.safe_sqrt(),
        chain_rule_order2(u_pos, sq, 0.5 / sq, -0.25 / (u_pos.val * sq)),
        1e-13,
        "order2.safe_sqrt",
    );
    let ev = exp(u_pos.val);
    assert_jet2_close(
        u_pos.exp(),
        chain_rule_order2(u_pos, ev, ev, ev),
        1e-13,
        "order2.exp",
    );
    let e10 = pow(10.0, u_pos.val);
    assert_jet2_close(
        u_pos.exp10(),
        chain_rule_order2(u_pos, e10, e10 * LN10, e10 * LN10 * LN10),
        1e-13,
        "order2.exp10",
    );
    let inv = 1.0 / u_pos.val;
    assert_jet2_close(
        u_pos.powm1(),
        chain_rule_order2(u_pos, inv, -inv * inv, 2.0 * inv * inv * inv),
        1e-13,
        "order2.powm1",
    );
    assert_jet2_close(
        u_pos.log(),
        chain_rule_order2(u_pos, log(u_pos.val), inv, -inv * inv),
        1e-13,
        "order2.log",
    );
    assert_jet2_close(
        u_pos.safe_log(),
        chain_rule_order2(u_pos, log(u_pos.val), inv, -inv * inv),
        1e-13,
        "order2.safe_log",
    );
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
fn order2_pi_trig_inverse_and_operator_builders_match_chain_rule() {
    let u_unit = nontrivial_seed2(0.35);
    let sp = sin(PI * u_unit.val);
    let cp = cos(PI * u_unit.val);
    let tp = tan(PI * u_unit.val);
    let sp2 = 1.0 + tp * tp;
    assert_jet2_close(
        u_unit.sinpi(),
        chain_rule_order2(u_unit, sp, PI * cp, -PI * PI * sp),
        1e-13,
        "order2.sinpi",
    );
    assert_jet2_close(
        u_unit.cospi(),
        chain_rule_order2(u_unit, cp, -PI * sp, -PI * PI * cp),
        1e-13,
        "order2.cospi",
    );
    assert_jet2_close(
        u_unit.tanpi(),
        chain_rule_order2(u_unit, tp, PI * sp2, 2.0 * PI * PI * tp * sp2),
        1e-13,
        "order2.tanpi",
    );

    let (as0, as1, as2) = unary_asin(u_unit.val);
    assert_jet2_close(
        u_unit.asin(),
        chain_rule_order2(u_unit, as0, as1, as2),
        1e-13,
        "order2.asin",
    );
    let (at0, at1, at2) = unary_atan(u_unit.val);
    assert_jet2_close(
        u_unit.atan(),
        chain_rule_order2(u_unit, at0, at1, at2),
        1e-13,
        "order2.atan",
    );
    let (atp0, atp1, atp2) = unary_atanpi(u_unit.val);
    assert_jet2_close(
        u_unit.atanpi(),
        chain_rule_order2(u_unit, atp0, atp1, atp2),
        1e-13,
        "order2.atanpi",
    );
    let (ath0, ath1, ath2) = unary_atanh(u_unit.val);
    assert_jet2_close(
        u_unit.atanh(),
        chain_rule_order2(u_unit, ath0, ath1, ath2),
        1e-13,
        "order2.atanh",
    );
    assert_jet2_close(
        u_unit.acospi(),
        chain_rule_order2(u_unit, acos(u_unit.val) / PI, -as1 / PI, -as2 / PI),
        1e-13,
        "order2.acospi",
    );

    let x1 = AutoDiffReal2VarOrder2::var1(1.2);
    let x2 = AutoDiffReal2VarOrder2::var2(0.8);
    let via_apply = (x1 + x2).apply_unary(unary_expm1);
    assert_jet2_close(
        via_apply,
        (x1 + x2).expm1(),
        1e-14,
        "order2.apply_unary",
    );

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

#[test]
fn order2_arithmetic_powers_and_minmax_match_exact_identities() {
    let x = nontrivial_seed2(1.3);
    let y = AutoDiffReal2VarOrder2::new(-0.9, 0.41, 0.17, -0.09, 0.23, -0.31);

    let neg_x = -x;
    assert_eq!(neg_x.val, -x.val);
    assert_eq!(neg_x.d1val1, -x.d1val1);
    assert_eq!(neg_x.d2val2, -x.d2val2);

    let sum = x + y;
    assert_rel(sum.val, x.val + y.val, 1e-15, "add.val");
    assert_rel(
        sum.d1val1_d1val2,
        x.d1val1_d1val2 + y.d1val1_d1val2,
        1e-15,
        "add.d12",
    );

    let diff = x - y;
    assert_rel(diff.val, x.val - y.val, 1e-15, "sub.val");
    assert_rel(diff.d2val1, x.d2val1 - y.d2val1, 1e-15, "sub.d21");

    let prod = x * y;
    let quot = prod / y;
    assert_jet2_close(quot, x, 1e-13, "mul_div_roundtrip");

    assert_jet2_close(x.pow2(), x * x, 1e-14, "pow2");
    assert_jet2_close(x.pow3(), x.pow2() * x, 1e-14, "pow3");
    assert_jet2_close(x.pow4(), x.pow3() * x, 1e-13, "pow4");
    assert_jet2_close(x.pow5(), x.pow4() * x, 1e-13, "pow5");
    assert_jet2_close(x.pow6(), x.pow5() * x, 1e-13, "pow6");
    assert_jet2_close(x.pow7(), x.pow6() * x, 1e-13, "pow7");
    assert_jet2_close(x.pow8(), x.pow7() * x, 1e-13, "pow8");
    assert_jet2_close(x.powi(3), x.pow3(), 1e-13, "powi(3)");
    assert_jet2_close(x.powi(-2), 1.0 / x.pow2(), 1e-13, "powi(-2)");

    assert_jet2_close(x.max(y), x, 1e-15, "max(x>y)");
    assert_jet2_close(y.max(x), x, 1e-15, "max(y<x)");
    assert_jet2_close(x.min(y), y, 1e-15, "min(x>y)");
    assert_jet2_close(y.min(x), y, 1e-15, "min(y<x)");
}

#[test]
fn order3_exp_log_pow_methods_match_chain_rule() {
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

    let (pm0, pm1, pm2, pm3) = unary3_powm1(u_pos.val);
    assert_jet3_close(
        u_pos.powm1(),
        chain_rule_order3(u_pos, pm0, pm1, pm2, pm3),
        1e-12,
        "order3.powm1",
    );

    let inv = 1.0 / u_pos.val;
    let inv2 = inv * inv;
    let inv3 = inv2 * inv;
    assert_jet3_close(
        u_pos.safe_log(),
        chain_rule_order3(u_pos, log(u_pos.val), inv, -inv2, 2.0 * inv3),
        1e-12,
        "order3.safe_log",
    );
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

    assert_jet3_close(u_pos.pow5(), u_pos.pow4() * u_pos, 1e-12, "o3.pow5");
    assert_jet3_close(u_pos.pow6(), u_pos.pow5() * u_pos, 1e-12, "o3.pow6");
}

#[test]
fn order3_trig_inverse_abs_dim_methods_match_chain_rule() {
    let u_unit = nontrivial_seed3(0.32);
    let (cp0, cp1, cp2, cp3) = unary3_cospi(u_unit.val);
    assert_jet3_close(
        u_unit.cospi(),
        chain_rule_order3(u_unit, cp0, cp1, cp2, cp3),
        1e-12,
        "order3.cospi",
    );
    let (as0, as1, as2, as3) = unary3_asin(u_unit.val);
    assert_jet3_close(
        u_unit.asin(),
        chain_rule_order3(u_unit, as0, as1, as2, as3),
        1e-12,
        "order3.asin",
    );
    let (acp0, acp1, acp2, acp3) = unary3_acospi(u_unit.val);
    assert_jet3_close(
        u_unit.acospi(),
        chain_rule_order3(u_unit, acp0, acp1, acp2, acp3),
        1e-12,
        "order3.acospi",
    );
    let (atp0, atp1, atp2, atp3) = unary3_atanpi(u_unit.val);
    assert_jet3_close(
        u_unit.atanpi(),
        chain_rule_order3(u_unit, atp0, atp1, atp2, atp3),
        1e-12,
        "order3.atanpi",
    );
    let (ath0, ath1, ath2, ath3) = unary3_atanh(u_unit.val);
    assert_jet3_close(
        u_unit.atanh(),
        chain_rule_order3(u_unit, ath0, ath1, ath2, ath3),
        1e-12,
        "order3.atanh",
    );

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
    let u_pos = nontrivial_seed3(1.65);
    assert_jet3_close(u_pos.abs(), u_pos, 1e-15, "o3.abs_pos");
    assert!(AutoDiffReal2VarOrder3::constant(f64::NAN)
        .abs()
        .val
        .is_nan());

    let y_small = nontrivial_seed3(0.45);
    assert_jet3_close(u_pos.dim(y_small), u_pos - y_small, 1e-14, "o3.dim_gt");
    assert_jet3_close(
        y_small.dim(u_pos),
        AutoDiffReal2VarOrder3::constant(0.0),
        1e-14,
        "o3.dim_lt",
    );
}

#[test]
fn order2_overload_assign_cmp_and_int_minmax_helpers() {
    let mut a2 = nontrivial_seed2(2.5);
    let b2 = nontrivial_seed2(4.0);
    assert!(a2.equal_self(&a2));
    assert!(a2.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::equal_real_dp_self(2.5, &a2));
    assert!(AutoDiffReal2VarOrder2::equal_int_self(4, &b2));
    assert!(b2.equal_self_int(4));
    assert!(a2.neq_self(&b2));
    assert!(a2.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder2::neq_real_dp_self(1.0, &a2));
    assert!(a2.neq_self_int(3));
    assert!(AutoDiffReal2VarOrder2::neq_int_self(3, &a2));
    assert!(b2.greater_self(&a2));
    assert!(b2.greater_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::greater_real_dp_self(5.0, &b2));
    assert!(b2.greater_self_int(3));
    assert!(AutoDiffReal2VarOrder2::greater_int_self(5, &b2));
    assert!(a2.less_self(&b2));
    assert!(a2.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder2::less_real_dp_self(1.0, &a2));
    assert!(a2.less_self_int(3));
    assert!(AutoDiffReal2VarOrder2::less_int_self(1, &a2));
    assert!(a2.leq_self(&a2));
    assert!(a2.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder2::leq_real_dp_self(2.5, &a2));
    assert!(a2.leq_self_int(3));
    assert!(AutoDiffReal2VarOrder2::leq_int_self(2, &a2));
    assert!(b2.geq_self(&a2));
    assert!(b2.geq_self_real_dp(4.0));
    assert!(AutoDiffReal2VarOrder2::geq_real_dp_self(4.0, &b2));
    assert!(b2.geq_self_int(4));
    assert!(AutoDiffReal2VarOrder2::geq_int_self(5, &b2));

    assert_jet2_close(a2.max_self_int(2), a2, 1e-15, "o2.max_self_int");
    assert_jet2_close(
        AutoDiffReal2VarOrder2::max_int_self(5, a2),
        AutoDiffReal2VarOrder2::constant(5.0),
        1e-15,
        "o2.max_int_self",
    );
    assert_jet2_close(a2.min_self_int(5), a2, 1e-15, "o2.min_self_int");
    assert_jet2_close(
        AutoDiffReal2VarOrder2::min_int_self(1, a2),
        AutoDiffReal2VarOrder2::constant(1.0),
        1e-15,
        "o2.min_int_self",
    );

    a2.assign_from_real_dp(7.5);
    assert_eq!(a2.val, 7.5);
    assert_eq!(a2.d1val1, 0.0);
    a2.assign_from_int(-6);
    assert_eq!(a2.val, -6.0);
    a2.assign_from_self(b2);
    assert_eq!(a2.val, b2.val);
    assert_eq!(a2.d2val2, b2.d2val2);
}

#[test]
fn order3_overload_assign_cmp_and_int_minmax_helpers() {
    let mut a3 = nontrivial_seed3(2.5);
    let b3 = nontrivial_seed3(4.0);
    assert!(a3.equal_self(&a3));
    assert!(a3.equal_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::equal_real_dp_self(2.5, &a3));
    assert!(b3.equal_self_int(4));
    assert!(AutoDiffReal2VarOrder3::equal_int_self(4, &b3));
    assert!(a3.neq_self(&b3));
    assert!(a3.neq_self_real_dp(1.0));
    assert!(AutoDiffReal2VarOrder3::neq_real_dp_self(1.0, &a3));
    assert!(a3.neq_self_int(3));
    assert!(AutoDiffReal2VarOrder3::neq_int_self(3, &a3));
    assert!(b3.greater_self(&a3));
    assert!(b3.greater_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::greater_real_dp_self(5.0, &b3));
    assert!(b3.greater_self_int(3));
    assert!(AutoDiffReal2VarOrder3::greater_int_self(5, &b3));
    assert!(a3.less_self(&b3));
    assert!(a3.less_self_real_dp(3.0));
    assert!(AutoDiffReal2VarOrder3::less_real_dp_self(1.0, &a3));
    assert!(a3.less_self_int(3));
    assert!(AutoDiffReal2VarOrder3::less_int_self(1, &a3));
    assert!(a3.leq_self(&a3));
    assert!(a3.leq_self_real_dp(2.5));
    assert!(AutoDiffReal2VarOrder3::leq_real_dp_self(2.5, &a3));
    assert!(a3.leq_self_int(3));
    assert!(AutoDiffReal2VarOrder3::leq_int_self(2, &a3));
    assert!(b3.geq_self(&a3));
    assert!(b3.geq_self_real_dp(4.0));
    assert!(AutoDiffReal2VarOrder3::geq_real_dp_self(4.0, &b3));
    assert!(b3.geq_self_int(4));
    assert!(AutoDiffReal2VarOrder3::geq_int_self(5, &b3));

    assert_jet3_close(a3.max_self_int(2), a3, 1e-15, "o3.max_self_int");
    assert_jet3_close(
        AutoDiffReal2VarOrder3::max_int_self(5, a3),
        AutoDiffReal2VarOrder3::constant(5.0),
        1e-15,
        "o3.max_int_self",
    );
    assert_jet3_close(a3.min_self_int(5), a3, 1e-15, "o3.min_self_int");
    assert_jet3_close(
        AutoDiffReal2VarOrder3::min_int_self(1, a3),
        AutoDiffReal2VarOrder3::constant(1.0),
        1e-15,
        "o3.min_int_self",
    );

    a3.assign_from_real_dp(6.25);
    assert_eq!(a3.val, 6.25);
    assert_eq!(a3.d3val1, 0.0);
    a3.assign_from_int(-9);
    assert_eq!(a3.val, -9.0);
    a3.assign_from_self(b3);
    assert_eq!(a3.val, b3.val);
    assert_eq!(a3.d3val2, b3.d3val2);
}
