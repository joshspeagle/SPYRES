//! Golden and property tests for root-finding, optimization, search, and
//! quadrature in `spyres-num`.
//!
//! Verifies numerical parity against upstream MESA `num/test/src/test_num.f90`,
//! `test_brent.f90`, `test_Simplex.f90`, `test_integrate.f90`, and
//! `num/test/test_output`, as well as implicit dual differentiation via
//! [`safe_root_dual`] and `proptest` randomized invariants across 100 seeds.
//!
//! # Test Coverage
//!
//! - `test_two_sum_and_neumaier_sum_preserve_low_order_bits`: Knuth 2Sum and
//!   Neumaier compensated summation on ill-conditioned alternating series.
//! - `test_binary_search_increasing_and_decreasing_matches_upstream`:
//!   0-based and 1-based binary search with hint probing.
//! - `test_qsort_index_orders_values_monotonically`: index permutation sort.
//! - `smoke_find0_and_find0_quadratic_roots_within_tolerance`: linear and
//!   quadratic root interpolation against `test_find0_quadratic`.
//! - `test_find_max_quadratic_matches_upstream_verbatim`:
//!   quadratic maximum and `ierr` checks against `num/public/num_lib.f90:558-578`.
//! - `test_dfridr_and_integrate_match_upstream_simp38_oracles`: Ridders
//!   differentiation and adaptive Simpson 3/8 quadrature (`simp38`).
//! - `test_brent_safe_zero_and_minimization_match_analytical_oracles`: Brent
//!   root-finding and local/global minimization.
//! - `test_safe_root_with_brackets_and_guess_match_upstream_golden_values`:
//!   safeguarded Newton-Raphson + secant/bisection root-finding.
//! - `test_safe_root_dual_matches_implicit_function_theorem_derivatives`:
//!   implicit differentiation of $f(x^*(p), p) = 0$ via `DualOrder1`.
//! - `test_nm_simplex_and_park_miller_prng_match_upstream_oracles`:
//!   Nelder-Mead simplex optimization and Park-Miller `ran1_zah` PRNG.

#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::unnecessary_wraps
)]
#![allow(clippy::doc_markdown, clippy::float_cmp)]

use proptest::prelude::*;
use spyres_autodiff::DualOrder1;
use spyres_num::num_lib_port::{
    find0_quadratic, simp38, two_piece_linear_coeffs,
};
use spyres_num::{
    binary_search, binary_search_1based, bobyqa_port, brent_global_min,
    brent_local_min, brent_safe_zero, dfridr, find0, find_max_quadratic,
    i4_uniform, integrate, linear_interp, look_for_brackets, neumaier_sum,
    newuoa, perm_uniform, qsort_index, r8_uniform_01, safe_root_dual,
    safe_root_with_brackets, safe_root_with_guess, safe_root_without_brackets,
    two_sum, NumError,
};
use spyres_num::{do_simplex, SimplexSetup};

/// Verifies that [`two_sum`] and [`neumaier_sum`] recover low-order bits lost
/// by naive floating-point addition.
#[test]
fn test_two_sum_and_neumaier_sum_preserve_low_order_bits() {
    let (s, e) = two_sum(1.0, 1e-16);
    assert!(((s + e) - (1.0 + 1e-16)).abs() <= 1e-30);
    // Sum [1.0, 1e16, 1.0, -1e16] where naive left-to-right addition yields 0.0
    let vals = [1.0, 1.0e16, 1.0, -1.0e16];
    let csum = neumaier_sum(&vals);
    assert!((csum - 2.0).abs() <= 1e-15);
}

/// Verifies [`binary_search`] and [`binary_search_1based`] on both increasing
/// and decreasing grids (`test_binary_search` in `test_num.f90`).
#[test]
fn test_binary_search_increasing_and_decreasing_matches_upstream() {
    // Ascending grid [0, 1, ..., 19]
    let inc: Vec<f64> = (0..20).map(f64::from).collect();
    assert_eq!(binary_search(&inc, -0.5, None), None);
    assert_eq!(binary_search(&inc, 19.5, None), Some(19));
    assert_eq!(binary_search(&inc, 13.5, Some(12)), Some(13));
    assert_eq!(binary_search_1based(&inc, -0.5, 0), 0);
    assert_eq!(binary_search_1based(&inc, 13.5, 13), 14);

    // Descending grid [19, 18, ..., 0]
    let dec: Vec<f64> = (0..20).rev().map(f64::from).collect();
    assert_eq!(binary_search(&dec, 19.5, None), None);
    assert_eq!(binary_search(&dec, -0.5, None), Some(19));
    assert_eq!(binary_search(&dec, 13.5, Some(5)), Some(5));
    assert_eq!(binary_search_1based(&dec, 19.5, 0), 0);
    assert_eq!(binary_search_1based(&dec, 13.5, -1), 6);

    // n = 0 and n = 1, plus val == vec[0] duplicates and constant vectors (#1117)
    assert_eq!(binary_search(&[], 1.0, None), None);
    assert_eq!(binary_search_1based(&[], 1.0, 0), 0);
    assert_eq!(binary_search(&[5.0], f64::NAN, None), Some(0));
    assert_eq!(binary_search_1based(&[5.0], f64::NAN, 0), 1);
    let dup_inc = [1.0, 1.0, 2.0, 3.0];
    assert_eq!(binary_search(&dup_inc, 1.0, Some(1)), Some(0));
    assert_eq!(binary_search_1based(&dup_inc, 1.0, 2), 1);
    let all_eq = [2.0, 2.0, 2.0, 2.0];
    assert_eq!(binary_search(&all_eq, 2.0, None), Some(0));
    assert_eq!(binary_search_1based(&all_eq, 2.0, 0), 1);

    // Single-hint window and NaN loc = -1 behavior (#1117)
    let nonmono = [0.0, 5.0, 1.0, 4.0, 2.0, 10.0];
    assert_eq!(binary_search_1based(&nonmono, 3.0, 2), 3);
    assert_eq!(binary_search(&nonmono, 3.0, Some(1)), Some(2));
    assert_eq!(binary_search(&inc, 5.0, Some(usize::MAX)), Some(5));
    assert_eq!(binary_search_1based(&inc, f64::NAN, 2), -1);
    assert_eq!(binary_search(&inc, f64::NAN, Some(1)), None);
    assert_eq!(binary_search_1based(&dec, f64::NAN, 0), -1);
    assert_eq!(binary_search(&dec, f64::NAN, None), None);

    assert!((linear_interp(0.0, 1.0, 2.0, 5.0, 0.5) - 2.0).abs() <= 1e-15);
    let ((a, b, c), ierr) =
        two_piece_linear_coeffs(0.5, 0.0, 1.0, 2.0).unwrap();
    assert_eq!(ierr, 0);
    assert!((a - 0.5).abs() <= 1e-15 && (b - 0.5).abs() <= 1e-15 && c == 0.0);
}

/// `two_piece_linear_coeffs` follows `num/public/num_lib.f90:580-613`: the
/// far-node weight is computed first and the near node takes `1 - weight`,
/// queries outside the grid take the endpoint coefficients, a non-monotonic
/// grid sets `ierr = -1`, and NaN (left unset upstream) is an error (`#550`).
#[test]
fn two_piece_linear_coeffs_follows_upstream_weight_order_and_endpoint_branches()
{
    // Ascending grid, lower segment: a1 = (x - x0)/(x1 - x0), a0 = 1 - a1.
    let (x, x0, x1, x2) = (0.3_f64, 0.1_f64, 0.7_f64, 1.9_f64);
    let a1 = (x - x0) / (x1 - x0);
    assert_eq!(
        two_piece_linear_coeffs(x, x0, x1, x2).unwrap(),
        ((1.0 - a1, a1, 0.0), 0)
    );
    // Upper segment: a2 = (x - x1)/(x2 - x1), a1 = 1 - a2.
    let a2 = (1.3 - x1) / (x2 - x1);
    assert_eq!(
        two_piece_linear_coeffs(1.3, x0, x1, x2).unwrap(),
        ((0.0, 1.0 - a2, a2), 0)
    );
    // Endpoints and beyond take the endpoint coefficients.
    assert_eq!(
        two_piece_linear_coeffs(-5.0, x0, x1, x2).unwrap(),
        ((1.0, 0.0, 0.0), 0)
    );
    assert_eq!(
        two_piece_linear_coeffs(9.0, x0, x1, x2).unwrap(),
        ((0.0, 0.0, 1.0), 0)
    );
    // Descending grid mirrors the ascending branches.
    assert_eq!(
        two_piece_linear_coeffs(9.0, x2, x1, x0).unwrap(),
        ((1.0, 0.0, 0.0), 0)
    );
    let d1 = (1.3 - x2) / (x1 - x2);
    assert_eq!(
        two_piece_linear_coeffs(1.3, x2, x1, x0).unwrap(),
        ((1.0 - d1, d1, 0.0), 0)
    );
    // Non-monotonic grid: `ierr = -1` (`num_lib.f90:610-612`).
    assert_eq!(two_piece_linear_coeffs(0.5, 0.0, 2.0, 1.0).unwrap().1, -1);
    assert!(two_piece_linear_coeffs(f64::NAN, x0, x1, x2).is_err());
}

/// Verifies [`qsort_index`] permutation ordering on unsorted slice inputs.
#[test]
fn test_qsort_index_orders_values_monotonically() {
    let vals = [3.5, -1.2, 0.0, 9.8, -1.2, 2.1];
    let idx = qsort_index(&vals);
    for w in idx.windows(2) {
        assert!(vals[w[0]] <= vals[w[1]]);
    }
}

/// Smoke test (tolerances, not MESA evidence): [`find0`] and
/// [`find0_quadratic`] on `test_find0_quadratic`'s `(x - 3)(x - 8)`
/// (`test_num.f90`). The exact rows are in `find0_oracle.rs` and
/// `num_lib_nan_oracle.rs`.
#[test]
fn smoke_find0_and_find0_quadratic_roots_within_tolerance() {
    let x0 = find0(0.0, -2.0, 4.0, 6.0);
    assert!((x0 - 1.0).abs() <= 1e-15);

    let g = |x: f64| (x - 3.0) * (x - 8.0);
    // Ascending abscissas bracketing x = 3
    let (r1, ierr1) = find0_quadratic(1.0, g(1.0), 2.0, g(2.0), 4.0, g(4.0));
    assert!((r1 - 3.0).abs() <= 1e-14 && g(r1).abs() <= 1e-13 && ierr1 == 0);
    // Descending abscissas bracketing x = 3
    let (r2, ierr2) = find0_quadratic(4.0, g(4.0), 2.0, g(2.0), 1.0, g(1.0));
    assert!((r2 - 3.0).abs() <= 1e-14 && g(r2).abs() <= 1e-13 && ierr2 == 0);
    // Exact knot root at x3 = 8
    let (r3, ierr3) = find0_quadratic(6.0, g(6.0), 7.0, g(7.0), 8.0, g(8.0));
    assert!((r3 - 8.0).abs() <= 1e-14 && g(r3).abs() <= 1e-13 && ierr3 == 0);
}

/// Tests [`find_max_quadratic`] against `num/public/num_lib.f90:558-578`
/// (`test_find_max_quadratic` inputs, reverse ordering, all three `ierr = -1`
/// checks, deferred bug `#671` `y2 < max(y1, y2)` acceptance when `y3 > y2`,
/// and returning `(xmax, ymax)` without early exits).
#[test]
fn test_find_max_quadratic_matches_upstream_verbatim() {
    // Upstream test_find_max_quadratic: (0, 1), (1, 10), (3, 8)
    let (xm, ym, ierr) = find_max_quadratic(0.0, 1.0, 1.0, 10.0, 3.0, 8.0);
    assert_eq!(ierr, 0);
    assert!((xm - 1.85).abs() <= 1e-14);
    assert!((ym - 12.408_333_333_333_333).abs() <= 1e-14);

    // Reverse knot order: (3, 8), (1, 10), (0, 1)
    let (xm_rev, ym_rev, ierr_rev) =
        find_max_quadratic(3.0, 8.0, 1.0, 10.0, 0.0, 1.0);
    assert_eq!(ierr_rev, 0);
    assert!((xm_rev - 1.85).abs() <= 1e-14);
    assert!((ym_rev - 12.408_333_333_333_333).abs() <= 1e-14);

    // Convex parabola (0, 1), (1, 5), (2, 10): c = 0.5, xmax = -3.5,
    // ymax = -5.125 < y2 sets ierr = -1 (num_lib.f90:575) while returning
    // (xmax, ymax).
    let (xm_conv, ym_conv, ierr_conv) =
        find_max_quadratic(0.0, 1.0, 1.0, 5.0, 2.0, 10.0);
    assert_eq!(ierr_conv, -1);
    assert!((xm_conv - (-3.5)).abs() <= 1e-14);
    assert!((ym_conv - (-5.125)).abs() <= 1e-14);

    // Deferred bug #671 (num_lib.f90:576): concave parabola with y3 > y2 >= y1
    // has ymax >= y2 and passes y2 < max(y1, y2), so upstream leaves ierr = 0.
    // p(x) = 1 + 5.5*x - 1.5*x^2 -> xmax = 11/6, ymax = 145/24.
    let (xm_y3, ym_y3, ierr_y3) =
        find_max_quadratic(0.0, 1.0, 1.0, 5.0, 2.0, 6.0);
    assert_eq!(ierr_y3, 0);
    assert!((xm_y3 - (11.0 / 6.0)).abs() <= 1e-14);
    assert!((ym_y3 - (145.0 / 24.0)).abs() <= 1e-14);

    // Concave parabola with y2 < y1 and ymax > y2: (0, 6), (1, 5), (2, 1) has
    // xmax = 1/6, ymax = 145/24 > y2; only y2 < max(y1, y2) (:576) sets -1.
    let (xm_y1, ym_y1, ierr_y1) =
        find_max_quadratic(0.0, 6.0, 1.0, 5.0, 2.0, 1.0);
    assert_eq!(ierr_y1, -1);
    assert!((xm_y1 - (1.0 / 6.0)).abs() <= 1e-14);
    assert!((ym_y1 - (145.0 / 24.0)).abs() <= 1e-14);

    // Non-monotonic abscissas (0, 1), (3, 10), (1, 8): p(x) = 1 + 9x - 2x^2
    // has xmax = 2.25, ymax = 11.125; only :577 sets ierr = -1.
    let (xm_nm, ym_nm, ierr_nm) =
        find_max_quadratic(0.0, 1.0, 3.0, 10.0, 1.0, 8.0);
    assert_eq!(ierr_nm, -1);
    assert!((xm_nm - 2.25).abs() <= 1e-14);
    assert!((ym_nm - 11.125).abs() <= 1e-14);

    // Collinear points (c = 0): upstream computes without a c >= 0 or
    // finiteness guard; dxmax = -inf, xmax = -inf, ymax = NaN, ierr = 0.
    let (xm_lin, ym_lin, ierr_lin) =
        find_max_quadratic(0.0, 1.0, 1.0, 2.0, 2.0, 3.0);
    assert_eq!(ierr_lin, 0);
    assert!(xm_lin.is_infinite() && xm_lin.is_sign_negative());
    assert_eq!(ym_lin.to_bits(), 0xFFF8_0000_0000_0000);
}

/// Verifies [`dfridr`] and [`integrate`] against upstream `test_integrate.f90`
/// (`simp38` golden integrals of $x$, $\sin x$, and $e^x$).
#[test]
fn test_dfridr_and_integrate_match_upstream_simp38_oracles() {
    // Derivative of sin(x) at x = 1.0 is cos(1.0)
    let x0 = 1.0_f64;
    let (df, err) = dfridr(0.1, &mut |h| spyres_math::sin(x0 + h));
    assert!((df - spyres_math::cos(x0)).abs() <= 1e-12);
    assert!(err <= 1e-11);

    let pi = std::f64::consts::PI;
    let args = [1.0_f64];
    let mut ierr = 0_i32;
    // Upstream test 1: int_0^1 x dx = 0.5
    let i1 = integrate(
        &mut |x, _args, err| {
            *err = 0;
            x
        },
        0.0,
        1.0,
        &args,
        1e-10,
        1e-10,
        10,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!((i1 - 0.5).abs() <= 1e-12);
    // Upstream test 2: int_0^pi sin(x) dx = 2.0
    let i2 = integrate(
        &mut |x, _args, err| {
            *err = 0;
            spyres_math::sin(x)
        },
        0.0,
        pi,
        &args,
        1e-8,
        1e-8,
        10,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!((i2 - 2.0).abs() <= 1e-8);
    // Upstream test 3: int_0^{2*pi} sin(x) dx = 0.0
    let i3 = integrate(
        &mut |x, _args, err| {
            *err = 0;
            spyres_math::sin(x)
        },
        0.0,
        2.0 * pi,
        &args,
        1e-8,
        1e-8,
        10,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!(i3.abs() <= 1e-8);
    // Upstream test 4: int_0^2 exp(x) dx = exp(2) - 1
    let i4 = integrate(
        &mut |x, _args, err| {
            *err = 0;
            spyres_math::exp(x)
        },
        0.0,
        2.0,
        &args,
        1e-8,
        1e-8,
        50,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!((i4 - (spyres_math::exp(2.0_f64) - 1.0)).abs() <= 1e-8);
    // Upstream test 5: int_0^{10} exp(x) dx = exp(10) - 1
    let i5 = integrate(
        &mut |x, _args, err| {
            *err = 0;
            spyres_math::exp(x)
        },
        0.0,
        10.0,
        &args,
        1e-6,
        1e-6,
        50,
        &mut ierr,
    );
    assert_eq!(ierr, 0);
    assert!(
        (i5 - (spyres_math::exp(10.0_f64) - 1.0)).abs()
            <= 1e-6 * (spyres_math::exp(10.0_f64) - 1.0)
    );
}

#[test]
fn test_n1_brent_edge_cases() {
    // #1110: brent_local_min / brent_global_min honor max_tries, machep,
    // degenerate bounds, NaN evaluations, and return (value, x, ierr).
    let (fv, xv, ierr) =
        brent_local_min(0, -1.0, 2.0, 1e-10, 1e-10, &mut |x| x * x);
    assert_eq!(ierr, -1);
    assert!((fv - xv * xv).abs() <= 1e-15);

    let (fv_neg, xv_neg, ierr_neg) =
        brent_local_min(-1, 0.0, 1.0, 1e-10, 1e-10, &mut |x| x + 3.0);
    assert_eq!(ierr_neg, 0);
    let c = 0.5 * (3.0 - 5.0_f64.sqrt());
    assert_eq!(xv_neg.to_bits(), c.to_bits());
    assert_eq!(fv_neg.to_bits(), (c + 3.0).to_bits());

    let (fg_zero, _xg_zero, ierr_gz) = brent_global_min(
        0,
        -1.0,
        2.0,
        0.5,
        2.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| x * x,
    );
    assert_eq!(ierr_gz, -1);
    assert!(fg_zero.is_finite());

    let (fg_deg, xg_deg, ierr_deg) = brent_global_min(
        100,
        3.0,
        1.0,
        2.0,
        10.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| x * x,
    );
    assert_eq!(ierr_deg, 0);
    assert_eq!(xg_deg, 1.0);
    assert_eq!(fg_deg, 1.0);

    let (fl_nan, _xl_nan, ierr_ln) =
        brent_local_min(2, 0.0, 1.0, 1e-8, 1e-8, &mut |_| f64::NAN);
    assert_eq!(ierr_ln, -1);
    assert!(fl_nan.is_nan());

    let (fg_nan_deg, xg_nan_deg, ierr_gnd) = brent_global_min(
        10,
        0.0,
        1.0,
        0.5,
        0.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| if x == 0.0 { f64::NAN } else { 4.0 },
    );
    assert_eq!(ierr_gnd, 0);
    assert_eq!(xg_nan_deg, 0.0);
    assert!(fg_nan_deg.is_nan());

    let (fg_nan_hi, xg_nan_hi, ierr_gnh) = brent_global_min(
        10,
        0.0,
        1.0,
        0.5,
        0.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| if x == 1.0 { f64::NAN } else { 4.0 },
    );
    assert_eq!(ierr_gnh, 0);
    assert_eq!(xg_nan_hi, 0.0);
    assert_eq!(fg_nan_hi, 4.0);

    // #1110: max_tries = i32::MAX must not overflow wrapping_add(1) and skip.
    let (fl_max, xl_max, ierr_max) =
        brent_local_min(i32::MAX, -1.0, 2.0, 1e-10, 1e-10, &mut |x| x * x);
    assert_eq!(ierr_max, 0);
    assert!(xl_max.abs() <= 1e-9);
    assert!(fl_max <= 1e-18);

    let (fg_max, xg_max, ierr_gmax) = brent_global_min(
        i32::MAX,
        -1.0,
        2.0,
        0.5,
        2.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| x * x,
    );
    assert_eq!(ierr_gmax, 0);
    assert!(xg_max.abs() <= 1e-7);
    assert!(fg_max <= 1e-14);
}

#[test]
fn test_n1_integrate_and_simp38_edge_cases() {
    // #1115 + #1491: simp38 ierr exits & integrator sNaN (0x7FF4...) exits.
    const SNAN_BITS: u64 = 0x7FF4_0000_0000_0000;
    for fail_eval in 1..=4 {
        let mut calls = 0;
        let mut ierr = 0;
        let r = simp38(
            &mut |x, _args, err| {
                calls += 1;
                if calls == fail_eval {
                    *err = -fail_eval;
                }
                x + 1.0
            },
            0.0,
            3.0,
            &[],
            &mut ierr,
        );
        assert_eq!(ierr, -fail_eval);
        assert_eq!(calls, fail_eval);
        let expected_partial = match fail_eval {
            1 => 1.0,
            2 => 1.0 + 3.0 * 2.0,
            3 => 1.0 + 3.0 * 2.0 + 3.0 * 3.0,
            4 => 1.0 + 3.0 * 2.0 + 3.0 * 3.0 + 4.0,
            _ => unreachable!(),
        };
        assert_eq!(r, expected_partial);
    }

    let mut ierr = 0;
    let r_bad_steps = integrate(
        &mut |_, _, _| panic!("must not evaluate"),
        0.0,
        1.0,
        &[],
        1e-8,
        1e-8,
        0,
        &mut ierr,
    );
    assert_eq!(ierr, -1);
    assert_eq!(r_bad_steps.to_bits(), SNAN_BITS);

    let r_bad_bounds = integrate(
        &mut |_, _, _| panic!("must not evaluate"),
        2.0,
        1.0,
        &[],
        1e-8,
        1e-8,
        5,
        &mut ierr,
    );
    assert_eq!(ierr, -1);
    assert_eq!(r_bad_bounds.to_bits(), SNAN_BITS);

    let r_val1_err = integrate(
        &mut |_, _, err| {
            *err = -11;
            5.0
        },
        0.0,
        1.0,
        &[],
        1e-8,
        1e-8,
        5,
        &mut ierr,
    );
    assert_eq!(ierr, -11);
    assert_eq!(r_val1_err.to_bits(), SNAN_BITS);

    let mut eval_n = 0;
    let r_val2_err = integrate(
        &mut |_, _, err| {
            eval_n += 1;
            if eval_n > 4 {
                *err = -12;
            }
            1.0
        },
        0.0,
        1.0,
        &[],
        1e-8,
        1e-8,
        5,
        &mut ierr,
    );
    assert_eq!(ierr, -12);
    assert_eq!(r_val2_err.to_bits(), SNAN_BITS);
}

#[test]
fn test_n1_dfridr_and_linear_interp_edge_cases() {
    // #1116: dfridr initializes ans = 0.0 when NaN leaves err = big = 1e50,
    // and shrinks step by sqrt(2) up to 20 columns.
    let mut step_calls = 0usize;
    let (df_nan, err_nan) = dfridr(0.5, &mut |_| {
        step_calls += 1;
        f64::NAN
    });
    assert_eq!(df_nan, 0.0);
    assert_eq!(err_nan, 1.0e50);
    assert_eq!(step_calls, 40);

    // #1125: linear_interp on x1 == x2 computes (y1 + y2) / 2.0 (overflowing
    // unlike f64::midpoint).
    let huge = 1.0e308_f64;
    assert_eq!(linear_interp(2.0, huge, 2.0, huge, 5.0), f64::INFINITY);
    assert_eq!(linear_interp(2.0, 3.0, 2.0, 5.0, 99.0), 4.0);
}

/// Verifies [`brent_safe_zero`], [`brent_local_min`], and [`brent_global_min`]
/// against upstream `test_brent.f90`.
#[test]
fn test_brent_safe_zero_and_minimization_match_analytical_oracles() {
    // Exact root of x - 3*sin(1 - x) = 0 is 0.7480061107481244
    let f = |x: f64| x - 3.0 * spyres_math::sin(1.0 - x);
    let (xz, fz) = brent_safe_zero(
        0.0,
        10.0,
        1e-14,
        1e-14,
        1e-14,
        |x| Ok(f(x)),
        f(0.0),
        f(10.0),
    )
    .unwrap();
    assert!((xz - 0.748_006_110_748_124_4).abs() <= 1e-12);
    assert!(fz.abs() <= 1e-12);

    // Local minimum of (x - 2)^2 - 1 on [-10, 10] at x = 2, f = -1
    let (fm, xm, ierr) =
        brent_local_min(200, -10.0, 10.0, 1e-10, 1e-10, &mut |x| {
            (x - 2.0) * (x - 2.0) - 1.0
        });
    assert_eq!(ierr, 0);
    assert!((xm - 2.0).abs() <= 1e-8);
    assert!((fm - (-1.0)).abs() <= 1e-14);

    // Global minimum on multimodal quartic (x^2 - 4)^2 + 0.2*x on [-3, 3]
    let (fg, xg, ierr) = brent_global_min(
        400,
        -3.0,
        3.0,
        0.5,
        50.0,
        f64::EPSILON,
        1e-8,
        1e-8,
        &mut |x| {
            let u = x * x - 4.0;
            u * u + 0.2 * x
        },
    );
    assert_eq!(ierr, 0);
    assert!(xg < -1.9 && fg < -0.35);
}

/// Verifies [`safe_root_with_brackets`], [`safe_root_with_guess`], and
/// [`safe_root_without_brackets`] against MESA `26.4.1` `num/test/test_output:230-240`.
#[test]
fn test_safe_root_with_brackets_and_guess_match_upstream_golden_values() {
    // Upstream test_root_with_brackets (`test_support.f90:95-127`, `test_output:230`):
    // f(x) = x - 3*sin(1 - x) on [0, 10] with epsx = epsy = 1e-6.
    let f1 = |x: f64| -> Result<(f64, f64), NumError> {
        Ok((
            x - 3.0 * spyres_math::sin(1.0 - x),
            1.0 + 3.0 * spyres_math::cos(1.0 - x),
        ))
    };
    let (root_mesa, _) = safe_root_with_brackets(
        f1,
        0.0,
        10.0,
        f1(0.0).unwrap().0,
        f1(10.0).unwrap().0,
        100,
        1e-6,
        1e-6,
    )
    .unwrap();
    assert!((root_mesa - 7.480_061_088_059_349e-1).abs() <= 1e-14);

    let ((x1, x3), (y1, y3)) = look_for_brackets(5.0, 1.0, f1, 50).unwrap();
    let (root1, res1) =
        safe_root_with_brackets(f1, x1, x3, y1, y3, 50, 1e-12, 1e-12).unwrap();
    assert!((root1 - 0.748_006_110_748_124_4).abs() <= 1e-11);
    assert!(res1.abs() <= 1e-11);

    // Upstream test_root2 (`test_support.f90:142-172`, `test_output:232-236`):
    // f(x) = tanh(x) - 0.4621171572600098, x = -1, dx = 0.1, epsx = epsy = 1e-10
    let f2 = |x: f64| -> Result<(f64, f64), NumError> {
        let t = spyres_math::tanh(x);
        let c = spyres_math::cosh(x);
        Ok((t - 0.462_117_157_260_009_8, 1.0 / (c * c)))
    };
    let ((r2_x1, r2_x3), (r2_y1, r2_y3)) =
        look_for_brackets(-1.0, 0.1, f2, 50).unwrap();
    assert!((r2_x1 - (-1.2)).abs() <= 1e-15);
    assert!((r2_x3 - 2.0).abs() <= 1e-15);
    let (root2_mesa, _) = safe_root_with_brackets(
        f2, r2_x1, r2_x3, r2_y1, r2_y3, 50, 1e-10, 1e-10,
    )
    .unwrap();
    assert!((root2_mesa - 5.000_000_000_000_001e-1).abs() <= 1e-14);

    // Upstream test_root3 (`test_support.f90:174-209`, `test_output:239-240`):
    let (root3_first, _) =
        safe_root_without_brackets(f2, 0.1, 0.1, 10, 50, 1e-10, 1e-10).unwrap();
    assert!((root3_first - 4.999_999_999_999_936e-1).abs() <= 1e-14);

    let (root3_second, _) =
        safe_root_without_brackets(f2, -1.0, 0.1, 10, 50, 1e-10, 1e-10)
            .unwrap();
    assert!((root3_second - 5.000_000_000_000_038e-1).abs() <= 1e-14);

    let (root_explicit, _) = safe_root_with_guess(
        f2,
        0.1,
        0.2,
        Some(-1.0),
        Some(2.0),
        Some(f2(-1.0).unwrap().0),
        Some(f2(2.0).unwrap().0),
        5,
        50,
        1e-12,
        1e-12,
    )
    .unwrap();
    assert!((root_explicit - 0.5).abs() <= 1e-10);
}

/// Verifies [`safe_root_dual`] implicit differentiation on
/// $f(x, p_0, p_1) = p_0 x^3 + x - p_1 = 0$, where
/// $\partial x^*/\partial p_0 = -(x^*)^3 / (3 p_0 (x^*)^2 + 1)$ and
/// $\partial x^*/\partial p_1 = 1 / (3 p_0 (x^*)^2 + 1)$.
#[test]
fn test_safe_root_dual_matches_implicit_function_theorem_derivatives() {
    let p0 = 2.0_f64;
    let p1 = 5.0_f64;
    let p0_dual = DualOrder1::<2>::independent(p0, 0);
    let p1_dual = DualOrder1::<2>::independent(p1, 1);

    let root_dual = safe_root_dual(
        |x| Ok((p0 * x * x * x + x - p1, 3.0 * p0 * x * x + 1.0)),
        |x_star| {
            let xd = DualOrder1::<2>::constant(x_star);
            p0_dual * xd * xd * xd + xd - p1_dual
        },
        0.0,
        3.0,
        1e-14,
        1e-14,
    )
    .unwrap();

    let xs = root_dual.val;
    assert!((p0 * spyres_math::pow3(xs) + xs - p1).abs() <= 1e-13);
    let denom = 3.0 * p0 * xs * xs + 1.0;
    let exact_dp0 = -(spyres_math::pow3(xs)) / denom;
    let exact_dp1 = 1.0 / denom;
    assert!((root_dual.d1[0] - exact_dp0).abs() <= 1e-12);
    assert!((root_dual.d1[1] - exact_dp1).abs() <= 1e-12);
}

/// Settings of one `NM_simplex` run in `num/test/src/test_simplex.f90`
/// (`test1_simplex`): `x_atol = x_rtol = x_tol`, `iter_max = 1000`.
#[derive(Clone, Copy)]
struct NmCfg {
    iter_max: i32,
    max_evals: usize,
    x_tol: f64,
    enforce_bounds: bool,
    adaptive_random_search: bool,
    seed: i32,
    centroid_weight_power: f64,
}

impl Default for NmCfg {
    fn default() -> Self {
        Self {
            iter_max: 1000,
            max_evals: 10_000,
            x_tol: 1e-10,
            enforce_bounds: false,
            adaptive_random_search: false,
            seed: 1_074_698_122,
            centroid_weight_power: 0.0,
        }
    }
}

struct NmRes {
    x_min: Vec<f64>,
    f_min: f64,
    num_iters: i32,
}

/// Runs `do_simplex` as `test1_simplex` does and returns `x_final` and
/// `f_final`; `f_final` is unset upstream when `ierr /= 0`, an error here.
fn nm_run<F: FnMut(&[f64]) -> Result<f64, NumError>>(
    n: usize,
    x_lower: &[f64],
    x_upper: &[f64],
    x_first: &[f64],
    cfg: &NmCfg,
    mut f: F,
) -> Result<NmRes, NumError> {
    let setup = SimplexSetup {
        n,
        x_lower,
        x_upper,
        x_first,
        start_from_given_simplex_and_f: false,
        x_atol: cfg.x_tol,
        x_rtol: cfg.x_tol,
        iter_max: cfg.iter_max,
        fcn_calls_max: i32::try_from(cfg.max_evals).expect("fits"),
        centroid_weight_power: cfg.centroid_weight_power,
        enforce_bounds: cfg.enforce_bounds,
        adaptive_random_search: cfg.adaptive_random_search,
        alpha: 1.0,
        beta: 2.0,
        gamma: 0.5,
        delta: 0.5,
    };
    let mut x_final = vec![0.0_f64; n];
    let mut simplex = vec![0.0_f64; n * (n + 1)];
    let mut fv = vec![0.0_f64; n + 1];
    let mut seed = cfg.seed;
    let mut err: Option<NumError> = None;
    let mut fcn = |_n: usize, x: &[f64], _op: i32, ierr: &mut i32| -> f64 {
        *ierr = 0;
        match f(&x[..n]) {
            Ok(v) => v,
            Err(e) => {
                err = Some(e);
                *ierr = -1;
                1.0e99
            }
        }
    };
    let res = do_simplex(
        &setup,
        &mut x_final,
        &mut simplex,
        &mut fv,
        &mut seed,
        &mut fcn,
    )?;
    if let Some(e) = err {
        return Err(e);
    }
    Ok(NmRes {
        x_min: x_final,
        f_min: res.f_final()?,
        num_iters: res.num_iters,
    })
}

/// Verifies `do_simplex` on the 2D Rosenbrock banana function and checks
/// [`r8_uniform_01`], [`i4_uniform`], and [`perm_uniform`].
#[test]
fn test_nm_simplex_and_park_miller_prng_match_upstream_oracles() {
    let mut seed = 12_345_i32;
    let u = r8_uniform_01(&mut seed).expect("nonzero seed");
    assert!((0.0..1.0).contains(&u));
    let k = i4_uniform(1, 10, &mut seed).expect("nonzero seed");
    assert!((1..=10).contains(&k));
    let mut p = [0_i32; 6];
    perm_uniform(6, 1, &mut seed, &mut p).expect("nonzero seed");
    p.sort_unstable();
    assert_eq!(p, [1, 2, 3, 4, 5, 6]);

    // Minimize 2D Rosenbrock banana f(x, y) = (1 - x)^2 + 100*(y - x^2)^2
    let cfg = NmCfg {
        max_evals: 2_000,
        ..NmCfg::default()
    };
    let res = nm_run(2, &[-2.0, -2.0], &[2.0, 2.0], &[-0.5, 0.8], &cfg, |x| {
        let t1 = 1.0 - x[0];
        let t2 = x[1] - x[0] * x[0];
        Ok(t1 * t1 + 100.0 * t2 * t2)
    })
    .unwrap();
    assert!((res.x_min[0] - 1.0).abs() <= 1e-4);
    assert!((res.x_min[1] - 1.0).abs() <= 1e-4);
    assert!(res.f_min <= 1e-8);
}

/// Evaluates Fletcher (`1965`) Chebyquad objective used in `test_newuoa.f90`
/// and `test_bobyqa.f90`.
fn chebyquad(x: &[f64]) -> Result<f64, NumError> {
    let n = x.len();
    let mut y = vec![vec![0.0_f64; n]; n + 2];
    for j in 0..n {
        y[0][j] = 1.0;
        y[1][j] = 2.0 * x[j] - 1.0;
    }
    for i in 1..n {
        for j in 0..n {
            y[i + 1][j] = 2.0 * y[1][j] * y[i][j] - y[i - 1][j];
        }
    }
    let mut f = 0.0_f64;
    let mut iw = 1_i32;
    for i in 1..=(n + 1) {
        let mut s: f64 = y[i - 1].iter().sum::<f64>() / (n as f64);
        if iw > 0 {
            let ii = i as f64;
            s += 1.0 / (ii * ii - 2.0 * ii);
        }
        iw = -iw;
        f += s * s;
    }
    Ok(f)
}

/// Verifies [`newuoa`] and [`bobyqa`] on upstream `do_test_newuoa` and
/// `do_test_bobyqa` (`N = 2, 4, 6`, `NPT = 2*N + 1`, `num/test/test_output:123-130`).
#[test]
fn test_newuoa_and_bobyqa_match_upstream_chebyquad_suite() {
    for n in [2usize, 4, 6] {
        let npt = 2 * n + 1;
        let x0: Vec<f64> =
            (1..=n).map(|i| (i as f64) / ((n + 1) as f64)).collect();
        let rhobeg = 0.2 * x0[0];
        let mut x_new = x0.clone();
        let res_new =
            newuoa(n, npt, &mut x_new, rhobeg, 1e-6, 5_000, 1e99, chebyquad)
                .unwrap();
        assert!(
            res_new.f_min.abs() <= 1e-10,
            "newuoa N={n} f={}",
            res_new.f_min
        );

        let mut x_bob = x0.clone();
        let xl = vec![-1.0_f64; n];
        let xu = vec![1.0_f64; n];
        let res_bob = bobyqa_port(
            n, npt, &mut x_bob, &xl, &xu, rhobeg, 1e-6, 5_000, 1e99, chebyquad,
        )
        .unwrap();
        assert!(
            res_bob.f_min.abs() <= 1e-10,
            "bobyqa N={n} f={}",
            res_bob.f_min
        );
    }
}

/// Verifies `do_simplex` on all 6 benchmark functions (`FR4`, `ER`, `WD`,
/// `BLE`, `PS`, `TR`) from `num/test/src/test_simplex.f90` (`num/test/test_output:131-149`).
#[test]
#[allow(clippy::too_many_lines)]
fn test_nm_simplex_matches_all_six_upstream_benchmarks() {
    let base = NmCfg {
        enforce_bounds: true,
        adaptive_random_search: true,
        seed: 1_074_698_122,
        centroid_weight_power: 1.0,
        ..NmCfg::default()
    };
    let fr4_cfg = NmCfg {
        enforce_bounds: false,
        ..base
    };
    let r_fr4 = nm_run(
        4,
        &[-2.0; 4],
        &[6.0; 4],
        &[0.5, -2.0, 0.5, -2.0],
        &fr4_cfg,
        |x| {
            let mut s = 0.0;
            for i in 0..2 {
                let (x1, x2) = (x[2 * i], x[2 * i + 1]);
                let t1 = -13.0 + x1 + ((5.0 - x2) * x2 - 2.0) * x2;
                let t2 = -29.0 + x1 + ((1.0 + x2) * x2 - 14.0) * x2;
                s += t1 * t1 + t2 * t2;
            }
            Ok(s)
        },
    )
    .unwrap();
    assert!(r_fr4.f_min < 1e-10);

    let r_er = nm_run(4, &[-2.0; 4], &[5.0; 4], &[3.0; 4], &base, |x| {
        Ok((0..3)
            .map(|i| {
                100.0 * spyres_math::pow2(x[i + 1] - x[i] * x[i])
                    + spyres_math::pow2(1.0 - x[i])
            })
            .sum())
    })
    .unwrap();
    assert!(r_er.f_min < 1e-10);

    let r_wd = nm_run(
        4,
        &[-4.0, -2.0, -4.0, -2.0],
        &[2.0; 4],
        &[-3.0, -1.0, -3.0, -1.0],
        &base,
        |x| {
            Ok(100.0 * spyres_math::pow2(x[1] - x[0] * x[0])
                + spyres_math::pow2(1.0 - x[0])
                + 90.0 * spyres_math::pow2(x[3] - x[2] * x[2])
                + spyres_math::pow2(1.0 - x[2])
                + 100.0 * spyres_math::pow2(x[1] + x[3] - 2.0)
                + spyres_math::pow2(x[1] - x[3]) / 10.0_f64.sqrt())
        },
    )
    .unwrap();
    assert!(r_wd.f_min < 1e-10);

    let r_ble = nm_run(4, &[-2.0; 4], &[5.0; 4], &[3.0; 4], &base, |x| {
        Ok((0..2)
            .map(|i| {
                let (u, v) = (x[2 * i], x[2 * i + 1]);
                spyres_math::pow2(1.5 - u * (1.0 - v))
                    + spyres_math::pow2(2.25 - u * (1.0 - v * v))
                    + spyres_math::pow2(2.625 - u * (1.0 - v * v * v))
            })
            .sum())
    })
    .unwrap();
    assert!(r_ble.f_min < 1e-10);

    let r_ps = nm_run(
        4,
        &[-1.0; 4],
        &[3.0; 4],
        &[3.0, -1.0, 0.0, 1.0],
        &base,
        |x| {
            Ok(spyres_math::pow2(x[0] + 10.0 * x[1])
                + 5.0 * spyres_math::pow2(x[2] - x[3])
                + spyres_math::pow4(x[1] - 2.0 * x[2])
                + 10.0 * spyres_math::pow4(x[0] - x[3]))
        },
    )
    .unwrap();
    assert!(r_ps.f_min < 1e-10);

    let r_tr = nm_run(4, &[-0.1; 4], &[0.1; 4], &[0.01; 4], &base, |x| {
        let sc: f64 = x.iter().map(|&v| spyres_math::cos(v)).sum();
        Ok((0..4)
            .map(|i| {
                spyres_math::pow2(
                    4.0 - sc
                        + ((i + 1) as f64) * (1.0 - spyres_math::cos(x[i]))
                        - spyres_math::sin(x[i]),
                )
            })
            .sum())
    })
    .unwrap();
    assert!(r_tr.f_min < 1e-10);
}

fn verify_global_min_h01_to_h05(machep: f64, e: f64) {
    for m in [0.0, 100.0] {
        let (fx, x, ierr) = brent_global_min(
            10_000,
            7.0,
            9.0,
            8.0,
            m,
            machep,
            e,
            e,
            &mut |x| 2.0 - x,
        );
        assert_eq!(ierr, 0);
        assert!((x - 9.0).abs() <= 1e-6 && (fx - (-7.0)).abs() <= 1e-6);
    }
    for m in [2.0, 2.1] {
        let (fx, x, ierr) = brent_global_min(
            10_000,
            -1.0,
            2.0,
            0.5,
            m,
            machep,
            e,
            e,
            &mut |x| x * x,
        );
        assert_eq!(ierr, 0);
        assert!(x.abs() <= 1e-6 && fx.abs() <= 1e-12);
    }
    for m in [14.0, 28.0] {
        let (fx, x, ierr) = brent_global_min(
            10_000,
            -0.5,
            2.0,
            0.75,
            m,
            machep,
            e,
            e,
            &mut |x| x * x * (x + 1.0),
        );
        assert_eq!(ierr, 0);
        assert!(x.abs() <= 1e-5 && fx.abs() <= 1e-10);
    }
    let (fx4, x4, ierr4) = brent_global_min(
        10_000,
        -10.0,
        10.0,
        0.0,
        72.0,
        machep,
        e,
        e,
        &mut |x| (x + spyres_math::sin(x)) * spyres_math::exp(-x * x),
    );
    assert_eq!(ierr4, 0);
    assert!((x4 - (-0.679_578_66)).abs() <= 1e-5 && fx4 < -0.824);
    let (fx5, x5, ierr5) = brent_global_min(
        10_000,
        -10.0,
        10.0,
        0.0,
        72.0,
        machep,
        e,
        e,
        &mut |x| (x - spyres_math::sin(x)) * spyres_math::exp(-x * x),
    );
    assert_eq!(ierr5, 0);
    assert!(
        (x5 - (-0.679_578_66)).abs() <= 2.0 && fx5 < -0.05,
        "x5={x5}, fx5={fx5}"
    );
}

fn verify_local_min_g01_to_g05(eps: f64) {
    let (fg1, xg1, ig1) = brent_local_min(
        10_000,
        0.0,
        std::f64::consts::PI,
        eps,
        eps,
        &mut |x| spyres_math::pow2(x - 2.0) + 1.0,
    );
    assert_eq!(ig1, 0);
    assert!((xg1 - 2.0).abs() <= 1e-6 && (fg1 - 1.0).abs() <= 1e-12);
    let (_fg2, xg2, ig2) =
        brent_local_min(10_000, 0.0, 1.0, eps, eps, &mut |x| {
            x * x + spyres_math::exp(-x)
        });
    assert_eq!(ig2, 0);
    assert!((2.0 * xg2 - spyres_math::exp(-xg2)).abs() <= 1e-6);
    let (_fg3, xg3, ig3) =
        brent_local_min(10_000, -2.0, 2.0, eps, eps, &mut |x| {
            ((x * x + 2.0) * x + 1.0) * x + 3.0
        });
    assert_eq!(ig3, 0);
    assert!((4.0 * spyres_math::pow3(xg3) + 4.0 * xg3 + 1.0).abs() <= 1e-6);
    let (_fg4, xg4, ig4) =
        brent_local_min(10_000, 1e-4, 1.0, eps, eps, &mut |x| {
            spyres_math::exp(x) + 0.01 / x
        });
    assert_eq!(ig4, 0);
    assert!((spyres_math::exp(xg4) - 0.01 / (xg4 * xg4)).abs() <= 1e-5);
    let (_fg5, xg5, ig5) =
        brent_local_min(10_000, 2e-4, 2.0, eps, eps, &mut |x| {
            spyres_math::exp(x) - 2.0 * x + 0.01 / x - 1e-6 / (x * x)
        });
    assert_eq!(ig5, 0);
    assert!(xg5 > 0.05 && xg5 < 1.0);
}

/// Verifies [`brent_global_min`], [`brent_local_min`], and
/// [`brent_safe_zero`] across all 10 minimization functions (`h_01..h_05`,
/// `g_01..g_05`) and 5 root functions (`f_01..f_05`) from
/// `num/test/src/test_brent.f90` (`num/test/test_output:150-206`).
#[test]
fn test_brent_all_ten_minimization_and_five_root_functions() {
    let machep = f64::EPSILON;
    let e = machep.sqrt();
    verify_global_min_h01_to_h05(machep, e);
    verify_local_min_g01_to_g05(10.0 * e);

    let root_cases: [(f64, f64, fn(f64) -> f64); 5] = [
        (1.0, 2.0, |x| spyres_math::sin(x) - 0.5 * x),
        (0.0, 1.0, |x| 2.0 * x - spyres_math::exp(-x)),
        (-1.0, 0.5, |x| x * spyres_math::exp(-x)),
        (1e-4, 20.0, |x| spyres_math::exp(x) - 0.01 / (x * x)),
        (-5.0, 2.0, |x| (x + 3.0) * (x - 1.0) * (x - 1.0)),
    ];
    for (a, b, f) in root_cases {
        let (_z, fz) = brent_safe_zero(
            a,
            b,
            machep,
            machep,
            0.0,
            |x| Ok(f(x)),
            f(a),
            f(b),
        )
        .unwrap();
        assert!(fz.abs() < 1e-14);
    }
}

/// Verifies `do_simplex` honors `iter_max` separately from `fcn_calls_max`
/// (`mod_simplex.f90:127`) and leaves `x_first` unclamped when
/// `enforce_bounds == false` (`mod_simplex.f90:218-236`).
#[test]
fn test_nm_simplex_respects_max_iters_and_unclamped_initial_vertex() {
    let mut visited: Vec<[f64; 2]> = Vec::new();
    let cfg = NmCfg {
        iter_max: 2,
        max_evals: 5,
        enforce_bounds: false,
        ..NmCfg::default()
    };
    let res =
        nm_run(2, &[1.24, 1.50], &[1.32, 1.90], &[1.00, 1.70], &cfg, |x| {
            visited.push([x[0], x[1]]);
            let d0 = x[0] - 0.98;
            let d1 = x[1] - 1.80;
            Ok(d0 * d0 + d1 * d1)
        })
        .expect("do_simplex succeeds");
    // Initial simplex vertices match mod_simplex.f90:218-236 without clamping:
    // x_first = (1.00, 1.70), +0.25*(1.32-1.24)=+0.02, +0.25*(1.90-1.50)=+0.10.
    assert!((visited[0][0] - 1.00).abs() < 1e-15);
    assert!((visited[0][1] - 1.70).abs() < 1e-15);
    assert!((visited[1][0] - 1.02).abs() < 1e-15);
    assert!((visited[1][1] - 1.70).abs() < 1e-15);
    assert!((visited[2][0] - 1.00).abs() < 1e-15);
    assert!((visited[2][1] - 1.80).abs() < 1e-15);
    // Iteration loop stops after 2 revisions (num_iters == 3 > max_iters == 2).
    assert!(res.num_iters <= 3);
    assert!(res.f_min < 1e-12);
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(100))]

    /// Verifies that [`brent_safe_zero`] and [`safe_root_with_brackets`] agree
    /// to machine precision on cubic polynomials $x^3 + a x - b = 0$ with
    /// $a > 0$.
    #[test]
    fn prop_brent_and_safe_root_agree_on_monotonic_cubics(
        a in 0.5_f64..5.0_f64,
        b in -10.0_f64..10.0_f64,
    ) {
        let f = |x: f64| x * x * x + a * x - b;
        let df = |x: f64| 3.0 * x * x + a;
        let (xb, fb) = brent_safe_zero(
            -5.0,
            5.0,
            1e-13,
            1e-13,
            1e-13,
            |x| Ok(f(x)),
            f(-5.0),
            f(5.0),
        )
        .unwrap();
        let (xs, fs) = safe_root_with_brackets(
            |x| Ok((f(x), df(x))),
            -5.0,
            5.0,
            f(-5.0),
            f(5.0),
            200,
            1e-13,
            1e-13,
        )
        .unwrap();
        prop_assert!((xb - xs).abs() <= 1e-11);
        prop_assert!(fb.abs() <= 1e-11 && fs.abs() <= 1e-11);
    }
}
