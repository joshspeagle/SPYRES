//! Integration, autodiff, and property tests for `spyres-interp1d`.
//!
//! Validates Safe Rust 1D spline builders (`interp_pm`, `interp_m3a`,
//! `interp_m3b`, `interp_m3q`, `interp_4pt_pm`), evaluators (`interp_values`,
//! `interp_value_and_slope`, `interp_values_and_slopes`), definite integrator
//! (`integrate_values`), and Lagrangian remeshing stencils (`interp_3_to_1`,
//! `interp_3_to_2`, `interp_4_to_1`) against pinned upstream MESA golden
//! baselines (`test1`, `test2`, `test3`, `test_4pt`, `test_3_to_2`) and
//! `DualOrder1` forward-mode automatic differentiation.

#![allow(
    clippy::approx_constant,
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use proptest::prelude::*;
use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_interp1d::{
    integrate_values, interp_3_to_1, interp_3_to_2, interp_4_to_1,
    interp_4pt_pm, interp_m3a, interp_m3b, interp_m3q, interp_pm,
    interp_pm_slopes_only, interp_value_and_slope, interp_values,
    interp_values_and_slopes, interp_values_autodiff, interpolate_vector_pm,
    interpolate_vector_pm_autodiff, Interp1dError,
};
use spyres_testing::assert_values_match;
use std::f64::consts::PI;

/// Asserts that scalar `actual` matches `expected` within `rtol = 1e-12` and
/// `atol = 1e-14`.
fn assert_close(actual: f64, expected: f64, ctx: &str) {
    assert_values_match(&[actual], &[expected], 1.0e-12, 1.0e-14, ctx)
        .expect(ctx);
}

/// Asserts that slice `actual` matches `expected` element-wise within
/// `rtol = 1e-12` and `atol = 1e-14`.
fn assert_allclose(actual: &[f64], expected: &[f64], ctx: &str) {
    assert_values_match(actual, expected, 1.0e-12, 1.0e-14, ctx).expect(ctx);
}

/// Upstream MESA 100-point test vector `u` (`test_interp_1d.f90`).
/// Represents a smooth bell-shaped profile used by `test1` (`interp_m3q`) and
/// `test3` (`interp_pm`).
#[rustfmt::skip]
const TEST_U: [f64; 100] = [
    0.3691382918814334, 0.3695899829574669, 0.3699633032242006,
    0.3709860746618878, 0.3724175838188959, 0.3742482756438662,
    0.3764768199547272, 0.3790910321656262, 0.3820871425096383,
    0.3854500131142883, 0.3891727128876379, 0.3932377816410259,
    0.3976355585696444, 0.4023461172079230, 0.4073570798427897,
    0.4126461990878889, 0.4181985492965749, 0.4239897218739848,
    0.4300024071530404, 0.4362102270543894, 0.4425936978527515,
    0.4491247203356548, 0.4557819260544076, 0.4625358769752868,
    0.4693638888826394, 0.4762362700345437, 0.4831315999154387,
    0.4900124769496845, 0.4968509249135122, 0.5036231656397859,
    0.5102978108992456, 0.5168503329341820, 0.5232493058916751,
    0.5294708374154181, 0.5354843215442489, 0.5412671682413143,
    0.5467901937111218, 0.5520326792853251, 0.5569674077513700,
    0.5615760727117703, 0.5658339305000317, 0.5697255981615711,
    0.5732292848999179, 0.5763330504836860, 0.5790185013283228,
    0.5812774415045446, 0.5830949206727917, 0.5844671751637984,
    0.5853828024764719, 0.5858432670435806, 0.5858432670435451,
    0.5853828024764413, 0.5844671751637710, 0.5830949206727681,
    0.5812774415045240, 0.5790185013283052, 0.5763330504836706,
    0.5732292848999045, 0.5697255981615594, 0.5658339305000216,
    0.5615760727117616, 0.5569674077513626, 0.5520326792853185,
    0.5467901937111161, 0.5412671682413093, 0.5354843215442447,
    0.5294708374154145, 0.5232493058916718, 0.5168503329341793,
    0.5102978108992431, 0.5036231656397836, 0.4968509249135103,
    0.4900124769496828, 0.4831315999154373, 0.4762362700345427,
    0.4693638888826384, 0.4625358769752859, 0.4557819260544067,
    0.4491247203356541, 0.4425936978527509, 0.4362102270543888,
    0.4300024071530398, 0.4239897218739841, 0.4181985492965744,
    0.4126461990878886, 0.4073570798427895, 0.4023461172079228,
    0.3976355585696443, 0.3932377816410258, 0.3891727128876379,
    0.3854500131142883, 0.3820871425096385, 0.3790910321656264,
    0.3764768199547278, 0.3742482756438669, 0.3724175838188968,
    0.3709860746618888, 0.3699633032242018, 0.3695899829574566,
    0.3691382918814347,
];

/// Verifies Huynh (1993) quartic MP cubic against upstream MESA `test1` on
/// both strictly increasing and strictly decreasing grids.
#[test]
fn test_upstream_mesa_test1_m3q_matches_golden_output() {
    let dx = 0.594059405940594_f64;
    for increasing in [true, false] {
        let sign = if increasing { 1.0 } else { -1.0 };
        let init_xs: Vec<f64> =
            (0..100).map(|i| sign * dx * (i as f64)).collect();
        let coeffs = interp_m3q(&init_xs, &TEST_U).unwrap();

        // Check first three knot derivatives f'(x_0), f'(x_1), f'(x_2).
        assert_close(coeffs[0][1], sign * 6.2842244900173001e-4, "m3q f(2,1)");
        assert_close(coeffs[1][1], sign * 6.6140349791541427e-4, "m3q f(2,2)");
        assert_close(coeffs[2][1], sign * 1.1067133492894063e-3, "m3q f(2,3)");

        // Check evaluated values at the 4 upstream query abscissas.
        let xs = [sign * 10.0, sign * 10.4, sign * 10.8, sign * 11.0];
        let vals = interp_values(&init_xs, &coeffs, &xs).unwrap();
        let expected = [
            4.2300860237857557e-1,
            4.2701010015389296e-1,
            4.3110602983550195e-1,
            4.3318662265017888e-1,
        ];
        assert_allclose(&vals, &expected, "m3q interp_values");
    }
}

/// Verifies `interp_m3q` and `integrate_values` against the `test2 T` and
/// `test2 F` blocks of upstream MESA `26.4.1` `interp_1d/test/test_output`.
/// On the decreasing grid upstream does not subtract the lower sub-interval
/// (`interp_1d/private/interp_1d_misc.f90:97`); this is reproduced (#218).
#[test]
fn test_upstream_mesa_test2_sin_and_integral_match_golden_output() {
    let n = 43usize;
    let dx = 1.0 / ((n - 1) as f64);
    for increasing in [true, false] {
        let sign = if increasing { 1.0 } else { -1.0 };
        let init_xs: Vec<f64> =
            (0..n).map(|i| sign * 4.0 * dx * (i as f64)).collect();
        let u: Vec<f64> =
            init_xs.iter().map(|&x| spyres_math::sin(x)).collect();
        let coeffs = interp_m3q(&init_xs, &u).unwrap();

        let xs = [
            0.0,
            sign * PI / 4.0,
            sign * PI / 3.0,
            sign * PI / 2.0,
            sign * 2.0 * PI / 3.0,
            sign * 3.0 * PI / 4.0,
            sign * 19.0 * PI / 20.0,
        ];
        let vals = interp_values(&init_xs, &coeffs, &xs).unwrap();
        let expected_vals = [
            0.0,
            sign * 7.0710667730056076e-1,
            sign * 8.6602540429696606e-1,
            sign * 9.9999978275888857e-1,
            sign * 8.6602540242370141e-1,
            sign * 7.0710667151355655e-1,
            sign * 1.5643445870792264e-1,
        ];
        assert_allclose(&vals, &expected_vals, "test2 sin vals");

        let integrals = integrate_values(&init_xs, &coeffs, &xs).unwrap();
        let expected_integrals = if increasing {
            // interp_1d/test/test_output, block `test2 T`.
            [
                0.0,
                2.9288520516627042e-1,
                2.0710675623584285e-1,
                4.9999994192722058e-1,
                4.9999994167149031e-1,
                2.0710675639571818e-1,
                2.8058152844437595e-1,
            ]
        } else {
            // interp_1d/test/test_output, block `test2 F`.
            [
                0.0,
                2.9288520516627042e-1,
                2.2352243926395926e-1,
                5.7974467155565013e-1,
                5.4696945190299473e-1,
                2.9095991000708077e-1,
                3.3213283703072322e-1,
            ]
        };
        assert_allclose(&integrals, &expected_integrals, "test2 sin integrals");
    }
}

/// Verifies Steffen (1990) `interp_pm` and `interp_pm_slopes_only` against
/// upstream MESA `test3` and `test3_min`.
#[test]
fn test_upstream_mesa_test3_and_min_pm_match_golden_output() {
    let dx = 0.594059405940594_f64;
    for increasing in [true, false] {
        let sign = if increasing { 1.0 } else { -1.0 };
        let init_xs: Vec<f64> =
            (0..100).map(|i| sign * dx * (i as f64)).collect();
        let coeffs = interp_pm(&init_xs, &TEST_U).unwrap();

        assert_close(coeffs[0][1], sign * 8.2630874248383526e-4, "pm f(2,1)");
        assert_close(coeffs[1][1], sign * 6.9438454682909843e-4, "pm f(2,2)");
        assert_close(coeffs[2][1], sign * 1.1750438512209234e-3, "pm f(2,3)");

        let xs = [sign * 10.0, sign * 10.4, sign * 10.8];
        let vals = interp_values(&init_xs, &coeffs, &xs).unwrap();
        let expected = [
            4.2300894327454436e-1,
            4.2701013523153308e-1,
            4.3110567262196459e-1,
        ];
        assert_allclose(&vals, &expected, "pm interp_values");

        // Confirm slopes-only variant matches c1 and zeroes c2 and c3.
        let slopes_only = interp_pm_slopes_only(&init_xs, &TEST_U).unwrap();
        assert_close(slopes_only[0][1], coeffs[0][1], "slopes_only[0]");
        assert_close(slopes_only[2][1], coeffs[2][1], "slopes_only[2]");
        assert_eq!(slopes_only[0][2], 0.0);
    }
}

/// Verifies 4-point local Steffen interpolation (`interp_4pt_pm`) and mesh
/// remeshing helpers (`interp_3_to_2`, `interp_3_to_1`, `interp_4_to_1`).
#[test]
fn test_upstream_mesa_4pt_and_3_to_2_match_golden_output() {
    let x_full = [
        PI / 4.0,
        PI / 3.0,
        PI / 2.0,
        2.0 * PI / 3.0,
        3.0 * PI / 4.0,
        19.0 * PI / 20.0,
    ];
    let y_full = x_full.map(spyres_math::sin);
    let x4 = [x_full[1], x_full[2], x_full[3], x_full[4]];
    let y4 = [y_full[1], y_full[2], y_full[3], y_full[4]];
    let a = interp_4pt_pm(&x4, &y4).unwrap();
    let dx = 0.5 * (x_full[3] - x_full[2]);
    let result = y_full[2] + dx * (a[0] + dx * (a[1] + dx * a[2]));
    assert_close(result, 9.6508141383418289e-1, "test_4pt");

    // Compare against upstream MESA `test_3_to_2` golden outputs.
    let (nf00, nfp1) = interp_3_to_2(
        2.0114947208182310e-3,
        2.0097307373083619e-3,
        1.5784933404892154e-3,
        1.3270582904786616e-3,
        1.8984458478374221e30,
        1.4579738233866260e30,
        1.1136297079131214e30,
    )
    .unwrap();
    assert_close(nf00, 1.5446941380706298e30, "nf00");
    assert_close(nfp1, 1.2929705208875774e30, "nfp1");

    let nf_single = interp_3_to_1(
        2.0114947208182310e-3,
        2.0097307373083619e-3,
        1.5784933404892154e-3,
        1.8984458478374221e30,
        1.4579738233866260e30,
        1.1136297079131214e30,
    )
    .unwrap();
    assert_close(nf_single, nf00, "interp_3_to_1");

    let nf4 = interp_4_to_1(1.0, 1.0, 1.0, 1.5, 0.0, 1.0, 8.0, 27.0).unwrap();
    let direct = interpolate_vector_pm(
        &[0.0, 1.0, 2.0, 3.0],
        &[0.0, 1.0, 8.0, 27.0],
        &[1.5],
    )
    .unwrap()[0];
    assert_close(nf4, direct, "interp_4_to_1");
}

/// Verifies `interpolate_vector_pm_autodiff` partials with respect to both the
/// query coordinate `x` and a scaling parameter `scale` on `y`.
#[test]
fn test_autodiff_interp_pm_matches_analytic_slope_and_parameter_derivative() {
    let x_vals = [0.0, 1.0, 2.0, 3.0, 4.0];
    let scale = AutoDiffReal2VarOrder1::independent(2.5, 1);
    let x_ad: Vec<AutoDiffReal2VarOrder1> = x_vals
        .iter()
        .map(|&xv| AutoDiffReal2VarOrder1::constant(xv))
        .collect();
    let y_ad: Vec<AutoDiffReal2VarOrder1> =
        x_vals.iter().map(|&xv| scale * (xv * xv + 1.0)).collect();
    let x_query = [AutoDiffReal2VarOrder1::independent(1.6, 0)];
    let res = interpolate_vector_pm_autodiff(&x_ad, &y_ad, &x_query).unwrap();

    let y_f64: Vec<f64> =
        x_vals.iter().map(|&xv| 2.5 * (xv * xv + 1.0)).collect();
    let coeffs_f64 = interp_pm(&x_vals, &y_f64).unwrap();
    let (val_ref, slope_ref) =
        interp_value_and_slope(&x_vals, &coeffs_f64, 1.6).unwrap();

    assert_close(res[0].val, val_ref, "autodiff val");
    assert_close(res[0].d1[0], slope_ref, "autodiff d/dx");
    assert_close(res[0].d1[1], val_ref / 2.5, "autodiff d/dscale");
}

proptest! {
    /// Property test: Steffen (1990) `interp_pm` stays within
    /// `[min(y_i, y_{i+1}), max(y_i, y_{i+1})]` on every subinterval.
    #[test]
    fn prop_interp_pm_preserves_monotonicity_on_subintervals(
        y0 in -100.0_f64..100.0,
        y1 in -100.0_f64..100.0,
        y2 in -100.0_f64..100.0,
        y3 in -100.0_f64..100.0,
        y4 in -100.0_f64..100.0,
        t in 0.0_f64..=1.0,
    ) {
        let x = [0.0, 1.0, 2.5, 3.2, 5.0];
        let y = [y0, y1, y2, y3, y4];
        let coeffs = interp_pm(&x, &y).unwrap();
        for i in 0..4 {
            let xq = x[i] + t * (x[i + 1] - x[i]);
            let (val, _) = interp_value_and_slope(&x, &coeffs, xq).unwrap();
            let lo = y[i].min(y[i + 1]) - 1e-12;
            let hi = y[i].max(y[i + 1]) + 1e-12;
            prop_assert!(val >= lo && val <= hi);
        }
    }

    /// Property test: all 1D spline builders (`interp_pm`, `interp_m3a`,
    /// `interp_m3b`, `interp_m3q`) reproduce linear functions and their slopes.
    #[test]
    fn prop_m3a_m3b_m3q_reproduce_linear_functions_exactly(
        slope in -50.0_f64..50.0,
        intercept in -50.0_f64..50.0,
        xq in 0.0_f64..4.0,
    ) {
        let x = [0.0, 0.8, 1.9, 3.1, 4.0];
        let y = x.map(|xv| slope * xv + intercept);
        for builder in [interp_pm, interp_m3a, interp_m3b, interp_m3q] {
            let coeffs = builder(&x, &y).unwrap();
            let (vals, slopes) =
                interp_values_and_slopes(&x, &coeffs, &[xq]).unwrap();
            let exact = slope * xq + intercept;
            let tol_v = 1e-11 * (1.0 + exact.abs());
            let tol_s = 1e-11 * (1.0 + slope.abs());
            prop_assert!((vals[0] - exact).abs() <= tol_v);
            prop_assert!((slopes[0] - slope).abs() <= tol_s);
        }
    }
}

/// Verifies `interp_values_autodiff` evaluates an interior-knot query on the
/// left interval `(x_{k-1}, x_k]` (`interp_1d_misc.f90:226`).
#[test]
fn test_interp_values_autodiff_interior_knot_uses_left_interval() {
    let init_x: Vec<AutoDiffReal2VarOrder1> = [0.0, 1.0, 2.0, 3.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    // Distinct polynomials on intervals 0, 1, 2 so wrong-interval lookup is
    // immediately visible in both value and parameter partial.
    let c0 = AutoDiffReal2VarOrder1::independent(10.0, 1);
    let c1 = AutoDiffReal2VarOrder1::independent(100.0, 1);
    let coeffs = [
        [
            c0,
            AutoDiffReal2VarOrder1::constant(2.0),
            AutoDiffReal2VarOrder1::constant(0.0),
            AutoDiffReal2VarOrder1::constant(0.0),
        ],
        [
            c1,
            AutoDiffReal2VarOrder1::constant(5.0),
            AutoDiffReal2VarOrder1::constant(0.0),
            AutoDiffReal2VarOrder1::constant(0.0),
        ],
        [
            AutoDiffReal2VarOrder1::constant(999.0),
            AutoDiffReal2VarOrder1::constant(0.0),
            AutoDiffReal2VarOrder1::constant(0.0),
            AutoDiffReal2VarOrder1::constant(0.0),
        ],
        [AutoDiffReal2VarOrder1::constant(0.0); 4],
    ];
    let xq = [
        AutoDiffReal2VarOrder1::independent(1.0, 0),
        AutoDiffReal2VarOrder1::independent(2.0, 0),
    ];
    let res = interp_values_autodiff(&init_x, &coeffs, &xq).unwrap();
    // Query 1.0 stays on interval 0 (delta = 1.0): 10.0 + 2.0 * 1.0 = 12.0.
    assert_close(res[0].val, 12.0, "knot 1.0 val");
    assert_close(res[0].d1[0], 2.0, "knot 1.0 d/dx");
    assert_close(res[0].d1[1], 1.0, "knot 1.0 d/dc0");
    // Query 2.0 advances to interval 1 (delta = 1.0): 100.0 + 5.0 * 1.0.
    assert_close(res[1].val, 105.0, "knot 2.0 val");
    assert_close(res[1].d1[0], 5.0, "knot 2.0 d/dx");
    assert_close(res[1].d1[1], 1.0, "knot 2.0 d/dc1");
}

/// Verifies `interp_values_autodiff` forward-only `k_old` pointer behavior on
/// out-of-order queries, `nx == 1` fast return, and interior-non-monotone grid.
#[test]
fn test_interp_values_autodiff_forward_pointer_and_edge_paths() {
    let init_x: Vec<AutoDiffReal2VarOrder1> = [0.0, 1.0, 2.0, 3.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    let coeffs = [
        [AutoDiffReal2VarOrder1::constant(0.0); 4],
        [AutoDiffReal2VarOrder1::constant(0.0); 4],
        [
            AutoDiffReal2VarOrder1::constant(7.0),
            AutoDiffReal2VarOrder1::constant(3.0),
            AutoDiffReal2VarOrder1::constant(0.0),
            AutoDiffReal2VarOrder1::constant(0.0),
        ],
        [AutoDiffReal2VarOrder1::constant(0.0); 4],
    ];
    // Second query 0.5 is left of init_x[2] = 2.0; forward-only pointer keeps
    // k_old = 2 and computes negative delta = 0.5 - 2.0 = -1.5.
    let queries = [
        AutoDiffReal2VarOrder1::constant(2.5),
        AutoDiffReal2VarOrder1::constant(0.5),
    ];
    let res = interp_values_autodiff(&init_x, &coeffs, &queries).unwrap();
    assert_close(res[0].val, 7.0 + 3.0 * 0.5, "in-order query val");
    assert_close(res[1].val, 7.0 + 3.0 * (-1.5), "out-of-order forward k_old");

    // Non-monotonic interior point with init_x[0] < init_x[nx - 1] runs
    // without validation error, matching upstream (`interp_1d_misc.f90:204`).
    let non_mono_x: Vec<AutoDiffReal2VarOrder1> = [0.0, 1.5, 1.0, 3.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    let nm_res =
        interp_values_autodiff(&non_mono_x, &coeffs, &queries).unwrap();
    // k_old advances 0 -> 1 -> 2 (xk_old = 1.0, delta = 1.5):
    // 7.0 + 3.0 * 1.5 = 11.5.
    assert_close(nm_res[0].val, 11.5, "interior non-monotone interval 2");

    // nx == 1 returns coeffs[0][0] directly even with NaN/unused fields.
    let single_x = [AutoDiffReal2VarOrder1::constant(f64::NAN)];
    let single_c = [[
        AutoDiffReal2VarOrder1::constant(4.25),
        AutoDiffReal2VarOrder1::constant(f64::INFINITY),
        AutoDiffReal2VarOrder1::constant(0.0),
        AutoDiffReal2VarOrder1::constant(0.0),
    ]];
    let single_q = [AutoDiffReal2VarOrder1::constant(10.0)];
    let single_out =
        interp_values_autodiff(&single_x, &single_c, &single_q).unwrap();
    assert_close(single_out[0].val, 4.25, "nx=1 fast return");
}

/// Verifies `interp_values_autodiff` returns an explicit error on
/// non-ascending endpoints (`#668`, `#169`).
#[test]
fn test_interp_values_autodiff_non_ascending_endpoints_errors() {
    let dec_x: Vec<AutoDiffReal2VarOrder1> = [3.0, 2.0, 1.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    let coeffs = [[AutoDiffReal2VarOrder1::constant(1.0); 4]; 3];
    let q = [AutoDiffReal2VarOrder1::constant(2.0)];
    assert_eq!(
        interp_values_autodiff(&dec_x, &coeffs, &q),
        Err(Interp1dError::NonMonotonicGrid { index: 0 })
    );

    let eq_x: Vec<AutoDiffReal2VarOrder1> = [1.0, 2.0, 1.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    assert_eq!(
        interp_values_autodiff(&eq_x, &coeffs, &q),
        Err(Interp1dError::NonMonotonicGrid { index: 0 })
    );

    let nan_x: Vec<AutoDiffReal2VarOrder1> = [f64::NAN, 1.0, 2.0]
        .iter()
        .map(|&v| AutoDiffReal2VarOrder1::constant(v))
        .collect();
    assert_eq!(
        interp_values_autodiff(&nan_x, &coeffs, &q),
        Err(Interp1dError::NonMonotonicGrid { index: 0 })
    );
}

/// SPYRES regression snapshot verifying IEEE-754 `NaN`/`Inf` propagation
/// across `interp_pm`, `interp_m3a`, `interp_m3q`, `interp_values`,
/// `interp_values_and_slopes`, and `integrate_values` (`#1211`).
///
/// Expected bit patterns are SPYRES regression values (no committed Fortran
/// driver in `spyres-interp1d`).
#[test]
fn test_interp1d_nonfinite_ieee_propagation_regression() {
    // SPYRES regression snapshot: 4-point PM with interior NaN and boundary +Inf.
    let xs4 = [0.0, 1.0, 2.0, 3.0];
    let ys4 = [1.0, f64::NAN, 4.0, f64::INFINITY];
    let pm_c =
        interp_pm(&xs4, &ys4).expect("interp_pm propagates non-finite y");
    assert_eq!(
        pm_c.iter().map(|c| c.map(f64::to_bits)).collect::<Vec<_>>(),
        [
            [
                0x3FF0_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0000,
            ],
            [0x7FF8_0000_0000_0000; 4],
            [
                0x4010_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                0x7FF8_0000_0000_0000,
            ],
            [
                0x7FF0_0000_0000_0000,
                0x7FF8_0000_0000_0000,
                0x0000_0000_0000_0000,
                0x0000_0000_0000_0000,
            ],
        ]
    );

    // 5-point `f_min_mesa` / `minmod` comparison order parity at y[0]=NaN and y[4]=NaN.
    let xs5 = [0.0, 1.0, 2.0, 3.0, 4.0];
    let ys_tail_nan = [1.0, 2.0, 4.0, 7.0, f64::NAN];
    let ys_head_nan = [f64::NAN, 2.0, 4.0, 7.0, 11.0];

    let pm_tail = interp_pm(&xs5, &ys_tail_nan).unwrap();
    let pm_tail_c1: Vec<u64> = pm_tail.iter().map(|c| c[1].to_bits()).collect();
    assert_eq!(
        pm_tail_c1,
        [
            0x3FE0_0000_0000_0000,
            0x3FF8_0000_0000_0000,
            0x4004_0000_0000_0000,
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0000,
        ]
    );

    let pm_head = interp_pm(&xs5, &ys_head_nan).unwrap();
    let pm_head_c1: Vec<u64> = pm_head.iter().map(|c| c[1].to_bits()).collect();
    assert_eq!(
        pm_head_c1,
        [
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0000,
            0x4004_0000_0000_0000,
            0x400C_0000_0000_0000,
            0x4012_0000_0000_0000,
        ]
    );

    let m3a_head = interp_m3a(&xs5, &ys_head_nan).unwrap();
    let m3a_head_c1: Vec<u64> =
        m3a_head.iter().map(|c| c[1].to_bits()).collect();
    assert_eq!(
        m3a_head_c1,
        [
            0x4000_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x400C_0000_0000_0000,
            0x4008_0000_0000_0000,
        ]
    );

    let m3a_tail = interp_m3a(&xs5, &ys_tail_nan).unwrap();
    let m3a_tail_c1: Vec<u64> =
        m3a_tail.iter().map(|c| c[1].to_bits()).collect();
    assert_eq!(
        m3a_tail_c1,
        [
            0x3FF0_0000_0000_0000,
            0x3FF8_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x7FF8_0000_0000_0000,
            0x7FF8_0000_0000_0000,
        ]
    );

    let m3q_c = interp_m3q(&xs4, &ys4).unwrap();
    assert_eq!(m3q_c[0][1].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(m3q_c[1][1].to_bits(), 0x7FF8_0000_0000_0000);

    // Evaluation and integration on +/-Inf and NaN queries.
    let valid_c = interp_pm(&xs4, &[1.0, 2.0, 5.0, 10.0]).unwrap();
    let xq = [f64::NEG_INFINITY, 0.5, f64::INFINITY, f64::NAN];
    let (vals, slopes) = interp_values_and_slopes(&xs4, &valid_c, &xq).unwrap();
    assert_eq!(
        vals.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            0x3FF0_0000_0000_0000,
            0x3FF4_0000_0000_0000,
            0x4024_0000_0000_0000,
            0x7FF8_0000_0000_0000,
        ]
    );
    assert_eq!(
        slopes.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            0x0000_0000_0000_0000,
            0x3FF0_0000_0000_0000,
            0x4018_0000_0000_0000,
            0x7FF8_0000_0000_0000,
        ]
    );
    let (v_one, s_one) =
        interp_value_and_slope(&xs4, &valid_c, f64::NAN).unwrap();
    assert_eq!(v_one.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(s_one.to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(
        interp_values(&xs4, &pm_c, &[0.5, 2.5]).unwrap()[0].to_bits(),
        0x7FF8_0000_0000_0000
    );

    let x_int = [0.5, 1.5, f64::NAN, 2.5];
    let ints = integrate_values(&xs4, &valid_c, &x_int).unwrap();
    assert_eq!(
        ints.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            0x0000_0000_0000_0000,
            0x4000_AAAA_AAAA_AAAB,
            0x7FF8_0000_0000_0000,
            0x4019_8000_0000_0000,
        ]
    );

    // Non-finite interior grid knot still allows pm/eval propagation when endpoints are ordered.
    let x_nan_interior = [0.0, f64::NAN, 2.0, 3.0];
    let y_ok = [1.0, 2.0, 3.0, 4.0];
    let pm_xnan = interp_pm(&x_nan_interior, &y_ok).unwrap();
    assert_eq!(pm_xnan[0][1].to_bits(), 0x7FF8_0000_0000_0000);
    let ev_xnan =
        interp_values(&x_nan_interior, &pm_xnan, &[0.5, 1.5, 2.5, f64::NAN])
            .unwrap();
    assert_eq!(
        ev_xnan.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0x7FF8_0000_0000_0000; 4]
    );
}
