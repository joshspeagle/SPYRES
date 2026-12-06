// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests extracted from `crates/spyres-turb/src/tdc_dual.rs`.

use super::*;
use crate::tdc_support::X_CEDE;

type D = AutoDiffRealTdc<1>;

/// `D0` and `S0` prefactor use the structure type's `div_real_self` and
/// `div_self` rules (`d1_array = -dx*z*powm1(pow2(x))`), not the lifted
/// type's, and carry no Newton-variable partials.
#[test]
fn star_xi_terms_use_structure_type_division_rules() {
    let lift = |v: f64, d: f64| D {
        val: v,
        d1val1: 0.0,
        d1_array: [d],
        d1val1_d1_array: [0.0],
    };
    let info = TdcInfo {
        include_mlt_corr_to_tdc: false,
        use_tdc_enthalpy_flux_limiter: true,
        mixing_length_alpha: 1.7,
        tdc_alpha_c: 0.2,
        tdc_alpha_s: 0.9,
        tdc_alpha_d: 0.7,
        tdc_alpha_r: 0.3,
        tdc_alpha_pt: 0.4,
        dt: 1.0e5,
        a0: lift(1.0, 0.0),
        c0: lift(1.0, 0.0),
        l: lift(1.0, 0.0),
        l0: lift(1.0, 0.0),
        gradl: lift(0.3, 0.0),
        grada: lift(0.4, 0.0),
        t: lift(3.1e6, 0.37),
        rho: lift(0.83, 0.11),
        dv: lift(1.0e-3, 0.0),
        cp: lift(2.9e8, 0.57),
        kap: lift(1.3, 0.23),
        hp: lift(7.7e9, 0.61),
        gamma: lift(1.0, 0.0),
        eq_div_w: lift(0.0, 0.0),
        h: lift(5.5e15, 0.19),
    };
    let st = D::star_xi_terms(&info).expect("lifted scalar overrides");
    let alpha_hp = info.mixing_length_alpha * info.hp.val;
    let z = info.tdc_alpha_d * X_CEDE;
    let dalpha_hp = info.mixing_length_alpha * info.hp.d1_array[0];
    let want = -dalpha_hp * z * (1.0 / (alpha_hp * alpha_hp));
    assert_eq!(st.d0.d1_array[0].to_bits(), want.to_bits());
    assert_eq!(st.d0.val.to_bits(), (z * (1.0 / alpha_hp)).to_bits());
    assert_eq!(st.d0.d1val1, 0.0);
    assert_eq!(st.d0.d1val1_d1_array[0], 0.0);
}

/// `x = a + b z + c p + d z p` at `z = p = 0`.
fn var(a: f64, b: f64, c: f64, d: f64) -> D {
    D {
        val: a,
        d1val1: b,
        d1_array: [c],
        d1val1_d1_array: [d],
    }
}

fn close(got: f64, want: f64) {
    let scale = want.abs().max(1.0);
    assert!(
        (got - want).abs() <= 2.0e-6 * scale,
        "got {got:e}, want {want:e}"
    );
}

/// Checks a unary operation against the chain rule, with the first and
/// second derivatives of the scalar function taken by central
/// differences: `d/dz = g' b`, `d/dp = g' c`, mixed `= g'' b c + g' d`.
fn check_unary(op: fn(D) -> D, g: fn(f64) -> f64, a: f64) {
    let (b, c, d) = (0.7, -1.3, 0.45);
    let h = 1.0e-4 * a.abs().max(1.0);
    let g1 = (g(a + h) - g(a - h)) / (2.0 * h);
    let g2 = (g(a + h) - 2.0 * g(a) + g(a - h)) / (h * h);
    let out = op(var(a, b, c, d));
    close(out.val, g(a));
    close(out.d1val1, g1 * b);
    close(out.d1_array[0], g1 * c);
    close(out.d1val1_d1_array[0], g2 * b * c + g1 * d);
}

#[test]
fn unary_operations_follow_the_chain_rule_to_second_order() {
    check_unary(TurbScalar::exp, exp, 0.3);
    check_unary(TurbScalar::log, log, 1.7);
    check_unary(TurbScalar::sqrt, f64::sqrt, 2.3);
    check_unary(TurbScalar::pow2, pow2, -1.4);
    check_unary(TurbScalar::pow3, pow3, 1.2);
    check_unary(TurbScalar::pow4, pow4, 0.9);
    check_unary(TurbScalar::tanh, tanh, 0.6);
    check_unary(TurbScalar::tan, tan, 0.4);
    check_unary(TurbScalar::atan, atan, -0.8);
    check_unary(|x| x.powf(1.0 / 3.0), |x| pow(x, 1.0 / 3.0), 2.9);
    check_unary(TurbScalar::abs, f64::abs, -1.1);
    check_unary(|x| -x, |x| -x, 0.5);
}

#[test]
fn products_and_quotients_carry_the_mixed_partial() {
    // x = 2 + 3 z + 5 p + 7 z p, y = 11 + 13 z + 17 p + 19 z p.
    let x = var(2.0, 3.0, 5.0, 7.0);
    let y = var(11.0, 13.0, 17.0, 19.0);
    let prod = x * y;
    assert_eq!(prod.val, 22.0);
    assert_eq!(prod.d1val1, 3.0 * 11.0 + 2.0 * 13.0);
    assert_eq!(prod.d1_array[0], 5.0 * 11.0 + 2.0 * 17.0);
    // d2(xy)/dz dp = x_zp y + x_z y_p + x_p y_z + x y_zp.
    assert_eq!(
        prod.d1val1_d1_array[0],
        7.0 * 11.0 + 3.0 * 17.0 + 5.0 * 13.0 + 2.0 * 19.0
    );
    // (x / y) * y returns x in every component.
    let back = (x / y) * y;
    close(back.val, x.val);
    close(back.d1val1, x.d1val1);
    close(back.d1_array[0], x.d1_array[0]);
    close(back.d1val1_d1_array[0], x.d1val1_d1_array[0]);
    let sum = x + y - y;
    assert_eq!(sum, x);
}

#[test]
fn differentiate_1_moves_the_newton_derivative_into_the_value() {
    let x = var(2.0, 3.0, 5.0, 7.0);
    let dx = x.differentiate_1();
    assert_eq!(dx, var(3.0, 0.0, 7.0, 0.0));
    assert_eq!(x.with_d1val1(1.0), var(2.0, 1.0, 5.0, 7.0));
}

#[test]
fn convert_and_unconvert_keep_value_and_structure_partials() {
    let s = DualOrder1::<2> {
        val: 4.0,
        d1: [0.5, -0.25],
    };
    let lifted = s.convert();
    assert_eq!(lifted.d1val1, 0.0);
    assert_eq!(lifted.d1val1_d1_array, [0.0, 0.0]);
    assert_eq!(DualOrder1::<2>::unconvert(lifted), s);
    assert_eq!(f64::unconvert(3.5_f64.convert()), 3.5);
}

#[test]
fn max_and_min_finite_and_tie_derivatives_match_heaviside() {
    let x = var(2.0, 3.0, -5.0, 7.0);
    let y = var(1.0, -11.0, 13.0, -17.0);
    let x_tie = var(2.0, -11.0, 13.0, -17.0);

    // Distinct finite operands select the winning branch with zeroed loser.
    assert_eq!(x.max(y), var(2.0, 3.0, -5.0, 7.0));
    assert_eq!(y.max(x), var(2.0, 3.0, -5.0, 7.0));
    assert_eq!(x.min(y), var(1.0, -11.0, 13.0, -17.0));
    assert_eq!(y.min(x), var(1.0, -11.0, 13.0, -17.0));

    // Scalar-left/right sign check: max_real_self uses +Heaviside(x - z),
    // min_real_self uses +Heaviside(-x + z).
    assert_eq!(x.max_scalar(1.0), x);
    assert_eq!(x.max_scalar(3.0), var(3.0, 0.0, -0.0, 0.0));
    assert_eq!(D::max_real_self(1.0, x), x);
    assert_eq!(D::max_real_self(3.0, x), var(3.0, 0.0, -0.0, 0.0));
    assert_eq!(x.min_scalar(3.0), x);
    assert_eq!(x.min_scalar(1.0), var(1.0, 0.0, -0.0, 0.0));
    assert_eq!(D::min_real_self(3.0, x), x);
    assert_eq!(D::min_real_self(1.0, x), var(1.0, 0.0, -0.0, 0.0));

    // Finite ties weight both branches by Heaviside(0.0) = 0.5.
    let half_x = var(2.0, 1.5, -2.5, 3.5);
    let tie_both = var(2.0, -4.0, 4.0, -5.0);
    assert_eq!(x.max(x_tie), tie_both);
    assert_eq!(x.min(x_tie), tie_both);
    assert_eq!(x.max_scalar(2.0), half_x);
    assert_eq!(D::max_real_self(2.0, x), half_x);
    assert_eq!(x.min_scalar(2.0), half_x);
    assert_eq!(D::min_real_self(2.0, x), half_x);

    // Equal-sign infinities yield Inf - Inf = NaN -> Heaviside(NaN) = 1.0.
    let inf_x = var(f64::INFINITY, 1.5, -2.5, 3.5);
    let inf_y = var(f64::INFINITY, -4.5, 5.5, -6.5);
    let inf_sum = var(f64::INFINITY, -3.0, 3.0, -3.0);
    assert_eq!(inf_x.max(inf_y), inf_sum);
    assert_eq!(inf_x.min(inf_y), inf_sum);
    assert_eq!(inf_x.max_scalar(f64::INFINITY), inf_x);
    assert_eq!(D::min_real_self(f64::INFINITY, inf_x), inf_x);
}

#[test]
fn max_and_min_preserve_mesa_nan_signed_zero_and_minsd_swap() {
    let n0 = var(-0.0, 1.5, -2.5, 3.5);
    let p0 = var(0.0, -4.5, 5.5, -6.5);

    // max uses (x.val, rhs); min swaps to (rhs, x.val) per DECISIONS #108.
    assert_eq!(n0.max(p0).val.to_bits(), 0.0_f64.to_bits());
    assert_eq!(p0.max(n0).val.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(n0.min(p0).val.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(p0.min(n0).val.to_bits(), 0.0_f64.to_bits());
    assert_eq!(n0.min_scalar(0.0).val.to_bits(), (-0.0_f64).to_bits());
    assert_eq!(p0.min_scalar(-0.0).val.to_bits(), 0.0_f64.to_bits());
    assert_eq!(D::min_real_self(-0.0, p0).val.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        D::min_real_self(0.0, n0).val.to_bits(),
        (-0.0_f64).to_bits()
    );

    let qnan1 = f64::from_bits(0x7FF8_0000_0000_0001);
    let qnan2 = f64::from_bits(0xFFF8_0000_0000_0002);
    let nan1 = var(qnan1, 1.5, -2.5, 3.5);
    let nan2 = var(qnan2, -4.5, 5.5, -6.5);
    let two = var(2.0, -4.5, 5.5, -6.5);

    assert_eq!(nan1.max(two).val.to_bits(), 2.0_f64.to_bits());
    assert_eq!(two.max(nan1).val.to_bits(), qnan1.to_bits());
    assert_eq!(nan1.max(nan2).val.to_bits(), qnan2.to_bits());
    assert_eq!(D::max_real_self(qnan1, two).val.to_bits(), qnan1.to_bits());
    assert_eq!(D::max_real_self(2.0, nan1).val.to_bits(), 2.0_f64.to_bits());

    assert_eq!(nan1.min(two).val.to_bits(), qnan1.to_bits());
    assert_eq!(two.min(nan1).val.to_bits(), 2.0_f64.to_bits());
    assert_eq!(nan1.min(nan2).val.to_bits(), qnan1.to_bits());
    assert_eq!(nan1.min_scalar(2.0).val.to_bits(), qnan1.to_bits());
    assert_eq!(two.min_scalar(qnan1).val.to_bits(), 2.0_f64.to_bits());
    assert_eq!(
        D::min_real_self(qnan1, two).val.to_bits(),
        2.0_f64.to_bits()
    );
    assert_eq!(D::min_real_self(2.0, nan1).val.to_bits(), qnan1.to_bits());
}
