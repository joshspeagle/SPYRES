// SPDX-License-Identifier: GPL-3.0-or-later
//! Invariants of the integer-operand, comparison and assignment overloads
//! (`overloads_gen.rs`), `dim_real_self` and `differentiate` of `DualOrder1`.
//!
//! The integer overloads are asserted equal, on all 64 bits of every
//! component, to the real-operand routine they stand for; that those
//! routines are textually the same as upstream's integer ones is checked by
//! `scripts/autodiff/translate_mesa_dual.py --emit-overloads`, not here.

#![allow(clippy::float_cmp)]

use spyres_autodiff::{
    f_max_mesa, f_min_mesa, AutoDiffReal2VarOrder2, AutoDiffReal2VarOrder3,
    DualOrder1,
};

/// `sgn` of `support_functions.f90:48-57`, written out for the test.
fn sgn(x: f64) -> f64 {
    if x < 0.0 {
        -1.0
    } else if x == 0.0 {
        0.0
    } else {
        1.0
    }
}

fn bits1<const N: usize>(a: DualOrder1<N>) -> Vec<u64> {
    std::iter::once(a.val)
        .chain(a.d1)
        .map(f64::to_bits)
        .collect()
}

fn samples1<const N: usize>() -> Vec<DualOrder1<N>> {
    let mut v = Vec::new();
    for &val in &[-2.5_f64, -0.0, 0.0, 0.75, 3.0, 1.0e300, f64::NAN] {
        let mut d1 = [0.0; N];
        for (k, d) in d1.iter_mut().enumerate() {
            *d = 0.3 * f64::from(u8::try_from(k).unwrap() + 1) - 0.4;
        }
        v.push(DualOrder1::new(val, d1));
    }
    v
}

fn check_order1<const N: usize>() {
    for x in samples1::<N>() {
        for &y in &[-3_i32, 0, 1, 2, 7] {
            let r = f64::from(y);
            assert_eq!(bits1(x.add_self_int(y)), bits1(x + r));
            assert_eq!(bits1(DualOrder1::add_int_self(y, x)), bits1(r + x));
            assert_eq!(bits1(x.sub_self_int(y)), bits1(x - r));
            assert_eq!(bits1(DualOrder1::sub_int_self(y, x)), bits1(r - x));
            assert_eq!(bits1(x.mul_self_int(y)), bits1(x * r));
            assert_eq!(bits1(DualOrder1::mul_int_self(y, x)), bits1(r * x));
            assert_eq!(bits1(x.div_self_int(y)), bits1(x / r));
            assert_eq!(bits1(DualOrder1::div_int_self(y, x)), bits1(r / x));
            assert_eq!(bits1(x.pow_self_int(y)), bits1(x.powf(r)));
            assert_eq!(bits1(DualOrder1::pow_int_self(y, x)), bits1(x.rpow(r)));
            // The values of the max/min integer routines follow the operand
            // order of the compiled objects (`INT_MINMAX_DST_FIRST`), which
            // differs from the real routines; the derivatives are those of
            // the real routines. Values are compared with the oracle in
            // `minmax_oracle.rs`.
            let first = N != 2 && N != 4;
            let cases = [
                (x.max_self_int(y), x.max_scalar(r)),
                (
                    DualOrder1::max_int_self(y, x),
                    DualOrder1::max_real_self(r, x),
                ),
                (x.min_self_int(y), x.min_scalar(r)),
                (
                    DualOrder1::min_int_self(y, x),
                    DualOrder1::min_real_self(r, x),
                ),
            ];
            for (k, (int_v, real_v)) in cases.iter().enumerate() {
                assert_eq!(
                    int_v.d1.map(f64::to_bits),
                    real_v.d1.map(f64::to_bits)
                );
                let (a, b) = if first { (r, x.val) } else { (x.val, r) };
                let want = if k < 2 {
                    f_max_mesa(a, b)
                } else {
                    f_min_mesa(a, b)
                };
                assert_eq!(int_v.val.to_bits(), want.to_bits(), "N={N} k={k}");
            }
            assert_eq!(bits1(x.dim_self_int(y)), bits1(x.dim_scalar(r)));
            assert_eq!(
                bits1(DualOrder1::dim_int_self(y, x)),
                bits1(DualOrder1::dim_real_self(r, x))
            );
            assert_eq!(x.equal_self_int(y), x.val == r);
            assert_eq!(x.neq_self_int(y), x.val != r);
            assert_eq!(x.greater_self_int(y), x.val > r);
            assert_eq!(DualOrder1::<N>::less_int_self(y, &x), r < x.val);
            assert_eq!(x.leq_self_real_dp(r), x.val <= r);
            assert_eq!(DualOrder1::<N>::geq_real_dp_self(r, &x), r >= x.val);
        }
        assert_eq!(x.neq_self(&x), x.val.is_nan());
    }
}

#[test]
fn order1_integer_overloads_equal_the_real_variants_bit_for_bit() {
    check_order1::<1>();
    check_order1::<2>();
    check_order1::<4>();
    check_order1::<15>();
    check_order1::<33>();
}

#[test]
fn order1_assign_from_real_and_int_zero_the_derivatives() {
    let mut a = DualOrder1::<4>::new(1.0, [1.0, 2.0, 3.0, 4.0]);
    a.assign_from_int(5);
    assert_eq!(bits1(a), bits1(DualOrder1::<4>::constant(5.0)));
    let b = DualOrder1::<4>::new(2.0, [1.0, 2.0, 3.0, 4.0]);
    a.assign_from_real_dp(-0.5);
    assert_eq!(bits1(a), bits1(DualOrder1::<4>::constant(-0.5)));
    a.assign_from_self(b);
    assert_eq!(bits1(a), bits1(b));
}

#[test]
fn order1_dim_real_self_follows_the_upstream_expressions() {
    for x in samples1::<2>() {
        for &z in &[-1.0_f64, 0.0, 0.5, 4.0] {
            let got = DualOrder1::dim_real_self(z, x);
            let q0 = x.val - z;
            let s = sgn(q0);
            let q1 = -0.5 + 0.5 * s;
            assert_eq!(
                got.val.to_bits(),
                (-0.5 * x.val + 0.5 * z + 0.5 * q0.abs()).to_bits()
            );
            assert_eq!(got.d1[0].to_bits(), (q1 * x.d1[0]).to_bits());
            assert_eq!(got.d1[1].to_bits(), (q1 * x.d1[1]).to_bits());
        }
    }
    for x in samples1::<1>() {
        let got = DualOrder1::dim_real_self(0.5, x);
        let q0 = x.val - 0.5;
        let s = sgn(q0);
        assert_eq!(got.d1[0].to_bits(), (0.5 * x.d1[0] * (s - 1.0)).to_bits());
    }
}

#[test]
fn order1_differentiate_moves_the_partial_into_the_value() {
    let x = DualOrder1::<4>::new(9.0, [1.5, 2.5, 3.5, 4.5]);
    for k in 1..=4 {
        let d = x.differentiate(k);
        assert_eq!(d.val, x.d1[k - 1]);
        assert_eq!(d.d1, [0.0; 4]);
    }
}

#[test]
fn order2_and_order3_overloads_match_the_real_variants() {
    let x2 =
        AutoDiffReal2VarOrder2::var1(1.7) * AutoDiffReal2VarOrder2::var2(0.4);
    let x3 =
        AutoDiffReal2VarOrder3::var1(1.7) * AutoDiffReal2VarOrder3::var2(0.4);
    let r = f64::from(3_i32);
    assert_eq!(x2.add_self_int(3).val.to_bits(), (x2 + r).val.to_bits());
    assert_eq!(
        x2.pow_self_int(3).d1val1.to_bits(),
        x2.powf(r).d1val1.to_bits()
    );
    assert_eq!(
        AutoDiffReal2VarOrder2::dim_int_self(3, x2).d1val2.to_bits(),
        AutoDiffReal2VarOrder2::dim_real_self(r, x2)
            .d1val2
            .to_bits()
    );
    assert_eq!(x3.mul_self_int(3).val.to_bits(), (x3 * r).val.to_bits());
    assert_eq!(
        AutoDiffReal2VarOrder3::div_int_self(3, x3).d2val1.to_bits(),
        (r / x3).d2val1.to_bits()
    );
    assert!(x3.greater_self_int(0));
    assert!(AutoDiffReal2VarOrder3::less_int_self(0, &x3));
    let mut y = x3;
    y.assign_from_int(2);
    assert_eq!(y.val, 2.0);
    assert_eq!(y.d1val1, 0.0);
}

#[test]
fn support_int_helpers_follow_the_runtime_and_object_semantics() {
    use spyres_autodiff::{
        int_int_pow, log_int, max_int_real, max_real_int, min_int_real,
        min_real_int,
    };
    // _gfortran_pow_i4_i4 (libgfortran 15.2.0 generated/pow_i4_i4.c:33-69).
    assert_eq!(int_int_pow(3, 0), Ok(1.0));
    assert_eq!(int_int_pow(2, 10), Ok(1024.0));
    assert_eq!(int_int_pow(-2, 3), Ok(-8.0));
    assert_eq!(int_int_pow(1, -5), Ok(1.0));
    assert_eq!(int_int_pow(-1, -3), Ok(-1.0));
    assert_eq!(int_int_pow(-1, -4), Ok(1.0));
    assert_eq!(int_int_pow(5, -2), Ok(0.0));
    assert_eq!(int_int_pow(0, 3), Ok(0.0));
    assert!(int_int_pow(0, -1).is_err());
    // 3**21 wraps in 32 bits as the machine multiplication does.
    assert_eq!(int_int_pow(3, 21), Ok(f64::from(3_i32.wrapping_pow(21))));
    assert_eq!(log_int(1), 0.0);
    // NaN and signed zero: the second operand wins ties and NaNs.
    assert_eq!(max_real_int(f64::NAN, 1), 1.0);
    assert_eq!(max_int_real(1, f64::NAN).to_bits(), f64::NAN.to_bits());
    assert_eq!(min_real_int(f64::NAN, 1), 1.0);
    assert_eq!(min_int_real(1, f64::NAN).to_bits(), f64::NAN.to_bits());
    assert_eq!(max_int_real(0, -0.0).to_bits(), (-0.0_f64).to_bits());
    assert_eq!(min_real_int(0.0, 0).to_bits(), 0.0_f64.to_bits());
}
