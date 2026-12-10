// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests of the libquadmath transcriptions on exactly known values.
//! Bit-exact agreement with the SDK's libquadmath on general arguments is
//! checked by `tests/gyre/tidal_oracle.rs`.

use super::*;

fn qf(x: f64) -> Quad {
    Quad::from_f64(x)
}

#[test]
fn sqrtq_of_exact_squares_and_special_values() {
    for v in [
        1.0,
        4.0,
        0.25,
        9.0e40,
        f64::from_bits(0x0170_0000_0000_0000),
    ] {
        let r = sqrtq(qf(v));
        assert_eq!(r * r, qf(v), "sqrt({v})");
    }
    assert_eq!(sqrtq(qf(-0.0)).to_bits(), qf(-0.0).to_bits());
    assert!(sqrtq(qf(-1.0)).is_nan());
    assert_eq!(sqrtq(Quad::INFINITY).to_bits(), Quad::INFINITY.to_bits());
    // Smallest subnormal binary128, 2^-16494: its square root is 2^-8247.
    let tiny = Quad::from_bits(1);
    let r = sqrtq(tiny);
    assert_eq!(r.to_bits(), ((16383_u128 - 8247) << 112));
}

#[test]
fn fixtfsi_truncates_toward_zero_and_saturates() {
    assert_eq!(fixtfsi(qf(2.75)), 2);
    assert_eq!(fixtfsi(qf(-2.75)), -2);
    assert_eq!(fixtfsi(qf(0.5)), 0);
    assert_eq!(fixtfsi(qf(-2_147_483_648.0)), i32::MIN);
    assert_eq!(fixtfsi(qf(3.0e9)), i32::MAX);
    assert_eq!(fixtfsi(qf(-3.0e9)), i32::MIN);
}

#[test]
fn trig_at_zero_and_special_arguments() {
    assert_eq!(cosq(Quad::ZERO), Quad::ONE);
    assert_eq!(sinq(qf(-0.0)).to_bits(), qf(-0.0).to_bits());
    assert!(cosq(Quad::INFINITY).is_nan());
    assert!(sinq(Quad::NAN).is_nan());
    // Tiny arguments return x (sin) and 1 (cos) through the `(int)x` test.
    let t = qf(1.0e-30);
    assert_eq!(sinq(t).to_bits(), t.to_bits());
    assert_eq!(cosq(t), Quad::ONE);
}

#[test]
fn atan2q_axes_and_quadrant_constants() {
    let pi = Quad::from_bits(ATAN2Q_C[3]);
    let pi_o_2 = Quad::from_bits(ATAN2Q_C[2]);
    assert_eq!(atan2q(Quad::ZERO, qf(-1.0)), pi);
    assert_eq!(atan2q(qf(-0.0), qf(-1.0)), -pi);
    assert_eq!(atan2q(qf(2.0), Quad::ZERO), pi_o_2);
    assert_eq!(atan2q(qf(-2.0), Quad::ZERO), -pi_o_2);
    assert_eq!(atan2q(qf(-0.0), qf(3.0)).to_bits(), qf(-0.0).to_bits());
    // x = 1 goes through atanq; atanq(1) is atantbl[8] (k = 8, t = 0).
    assert_eq!(atan2q(Quad::ONE, Quad::ONE), Quad::from_bits(ATANTBL[8]));
    assert!(atan2q(Quad::NAN, Quad::ONE).is_nan());
}

#[test]
fn rem_pio2q_small_and_first_octant_paths() {
    let (n, y) = rem_pio2q(qf(0.5));
    assert_eq!((n, y[0], y[1].to_bits()), (0, qf(0.5), 0));
    let (n, _) = rem_pio2q(qf(1.0));
    assert_eq!(n, 1);
    let (n, _) = rem_pio2q(qf(-1.0));
    assert_eq!(n, -1);
    // 10.0 takes the multi-precision reduction: 10 = 6*(pi/2) + 0.575...
    let (n, y) = rem_pio2q(qf(10.0));
    assert_eq!(n & 3, 2);
    assert!(y[0] > qf(0.57) && y[0] < qf(0.58));
}
