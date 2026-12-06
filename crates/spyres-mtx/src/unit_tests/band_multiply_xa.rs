// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `band::band_multiply_xa` edge cases and validation bounds.

use crate::{band_multiply_xa, MtxError};

#[test]
fn band_multiply_xa_accepts_empty_n0_and_checks_vector_lengths() {
    let mut b_empty: [f64; 0] = [];
    band_multiply_xa(0, 0, 0, &[], 0, &[], &mut b_empty)
        .expect("n=0, kl=0, ku=0, ldab=0");
    band_multiply_xa(0, 3, 2, &[], 0, &[], &mut b_empty)
        .expect("n=0, kl>0, ku>0, ldab=0");
    band_multiply_xa(0, 1, 2, &[], 5, &[], &mut b_empty)
        .expect("n=0, ldab>0 with empty ab");
    band_multiply_xa(0, 1, 2, &[9.0, 8.0], 0, &[], &mut b_empty)
        .expect("n=0 ignores trailing ab slack");

    let mut b1 = [1.0_f64];
    assert_eq!(
        band_multiply_xa(0, 0, 0, &[], 0, &[1.0], &mut b_empty),
        Err(MtxError::DimensionMismatch(
            "slice lengths do not match (ldab, n) for band_multiply_xa"
        ))
    );
    assert_eq!(
        band_multiply_xa(0, 0, 0, &[], 0, &[], &mut b1),
        Err(MtxError::DimensionMismatch(
            "slice lengths do not match (ldab, n) for band_multiply_xa"
        ))
    );
    assert_eq!(b1[0], 1.0);
}

#[test]
fn band_multiply_xa_enforces_exact_minimal_ldab_for_small_n_bands() {
    // n = 1, kl = 1, ku = 0 -> min_ldab = 1 (< kl + ku + 1 = 2).
    let mut b = [99.0_f64];
    band_multiply_xa(1, 1, 0, &[3.25], 1, &[-1.5], &mut b)
        .expect("n=1, kl=1, ku=0, ldab=1");
    assert_eq!(b[0].to_bits(), (-4.875_f64).to_bits());

    // n = 2, kl = 2, ku = 1 -> min_ldab = 1 + min(2, 1) + 1 = 3 (< 4).
    let ab_2x3 = [
        f64::NAN,
        -2.3, // row 0: unused at j=0, A(0,1) at j=1
        1.1,
        3.3, // row 1: A(0,0), A(1,1)
        0.7,
        f64::NEG_INFINITY, // row 2: A(1,0), unused at j=1
    ];
    let mut b2 = [0.0_f64; 2];
    band_multiply_xa(2, 2, 1, &ab_2x3, 3, &[1.3, -0.7], &mut b2)
        .expect("n=2, kl=2, ku=1, ldab=3");
    assert_eq!(
        b2[0].to_bits(),
        (1.3_f64 * 1.1_f64 + (-0.7_f64) * 0.7_f64).to_bits()
    );
    assert_eq!(
        b2[1].to_bits(),
        (1.3_f64 * (-2.3_f64) + (-0.7_f64) * 3.3_f64).to_bits()
    );

    // n = 2, kl = 1, ku = 2 -> min_ldab = 2 + min(1, 1) + 1 = 4; ldab=3 is OOB
    // because (j=0, i=1) accesses row = ku + 1 - 0 = 3.
    let err = band_multiply_xa(2, 1, 2, &[0.0; 6], 3, &[1.0, 1.0], &mut b2);
    assert!(matches!(err, Err(MtxError::InvalidParameter(_))));

    // n = 2, kl = 2, ku = 2 -> min_ldab = 2 + min(2, 1) + 1 = 4 (< kl+ku+1 = 5).
    let ab_2x4 = [
        f64::NAN,
        f64::NAN, // row 0 unused
        f64::NAN,
        1.9, // row 1: A(0,1)
        -0.3,
        -0.1, // row 2: A(0,0), A(1,1)
        2.7,
        f64::NEG_INFINITY, // row 3: A(1,0)
    ];
    band_multiply_xa(2, 2, 2, &ab_2x4, 4, &[0.1, 0.3], &mut b2)
        .expect("n=2, kl=2, ku=2, ldab=4");
    assert_eq!(
        b2[0].to_bits(),
        (0.1_f64 * (-0.3_f64) + 0.3_f64 * 2.7_f64).to_bits()
    );
    assert_eq!(
        b2[1].to_bits(),
        (0.1_f64 * 1.9_f64 + 0.3_f64 * (-0.1_f64)).to_bits()
    );
}

#[test]
fn band_multiply_xa_handles_large_kl_and_rejects_short_ab_or_overflow() {
    let mut b = [0.0_f64; 2];
    // Huge kl saturates safely via kl.min(n - 1) and j.saturating_add(kl).
    let ab = [
        2.0_f64, 3.0, // row 0: A(0,0), A(1,1)
        4.0, 0.0, // row 1: A(1,0), unused
    ];
    band_multiply_xa(2, usize::MAX, 0, &ab, 2, &[1.5, -2.0], &mut b)
        .expect("usize::MAX kl with sufficient ldab=2");
    assert_eq!(
        b[0].to_bits(),
        (1.5_f64 * 2.0_f64 + (-2.0_f64) * 4.0_f64).to_bits()
    );
    assert_eq!(b[1].to_bits(), ((-2.0_f64) * 3.0_f64).to_bits());

    // Overflowing ku returns InvalidParameter instead of panicking.
    let err_ovf =
        band_multiply_xa(2, 0, usize::MAX, &ab, 2, &[1.0, 1.0], &mut b);
    assert!(matches!(err_ovf, Err(MtxError::InvalidParameter(_))));

    // Short ab buffer returns DimensionMismatch.
    let err_short = band_multiply_xa(2, 0, 0, &[1.0], 1, &[1.0, 1.0], &mut b);
    assert!(matches!(err_short, Err(MtxError::DimensionMismatch(_))));
}
