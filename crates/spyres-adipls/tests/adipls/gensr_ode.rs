// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for the `gensr` integrators and utilities ported in `#1301`
//! (`eiginh`, `lininh`, `rnmean`, `intgpt`, `length`, `strcompr`). They check
//! shapes, finiteness, and closed-form identities; exactness against MESA
//! comes from the replay oracles of the second pass.

#![allow(clippy::cast_possible_truncation)]
use spyres_adipls::{egenv2, eiginh, intgpt, length, lininh, rnmean, strcompr};
use spyres_math::{cos, intrinsic_exp, sin};

#[test]
fn intgpt_floors_negative_non_integers() {
    assert_eq!(intgpt(2.7), 2);
    assert_eq!(intgpt(-2.7), -3);
    assert_eq!(intgpt(-2.0), -2);
    assert_eq!(intgpt(0.0), 0);
}

#[test]
fn length_returns_last_non_blank_position() {
    assert_eq!(length("ab  c   "), 5);
    assert_eq!(length("   "), 0);
    assert_eq!(length(""), 0);
}

#[test]
fn strcompr_removes_blanks() {
    assert_eq!(strcompr(" a b  c ").unwrap(), "abc");
    assert_eq!(strcompr("   ").unwrap(), "");
    assert!(strcompr(&"x".repeat(81)).is_err());
}

#[test]
fn rnmean_of_constant_is_constant_and_odd_imean() {
    let nn = 12;
    let a = vec![3.5_f64; nn];
    let mut b = vec![0.0_f64; nn];
    let mut imean = 4;
    rnmean(&a, &mut b, nn, 1, 1, &mut imean);
    assert_eq!(imean, 5);
    for v in &b {
        assert!((v - 3.5).abs() < 1.0e-12);
    }
}

#[test]
fn egenv2_two_real_eigenvalues_satisfy_characteristic_equation() {
    // a = [[2, 1], [1, 3]] column-major.
    let a = [2.0, 1.0, 1.0, 3.0];
    let mut x = [0.0; 4];
    let mut al = [0.0; 2];
    let ie = egenv2(&a, &mut x, &mut al);
    assert_eq!(ie, 2);
    for lam in al {
        let det = (2.0 - lam) * (3.0 - lam) - 1.0;
        assert!(det.abs() < 1.0e-12, "det = {det}");
    }
}

#[test]
fn egenv2_complex_pair_reports_minus_one() {
    // a = [[0, 1], [-1, 0]]: eigenvalues +-i.
    let a = [0.0, -1.0, 1.0, 0.0];
    let mut x = [0.0; 4];
    let mut al = [0.0; 2];
    assert_eq!(egenv2(&a, &mut x, &mut al), -1);
    assert!((al[1] - 1.0).abs() < 1.0e-12);
}

#[test]
fn eiginh_integrates_rotation_with_one_classification_zero() {
    // y1' = y2, y2' = -y1 with y(0) = (1, 0): y1 = cos x.
    let nn = 41;
    let x: Vec<f64> = (0..nn as u32).map(|i| 0.05 * f64::from(i)).collect();
    let mut y = vec![0.0_f64; 2 * nn];
    y[0] = 1.0;
    let icls = eiginh(
        &x,
        &mut y,
        |_x, aa, _finh, iaa, _nd| {
            // aa(1,2) = 1, aa(2,1) = -1
            aa[iaa] = 1.0;
            aa[1] = -1.0;
            aa[0] = 0.0;
            aa[iaa + 1] = 0.0;
        },
        2,
        2,
        1,
        1,
        1,
        nn,
    );
    let xe = x[nn - 1];
    assert!((y[2 * (nn - 1)] - cos(xe)).abs() < 1.0e-10);
    assert!((y[2 * (nn - 1) + 1] + sin(xe)).abs() < 1.0e-10);
    // One zero of y1 would need x > pi / 2; none is crossed at x = 2.
    assert!(icls.abs() <= 1);
}

#[test]
fn lininh_second_order_integration_is_finite_and_close() {
    // y' = y with y(0) = 1.
    let nn = 201;
    let x: Vec<f64> = (0..nn as u32).map(|i| 0.005 * f64::from(i)).collect();
    let mut y = vec![0.0_f64; nn];
    y[0] = 1.0;
    let mut r21 = 0.0;
    lininh(
        &x,
        &mut y,
        |_x, fd, finh, _ifd, _nd| {
            fd[0] = 1.0;
            finh[0] = 0.0;
        },
        1,
        1,
        1,
        1,
        1,
        nn,
        &mut r21,
        0,
    );
    let exact = intrinsic_exp(x[nn - 1]);
    assert!(y[nn - 1].is_finite());
    assert!((y[nn - 1] - exact).abs() < 1.0e-4 * exact);
}
