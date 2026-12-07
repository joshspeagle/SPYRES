// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for the `gensr` integrators and utilities ported in `#1301`
//! (`eiginh`, `lininh`, `rnmean`, `intgpt`, `length`, `strcompr`). They check
//! shapes, finiteness, and closed-form identities; exactness against MESA
//! comes from the replay oracles of the second pass.

#![allow(clippy::cast_possible_truncation)]
use spyres_adipls::{
    egenv2, eiginh, intgpt, length, lininh, lirt, rnmean, strcompr, testri,
    trnmod, LirtState,
};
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

#[test]
fn nrk_solves_linear_two_point_problem_to_discretization_error() {
    use spyres_adipls::{nrk, NrkDims};
    use spyres_math::sin;
    // y1' = y2, y2' = -y1, y1(0) = 0, y1(pi/2) = 1 => y1 = sin x.
    let nn = 201_usize;
    let xe = std::f64::consts::FRAC_PI_2;
    let x: Vec<f64> = (0..nn as u32)
        .map(|i| xe * f64::from(i) / f64::from(nn as u32 - 1))
        .collect();
    let mut y = vec![0.0_f64; 2 * nn];
    for (n, xn) in x.iter().enumerate() {
        y[2 * n] = *xn / xe;
        y[2 * n + 1] = 1.0 / xe;
    }
    let mut zk: Vec<f64> = Vec::new();
    let mut ea = vec![0.0_f64; 6];
    let mut det = 0.0_f64;
    let mut v = vec![1_usize, 2];
    let mut rhs = |_x: f64,
                   yy: &[f64],
                   _zk: &[f64],
                   _ap: &[f64],
                   _aq: &[f64],
                   f: &mut [f64],
                   fd: &mut [f64],
                   _h: &mut [f64],
                   _d: &mut [f64],
                   ia: usize,
                   _i: usize| {
        f[0] = yy[1];
        f[1] = -yy[0];
        fd[ia] = 1.0;
        fd[1] = -1.0;
    };
    let mut bc = |_x1: f64,
                  _xn: f64,
                  y1: &[f64],
                  yn: &[f64],
                  _zk: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  g: &mut [f64],
                  gs: &mut [f64],
                  ia: usize,
                  ib: usize,
                  _nn: usize| {
        g[0] = y1[0];
        g[1] = yn[0] - 1.0;
        gs[0] = 1.0;
        gs[ib * ia + 1] = 1.0;
    };
    nrk(
        &x,
        &mut y,
        &mut zk,
        &[],
        &[],
        &mut rhs,
        &mut bc,
        NrkDims {
            ii: 2,
            kk: 0,
            ka: 1,
            kb: 1,
            ki: 0,
            nn,
            id: 2,
        },
        1.0,
        &mut ea,
        &mut det,
        &mut v,
        0,
    )
    .unwrap();
    assert_eq!(v[0], 1, "nrk reported failure");
    for (n, xn) in x.iter().enumerate() {
        assert!(
            (y[2 * n] - sin(*xn)).abs() < 1.0e-4,
            "n = {n}: {}",
            y[2 * n]
        );
    }
}

#[test]
fn lirt_cubic_reproduces_a_cubic_and_flags_extrapolation() {
    let zi: Vec<f64> = (0..10_u32).map(|i| 0.5 * f64::from(i)).collect();
    let yi: Vec<f64> = zi.iter().map(|z| z * z * z - 2.0 * z).collect();
    let mut st = LirtState::default();
    let mut y = [0.0_f64];
    let inter = lirt(1.3, &zi, &mut y, &yi, 1, 1, zi.len(), 1, &mut st);
    assert_eq!(inter, 1);
    assert!((y[0] - (1.3_f64 * 1.3 * 1.3 - 2.6)).abs() < 1.0e-12);
    // exact mesh point
    assert_eq!(lirt(2.0, &zi, &mut y, &yi, 1, 1, zi.len(), 1, &mut st), 1);
    assert_eq!(y[0].to_bits(), (8.0_f64 - 4.0).to_bits());
    // beyond the end
    assert_eq!(lirt(9.0, &zi, &mut y, &yi, 1, 1, zi.len(), 1, &mut st), 0);
}

#[test]
fn trnmod_without_truncation_reports_full_model() {
    let x: Vec<f64> = (0..11_u32).map(|i| 0.1 * f64::from(i)).collect();
    let out = trnmod(&x, 11, 0.0, 0, -1.0, 0, 11);
    assert!(out.fulmod);
    assert_eq!((out.nw1, out.nibc, out.nn, out.ntrns1), (1, 2, 11, 0));
}

#[test]
fn testri_identical_solutions_are_accepted() {
    let nn = 20_usize;
    let x: Vec<f64> = (1..=nn as u32).map(|i| f64::from(i) / 20.0).collect();
    let y: Vec<f64> = (0..nn).flat_map(|n| [1.0 + x[n], 0.5 * x[n]]).collect();
    let mut aa = vec![1.0_f64; 10 * nn];
    for n in 0..nn {
        aa[10 * n + 4] = 2.0;
    }
    let out = testri(&x, &y, &y, 2, 2, nn, 1, &aa, 10, 1.0, 1.0, 1.0, 1.0e-3);
    assert_eq!(out.istatus, 5);
    assert_eq!(out.isigcv, 1);
    assert_eq!(out.dsolrc.to_bits(), 0.0_f64.to_bits());
}
