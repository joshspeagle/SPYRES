// SPDX-License-Identifier: GPL-3.0-or-later
//! Smoke tests for the `gensr` integrators and utilities ported in `#1301`
//! (`eiginh`, `lininh`, `rnmean`, `intgpt`, `length`, `strcompr`). They check
//! shapes, finiteness, and closed-form identities; exactness against MESA
//! comes from the replay oracles of the second pass.

#![allow(clippy::cast_possible_truncation)]
#![allow(clippy::many_single_char_names)]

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
    let err = strcompr(&"x".repeat(81)).expect_err("81 characters overflow s1");
    assert!(format!("{err:?}").contains("#1484"), "{err:?}");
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
        0,
        &mut y,
        0,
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
    )
    .unwrap();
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
        0,
        &mut y,
        0,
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
    )
    .unwrap();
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

#[test]
fn nrkm_single_region_solves_linear_two_point_problem() {
    use spyres_adipls::{nrkm, NrkmBcOut, NrkmDims, NrkmState};
    use spyres_math::sin;
    // y1' = y2, y2' = -y1, y1(0) = 0, y1(pi/2) = 1 => y1 = sin x.
    let nn = 201_usize;
    let xe = std::f64::consts::FRAC_PI_2;
    let x: Vec<f64> = (0..nn as u32)
        .map(|i| xe * f64::from(i) / f64::from(nn as u32 - 1))
        .collect();
    let mut y = vec![0.0_f64; 4 * nn];
    let mut zk = [0.0_f64];
    let mut ea = vec![0.0_f64; 100];
    let mut det = 0.0_f64;
    let mut v = [1_i64, 2, 0, 0, 0, 0, 0, 0];
    let mut st = NrkmState::default();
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
                   _n: usize,
                   _nu: usize| {
        fd[ia] = 1.0;
        fd[1] = -1.0;
        f[0] = yy[1];
        f[1] = -yy[0];
    };
    let mut bc = |_x1: f64,
                  _x2: f64,
                  y1: &[f64],
                  y2: &[f64],
                  _zk1: &[f64],
                  _zk2: &[f64],
                  _ap: &[f64],
                  _aq: &[f64],
                  g: &mut [f64],
                  gs: &mut [f64],
                  ia: usize,
                  _n: usize,
                  iq: usize| {
        if iq == 1 {
            g[0] = y1[0];
            gs[0] = 1.0;
            NrkmBcOut {
                km: 1,
                ii: 2,
                kk: 0,
                nn,
            }
        } else {
            g[0] = y2[0] - 1.0;
            gs[0] = 1.0;
            let _ = ia;
            NrkmBcOut::default()
        }
    };
    nrkm(
        &x,
        &mut y,
        &mut zk,
        &[],
        &[],
        &mut rhs,
        &mut bc,
        NrkmDims {
            ii: 2,
            kk: 0,
            nr: 1,
            ki: 0,
            nn,
            id: 4,
        },
        1.0,
        &mut ea,
        &mut det,
        &mut v,
        &mut st,
    )
    .unwrap();
    assert_ne!(v[0], 0);
    assert!(st.nrkwsa > 0 && st.nrkwsp == st.nrkwsa);
    for (n, xn) in x.iter().enumerate() {
        assert!((y[4 * n] - sin(*xn)).abs() < 2.0e-4, "n = {n}");
    }
}

#[test]
fn bcnrk_and_bcnrm_set_documented_boundary_rows() {
    use spyres_adipls::{bcnrk, bcnrm};
    let mut cbc = [[0.0_f64; 4]; 4];
    for (i, row) in cbc.iter_mut().enumerate() {
        for (j, c) in row.iter_mut().enumerate() {
            *c = f64::from(10 * (i as u32 + 1) + j as u32 + 1);
        }
    }
    let y1 = [1.0_f64, 2.0, 3.0, 4.0];
    let y2 = [5.0_f64, 6.0, 7.0, 8.0];
    let mut g = [0.0_f64; 8];
    let mut gd = [0.0_f64; 64];
    // single region, outer boundary, interior conditions: ka = ii/2 rows.
    let o = bcnrk(&cbc, 1, 77, 4, &y1, &y2, &mut g, &mut gd, 8, 1);
    assert_eq!((o.km, o.ii, o.kk, o.nn), (2, 4, 0, 77));
    assert_eq!(g[0], 11.0 * 1.0 + 12.0 * 2.0 + 13.0 * 3.0 + 14.0 * 4.0);
    assert_eq!(gd[1], 21.0);
    // two regions, final call (iq = 3): normalization then rows 3.. of cbc.
    let mut g2 = [0.0_f64; 8];
    let mut gd2 = [0.0_f64; 64];
    let o = bcnrm(&cbc, 5, 6, 4, &y1, &y2, &mut g2, &mut gd2, 8, 3);
    assert_eq!(o.km, 0);
    assert_eq!(g2[0], 4.0);
    assert_eq!(gd2[0], 1.0);
    assert_eq!(g2[1], 31.0 * 5.0 + 32.0 * 6.0 + 33.0 * 7.0 + 34.0 * 8.0);
    // two regions, second region (iq = 2): continuity rows.
    let mut g3 = [0.0_f64; 8];
    let mut gd3 = [0.0_f64; 64];
    let o = bcnrm(&cbc, 5, 6, 4, &y1, &y2, &mut g3, &mut gd3, 8, 2);
    assert_eq!((o.km, o.ii, o.kk, o.nn), (3, 4, 0, 6));
    assert_eq!(g3[0], 1.0 - 5.0);
    assert_eq!(g3[1], 3.0 - 7.0);
    assert_eq!(gd3[8 * 4], -1.0);
    assert_eq!(gd3[0], 1.0);
}

#[test]
fn stcvzb_inserts_boundary_point_between_mesh_points() {
    use spyres_adipls::stcvzb;
    let x0 = [0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5];
    let mut x = x0.to_vec();
    x.push(0.0);
    let mut aa = vec![0.0_f64; 5 * 7];
    for (n, a4) in [0.5_f64, 0.5, 0.1, 0.0, 0.0, 0.0].iter().enumerate() {
        aa[5 * n + 3] = *a4;
        aa[5 * n] = f64::from(n as u32);
    }
    let (mut nn, mut ncb1) = (6_usize, 0_usize);
    stcvzb(&mut x, &mut aa, &mut nn, 5, &mut ncb1).unwrap();
    assert_eq!((nn, ncb1), (7, 4));
    assert!((x[3] - 0.225).abs() < 1.0e-15);
    assert_eq!(x[4], 0.3);
    assert_eq!(aa[5 * 3 + 3], 0.0);
    // no boundary found: unchanged
    let mut x2 = x0.to_vec();
    let mut aa2 = vec![0.0_f64; 5 * 6];
    let (mut nn2, mut c2) = (6_usize, 9_usize);
    stcvzb(&mut x2, &mut aa2, &mut nn2, 5, &mut c2).unwrap();
    assert_eq!((nn2, c2), (6, 0));
}

#[test]
fn tstaml_and_resexp_reset_and_expand_centre() {
    use spyres_adipls::{resexp, tstaml};
    let mut x = [0.0_f64, 0.0, 0.5];
    tstaml(&mut x, 3).unwrap();
    assert_eq!(x, [0.0, 1.0, 0.5]);
    // ioldex = 1: quadratic expansion of rows 1, 3, 4, 5 about the centre.
    let x = [0.0_f64, 0.2, 0.4];
    let iaa = 5;
    let mut aa = vec![0.0_f64; iaa * 3];
    for n in 0..3 {
        let x2 = x[n] * x[n];
        aa[iaa * n] = 2.0 + 3.0 * x2;
        aa[iaa * n + 2] = 5.0 + 7.0 * x2;
        aa[iaa * n + 3] = 11.0 * x2;
        aa[iaa * n + 4] = 1.0 + 0.5 * x2;
    }
    let xn = [0.0_f64, 0.1, 0.3];
    let mut an = vec![0.0_f64; iaa * 3];
    let data = [1.0e33, 7.0e10, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    resexp(&x, &aa, iaa, &xn, &mut an, 3, iaa, &data, 1).unwrap();
    for n in 0..2 {
        let x2 = xn[n] * xn[n];
        assert!((an[iaa * n] - (2.0 + 3.0 * x2)).abs() < 1.0e-14);
        assert!((an[iaa * n + 2] - (5.0 + 7.0 * x2)).abs() < 1.0e-14);
        assert!((an[iaa * n + 3] - 11.0 * x2).abs() < 1.0e-14);
    }
    assert_eq!(an[iaa * 2], 0.0);
}

#[test]
fn test_mono_repairs_non_monotonic_xsi_and_rseta4_is_identity_without_reset() {
    use spyres_adipls::{rseta4, test_mono};
    let x = [0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let xn = [1.0_f64; 7];
    let mut xsi = [0.0_f64, 0.1, 0.2, 0.3, 0.25, 0.5, 0.6];
    test_mono(&x, &xn, &mut xsi, 7).unwrap();
    // violation at n=5: xsi1(5)=xsi1(4)+0.5*0.1*2 uses xsi1(4)=xsi(4)
    assert_eq!(xsi[0], 0.0);
    assert!(xsi[4] > xsi[3]);
    // monotonic input is unchanged
    let mut xsi2 = [0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    test_mono(&x, &xn, &mut xsi2, 7).unwrap();
    assert_eq!(xsi2[2..], [0.2, 0.3, 0.4, 0.5, 0.6]);
    // rseta4 with A4/x^2 constant leaves aa unchanged
    let xx = [0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5];
    let mut aa = vec![0.0_f64; 5 * 6];
    for n in 1..6 {
        aa[5 * n + 3] = 2.0 * xx[n] * xx[n];
    }
    let before = aa.clone();
    let mut data = [0.0_f64; 8];
    data[5] = 2.0;
    rseta4(&xx, &mut aa, 6, &mut data, 5, 0).unwrap();
    assert_eq!(aa, before);
}
