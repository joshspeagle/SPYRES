// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted behavioral, oracle, and error-path tests for `spyres-mtx` LAPACK
//! (`aux`, `blas`, `lu`, `larfb`, `orm`, `orgqr`, `eig`, `eig_swap`) and `zlapack_unwired`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use spyres_mtx::band_lapack::{dlantb, dlatbs, dtbsv};
use spyres_mtx::lapack::{
    aux::{
        dlacn2, dladiv, dlange, dlantr, dlapy2, dlaqge, dlarfg, dlartg, dlas2, dlasr, dlassq,
        dlasv2, dlatrs, dgeequ, iladlc, iladlr, Lacn2State,
    },
    blas::{dasum, daxpy, dcopy, ddot, dgemm, dgemv, dger, dnrm2, drot_in, dscal, dswap_in, dtrmm, dtrmv, dtrsm, dtrsv, idamax},
    eig::{
        dhseqr, dlaln2, dlanv2, dgebak, dgebal, dgeev, dgehd2, dgehrd, dorghr, dlascl_g, dlaset,
        dtrevc3,
    },
    eig_swap::{dlaexc, dlarfx, dlasy2, dtrexc},
    ilaenv_mnthr, ilaenv_nb, ix,
    larfb::{dlarfb, dlarft},
    lu::{dgecon, dgerfs, dgesvx, dgetrf, dgetrs},
    orgqr::{dorg2r, dorgqr},
    orm::{dorm2r, dormhr, dormqr},
    LapackError,
};
use spyres_mtx::zlapack_unwired::{
    dcabs1, izamax, zgbtf2, zgbtrf, zgbtrs, zgetrf, zgetrf2, zgetrs, zlaswp, Cplx,
};

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual}, expected={expected}, diff={}",
        (actual - expected).abs()
    );
}

#[test]
fn lapack_mod_errors_and_ilaenv_cover_variants() {
    let e1 = LapackError::IllegalArgument {
        routine: "TEST",
        info: -2,
    };
    let e2 = LapackError::UnportedPath {
        routine: "TEST",
        lines: "10-20",
    };
    assert!(e1.to_string().contains("INFO = -2"));
    assert!(e2.to_string().contains("10-20"));
    assert_eq!(ilaenv_nb("DGEQRF"), 32);
    assert_eq!(ilaenv_nb("UNKNOWN"), 1);
    assert_eq!(ilaenv_mnthr(10, 12), 16);
}

#[test]
fn zlapack_complex_dense_blocked_and_error_paths_work() {
    let z0 = Cplx::new(0.0, 0.0);
    assert!(z0.is_zero());
    let z1 = Cplx::new(3.0, -4.0);
    assert_eq!(z1.conj(), Cplx::new(3.0, 4.0));
    assert_eq!(dcabs1(z1), 7.0);
    assert_eq!(izamax(0, &[z1], 1), 0);
    assert_eq!(izamax(1, &[z1], 1), 1);
    assert_eq!(izamax(2, &[z1, Cplx::new(0.0, 0.0), Cplx::new(-5.0, 4.0)], 2), 2);

    // Blocked zgetrf (n = 70 > NB = 64) + multi-RHS zgetrs across N/T/C
    let n = 70_usize;
    let nrhs = 3_usize;
    let mut a_orig = vec![Cplx::new(0.0, 0.0); n * n];
    for j in 0..n {
        for i in 0..n {
            let re = if i == j {
                50.0 + (i as f64) * 0.25
            } else {
                0.05 * (((i * 7 + j * 3) % 11) as f64 - 5.0)
            };
            let im = if i == j {
                3.0
            } else {
                0.04 * (((i * 5 + j * 11) % 9) as f64 - 4.0)
            };
            a_orig[ix(i + 1, j + 1, n)] = Cplx::new(re, im);
        }
    }
    // Force row swap on col 1 across panel boundary
    a_orig[ix(68, 1, n)] = Cplx::new(120.0, 10.0);

    let mut af = a_orig.clone();
    let mut ipiv = vec![0_usize; n];
    let info = zgetrf(n, n, &mut af, n, &mut ipiv).expect("blocked zgetrf");
    assert_eq!(info, 0);

    let mut x_true = vec![Cplx::new(0.0, 0.0); n * nrhs];
    for rhs in 0..nrhs {
        for j in 0..n {
            x_true[ix(j + 1, rhs + 1, n)] =
                Cplx::new(1.0 + 0.03 * (j as f64), -0.5 + 0.02 * (rhs as f64));
        }
    }

    for &trans in b"NTC" {
        let mut b = vec![Cplx::new(0.0, 0.0); n * nrhs];
        for rhs in 0..nrhs {
            for i in 0..n {
                let mut sum = Cplx::new(0.0, 0.0);
                for j in 0..n {
                    let aij = match trans {
                        b'N' => a_orig[ix(i + 1, j + 1, n)],
                        b'T' => a_orig[ix(j + 1, i + 1, n)],
                        _ => a_orig[ix(j + 1, i + 1, n)].conj(),
                    };
                    sum = sum + aij * x_true[ix(j + 1, rhs + 1, n)];
                }
                b[ix(i + 1, rhs + 1, n)] = sum;
            }
        }
        zgetrs(trans, n, nrhs, &af, n, &ipiv, &mut b, n).expect("zgetrs");
        for k in 0..b.len() {
            assert_near(b[k].re, x_true[k].re, 1e-10, "zgetrs re");
            assert_near(b[k].im, x_true[k].im, 1e-10, "zgetrs im");
        }
    }

    // Backward zlaswp + singular zgetrf2 + zero dims + errors
    let mut small = vec![Cplx::new(1.0, 0.0); 4];
    zlaswp(2, &mut small, 2, 1, 2, &[2, 2], -1);
    let mut sing = vec![Cplx::new(0.0, 0.0); 4];
    let mut ip2 = [0_usize; 2];
    assert_eq!(zgetrf2(2, 2, &mut sing, 2, &mut ip2).expect("sing"), 1);
    assert_eq!(zgetrf(0, 0, &mut sing, 1, &mut []).expect("n=0"), 0);
    assert!(zgetrf2(2, 2, &mut sing, 1, &mut ip2).is_err());
    assert!(zgetrf(2, 2, &mut sing, 1, &mut ip2).is_err());
    assert!(zgetrs(b'X', 2, 1, &sing, 2, &ip2, &mut small, 2).is_err());
    assert!(zgetrs(b'N', 2, 1, &sing, 1, &ip2, &mut small, 2).is_err());
    assert!(zgetrs(b'N', 2, 1, &sing, 2, &ip2, &mut small, 1).is_err());
    zgetrs(b'N', 0, 1, &sing, 1, &[], &mut small, 1).expect("zgetrs n=0");
}

#[test]
fn zlapack_blocked_band_and_solve_trans_variants_work() {
    // Blocked zgbtrf requires ku > 64 and kl >= 32 (nb = 32 <= kl)
    let n = 108_usize;
    let kl = 34_usize;
    let ku = 66_usize;
    let kv = kl + ku;
    let ldab = 2 * kl + ku + 1;
    let nrhs = 3_usize;

    let band_entry = |i: usize, j: usize| -> Option<Cplx> {
        if i > j + kl || j > i + ku {
            return None;
        }
        let d = (i as isize) - (j as isize);
        if d == 0 {
            Some(Cplx::new(40.0 + (i as f64) * 0.2, 2.0))
        } else if j == 1 && i == kl + 1 {
            // Pivot at bottom row of band on column 1
            Some(Cplx::new(90.0, 5.0))
        } else if j == 2 && i == kl {
            // Intermediate row swap
            Some(Cplx::new(85.0, -3.0))
        } else if i.abs_diff(j) <= 3 || (j + 65 == i + 2) || (i + 33 == j) {
            let val = 0.08 * (((i * 13 + j * 7) % 17) as f64 - 8.0);
            Some(Cplx::new(val, 0.03 * (d as f64)))
        } else {
            Some(Cplx::new(1e-3, -1e-3))
        }
    };

    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    for j in 1..=n {
        for i in 1..=n {
            if let Some(v) = band_entry(i, j) {
                ab[ix(kv + 1 + i - j, j, ldab)] = v;
            }
        }
    }
    // Small pivot column mid-band to force jp + jj - 1 >= j + kl (work31 branch)
    ab[ix(kv + 1, 35, ldab)] = Cplx::new(0.01, 0.0);
    ab[ix(kv + 1 + kl, 35, ldab)] = Cplx::new(200.0, 4.0);
    let band_val = |i: usize, j: usize| -> Cplx {
        if i > j + kl || j > i + ku {
            Cplx::new(0.0, 0.0)
        } else if j == 35 && i == 35 {
            Cplx::new(0.01, 0.0)
        } else if j == 35 && i == 35 + kl {
            Cplx::new(200.0, 4.0)
        } else {
            band_entry(i, j).unwrap_or(Cplx::new(0.0, 0.0))
        }
    };

    let mut ipiv = vec![0_usize; n];
    let info = zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ipiv).expect("blocked zgbtrf");
    assert_eq!(info, 0);

    let mut x_true = vec![Cplx::new(0.0, 0.0); n * nrhs];
    for rhs in 0..nrhs {
        for i in 0..n {
            x_true[ix(i + 1, rhs + 1, n)] =
                Cplx::new(0.5 + 0.01 * (i as f64), -0.3 + 0.05 * (rhs as f64));
        }
    }

    for &trans in b"NTC" {
        let mut b = vec![Cplx::new(0.0, 0.0); n * nrhs];
        for rhs in 0..nrhs {
            for i in 1..=n {
                let mut sum = Cplx::new(0.0, 0.0);
                for j in 1..=n {
                    let aij = match trans {
                        b'N' => band_val(i, j),
                        b'T' => band_val(j, i),
                        _ => band_val(j, i).conj(),
                    };
                    if !aij.is_zero() {
                        sum = sum + aij * x_true[ix(j, rhs + 1, n)];
                    }
                }
                b[ix(i, rhs + 1, n)] = sum;
            }
        }
        zgbtrs(trans, n, kl, ku, nrhs, &ab, ldab, &ipiv, &mut b, n).expect("zgbtrs");
        for k in 0..b.len() {
            assert_near(b[k].re, x_true[k].re, 1e-8, "zgbtrs re");
            assert_near(b[k].im, x_true[k].im, 1e-8, "zgbtrs im");
        }
    }

    // Unblocked zgbtf2 + zero/singular/error checks
    let mut small_ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    let mut ip3 = [0_usize; 3];
    assert_eq!(zgbtf2(3, 3, 1, 1, &mut small_ab, 4, &mut ip3).expect("sing band"), 1);
    assert_eq!(zgbtf2(0, 0, 1, 1, &mut small_ab, 4, &mut []).expect("m=0"), 0);
    assert_eq!(zgbtrf(0, 0, 1, 1, &mut small_ab, 4, &mut []).expect("m=0"), 0);
    let mut small_b = vec![Cplx::new(0.0, 0.0); 3];
    assert!(zgbtf2(3, 3, 1, 1, &mut small_ab, 2, &mut ip3).is_err());
    assert!(zgbtrf(3, 3, 1, 1, &mut small_ab, 2, &mut ip3).is_err());
    assert!(zgbtrs(b'X', 3, 1, 1, 1, &small_ab, 4, &ip3, &mut small_b, 3).is_err());
    assert!(zgbtrs(b'N', 3, 1, 1, 1, &small_ab, 2, &ip3, &mut small_b, 3).is_err());
    assert!(zgbtrs(b'N', 3, 1, 1, 1, &small_ab, 4, &ip3, &mut small_b, 1).is_err());
    zgbtrs(b'N', 0, 1, 1, 1, &small_ab, 4, &[], &mut small_b, 1).expect("n=0");
}

#[test]
fn lapack_dgeev_large_and_scaled_matrices_exercise_blocked_eig() {
    // N = 140 exceeds NX128 = 128 in dgehrd (hits dlahr2 + dlarfb + dlaqr04 + dlaqr5)
    let n = 140_usize;
    let mut a = vec![0.0_f64; n * n];
    for j in 0..n {
        for i in 0..n {
            let v = if i == j {
                ((i % 7) as f64) - 3.0
            } else {
                0.05 * (((i * 11 + j * 17) % 19) as f64 - 9.0) / (1.0 + (i.abs_diff(j) as f64))
            };
            a[ix(i + 1, j + 1, n)] = v;
        }
    }
    // Inject isolated boundary eigenvalues at 1 and n plus varied row scales for dgebal
    for j in 1..n {
        a[ix(1, j + 1, n)] = 0.0;
    }
    a[ix(1, 1, n)] = 12.5;
    for i in 0..n - 1 {
        a[ix(i + 1, n, n)] = 0.0;
    }
    a[ix(n, n, n)] = -7.25;

    let a_orig = a.clone();
    let mut vl = vec![0.0_f64; n * n];
    let mut vr = vec![0.0_f64; n * n];
    let lwork = n * 40;
    let res = dgeev(b'V', b'V', n, &mut a, n, &mut vl, n, &mut vr, n, lwork).expect("dgeev 140");
    assert_eq!(res.info, 0);

    // Check A * vr = vr * Lambda on all real and complex conjugate pairs
    let mut j = 0_usize;
    while j < n {
        if res.wi[j] == 0.0 {
            let lam = res.wr[j];
            let mut max_res = 0.0_f64;
            for i in 0..n {
                let mut av = 0.0_f64;
                for k in 0..n {
                    av += a_orig[ix(i + 1, k + 1, n)] * vr[ix(k + 1, j + 1, n)];
                }
                max_res = max_res.max((av - lam * vr[ix(i + 1, j + 1, n)]).abs());
            }
            assert!(max_res < 1e-8, "real right eigpair {j}: {max_res}");
            j += 1;
        } else {
            let wr = res.wr[j];
            let wi = res.wi[j];
            let mut max_res = 0.0_f64;
            for i in 0..n {
                let mut av_re = 0.0_f64;
                let mut av_im = 0.0_f64;
                for k in 0..n {
                    let aik = a_orig[ix(i + 1, k + 1, n)];
                    av_re += aik * vr[ix(k + 1, j + 1, n)];
                    av_im += aik * vr[ix(k + 1, j + 2, n)];
                }
                let lv_re = wr * vr[ix(i + 1, j + 1, n)] - wi * vr[ix(i + 1, j + 2, n)];
                let lv_im = wi * vr[ix(i + 1, j + 1, n)] + wr * vr[ix(i + 1, j + 2, n)];
                max_res = max_res.max((av_re - lv_re).abs()).max((av_im - lv_im).abs());
            }
            assert!(max_res < 1e-8, "complex right eigpair {j}: {max_res}");
            j += 2;
        }
    }

    // Eigenvalues-only (N, N) on tiny (1e-200) & huge (1e200) matrices for dlascl_g scaling
    for scale in [1e-200_f64, 1e200_f64] {
        let m = 6_usize;
        let mut mat = vec![0.0_f64; m * m];
        for c in 0..m {
            for r in 0..m {
                mat[ix(r + 1, c + 1, m)] = scale * (((r + 2 * c) % 5) as f64 - 1.5);
            }
            mat[ix(c + 1, c + 1, m)] = scale * (4.0 + c as f64);
        }
        let mut dum = [0.0_f64; 1];
        let mut dum2 = [0.0_f64; 1];
        let out = dgeev(b'N', b'N', m, &mut mat, m, &mut dum, 1, &mut dum2, 1, 3 * m)
            .expect("dgeev scaled");
        assert_eq!(out.info, 0);
    }

    // N = 0 early return + error variants
    let mut empty_a = [];
    let mut empty_vl = [];
    let mut empty_vr = [];
    let out0 = dgeev(b'N', b'N', 0, &mut empty_a, 1, &mut empty_vl, 1, &mut empty_vr, 1, 1)
        .expect("n=0");
    assert_eq!(out0.wr.len(), 0);
    assert!(dgeev(b'X', b'N', 2, &mut a, 2, &mut vl, 1, &mut vr, 1, 10).is_err());
    assert!(dgeev(b'N', b'X', 2, &mut a, 2, &mut vl, 1, &mut vr, 1, 10).is_err());
    assert!(dgeev(b'N', b'N', 2, &mut a, 1, &mut vl, 1, &mut vr, 1, 10).is_err());
    assert!(dgeev(b'V', b'N', 2, &mut a, 2, &mut vl, 1, &mut vr, 1, 10).is_err());
    assert!(dgeev(b'N', b'V', 2, &mut a, 2, &mut vl, 1, &mut vr, 1, 10).is_err());
    assert!(dgeev(b'V', b'N', 2, &mut a, 2, &mut vl, 2, &mut vr, 1, 4).is_err());
}

#[test]
fn lapack_dtrevc3_dlaln2_dlanv2_and_eig_swap_cover_variants() {
    // 6x6 real Schur matrix with real + complex 2x2 diagonal blocks
    let n = 6_usize;
    #[rustfmt::skip]
    let t_mat = vec![
        // col 1..6 (col-major): blocks [2.0], [1, -3; 2, 1], [-4.0], [0.5, -1.5; 1.5, 0.5]
        2.0,  0.0,  0.0, 0.0,  0.0, 0.0,
        0.4,  1.0,  2.0, 0.0,  0.0, 0.0,
       -0.2, -3.0,  1.0, 0.0,  0.0, 0.0,
        0.1,  0.3, -0.5, -4.0, 0.0, 0.0,
        0.2, -0.1,  0.4, 0.3,  0.5, 1.5,
       -0.3,  0.2, -0.2, -0.1, -1.5, 0.5,
    ];
    let mut sel = vec![true, true, false, false, false, true];
    let mut vl = vec![0.0_f64; n * n];
    let mut vr = vec![0.0_f64; n * n];
    // Query
    let (m_q, _) = dtrevc3(b'B', b'A', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, n, n, -1)
        .expect("query");
    assert_eq!(m_q, n);
    // Selected columns covering real, first-of-pair, second-of-pair
    let mut sel_s = vec![true, false, true, false, false, true];
    let (m_s, _) = dtrevc3(
        b'B',
        b'S',
        &mut sel_s,
        n,
        &t_mat,
        n,
        &mut vl,
        n,
        &mut vr,
        n,
        n,
        (3 * n) as isize,
    )
    .expect("dtrevc3 S");
    assert_eq!(m_s, 5);
    assert!(sel_s[1] && !sel_s[2] && sel_s[4] && !sel_s[5]);

    // Blocked back-transform (nb >= 8 requires lwork >= n + 16*n = 17*n) with identity Q
    for side in *b"BLR" {
        dlaset(b'A', n, n, 0.0, 1.0, &mut vl, n);
        dlaset(b'A', n, n, 0.0, 1.0, &mut vr, n);
        let lw_blocked = (n + 2 * n * 10) as isize;
        let (m_b, _) = dtrevc3(
            side,
            b'B',
            &mut sel,
            n,
            &t_mat,
            n,
            &mut vl,
            n,
            &mut vr,
            n,
            n,
            lw_blocked,
        )
        .expect("dtrevc3 B blocked");
        assert_eq!(m_b, n);
    }

    // dtrevc3 errors
    assert!(dtrevc3(b'X', b'A', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, n, n, 30).is_err());
    assert!(dtrevc3(b'R', b'X', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, n, n, 30).is_err());
    assert!(dtrevc3(b'R', b'A', &mut sel, n, &t_mat, 1, &mut vl, n, &mut vr, n, n, 30).is_err());
    assert!(dtrevc3(b'L', b'A', &mut sel, n, &t_mat, n, &mut vl, 1, &mut vr, n, n, 30).is_err());
    assert!(dtrevc3(b'R', b'A', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, 1, n, 30).is_err());
    assert!(dtrevc3(b'R', b'A', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, n, 2, 30).is_err());
    assert!(dtrevc3(b'R', b'A', &mut sel, n, &t_mat, n, &mut vl, n, &mut vr, n, n, 2).is_err());

    // dlaln2 (na=1,2 x nw=1,2 x ltrans=false,true, singular perturbation + scaling)
    for ltrans in [false, true] {
        for na in [1_usize, 2] {
            for nw in [1_usize, 2] {
                let a = [3.0, -1.0, 2.0, 4.0];
                let b = [1.0, -2.0, 0.5, 3.0];
                let mut x = [0.0; 4];
                let (sc, xnorm, _info) = dlaln2(
                    ltrans, na, nw, 1e-12, 1.0, &a, 2, 0.5, 0.25, &b, 2, 1.0, 0.25, &mut x, 2,
                );
                assert!(sc > 0.0 && sc <= 1.0 && xnorm >= 0.0);
            }
        }
    }
    let mut x_sing = [0.0; 4];
    let (_, _, info_s) = dlaln2(
        false,
        2,
        2,
        1e-4,
        1.0,
        &[1.0, 0.0, 0.0, 1.0],
        2,
        1.0,
        0.0,
        &[1e290, 0.0, 0.0, 1.0],
        2,
        1.0,
        0.0,
        &mut x_sing,
        2,
    );
    assert_eq!(info_s, 1);

    // dlanv2 cases: real, complex conjugate, equal diagonals, sign flips
    let _ = dlanv2(1.0, 0.0, 0.0, 2.0);
    let _ = dlanv2(1.0, 2.0, -2.0, 1.0);
    let _ = dlanv2(3.0, 1e-17, 1e-17, 3.0);
    let _ = dlanv2(-2.0, 4.0, 3.0, 5.0);

    // dlasy2 cases (n1,n2 in {1,2} x ltranl,ltranr x isgn=1,-1) + dlaexc + dlarfx
    let tl = [4.0, 0.3, -0.2, 5.0];
    let tr = [-2.0, 0.1, -0.4, -3.0];
    let brhs = [1.0, 2.0, -1.0, 0.5];
    let mut xout = [0.0; 4];
    for ltranl in [false, true] {
        for ltranr in [false, true] {
            for isgn in [1, -1] {
                for n1 in [1_usize, 2] {
                    for n2 in [1_usize, 2] {
                        let (sc, _, _) =
                            dlasy2(ltranl, ltranr, isgn, n1, n2, &tl, 2, &tr, 2, &brhs, 2, &mut xout, 2);
                        assert!(sc > 0.0 && sc <= 1.0);
                    }
                }
            }
        }
    }
    let mut work_fx = vec![0.0_f64; 12];
    let mut c_fx = vec![1.0_f64; 11 * 11];
    let v11 = vec![0.25_f64; 11];
    dlarfx(b'L', 11, 4, &v11, 0.5, &mut c_fx, 11, &mut work_fx).expect("dlarfx L");
    dlarfx(b'R', 4, 11, &v11, 0.5, &mut c_fx, 4, &mut work_fx).expect("dlarfx R");
    let mut q_ex = vec![0.0_f64; 16];
    let mut t_ex = t_mat[..16].to_vec();
    for i in 0..4 {
        t_ex[ix(i + 1, i + 1, 4)] = (i + 1) as f64;
        q_ex[ix(i + 1, i + 1, 4)] = 1.0;
    }
    let mut w_ex = vec![0.0_f64; 16];
    assert_eq!(dlaexc(true, 4, &mut t_ex, 4, &mut q_ex, 4, 1, 2, 1, &mut w_ex), Ok(0));

    // dtrexc forward and backward swaps with mixed 1x1 + 2x2 Schur blocks
    let mut t_exc = t_mat.clone();
    let mut q_exc = vec![0.0_f64; n * n];
    dlaset(b'A', n, n, 0.0, 1.0, &mut q_exc, n);
    let mut w_exc = vec![0.0_f64; n];
    let _ = dtrexc(b'V', n, &mut t_exc, n, &mut q_exc, n, 1, 6, &mut w_exc).expect("dtrexc 1->6");
    let _ = dtrexc(b'V', n, &mut t_exc, n, &mut q_exc, n, 5, 1, &mut w_exc).expect("dtrexc 5->1");
    let _ = dtrexc(b'N', 1, &mut [1.0], 1, &mut [1.0], 1, 1, 1, &mut w_exc).expect("dtrexc n=1");
    assert!(dtrexc(b'X', n, &mut t_exc, n, &mut q_exc, n, 1, 2, &mut w_exc).is_err());
    assert!(dtrexc(b'V', n, &mut t_exc, 1, &mut q_exc, n, 1, 2, &mut w_exc).is_err());
    assert!(dtrexc(b'V', n, &mut t_exc, n, &mut q_exc, 1, 1, 2, &mut w_exc).is_err());
    assert!(dtrexc(b'V', n, &mut t_exc, n, &mut q_exc, n, 0, 2, &mut w_exc).is_err());
    assert!(dtrexc(b'V', n, &mut t_exc, n, &mut q_exc, n, 1, 9, &mut w_exc).is_err());

    // dlantb('I', 'F', 'E') + dlatbs Level-1 BLAS scaled path + dtbsv bad args
    let tri_ab = [
        0.0, 2.0, -0.5, 4.0,
        0.3, 3.0, 1.2, 5.0,
        -0.4, 2.5, 0.2, 6.0,
        0.1, -0.6, 1.5, 4.5,
    ];
    let mut w_tb = vec![0.0_f64; 4];
    for norm in *b"M1OIFE" {
        assert_eq!(dlantb(norm, b'U', b'N', 0, 1, &tri_ab, 4, &mut w_tb).expect("n=0"), 0.0);
        for uplo in *b"UL" {
            for diag in *b"NU" {
                assert!(dlantb(norm, uplo, diag, 4, 1, &tri_ab, 2, &mut w_tb).expect("dlantb").is_finite());
            }
        }
    }
    let tiny_band = [
        0.0, 1e-305, 1e295, 1e-305,
        1e295, 1e-305, 1e295, 1e-305,
    ];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let mut x_tb = [1e290, -1e290, 1.0, -2.0];
                let mut cn_tb = [0.0; 4];
                let sc = dlatbs(uplo, trans, diag, b'N', 4, 1, &tiny_band, 2, &mut x_tb, &mut cn_tb)
                    .expect("dlatbs level1");
                assert!((0.0..=1.0).contains(&sc));
            }
        }
    }
    assert!(dlatbs(b'X', b'N', b'N', b'N', 2, 1, &tiny_band, 2, &mut [1.0; 2], &mut [0.0; 2]).is_err());
    assert!(dtbsv(b'X', b'N', b'N', 2, 1, &tiny_band, 2, &mut [1.0; 2], 1).is_err());
    assert!(dtbsv(b'U', b'X', b'N', 2, 1, &tiny_band, 2, &mut [1.0; 2], 1).is_err());
    assert!(dtbsv(b'U', b'N', b'X', 2, 1, &tiny_band, 2, &mut [1.0; 2], 1).is_err());
    assert!(dtbsv(b'U', b'N', b'N', 2, 1, &tiny_band, 1, &mut [1.0; 2], 1).is_err());
    assert!(dtbsv(b'U', b'N', b'N', 2, 1, &tiny_band, 2, &mut [1.0; 2], 0).is_err());

    // Auxiliary eig helpers: dlascl_g, dlaset, dgebal, dgebak, dgehd2, dgehrd, dorghr, dhseqr errors
    let mut mat3 = vec![1.0_f64; 9];
    dlaset(b'U', 3, 3, 2.0, 5.0, &mut mat3, 3);
    dlaset(b'L', 3, 3, -1.0, 4.0, &mut mat3, 3);
    assert!(dlascl_g(0.0, 1.0, 2, 2, &mut mat3, 2).is_err());
    dlascl_g(1e150, 1e-150, 2, 2, &mut mat3, 2).expect("scale down");
    dlascl_g(1e-150, 1e150, 2, 2, &mut mat3, 2).expect("scale up");
    let mut sc = vec![0.0_f64; 3];
    dgebal(b'N', 3, &mut mat3, 3, &mut sc).expect("bal N");
    dgebal(b'P', 3, &mut mat3, 3, &mut sc).expect("bal P");
    dgebak(b'P', b'R', 3, 1, 3, &sc, 3, &mut mat3, 3).expect("bak P");
    dgebak(b'S', b'L', 3, 1, 3, &sc, 3, &mut mat3, 3).expect("bak S");
    let mut tau = vec![0.0_f64; 3];
    let mut w3 = vec![0.0_f64; 3];
    assert!(dgehd2(3, 5, 3, &mut mat3, 3, &mut tau, &mut w3).is_err());
    assert!(dgehrd(3, 1, 3, &mut mat3, 3, &mut tau, -1).is_ok());
    assert!(dorghr(3, 1, 3, &mut mat3, 3, &tau, -1).is_ok());
    let mut wr = vec![0.0_f64; 3];
    let mut wi = vec![0.0_f64; 3];
    assert!(dhseqr(b'X', b'N', 3, 1, 3, &mut mat3, 3, &mut wr, &mut wi, &mut sc, 1, 10).is_err());
}

#[test]
fn lapack_larfb_orm_and_orgqr_blocked_variants_work() {
    // Test all 16 combinations of dlarft / dlarfb (side=L/R, trans=N/T, direct=F/B, storev=C/R)
    let m = 7_usize;
    let n = 6_usize;
    let k = 3_usize;
    let tau = [1.2, 0.8, 0.0];

    for direct in *b"FB" {
        for storev in *b"CR" {
            // V stored C: max(m,n) x k with ldv = max(m,n); stored R: k x max(m,n) with ldv = k
            let dim = m.max(n);
            let ldv = if storev == b'C' { dim } else { k };
            let mut v = vec![0.0_f64; if storev == b'C' { ldv * k } else { ldv * dim }];
            for col in 0..k {
                for row in 0..dim {
                    let on_diag = (direct == b'F' && row == col)
                        || (direct == b'B' && row == dim - k + col);
                    let val = if on_diag {
                        1.0
                    } else {
                        0.15 * (((row + 3 * col) % 5) as f64 + 0.5)
                    };
                    if storev == b'C' {
                        v[ix(row + 1, col + 1, ldv)] = val;
                    } else {
                        v[ix(col + 1, row + 1, ldv)] = val;
                    }
                }
            }
            let mut t = vec![0.0_f64; k * k];
            dlarft(direct, storev, dim, k, &v, ldv, &tau, &mut t, k).expect("dlarft");

            for side in *b"LR" {
                for trans in *b"NT" {
                    let mut c = vec![0.0_f64; m * n];
                    for jc in 0..n {
                        for ic in 0..m {
                            c[ix(ic + 1, jc + 1, m)] = ((ic * 5 + jc * 3) as f64) * 0.1 + 1.0;
                        }
                    }
                    let ldwork = m.max(n);
                    let mut work = vec![0.0_f64; ldwork * k];
                    dlarfb(
                        side,
                        trans,
                        direct,
                        storev,
                        m,
                        n,
                        k,
                        &v,
                        ldv,
                        &t,
                        k,
                        &mut c,
                        m,
                        &mut work,
                        ldwork,
                    )
                    .expect("dlarfb");
                    assert!(c.iter().all(|x| x.is_finite()));
                }
            }
        }
    }

    // Blocked dormqr (m = 40 > NB = 32) and dorgqr orthogonality check
    let mb = 40_usize;
    let kb = 36_usize;
    let nb = 38_usize;
    let mut a_hr = vec![0.0_f64; mb * kb];
    for j in 0..kb {
        for i in 0..mb {
            a_hr[ix(i + 1, j + 1, mb)] = if i == j {
                5.0 + 0.1 * (i as f64)
            } else {
                0.05 * (((i * 7 + j * 3) % 11) as f64 - 5.0)
            };
        }
    }
    let mut tau_qr = vec![0.0_f64; kb];
    for j in 0..kb {
        let mut x = a_hr[ix(j + 1, j + 1, mb)];
        let len = mb - j;
        tau_qr[j] = dlarfg(len, &mut x, &mut a_hr[ix((j + 2).min(mb), j + 1, mb)..], 1);
        a_hr[ix(j + 1, j + 1, mb)] = 1.0;
    }

    // Check Q from dorgqr satisfies Q^T * Q = I
    let mut q = vec![0.0_f64; mb * nb];
    dlacpy_rect(mb, kb, &a_hr, mb, &mut q, mb);
    let q_opt = dorgqr(mb, nb, kb, &mut q, mb, &tau_qr, -1).expect("dorgqr query");
    assert!(q_opt >= nb as f64);
    dorgqr(mb, nb, kb, &mut q, mb, &tau_qr, (nb * 64) as isize).expect("dorgqr blocked");
    let mut qtq = vec![0.0_f64; nb * nb];
    dgemm(b'T', b'N', nb, nb, mb, 1.0, &q, mb, &q, mb, 0.0, &mut qtq, nb).expect("Q^T Q");
    for j in 0..nb {
        for i in 0..nb {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_near(qtq[ix(i + 1, j + 1, nb)], expected, 1e-11, "Q^T Q == I");
        }
    }

    // Exercise dormqr (Left/Right x NoTrans/Trans) and dormhr
    for side in *b"LR" {
        for trans in *b"NT" {
            let (cm, cn, ka) = if side == b'L' { (mb, 40, kb) } else { (40, mb, kb) };
            let mut c = vec![1.0_f64; cm * cn];
            let mut w = vec![0.0_f64; 1];
            let opt = dormqr(side, trans, cm, cn, ka, &mut a_hr, mb, &tau_qr, &mut c, cm, &mut w, -1)
                .expect("dormqr query");
            assert!(opt >= 1.0);
            let mut work = vec![0.0_f64; cm.max(cn) * 32 + 4160];
            let lw = work.len() as isize;
            dormqr(side, trans, cm, cn, ka, &mut a_hr, mb, &tau_qr, &mut c, cm, &mut work, lw)
                .expect("dormqr blocked");
        }
    }
    let mut h_hr = vec![0.0_f64; mb * mb];
    for j in 0..mb {
        for i in 0..mb {
            h_hr[ix(i + 1, j + 1, mb)] = if i == j {
                5.0 + 0.1 * (i as f64)
            } else {
                0.05 * (((i * 7 + j * 3) % 11) as f64 - 5.0)
            };
        }
    }
    let mut tau_hr = vec![0.0_f64; mb];
    dgehrd(mb, 1, mb, &mut h_hr, mb, &mut tau_hr, (mb * 32 + 4160) as isize).expect("dgehrd");
    let mut w_hr = vec![0.0_f64; mb * 40];
    let mut c_hr = vec![0.5_f64; mb * mb];
    dormhr(b'L', b'N', mb, mb, 1, mb, &mut h_hr, mb, &tau_hr, &mut c_hr, mb, &mut w_hr, (mb * 40) as isize)
        .expect("dormhr L N");
    dormhr(b'R', b'T', mb, mb, 1, mb, &mut h_hr, mb, &tau_hr, &mut c_hr, mb, &mut w_hr, (mb * 40) as isize)
        .expect("dormhr R T");

    // Edge/error paths in dorg2r / dorgqr / dorm2r / dormqr / dormhr
    let mut dum_a = [0.0_f64; 8];
    let mut dum_c = [0.0_f64; 8];
    dorg2r(2, 0, 0, &mut dum_a, 2, &[], &mut dum_c).expect("n=0");
    assert!(dorgqr(2, 3, 2, &mut dum_a, 2, &tau_qr, 10).is_err());
    assert!(dorm2r(b'X', b'N', 2, 2, 1, &mut dum_a, 2, &tau_qr, &mut dum_c, 2, &mut w_hr).is_err());
    assert!(dormhr(b'L', b'N', 2, 2, 5, 2, &mut dum_a, 2, &tau_qr, &mut dum_c, 2, &mut w_hr, 10).is_err());
}

fn dlacpy_rect(m: usize, n: usize, src: &[f64], lds: usize, dst: &mut [f64], ldd: usize) {
    for j in 1..=n {
        for i in 1..=m {
            dst[ix(i, j, ldd)] = src[ix(i, j, lds)];
        }
    }
}

#[test]
fn lapack_aux_blas_and_lu_variants_cover_oracles() {
    // dlas2 + dlasv2 across regimes
    let cases = [
        (3.0, 4.0, 2.0),
        (2.0, 4.0, 3.0),
        (5.0, 0.0, 2.0),
        (0.0, 3.0, 0.0),
        (0.0, 3.0, 4.0),
        (1e-20, 1.0, 0.5),
        (-4.0, 7.0, 4.0),
        (4.0, -7.0, -4.0),
    ];
    for &(f, g, h) in &cases {
        let (smin, smax) = dlas2(f, g, h);
        let svd = dlasv2(f, g, h);
        assert_near(svd.ssmin.abs(), smin, 1e-12 * smax.max(1.0), "dlas2 vs dlasv2 min");
        assert_near(svd.ssmax.abs(), smax, 1e-12 * smax.max(1.0), "dlas2 vs dlasv2 max");
        // Verify [[csl, snl], [-snl, csl]] * [[f, g], [0, h]] * [[csr, -snr], [snr, csr]] == diag(ssmax, ssmin)
        let u00 = svd.csl;
        let u01 = svd.snl;
        let u10 = -svd.snl;
        let u11 = svd.csl;
        let m00 = u00 * f;
        let m01 = u00 * g + u01 * h;
        let m10 = u10 * f;
        let m11 = u10 * g + u11 * h;
        let d00 = m00 * svd.csr + m01 * svd.snr;
        let d01 = m00 * (-svd.snr) + m01 * svd.csr;
        let d10 = m10 * svd.csr + m11 * svd.snr;
        let d11 = m10 * (-svd.snr) + m11 * svd.csr;
        let tol = 1e-12 * smax.max(1.0);
        assert_near(d00, svd.ssmax, tol, "svd d00");
        assert_near(d01, 0.0, tol, "svd d01");
        assert_near(d10, 0.0, tol, "svd d10");
        assert_near(d11, svd.ssmin, tol, "svd d11");
    }

    // dlasr all 12 modes (L/R x V/T/B x F/B)
    let c_rot = [0.6, 0.8, -0.6];
    let s_rot = [0.8, -0.6, 0.8];
    for side in *b"LR" {
        for pivot in *b"VTB" {
            for direct in *b"FB" {
                let mut a = vec![1.0, 2.0, 3.0, 4.0, -1.0, 2.0, -3.0, 0.5, 2.0, 1.0, 0.0, -2.0, 1.0, -1.0, 3.0, 2.0];
                let norm0 = dnrm2(16, &a, 1);
                dlasr(side, pivot, direct, 4, 4, &c_rot, &s_rot, &mut a, 4).expect("dlasr");
                assert_near(dnrm2(16, &a, 1), norm0, 1e-12, "dlasr Frobenius preserved");
            }
        }
    }
    let mut a_small = [1.0];
    assert!(dlasr(b'X', b'V', b'F', 1, 1, &c_rot, &s_rot, &mut a_small, 1).is_err());
    assert!(dlasr(b'L', b'X', b'F', 1, 1, &c_rot, &s_rot, &mut a_small, 1).is_err());
    assert!(dlasr(b'L', b'V', b'X', 1, 1, &c_rot, &s_rot, &mut a_small, 1).is_err());
    assert!(dlasr(b'L', b'V', b'F', 2, 1, &c_rot, &s_rot, &mut a_small, 1).is_err());
    dlasr(b'L', b'V', b'F', 0, 0, &c_rot, &s_rot, &mut a_small, 1).expect("m=0");

    // dlassq & dnrm2 underflow/overflow
    for &(v, label) in &[(1e-250_f64, "tiny"), (1e250_f64, "huge"), (3.5, "mid")] {
        let mut sc = 0.0;
        let mut ssq = 0.0;
        dlassq(4, &[v, 0.0, -v, 0.0, v, 0.0, -v], 2, &mut sc, &mut ssq);
        let got = sc * ssq.sqrt();
        assert_near(got / v.abs(), 2.0, 1e-12, label);
        assert_near(dnrm2(4, &[v, 0.0, -v, 0.0, v, 0.0, -v], 2) / v.abs(), 2.0, 1e-12, label);
    }
    let mut sc_nan = f64::NAN;
    let mut ssq_nan = 1.0;
    dlassq(1, &[1.0], 1, &mut sc_nan, &mut ssq_nan);

    // dlantr + dlange across all norms x uplo x diag x rect shapes
    let tri = [
        2.0, -1.0, 3.0, 0.5,
        1.5, 4.0, -2.0, 1.0,
        -0.5, 2.5, 5.0, -1.5,
    ];
    for norm in *b"M1OIFE" {
        assert!(dlange(norm, 4, 3, &tri, 4).expect("dlange").is_finite());
        assert_eq!(dlantr(norm, b'U', b'N', 0, 3, &tri, 1).expect("m=0"), 0.0);
        for uplo in *b"UL" {
            for diag in *b"NU" {
                assert!(dlantr(norm, uplo, diag, 4, 3, &tri, 4).expect("4x3").is_finite());
                assert!(dlantr(norm, uplo, diag, 3, 4, &tri, 3).expect("3x4").is_finite());
            }
        }
    }

    // dlatrs across all flags + extreme scaling (huge off-diagonals + overflow column norm)
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let a = [4.0, 0.2, 0.1, 0.3, 5.0, -0.2, -0.1, 0.4, 6.0];
                let mut x = [1.0, -2.0, 3.0];
                let mut cnorm = [0.0; 3];
                let sc = dlatrs(uplo, trans, diag, b'N', 3, &a, 3, &mut x, &mut cnorm).expect("dlatrs N");
                assert!(sc > 0.0);
                let mut x2 = [1.0, -2.0, 3.0];
                let sc2 = dlatrs(uplo, trans, diag, b'Y', 3, &a, 3, &mut x2, &mut cnorm).expect("dlatrs Y");
                assert_near(sc2, sc, 1e-14, "dlatrs Y matches N");
            }
        }
    }
    let a_huge = [1.0, 1e295, 1e295, 0.0, 1e-290, 1e295, 0.0, 0.0, 1.0];
    let mut x_huge = [1.0, 1e290, -1e290];
    let mut cn_huge = [0.0; 3];
    let sc_huge = dlatrs(b'U', b'N', b'N', b'N', 3, &a_huge, 3, &mut x_huge, &mut cn_huge).expect("huge");
    assert!((0.0..=1.0).contains(&sc_huge));
    assert!(dlatrs(b'X', b'N', b'N', b'N', 1, &[1.0], 1, &mut [1.0], &mut [0.0]).is_err());

    // Miscellaneous aux & BLAS helpers
    let _ = dladiv(1e250, -1e250, 1e-250, 1e-250);
    let _ = dladiv(1e-250, 1e-250, 1e250, -1e250);
    let _ = dlartg(0.0, 0.0);
    let _ = dlartg(1e250, 1e250);
    let _ = dlartg(1e-250, 1e-250);
    assert!(dlapy2(f64::NAN, 1.0).is_nan());
    assert!(dlapy2(1.0, f64::NAN).is_nan());
    let mut alpha = 1e-300;
    let mut vx = [1e-300, 1e-300];
    let _ = dlarfg(3, &mut alpha, &mut vx, 1);
    assert_eq!(iladlc(0, 0, &[], 1), 0);
    assert_eq!(iladlr(2, 2, &[1.0, 0.0, 2.0, 0.0], 2), 1);

    // BLAS inc != 1 + dtrsm + dtrmm + dgemm variants
    assert_eq!(dasum(5, &[1.0, -2.0, 3.0, -4.0, 5.0], 1), 15.0);
    assert_eq!(dasum(3, &[1.0, 99.0, -2.0, 99.0, 3.0], 2), 6.0);
    assert_eq!(idamax(3, &[1.0, -5.0, 2.0], 1), 2);
    let mut yvec = [1.0, 0.0, 2.0, 0.0];
    daxpy(2, 3.0, &[1.0, 9.0, 4.0, 9.0], 2, &mut yvec, 2);
    assert_eq!(yvec, [4.0, 0.0, 14.0, 0.0]);
    dcopy(2, &[7.0, 8.0], 1, &mut yvec, 2);
    assert_eq!(ddot(2, &[2.0, 3.0], 1, &[4.0, 5.0], 1), 23.0);
    dscal(2, 2.0, &mut yvec, 2);
    dswap_in(2, &mut yvec, 0, 1, 2, 1);
    drot_in(2, &mut yvec, 0, 1, 2, 1, 0.6, 0.8);

    let tri3 = [3.0, 0.5, -0.2, 0.4, 4.0, 0.3, -0.1, 0.2, 5.0];
    for side in *b"LR" {
        for uplo in *b"UL" {
            for trans in *b"NT" {
                for diag in *b"NU" {
                    let mut b = vec![1.0, -1.0, 2.0, 0.5, 3.0, -2.0, 1.5, -0.5, 2.5];
                    dtrmm(side, uplo, trans, diag, 3, 3, 2.0, &tri3, 3, &mut b, 3).expect("dtrmm");
                    dtrsm(side, uplo, trans, diag, 3, 3, 0.5, &tri3, 3, &mut b, 3).expect("dtrsm");
                }
            }
        }
    }
    dtrmv(b'U', b'T', b'N', 3, &tri3, 3, &mut [1.0, 2.0, 3.0], 1).expect("dtrmv");
    dtrsv(b'L', b'T', b'U', 3, &tri3, 3, &mut [1.0, 2.0, 3.0], 1).expect("dtrsv");
    dgemv(b'T', 3, 3, 1.0, &tri3, 3, &[1.0, 2.0, 3.0], 1, 0.0, &mut [0.0; 3], 1).expect("dgemv");
    dger(2, 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut [0.0; 4], 2).expect("dger");
    assert!(dgemm(b'N', b'T', 3, 3, 3, 0.0, &tri3, 3, &tri3, 3, 0.0, &mut [1.0; 9], 3).is_ok());

    // Equilibration + dgesvx ('E', 'N', 'F') + dgecon ('I') + dgerfs ('T')
    let mut eq_mat = [1e6, 1e-6, 1.0, 1e6, 1e0, 1e-6, 1.0, 1.0, 1.0];
    let eq = dgeequ(3, 3, &eq_mat, 3);
    assert_eq!(eq.info, 0);
    let _ = dlaqge(3, 3, &mut eq_mat, 3, &eq.r, &eq.c, eq.rowcnd, eq.colcnd, eq.amax);

    let mut a_svx = [1e5, 2.0, 1e-4, 3.0, 5e-5, 2.0, 1.0, -3.0, 4.0];
    let mut af_svx = [0.0; 9];
    let mut ip_svx = [0; 3];
    let mut b_svx = [1.0, 2.0, -1.0, 0.5, 1.5, 2.5];
    let mut x_svx = [0.0; 6];
    let res_e = dgesvx(
        b'E',
        b'T',
        3,
        2,
        &mut a_svx,
        &mut af_svx,
        &mut ip_svx,
        b'N',
        &[],
        &[],
        &mut b_svx,
        &mut x_svx,
    )
    .expect("dgesvx E T");
    assert_eq!(res_e.info, 0);
    let _ = dgesvx(
        b'F',
        b'N',
        3,
        2,
        &mut a_svx,
        &mut af_svx,
        &mut ip_svx,
        res_e.equed,
        &res_e.r,
        &res_e.c,
        &mut b_svx,
        &mut x_svx,
    )
    .expect("dgesvx F");
    let (_, i_con) = dgecon(b'I', 3, &af_svx, 3, 1e5).expect("dgecon I");
    assert_eq!(i_con, 0);
    let _ = dgerfs(b'T', 3, 2, &a_svx, 3, &af_svx, 3, &ip_svx, &b_svx, 3, &mut x_svx, 3)
        .expect("dgerfs T");
    let _ = dgetrf(2, 2, &mut [0.0; 4], 2, &mut [0; 2]).expect("sing");
    let mut l_state = Lacn2State::default();
    let mut v_c = [0.0; 3];
    let mut x_c = [0.0; 3];
    let mut est = 0.0;
    dlacn2(3, &mut v_c, &mut x_c, &mut est, &mut l_state);
    assert!(dgesvx(b'X', b'N', 2, 1, &mut [0.0; 4], &mut [0.0; 4], &mut [0; 2], b'N', &[], &[], &mut [0.0; 2], &mut [0.0; 2]).is_err());
    assert!(dgetrs(b'X', 2, 1, &[1.0; 4], 2, &[1, 2], &mut [1.0; 2], 2).is_err());
}

#[test]
fn lapack_dhseqr_dtrevc3_dtrexc_dlatrs_and_zlapack_remaining_paths() {
    use spyres_mtx::lapack::aux::{dladiv, dlatrs};
    use spyres_mtx::lapack::eig::{dhseqr, dtrevc3};
    use spyres_mtx::lapack::eig_swap::dtrexc;
    use spyres_mtx::zlapack_unwired::{zgbtrf, zgbtrs, zgetrf, zgetrs, Cplx};

    // 1. dhseqr: workspace queries, job='E'/'S', compz='N'/'I'/'V', subrange ilo..ihi, errors
    let n_h = 18_usize;
    let mut h_orig = vec![0.0; n_h * n_h];
    for j in 0..n_h {
        h_orig[j * n_h + j] = (j + 1) as f64 * 0.5;
        if j + 1 < n_h {
            h_orig[j * n_h + (j + 1)] = 0.25;
        }
        for i in 0..j {
            h_orig[j * n_h + i] = ((i + j) % 3) as f64 * 0.1;
        }
    }
    let mut wr = vec![0.0; n_h];
    let mut wi = vec![0.0; n_h];
    let mut z_dummy = vec![0.0; n_h * n_h];
    let (wopt, info_q) = dhseqr(b'S', b'V', n_h, 1, n_h, &mut h_orig.clone(), n_h, &mut wr, &mut wi, &mut z_dummy, n_h, -1).unwrap();
    assert_eq!(info_q, 0);
    assert!(wopt >= 1.0);
    let (_, i_en) = dhseqr(b'E', b'N', n_h, 2, n_h - 1, &mut h_orig.clone(), n_h, &mut wr, &mut wi, &mut [0.0], 1, (n_h * 4) as isize).unwrap();
    assert_eq!(i_en, 0);
    let mut z_eye = vec![0.0; n_h * n_h];
    let (_, i_si) = dhseqr(b'S', b'I', n_h, 1, n_h, &mut h_orig.clone(), n_h, &mut wr, &mut wi, &mut z_eye, n_h, (n_h * 12) as isize).unwrap();
    assert_eq!(i_si, 0);
    assert!(dhseqr(b'X', b'N', 4, 1, 4, &mut [0.0; 16], 4, &mut [0.0; 4], &mut [0.0; 4], &mut [0.0], 1, 16).is_err());
    assert!(dhseqr(b'E', b'X', 4, 1, 4, &mut [0.0; 16], 4, &mut [0.0; 4], &mut [0.0; 4], &mut [0.0], 1, 16).is_err());
    assert!(dhseqr(b'E', b'N', 4, 0, 4, &mut [0.0; 16], 4, &mut [0.0; 4], &mut [0.0; 4], &mut [0.0], 1, 16).is_err());
    assert!(dhseqr(b'E', b'N', 4, 1, 4, &mut [0.0; 16], 3, &mut [0.0; 4], &mut [0.0; 4], &mut [0.0], 1, 16).is_err());
    assert!(dhseqr(b'S', b'V', 4, 1, 4, &mut [0.0; 16], 4, &mut [0.0; 4], &mut [0.0; 4], &mut [0.0; 4], 3, 16).is_err());

    // 2. dtrevc3: n=18 Schur form with mixed 1x1 and 2x2 blocks, sides L/R/B, howmny A/B/S, small vs large lwork
    let n_t = 18_usize;
    let mut t_schur = vec![0.0; n_t * n_t];
    for i in 0..n_t {
        t_schur[i * n_t + i] = (i + 1) as f64 * 1.1;
        for j in (i + 1)..n_t {
            t_schur[j * n_t + i] = 0.05 * ((i + 2 * j) % 5) as f64;
        }
    }
    // 2x2 blocks at (0..2), (4..6), (10..12), (16..18)
    for b in [0_usize, 4, 10, 16] {
        t_schur[(b + 1) * n_t + (b + 1)] = t_schur[b * n_t + b];
        t_schur[(b + 1) * n_t + b] = 0.8;
        t_schur[b * n_t + (b + 1)] = -0.5;
    }
    let mut vl = vec![0.0; n_t * n_t];
    let mut vr = vec![0.0; n_t * n_t];
    for i in 0..n_t {
        vl[i * n_t + i] = 1.0;
        vr[i * n_t + i] = 1.0;
    }
    let mut select = vec![false; n_t];
    select[0] = true; // selects 2x2 block 0..2
    select[3] = true; // 1x1
    select[11] = true; // 2nd col of 2x2 block 10..12
    select[17] = true; // trailing 2x2
    let (m_s, _) = dtrevc3(b'B', b'S', &mut select, n_t, &t_schur, n_t, &mut vl.clone(), n_t, &mut vr.clone(), n_t, n_t, (n_t * 3) as isize).unwrap();
    assert!(m_s >= 5);
    // Unblocked backtransform (lwork = 3 * n forces nb = 1) for B and L
    let mut vl_b1 = vl.clone();
    let mut vr_b1 = vr.clone();
    let (m_b1, _) = dtrevc3(b'B', b'B', &mut select, n_t, &t_schur, n_t, &mut vl_b1, n_t, &mut vr_b1, n_t, n_t, (n_t * 3) as isize).unwrap();
    assert_eq!(m_b1, n_t);
    // Blocked backtransform (lwork = 32 * n triggers NB >= 8 path)
    let mut vl_b2 = vl.clone();
    let mut vr_b2 = vr.clone();
    let (m_b2, _) = dtrevc3(b'B', b'B', &mut select, n_t, &t_schur, n_t, &mut vl_b2, n_t, &mut vr_b2, n_t, n_t, (n_t * 32) as isize).unwrap();
    assert_eq!(m_b2, n_t);
    let (_, w_q) = dtrevc3(b'R', b'A', &mut select, n_t, &t_schur, n_t, &mut [0.0], 1, &mut vr.clone(), n_t, n_t, -1).unwrap();
    assert!(w_q >= 3.0);
    assert!(dtrevc3(b'X', b'A', &mut select, 4, &t_schur[..16], 4, &mut vl, 4, &mut vr, 4, 4, 16).is_err());
    assert!(dtrevc3(b'R', b'X', &mut select, 4, &t_schur[..16], 4, &mut [0.0], 1, &mut vr, 4, 4, 16).is_err());

    // 3. dtrexc: swap 1x1 <-> 2x2 and 2x2 <-> 2x2 in both directions with compq = 'V' and 'N'
    let n_x = 6_usize;
    let mut t_x = vec![0.0; n_x * n_x];
    // (0,1): 2x2 block, (2): 1x1, (3,4): 2x2 block, (5): 1x1
    t_x[0] = 1.0;
    t_x[n_x] = 2.0;
    t_x[1] = -0.5;
    t_x[n_x + 1] = 1.0;
    t_x[2 * n_x + 2] = 5.0;
    t_x[3 * n_x + 3] = 2.0;
    t_x[4 * n_x + 3] = 1.5;
    t_x[3 * n_x + 4] = -0.8;
    t_x[4 * n_x + 4] = 2.0;
    t_x[5 * n_x + 5] = 8.0;
    for j in 0..n_x {
        for i in 0..j {
            if t_x[j * n_x + i] == 0.0 {
                t_x[j * n_x + i] = 0.05;
            }
        }
    }
    let mut q_x = vec![0.0; n_x * n_x];
    for i in 0..n_x {
        q_x[i * n_x + i] = 1.0;
    }
    let mut work_x = vec![0.0; n_x];
    let (_, _, inf1) = dtrexc(b'V', n_x, &mut t_x, n_x, &mut q_x, n_x, 1, 6, &mut work_x).unwrap();
    assert_eq!(inf1, 0);
    let (_, _, inf2) = dtrexc(b'V', n_x, &mut t_x, n_x, &mut q_x, n_x, 5, 1, &mut work_x).unwrap();
    assert_eq!(inf2, 0);
    let (_, _, inf3) = dtrexc(b'N', n_x, &mut t_x, n_x, &mut [0.0], 1, 6, 1, &mut work_x).unwrap();
    assert_eq!(inf3, 0);
    assert!(dtrexc(b'X', n_x, &mut t_x, n_x, &mut q_x, n_x, 1, 2, &mut work_x).is_err());
    assert!(dtrexc(b'N', n_x, &mut t_x, n_x, &mut [0.0], 1, 0, 2, &mut work_x).is_err());

    // 4. dlatrs (U/L x N/T x N/U x N/Y, extreme scales + zero diag) & dladiv overflow/underflow
    let a_tri = [1.0e-250, 0.5, 0.25, 1.0e-250, 0.3, 1.0e-250, 0.0, 0.0, 1.0e-250];
    let a_zero = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let mut x_s = [1.0e250, -1.0e250, 1.0e200];
                let mut cn = [0.0; 3];
                let sc1 = dlatrs(uplo, trans, diag, b'N', 3, &a_tri, 3, &mut x_s, &mut cn).unwrap();
                assert!(sc1.is_finite());
                let mut x_s2 = [1.0e150, 2.0e150, -1.0e150];
                let sc2 = dlatrs(uplo, trans, diag, b'Y', 3, &a_tri, 3, &mut x_s2, &mut cn).unwrap();
                assert!(sc2.is_finite());
                let mut x_z = [1.0, 2.0, 3.0];
                let mut cn_z = [1.0e300; 3];
                let _ = dlatrs(uplo, trans, b'N', b'Y', 3, &a_zero, 3, &mut x_z, &mut cn_z).unwrap();
            }
        }
    }
    let (p1, q1) = dladiv(1.0e306, -1.0e306, 1.0e306, 1.0e306);
    assert!(p1.is_finite() && q1.is_finite());
    let (p2, q2) = dladiv(1.0e-306, 1.0e-306, 1.0e-306, -1.0e-306);
    assert!(p2.is_finite() && q2.is_finite());

    // 5. zlapack_unwired: zgetrf rectangular/blocked/singular, zgetrs N/T/C nrhs=2, zgbtrf/zgbtrs N/T/C
    let mut a_tall = vec![Cplx::new(0.1, 0.05); 70 * 4];
    for j in 0..4 {
        a_tall[j * 70 + j] = Cplx::new(4.0, 1.0);
    }
    let mut ipiv_4 = vec![0usize; 4];
    assert_eq!(zgetrf(70, 4, &mut a_tall, 70, &mut ipiv_4).unwrap(), 0);
    let mut a_wide = vec![Cplx::new(0.1, -0.05); 4 * 70];
    for j in 0..4 {
        a_wide[j * 4 + j] = Cplx::new(4.0, -1.0);
    }
    assert_eq!(zgetrf(4, 70, &mut a_wide, 4, &mut ipiv_4).unwrap(), 0);
    let mut a_z = vec![
        Cplx::new(3.0, 1.0),
        Cplx::new(1.0, -0.5),
        Cplx::new(0.5, 0.2),
        Cplx::new(4.0, -1.0),
    ];
    let mut ip_z = [0usize; 2];
    assert_eq!(zgetrf(2, 2, &mut a_z, 2, &mut ip_z).unwrap(), 0);
    for tr in *b"NTC" {
        let mut b_z = vec![Cplx::new(1.0, 0.5); 4];
        zgetrs(tr, 2, 2, &a_z, 2, &ip_z, &mut b_z, 2).unwrap();
    }
    let z0 = Cplx::new(0.0, 0.0);
    assert!(zgetrs(b'X', 2, 1, &a_z, 2, &ip_z, &mut [z0; 2], 2).is_err());
    assert!(zgetrs(b'N', 2, 1, &a_z, 1, &ip_z, &mut [z0; 2], 2).is_err());
    assert!(zgetrs(b'N', 2, 1, &a_z, 2, &ip_z, &mut [z0; 2], 1).is_err());

    let (n_zb, kl_z, ku_z, ldab_z) = (4_usize, 1_usize, 1_usize, 4_usize);
    let mut ab_z = vec![z0; ldab_z * n_zb];
    for j in 0..n_zb {
        ab_z[j * ldab_z + (kl_z + ku_z)] = Cplx::new(5.0, 1.0);
        if j > 0 {
            ab_z[j * ldab_z + (kl_z + ku_z - 1)] = Cplx::new(0.4, 0.1);
        }
        if j + 1 < n_zb {
            ab_z[j * ldab_z + (kl_z + ku_z + 1)] = Cplx::new(0.3, -0.2);
        }
    }
    let mut ip_zb = vec![0usize; n_zb];
    assert_eq!(zgbtrf(n_zb, n_zb, kl_z, ku_z, &mut ab_z, ldab_z, &mut ip_zb).unwrap(), 0);
    for tr in *b"NTC" {
        let mut b_zb = vec![Cplx::new(1.0, -0.5); n_zb * 2];
        zgbtrs(tr, n_zb, kl_z, ku_z, 2, &ab_z, ldab_z, &ip_zb, &mut b_zb, n_zb).unwrap();
    }
    let mut ab_zsing = vec![z0; ldab_z * n_zb];
    assert!(zgbtrf(n_zb, n_zb, kl_z, ku_z, &mut ab_zsing, ldab_z, &mut ip_zb).unwrap() > 0);
    assert!(zgbtrs(b'X', n_zb, kl_z, ku_z, 1, &ab_z, ldab_z, &ip_zb, &mut [z0; 4], n_zb).is_err());
}

#[test]
fn lapack_blocked_zgetrf70_blas_trsm_trmm_gemm_and_eig_fill() {
    use spyres_mtx::lapack::blas::{dgemm, dtrmm, dtrsm};
    use spyres_mtx::lapack::eig::{dhseqr, dtrevc3};
    use spyres_mtx::lapack::eig_swap::dtrexc;
    use spyres_mtx::zlapack_unwired::{zgbtrf, zgetrf, zgetrs, Cplx};

    // 1. Blocked square zgetrf(70, 70) + zgetrs -> hits ztrsm(R) and zgemm_nn inside zlapack_unwired
    let n70 = 70_usize;
    let mut a70 = vec![Cplx::new(0.01, 0.005); n70 * n70];
    for j in 0..n70 {
        a70[j * n70 + j] = Cplx::new(20.0 + j as f64 * 0.1, 1.5);
    }
    let mut ip70 = vec![0usize; n70];
    assert_eq!(zgetrf(n70, n70, &mut a70, n70, &mut ip70).unwrap(), 0);
    let mut rhs70 = vec![Cplx::new(1.0, -0.5); n70 * 2];
    zgetrs(b'N', n70, 2, &a70, n70, &ip70, &mut rhs70, n70).unwrap();
    zgetrs(b'C', n70, 2, &a70, n70, &ip70, &mut rhs70, n70).unwrap();
    // Zero pivot inside zgetrf
    let mut a_zero = vec![Cplx::new(0.0, 0.0); 9];
    assert!(zgetrf(3, 3, &mut a_zero, 3, &mut [0; 3]).unwrap() > 0);
    // Blocked zgbtrf (ku=68 > 64, kl=34 >= 32) -> covers zgbtrf blocked branch
    let (kl_b, ku_b, n_b) = (34_usize, 68_usize, 80_usize);
    let ldab_b = 2 * kl_b + ku_b + 1;
    let mut ab_b = vec![Cplx::new(0.0, 0.0); ldab_b * n_b];
    for j in 0..n_b {
        ab_b[j * ldab_b + (kl_b + ku_b)] = Cplx::new(10.0, 1.0);
    }
    let mut ip_b = vec![0usize; n_b];
    assert_eq!(zgbtrf(n_b, n_b, kl_b, ku_b, &mut ab_b, ldab_b, &mut ip_b).unwrap(), 0);

    // 2. dgemm, dtrsm, dtrmm across all flag combinations + scaling & edge errors
    let a = [2.0, 0.3, -0.2, 3.0];
    let b = [1.0, 0.4, 0.1, 2.5];
    for ta in *b"NT" {
        for tb in *b"NT" {
            for (alpha, beta) in [(0.0, 0.0), (0.0, 2.0), (1.5, 0.0), (1.0, -1.0)] {
                let mut c = [1.0; 4];
                dgemm(ta, tb, 2, 2, 2, alpha, &a, 2, &b, 2, beta, &mut c, 2).unwrap();
            }
        }
    }
    dgemm(b'N', b'N', 0, 2, 2, 1.0, &[], 1, &[], 2, 1.0, &mut [], 1).unwrap();
    assert!(dgemm(b'X', b'N', 2, 2, 2, 1.0, &a, 2, &b, 2, 1.0, &mut [0.0; 4], 2).is_err());
    assert!(dgemm(b'N', b'X', 2, 2, 2, 1.0, &a, 2, &b, 2, 1.0, &mut [0.0; 4], 2).is_err());
    assert!(dgemm(b'N', b'N', 2, 2, 2, 1.0, &a, 1, &b, 2, 1.0, &mut [0.0; 4], 2).is_err());

    for side in *b"LR" {
        for uplo in *b"UL" {
            for tr in *b"NT" {
                for diag in *b"NU" {
                    let mut x1 = [1.0, 2.0, -1.0, 3.0];
                    dtrsm(side, uplo, tr, diag, 2, 2, 2.0, &a, 2, &mut x1, 2).unwrap();
                    let mut x2 = [1.0, 2.0, -1.0, 3.0];
                    dtrmm(side, uplo, tr, diag, 2, 2, 0.0, &a, 2, &mut x2, 2).unwrap();
                    dtrmm(side, uplo, tr, diag, 2, 2, 1.5, &a, 2, &mut x1, 2).unwrap();
                }
            }
        }
    }
    assert!(dtrsm(b'X', b'U', b'N', b'N', 2, 2, 1.0, &a, 2, &mut [0.0; 4], 2).is_err());
    assert!(dtrmm(b'X', b'U', b'N', b'N', 2, 2, 1.0, &a, 2, &mut [0.0; 4], 2).is_err());

    // 3. dhseqr for small n=10 and ilo == ihi, dtrevc3 side='L' and edge errors, dtrexc 2x2 <-> 2x2 + split
    let mut h10 = vec![0.0; 100];
    for j in 0..10 {
        h10[j * 10 + j] = (j + 1) as f64;
        if j + 1 < 10 {
            h10[j * 10 + j + 1] = 0.4;
        }
    }
    let mut wr10 = [0.0; 10];
    let mut wi10 = [0.0; 10];
    let mut z10 = [0.0; 100];
    let _ = dhseqr(b'E', b'N', 10, 3, 3, &mut h10.clone(), 10, &mut wr10, &mut wi10, &mut [0.0], 1, 20).unwrap();
    let _ = dhseqr(b'S', b'I', 10, 1, 10, &mut h10, 10, &mut wr10, &mut wi10, &mut z10, 10, 60).unwrap();

    // Two adjacent 2x2 blocks in a 4x4 matrix swapped forward & backward with dtrexc
    let mut t4 = [
        1.0, -0.5, 0.0, 0.0,
        2.0, 1.0, 0.0, 0.0,
        0.1, 0.2, 4.0, -1.0,
        0.05, 0.1, 1.5, 4.0,
    ];
    let mut q4 = [0.0; 16];
    let mut w4 = [0.0; 4];
    for i in 0..4 {
        q4[i * 4 + i] = 1.0;
    }
    let (_, _, info_f) = dtrexc(b'V', 4, &mut t4, 4, &mut q4, 4, 1, 3, &mut w4).unwrap();
    assert_eq!(info_f, 0);
    let (_, _, info_b) = dtrexc(b'V', 4, &mut t4, 4, &mut q4, 4, 3, 1, &mut w4).unwrap();
    assert_eq!(info_b, 0);
    // 2x2 block with real close eigenvalues that can split on swap (nbf = 3)
    let mut t3_split = [
        2.0, -0.001, 0.0,
        0.002, 2.005, 0.0,
        0.1, 0.1, 5.0,
    ];
    let _ = dtrexc(b'N', 3, &mut t3_split, 3, &mut [0.0], 1, 1, 3, &mut [0.0; 3]).unwrap();

    // dtrevc3 edge cases & side = 'L' unblocked/blocked
    let n_l = 12_usize;
    let mut t_l = vec![0.0; n_l * n_l];
    for i in 0..n_l {
        t_l[i * n_l + i] = (i + 1) as f64;
    }
    t_l[1] = -0.5;
    t_l[n_l] = 0.8;
    t_l[n_l + 1] = 1.0;
    let mut vl_l = vec![0.0; n_l * n_l];
    for i in 0..n_l {
        vl_l[i * n_l + i] = 1.0;
    }
    let mut sel_none = vec![false; n_l];
    let (m0, _) = dtrevc3(b'L', b'S', &mut sel_none, n_l, &t_l, n_l, &mut vl_l.clone(), n_l, &mut [0.0], 1, n_l, 40).unwrap();
    assert_eq!(m0, 0);
    let (m_la, _) = dtrevc3(b'L', b'A', &mut sel_none, n_l, &t_l, n_l, &mut vl_l.clone(), n_l, &mut [0.0], 1, n_l, (3 * n_l) as isize).unwrap();
    assert_eq!(m_la, n_l);
    let (m_lb, _) = dtrevc3(b'L', b'B', &mut sel_none, n_l, &t_l, n_l, &mut vl_l, n_l, &mut [0.0], 1, n_l, (32 * n_l) as isize).unwrap();
    assert_eq!(m_lb, n_l);
    assert_eq!(dtrevc3(b'R', b'A', &mut [], 0, &[], 1, &mut [], 1, &mut [], 1, 0, 1).unwrap().0, 0);
    assert!(dtrevc3(b'R', b'A', &mut sel_none, n_l, &t_l, n_l, &mut [0.0], 1, &mut vec![0.0; n_l * n_l], n_l, 1, 40).is_err());
}
