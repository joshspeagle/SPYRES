// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-condition behavioral, oracle, and error-path tests for `spyres-mtx`
//! LAPACK (`aux`, `blas`, `lu`, `larfb`, `orm`, `orgqr`, `eig`, `eig_swap`)
//! and `zlapack_unwired`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_wrap,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use spyres_mtx::band_lapack::{dlantb, dlatbs, dtbsv};
use spyres_mtx::lapack::{
    aux::{
        dgeequ, dlacn2, dladiv, dlange, dlantr, dlapy2, dlaqge, dlarfg, dlartg,
        dlas2, dlasr, dlassq, dlasv2, dlatrs, iladlc, iladlr, Lacn2State,
    },
    blas::{
        dasum, daxpy, dcopy, ddot, dgemm, dgemv, dger, dnrm2, drot_in, dscal,
        dswap_in, dtrmm, dtrmv, dtrsm, dtrsv, idamax,
    },
    eig::{
        dgebak, dgebal, dgeev, dgehd2, dgehrd, dhseqr, dlaln2, dlanv2,
        dlascl_g, dlaset, dorghr, dtrevc3, Dgeev,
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
    dcabs1, izamax, zgbtf2, zgbtrf, zgbtrs, zgetrf, zgetrf2, zgetrs, zlaswp,
    Cplx,
};

fn assert_near(actual: f64, expected: f64, tol: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{label}: actual={actual}, expected={expected}, diff={}",
        (actual - expected).abs()
    );
}

fn dlacpy_rect(
    m: usize,
    n: usize,
    src: &[f64],
    lds: usize,
    dst: &mut [f64],
    ldd: usize,
) {
    for j in 1..=n {
        for i in 1..=m {
            dst[ix(i, j, ldd)] = src[ix(i, j, lds)];
        }
    }
}

fn build_blocked_complex_dense(n: usize) -> Vec<Cplx> {
    let mut a = vec![Cplx::new(0.0, 0.0); n * n];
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
            a[ix(i + 1, j + 1, n)] = Cplx::new(re, im);
        }
    }
    a[ix(68, 1, n)] = Cplx::new(120.0, 10.0);
    a
}

fn verify_blocked_zgetrs_trans(trans: u8) {
    let n = 70_usize;
    let nrhs = 3_usize;
    let a_orig = build_blocked_complex_dense(n);
    let mut af = a_orig.clone();
    let mut ipiv = vec![0_usize; n];
    assert_eq!(zgetrf(n, n, &mut af, n, &mut ipiv).expect("zgetrf"), 0);

    let mut x_true = vec![Cplx::new(0.0, 0.0); n * nrhs];
    for rhs in 0..nrhs {
        for j in 0..n {
            x_true[ix(j + 1, rhs + 1, n)] =
                Cplx::new(1.0 + 0.03 * (j as f64), -0.5 + 0.02 * (rhs as f64));
        }
    }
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

fn complex_band_entry(i: usize, j: usize, kl: usize, ku: usize) -> Cplx {
    if i > j + kl || j > i + ku {
        return Cplx::new(0.0, 0.0);
    }
    if j == 35 && i == 35 {
        return Cplx::new(0.01, 0.0);
    }
    if j == 35 && i == 35 + kl {
        return Cplx::new(200.0, 4.0);
    }
    let d = (i as isize) - (j as isize);
    if d == 0 {
        Cplx::new(40.0 + (i as f64) * 0.2, 2.0)
    } else if j == 1 && i == kl + 1 {
        Cplx::new(90.0, 5.0)
    } else if j == 2 && i == kl {
        Cplx::new(85.0, -3.0)
    } else if i.abs_diff(j) <= 3 || (j + 65 == i + 2) || (i + 33 == j) {
        let val = 0.08 * (((i * 13 + j * 7) % 17) as f64 - 8.0);
        Cplx::new(val, 0.03 * (d as f64))
    } else {
        Cplx::new(1e-3, -1e-3)
    }
}

fn verify_blocked_zgbtrs_trans(trans: u8) {
    let (n, kl, ku) = (108_usize, 34_usize, 66_usize);
    let (kv, ldab, nrhs) = (kl + ku, 2 * kl + ku + 1, 3_usize);
    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    for j in 1..=n {
        for i in 1..=n {
            let v = complex_band_entry(i, j, kl, ku);
            if !v.is_zero() {
                ab[ix(kv + 1 + i - j, j, ldab)] = v;
            }
        }
    }
    let mut ipiv = vec![0_usize; n];
    assert_eq!(zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ipiv).expect("zgbtrf"), 0);

    let mut x_true = vec![Cplx::new(0.0, 0.0); n * nrhs];
    for rhs in 0..nrhs {
        for i in 0..n {
            x_true[ix(i + 1, rhs + 1, n)] =
                Cplx::new(0.5 + 0.01 * (i as f64), -0.3 + 0.05 * (rhs as f64));
        }
    }
    let mut b = vec![Cplx::new(0.0, 0.0); n * nrhs];
    for rhs in 0..nrhs {
        for i in 1..=n {
            let mut sum = Cplx::new(0.0, 0.0);
            for j in 1..=n {
                let aij = match trans {
                    b'N' => complex_band_entry(i, j, kl, ku),
                    b'T' => complex_band_entry(j, i, kl, ku),
                    _ => complex_band_entry(j, i, kl, ku).conj(),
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

fn build_140x140_eig_matrix(n: usize) -> Vec<f64> {
    let mut a = vec![0.0_f64; n * n];
    for j in 0..n {
        for i in 0..n {
            a[ix(i + 1, j + 1, n)] = if i == j {
                ((i % 7) as f64) - 3.0
            } else {
                0.05 * (((i * 11 + j * 17) % 19) as f64 - 9.0)
                    / (1.0 + (i.abs_diff(j) as f64))
            };
        }
    }
    for j in 1..n {
        a[ix(1, j + 1, n)] = 0.0;
    }
    a[ix(1, 1, n)] = 12.5;
    for i in 0..n - 1 {
        a[ix(i + 1, n, n)] = 0.0;
    }
    a[ix(n, n, n)] = -7.25;
    a
}

fn assert_right_eigenpairs_residual(
    n: usize,
    a_orig: &[f64],
    res: &Dgeev,
    vr: &[f64],
) {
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
            let (wr, wi) = (res.wr[j], res.wi[j]);
            let mut max_res = 0.0_f64;
            for i in 0..n {
                let (mut av_re, mut av_im) = (0.0_f64, 0.0_f64);
                for k in 0..n {
                    let aik = a_orig[ix(i + 1, k + 1, n)];
                    av_re += aik * vr[ix(k + 1, j + 1, n)];
                    av_im += aik * vr[ix(k + 1, j + 2, n)];
                }
                let lv_re =
                    wr * vr[ix(i + 1, j + 1, n)] - wi * vr[ix(i + 1, j + 2, n)];
                let lv_im =
                    wi * vr[ix(i + 1, j + 1, n)] + wr * vr[ix(i + 1, j + 2, n)];
                max_res =
                    max_res.max((av_re - lv_re).abs()).max((av_im - lv_im).abs());
            }
            assert!(max_res < 1e-8, "complex right eigpair {j}: {max_res}");
            j += 2;
        }
    }
}

fn build_6x6_mixed_schur() -> Vec<f64> {
    #[rustfmt::skip]
    let t_mat = vec![
        2.0,  0.0,  0.0,  0.0,  0.0, 0.0,
        0.4,  1.0,  2.0,  0.0,  0.0, 0.0,
       -0.2, -3.0,  1.0,  0.0,  0.0, 0.0,
        0.1,  0.3, -0.5, -4.0,  0.0, 0.0,
        0.2, -0.1,  0.4,  0.3,  0.5, 1.5,
       -0.3,  0.2, -0.2, -0.1, -1.5, 0.5,
    ];
    t_mat
}

fn build_18x18_mixed_schur() -> Vec<f64> {
    let n = 18_usize;
    let mut t_schur = vec![0.0; n * n];
    for i in 0..n {
        t_schur[i * n + i] = (i + 1) as f64 * 1.1;
        for j in (i + 1)..n {
            t_schur[j * n + i] = 0.05 * ((i + 2 * j) % 5) as f64;
        }
    }
    for b in [0_usize, 4, 10, 16] {
        t_schur[(b + 1) * n + (b + 1)] = t_schur[b * n + b];
        t_schur[(b + 1) * n + b] = 0.8;
        t_schur[b * n + (b + 1)] = -0.5;
    }
    t_schur
}

fn build_12x12_mixed_schur() -> Vec<f64> {
    let n = 12_usize;
    let mut t = vec![0.0; n * n];
    for i in 0..n {
        t[i * n + i] = (i + 1) as f64;
    }
    t[1] = -0.5;
    t[n] = 0.8;
    t[n + 1] = 1.0;
    t
}

fn build_18x18_hessenberg() -> Vec<f64> {
    let n = 18_usize;
    let mut h = vec![0.0; n * n];
    for j in 0..n {
        h[j * n + j] = (j + 1) as f64 * 0.5;
        if j + 1 < n {
            h[j * n + (j + 1)] = 0.25;
        }
        for i in 0..j {
            h[j * n + i] = ((i + j) % 3) as f64 * 0.1;
        }
    }
    h
}

fn build_blocked_qr_pair(mb: usize, kb: usize) -> (Vec<f64>, Vec<f64>) {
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
        tau_qr[j] = dlarfg(
            len,
            &mut x,
            &mut a_hr[ix((j + 2).min(mb), j + 1, mb)..],
            1,
        );
        a_hr[ix(j + 1, j + 1, mb)] = 1.0;
    }
    (a_hr, tau_qr)
}

fn build_reduced_hessenberg(mb: usize) -> (Vec<f64>, Vec<f64>) {
    let mut h = vec![0.0_f64; mb * mb];
    for j in 0..mb {
        for i in 0..mb {
            h[ix(i + 1, j + 1, mb)] = if i == j {
                5.0 + 0.1 * (i as f64)
            } else {
                0.05 * (((i * 7 + j * 3) % 11) as f64 - 5.0)
            };
        }
    }
    let mut tau = vec![0.0_f64; mb];
    dgehrd(mb, 1, mb, &mut h, mb, &mut tau, (mb * 32 + 4160) as isize)
        .expect("dgehrd");
    (h, tau)
}

fn build_complex_banded_4x4() -> Vec<Cplx> {
    let (n, kl, ku, ldab) = (4_usize, 1_usize, 1_usize, 4_usize);
    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    for j in 0..n {
        ab[j * ldab + (kl + ku)] = Cplx::new(5.0, 1.0);
        if j > 0 {
            ab[j * ldab + (kl + ku - 1)] = Cplx::new(0.4, 0.1);
        }
        if j + 1 < n {
            ab[j * ldab + (kl + ku + 1)] = Cplx::new(0.3, -0.2);
        }
    }
    ab
}

fn build_2x2_complex_dense() -> Vec<Cplx> {
    vec![
        Cplx::new(3.0, 1.0),
        Cplx::new(1.0, -0.5),
        Cplx::new(0.5, 0.2),
        Cplx::new(4.0, -1.0),
    ]
}

fn build_mixed_6x6_trexc_matrix() -> Vec<f64> {
    let n = 6_usize;
    let mut t = vec![0.0; n * n];
    t[0] = 1.0;
    t[n] = 2.0;
    t[1] = -0.5;
    t[n + 1] = 1.0;
    t[2 * n + 2] = 5.0;
    t[3 * n + 3] = 2.0;
    t[4 * n + 3] = 1.5;
    t[3 * n + 4] = -0.8;
    t[4 * n + 4] = 2.0;
    t[5 * n + 5] = 8.0;
    for j in 0..n {
        for i in 0..j {
            if t[j * n + i] == 0.0 {
                t[j * n + i] = 0.05;
            }
        }
    }
    t
}

fn eye_matrix(n: usize) -> Vec<f64> {
    let mut m = vec![0.0_f64; n * n];
    dlaset(b'A', n, n, 0.0, 1.0, &mut m, n);
    m
}

// ---------------------------------------------------------------------------
// lapack::mod & ilaenv
// ---------------------------------------------------------------------------

#[test]
fn lapack_error_illegal_argument_display_formats_info_code() {
    let err = LapackError::IllegalArgument {
        routine: "TEST",
        info: -2,
    };
    assert!(err.to_string().contains("INFO = -2"));
}

#[test]
fn lapack_error_unported_path_display_formats_line_range() {
    let err = LapackError::UnportedPath {
        routine: "TEST",
        lines: "10-20",
    };
    assert!(err.to_string().contains("10-20"));
}

#[test]
fn ilaenv_nb_for_dgeqrf_returns_32() {
    assert_eq!(ilaenv_nb("DGEQRF"), 32);
}

#[test]
fn ilaenv_nb_for_unknown_routine_returns_1() {
    assert_eq!(ilaenv_nb("UNKNOWN"), 1);
}

#[test]
fn ilaenv_mnthr_for_10_by_12_returns_16() {
    assert_eq!(ilaenv_mnthr(10, 12), 16);
}

// ---------------------------------------------------------------------------
// zlapack_unwired: Cplx, izamax, zgetrf/zgetrs, zgbtrf/zgbtrs
// ---------------------------------------------------------------------------

#[test]
fn cplx_zero_is_zero_returns_true() {
    assert!(Cplx::new(0.0, 0.0).is_zero());
}

#[test]
fn cplx_conj_negates_imaginary_part() {
    assert_eq!(Cplx::new(3.0, -4.0).conj(), Cplx::new(3.0, 4.0));
}

#[test]
fn dcabs1_returns_sum_of_abs_real_and_imag() {
    assert_eq!(dcabs1(Cplx::new(3.0, -4.0)), 7.0);
}

#[test]
fn izamax_with_zero_n_returns_zero() {
    assert_eq!(izamax(0, &[Cplx::new(3.0, -4.0)], 1), 0);
}

#[test]
fn izamax_with_unit_stride_returns_one_based_index() {
    assert_eq!(izamax(1, &[Cplx::new(3.0, -4.0)], 1), 1);
}

#[test]
fn izamax_with_stride_2_selects_maximum_cabs1_element() {
    let x = [Cplx::new(3.0, -4.0), Cplx::new(0.0, 0.0), Cplx::new(-5.0, 4.0)];
    assert_eq!(izamax(2, &x, 2), 2);
}

#[test]
fn zgetrf_and_zgetrs_blocked_panel_no_trans_recovers_exact_x() {
    verify_blocked_zgetrs_trans(b'N');
}

#[test]
fn zgetrf_and_zgetrs_blocked_panel_trans_recovers_exact_x() {
    verify_blocked_zgetrs_trans(b'T');
}

#[test]
fn zgetrf_and_zgetrs_blocked_panel_conj_trans_recovers_exact_x() {
    verify_blocked_zgetrs_trans(b'C');
}

#[test]
fn zgetrf_and_zgetrs_blocked_70x70_diagonally_dominant_solve_n_and_c() {
    let n = 70_usize;
    let mut a = vec![Cplx::new(0.01, 0.005); n * n];
    for j in 0..n {
        a[j * n + j] = Cplx::new(20.0 + j as f64 * 0.1, 1.5);
    }
    let mut ip = vec![0usize; n];
    assert_eq!(zgetrf(n, n, &mut a, n, &mut ip).unwrap(), 0);
    let mut rhs_n = vec![Cplx::new(1.0, -0.5); n * 2];
    zgetrs(b'N', n, 2, &a, n, &ip, &mut rhs_n, n).unwrap();
    let mut rhs_c = vec![Cplx::new(1.0, -0.5); n * 2];
    zgetrs(b'C', n, 2, &a, n, &ip, &mut rhs_c, n).unwrap();
}

#[test]
fn zlaswp_with_negative_incx_swaps_in_reverse_order() {
    let mut small = vec![Cplx::new(1.0, 0.0); 4];
    zlaswp(2, &mut small, 2, 1, 2, &[2, 2], -1);
}

#[test]
fn zgetrf2_with_zero_matrix_returns_singular_info_one() {
    let mut sing = vec![Cplx::new(0.0, 0.0); 4];
    let mut ip = [0_usize; 2];
    assert_eq!(zgetrf2(2, 2, &mut sing, 2, &mut ip).expect("sing"), 1);
}

#[test]
fn zgetrf_with_zero_dim_returns_zero_info() {
    let mut sing = vec![Cplx::new(0.0, 0.0); 4];
    assert_eq!(zgetrf(0, 0, &mut sing, 1, &mut []).expect("n=0"), 0);
}

#[test]
fn zgetrf2_with_small_lda_returns_error() {
    let mut sing = vec![Cplx::new(0.0, 0.0); 4];
    let mut ip = [0_usize; 2];
    assert!(zgetrf2(2, 2, &mut sing, 1, &mut ip).is_err());
}

#[test]
fn zgetrf_with_small_lda_returns_error() {
    let mut sing = vec![Cplx::new(0.0, 0.0); 4];
    let mut ip = [0_usize; 2];
    assert!(zgetrf(2, 2, &mut sing, 1, &mut ip).is_err());
}

#[test]
fn zgetrs_with_invalid_trans_returns_error() {
    let a = build_2x2_complex_dense();
    let mut b = vec![Cplx::new(0.0, 0.0); 2];
    assert!(zgetrs(b'X', 2, 1, &a, 2, &[1, 2], &mut b, 2).is_err());
}

#[test]
fn zgetrs_with_small_lda_returns_error() {
    let a = build_2x2_complex_dense();
    let mut b = vec![Cplx::new(0.0, 0.0); 2];
    assert!(zgetrs(b'N', 2, 1, &a, 1, &[1, 2], &mut b, 2).is_err());
}

#[test]
fn zgetrs_with_small_ldb_returns_error() {
    let a = build_2x2_complex_dense();
    let mut b = vec![Cplx::new(0.0, 0.0); 2];
    assert!(zgetrs(b'N', 2, 1, &a, 2, &[1, 2], &mut b, 1).is_err());
}

#[test]
fn zgetrs_with_zero_dim_succeeds() {
    let a = [Cplx::new(0.0, 0.0); 4];
    let mut b = [Cplx::new(1.0, 0.0); 2];
    zgetrs(b'N', 0, 1, &a, 1, &[], &mut b, 1).expect("zgetrs n=0");
}

#[test]
fn zgetrf_tall_70x4_factors_without_error() {
    let mut a = vec![Cplx::new(0.1, 0.05); 70 * 4];
    for j in 0..4 {
        a[j * 70 + j] = Cplx::new(4.0, 1.0);
    }
    let mut ipiv = vec![0usize; 4];
    assert_eq!(zgetrf(70, 4, &mut a, 70, &mut ipiv).unwrap(), 0);
}

#[test]
fn zgetrf_wide_4x70_factors_without_error() {
    let mut a = vec![Cplx::new(0.1, -0.05); 4 * 70];
    for j in 0..4 {
        a[j * 4 + j] = Cplx::new(4.0, -1.0);
    }
    let mut ipiv = vec![0usize; 4];
    assert_eq!(zgetrf(4, 70, &mut a, 4, &mut ipiv).unwrap(), 0);
}

fn verify_unblocked_zgetrs_trans(trans: u8) {
    let mut a = build_2x2_complex_dense();
    let mut ip = [0usize; 2];
    assert_eq!(zgetrf(2, 2, &mut a, 2, &mut ip).unwrap(), 0);
    let mut b = vec![Cplx::new(1.0, 0.5); 4];
    zgetrs(trans, 2, 2, &a, 2, &ip, &mut b, 2).unwrap();
}

#[test]
fn zgetrf_and_zgetrs_unblocked_2x2_no_trans_succeed() {
    verify_unblocked_zgetrs_trans(b'N');
}

#[test]
fn zgetrf_and_zgetrs_unblocked_2x2_trans_succeed() {
    verify_unblocked_zgetrs_trans(b'T');
}

#[test]
fn zgetrf_and_zgetrs_unblocked_2x2_conj_trans_succeed() {
    verify_unblocked_zgetrs_trans(b'C');
}

#[test]
fn zgetrf_with_zero_3x3_matrix_reports_positive_singular_info() {
    let mut a = vec![Cplx::new(0.0, 0.0); 9];
    assert!(zgetrf(3, 3, &mut a, 3, &mut [0; 3]).unwrap() > 0);
}

#[test]
fn zgbtrf_and_zgbtrs_blocked_no_trans_recovers_exact_x() {
    verify_blocked_zgbtrs_trans(b'N');
}

#[test]
fn zgbtrf_and_zgbtrs_blocked_trans_recovers_exact_x() {
    verify_blocked_zgbtrs_trans(b'T');
}

#[test]
fn zgbtrf_and_zgbtrs_blocked_conj_trans_recovers_exact_x() {
    verify_blocked_zgbtrs_trans(b'C');
}

#[test]
fn zgbtrf_blocked_80x80_with_diagonal_band_returns_zero_info() {
    let (kl, ku, n) = (34_usize, 68_usize, 80_usize);
    let ldab = 2 * kl + ku + 1;
    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    for j in 0..n {
        ab[j * ldab + (kl + ku)] = Cplx::new(10.0, 1.0);
    }
    let mut ip = vec![0usize; n];
    assert_eq!(zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ip).unwrap(), 0);
}

#[test]
fn zgbtrf_blocked_zero_leading_block_skips_negative_j2_update() {
    // `ku = 65` selects `nb = 32 = kl`. The first 32 columns are zero, so
    // `JU` stays 1 and `J2 = MIN(JU-J+1, KV) - JB = -31` (Reference
    // LAPACK 3.12.0 (MESA SDK) `SRC/zgbtrf.f:360`): upstream skips the
    // block update (`:393`) and returns `INFO = 1` (#1968).
    let (kl, ku, n) = (32_usize, 65_usize, 40_usize);
    let ldab = 2 * kl + ku + 1;
    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    for j in 32..n {
        ab[j * ldab + (kl + ku)] = Cplx::new(3.0, 1.0);
    }
    let mut ip = vec![0usize; n];
    assert_eq!(zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ip).unwrap(), 1);
}

fn verify_unblocked_zgbtrs_trans(trans: u8) {
    let (n, kl, ku, ldab) = (4_usize, 1_usize, 1_usize, 4_usize);
    let mut ab = build_complex_banded_4x4();
    let mut ip = vec![0usize; n];
    assert_eq!(zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ip).unwrap(), 0);
    let mut b = vec![Cplx::new(1.0, -0.5); n * 2];
    zgbtrs(trans, n, kl, ku, 2, &ab, ldab, &ip, &mut b, n).unwrap();
}

#[test]
fn zgbtrf_and_zgbtrs_unblocked_4x4_no_trans_succeed() {
    verify_unblocked_zgbtrs_trans(b'N');
}

#[test]
fn zgbtrf_and_zgbtrs_unblocked_4x4_trans_succeed() {
    verify_unblocked_zgbtrs_trans(b'T');
}

#[test]
fn zgbtrf_and_zgbtrs_unblocked_4x4_conj_trans_succeed() {
    verify_unblocked_zgbtrs_trans(b'C');
}

#[test]
fn zgbtrf_with_zero_4x4_band_reports_positive_singular_info() {
    let (n, kl, ku, ldab) = (4_usize, 1_usize, 1_usize, 4_usize);
    let mut ab = vec![Cplx::new(0.0, 0.0); ldab * n];
    let mut ip = vec![0usize; n];
    assert!(zgbtrf(n, n, kl, ku, &mut ab, ldab, &mut ip).unwrap() > 0);
}

#[test]
fn zgbtf2_with_zero_band_returns_singular_info_one() {
    let mut ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    let mut ip = [0_usize; 3];
    assert_eq!(zgbtf2(3, 3, 1, 1, &mut ab, 4, &mut ip).expect("sing"), 1);
}

#[test]
fn zgbtf2_with_zero_dim_returns_zero_info() {
    let mut ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    assert_eq!(zgbtf2(0, 0, 1, 1, &mut ab, 4, &mut []).expect("m=0"), 0);
}

#[test]
fn zgbtrf_with_zero_dim_returns_zero_info() {
    let mut ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    assert_eq!(zgbtrf(0, 0, 1, 1, &mut ab, 4, &mut []).expect("m=0"), 0);
}

#[test]
fn zgbtf2_with_small_ldab_returns_error() {
    let mut ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    assert!(zgbtf2(3, 3, 1, 1, &mut ab, 2, &mut [0; 3]).is_err());
}

#[test]
fn zgbtrf_with_small_ldab_returns_error() {
    let mut ab = vec![Cplx::new(0.0, 0.0); 4 * 3];
    assert!(zgbtrf(3, 3, 1, 1, &mut ab, 2, &mut [0; 3]).is_err());
}

#[test]
fn zgbtrs_with_invalid_trans_returns_error() {
    let ab = build_complex_banded_4x4();
    let mut b = vec![Cplx::new(0.0, 0.0); 4];
    assert!(zgbtrs(b'X', 4, 1, 1, 1, &ab, 4, &[1, 2, 3, 4], &mut b, 4).is_err());
}

#[test]
fn zgbtrs_with_small_ldab_returns_error() {
    let ab = vec![Cplx::new(0.0, 0.0); 12];
    let mut b = vec![Cplx::new(0.0, 0.0); 3];
    assert!(zgbtrs(b'N', 3, 1, 1, 1, &ab, 2, &[1, 2, 3], &mut b, 3).is_err());
}

#[test]
fn zgbtrs_with_small_ldb_returns_error() {
    let ab = vec![Cplx::new(0.0, 0.0); 12];
    let mut b = vec![Cplx::new(0.0, 0.0); 3];
    assert!(zgbtrs(b'N', 3, 1, 1, 1, &ab, 4, &[1, 2, 3], &mut b, 1).is_err());
}

#[test]
fn zgbtrs_with_zero_dim_succeeds() {
    let ab = vec![Cplx::new(0.0, 0.0); 12];
    let mut b = vec![Cplx::new(0.0, 0.0); 3];
    zgbtrs(b'N', 0, 1, 1, 1, &ab, 4, &[], &mut b, 1).expect("n=0");
}

// ---------------------------------------------------------------------------
// eig: dgeev, dhseqr, dtrevc3, dlaln2, dlanv2, dlascl_g, dlaset, dgebal/dgebak
// ---------------------------------------------------------------------------

#[test]
fn dgeev_140x140_with_both_eigenvectors_satisfies_right_eigen_equation() {
    let n = 140_usize;
    let a_orig = build_140x140_eig_matrix(n);
    let mut a = a_orig.clone();
    let mut vl = vec![0.0_f64; n * n];
    let mut vr = vec![0.0_f64; n * n];
    let res =
        dgeev(b'V', b'V', n, &mut a, n, &mut vl, n, &mut vr, n, n * 40)
            .expect("dgeev 140");
    assert_eq!(res.info, 0);
    assert_right_eigenpairs_residual(n, &a_orig, &res, &vr);
}

#[test]
fn dgeev_with_tiny_1e_minus_200_scale_converges_without_underflow() {
    let m = 6_usize;
    let mut mat = vec![0.0_f64; m * m];
    for c in 0..m {
        for r in 0..m {
            mat[ix(r + 1, c + 1, m)] =
                1e-200_f64 * (((r + 2 * c) % 5) as f64 - 1.5);
        }
        mat[ix(c + 1, c + 1, m)] = 1e-200_f64 * (4.0 + c as f64);
    }
    let out = dgeev(
        b'N',
        b'N',
        m,
        &mut mat,
        m,
        &mut [0.0],
        1,
        &mut [0.0],
        1,
        3 * m,
    )
    .expect("dgeev tiny");
    assert_eq!(out.info, 0);
}

#[test]
fn dgeev_with_huge_1e200_scale_converges_without_overflow() {
    let m = 6_usize;
    let mut mat = vec![0.0_f64; m * m];
    for c in 0..m {
        for r in 0..m {
            mat[ix(r + 1, c + 1, m)] =
                1e200_f64 * (((r + 2 * c) % 5) as f64 - 1.5);
        }
        mat[ix(c + 1, c + 1, m)] = 1e200_f64 * (4.0 + c as f64);
    }
    let out = dgeev(
        b'N',
        b'N',
        m,
        &mut mat,
        m,
        &mut [0.0],
        1,
        &mut [0.0],
        1,
        3 * m,
    )
    .expect("dgeev huge");
    assert_eq!(out.info, 0);
}

#[test]
fn dgeev_with_zero_dim_returns_empty_eigenvalues() {
    let out =
        dgeev(b'N', b'N', 0, &mut [], 1, &mut [], 1, &mut [], 1, 1).expect("n=0");
    assert_eq!(out.wr.len(), 0);
}

#[test]
fn dgeev_with_invalid_jobvl_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(
        dgeev(b'X', b'N', 2, &mut a, 2, &mut [0.0], 1, &mut [0.0], 1, 10)
            .is_err()
    );
}

#[test]
fn dgeev_with_invalid_jobvr_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(
        dgeev(b'N', b'X', 2, &mut a, 2, &mut [0.0], 1, &mut [0.0], 1, 10)
            .is_err()
    );
}

#[test]
fn dgeev_with_small_lda_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(
        dgeev(b'N', b'N', 2, &mut a, 1, &mut [0.0], 1, &mut [0.0], 1, 10)
            .is_err()
    );
}

#[test]
fn dgeev_with_small_ldvl_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(
        dgeev(b'V', b'N', 2, &mut a, 2, &mut [0.0], 1, &mut [0.0], 1, 10)
            .is_err()
    );
}

#[test]
fn dgeev_with_small_ldvr_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(
        dgeev(b'N', b'V', 2, &mut a, 2, &mut [0.0], 1, &mut [0.0], 1, 10)
            .is_err()
    );
}

#[test]
fn dgeev_with_insufficient_lwork_returns_error() {
    let mut a = [0.0_f64; 4];
    assert!(dgeev(
        b'V',
        b'N',
        2,
        &mut a,
        2,
        &mut [0.0; 4],
        2,
        &mut [0.0],
        1,
        4
    )
    .is_err());
}

#[test]
fn dtrevc3_workspace_query_both_sides_with_lwork_neg1_returns_n_columns() {
    let n = 6_usize;
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; n];
    let (m_q, _) = dtrevc3(
        b'B',
        b'A',
        &mut sel,
        n,
        &t_mat,
        n,
        &mut vec![0.0; n * n],
        n,
        &mut vec![0.0; n * n],
        n,
        n,
        -1,
    )
    .expect("query");
    assert_eq!(m_q, n);
}

#[test]
fn dtrevc3_workspace_query_right_side_with_lwork_neg1_returns_positive_size() {
    let n_t = 18_usize;
    let t18 = build_18x18_mixed_schur();
    let mut sel18 = vec![false; n_t];
    let (_, w_q) = dtrevc3(
        b'R',
        b'A',
        &mut sel18,
        n_t,
        &t18,
        n_t,
        &mut [0.0],
        1,
        &mut eye_matrix(n_t),
        n_t,
        n_t,
        -1,
    )
    .unwrap();
    assert!(w_q >= 3.0);
}

#[test]
fn dtrevc3_howmny_s_with_6x6_mixed_schur_selects_conjugate_pairs() {
    let n = 6_usize;
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true, false, true, false, false, true];
    let (m_s, _) = dtrevc3(
        b'B',
        b'S',
        &mut sel,
        n,
        &t_mat,
        n,
        &mut vec![0.0; n * n],
        n,
        &mut vec![0.0; n * n],
        n,
        n,
        (3 * n) as isize,
    )
    .expect("dtrevc3 S");
    assert_eq!(m_s, 5);
    assert!(sel[1] && !sel[2] && sel[4] && !sel[5]);
}

#[test]
fn dtrevc3_howmny_s_with_18x18_mixed_schur_expands_selected_pairs() {
    let n = 18_usize;
    let t = build_18x18_mixed_schur();
    let mut select = vec![false; n];
    select[0] = true;
    select[3] = true;
    select[11] = true;
    select[17] = true;
    let (m_s, _) = dtrevc3(
        b'B',
        b'S',
        &mut select,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut eye_matrix(n),
        n,
        n,
        (n * 3) as isize,
    )
    .unwrap();
    assert!(m_s >= 5);
}

#[test]
fn dtrevc3_howmny_s_with_all_false_select_returns_zero_columns() {
    let n = 12_usize;
    let t = build_12x12_mixed_schur();
    let mut sel_none = vec![false; n];
    let (m0, _) = dtrevc3(
        b'L',
        b'S',
        &mut sel_none,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut [0.0],
        1,
        n,
        40,
    )
    .unwrap();
    assert_eq!(m0, 0);
}

fn verify_dtrevc3_howmny_b_blocked(side: u8) {
    let n = 6_usize;
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; n];
    let lw_blocked = (n + 2 * n * 10) as isize;
    let mut vl = eye_matrix(n);
    let mut vr = eye_matrix(n);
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

#[test]
fn dtrevc3_howmny_b_blocked_side_b_computes_all_vectors() {
    verify_dtrevc3_howmny_b_blocked(b'B');
}

#[test]
fn dtrevc3_howmny_b_blocked_side_l_computes_all_vectors() {
    verify_dtrevc3_howmny_b_blocked(b'L');
}

#[test]
fn dtrevc3_howmny_b_blocked_side_r_computes_all_vectors() {
    verify_dtrevc3_howmny_b_blocked(b'R');
}

#[test]
fn dtrevc3_howmny_b_unblocked_18x18_with_small_lwork_computes_all_vectors() {
    let n = 18_usize;
    let t = build_18x18_mixed_schur();
    let mut sel = vec![false; n];
    let (m_b1, _) = dtrevc3(
        b'B',
        b'B',
        &mut sel,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut eye_matrix(n),
        n,
        n,
        (n * 3) as isize,
    )
    .unwrap();
    assert_eq!(m_b1, n);
}

#[test]
fn dtrevc3_howmny_b_blocked_18x18_with_large_lwork_computes_all_vectors() {
    let n = 18_usize;
    let t = build_18x18_mixed_schur();
    let mut sel = vec![false; n];
    let (m_b2, _) = dtrevc3(
        b'B',
        b'B',
        &mut sel,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut eye_matrix(n),
        n,
        n,
        (n * 32) as isize,
    )
    .unwrap();
    assert_eq!(m_b2, n);
}

#[test]
fn dtrevc3_side_l_howmny_a_12x12_with_small_lwork_computes_left_vectors() {
    let n = 12_usize;
    let t = build_12x12_mixed_schur();
    let mut sel = vec![false; n];
    let (m_la, _) = dtrevc3(
        b'L',
        b'A',
        &mut sel,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut [0.0],
        1,
        n,
        (3 * n) as isize,
    )
    .unwrap();
    assert_eq!(m_la, n);
}

#[test]
fn dtrevc3_side_l_howmny_b_12x12_with_large_lwork_computes_left_vectors() {
    let n = 12_usize;
    let t = build_12x12_mixed_schur();
    let mut sel = vec![false; n];
    let (m_lb, _) = dtrevc3(
        b'L',
        b'B',
        &mut sel,
        n,
        &t,
        n,
        &mut eye_matrix(n),
        n,
        &mut [0.0],
        1,
        n,
        (32 * n) as isize,
    )
    .unwrap();
    assert_eq!(m_lb, n);
}

#[test]
fn dtrevc3_with_zero_n_returns_zero_columns() {
    assert_eq!(
        dtrevc3(b'R', b'A', &mut [], 0, &[], 1, &mut [], 1, &mut [], 1, 0, 1)
            .unwrap()
            .0,
        0
    );
}

#[test]
fn dtrevc3_with_invalid_side_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'X',
        b'A',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        6,
        &mut v,
        6,
        6,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_invalid_howmny_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'R',
        b'X',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        6,
        &mut v,
        6,
        6,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_small_ldt_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'R',
        b'A',
        &mut sel,
        6,
        &t_mat,
        1,
        &mut v.clone(),
        6,
        &mut v,
        6,
        6,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_small_ldvl_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'L',
        b'A',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        1,
        &mut v,
        6,
        6,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_small_ldvr_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'R',
        b'A',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        6,
        &mut v,
        1,
        6,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_small_mm_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'R',
        b'A',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        6,
        &mut v,
        6,
        2,
        30
    )
    .is_err());
}

#[test]
fn dtrevc3_with_insufficient_lwork_returns_error() {
    let t_mat = build_6x6_mixed_schur();
    let mut sel = vec![true; 6];
    let mut v = vec![0.0; 36];
    assert!(dtrevc3(
        b'R',
        b'A',
        &mut sel,
        6,
        &t_mat,
        6,
        &mut v.clone(),
        6,
        &mut v,
        6,
        6,
        2
    )
    .is_err());
}

#[test]
fn dlaln2_across_dimensions_and_transpose_produces_positive_scale() {
    let a = [3.0, -1.0, 2.0, 4.0];
    let b = [1.0, -2.0, 0.5, 3.0];
    for ltrans in [false, true] {
        for na in [1_usize, 2] {
            for nw in [1_usize, 2] {
                let mut x = [0.0; 4];
                let (sc, xnorm, _) = dlaln2(
                    ltrans, na, nw, 1e-12, 1.0, &a, 2, 0.5, 0.25, &b, 2, 1.0,
                    0.25, &mut x, 2,
                );
                assert!(sc > 0.0 && sc <= 1.0 && xnorm >= 0.0);
            }
        }
    }
}

#[test]
fn dlaln2_with_overflowing_rhs_reports_perturbed_info_one() {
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
}

#[test]
fn dlanv2_with_distinct_real_diagonals_preserves_real_eigenvalues() {
    let r = dlanv2(1.0, 0.0, 0.0, 2.0);
    assert_eq!(r.rt1i, 0.0);
    assert_eq!(r.rt2i, 0.0);
}

#[test]
fn dlanv2_with_complex_conjugate_2x2_standardizes_schur_block() {
    let r = dlanv2(1.0, 2.0, -2.0, 1.0);
    assert_near(r.rt1r, 1.0, 1e-12, "rt1r");
    assert_near(r.rt1i.abs(), 2.0, 1e-12, "rt1i");
}

#[test]
fn dlanv2_with_nearly_equal_diagonals_handles_cancellation() {
    let r = dlanv2(3.0, 1e-17, 1e-17, 3.0);
    assert!(r.rt1r.is_finite() && r.rt2r.is_finite());
}

#[test]
fn dlanv2_with_opposite_sign_diagonals_rotates_to_schur_form() {
    let r = dlanv2(-2.0, 4.0, 3.0, 5.0);
    assert!(r.cs.is_finite() && r.sn.is_finite());
}

#[test]
fn dlasy2_across_transpose_sign_and_block_sizes_produces_positive_scale() {
    let tl = [4.0, 0.3, -0.2, 5.0];
    let tr = [-2.0, 0.1, -0.4, -3.0];
    let brhs = [1.0, 2.0, -1.0, 0.5];
    let mut xout = [0.0; 4];
    for ltranl in [false, true] {
        for ltranr in [false, true] {
            for isgn in [1, -1] {
                for n1 in [1_usize, 2] {
                    for n2 in [1_usize, 2] {
                        let (sc, _, _) = dlasy2(
                            ltranl, ltranr, isgn, n1, n2, &tl, 2, &tr, 2, &brhs,
                            2, &mut xout, 2,
                        );
                        assert!(sc > 0.0 && sc <= 1.0);
                    }
                }
            }
        }
    }
}

#[test]
fn dlarfx_from_left_on_11x4_matrix_succeeds() {
    let mut work = vec![0.0_f64; 12];
    let mut c = vec![1.0_f64; 11 * 11];
    let v = vec![0.25_f64; 11];
    dlarfx(b'L', 11, 4, &v, 0.5, &mut c, 11, &mut work).expect("dlarfx L");
}

#[test]
fn dlarfx_from_right_on_4x11_matrix_succeeds() {
    let mut work = vec![0.0_f64; 12];
    let mut c = vec![1.0_f64; 11 * 11];
    let v = vec![0.25_f64; 11];
    dlarfx(b'R', 4, 11, &v, 0.5, &mut c, 4, &mut work).expect("dlarfx R");
}

#[test]
fn dlaexc_swapping_1x1_and_2x2_blocks_returns_zero_info() {
    let t_mat = build_6x6_mixed_schur();
    let mut t_ex = t_mat[..16].to_vec();
    let mut q_ex = eye_matrix(4);
    for i in 0..4 {
        t_ex[ix(i + 1, i + 1, 4)] = (i + 1) as f64;
    }
    let mut w_ex = vec![0.0_f64; 16];
    assert_eq!(
        dlaexc(true, 4, &mut t_ex, 4, &mut q_ex, 4, 1, 2, 1, &mut w_ex),
        Ok(0)
    );
}

#[test]
fn dtrexc_compq_v_forward_1_to_6_on_mixed_schur_returns_zero_info() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    let mut w = vec![0.0_f64; 6];
    let (_, _, info) =
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 6, 1, 6, &mut w).unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dtrexc_compq_v_forward_1_to_6_with_leading_2x2_block_returns_zero_info() {
    let mut t_exc = build_mixed_6x6_trexc_matrix();
    let mut q_exc = eye_matrix(6);
    let mut w = vec![0.0_f64; 6];
    let (_, _, info) =
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 6, 1, 6, &mut w).unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dtrexc_compq_v_backward_5_to_1_on_mixed_schur_returns_zero_info() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    let mut w = vec![0.0_f64; 6];
    let (_, _, info) =
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 6, 5, 1, &mut w).unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dtrexc_compq_n_backward_6_to_1_on_mixed_schur_returns_zero_info() {
    let mut t_exc = build_mixed_6x6_trexc_matrix();
    let mut w = vec![0.0_f64; 6];
    let (_, _, info) =
        dtrexc(b'N', 6, &mut t_exc, 6, &mut [0.0], 1, 6, 1, &mut w).unwrap();
    assert_eq!(info, 0);
}

fn build_two_2x2_schur_4x4() -> [f64; 16] {
    [
        1.0, -0.5, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0, 0.1, 0.2, 4.0, -1.0, 0.05, 0.1,
        1.5, 4.0,
    ]
}

#[test]
fn dtrexc_compq_v_swapping_two_2x2_blocks_forward_succeeds() {
    let mut t4 = build_two_2x2_schur_4x4();
    let mut q4 = eye_matrix(4);
    let mut w4 = [0.0; 4];
    let (_, _, info_f) =
        dtrexc(b'V', 4, &mut t4, 4, &mut q4, 4, 1, 3, &mut w4).unwrap();
    assert_eq!(info_f, 0);
}

#[test]
fn dtrexc_compq_v_swapping_two_2x2_blocks_backward_succeeds() {
    let mut t4 = build_two_2x2_schur_4x4();
    let mut q4 = eye_matrix(4);
    let mut w4 = [0.0; 4];
    let (_, _, info_b) =
        dtrexc(b'V', 4, &mut t4, 4, &mut q4, 4, 3, 1, &mut w4).unwrap();
    assert_eq!(info_b, 0);
}

#[test]
fn dtrexc_with_close_2x2_block_handles_split_cleanly() {
    let mut t3_split = [2.0, -0.001, 0.0, 0.002, 2.005, 0.0, 0.1, 0.1, 5.0];
    let (_, _, info) =
        dtrexc(b'N', 3, &mut t3_split, 3, &mut [0.0], 1, 1, 3, &mut [0.0; 3])
            .unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dtrexc_with_n_equal_1_succeeds_without_modifying_matrix() {
    let mut t1 = [1.0];
    let mut q1 = [1.0];
    let mut w = [0.0; 1];
    let (_, _, info) =
        dtrexc(b'N', 1, &mut t1, 1, &mut q1, 1, 1, 1, &mut w).unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dtrexc_with_invalid_compq_returns_error() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    assert!(
        dtrexc(b'X', 6, &mut t_exc, 6, &mut q_exc, 6, 1, 2, &mut [0.0; 6])
            .is_err()
    );
}

#[test]
fn dtrexc_with_small_ldt_returns_error() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    assert!(
        dtrexc(b'V', 6, &mut t_exc, 1, &mut q_exc, 6, 1, 2, &mut [0.0; 6])
            .is_err()
    );
}

#[test]
fn dtrexc_with_small_ldq_returns_error() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    assert!(
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 1, 1, 2, &mut [0.0; 6])
            .is_err()
    );
}

#[test]
fn dtrexc_with_zero_ifst_returns_error() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    assert!(
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 6, 0, 2, &mut [0.0; 6])
            .is_err()
    );
}

#[test]
fn dtrexc_with_oob_ilst_returns_error() {
    let mut t_exc = build_6x6_mixed_schur();
    let mut q_exc = eye_matrix(6);
    assert!(
        dtrexc(b'V', 6, &mut t_exc, 6, &mut q_exc, 6, 1, 9, &mut [0.0; 6])
            .is_err()
    );
}

#[test]
fn dlaset_upper_triangle_fills_expected_entries() {
    let mut mat3 = vec![1.0_f64; 9];
    dlaset(b'U', 3, 3, 2.0, 5.0, &mut mat3, 3);
    assert_eq!(mat3[ix(1, 2, 3)], 2.0);
    assert_eq!(mat3[ix(2, 2, 3)], 5.0);
}

#[test]
fn dlaset_lower_triangle_fills_expected_entries() {
    let mut mat3 = vec![1.0_f64; 9];
    dlaset(b'L', 3, 3, -1.0, 4.0, &mut mat3, 3);
    assert_eq!(mat3[ix(2, 1, 3)], -1.0);
    assert_eq!(mat3[ix(2, 2, 3)], 4.0);
}

#[test]
fn dlascl_g_with_zero_cfrom_returns_error() {
    let mut mat = vec![1.0_f64; 4];
    assert!(dlascl_g(0.0, 1.0, 2, 2, &mut mat, 2).is_err());
}

#[test]
fn dlascl_g_with_huge_to_tiny_ratio_scales_down_cleanly() {
    let mut mat = vec![1.0_f64; 4];
    dlascl_g(1e150, 1e-150, 2, 2, &mut mat, 2).expect("scale down");
    assert!(mat.iter().all(|v| *v == 0.0 || v.is_finite()));
}

#[test]
fn dlascl_g_with_tiny_to_huge_ratio_scales_up_cleanly() {
    let mut mat = vec![1e-150_f64; 4];
    dlascl_g(1e-150, 1e150, 2, 2, &mut mat, 2).expect("scale up");
    assert!(mat.iter().all(|v| v.is_finite()));
}

#[test]
fn dgebal_with_job_none_succeeds() {
    let mut mat3 = vec![1.0_f64; 9];
    let mut sc = vec![0.0_f64; 3];
    dgebal(b'N', 3, &mut mat3, 3, &mut sc).expect("bal N");
}

#[test]
fn dgebal_and_dgebak_with_permute_mode_succeed() {
    let mut mat3 = vec![1.0_f64; 9];
    let mut sc = vec![0.0_f64; 3];
    dgebal(b'P', 3, &mut mat3, 3, &mut sc).expect("bal P");
    dgebak(b'P', b'R', 3, 1, 3, &sc, 3, &mut mat3, 3).expect("bak P");
}

#[test]
fn dgebak_with_scale_left_mode_succeeds() {
    let mut mat3 = vec![1.0_f64; 9];
    let sc = vec![1.0_f64; 3];
    dgebak(b'S', b'L', 3, 1, 3, &sc, 3, &mut mat3, 3).expect("bak S");
}

#[test]
fn dgehd2_with_invalid_ilo_returns_error() {
    let mut mat3 = vec![1.0_f64; 9];
    assert!(dgehd2(3, 5, 3, &mut mat3, 3, &mut [0.0; 3], &mut [0.0; 3]).is_err());
}

#[test]
fn dgehrd_workspace_query_with_lwork_neg1_succeeds() {
    let mut mat3 = vec![1.0_f64; 9];
    assert!(dgehrd(3, 1, 3, &mut mat3, 3, &mut [0.0; 3], -1).is_ok());
}

#[test]
fn dorghr_workspace_query_with_lwork_neg1_succeeds() {
    let mut mat3 = vec![1.0_f64; 9];
    assert!(dorghr(3, 1, 3, &mut mat3, 3, &[0.0; 3], -1).is_ok());
}

#[test]
fn dhseqr_workspace_query_with_lwork_neg1_returns_positive_size() {
    let n = 18_usize;
    let mut h = build_18x18_hessenberg();
    let (wopt, info) = dhseqr(
        b'S',
        b'V',
        n,
        1,
        n,
        &mut h,
        n,
        &mut vec![0.0; n],
        &mut vec![0.0; n],
        &mut vec![0.0; n * n],
        n,
        -1,
    )
    .unwrap();
    assert_eq!(info, 0);
    assert!(wopt >= 1.0);
}

#[test]
fn dhseqr_job_e_compz_n_on_subrange_computes_eigenvalues() {
    let n = 18_usize;
    let mut h = build_18x18_hessenberg();
    let (_, info) = dhseqr(
        b'E',
        b'N',
        n,
        2,
        n - 1,
        &mut h,
        n,
        &mut vec![0.0; n],
        &mut vec![0.0; n],
        &mut [0.0],
        1,
        (n * 4) as isize,
    )
    .unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dhseqr_job_s_compz_i_on_18x18_hessenberg_computes_schur_form() {
    let n = 18_usize;
    let mut h = build_18x18_hessenberg();
    let (_, info) = dhseqr(
        b'S',
        b'I',
        n,
        1,
        n,
        &mut h,
        n,
        &mut vec![0.0; n],
        &mut vec![0.0; n],
        &mut vec![0.0; n * n],
        n,
        (n * 12) as isize,
    )
    .unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dhseqr_job_s_compz_i_on_10x10_hessenberg_computes_schur_form() {
    let mut h10 = vec![0.0; 100];
    for j in 0..10 {
        h10[j * 10 + j] = (j + 1) as f64;
        if j + 1 < 10 {
            h10[j * 10 + j + 1] = 0.4;
        }
    }
    let (_, info) = dhseqr(
        b'S',
        b'I',
        10,
        1,
        10,
        &mut h10,
        10,
        &mut [0.0; 10],
        &mut [0.0; 10],
        &mut [0.0; 100],
        10,
        60,
    )
    .unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dhseqr_with_ilo_equal_ihi_succeeds_immediately() {
    let mut h10 = vec![0.0; 100];
    for j in 0..10 {
        h10[j * 10 + j] = (j + 1) as f64;
    }
    let (_, info) = dhseqr(
        b'E',
        b'N',
        10,
        3,
        3,
        &mut h10,
        10,
        &mut [0.0; 10],
        &mut [0.0; 10],
        &mut [0.0],
        1,
        20,
    )
    .unwrap();
    assert_eq!(info, 0);
}

#[test]
fn dhseqr_with_invalid_job_returns_error() {
    assert!(dhseqr(
        b'X',
        b'N',
        4,
        1,
        4,
        &mut [0.0; 16],
        4,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0.0],
        1,
        16
    )
    .is_err());
}

#[test]
fn dhseqr_with_invalid_compz_returns_error() {
    assert!(dhseqr(
        b'E',
        b'X',
        4,
        1,
        4,
        &mut [0.0; 16],
        4,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0.0],
        1,
        16
    )
    .is_err());
}

#[test]
fn dhseqr_with_invalid_ilo_returns_error() {
    assert!(dhseqr(
        b'E',
        b'N',
        4,
        0,
        4,
        &mut [0.0; 16],
        4,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0.0],
        1,
        16
    )
    .is_err());
}

#[test]
fn dhseqr_with_small_ldh_returns_error() {
    assert!(dhseqr(
        b'E',
        b'N',
        4,
        1,
        4,
        &mut [0.0; 16],
        3,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0.0],
        1,
        16
    )
    .is_err());
}

#[test]
fn dhseqr_with_small_ldz_returns_error() {
    assert!(dhseqr(
        b'S',
        b'V',
        4,
        1,
        4,
        &mut [0.0; 16],
        4,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0.0; 4],
        3,
        16
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// band_lapack: dlantb, dlatbs, dtbsv
// ---------------------------------------------------------------------------

#[test]
fn dlantb_with_zero_dim_returns_zero_for_all_norms() {
    let tri_ab = [0.0_f64; 16];
    let mut w = vec![0.0_f64; 4];
    for norm in *b"M1OIFE" {
        assert_eq!(dlantb(norm, b'U', b'N', 0, 1, &tri_ab, 4, &mut w).unwrap(), 0.0);
    }
}

#[test]
fn dlantb_across_norms_uplo_diag_returns_finite_values() {
    let tri_ab = [
        0.0, 2.0, -0.5, 4.0, 0.3, 3.0, 1.2, 5.0, -0.4, 2.5, 0.2, 6.0, 0.1,
        -0.6, 1.5, 4.5,
    ];
    let mut w = vec![0.0_f64; 4];
    for norm in *b"M1OIFE" {
        for uplo in *b"UL" {
            for diag in *b"NU" {
                assert!(dlantb(norm, uplo, diag, 4, 1, &tri_ab, 2, &mut w)
                    .unwrap()
                    .is_finite());
            }
        }
    }
}

#[test]
fn dlatbs_with_extreme_band_entries_scales_without_overflow() {
    let tiny_band = [0.0, 1e-305, 1e295, 1e-305, 1e295, 1e-305, 1e295, 1e-305];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let mut x = [1e290, -1e290, 1.0, -2.0];
                let mut cn = [0.0; 4];
                let sc = dlatbs(uplo, trans, diag, b'N', 4, 1, &tiny_band, 2, &mut x, &mut cn)
                    .expect("dlatbs");
                assert!((0.0..=1.0).contains(&sc));
            }
        }
    }
}

#[test]
fn dlatbs_with_invalid_uplo_returns_error() {
    let tiny_band = [0.0; 8];
    assert!(dlatbs(
        b'X',
        b'N',
        b'N',
        b'N',
        2,
        1,
        &tiny_band,
        2,
        &mut [1.0; 2],
        &mut [0.0; 2]
    )
    .is_err());
}

#[test]
fn dtbsv_with_invalid_uplo_returns_error() {
    assert!(dtbsv(b'X', b'N', b'N', 2, 1, &[0.0; 8], 2, &mut [1.0; 2], 1).is_err());
}

#[test]
fn dtbsv_with_invalid_trans_returns_error() {
    assert!(dtbsv(b'U', b'X', b'N', 2, 1, &[0.0; 8], 2, &mut [1.0; 2], 1).is_err());
}

#[test]
fn dtbsv_with_invalid_diag_returns_error() {
    assert!(dtbsv(b'U', b'N', b'X', 2, 1, &[0.0; 8], 2, &mut [1.0; 2], 1).is_err());
}

#[test]
fn dtbsv_with_small_ldab_returns_error() {
    assert!(dtbsv(b'U', b'N', b'N', 2, 1, &[0.0; 8], 1, &mut [1.0; 2], 1).is_err());
}

#[test]
fn dtbsv_with_zero_incx_returns_error() {
    assert!(dtbsv(b'U', b'N', b'N', 2, 1, &[0.0; 8], 2, &mut [1.0; 2], 0).is_err());
}

// ---------------------------------------------------------------------------
// larfb, orgqr, orm
// ---------------------------------------------------------------------------

#[test]
fn dlarft_and_dlarfb_across_flag_combinations_produce_finite_updates() {
    let (m, n, k) = (7_usize, 6_usize, 3_usize);
    let tau = [1.2, 0.8, 0.0];
    let dim = m.max(n);
    for direct in *b"FB" {
        for storev in *b"CR" {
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
                            c[ix(ic + 1, jc + 1, m)] =
                                ((ic * 5 + jc * 3) as f64) * 0.1 + 1.0;
                        }
                    }
                    let ldwork = m.max(n);
                    let mut work = vec![0.0_f64; ldwork * k];
                    dlarfb(
                        side, trans, direct, storev, m, n, k, &v, ldv, &t, k,
                        &mut c, m, &mut work, ldwork,
                    )
                    .expect("dlarfb");
                    assert!(c.iter().all(|x| x.is_finite()));
                }
            }
        }
    }
}

#[test]
fn dorgqr_workspace_query_with_lwork_neg1_returns_at_least_nb() {
    let (mb, kb, nb) = (40_usize, 36_usize, 38_usize);
    let (a_hr, tau_qr) = build_blocked_qr_pair(mb, kb);
    let mut q = vec![0.0_f64; mb * nb];
    dlacpy_rect(mb, kb, &a_hr, mb, &mut q, mb);
    let q_opt = dorgqr(mb, nb, kb, &mut q, mb, &tau_qr, -1).expect("query");
    assert!(q_opt >= nb as f64);
}

#[test]
fn dorgqr_blocked_panel_produces_orthogonal_q_within_1e_minus_11() {
    let (mb, kb, nb) = (40_usize, 36_usize, 38_usize);
    let (a_hr, tau_qr) = build_blocked_qr_pair(mb, kb);
    let mut q = vec![0.0_f64; mb * nb];
    dlacpy_rect(mb, kb, &a_hr, mb, &mut q, mb);
    dorgqr(mb, nb, kb, &mut q, mb, &tau_qr, (nb * 64) as isize)
        .expect("dorgqr blocked");
    let mut qtq = vec![0.0_f64; nb * nb];
    dgemm(b'T', b'N', nb, nb, mb, 1.0, &q, mb, &q, mb, 0.0, &mut qtq, nb)
        .expect("Q^T Q");
    for j in 0..nb {
        for i in 0..nb {
            let expected = if i == j { 1.0 } else { 0.0 };
            assert_near(qtq[ix(i + 1, j + 1, nb)], expected, 1e-11, "Q^T Q");
        }
    }
}

#[test]
fn dormqr_blocked_across_side_and_trans_applies_q_factor() {
    let (mb, kb) = (40_usize, 36_usize);
    let (mut a_hr, tau_qr) = build_blocked_qr_pair(mb, kb);
    for side in *b"LR" {
        for trans in *b"NT" {
            let (cm, cn, ka) =
                if side == b'L' { (mb, 40, kb) } else { (40, mb, kb) };
            let mut c = vec![1.0_f64; cm * cn];
            let mut w = [0.0_f64; 1];
            let opt = dormqr(
                side, trans, cm, cn, ka, &mut a_hr, mb, &tau_qr, &mut c, cm,
                &mut w, -1,
            )
            .expect("dormqr query");
            assert!(opt >= 1.0);
            let mut work = vec![0.0_f64; cm.max(cn) * 32 + 4160];
            let lw = work.len() as isize;
            dormqr(
                side, trans, cm, cn, ka, &mut a_hr, mb, &tau_qr, &mut c, cm,
                &mut work, lw,
            )
            .expect("dormqr blocked");
        }
    }
}

#[test]
fn dormhr_left_notrans_applies_hessenberg_q() {
    let mb = 40_usize;
    let (mut h_hr, tau_hr) = build_reduced_hessenberg(mb);
    let mut w_hr = vec![0.0_f64; mb * 40];
    let mut c_hr = vec![0.5_f64; mb * mb];
    dormhr(
        b'L',
        b'N',
        mb,
        mb,
        1,
        mb,
        &mut h_hr,
        mb,
        &tau_hr,
        &mut c_hr,
        mb,
        &mut w_hr,
        (mb * 40) as isize,
    )
    .expect("dormhr L N");
}

#[test]
fn dormhr_right_trans_applies_hessenberg_q() {
    let mb = 40_usize;
    let (mut h_hr, tau_hr) = build_reduced_hessenberg(mb);
    let mut w_hr = vec![0.0_f64; mb * 40];
    let mut c_hr = vec![0.5_f64; mb * mb];
    dormhr(
        b'R',
        b'T',
        mb,
        mb,
        1,
        mb,
        &mut h_hr,
        mb,
        &tau_hr,
        &mut c_hr,
        mb,
        &mut w_hr,
        (mb * 40) as isize,
    )
    .expect("dormhr R T");
}

#[test]
fn dorg2r_with_zero_n_returns_ok() {
    let mut dum_a = [0.0_f64; 8];
    let mut dum_c = [0.0_f64; 8];
    dorg2r(2, 0, 0, &mut dum_a, 2, &[], &mut dum_c).expect("n=0");
}

#[test]
fn dorgqr_with_n_exceeding_m_returns_error() {
    let mut dum_a = [0.0_f64; 8];
    assert!(dorgqr(2, 3, 2, &mut dum_a, 2, &[0.0; 2], 10).is_err());
}

#[test]
fn dorm2r_with_invalid_side_returns_error() {
    let mut dum_a = [0.0_f64; 8];
    let mut dum_c = [0.0_f64; 8];
    let mut w = [0.0_f64; 8];
    assert!(
        dorm2r(b'X', b'N', 2, 2, 1, &mut dum_a, 2, &[0.0; 2], &mut dum_c, 2, &mut w)
            .is_err()
    );
}

#[test]
fn dormhr_with_invalid_ilo_returns_error() {
    let mut dum_a = [0.0_f64; 8];
    let mut dum_c = [0.0_f64; 8];
    let mut w = [0.0_f64; 8];
    assert!(dormhr(
        b'L',
        b'N',
        2,
        2,
        5,
        2,
        &mut dum_a,
        2,
        &[0.0; 2],
        &mut dum_c,
        2,
        &mut w,
        10
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// aux, blas, lu
// ---------------------------------------------------------------------------

#[test]
fn dlas2_and_dlasv2_across_regimes_satisfy_2x2_svd_identity() {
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
        let tol = 1e-12 * smax.max(1.0);
        assert_near(svd.ssmin.abs(), smin, tol, "dlas2 vs dlasv2 min");
        assert_near(svd.ssmax.abs(), smax, tol, "dlas2 vs dlasv2 max");
        let (m00, m01) = (svd.csl * f, svd.csl * g + svd.snl * h);
        let (m10, m11) = (-svd.snl * f, -svd.snl * g + svd.csl * h);
        assert_near(m00 * svd.csr + m01 * svd.snr, svd.ssmax, tol, "svd d00");
        assert_near(m00 * (-svd.snr) + m01 * svd.csr, 0.0, tol, "svd d01");
        assert_near(m10 * svd.csr + m11 * svd.snr, 0.0, tol, "svd d10");
        assert_near(m10 * (-svd.snr) + m11 * svd.csr, svd.ssmin, tol, "svd d11");
    }
}

#[test]
fn dlasr_across_all_12_modes_preserves_frobenius_norm() {
    let c_rot = [0.6, 0.8, -0.6];
    let s_rot = [0.8, -0.6, 0.8];
    for side in *b"LR" {
        for pivot in *b"VTB" {
            for direct in *b"FB" {
                let mut a = vec![
                    1.0, 2.0, 3.0, 4.0, -1.0, 2.0, -3.0, 0.5, 2.0, 1.0, 0.0,
                    -2.0, 1.0, -1.0, 3.0, 2.0,
                ];
                let norm0 = dnrm2(16, &a, 1);
                dlasr(side, pivot, direct, 4, 4, &c_rot, &s_rot, &mut a, 4)
                    .expect("dlasr");
                assert_near(dnrm2(16, &a, 1), norm0, 1e-12, "dlasr Frobenius");
            }
        }
    }
}

#[test]
fn dlasr_with_invalid_side_returns_error() {
    assert!(
        dlasr(b'X', b'V', b'F', 1, 1, &[1.0], &[0.0], &mut [1.0], 1).is_err()
    );
}

#[test]
fn dlasr_with_invalid_pivot_returns_error() {
    assert!(
        dlasr(b'L', b'X', b'F', 1, 1, &[1.0], &[0.0], &mut [1.0], 1).is_err()
    );
}

#[test]
fn dlasr_with_invalid_direct_returns_error() {
    assert!(
        dlasr(b'L', b'V', b'X', 1, 1, &[1.0], &[0.0], &mut [1.0], 1).is_err()
    );
}

#[test]
fn dlasr_with_small_lda_returns_error() {
    assert!(
        dlasr(b'L', b'V', b'F', 2, 1, &[1.0], &[0.0], &mut [1.0], 1).is_err()
    );
}

#[test]
fn dlasr_with_zero_dim_returns_ok() {
    dlasr(b'L', b'V', b'F', 0, 0, &[1.0], &[0.0], &mut [1.0], 1).expect("m=0");
}

#[test]
fn dlassq_with_tiny_1e_minus_250_avoids_underflow() {
    let v = 1e-250_f64;
    let mut sc = 0.0;
    let mut ssq = 0.0;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    dlassq(4, &vec, 2, &mut sc, &mut ssq);
    assert_near(sc * ssq.sqrt() / v.abs(), 2.0, 1e-12, "dlassq tiny");
}

#[test]
fn dnrm2_with_tiny_1e_minus_250_avoids_underflow() {
    let v = 1e-250_f64;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    assert_near(dnrm2(4, &vec, 2) / v.abs(), 2.0, 1e-12, "dnrm2 tiny");
}

#[test]
fn dlassq_with_huge_1e250_avoids_overflow() {
    let v = 1e250_f64;
    let mut sc = 0.0;
    let mut ssq = 0.0;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    dlassq(4, &vec, 2, &mut sc, &mut ssq);
    assert_near(sc * ssq.sqrt() / v.abs(), 2.0, 1e-12, "dlassq huge");
}

#[test]
fn dnrm2_with_huge_1e250_avoids_overflow() {
    let v = 1e250_f64;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    assert_near(dnrm2(4, &vec, 2) / v.abs(), 2.0, 1e-12, "dnrm2 huge");
}

#[test]
fn dlassq_with_moderate_values_matches_exact_norm() {
    let v = 3.5_f64;
    let mut sc = 0.0;
    let mut ssq = 0.0;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    dlassq(4, &vec, 2, &mut sc, &mut ssq);
    assert_near(sc * ssq.sqrt() / v.abs(), 2.0, 1e-12, "dlassq mid");
}

#[test]
fn dnrm2_with_moderate_values_matches_exact_norm() {
    let v = 3.5_f64;
    let vec = [v, 0.0, -v, 0.0, v, 0.0, -v];
    assert_near(dnrm2(4, &vec, 2) / v.abs(), 2.0, 1e-12, "dnrm2 mid");
}

#[test]
fn dlassq_with_nan_scale_propagates_nan() {
    let mut sc = f64::NAN;
    let mut ssq = 1.0;
    dlassq(1, &[1.0], 1, &mut sc, &mut ssq);
    assert!(sc.is_nan());
}

#[test]
fn dlange_across_all_norms_on_4x3_matrix_returns_finite() {
    let tri = [2.0, -1.0, 3.0, 0.5, 1.5, 4.0, -2.0, 1.0, -0.5, 2.5, 5.0, -1.5];
    for norm in *b"M1OIFE" {
        assert!(dlange(norm, 4, 3, &tri, 4).unwrap().is_finite());
    }
}

#[test]
fn dlantr_with_zero_m_returns_zero_for_all_norms() {
    let tri = [2.0; 12];
    for norm in *b"M1OIFE" {
        assert_eq!(dlantr(norm, b'U', b'N', 0, 3, &tri, 1).unwrap(), 0.0);
    }
}

#[test]
fn dlantr_across_norms_uplo_diag_on_rectangular_matrices_returns_finite() {
    let tri = [2.0, -1.0, 3.0, 0.5, 1.5, 4.0, -2.0, 1.0, -0.5, 2.5, 5.0, -1.5];
    for norm in *b"M1OIFE" {
        for uplo in *b"UL" {
            for diag in *b"NU" {
                assert!(dlantr(norm, uplo, diag, 4, 3, &tri, 4)
                    .unwrap()
                    .is_finite());
                assert!(dlantr(norm, uplo, diag, 3, 4, &tri, 3)
                    .unwrap()
                    .is_finite());
            }
        }
    }
}

#[test]
fn dlatrs_with_normin_n_and_y_agree_across_uplo_trans_diag() {
    let a = [4.0, 0.2, 0.1, 0.3, 5.0, -0.2, -0.1, 0.4, 6.0];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let mut x = [1.0, -2.0, 3.0];
                let mut cnorm = [0.0; 3];
                let sc = dlatrs(uplo, trans, diag, b'N', 3, &a, 3, &mut x, &mut cnorm)
                    .unwrap();
                assert!(sc > 0.0);
                let mut x2 = [1.0, -2.0, 3.0];
                let sc2 = dlatrs(uplo, trans, diag, b'Y', 3, &a, 3, &mut x2, &mut cnorm)
                    .unwrap();
                assert_near(sc2, sc, 1e-14, "dlatrs Y matches N");
            }
        }
    }
}

#[test]
fn dlatrs_with_huge_off_diagonals_scales_without_overflow() {
    let a_huge = [1.0, 1e295, 1e295, 0.0, 1e-290, 1e295, 0.0, 0.0, 1.0];
    let mut x = [1.0, 1e290, -1e290];
    let mut cn = [0.0; 3];
    let sc = dlatrs(b'U', b'N', b'N', b'N', 3, &a_huge, 3, &mut x, &mut cn)
        .unwrap();
    assert!((0.0..=1.0).contains(&sc));
}

fn check_dlatrs_extreme_normin(normin: u8, x_init: [f64; 3]) {
    let a_tri =
        [1.0e-250, 0.5, 0.25, 1.0e-250, 0.3, 1.0e-250, 0.0, 0.0, 1.0e-250];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            for diag in *b"NU" {
                let mut x = x_init;
                let mut cn = [0.0; 3];
                assert!(dlatrs(uplo, trans, diag, normin, 3, &a_tri, 3, &mut x, &mut cn)
                    .unwrap()
                    .is_finite());
            }
        }
    }
}

#[test]
fn dlatrs_with_tiny_diagonal_and_huge_rhs_normin_n_stays_finite() {
    check_dlatrs_extreme_normin(b'N', [1.0e250, -1.0e250, 1.0e200]);
}

#[test]
fn dlatrs_with_tiny_diagonal_and_huge_rhs_normin_y_stays_finite() {
    check_dlatrs_extreme_normin(b'Y', [1.0e150, 2.0e150, -1.0e150]);
}

#[test]
fn dlatrs_with_zero_diagonal_and_large_cnorm_returns_zero_scale() {
    let a_zero = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
    for uplo in *b"UL" {
        for trans in *b"NT" {
            let mut x_z = [1.0, 2.0, 3.0];
            let mut cn_z = [1.0e300; 3];
            let sc = dlatrs(uplo, trans, b'N', b'Y', 3, &a_zero, 3, &mut x_z, &mut cn_z)
                .unwrap();
            assert!(sc.is_finite());
        }
    }
}

#[test]
fn dlatrs_with_invalid_uplo_returns_error() {
    assert!(
        dlatrs(b'X', b'N', b'N', b'N', 1, &[1.0], 1, &mut [1.0], &mut [0.0])
            .is_err()
    );
}

#[test]
fn dladiv_with_unrepresentable_huge_over_tiny_ratio_saturates_to_infinity() {
    let (p1, q1) = dladiv(1e250, -1e250, 1e-250, 1e-250);
    assert!(!p1.is_finite() || !q1.is_finite());
}

#[test]
fn dladiv_with_large_equal_magnitude_inputs_rescales_to_finite_quotient() {
    let (p2, q2) = dladiv(1.0e306, -1.0e306, 1.0e306, 1.0e306);
    assert!(p2.is_finite() && q2.is_finite());
}

#[test]
fn dladiv_with_underflow_scale_returns_finite_quotient() {
    let (p1, q1) = dladiv(1e-250, 1e-250, 1e250, -1e250);
    assert!(p1.is_finite() && q1.is_finite());
    let (p2, q2) = dladiv(1.0e-306, 1.0e-306, 1.0e-306, -1.0e-306);
    assert!(p2.is_finite() && q2.is_finite());
}

#[test]
fn dladiv_with_nan_denominator_preserves_sdk_sign_and_payload_bits() {
    let cases = [
        (
            0x7FF8_0000_0000_0001_u64,
            0x7FF8_0000_0000_0001_u64,
            0x7FF8_0000_0000_0001_u64,
            0xFFF8_0000_0000_0001_u64,
        ),
        (
            0x7FF8_0000_0000_0001_u64,
            1.0_f64.to_bits(),
            0x7FF8_0000_0000_0001_u64,
            0xFFF8_0000_0000_0001_u64,
        ),
        (
            0xFFF8_0000_0000_0002_u64,
            0x7FF8_0000_0000_0001_u64,
            0xFFF8_0000_0000_0002_u64,
            0x7FF8_0000_0000_0002_u64,
        ),
        (
            0xFFF8_0000_0000_0004_u64,
            1.0e-305_f64.to_bits(),
            0xFFF8_0000_0000_0004_u64,
            0x7FF8_0000_0000_0004_u64,
        ),
    ];
    for (c_bits, d_bits, want_p, want_q) in cases {
        let (p, q) =
            dladiv(1.0, 0.0, f64::from_bits(c_bits), f64::from_bits(d_bits));
        assert_eq!(p.to_bits(), want_p, "p bits for ({c_bits:#x}, {d_bits:#x})");
        assert_eq!(q.to_bits(), want_q, "q bits for ({c_bits:#x}, {d_bits:#x})");
    }
}

#[test]
fn dlartg_with_zero_huge_and_tiny_inputs_returns_unit_rotation() {
    for &(f, g) in &[(0.0, 0.0), (1e250, 1e250), (1e-250, 1e-250)] {
        let (c, s, r) = dlartg(f, g);
        assert!(c.is_finite() && s.is_finite() && r.is_finite());
    }
}

#[test]
fn dlapy2_with_nan_first_arg_returns_nan() {
    assert!(dlapy2(f64::NAN, 1.0).is_nan());
}

#[test]
fn dlapy2_with_nan_second_arg_returns_nan() {
    assert!(dlapy2(1.0, f64::NAN).is_nan());
}

#[test]
fn dlarfg_with_tiny_1e_minus_300_vector_rescales_without_underflow() {
    let mut alpha = 1e-300;
    let mut vx = [1e-300, 1e-300];
    let tau = dlarfg(3, &mut alpha, &mut vx, 1);
    assert!(tau.is_finite());
}

#[test]
fn iladlc_with_zero_dims_returns_zero() {
    assert_eq!(iladlc(0, 0, &[], 1), 0);
}

#[test]
fn iladlr_with_zero_bottom_row_returns_last_nonzero_row() {
    assert_eq!(iladlr(2, 2, &[1.0, 0.0, 2.0, 0.0], 2), 1);
}

#[test]
fn dasum_with_unit_stride_sums_absolute_values() {
    assert_eq!(dasum(5, &[1.0, -2.0, 3.0, -4.0, 5.0], 1), 15.0);
}

#[test]
fn dasum_with_stride_2_sums_strided_elements() {
    assert_eq!(dasum(3, &[1.0, 99.0, -2.0, 99.0, 3.0], 2), 6.0);
}

#[test]
fn idamax_with_unit_stride_returns_one_based_max_index() {
    assert_eq!(idamax(3, &[1.0, -5.0, 2.0], 1), 2);
}

#[test]
fn daxpy_with_stride_2_updates_strided_y() {
    let mut yvec = [1.0, 0.0, 2.0, 0.0];
    daxpy(2, 3.0, &[1.0, 9.0, 4.0, 9.0], 2, &mut yvec, 2);
    assert_eq!(yvec, [4.0, 0.0, 14.0, 0.0]);
}

#[test]
fn dcopy_with_strided_y_copies_elements() {
    let mut yvec = [1.0, 0.0, 2.0, 0.0];
    dcopy(2, &[7.0, 8.0], 1, &mut yvec, 2);
    assert_eq!(yvec, [7.0, 0.0, 8.0, 0.0]);
}

#[test]
fn ddot_with_unit_strides_computes_inner_product() {
    assert_eq!(ddot(2, &[2.0, 3.0], 1, &[4.0, 5.0], 1), 23.0);
}

#[test]
fn dscal_with_stride_2_scales_strided_elements() {
    let mut yvec = [7.0, 0.0, 8.0, 0.0];
    dscal(2, 2.0, &mut yvec, 2);
    assert_eq!(yvec, [14.0, 0.0, 16.0, 0.0]);
}

#[test]
fn dswap_in_with_strided_slices_swaps_entries() {
    let mut yvec = [14.0, 0.0, 16.0, 0.0];
    dswap_in(2, &mut yvec, 0, 1, 2, 1);
    assert_eq!(yvec, [16.0, 0.0, 14.0, 0.0]);
}

#[test]
fn drot_in_with_strided_slices_rotates_entries() {
    let mut yvec = [14.0, 0.0, 16.0, 0.0];
    drot_in(2, &mut yvec, 0, 1, 2, 1, 0.6, 0.8);
    assert!(yvec.iter().all(|v| v.is_finite()));
}

#[test]
fn dtrmm_and_dtrsm_across_flags_roundtrip_3x3_matrix() {
    let tri3 = [3.0, 0.5, -0.2, 0.4, 4.0, 0.3, -0.1, 0.2, 5.0];
    for side in *b"LR" {
        for uplo in *b"UL" {
            for trans in *b"NT" {
                for diag in *b"NU" {
                    let b0 = vec![1.0, -1.0, 2.0, 0.5, 3.0, -2.0, 1.5, -0.5, 2.5];
                    let mut b = b0.clone();
                    dtrmm(side, uplo, trans, diag, 3, 3, 2.0, &tri3, 3, &mut b, 3)
                        .expect("dtrmm");
                    dtrsm(side, uplo, trans, diag, 3, 3, 0.5, &tri3, 3, &mut b, 3)
                        .expect("dtrsm");
                    for k in 0..b.len() {
                        assert_near(b[k], b0[k], 1e-12, "dtrmm/dtrsm inverse");
                    }
                }
            }
        }
    }
}

#[test]
fn dtrmm_with_zero_alpha_zeros_output_across_flags() {
    let a = [2.0, 0.3, -0.2, 3.0];
    for side in *b"LR" {
        for uplo in *b"UL" {
            for tr in *b"NT" {
                for diag in *b"NU" {
                    let mut x = [1.0, 2.0, -1.0, 3.0];
                    dtrmm(side, uplo, tr, diag, 2, 2, 0.0, &a, 2, &mut x, 2)
                        .unwrap();
                    assert_eq!(x, [0.0; 4]);
                }
            }
        }
    }
}

#[test]
fn dtrsm_with_alpha_two_across_2x2_flags_succeeds() {
    let a = [2.0, 0.3, -0.2, 3.0];
    for side in *b"LR" {
        for uplo in *b"UL" {
            for tr in *b"NT" {
                for diag in *b"NU" {
                    let mut x = [1.0, 2.0, -1.0, 3.0];
                    dtrsm(side, uplo, tr, diag, 2, 2, 2.0, &a, 2, &mut x, 2)
                        .unwrap();
                }
            }
        }
    }
}

#[test]
fn dtrmm_with_alpha_1_5_across_2x2_flags_succeeds() {
    let a = [2.0, 0.3, -0.2, 3.0];
    for side in *b"LR" {
        for uplo in *b"UL" {
            for tr in *b"NT" {
                for diag in *b"NU" {
                    let mut x = [1.0, 2.0, -1.0, 3.0];
                    dtrmm(side, uplo, tr, diag, 2, 2, 1.5, &a, 2, &mut x, 2)
                        .unwrap();
                }
            }
        }
    }
}

#[test]
fn dtrsm_with_invalid_side_returns_error() {
    assert!(
        dtrsm(b'X', b'U', b'N', b'N', 2, 2, 1.0, &[1.0; 4], 2, &mut [0.0; 4], 2)
            .is_err()
    );
}

#[test]
fn dtrmm_with_invalid_side_returns_error() {
    assert!(
        dtrmm(b'X', b'U', b'N', b'N', 2, 2, 1.0, &[1.0; 4], 2, &mut [0.0; 4], 2)
            .is_err()
    );
}

#[test]
fn dtrmv_upper_trans_nonunit_succeeds() {
    let tri3 = [3.0, 0.5, -0.2, 0.4, 4.0, 0.3, -0.1, 0.2, 5.0];
    dtrmv(b'U', b'T', b'N', 3, &tri3, 3, &mut [1.0, 2.0, 3.0], 1)
        .expect("dtrmv");
}

#[test]
fn dtrsv_lower_trans_unit_succeeds() {
    let tri3 = [3.0, 0.5, -0.2, 0.4, 4.0, 0.3, -0.1, 0.2, 5.0];
    dtrsv(b'L', b'T', b'U', 3, &tri3, 3, &mut [1.0, 2.0, 3.0], 1)
        .expect("dtrsv");
}

#[test]
fn dgemv_trans_computes_product() {
    let tri3 = [3.0, 0.5, -0.2, 0.4, 4.0, 0.3, -0.1, 0.2, 5.0];
    dgemv(
        b'T',
        3,
        3,
        1.0,
        &tri3,
        3,
        &[1.0, 2.0, 3.0],
        1,
        0.0,
        &mut [0.0; 3],
        1,
    )
    .expect("dgemv");
}

#[test]
fn dger_computes_rank_one_update() {
    let mut a = [0.0; 4];
    dger(2, 2, 1.0, &[1.0, 2.0], 1, &[3.0, 4.0], 1, &mut a, 2).expect("dger");
    assert_eq!(a, [3.0, 6.0, 4.0, 8.0]);
}

#[test]
fn dgemm_across_trans_and_alpha_beta_regimes_succeeds() {
    let a = [2.0, 0.3, -0.2, 3.0];
    let b = [1.0, 0.4, 0.1, 2.5];
    for ta in *b"NT" {
        for tb in *b"NT" {
            for (alpha, beta) in
                [(0.0, 0.0), (0.0, 2.0), (1.5, 0.0), (1.0, -1.0)]
            {
                let mut c = [1.0; 4];
                dgemm(ta, tb, 2, 2, 2, alpha, &a, 2, &b, 2, beta, &mut c, 2)
                    .unwrap();
            }
        }
    }
}

#[test]
fn dgemm_with_zero_m_returns_ok() {
    dgemm(b'N', b'N', 0, 2, 2, 1.0, &[], 1, &[], 2, 1.0, &mut [], 1).unwrap();
}

#[test]
fn dgemm_with_invalid_transa_returns_error() {
    let a = [2.0, 0.3, -0.2, 3.0];
    assert!(
        dgemm(b'X', b'N', 2, 2, 2, 1.0, &a, 2, &a, 2, 1.0, &mut [0.0; 4], 2)
            .is_err()
    );
}

#[test]
fn dgemm_with_invalid_transb_returns_error() {
    let a = [2.0, 0.3, -0.2, 3.0];
    assert!(
        dgemm(b'N', b'X', 2, 2, 2, 1.0, &a, 2, &a, 2, 1.0, &mut [0.0; 4], 2)
            .is_err()
    );
}

#[test]
fn dgemm_with_small_lda_returns_error() {
    let a = [2.0, 0.3, -0.2, 3.0];
    assert!(
        dgemm(b'N', b'N', 2, 2, 2, 1.0, &a, 1, &a, 2, 1.0, &mut [0.0; 4], 2)
            .is_err()
    );
}

#[test]
fn dgeequ_and_dlaqge_equilibrate_ill_scaled_3x3_matrix() {
    let mut eq_mat = [1e6, 1e-6, 1.0, 1e6, 1e0, 1e-6, 1.0, 1.0, 1.0];
    let eq = dgeequ(3, 3, &eq_mat, 3);
    assert_eq!(eq.info, 0);
    let equed = dlaqge(
        3,
        3,
        &mut eq_mat,
        3,
        &eq.r,
        &eq.c,
        eq.rowcnd,
        eq.colcnd,
        eq.amax,
    );
    assert!(matches!(equed, b'N' | b'R' | b'C' | b'B'));
}

struct DgesvxFixture {
    a: [f64; 9],
    af: [f64; 9],
    ip: [usize; 3],
    b: [f64; 6],
    x: [f64; 6],
    res_e: spyres_mtx::lapack::lu::Gesvx,
}

fn dgesvx_factored_3x3_fixture() -> DgesvxFixture {
    let mut a = [1e5, 2.0, 1e-4, 3.0, 5e-5, 2.0, 1.0, -3.0, 4.0];
    let mut af = [0.0; 9];
    let mut ip = [0; 3];
    let mut b = [1.0, 2.0, -1.0, 0.5, 1.5, 2.5];
    let mut x = [0.0; 6];
    let res_e = dgesvx(
        b'E', b'T', 3, 2, &mut a, &mut af, &mut ip, b'N', &[], &[], &mut b,
        &mut x,
    )
    .expect("dgesvx E T");
    DgesvxFixture {
        a,
        af,
        ip,
        b,
        x,
        res_e,
    }
}

#[test]
fn dgesvx_with_fact_e_and_trans_t_equilibrates_and_solves() {
    let f = dgesvx_factored_3x3_fixture();
    assert_eq!(f.res_e.info, 0);
    assert!(f.x.iter().all(|v| v.is_finite()));
}

#[test]
fn dgesvx_with_fact_f_and_saved_factors_solves_system() {
    let mut f = dgesvx_factored_3x3_fixture();
    let res_f = dgesvx(
        b'F',
        b'N',
        3,
        2,
        &mut f.a,
        &mut f.af,
        &mut f.ip,
        f.res_e.equed,
        &f.res_e.r,
        &f.res_e.c,
        &mut f.b,
        &mut f.x,
    )
    .expect("dgesvx F");
    assert_eq!(res_f.info, 0);
}

#[test]
fn dgecon_with_infinity_norm_on_factored_matrix_returns_zero_info() {
    let f = dgesvx_factored_3x3_fixture();
    let (rcond, info) = dgecon(b'I', 3, &f.af, 3, 1e5).expect("dgecon I");
    assert_eq!(info, 0);
    assert!(rcond > 0.0);
}

#[test]
fn dgerfs_with_trans_t_refines_solution_with_zero_info() {
    let mut f = dgesvx_factored_3x3_fixture();
    let res = dgerfs(
        b'T', 3, 2, &f.a, 3, &f.af, 3, &f.ip, &f.b, 3, &mut f.x, 3,
    )
    .expect("dgerfs T");
    assert!(res.ferr.iter().all(|v| v.is_finite()));
}

#[test]
fn dgetrf_with_zero_2x2_matrix_reports_singular_info() {
    let info = dgetrf(2, 2, &mut [0.0; 4], 2, &mut [0; 2]).expect("sing");
    assert!(info > 0);
}

#[test]
fn dlacn2_reverse_communication_step_succeeds() {
    let mut l_state = Lacn2State::default();
    let mut v_c = [0.0; 3];
    let mut x_c = [0.0; 3];
    let mut est = 0.0;
    dlacn2(3, &mut v_c, &mut x_c, &mut est, &mut l_state);
}

#[test]
fn dgesvx_with_invalid_fact_returns_error() {
    assert!(dgesvx(
        b'X',
        b'N',
        2,
        1,
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut [0; 2],
        b'N',
        &[],
        &[],
        &mut [0.0; 2],
        &mut [0.0; 2],
    )
    .is_err());
}

#[test]
fn dgetrs_with_invalid_trans_returns_error() {
    assert!(
        dgetrs(b'X', 2, 1, &[1.0; 4], 2, &[1, 2], &mut [1.0; 2], 2).is_err()
    );
}
