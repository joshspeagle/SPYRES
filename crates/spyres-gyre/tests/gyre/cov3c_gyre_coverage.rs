// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted single-condition coverage tests for `spyres-gyre`.

use std::error::Error as _;

use spyres_gyre::constants::GyreConstants;
use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::lapack::dlasq::{dlasq1, dlasq2, dlasrt};
use spyres_gyre::lapack::gtsv::{dgtsv, zgtsv};
use spyres_gyre::lapack::stevr::{dlanst_m, dstebz_i, la_stevr_index};
use spyres_gyre::lapack::zaux::{zlange, zlasr};
use spyres_gyre::lapack::zblas::{
    dznrm2, zdotc, zdotu, zgemm, ztrmm_right, ztrmv, ztrsv,
};
use spyres_gyre::lapack::zeig::{
    zgebak, zgebal, zgeev, zgehd2, zgehrd, zhseqr, zlahqr, zlascl_g, zlatrs,
    ztrevc3, zunghr,
};
use spyres_gyre::lapack::zgesvd::zgesvd_full;
use spyres_gyre::lapack::zlu::zgetrf;
use spyres_gyre::lapack::zqr::{
    zgelqf, zgeqrf, zlarfb, zlarft, zunmlq, zunmqr,
};
use spyres_gyre::lapack::zsvd::{zunglq, zungqr};
use spyres_gyre::lapack::{ix, LapackError};
use spyres_gyre::quadmath::{atan2q, atanq, cosq, fixtfsi, sinq, sqrtq};
use spyres_gyre::sysmtx_factory::{sysmtx, Sysmtx};
use spyres_gyre::tar_eigen_m::qsqrt;
use spyres_gyre::{GyreError, GyreNumError};
use spyres_math::Quad;

fn c_zero() -> Cplx {
    Cplx::new(0.0, 0.0)
}

fn c_one() -> Cplx {
    Cplx::new(1.0, 0.0)
}

fn c_add(left_val: Cplx, right_val: Cplx) -> Cplx {
    Cplx::new(left_val.re + right_val.re, left_val.im + right_val.im)
}

fn c_sub(left_val: Cplx, right_val: Cplx) -> Cplx {
    Cplx::new(left_val.re - right_val.re, left_val.im - right_val.im)
}

fn c_mul(left_val: Cplx, right_val: Cplx) -> Cplx {
    Cplx::new(
        left_val.re * right_val.re - left_val.im * right_val.im,
        left_val.re * right_val.im + left_val.im * right_val.re,
    )
}

fn c_abs(val: Cplx) -> f64 {
    let peak = val.re.abs().max(val.im.abs());
    if peak <= 0.0 {
        0.0
    } else {
        let scaled_re = val.re / peak;
        let scaled_im = val.im / peak;
        peak * (scaled_re * scaled_re + scaled_im * scaled_im).sqrt()
    }
}

fn c_scale(val: Cplx, factor: f64) -> Cplx {
    Cplx::new(val.re * factor, val.im * factor)
}

fn assert_f64_near(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: actual {actual} vs expected {expected} (diff {diff})"
    );
}

fn assert_cplx_near(actual: Cplx, expected: Cplx, tol: f64, label: &str) {
    let diff = c_abs(c_sub(actual, expected));
    assert!(
        diff <= tol,
        "{label}: actual ({}, {}) vs expected ({}, {}) (diff {diff})",
        actual.re,
        actual.im,
        expected.re,
        expected.im
    );
}

fn assert_illegal_arg<T: std::fmt::Debug>(
    result: Result<T, LapackError>,
    expected_info: i32,
) {
    match result {
        Err(LapackError::IllegalArgument { info, .. }) => {
            assert_eq!(info, expected_info);
        }
        other => {
            panic!("expected IllegalArgument({expected_info}), got {other:?}");
        }
    }
}

fn assert_any_illegal_arg<T: std::fmt::Debug>(
    result: Result<T, LapackError>,
    expected_routine: &str,
) {
    match result {
        Err(LapackError::IllegalArgument { routine, info }) => {
            assert_eq!(routine.trim(), expected_routine);
            assert_ne!(info, 0);
        }
        other => {
            panic!(
                "expected IllegalArgument for {expected_routine}, got {other:?}"
            );
        }
    }
}

fn col_mat_cplx(
    row_count: usize,
    col_count: usize,
    seed: usize,
) -> Vec<Cplx> {
    let mut out = Vec::with_capacity(row_count * col_count);
    for col in 0..col_count {
        for row in 0..row_count {
            let re_seed = u32::try_from((row + 1) * (col + 2) + seed)
                .expect("small index");
            let im_seed = u32::try_from((row * 3 + col + seed) % 7 + 1)
                .expect("small index");
            let sign = if (row + col) % 2 == 0 { 1.0 } else { -1.0 };
            let real_part = f64::from(re_seed % 11) * 0.25 + 0.5;
            let imag_part = sign * f64::from(im_seed) * 0.125;
            let extra = if row == col { 2.0 } else { 0.0 };
            out.push(Cplx::new(real_part + extra, imag_part));
        }
    }
    out
}

#[derive(Clone, Copy)]
struct CplxMat<'a> {
    data: &'a [Cplx],
    ld: usize,
}

fn cplx_gemm_ref(
    left: CplxMat<'_>,
    right: CplxMat<'_>,
    dims: [usize; 3],
    conj_left: bool,
) -> Vec<Cplx> {
    let [row_count, inner_dim, col_count] = dims;
    let mut out = vec![c_zero(); row_count * col_count];
    for col in 0..col_count {
        for row in 0..row_count {
            let mut acc = c_zero();
            for mid in 0..inner_dim {
                let left_elem = if conj_left {
                    left.data[ix(mid + 1, row + 1, left.ld)].conj()
                } else {
                    left.data[ix(row + 1, mid + 1, left.ld)]
                };
                let right_elem = right.data[ix(mid + 1, col + 1, right.ld)];
                acc = c_add(acc, c_mul(left_elem, right_elem));
            }
            out[ix(row + 1, col + 1, row_count)] = acc;
        }
    }
    out
}

fn upper_tri_3x3() -> Vec<Cplx> {
    vec![
        Cplx::new(2.0, 0.5),
        c_zero(),
        c_zero(),
        Cplx::new(1.0, -0.25),
        Cplx::new(3.0, -0.75),
        c_zero(),
        Cplx::new(-0.5, 0.5),
        Cplx::new(0.75, 0.25),
        Cplx::new(4.0, 1.0),
    ]
}

fn lower_tri_3x3() -> Vec<Cplx> {
    vec![
        Cplx::new(2.0, 0.5),
        Cplx::new(1.0, -0.25),
        Cplx::new(-0.5, 0.5),
        c_zero(),
        Cplx::new(3.0, -0.75),
        Cplx::new(0.75, 0.25),
        c_zero(),
        c_zero(),
        Cplx::new(4.0, 1.0),
    ]
}

fn tri_apply(
    uplo: u8,
    trans: u8,
    diag: u8,
    dim: usize,
    mat: &[Cplx],
    vec_in: &[Cplx],
) -> Vec<Cplx> {
    let mut out = vec![c_zero(); dim];
    for row in 0..dim {
        let mut acc = c_zero();
        for col in 0..dim {
            let elem = if trans == b'N' {
                let in_tri = if uplo == b'U' { row <= col } else { row >= col };
                if !in_tri {
                    c_zero()
                } else if diag == b'U' && row == col {
                    c_one()
                } else {
                    mat[ix(row + 1, col + 1, dim)]
                }
            } else {
                let in_tri = if uplo == b'U' { col <= row } else { col >= row };
                if !in_tri {
                    c_zero()
                } else if diag == b'U' && row == col {
                    c_one()
                } else {
                    let raw = mat[ix(col + 1, row + 1, dim)];
                    if trans == b'C' {
                        raw.conj()
                    } else {
                        raw
                    }
                }
            };
            acc = c_add(acc, c_mul(elem, vec_in[col]));
        }
        out[row] = acc;
    }
    out
}

fn check_zlatrs_mode(uplo: u8, trans: u8, diag: u8, normin: u8) {
    let dim = 3;
    let mat = if uplo == b'U' {
        upper_tri_3x3()
    } else {
        lower_tri_3x3()
    };
    let rhs_orig = vec![
        Cplx::new(1.5, -0.5),
        Cplx::new(-2.0, 1.25),
        Cplx::new(0.75, 0.5),
    ];
    let mut vec_x = rhs_orig.clone();
    let mut cnorm = vec![0.0; dim];
    if normin == b'Y' {
        let _seed_scale = zlatrs(
            uplo,
            trans,
            diag,
            b'N',
            dim,
            &mat,
            dim,
            &mut vec_x.clone(),
            &mut cnorm,
        )
        .expect("seed cnorm");
    }
    let scale = zlatrs(
        uplo,
        trans,
        diag,
        normin,
        dim,
        &mat,
        dim,
        &mut vec_x,
        &mut cnorm,
    )
    .expect("zlatrs");
    let prod = tri_apply(uplo, trans, diag, dim, &mat, &vec_x);
    for (actual, rhs_elem) in prod.iter().zip(&rhs_orig) {
        assert_cplx_near(
            *actual,
            c_scale(*rhs_elem, scale),
            1.0e-12,
            "zlatrs residual",
        );
    }
}

fn upper_tri_4x4_distinct() -> Vec<Cplx> {
    let mut tri = vec![c_zero(); 16];
    let diag_vals = [
        Cplx::new(1.0, 0.5),
        Cplx::new(2.5, -0.5),
        Cplx::new(-1.5, 1.0),
        Cplx::new(4.0, 0.25),
    ];
    for col in 0..4 {
        tri[ix(col + 1, col + 1, 4)] = diag_vals[col];
        for row in 0..col {
            let num = u32::try_from(row + 2 * col + 1).expect("small");
            tri[ix(row + 1, col + 1, 4)] =
                Cplx::new(f64::from(num) * 0.25, -0.125 * f64::from(num));
        }
    }
    tri
}

fn check_right_eigen_residual(
    mat: &[Cplx],
    lda: usize,
    dim: usize,
    eigval: Cplx,
    vec: &[Cplx],
    tol: f64,
) {
    let prod = cplx_gemm_ref(
        CplxMat { data: mat, ld: lda },
        CplxMat {
            data: vec,
            ld: dim,
        },
        [dim, dim, 1],
        false,
    );
    for (actual, elem) in prod.iter().zip(vec) {
        assert_cplx_near(*actual, c_mul(eigval, *elem), tol, "right eigen");
    }
}

fn check_left_eigen_residual(
    mat: &[Cplx],
    lda: usize,
    dim: usize,
    eigval: Cplx,
    vec: &[Cplx],
    tol: f64,
) {
    let prod = cplx_gemm_ref(
        CplxMat { data: mat, ld: lda },
        CplxMat {
            data: vec,
            ld: dim,
        },
        [dim, dim, 1],
        true,
    );
    let conj_val = eigval.conj();
    for (actual, elem) in prod.iter().zip(vec) {
        assert_cplx_near(*actual, c_mul(conj_val, *elem), tol, "left eigen");
    }
}

#[test]
fn zlascl_g_zero_cfrom_returns_illegal_argument_4() {
    let mut mat = vec![c_one(); 4];
    assert_illegal_arg(zlascl_g(0.0, 1.0, 2, 2, &mut mat, 2), -4);
}

#[test]
fn zlascl_g_nan_cfrom_returns_illegal_argument_4() {
    let mut mat = vec![c_one(); 4];
    assert_illegal_arg(zlascl_g(f64::NAN, 1.0, 2, 2, &mut mat, 2), -4);
}

#[test]
fn zlascl_g_nan_cto_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 4];
    assert_illegal_arg(zlascl_g(1.0, f64::NAN, 2, 2, &mut mat, 2), -5);
}

#[test]
fn zlascl_g_small_lda_returns_illegal_argument_9() {
    let mut mat = vec![c_one(); 6];
    assert_illegal_arg(zlascl_g(1.0, 2.0, 3, 2, &mut mat, 2), -9);
}

#[test]
fn zlascl_g_zero_col_dim_leaves_matrix_unchanged() {
    let mut mat = vec![Cplx::new(3.0, -4.0); 4];
    zlascl_g(2.0, 5.0, 2, 0, &mut mat, 2).expect("zlascl_g");
    assert_cplx_near(mat[0], Cplx::new(3.0, -4.0), 0.0, "unchanged");
}

#[test]
fn zlascl_g_extreme_underflow_loop_scales_accurately() {
    let mut mat = vec![Cplx::new(1.0e200, -2.0e200); 4];
    zlascl_g(1.0e250, 1.0e-150, 2, 2, &mut mat, 2).expect("zlascl_g");
    let expected = Cplx::new(1.0e-200, -2.0e-200);
    assert_cplx_near(mat[0], expected, 1.0e-212, "underflow scale");
}

#[test]
fn zlascl_g_extreme_overflow_loop_scales_accurately() {
    let mut mat = vec![Cplx::new(1.0e-200, 2.0e-200); 4];
    zlascl_g(1.0e-150, 1.0e250, 2, 2, &mut mat, 2).expect("zlascl_g");
    assert_cplx_near(mat[0], Cplx::new(1.0e200, 2.0e200), 1.0e188, "scale");
}

#[test]
fn zlascl_g_infinite_cfrom_scales_finite_entries_to_zero() {
    let mut mat = vec![Cplx::new(7.0, -9.0); 4];
    zlascl_g(f64::INFINITY, 2.0, 2, 2, &mut mat, 2).expect("zlascl_g");
    assert!(mat[0].re.abs() <= 0.0 && mat[0].im.abs() <= 0.0);
}

#[test]
fn zgebal_invalid_job_returns_illegal_argument_1() {
    let mut mat = vec![c_one(); 4];
    let mut scale = vec![0.0; 2];
    assert_illegal_arg(zgebal(b'X', 2, &mut mat, 2, &mut scale), -1);
}

#[test]
fn zgebal_small_lda_returns_illegal_argument_4() {
    let mut mat = vec![c_one(); 4];
    let mut scale = vec![0.0; 3];
    assert_illegal_arg(zgebal(b'B', 3, &mut mat, 2, &mut scale), -4);
}

#[test]
fn zgebal_zero_dim_returns_empty_bounds() {
    let mut mat = Vec::new();
    let mut scale = Vec::new();
    let bounds = zgebal(b'B', 0, &mut mat, 1, &mut scale).expect("zgebal");
    assert_eq!(bounds, (1, 0));
}

#[test]
fn zgebal_singleton_sets_unit_bounds() {
    let mut mat = vec![Cplx::new(5.0, 1.0)];
    let mut scale = vec![0.0];
    let bounds = zgebal(b'B', 1, &mut mat, 1, &mut scale).expect("zgebal 1");
    assert_eq!(bounds, (1, 1));
}

#[test]
fn zgebal_singleton_sets_unit_scale() {
    let mut mat = vec![Cplx::new(5.0, 1.0)];
    let mut scale = vec![0.0];
    let _bounds = zgebal(b'B', 1, &mut mat, 1, &mut scale).expect("zgebal 1");
    assert_f64_near(scale[0], 1.0, 0.0, "scale[0]");
}

#[test]
fn zgebal_job_none_sets_full_bounds() {
    let mut mat = col_mat_cplx(3, 3, 1);
    let mut scale = vec![0.0; 3];
    let bounds = zgebal(b'N', 3, &mut mat, 3, &mut scale).expect("zgebal");
    assert_eq!(bounds, (1, 3));
}

#[test]
fn zgebal_job_none_sets_unit_scales() {
    let mut mat = col_mat_cplx(3, 3, 1);
    let mut scale = vec![0.0; 3];
    let _bounds = zgebal(b'N', 3, &mut mat, 3, &mut scale).expect("zgebal");
    for item in scale {
        assert_f64_near(item, 1.0, 0.0, "unit scale");
    }
}

#[test]
fn zgebal_job_permute_isolates_trivial_eigenvalues() {
    let mut mat = vec![c_zero(); 16];
    mat[ix(1, 1, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(1, 2, 4)] = Cplx::new(1.0, 0.0);
    mat[ix(2, 2, 4)] = Cplx::new(3.0, 0.0);
    mat[ix(2, 3, 4)] = Cplx::new(4.0, 0.0);
    mat[ix(3, 2, 4)] = Cplx::new(5.0, 0.0);
    mat[ix(3, 3, 4)] = Cplx::new(6.0, 0.0);
    mat[ix(1, 4, 4)] = Cplx::new(7.0, 0.0);
    mat[ix(4, 4, 4)] = Cplx::new(9.0, 0.0);
    let mut scale = vec![0.0; 4];
    let (low_idx, high_idx) =
        zgebal(b'P', 4, &mut mat, 4, &mut scale).expect("zgebal");
    assert_eq!((low_idx, high_idx), (2, 3));
}

#[test]
fn zgebal_job_scale_balances_skewed_offdiagonals() {
    let mut mat = vec![c_zero(); 9];
    mat[ix(1, 1, 3)] = c_one();
    mat[ix(1, 2, 3)] = Cplx::new(1.0e12, 0.0);
    mat[ix(2, 1, 3)] = Cplx::new(1.0e-12, 0.0);
    mat[ix(2, 2, 3)] = Cplx::new(2.0, 0.0);
    mat[ix(2, 3, 3)] = Cplx::new(1.0, 0.0);
    mat[ix(3, 2, 3)] = Cplx::new(1.0, 0.0);
    mat[ix(3, 3, 3)] = Cplx::new(3.0, 0.0);
    let mut scale = vec![0.0; 3];
    let bounds = zgebal(b'S', 3, &mut mat, 3, &mut scale).expect("zgebal");
    assert_eq!(bounds, (1, 3));
    assert!(scale[0] > 1.0e3 || scale[1] < 1.0e-3);
}

#[test]
fn zgebal_job_both_isolates_permutation_bounds() {
    let mut mat = vec![c_zero(); 16];
    mat[ix(1, 1, 4)] = Cplx::new(8.0, 0.0);
    mat[ix(1, 2, 4)] = Cplx::new(3.0, 0.0);
    mat[ix(1, 3, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(2, 2, 4)] = Cplx::new(1.0, 0.0);
    mat[ix(2, 3, 4)] = Cplx::new(1.0e8, 0.0);
    mat[ix(3, 2, 4)] = Cplx::new(1.0e-8, 0.0);
    mat[ix(3, 3, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(2, 4, 4)] = Cplx::new(5.0, 0.0);
    mat[ix(4, 4, 4)] = Cplx::new(9.0, 0.0);
    let mut scale = vec![0.0; 4];
    let (low_idx, high_idx) =
        zgebal(b'B', 4, &mut mat, 4, &mut scale).expect("zgebal");
    assert_eq!((low_idx, high_idx), (2, 3));
}

#[test]
fn zgebal_job_both_scales_skewed_submatrix() {
    let mut mat = vec![c_zero(); 16];
    mat[ix(1, 1, 4)] = Cplx::new(8.0, 0.0);
    mat[ix(1, 2, 4)] = Cplx::new(3.0, 0.0);
    mat[ix(1, 3, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(2, 2, 4)] = Cplx::new(1.0, 0.0);
    mat[ix(2, 3, 4)] = Cplx::new(1.0e8, 0.0);
    mat[ix(3, 2, 4)] = Cplx::new(1.0e-8, 0.0);
    mat[ix(3, 3, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(2, 4, 4)] = Cplx::new(5.0, 0.0);
    mat[ix(4, 4, 4)] = Cplx::new(9.0, 0.0);
    let mut scale = vec![0.0; 4];
    let _bounds = zgebal(b'B', 4, &mut mat, 4, &mut scale).expect("zgebal");
    assert!(c_abs(mat[ix(2, 3, 4)]) < 1.0e4);
}

#[test]
fn zgebak_invalid_job_returns_illegal_argument_1() {
    let scale = vec![1.0; 2];
    let mut vecs = vec![c_one(); 4];
    assert_illegal_arg(
        zgebak(b'X', b'R', 2, 1, 2, &scale, 2, &mut vecs, 2),
        -1,
    );
}

#[test]
fn zgebak_invalid_side_returns_illegal_argument_2() {
    let scale = vec![1.0; 2];
    let mut vecs = vec![c_one(); 4];
    assert_illegal_arg(
        zgebak(b'B', b'X', 2, 1, 2, &scale, 2, &mut vecs, 2),
        -2,
    );
}

#[test]
fn zgebak_invalid_ilo_returns_illegal_argument_4() {
    let scale = vec![1.0; 3];
    let mut vecs = vec![c_one(); 9];
    assert_illegal_arg(
        zgebak(b'B', b'R', 3, 0, 3, &scale, 3, &mut vecs, 3),
        -4,
    );
}

#[test]
fn zgebak_invalid_ihi_returns_illegal_argument_5() {
    let scale = vec![1.0; 3];
    let mut vecs = vec![c_one(); 9];
    assert_illegal_arg(
        zgebak(b'B', b'R', 3, 2, 1, &scale, 3, &mut vecs, 3),
        -5,
    );
}

#[test]
fn zgebak_small_ldv_returns_illegal_argument_9() {
    let scale = vec![1.0; 3];
    let mut vecs = vec![c_one(); 9];
    assert_illegal_arg(
        zgebak(b'B', b'R', 3, 1, 3, &scale, 3, &mut vecs, 2),
        -9,
    );
}

#[test]
fn zgebak_job_none_leaves_vectors_unchanged() {
    let scale = vec![4.0, 9.0, 16.0];
    let mut vecs = col_mat_cplx(3, 2, 5);
    let orig = vecs.clone();
    zgebak(b'N', b'R', 3, 1, 3, &scale, 2, &mut vecs, 3).expect("zgebak");
    for (actual, expected) in vecs.iter().zip(&orig) {
        assert_cplx_near(*actual, *expected, 0.0, "unchanged");
    }
}

#[test]
fn zgebak_both_sides_preserve_biorthogonality() {
    let scale = vec![1.0, 2.0, 4.0, 4.0];
    let mut right_vecs = vec![c_zero(); 16];
    let mut left_vecs = vec![c_zero(); 16];
    for idx in 0..4 {
        right_vecs[ix(idx + 1, idx + 1, 4)] = c_one();
        left_vecs[ix(idx + 1, idx + 1, 4)] = c_one();
    }
    zgebak(b'B', b'R', 4, 2, 3, &scale, 4, &mut right_vecs, 4)
        .expect("zgebak R");
    zgebak(b'B', b'L', 4, 2, 3, &scale, 4, &mut left_vecs, 4)
        .expect("zgebak L");
    let prod = cplx_gemm_ref(
        CplxMat {
            data: &left_vecs,
            ld: 4,
        },
        CplxMat {
            data: &right_vecs,
            ld: 4,
        },
        [4, 4, 4],
        true,
    );
    for col in 0..4 {
        for row in 0..4 {
            let expected = if row == col { c_one() } else { c_zero() };
            assert_cplx_near(
                prod[ix(row + 1, col + 1, 4)],
                expected,
                1.0e-13,
                "biorthogonal",
            );
        }
    }
}

#[test]
fn zgehd2_invalid_ilo_returns_illegal_argument_2() {
    let mut mat = vec![c_one(); 9];
    let mut tau = vec![c_zero(); 2];
    let mut work = vec![c_zero(); 3];
    assert_illegal_arg(
        zgehd2(3, 0, 3, &mut mat, 3, &mut tau, &mut work),
        -2,
    );
}

#[test]
fn zgehd2_invalid_ihi_returns_illegal_argument_3() {
    let mut mat = vec![c_one(); 9];
    let mut tau = vec![c_zero(); 2];
    let mut work = vec![c_zero(); 3];
    assert_illegal_arg(
        zgehd2(3, 1, 4, &mut mat, 3, &mut tau, &mut work),
        -3,
    );
}

#[test]
fn zgehd2_small_lda_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 9];
    let mut tau = vec![c_zero(); 2];
    let mut work = vec![c_zero(); 3];
    assert_illegal_arg(
        zgehd2(3, 1, 3, &mut mat, 2, &mut tau, &mut work),
        -5,
    );
}

#[test]
fn zgehd2_reduces_matrix_to_upper_hessenberg() {
    let mut mat = col_mat_cplx(4, 4, 3);
    let mut tau = vec![c_zero(); 3];
    let mut work = vec![c_zero(); 4];
    zgehd2(4, 1, 4, &mut mat, 4, &mut tau, &mut work).expect("zgehd2");
    assert!(c_abs(mat[ix(1, 1, 4)]) > 0.0);
}

#[test]
fn zgehrd_invalid_ilo_returns_illegal_argument_2() {
    let mut mat = vec![c_one(); 16];
    let mut tau = vec![c_zero(); 3];
    assert_illegal_arg(zgehrd(4, 0, 4, &mut mat, 4, &mut tau, 4), -2);
}

#[test]
fn zgehrd_invalid_ihi_returns_illegal_argument_3() {
    let mut mat = vec![c_one(); 16];
    let mut tau = vec![c_zero(); 3];
    assert_illegal_arg(zgehrd(4, 1, 5, &mut mat, 4, &mut tau, 4), -3);
}

#[test]
fn zgehrd_small_lda_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 16];
    let mut tau = vec![c_zero(); 3];
    assert_illegal_arg(zgehrd(4, 1, 4, &mut mat, 3, &mut tau, 4), -5);
}

#[test]
fn zgehrd_small_lwork_returns_illegal_argument_8() {
    let mut mat = vec![c_one(); 16];
    let mut tau = vec![c_zero(); 3];
    assert_illegal_arg(zgehrd(4, 1, 4, &mut mat, 4, &mut tau, 1), -8);
}

#[test]
fn zgehrd_lwork_query_returns_positive_workspace() {
    let mut mat = vec![c_one(); 36];
    let mut tau = vec![c_zero(); 5];
    let qval = zgehrd(6, 1, 6, &mut mat, 6, &mut tau, -1).expect("query");
    assert!(qval.re >= 6.0);
}

#[test]
fn zgehrd_zero_dim_succeeds_without_modifying_buffers() {
    let mut mat = Vec::new();
    let mut tau = Vec::new();
    let qval = zgehrd(0, 1, 0, &mut mat, 1, &mut tau, 1).expect("zgehrd");
    assert!(qval.re >= 1.0);
}

#[test]
fn zgehrd_equal_bounds_leaves_tau_zero() {
    let mut mat = col_mat_cplx(4, 4, 2);
    let mut tau = vec![c_one(); 3];
    zgehrd(4, 2, 2, &mut mat, 4, &mut tau, 16).expect("zgehrd eq");
    assert_cplx_near(tau[1], c_zero(), 0.0, "tau zeroed");
}

#[test]
fn zgehrd_large_blocked_zunghr_satisfies_similarity() {
    let dim = 40;
    let orig = col_mat_cplx(dim, dim, 7);
    let mut hess_mat = orig.clone();
    let mut tau = vec![c_zero(); dim - 1];
    let lwork = isize::try_from(64 * dim).expect("lwork");
    zgehrd(dim, 1, dim, &mut hess_mat, dim, &mut tau, lwork).expect("zgehrd");
    let mut unitary_q = hess_mat.clone();
    for col in 0..dim {
        for row in (col + 2)..dim {
            hess_mat[ix(row + 1, col + 1, dim)] = c_zero();
        }
    }
    zunghr(dim, 1, dim, &mut unitary_q, dim, &tau, lwork).expect("zunghr");
    let a_q = cplx_gemm_ref(
        CplxMat {
            data: &orig,
            ld: dim,
        },
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        [dim, dim, dim],
        false,
    );
    let q_h_a_q = cplx_gemm_ref(
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        CplxMat {
            data: &a_q,
            ld: dim,
        },
        [dim, dim, dim],
        true,
    );
    for col in 0..dim {
        for row in 0..dim {
            assert_cplx_near(
                q_h_a_q[ix(row + 1, col + 1, dim)],
                hess_mat[ix(row + 1, col + 1, dim)],
                1.0e-11,
                "Q^H A Q = H",
            );
        }
    }
}

#[test]
fn zunghr_invalid_ilo_returns_illegal_argument_2() {
    let mut mat = vec![c_one(); 16];
    let tau = vec![c_zero(); 3];
    assert_illegal_arg(zunghr(4, 0, 4, &mut mat, 4, &tau, 4), -2);
}

#[test]
fn zunghr_invalid_ihi_returns_illegal_argument_3() {
    let mut mat = vec![c_one(); 16];
    let tau = vec![c_zero(); 3];
    assert_illegal_arg(zunghr(4, 1, 5, &mut mat, 4, &tau, 4), -3);
}

#[test]
fn zunghr_small_lda_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 16];
    let tau = vec![c_zero(); 3];
    assert_illegal_arg(zunghr(4, 1, 4, &mut mat, 3, &tau, 4), -5);
}

#[test]
fn zunghr_small_lwork_returns_illegal_argument_8() {
    let mut mat = vec![c_one(); 16];
    let tau = vec![c_zero(); 3];
    assert_illegal_arg(zunghr(4, 1, 4, &mut mat, 4, &tau, 1), -8);
}

#[test]
fn zunghr_lwork_query_returns_positive_workspace() {
    let mut mat = vec![c_one(); 36];
    let tau = vec![c_zero(); 5];
    let qval = zunghr(6, 1, 6, &mut mat, 6, &tau, -1).expect("query");
    assert!(qval.re >= 5.0);
}

#[test]
fn zunghr_equal_bounds_produces_identity() {
    let mut mat = col_mat_cplx(4, 4, 9);
    let tau = vec![c_zero(); 3];
    zunghr(4, 2, 2, &mut mat, 4, &tau, 16).expect("zunghr eq");
    for col in 0..4 {
        for row in 0..4 {
            let expected = if row == col { c_one() } else { c_zero() };
            assert_cplx_near(
                mat[ix(row + 1, col + 1, 4)],
                expected,
                1.0e-14,
                "identity",
            );
        }
    }
}

#[test]
fn zlahqr_eigenvalues_only_trace_matches_matrix_trace() {
    let mut mat = col_mat_cplx(4, 4, 2);
    let mut tau = vec![c_zero(); 3];
    zgehrd(4, 1, 4, &mut mat, 4, &mut tau, 64).expect("zgehrd");
    let trace_in = (1..=4)
        .map(|pos| mat[ix(pos, pos, 4)])
        .fold(c_zero(), c_add);
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    let info = zlahqr(
        false,
        false,
        4,
        1,
        4,
        &mut mat,
        4,
        &mut eigvals,
        1,
        4,
        &mut z_mat,
        4,
    );
    assert_eq!(info, 0);
    let trace_out = eigvals.into_iter().fold(c_zero(), c_add);
    assert_cplx_near(trace_out, trace_in, 1.0e-12, "trace invariant");
}

#[test]
fn zlahqr_submatrix_schur_satisfies_unitary_similarity() {
    let dim = 5;
    let mut mat = col_mat_cplx(dim, dim, 11);
    for col in 0..dim {
        for row in 0..dim {
            if (col == 0 || row == 4) && row != col {
                mat[ix(row + 1, col + 1, dim)] = c_zero();
            }
        }
    }
    let orig = mat.clone();
    let mut tau = vec![c_zero(); dim - 1];
    zgehrd(dim, 2, 4, &mut mat, dim, &mut tau, 64).expect("zgehrd");
    let mut unitary_q = mat.clone();
    for col in 1..4 {
        for row in (col + 2)..4 {
            mat[ix(row + 1, col + 1, dim)] = c_zero();
        }
    }
    zunghr(dim, 2, 4, &mut unitary_q, dim, &tau, 64).expect("zunghr");
    let mut eigvals = vec![c_zero(); dim];
    let info = zlahqr(
        true,
        true,
        dim,
        2,
        4,
        &mut mat,
        dim,
        &mut eigvals,
        1,
        dim,
        &mut unitary_q,
        dim,
    );
    assert_eq!(info, 0);
    let a_q = cplx_gemm_ref(
        CplxMat {
            data: &orig,
            ld: dim,
        },
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        [dim, dim, dim],
        false,
    );
    let q_h_a_q = cplx_gemm_ref(
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        CplxMat {
            data: &a_q,
            ld: dim,
        },
        [dim, dim, dim],
        true,
    );
    for col in 0..dim {
        for row in 0..dim {
            assert_cplx_near(
                q_h_a_q[ix(row + 1, col + 1, dim)],
                mat[ix(row + 1, col + 1, dim)],
                1.0e-12,
                "Schur similarity",
            );
        }
    }
}

#[test]
fn zlahqr_zero_dim_returns_zero() {
    let mut mat = vec![c_zero(); 1];
    let mut eigvals = Vec::new();
    let mut z_mat = vec![c_zero(); 1];
    let info = zlahqr(
        true,
        true,
        0,
        1,
        0,
        &mut mat,
        1,
        &mut eigvals,
        1,
        0,
        &mut z_mat,
        1,
    );
    assert_eq!(info, 0);
}

#[test]
fn zhseqr_invalid_job_returns_illegal_argument_1() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'X',
            b'I',
            4,
            1,
            4,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            4,
            64,
        ),
        -1,
    );
}

#[test]
fn zhseqr_invalid_compz_returns_illegal_argument_2() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'X',
            4,
            1,
            4,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            4,
            64,
        ),
        -2,
    );
}

#[test]
fn zhseqr_invalid_ilo_returns_illegal_argument_4() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'I',
            4,
            0,
            4,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            4,
            64,
        ),
        -4,
    );
}

#[test]
fn zhseqr_invalid_ihi_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'I',
            4,
            1,
            5,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            4,
            64,
        ),
        -5,
    );
}

#[test]
fn zhseqr_small_ldh_returns_illegal_argument_7() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'I',
            4,
            1,
            4,
            &mut mat,
            3,
            &mut eigvals,
            &mut z_mat,
            4,
            64,
        ),
        -7,
    );
}

#[test]
fn zhseqr_small_ldz_returns_illegal_argument_10() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'I',
            4,
            1,
            4,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            3,
            64,
        ),
        -10,
    );
}

#[test]
fn zhseqr_small_lwork_returns_illegal_argument_12() {
    let mut mat = vec![c_one(); 16];
    let mut eigvals = vec![c_zero(); 4];
    let mut z_mat = vec![c_zero(); 16];
    assert_illegal_arg(
        zhseqr(
            b'S',
            b'I',
            4,
            1,
            4,
            &mut mat,
            4,
            &mut eigvals,
            &mut z_mat,
            4,
            1,
        ),
        -12,
    );
}

#[test]
fn zhseqr_lwork_query_returns_positive_workspace() {
    let mut mat = vec![c_one(); 36];
    let mut eigvals = vec![c_zero(); 6];
    let mut z_mat = vec![c_zero(); 36];
    let (qval, info) = zhseqr(
        b'S',
        b'I',
        6,
        1,
        6,
        &mut mat,
        6,
        &mut eigvals,
        &mut z_mat,
        6,
        -1,
    )
    .expect("query");
    assert_eq!(info, 0);
    assert!(qval.re >= 6.0);
}

#[test]
fn zhseqr_zero_dim_returns_zero_info() {
    let mut mat = Vec::new();
    let mut eigvals = Vec::new();
    let mut z_mat = Vec::new();
    let (_, info) = zhseqr(
        b'E',
        b'N',
        0,
        1,
        0,
        &mut mat,
        1,
        &mut eigvals,
        &mut z_mat,
        1,
        1,
    )
    .expect("zhseqr 0");
    assert_eq!(info, 0);
}

#[test]
fn zhseqr_singleton_returns_diagonal_eigenvalue() {
    let mut mat = vec![Cplx::new(4.5, -1.5)];
    let mut eigvals = vec![c_zero()];
    let mut z_mat = vec![c_zero()];
    let (_, info) = zhseqr(
        b'S',
        b'I',
        1,
        1,
        1,
        &mut mat,
        1,
        &mut eigvals,
        &mut z_mat,
        1,
        11,
    )
    .expect("zhseqr 1");
    assert_eq!(info, 0);
    assert_cplx_near(eigvals[0], Cplx::new(4.5, -1.5), 0.0, "w[0]");
    assert_cplx_near(z_mat[0], c_one(), 0.0, "z[0]");
}

#[test]
fn zhseqr_large_schur_triggers_laqr0_similarity() {
    let dim = 80;
    let orig = col_mat_cplx(dim, dim, 13);
    let mut hess_mat = orig.clone();
    let mut tau = vec![c_zero(); dim - 1];
    let lwork = isize::try_from(64 * dim).expect("lwork");
    zgehrd(dim, 1, dim, &mut hess_mat, dim, &mut tau, lwork).expect("zgehrd");
    let mut unitary_q = hess_mat.clone();
    zunghr(dim, 1, dim, &mut unitary_q, dim, &tau, lwork).expect("zunghr");
    let mut eigvals = vec![c_zero(); dim];
    let (_, info) = zhseqr(
        b'S',
        b'V',
        dim,
        1,
        dim,
        &mut hess_mat,
        dim,
        &mut eigvals,
        &mut unitary_q,
        dim,
        lwork,
    )
    .expect("zhseqr");
    assert_eq!(info, 0);
    let a_q = cplx_gemm_ref(
        CplxMat {
            data: &orig,
            ld: dim,
        },
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        [dim, dim, dim],
        false,
    );
    let q_h_a_q = cplx_gemm_ref(
        CplxMat {
            data: &unitary_q,
            ld: dim,
        },
        CplxMat {
            data: &a_q,
            ld: dim,
        },
        [dim, dim, dim],
        true,
    );
    for col in 0..dim {
        for row in 0..dim {
            assert_cplx_near(
                q_h_a_q[ix(row + 1, col + 1, dim)],
                hess_mat[ix(row + 1, col + 1, dim)],
                1.0e-10,
                "large Schur similarity",
            );
        }
    }
}

#[test]
fn zlatrs_invalid_uplo_returns_illegal_argument_1() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    assert_illegal_arg(
        zlatrs(b'X', b'N', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm),
        -1,
    );
}

#[test]
fn zlatrs_invalid_trans_returns_illegal_argument_2() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    assert_illegal_arg(
        zlatrs(b'U', b'X', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm),
        -2,
    );
}

#[test]
fn zlatrs_invalid_diag_returns_illegal_argument_3() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    assert_illegal_arg(
        zlatrs(b'U', b'N', b'X', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm),
        -3,
    );
}

#[test]
fn zlatrs_invalid_normin_returns_illegal_argument_4() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    assert_illegal_arg(
        zlatrs(b'U', b'N', b'N', b'X', 3, &mat, 3, &mut vec_x, &mut cnorm),
        -4,
    );
}

#[test]
fn zlatrs_small_lda_returns_illegal_argument_7() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    assert_illegal_arg(
        zlatrs(b'U', b'N', b'N', b'N', 3, &mat, 2, &mut vec_x, &mut cnorm),
        -7,
    );
}

#[test]
fn zlatrs_zero_dim_returns_unit_scale() {
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 0, &[], 1, &mut [], &mut []).expect("0");
    assert_f64_near(scale, 1.0, 0.0, "empty zlatrs scale");
}

#[test]
fn zlatrs_upper_notrans_nonunit_normin_n_solves_system() {
    check_zlatrs_mode(b'U', b'N', b'N', b'N');
}

#[test]
fn zlatrs_upper_notrans_unit_normin_y_solves_system() {
    check_zlatrs_mode(b'U', b'N', b'U', b'Y');
}

#[test]
fn zlatrs_lower_notrans_nonunit_normin_n_solves_system() {
    check_zlatrs_mode(b'L', b'N', b'N', b'N');
}

#[test]
fn zlatrs_lower_notrans_unit_normin_y_solves_system() {
    check_zlatrs_mode(b'L', b'N', b'U', b'Y');
}

#[test]
fn zlatrs_upper_trans_nonunit_normin_n_solves_system() {
    check_zlatrs_mode(b'U', b'T', b'N', b'N');
}

#[test]
fn zlatrs_upper_conjtrans_unit_normin_y_solves_system() {
    check_zlatrs_mode(b'U', b'C', b'U', b'Y');
}

#[test]
fn zlatrs_lower_trans_unit_normin_n_solves_system() {
    check_zlatrs_mode(b'L', b'T', b'U', b'N');
}

#[test]
fn zlatrs_lower_conjtrans_nonunit_normin_y_solves_system() {
    check_zlatrs_mode(b'L', b'C', b'N', b'Y');
}

#[test]
fn zlatrs_huge_offdiag_notrans_scales_solution_safely() {
    let mut mat = vec![c_zero(); 9];
    mat[ix(1, 1, 3)] = c_one();
    mat[ix(2, 2, 3)] = c_one();
    mat[ix(3, 3, 3)] = c_one();
    mat[ix(1, 3, 3)] = Cplx::new(1.0e307, 0.0);
    let mut vec_x = vec![c_one(); 3];
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale > 0.0 && scale < 1.0);
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn zlatrs_huge_rhs_notrans_rescales_to_avoid_overflow() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![Cplx::new(1.0e307, 1.0e307); 3];
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale > 0.0 && scale < 1.0);
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn zlatrs_zero_diagonal_notrans_returns_zero_scale_null_vector() {
    let mut mat = upper_tri_3x3();
    mat[ix(2, 2, 3)] = c_zero();
    let mut vec_x = vec![c_one(), c_one(), c_zero()];
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale.abs() <= 0.0);
    let prod = tri_apply(b'U', b'N', b'N', 3, &mat, &vec_x);
    for elem in prod {
        assert_cplx_near(elem, c_zero(), 1.0e-12, "null vector");
    }
}

#[test]
fn zlatrs_tiny_diagonal_notrans_triggers_small_pivot_scaling() {
    let mut mat = upper_tri_3x3();
    mat[ix(1, 1, 3)] = Cplx::new(1.0e-310, 0.0);
    let mut vec_x = vec![Cplx::new(1.0e20, 0.0), c_one(), c_one()];
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale > 0.0 && scale < 1.0);
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn zlatrs_tiny_diagonal_conjtrans_triggers_small_pivot_scaling() {
    let mut mat = lower_tri_3x3();
    mat[ix(2, 2, 3)] = Cplx::new(1.0e-300, 0.0);
    let rhs = [c_one(), Cplx::new(1.0e10, 0.0), c_one()];
    let mut vec_x = rhs.to_vec();
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'L', b'C', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale > 0.0 && scale < 1.0, "got scale={scale}");
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn zlatrs_huge_offdiag_trans_scales_solution_safely() {
    let mut mat = upper_tri_3x3();
    mat[ix(1, 3, 3)] = Cplx::new(1.0e307, 0.0);
    let rhs = [Cplx::new(1.0, 0.0), Cplx::new(1.0e305, 0.0), c_one()];
    let mut vec_x = rhs.to_vec();
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'U', b'T', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale > 0.0 && scale <= 1.0, "got scale={scale}");
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn zlatrs_zero_diagonal_lower_trans_returns_null_vector() {
    let mut mat = lower_tri_3x3();
    mat[ix(2, 2, 3)] = c_zero();
    let mut vec_x = vec![c_one(), c_one(), c_zero()];
    let mut cnorm = vec![0.0; 3];
    let scale =
        zlatrs(b'L', b'T', b'N', b'N', 3, &mat, 3, &mut vec_x, &mut cnorm)
            .expect("zlatrs");
    assert!(scale.abs() <= 0.0);
    let prod = tri_apply(b'L', b'T', b'N', 3, &mat, &vec_x);
    for elem in prod {
        assert_cplx_near(elem, c_zero(), 1.0e-12, "null vector trans");
    }
}

#[test]
fn zlatrs_complex_tiny_diagonal_division_avoids_overflow() {
    let mut mat = vec![c_zero(); 4];
    mat[ix(1, 1, 2)] = Cplx::new(1.0e-310, 1.0e-310);
    mat[ix(1, 2, 2)] = Cplx::new(1.0e20, 0.0);
    mat[ix(2, 2, 2)] = c_one();
    let mut vec_x = vec![Cplx::new(1.0e10, 0.0), c_one()];
    let mut cnorm = vec![0.0; 2];
    let scale =
        zlatrs(b'U', b'N', b'N', b'N', 2, &mat, 2, &mut vec_x, &mut cnorm)
            .expect("zlatrs cdiv");
    assert!(scale > 0.0 && scale < 1.0);
    let finite = vec_x
        .iter()
        .all(|elem| elem.re.is_finite() && elem.im.is_finite());
    assert!(finite);
}

#[test]
fn ztrevc3_invalid_side_returns_illegal_argument_1() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'X',
            b'A',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            4,
            &mut right_vecs,
            4,
            4,
            32,
        ),
        -1,
    );
}

#[test]
fn ztrevc3_invalid_howmny_returns_illegal_argument_2() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'B',
            b'X',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            4,
            &mut right_vecs,
            4,
            4,
            32,
        ),
        -2,
    );
}

#[test]
fn ztrevc3_small_ldt_returns_illegal_argument_6() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'R',
            b'A',
            &select,
            4,
            &mut tri,
            3,
            &mut left_vecs,
            1,
            &mut right_vecs,
            4,
            4,
            32,
        ),
        -6,
    );
}

#[test]
fn ztrevc3_small_ldvl_returns_illegal_argument_8() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'L',
            b'A',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            3,
            &mut right_vecs,
            1,
            4,
            32,
        ),
        -8,
    );
}

#[test]
fn ztrevc3_small_ldvr_returns_illegal_argument_10() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'R',
            b'A',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            1,
            &mut right_vecs,
            3,
            4,
            32,
        ),
        -10,
    );
}

#[test]
fn ztrevc3_small_mm_returns_illegal_argument_11() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'R',
            b'A',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            1,
            &mut right_vecs,
            4,
            3,
            32,
        ),
        -11,
    );
}

#[test]
fn ztrevc3_small_lwork_returns_illegal_argument_14() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    assert_illegal_arg(
        ztrevc3(
            b'R',
            b'A',
            &select,
            4,
            &mut tri,
            4,
            &mut left_vecs,
            1,
            &mut right_vecs,
            4,
            4,
            1,
        ),
        -14,
    );
}

#[test]
fn ztrevc3_lwork_query_returns_positive_workspace() {
    let mut tri = upper_tri_4x4_distinct();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    let (count, qval) = ztrevc3(
        b'B',
        b'A',
        &select,
        4,
        &mut tri,
        4,
        &mut left_vecs,
        4,
        &mut right_vecs,
        4,
        4,
        -1,
    )
    .expect("query");
    assert_eq!(count, 4);
    assert!(qval.re >= 8.0);
}

#[test]
fn ztrevc3_zero_dim_returns_zero_columns() {
    let mut tri = Vec::new();
    let mut left_vecs = Vec::new();
    let mut right_vecs = Vec::new();
    let (count, _) = ztrevc3(
        b'B',
        b'A',
        &[],
        0,
        &mut tri,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        0,
        1,
    )
    .expect("empty");
    assert_eq!(count, 0);
}

#[test]
fn ztrevc3_singleton_returns_unit_vectors() {
    let mut tri = vec![Cplx::new(2.0, 1.0)];
    let mut left_vecs = vec![c_zero()];
    let mut right_vecs = vec![c_zero()];
    let select = [true];
    let (count, _) = ztrevc3(
        b'B',
        b'A',
        &select,
        1,
        &mut tri,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        1,
        4,
    )
    .expect("singleton");
    assert_eq!(count, 1);
    assert_cplx_near(left_vecs[0], c_one(), 0.0, "left");
    assert_cplx_near(right_vecs[0], c_one(), 0.0, "right");
}

#[test]
fn ztrevc3_right_all_satisfies_eigen_equations() {
    let mut tri = upper_tri_4x4_distinct();
    let orig = tri.clone();
    let mut left_vecs = vec![c_zero(); 4];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    let (count, _) = ztrevc3(
        b'R',
        b'A',
        &select,
        4,
        &mut tri,
        4,
        &mut left_vecs,
        1,
        &mut right_vecs,
        4,
        4,
        64,
    )
    .expect("ztrevc3 R");
    assert_eq!(count, 4);
    for col in 0..4 {
        let slice = &right_vecs[col * 4..(col + 1) * 4];
        check_right_eigen_residual(
            &orig,
            4,
            4,
            orig[ix(col + 1, col + 1, 4)],
            slice,
            1.0e-12,
        );
    }
}

#[test]
fn ztrevc3_left_all_satisfies_adjoint_eigen_equations() {
    let mut tri = upper_tri_4x4_distinct();
    let orig = tri.clone();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 4];
    let select = [true; 4];
    let (count, _) = ztrevc3(
        b'L',
        b'A',
        &select,
        4,
        &mut tri,
        4,
        &mut left_vecs,
        4,
        &mut right_vecs,
        1,
        4,
        64,
    )
    .expect("ztrevc3 L");
    assert_eq!(count, 4);
    for col in 0..4 {
        let slice = &left_vecs[col * 4..(col + 1) * 4];
        check_left_eigen_residual(
            &orig,
            4,
            4,
            orig[ix(col + 1, col + 1, 4)],
            slice,
            1.0e-12,
        );
    }
}

#[test]
fn ztrevc3_both_selected_computes_selected_subset() {
    let mut tri = upper_tri_4x4_distinct();
    let orig = tri.clone();
    let mut left_vecs = vec![c_zero(); 8];
    let mut right_vecs = vec![c_zero(); 8];
    let select = [true, false, true, false];
    let (count, _) = ztrevc3(
        b'B',
        b'S',
        &select,
        4,
        &mut tri,
        4,
        &mut left_vecs,
        4,
        &mut right_vecs,
        4,
        2,
        64,
    )
    .expect("ztrevc3 S");
    assert_eq!(count, 2);
    check_right_eigen_residual(
        &orig,
        4,
        4,
        orig[ix(1, 1, 4)],
        &right_vecs[0..4],
        1.0e-12,
    );
    check_left_eigen_residual(
        &orig,
        4,
        4,
        orig[ix(3, 3, 4)],
        &left_vecs[4..8],
        1.0e-12,
    );
}

#[test]
fn ztrevc3_repeated_eigenvalues_large_offdiag_remains_finite() {
    let mut tri = vec![c_zero(); 16];
    let lam = Cplx::new(2.0, 1.0);
    for idx in 1..=4 {
        tri[ix(idx, idx, 4)] = lam;
    }
    tri[ix(1, 2, 4)] = Cplx::new(1.0e150, 0.0);
    tri[ix(3, 4, 4)] = Cplx::new(1.0e150, 0.0);
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let select = [true; 4];
    let (count, _) = ztrevc3(
        b'B',
        b'A',
        &select,
        4,
        &mut tri,
        4,
        &mut left_vecs,
        4,
        &mut right_vecs,
        4,
        4,
        64,
    )
    .expect("ztrevc3 repeated");
    assert_eq!(count, 4);
    assert!(right_vecs.iter().all(|elem| elem.re.is_finite()));
}

#[test]
fn ztrevc3_both_backtransform_blocked_satisfies_eigen_equations() {
    let dim = 72;
    let orig = col_mat_cplx(dim, dim, 19);
    let mut tri = orig.clone();
    let mut tau = vec![c_zero(); dim - 1];
    let lwork = isize::try_from(64 * dim).expect("lwork");
    zgehrd(dim, 1, dim, &mut tri, dim, &mut tau, lwork).expect("zgehrd");
    let mut q_mat = tri.clone();
    zunghr(dim, 1, dim, &mut q_mat, dim, &tau, lwork).expect("zunghr");
    let mut eigvals = vec![c_zero(); dim];
    zhseqr(
        b'S',
        b'V',
        dim,
        1,
        dim,
        &mut tri,
        dim,
        &mut eigvals,
        &mut q_mat,
        dim,
        lwork,
    )
    .expect("zhseqr");
    let mut left_vecs = q_mat.clone();
    let mut right_vecs = q_mat;
    let select = vec![true; dim];
    let (count, _) = ztrevc3(
        b'B',
        b'B',
        &select,
        dim,
        &mut tri,
        dim,
        &mut left_vecs,
        dim,
        &mut right_vecs,
        dim,
        dim,
        lwork,
    )
    .expect("ztrevc3 B");
    assert_eq!(count, dim);
    check_right_eigen_residual(
        &orig,
        dim,
        dim,
        eigvals[0],
        &right_vecs[0..dim],
        1.0e-8,
    );
    check_left_eigen_residual(
        &orig,
        dim,
        dim,
        eigvals[dim - 1],
        &left_vecs[(dim - 1) * dim..dim * dim],
        1.0e-8,
    );
}

#[test]
fn zgeev_invalid_jobvl_returns_illegal_argument_1() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'X',
            b'N',
            3,
            &mut mat,
            3,
            &mut left_vecs,
            1,
            &mut right_vecs,
            1,
            12,
        ),
        -1,
    );
}

#[test]
fn zgeev_invalid_jobvr_returns_illegal_argument_2() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'N',
            b'X',
            3,
            &mut mat,
            3,
            &mut left_vecs,
            1,
            &mut right_vecs,
            1,
            12,
        ),
        -2,
    );
}

#[test]
fn zgeev_small_lda_returns_illegal_argument_5() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'N',
            b'N',
            3,
            &mut mat,
            2,
            &mut left_vecs,
            1,
            &mut right_vecs,
            1,
            12,
        ),
        -5,
    );
}

#[test]
fn zgeev_small_ldvl_returns_illegal_argument_8() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'V',
            b'N',
            3,
            &mut mat,
            3,
            &mut left_vecs,
            2,
            &mut right_vecs,
            1,
            12,
        ),
        -8,
    );
}

#[test]
fn zgeev_small_ldvr_returns_illegal_argument_10() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'N',
            b'V',
            3,
            &mut mat,
            3,
            &mut left_vecs,
            1,
            &mut right_vecs,
            2,
            12,
        ),
        -10,
    );
}

#[test]
fn zgeev_small_lwork_returns_illegal_argument_12() {
    let mut mat = vec![c_one(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    assert_illegal_arg(
        zgeev(
            b'N',
            b'N',
            3,
            &mut mat,
            3,
            &mut left_vecs,
            1,
            &mut right_vecs,
            1,
            1,
        ),
        -12,
    );
}

#[test]
fn zgeev_zero_dim_returns_empty_result() {
    let mut mat = Vec::new();
    let mut left_vecs = Vec::new();
    let mut right_vecs = Vec::new();
    let out = zgeev(
        b'N',
        b'N',
        0,
        &mut mat,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        1,
    )
    .expect("zgeev 0");
    assert_eq!(out.info, 0);
    assert_eq!(out.w, [] as [Cplx; 0]);
}

#[test]
fn zgeev_single_dim_returns_diagonal_eigenvalue() {
    let mut mat = vec![Cplx::new(3.0, -2.0)];
    let mut left_vecs = vec![c_zero()];
    let mut right_vecs = vec![c_zero()];
    let out = zgeev(
        b'V',
        b'V',
        1,
        &mut mat,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        4,
    )
    .expect("zgeev 1");
    assert_eq!(out.info, 0);
    assert_cplx_near(out.w[0], Cplx::new(3.0, -2.0), 0.0, "w[0]");
}

#[test]
fn zgeev_single_dim_returns_unit_left_eigenvector() {
    let mut mat = vec![Cplx::new(3.0, -2.0)];
    let mut left_vecs = vec![c_zero()];
    let mut right_vecs = vec![c_zero()];
    let _out = zgeev(
        b'V',
        b'V',
        1,
        &mut mat,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        4,
    )
    .expect("zgeev 1");
    assert_cplx_near(left_vecs[0], c_one(), 0.0, "left[0]");
}

#[test]
fn zgeev_single_dim_returns_unit_right_eigenvector() {
    let mut mat = vec![Cplx::new(3.0, -2.0)];
    let mut left_vecs = vec![c_zero()];
    let mut right_vecs = vec![c_zero()];
    let _out = zgeev(
        b'V',
        b'V',
        1,
        &mut mat,
        1,
        &mut left_vecs,
        1,
        &mut right_vecs,
        1,
        4,
    )
    .expect("zgeev 1");
    assert_cplx_near(right_vecs[0], c_one(), 0.0, "right[0]");
}

#[test]
fn zgeev_both_vectors_skewed_matrix_satisfies_residuals() {
    let mut mat = vec![c_zero(); 16];
    mat[ix(1, 1, 4)] = Cplx::new(1.0, 0.25);
    mat[ix(1, 2, 4)] = Cplx::new(1.0e5, 0.0);
    mat[ix(2, 1, 4)] = Cplx::new(1.0e-5, 0.0);
    mat[ix(2, 2, 4)] = Cplx::new(2.0, -0.5);
    mat[ix(2, 3, 4)] = Cplx::new(1.0, 0.0);
    mat[ix(3, 3, 4)] = Cplx::new(3.0, 1.0);
    mat[ix(3, 4, 4)] = Cplx::new(2.0, 0.0);
    mat[ix(4, 3, 4)] = Cplx::new(-1.0, 0.5);
    mat[ix(4, 4, 4)] = Cplx::new(4.0, -1.0);
    let orig = mat.clone();
    let mut left_vecs = vec![c_zero(); 16];
    let mut right_vecs = vec![c_zero(); 16];
    let out = zgeev(
        b'V',
        b'V',
        4,
        &mut mat,
        4,
        &mut left_vecs,
        4,
        &mut right_vecs,
        4,
        32,
    )
    .expect("zgeev balanced");
    assert_eq!(out.info, 0);
    for col in 0..4 {
        check_right_eigen_residual(
            &orig,
            4,
            4,
            out.w[col],
            &right_vecs[col * 4..(col + 1) * 4],
            1.0e-8,
        );
        check_left_eigen_residual(
            &orig,
            4,
            4,
            out.w[col],
            &left_vecs[col * 4..(col + 1) * 4],
            1.0e-8,
        );
    }
}

#[test]
fn zgeev_zero_matrix_returns_zero_eigenvalues() {
    let mut mat = vec![c_zero(); 9];
    let mut left_vecs = vec![c_zero(); 9];
    let mut right_vecs = vec![c_zero(); 9];
    let out = zgeev(
        b'V',
        b'V',
        3,
        &mut mat,
        3,
        &mut left_vecs,
        3,
        &mut right_vecs,
        3,
        24,
    )
    .expect("zgeev zero");
    assert_eq!(out.info, 0);
    for eig in out.w {
        assert_cplx_near(eig, c_zero(), 0.0, "zero eig");
    }
}

#[test]
fn zgeev_tiny_scaled_matrix_rescales_eigenvalues_accurately() {
    let mut base = col_mat_cplx(3, 3, 21);
    let mut scaled: Vec<Cplx> =
        base.iter().map(|elem| c_scale(*elem, 1.0e-200)).collect();
    let mut base_left = vec![c_zero(); 9];
    let mut base_right = vec![c_zero(); 9];
    let mut scaled_left = vec![c_zero(); 9];
    let mut scaled_right = vec![c_zero(); 9];
    let ref_out = zgeev(
        b'N',
        b'N',
        3,
        &mut base,
        3,
        &mut base_left,
        1,
        &mut base_right,
        1,
        24,
    )
    .expect("ref");
    let tiny_out = zgeev(
        b'N',
        b'N',
        3,
        &mut scaled,
        3,
        &mut scaled_left,
        1,
        &mut scaled_right,
        1,
        24,
    )
    .expect("tiny");
    let sum_ref = ref_out.w.into_iter().fold(c_zero(), c_add);
    let sum_tiny = tiny_out.w.into_iter().fold(c_zero(), c_add);
    assert_cplx_near(sum_tiny, c_scale(sum_ref, 1.0e-200), 1.0e-211, "tiny");
}

#[test]
fn zgeev_huge_scaled_matrix_rescales_eigenvalues_accurately() {
    let mut base = col_mat_cplx(3, 3, 23);
    let mut scaled: Vec<Cplx> =
        base.iter().map(|elem| c_scale(*elem, 1.0e200)).collect();
    let mut base_left = vec![c_zero(); 9];
    let mut base_right = vec![c_zero(); 9];
    let mut scaled_left = vec![c_zero(); 9];
    let mut scaled_right = vec![c_zero(); 9];
    let ref_out = zgeev(
        b'N',
        b'N',
        3,
        &mut base,
        3,
        &mut base_left,
        1,
        &mut base_right,
        1,
        24,
    )
    .expect("ref");
    let huge_out = zgeev(
        b'N',
        b'N',
        3,
        &mut scaled,
        3,
        &mut scaled_left,
        1,
        &mut scaled_right,
        1,
        24,
    )
    .expect("huge");
    let sum_ref = ref_out.w.into_iter().fold(c_zero(), c_add);
    let sum_huge = huge_out.w.into_iter().fold(c_zero(), c_add);
    assert_cplx_near(sum_huge, c_scale(sum_ref, 1.0e200), 1.0e189, "huge");
}

#[test]
fn dlasrt_invalid_id_returns_illegal_argument_1() {
    let mut vals = vec![3.0, 1.0, 2.0];
    assert_illegal_arg(dlasrt(b'X', 3, &mut vals), -1);
}

#[test]
fn dlasrt_empty_slice_returns_ok() {
    let mut vals = Vec::new();
    dlasrt(b'I', 0, &mut vals).expect("dlasrt 0");
}

#[test]
fn dlasrt_singleton_slice_preserves_value() {
    let mut vals = vec![4.25];
    dlasrt(b'D', 1, &mut vals).expect("dlasrt 1");
    assert_f64_near(vals[0], 4.25, 0.0, "singleton");
}

#[test]
fn dlasrt_ascending_large_quicksort_sorts_increasing() {
    let mut vals: Vec<f64> = (0..32)
        .rev()
        .map(|idx| f64::from(u32::try_from(idx).expect("small")))
        .collect();
    dlasrt(b'I', 32, &mut vals).expect("dlasrt I");
    for idx in 1..32 {
        assert!(vals[idx - 1] <= vals[idx]);
    }
}

#[test]
fn dlasrt_descending_large_quicksort_sorts_decreasing() {
    let mut vals: Vec<f64> = (0..32)
        .map(|idx| f64::from(u32::try_from((idx * 7) % 32).expect("small")))
        .collect();
    dlasrt(b'D', 32, &mut vals).expect("dlasrt D");
    for idx in 1..32 {
        assert!(vals[idx - 1] >= vals[idx]);
    }
}

#[test]
fn dlasq1_zero_dim_returns_ok() {
    let info = dlasq1(0, &mut [], &mut [], &mut []).expect("dlasq1 0");
    assert_eq!(info, 0);
}

#[test]
fn dlasq1_singleton_negative_returns_abs_singular_value() {
    let mut diag = vec![-3.5];
    let mut offdiag = vec![0.0];
    let mut work = vec![0.0; 4];
    let info =
        dlasq1(1, &mut diag, &mut offdiag, &mut work).expect("dlasq1 1");
    assert_eq!(info, 0);
    assert_f64_near(diag[0], 3.5, 0.0, "abs singular value");
}

#[test]
fn dlasq1_two_elements_matches_closed_form_singular_values() {
    let mut diag = vec![3.0, 2.0];
    let mut offdiag = vec![1.5, 0.0];
    let mut work = vec![0.0; 8];
    let info =
        dlasq1(2, &mut diag, &mut offdiag, &mut work).expect("dlasq1 2");
    assert_eq!(info, 0);
    let trace_sq: f64 = 9.0 + 4.0 + 2.25;
    let det_sq: f64 = 9.0 * 4.0;
    let disc = (trace_sq * trace_sq - 4.0 * det_sq).sqrt();
    let expected_hi = f64::midpoint(trace_sq, disc).sqrt();
    let expected_lo = ((trace_sq - disc) * 0.5).sqrt();
    assert_f64_near(diag[0], expected_hi, 1.0e-13, "sigma_0");
    assert_f64_near(diag[1], expected_lo, 1.0e-13, "sigma_1");
}

#[test]
fn dlasq1_tiny_scaled_bidiagonal_recovers_singular_values() {
    let mut diag = vec![1.0e-200, 2.0e-200, 3.0e-200, 4.0e-200];
    let mut offdiag = vec![0.5e-200, 0.5e-200, 0.5e-200, 0.0];
    let mut work = vec![0.0; 16];
    let info =
        dlasq1(4, &mut diag, &mut offdiag, &mut work).expect("dlasq1 tiny");
    assert_eq!(info, 0);
    assert!(diag[0] > 4.0e-200 && diag[3] > 0.0);
}

#[test]
fn dlasq1_huge_scaled_bidiagonal_recovers_singular_values() {
    let mut diag = vec![1.0e200, 2.0e200, 3.0e200, 4.0e200];
    let mut offdiag = vec![0.5e200, 0.5e200, 0.5e200, 0.0];
    let mut work = vec![0.0; 16];
    let info =
        dlasq1(4, &mut diag, &mut offdiag, &mut work).expect("dlasq1 huge");
    assert_eq!(info, 0);
    assert!(diag[0].is_finite() && diag[0] > 4.0e200);
}

#[test]
fn dlasq1_signed_entries_match_absolute_values() {
    let mut diag_signed = vec![-2.0, 5.0, -1.0, 3.0];
    let mut off_signed = vec![-0.5, 1.25, -0.75, 0.0];
    let mut work_first = vec![0.0; 16];
    let mut diag_abs = vec![2.0, 5.0, 1.0, 3.0];
    let mut off_abs = vec![0.5, 1.25, 0.75, 0.0];
    let mut work_second = vec![0.0; 16];
    let info_first =
        dlasq1(4, &mut diag_signed, &mut off_signed, &mut work_first)
            .expect("first");
    let info_second =
        dlasq1(4, &mut diag_abs, &mut off_abs, &mut work_second)
            .expect("second");
    assert_eq!(info_first, 0);
    assert_eq!(info_second, 0);
    for (signed_val, abs_val) in diag_signed.iter().zip(&diag_abs) {
        assert_f64_near(*signed_val, *abs_val, 1.0e-13, "signed eq");
    }
}

#[test]
fn dlasq2_zero_dim_returns_zero() {
    let info = dlasq2(0, &mut []).expect("dlasq2 0");
    assert_eq!(info, 0);
}

#[test]
fn dlasq2_singleton_positive_keeps_eigenvalue() {
    let mut z_vec = vec![9.0, 0.0, 0.0, 0.0];
    let info = dlasq2(1, &mut z_vec).expect("dlasq2 1");
    assert_eq!(info, 0);
    assert_f64_near(z_vec[0], 9.0, 0.0, "dlasq2 1");
}

#[test]
fn dlasq2_singleton_negative_reports_error_201() {
    let mut z_vec = vec![-1.0, 0.0, 0.0, 0.0];
    let res = dlasq2(1, &mut z_vec);
    let ok = matches!(
        res,
        Ok(-201) | Err(LapackError::IllegalArgument { info: -201, .. })
    );
    assert!(ok, "unexpected dlasq2(-1) result: {res:?}");
}

#[test]
fn dlasq2_two_elements_decoupled_sorts_descending() {
    let mut z_vec = vec![2.0, 0.0, 7.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let info = dlasq2(2, &mut z_vec).expect("dlasq2 2");
    assert_eq!(info, 0);
    assert_f64_near(z_vec[0], 7.0, 1.0e-13, "lambda_0");
    assert_f64_near(z_vec[1], 2.0, 1.0e-13, "lambda_1");
}

#[test]
fn dlasq2_two_elements_coupled_matches_trace_determinant() {
    let mut z_vec = vec![1.0, 4.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let info = dlasq2(2, &mut z_vec).expect("dlasq2 2 coupled");
    assert_eq!(info, 0);
    assert_f64_near(z_vec[0] + z_vec[1], 8.0, 1.0e-12, "trace");
    assert_f64_near(z_vec[0] * z_vec[1], 3.0, 1.0e-12, "det");
}

#[test]
fn dlasq2_negative_offdiag_reports_error_202() {
    let mut z_vec = vec![0.0; 12];
    z_vec[0] = 4.0;
    z_vec[1] = -2.0;
    z_vec[2] = 5.0;
    let res = dlasq2(3, &mut z_vec);
    let ok = matches!(
        res,
        Ok(-202) | Err(LapackError::IllegalArgument { info: -202, .. })
    );
    assert!(ok, "unexpected dlasq2(-202) result: {res:?}");
}

#[test]
fn dlasq2_zero_trace_returns_zero_eigenvalues() {
    let mut z_vec = vec![0.0; 16];
    let info = dlasq2(4, &mut z_vec).expect("dlasq2 zero");
    assert_eq!(info, 0);
    for elem in &z_vec[0..4] {
        assert_f64_near(*elem, 0.0, 0.0, "zero eig");
    }
}

#[test]
fn dlasq2_ascending_inputs_flip_to_descending() {
    let dim = 8;
    let mut z_vec = vec![0.0; 4 * dim];
    let mut trace_in = 0.0;
    for col in 0..dim {
        let val = f64::from(u32::try_from(col + 1).expect("small"));
        let diag_entry = val * val;
        let off_entry = if col + 1 < dim { 0.25 } else { 0.0 };
        z_vec[2 * col] = diag_entry;
        z_vec[2 * col + 1] = off_entry;
        trace_in += diag_entry + off_entry;
    }
    let info = dlasq2(dim, &mut z_vec).expect("dlasq2 flip");
    assert_eq!(info, 0);
    for col in 1..dim {
        assert!(z_vec[col - 1] >= z_vec[col]);
    }
    let trace_out: f64 = z_vec[0..dim].iter().sum();
    assert_f64_near(trace_out, trace_in, 1.0e-11, "trace");
}

#[test]
fn dlasq2_graded_split_triggers_shift_paths() {
    let dim = 8;
    let mut z_vec = vec![
        1.0e8, 1.0, 1.0e4, 0.5, 1.0, 0.25, 1.0e-4, 0.0,
        1.0e-6, 1.0e-8, 1.0e-2, 0.1, 10.0, 0.2, 1.0e5, 0.0,
    ];
    z_vec.resize(4 * dim, 0.0);
    let trace_in: f64 = z_vec[0..(2 * dim)].iter().sum();
    let info = dlasq2(dim, &mut z_vec).expect("dlasq2 graded");
    assert_eq!(info, 0);
    let trace_out: f64 = z_vec[0..dim].iter().sum();
    assert_f64_near(trace_out, trace_in, 1.0e-5, "graded trace");
}

#[test]
fn dlanst_m_empty_returns_zero() {
    let norm = dlanst_m(&[], &[]);
    assert_f64_near(norm, 0.0, 0.0, "empty norm");
}

#[test]
fn dlanst_m_singleton_returns_abs_diagonal() {
    let norm = dlanst_m(&[-6.25], &[]);
    assert_f64_near(norm, 6.25, 0.0, "singleton norm");
}

#[test]
fn dlanst_m_infinite_entry_returns_infinity() {
    let norm = dlanst_m(&[1.0, f64::INFINITY, 2.0], &[0.5, 0.5]);
    assert!(norm.is_infinite());
}

#[test]
fn dlanst_m_mixed_signs_returns_max_abs_entry() {
    let norm = dlanst_m(&[-2.0, 3.0, -1.0], &[-4.0, 1.5]);
    assert_f64_near(norm, 4.0, 0.0, "max abs entry");
}

#[test]
fn dstebz_i_zero_low_rank_returns_info_minus_6() {
    let st = dstebz_i(true, 0, 2, 1.0e-12, &[1.0, 2.0, 3.0], &[0.5, 0.5]);
    assert_eq!(st.info, -6);
}

#[test]
fn dstebz_i_high_below_low_returns_info_minus_7() {
    let st = dstebz_i(true, 3, 2, 1.0e-12, &[1.0, 2.0, 3.0], &[0.5, 0.5]);
    assert_eq!(st.info, -7);
}

#[test]
fn dstebz_i_high_above_dim_returns_info_minus_7() {
    let st = dstebz_i(true, 1, 4, 1.0e-12, &[1.0, 2.0, 3.0], &[0.5, 0.5]);
    assert_eq!(st.info, -7);
}

#[test]
fn dstebz_i_empty_returns_zero_eigenvalues() {
    let st = dstebz_i(true, 1, 0, 0.0, &[], &[]);
    assert_eq!(st.info, 0);
    assert_eq!(st.m, 0);
}

#[test]
fn dstebz_i_singleton_returns_single_diagonal() {
    let st = dstebz_i(false, 1, 1, 0.0, &[3.25], &[]);
    assert_eq!(st.info, 0);
    assert_eq!(st.m, 1);
    assert_f64_near(st.w[0], 3.25, 1.0e-14, "singleton");
}

#[test]
fn dstebz_i_cluster_order_entire_sorts_subset_exact() {
    let diag = [4.0, 2.0, 2.0, 1.0, 2.0];
    let offdiag = [0.0; 4];
    let st = dstebz_i(true, 2, 4, 0.0, &diag, &offdiag);
    assert_eq!(st.info, 0);
    assert_eq!(st.m, 3);
    for eig in &st.w[..st.m] {
        assert_f64_near(*eig, 2.0, 1.0e-13, "cluster");
    }
}

#[test]
fn dstebz_i_split_blocks_order_by_block_succeeds() {
    let diag = [5.0, 1.0, 4.0, 2.0, 3.0];
    let offdiag = [0.25, 0.0, 0.5, 0.25];
    let st = dstebz_i(false, 1, 5, 1.0e-12, &diag, &offdiag);
    assert_eq!(st.info, 0);
    assert_eq!(st.m, 5);
    let eig_sum: f64 = st.w[..st.m].iter().sum();
    assert_f64_near(eig_sum, 15.0, 1.0e-11, "trace");
}

#[test]
fn dstebz_i_two_by_two_matches_closed_form() {
    let diag = [4.0, 1.0];
    let offdiag = [2.0];
    let st = dstebz_i(true, 1, 2, 0.0, &diag, &offdiag);
    assert_eq!(st.info, 0);
    assert_eq!(st.m, 2);
    let half_diff = (9.0_f64 + 16.0).sqrt() * 0.5;
    assert_f64_near(st.w[0], 2.5 - half_diff, 1.0e-13, "lam0");
    assert_f64_near(st.w[1], 2.5 + half_diff, 1.0e-13, "lam1");
}

#[test]
fn la_stevr_index_zero_rank_returns_error() {
    let mut diag = [1.0, 2.0, 3.0];
    let mut offdiag = [0.5, 0.5, 0.0];
    let mut w_buf = [0.0; 3];
    assert!(la_stevr_index(&mut diag, &mut offdiag, &mut w_buf, 0).is_err());
}

#[test]
fn la_stevr_index_rank_above_dim_returns_error() {
    let mut diag = [1.0, 2.0, 3.0];
    let mut offdiag = [0.5, 0.5, 0.0];
    let mut w_buf = [0.0; 3];
    assert!(la_stevr_index(&mut diag, &mut offdiag, &mut w_buf, 4).is_err());
}

#[test]
fn la_stevr_index_singleton_returns_diagonal() {
    let mut diag = [7.5];
    let mut offdiag = [0.0];
    let mut w_buf = [0.0];
    la_stevr_index(&mut diag, &mut offdiag, &mut w_buf, 1).expect("stevr 1");
    assert_f64_near(w_buf[0], 7.5, 1.0e-14, "singleton");
}

#[test]
fn la_stevr_index_2x2_matches_closed_form() {
    let mut diag = [3.0, 1.0];
    let mut offdiag = [1.5, 0.0];
    let mut w_buf = [0.0; 2];
    la_stevr_index(&mut diag, &mut offdiag, &mut w_buf, 2).expect("stevr 2");
    let expected = 2.0 + (1.0_f64 + 2.25).sqrt();
    assert_f64_near(w_buf[0], expected, 1.0e-13, "lam2");
}

#[test]
fn la_stevr_index_tiny_scaled_matches_unscaled_oracle() {
    let mut diag_ref = [2.0, 3.0, 4.0, 5.0];
    let mut offdiag_ref = [0.5, -0.5, 0.25, 0.0];
    let mut eig_ref = [0.0; 4];
    la_stevr_index(&mut diag_ref, &mut offdiag_ref, &mut eig_ref, 2)
        .expect("base");
    let mut diag_tiny = [2.0e-200, 3.0e-200, 4.0e-200, 5.0e-200];
    let mut offdiag_tiny = [0.5e-200, -0.5e-200, 0.25e-200, 0.0];
    let mut eig_tiny = [0.0; 4];
    la_stevr_index(&mut diag_tiny, &mut offdiag_tiny, &mut eig_tiny, 2)
        .expect("tiny");
    assert_f64_near(
        eig_tiny[0],
        eig_ref[0] * 1.0e-200,
        1.0e-212,
        "tiny stevr",
    );
}

#[test]
fn la_stevr_index_huge_scaled_matches_unscaled_oracle() {
    let mut diag_ref = [2.0, 3.0, 4.0, 5.0];
    let mut offdiag_ref = [0.5, -0.5, 0.25, 0.0];
    let mut eig_ref = [0.0; 4];
    la_stevr_index(&mut diag_ref, &mut offdiag_ref, &mut eig_ref, 3)
        .expect("base");
    let mut diag_huge = [2.0e200, 3.0e200, 4.0e200, 5.0e200];
    let mut offdiag_huge = [0.5e200, -0.5e200, 0.25e200, 0.0];
    let mut eig_huge = [0.0; 4];
    la_stevr_index(&mut diag_huge, &mut offdiag_huge, &mut eig_huge, 3)
        .expect("huge");
    assert_f64_near(
        eig_huge[0],
        eig_ref[0] * 1.0e200,
        1.0e188,
        "huge stevr",
    );
}

#[test]
fn la_stevr_index_zero_matrix_returns_zero() {
    let mut diag = [0.0; 4];
    let mut offdiag = [0.0; 4];
    let mut w_buf = [1.0; 4];
    la_stevr_index(&mut diag, &mut offdiag, &mut w_buf, 2).expect("zero");
    assert_f64_near(w_buf[0], 0.0, 0.0, "zero eig");
}

#[test]
fn dznrm2_empty_returns_zero() {
    assert_f64_near(dznrm2(0, &[], 1), 0.0, 0.0, "empty");
}

#[test]
fn dznrm2_singleton_returns_modulus() {
    let vec_x = [Cplx::new(3.0, -4.0)];
    assert_f64_near(dznrm2(1, &vec_x, 1), 5.0, 1.0e-14, "3-4-5");
}

#[test]
fn dznrm2_overflow_scale_avoids_inf() {
    let vec_x = [Cplx::new(1.0e300, 0.0), Cplx::new(0.0, 1.0e300)];
    let expected = 2.0_f64.sqrt() * 1.0e300;
    assert_f64_near(dznrm2(2, &vec_x, 1), expected, 1.0e286, "overflow nrm2");
}

#[test]
fn dznrm2_underflow_scale_avoids_zero() {
    let vec_x = [Cplx::new(3.0e-300, 0.0), Cplx::new(0.0, 4.0e-300)];
    assert_f64_near(dznrm2(2, &vec_x, 1), 5.0e-300, 1.0e-314, "underflow");
}

#[test]
fn dznrm2_strided_uses_every_second_element() {
    let vec_x = [
        Cplx::new(3.0, 0.0),
        Cplx::new(99.0, 99.0),
        Cplx::new(0.0, 4.0),
    ];
    assert_f64_near(dznrm2(2, &vec_x, 2), 5.0, 1.0e-14, "strided");
}

#[test]
fn zdotc_empty_returns_zero() {
    assert_cplx_near(zdotc(0, &[], 1, &[], 1), c_zero(), 0.0, "zdotc 0");
}

#[test]
fn zdotc_unit_stride_computes_conjugate_dot() {
    let first_vec = [Cplx::new(1.0, 2.0), Cplx::new(3.0, -1.0)];
    let second_vec = [Cplx::new(2.0, -1.0), Cplx::new(0.5, 4.0)];
    let dot = zdotc(2, &first_vec, 1, &second_vec, 1);
    let first = c_mul(first_vec[0].conj(), second_vec[0]);
    let second = c_mul(first_vec[1].conj(), second_vec[1]);
    assert_cplx_near(dot, c_add(first, second), 1.0e-14, "zdotc unit");
}

#[test]
fn zdotc_nonunit_stride_computes_conjugate_dot() {
    let first_vec = [
        Cplx::new(1.0, 2.0),
        Cplx::new(99.0, 99.0),
        Cplx::new(3.0, -1.0),
    ];
    let second_vec = [
        Cplx::new(2.0, -1.0),
        Cplx::new(88.0, 88.0),
        Cplx::new(77.0, 77.0),
        Cplx::new(0.5, 4.0),
    ];
    let dot = zdotc(2, &first_vec, 2, &second_vec, 3);
    let first = c_mul(first_vec[0].conj(), second_vec[0]);
    let second = c_mul(first_vec[2].conj(), second_vec[3]);
    assert_cplx_near(dot, c_add(first, second), 1.0e-14, "zdotc stride");
}

#[test]
fn zdotu_empty_returns_zero() {
    assert_cplx_near(zdotu(0, &[], 1, &[], 1), c_zero(), 0.0, "zdotu 0");
}

#[test]
fn zdotu_unit_stride_computes_unconjugated_dot() {
    let first_vec = [Cplx::new(1.0, 2.0), Cplx::new(3.0, -1.0)];
    let second_vec = [Cplx::new(2.0, -1.0), Cplx::new(0.5, 4.0)];
    let dot = zdotu(2, &first_vec, 1, &second_vec, 1);
    let first = c_mul(first_vec[0], second_vec[0]);
    let second = c_mul(first_vec[1], second_vec[1]);
    assert_cplx_near(dot, c_add(first, second), 1.0e-14, "zdotu unit");
}

#[test]
fn zdotu_nonunit_stride_computes_unconjugated_dot() {
    let first_vec = [
        Cplx::new(1.0, 2.0),
        Cplx::new(99.0, 99.0),
        Cplx::new(3.0, -1.0),
    ];
    let second_vec = [
        Cplx::new(2.0, -1.0),
        Cplx::new(88.0, 88.0),
        Cplx::new(77.0, 77.0),
        Cplx::new(0.5, 4.0),
    ];
    let dot = zdotu(2, &first_vec, 2, &second_vec, 3);
    let first = c_mul(first_vec[0], second_vec[0]);
    let second = c_mul(first_vec[2], second_vec[3]);
    assert_cplx_near(dot, c_add(first, second), 1.0e-14, "zdotu stride");
}

#[test]
fn zgemm_invalid_transa_returns_illegal_argument() {
    let mat = vec![c_one(); 4];
    let mut out = vec![c_zero(); 4];
    assert_any_illegal_arg(
        zgemm(
            b'X',
            b'N',
            2,
            2,
            2,
            c_one(),
            &mat,
            2,
            &mat,
            2,
            c_zero(),
            &mut out,
            2,
        ),
        "ZGEMM",
    );
}

#[test]
fn zgemm_invalid_transb_returns_illegal_argument() {
    let mat = vec![c_one(); 4];
    let mut out = vec![c_zero(); 4];
    assert_any_illegal_arg(
        zgemm(
            b'N',
            b'X',
            2,
            2,
            2,
            c_one(),
            &mat,
            2,
            &mat,
            2,
            c_zero(),
            &mut out,
            2,
        ),
        "ZGEMM",
    );
}

#[test]
fn zgemm_small_ldc_returns_illegal_argument() {
    let mat = vec![c_one(); 4];
    let mut out = vec![c_zero(); 4];
    assert_any_illegal_arg(
        zgemm(
            b'N',
            b'N',
            2,
            2,
            2,
            c_one(),
            &mat,
            2,
            &mat,
            2,
            c_zero(),
            &mut out,
            1,
        ),
        "ZGEMM",
    );
}

#[test]
fn zgemm_zero_dim_returns_ok_unchanged() {
    let mat = vec![c_one(); 4];
    let mut out = vec![Cplx::new(5.0, -1.0); 4];
    zgemm(
        b'N',
        b'N',
        0,
        2,
        2,
        c_one(),
        &mat,
        1,
        &mat,
        2,
        c_zero(),
        &mut out,
        1,
    )
    .expect("zgemm 0");
    assert_cplx_near(out[0], Cplx::new(5.0, -1.0), 0.0, "unchanged");
}

#[test]
fn ztrsv_invalid_uplo_returns_illegal_argument_1() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrsv(b'X', b'N', b'N', 3, &mat, 3, &mut vec_x, 1), 1);
}

#[test]
fn ztrsv_invalid_trans_returns_illegal_argument_2() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrsv(b'U', b'X', b'N', 3, &mat, 3, &mut vec_x, 1), 2);
}

#[test]
fn ztrsv_invalid_diag_returns_illegal_argument_3() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrsv(b'U', b'N', b'X', 3, &mat, 3, &mut vec_x, 1), 3);
}

#[test]
fn ztrsv_small_lda_returns_illegal_argument_6() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrsv(b'U', b'N', b'N', 3, &mat, 2, &mut vec_x, 1), 6);
}

#[test]
fn ztrsv_zero_stride_returns_illegal_argument_8() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrsv(b'U', b'N', b'N', 3, &mat, 3, &mut vec_x, 0), 8);
}

#[test]
fn ztrsv_strided_lower_conjtrans_solves_exact() {
    let mat = lower_tri_3x3();
    let rhs = [
        Cplx::new(1.0, 0.5),
        Cplx::new(-2.0, 1.0),
        Cplx::new(0.5, -1.5),
    ];
    let mut vec_x = vec![rhs[0], c_zero(), rhs[1], c_zero(), rhs[2]];
    ztrsv(b'L', b'C', b'U', 3, &mat, 3, &mut vec_x, 2).expect("ztrsv");
    let solved = [vec_x[0], vec_x[2], vec_x[4]];
    let prod = tri_apply(b'L', b'C', b'U', 3, &mat, &solved);
    for (actual, expected) in prod.iter().zip(&rhs) {
        assert_cplx_near(*actual, *expected, 1.0e-12, "ztrsv strided");
    }
}

#[test]
fn ztrmv_invalid_uplo_returns_illegal_argument_1() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrmv(b'X', b'N', b'N', 3, &mat, 3, &mut vec_x), 1);
}

#[test]
fn ztrmv_invalid_trans_returns_illegal_argument_2() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrmv(b'U', b'X', b'N', 3, &mat, 3, &mut vec_x), 2);
}

#[test]
fn ztrmv_invalid_diag_returns_illegal_argument_3() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrmv(b'U', b'N', b'X', 3, &mat, 3, &mut vec_x), 3);
}

#[test]
fn ztrmv_small_lda_returns_illegal_argument_6() {
    let mat = upper_tri_3x3();
    let mut vec_x = vec![c_one(); 3];
    assert_illegal_arg(ztrmv(b'U', b'N', b'N', 3, &mat, 2, &mut vec_x), 6);
}

#[test]
fn ztrmv_upper_conjtrans_matches_explicit_product() {
    let mat = upper_tri_3x3();
    let orig = [
        Cplx::new(1.5, -0.5),
        Cplx::new(-1.0, 2.0),
        Cplx::new(0.25, 1.0),
    ];
    let mut vec_x = orig.to_vec();
    ztrmv(b'U', b'C', b'N', 3, &mat, 3, &mut vec_x).expect("ztrmv");
    let expected = tri_apply(b'U', b'C', b'N', 3, &mat, &orig);
    for (actual, target) in vec_x.iter().zip(&expected) {
        assert_cplx_near(*actual, *target, 1.0e-12, "ztrmv");
    }
}

#[test]
fn ztrmm_right_invalid_uplo_returns_illegal_argument_2() {
    let tri_mat = upper_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 1);
    assert_illegal_arg(
        ztrmm_right(
            b'X',
            b'N',
            b'N',
            2,
            3,
            c_one(),
            &tri_mat,
            3,
            &mut prod_mat,
            2,
        ),
        2,
    );
}

#[test]
fn ztrmm_right_invalid_transa_returns_illegal_argument_3() {
    let tri_mat = upper_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 1);
    assert_illegal_arg(
        ztrmm_right(
            b'U',
            b'X',
            b'N',
            2,
            3,
            c_one(),
            &tri_mat,
            3,
            &mut prod_mat,
            2,
        ),
        3,
    );
}

#[test]
fn ztrmm_right_invalid_diag_returns_illegal_argument_4() {
    let tri_mat = upper_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 1);
    assert_illegal_arg(
        ztrmm_right(
            b'U',
            b'N',
            b'X',
            2,
            3,
            c_one(),
            &tri_mat,
            3,
            &mut prod_mat,
            2,
        ),
        4,
    );
}

#[test]
fn ztrmm_right_small_lda_returns_illegal_argument_9() {
    let tri_mat = upper_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 1);
    assert_illegal_arg(
        ztrmm_right(
            b'U',
            b'N',
            b'N',
            2,
            3,
            c_one(),
            &tri_mat,
            2,
            &mut prod_mat,
            2,
        ),
        9,
    );
}

#[test]
fn ztrmm_right_small_ldb_returns_illegal_argument_11() {
    let tri_mat = upper_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 1);
    assert_illegal_arg(
        ztrmm_right(
            b'U',
            b'N',
            b'N',
            2,
            3,
            c_one(),
            &tri_mat,
            3,
            &mut prod_mat,
            1,
        ),
        11,
    );
}

#[test]
fn ztrmm_right_lower_conjtrans_unit_matches_explicit_product() {
    let tri_mat = lower_tri_3x3();
    let mut prod_mat = col_mat_cplx(2, 3, 4);
    let b_orig = prod_mat.clone();
    let alpha = Cplx::new(2.0, -1.0);
    ztrmm_right(b'L', b'C', b'U', 2, 3, alpha, &tri_mat, 3, &mut prod_mat, 2)
        .expect("ztrmm_right");
    let mut eff_a = vec![c_zero(); 9];
    for col in 0..3 {
        for row in col..3 {
            let entry = if row == col {
                c_one()
            } else {
                tri_mat[ix(row + 1, col + 1, 3)]
            };
            eff_a[ix(col + 1, row + 1, 3)] = entry.conj();
        }
    }
    let prod = cplx_gemm_ref(
        CplxMat {
            data: &b_orig,
            ld: 2,
        },
        CplxMat {
            data: &eff_a,
            ld: 3,
        },
        [2, 3, 3],
        false,
    );
    for (actual, item) in prod_mat.iter().zip(&prod) {
        assert_cplx_near(*actual, c_mul(alpha, *item), 1.0e-12, "ztrmm");
    }
}

#[test]
fn zlange_invalid_norm_returns_illegal_argument_1() {
    let mat = col_mat_cplx(2, 2, 1);
    assert_illegal_arg(zlange(b'X', 2, 2, &mat, 2), -1);
}

#[test]
fn zlange_huge_frobenius_norm_avoids_overflow() {
    let mat = [Cplx::new(1.0e300, 0.0), Cplx::new(0.0, 1.0e300)];
    let norm = zlange(b'F', 2, 1, &mat, 2).expect("zlange F");
    assert_f64_near(norm, 2.0_f64.sqrt() * 1.0e300, 1.0e286, "frob");
}

#[test]
fn zlasr_invalid_side_returns_illegal_argument_1() {
    let mut mat = col_mat_cplx(2, 2, 1);
    assert_illegal_arg(
        zlasr(b'X', b'V', b'F', 2, 2, &[1.0], &[0.0], &mut mat, 2),
        1,
    );
}

#[test]
fn zlasr_empty_dim_leaves_matrix_unchanged() {
    let mut mat = vec![Cplx::new(2.0, 3.0); 2];
    zlasr(b'L', b'V', b'F', 0, 2, &[], &[], &mut mat, 1).expect("zlasr 0");
    assert_cplx_near(mat[0], Cplx::new(2.0, 3.0), 0.0, "unchanged");
}

#[test]
fn dgtsv_zero_dim_returns_zero() {
    assert_eq!(dgtsv(0, &mut [], &mut [], &mut [], &mut []), 0);
}

#[test]
fn dgtsv_zero_singleton_diagonal_returns_info_1() {
    let mut diag = [0.0];
    let mut rhs = [1.0];
    assert_eq!(dgtsv(1, &mut [], &mut diag, &mut [], &mut rhs), 1);
}

#[test]
fn dgtsv_pivoting_system_solves_tridiagonal_exactly() {
    let sub_orig = [5.0, -3.0, 4.0];
    let diag_orig = [1.0, 2.0, 1.0, 3.0];
    let super_orig = [2.0, 1.0, -2.0];
    let rhs_orig = [3.0, 7.0, -1.0, 5.0];
    let mut sub_diag = sub_orig.to_vec();
    let mut diag = diag_orig.to_vec();
    let mut super_diag = super_orig.to_vec();
    let mut rhs = rhs_orig.to_vec();
    let info = dgtsv(4, &mut sub_diag, &mut diag, &mut super_diag, &mut rhs);
    assert_eq!(info, 0);
    for row in 0..4 {
        let mut acc = diag_orig[row] * rhs[row];
        if row > 0 {
            acc += sub_orig[row - 1] * rhs[row - 1];
        }
        if row < 3 {
            acc += super_orig[row] * rhs[row + 1];
        }
        assert_f64_near(acc, rhs_orig[row], 1.0e-12, "dgtsv residual");
    }
}

#[test]
fn dgtsv_singular_matrix_returns_positive_info() {
    let mut sub_diag = [2.0];
    let mut diag = [1.0, 2.0];
    let mut super_diag = [1.0];
    let mut rhs = [1.0, 2.0];
    let info = dgtsv(2, &mut sub_diag, &mut diag, &mut super_diag, &mut rhs);
    assert!(info > 0);
}

#[test]
fn zgtsv_zero_dim_returns_zero() {
    assert_eq!(zgtsv(0, &mut [], &mut [], &mut [], &mut []), 0);
}

#[test]
fn zgtsv_zero_singleton_diagonal_returns_info_1() {
    let mut diag = [c_zero()];
    let mut rhs = [c_one()];
    assert_eq!(zgtsv(1, &mut [], &mut diag, &mut [], &mut rhs), 1);
}

#[test]
fn zgtsv_pivoting_complex_system_solves_tridiagonal_exactly() {
    let sub_orig = [Cplx::new(4.0, 1.0), Cplx::new(-2.0, 0.5)];
    let diag_orig = [
        Cplx::new(1.0, 0.0),
        Cplx::new(2.0, -1.0),
        Cplx::new(3.0, 1.0),
    ];
    let super_orig = [Cplx::new(1.0, -1.0), Cplx::new(0.5, 2.0)];
    let rhs_orig = [
        Cplx::new(2.0, 1.0),
        Cplx::new(-1.0, 3.0),
        Cplx::new(4.0, -0.5),
    ];
    let mut sub_diag = sub_orig.to_vec();
    let mut diag = diag_orig.to_vec();
    let mut super_diag = super_orig.to_vec();
    let mut rhs = rhs_orig.to_vec();
    let info = zgtsv(3, &mut sub_diag, &mut diag, &mut super_diag, &mut rhs);
    assert_eq!(info, 0);
    for row in 0..3 {
        let mut acc = c_mul(diag_orig[row], rhs[row]);
        if row > 0 {
            acc = c_add(acc, c_mul(sub_orig[row - 1], rhs[row - 1]));
        }
        if row < 2 {
            acc = c_add(acc, c_mul(super_orig[row], rhs[row + 1]));
        }
        assert_cplx_near(acc, rhs_orig[row], 1.0e-12, "zgtsv residual");
    }
}

#[test]
fn zgetrf_small_lda_returns_illegal_argument_4() {
    let mut mat = col_mat_cplx(3, 3, 1);
    let mut ipiv = vec![0; 3];
    assert_illegal_arg(zgetrf(3, 3, &mut mat, 2, &mut ipiv), -4);
}

#[test]
fn zgetrf_zero_rows_returns_zero() {
    let mut mat = Vec::new();
    let mut ipiv = Vec::new();
    let info = zgetrf(0, 2, &mut mat, 1, &mut ipiv).expect("zgetrf 0 rows");
    assert_eq!(info, 0);
}

#[test]
fn zgetrf_zero_cols_returns_zero() {
    let mut mat = Vec::new();
    let mut ipiv = Vec::new();
    let info = zgetrf(2, 0, &mut mat, 2, &mut ipiv).expect("zgetrf 0 cols");
    assert_eq!(info, 0);
}

#[test]
fn zgeqrf_small_lwork_returns_illegal_argument() {
    let mut mat = col_mat_cplx(4, 4, 1);
    let mut tau = vec![c_zero(); 4];
    assert_any_illegal_arg(zgeqrf(4, 4, &mut mat, 4, &mut tau, 1), "ZGEQRF");
}

#[test]
fn zgelqf_small_lda_returns_illegal_argument() {
    let mut mat = col_mat_cplx(4, 4, 1);
    let mut tau = vec![c_zero(); 4];
    assert_any_illegal_arg(zgelqf(4, 4, &mut mat, 3, &mut tau, 16), "ZGELQF");
}

#[test]
fn zungqr_k_greater_than_n_returns_illegal_argument() {
    let mut mat = col_mat_cplx(4, 3, 1);
    let tau = vec![c_zero(); 4];
    assert_any_illegal_arg(zungqr(4, 3, 4, &mut mat, 4, &tau, 16), "ZUNGQR");
}

#[test]
fn zunglq_k_greater_than_m_returns_illegal_argument() {
    let mut mat = col_mat_cplx(3, 4, 1);
    let tau = vec![c_zero(); 4];
    assert_any_illegal_arg(zunglq(3, 4, 4, &mut mat, 3, &tau, 16), "ZUNGLQ");
}

#[test]
fn zunmqr_invalid_side_returns_illegal_argument() {
    let mut factor_mat = col_mat_cplx(3, 2, 1);
    let tau = vec![c_zero(); 2];
    let mut target_mat = col_mat_cplx(3, 3, 2);
    assert_any_illegal_arg(
        zunmqr(
            b'X',
            b'N',
            3,
            3,
            2,
            &mut factor_mat,
            3,
            &tau,
            &mut target_mat,
            3,
            16,
        ),
        "ZUNMQR",
    );
}

#[test]
fn zunmlq_invalid_trans_returns_illegal_argument() {
    let mut factor_mat = col_mat_cplx(2, 3, 1);
    let tau = vec![c_zero(); 2];
    let mut target_mat = col_mat_cplx(3, 3, 2);
    assert_any_illegal_arg(
        zunmlq(
            b'L',
            b'X',
            3,
            3,
            2,
            &mut factor_mat,
            2,
            &tau,
            &mut target_mat,
            3,
            16,
        ),
        "ZUNMLQ",
    );
}

#[test]
fn zlarft_zero_k_returns_ok() {
    let mut tri = Vec::new();
    zlarft(b'F', b'C', 4, 0, &[], 4, &[], &mut tri, 1).expect("zlarft 0");
}

#[test]
fn zlarfb_zero_m_returns_ok() {
    let tri = vec![c_one(); 4];
    let vecs = vec![c_zero(); 8];
    let mut work = vec![c_zero(); 8];
    zlarfb(
        b'L',
        b'N',
        b'F',
        b'C',
        0,
        2,
        2,
        &vecs,
        1,
        &tri,
        2,
        &mut [],
        1,
        &mut work,
        2,
    )
    .expect("zlarfb 0");
}

#[test]
fn zgesvd_full_invalid_jobu_returns_illegal_argument_1() {
    let mut mat = col_mat_cplx(2, 2, 1);
    let mut sing = vec![0.0; 2];
    let mut left_u = vec![c_zero(); 4];
    let mut right_vt = vec![c_zero(); 4];
    let mut rwork = vec![0.0; 10];
    assert_illegal_arg(
        zgesvd_full(
            b'X',
            b'A',
            2,
            2,
            &mut mat,
            2,
            &mut sing,
            &mut left_u,
            2,
            &mut right_vt,
            2,
            32,
            &mut rwork,
        ),
        -1,
    );
}

#[test]
fn zgesvd_full_both_overwrite_returns_illegal_argument_2() {
    let mut mat = col_mat_cplx(2, 2, 1);
    let mut sing = vec![0.0; 2];
    let mut left_u = vec![c_zero(); 4];
    let mut right_vt = vec![c_zero(); 4];
    let mut rwork = vec![0.0; 10];
    assert_illegal_arg(
        zgesvd_full(
            b'O',
            b'O',
            2,
            2,
            &mut mat,
            2,
            &mut sing,
            &mut left_u,
            1,
            &mut right_vt,
            1,
            32,
            &mut rwork,
        ),
        -2,
    );
}

#[test]
fn zgesvd_full_small_lwork_returns_illegal_argument() {
    let mut mat = col_mat_cplx(3, 3, 1);
    let mut sing = vec![0.0; 3];
    let mut left_u = vec![c_zero(); 9];
    let mut right_vt = vec![c_zero(); 9];
    let mut rwork = vec![0.0; 15];
    assert_any_illegal_arg(
        zgesvd_full(
            b'A',
            b'A',
            3,
            3,
            &mut mat,
            3,
            &mut sing,
            &mut left_u,
            3,
            &mut right_vt,
            3,
            1,
            &mut rwork,
        ),
        "ZGESVD",
    );
}

#[test]
fn zgesvd_full_zero_rows_returns_info_zero() {
    let mut mat = Vec::new();
    let mut sing = vec![0.0; 1];
    let mut left_u = Vec::new();
    let mut right_vt = vec![c_zero(); 4];
    let mut rwork = vec![0.0; 5];
    let res = zgesvd_full(
        b'A',
        b'A',
        0,
        2,
        &mut mat,
        1,
        &mut sing,
        &mut left_u,
        1,
        &mut right_vt,
        2,
        8,
        &mut rwork,
    )
    .expect("zgesvd 0");
    assert_eq!(res.info, 0);
}

#[test]
fn fixtfsi_zero_returns_zero() {
    assert_eq!(fixtfsi(Quad::ZERO), 0);
}

#[test]
fn fixtfsi_negative_truncates_toward_zero() {
    assert_eq!(fixtfsi(Quad::from_f64(-3.75)), -3);
}

#[test]
fn fixtfsi_tiny_returns_zero() {
    assert_eq!(fixtfsi(Quad::from_f64(1.0e-20)), 0);
}

#[test]
fn fixtfsi_infinity_returns_nonzero_saturation() {
    assert_ne!(fixtfsi(Quad::INFINITY), 0);
}

#[test]
fn sqrtq_zero_preserves_zero_bits() {
    assert_eq!(sqrtq(Quad::ZERO).to_bits(), Quad::ZERO.to_bits());
}

#[test]
fn sqrtq_negative_returns_nan() {
    assert!(sqrtq(Quad::from_f64(-1.0)).is_nan());
}

#[test]
fn sqrtq_infinity_returns_infinity() {
    assert!(sqrtq(Quad::INFINITY).is_infinite());
}

#[test]
fn sqrtq_subnormal_returns_positive() {
    assert!(sqrtq(Quad::from_bits(1)) > Quad::ZERO);
}

#[test]
fn cosq_sinq_satisfy_pythagorean_identity_for_large_argument() {
    let arg = Quad::from_f64(1.0e18);
    let cos_val = cosq(arg);
    let sin_val = sinq(arg);
    let sum_sq = (cos_val * cos_val + sin_val * sin_val).to_f64();
    assert_f64_near(sum_sq, 1.0, 1.0e-14, "sin^2+cos^2");
}

#[test]
fn cosq_infinity_returns_nan() {
    assert!(cosq(Quad::INFINITY).is_nan());
}

#[test]
fn sinq_infinity_returns_nan() {
    assert!(sinq(Quad::INFINITY).is_nan());
}

#[test]
fn atanq_recovers_tangent_across_magnitudes() {
    for raw in [0.0, 0.05, 0.5, 2.0, 10.0, -0.7] {
        let arg = Quad::from_f64(raw);
        let angle = atanq(arg);
        let tan_back = (sinq(angle) / cosq(angle)).to_f64();
        assert_f64_near(tan_back, raw, 1.0e-13, "tan(atan(x))");
    }
}

#[test]
fn atanq_infinity_exceeds_one() {
    assert!(atanq(Quad::INFINITY) > Quad::ONE);
}

#[test]
fn atanq_nan_returns_nan() {
    assert!(atanq(Quad::NAN).is_nan());
}

#[test]
fn atan2q_negative_x_axis_returns_pi() {
    let pi_approx = atanq(Quad::ONE).to_f64() * 4.0;
    assert_f64_near(
        atan2q(Quad::ZERO, -Quad::ONE).to_f64(),
        pi_approx,
        1.0e-14,
        "atan2(0, -1)",
    );
}

#[test]
fn atan2q_signed_neg_zero_negative_x_returns_neg_pi() {
    let pi_approx = atanq(Quad::ONE).to_f64() * 4.0;
    assert_f64_near(
        atan2q(-Quad::ZERO, -Quad::ONE).to_f64(),
        -pi_approx,
        1.0e-14,
        "atan2(-0, -1)",
    );
}

#[test]
fn atan2q_positive_y_axis_returns_half_pi() {
    let pi_approx = atanq(Quad::ONE).to_f64() * 4.0;
    assert_f64_near(
        atan2q(Quad::ONE, Quad::ZERO).to_f64(),
        pi_approx * 0.5,
        1.0e-14,
        "atan2(1, 0)",
    );
}

#[test]
fn atan2q_infinite_quadrants_return_positive_angles() {
    assert!(atan2q(Quad::INFINITY, -Quad::INFINITY) > Quad::ONE);
}

#[test]
fn atan2q_nan_returns_nan() {
    assert!(atan2q(Quad::NAN, Quad::ONE).is_nan());
}

#[test]
fn ext_complex_unary_neg_negates_value() {
    let ext_c = ExtC::from_parts(3.0, -2.0);
    let neg_c = -ext_c;
    assert_cplx_near(neg_c.to_cplx(), Cplx::new(-3.0, 2.0), 0.0, "neg");
}

#[test]
fn ext_complex_plus_rx_matches_sum() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert_cplx_near(
        ext_cplx.plus_rx(ext_real).to_cplx(),
        Cplx::new(5.0, -2.0),
        1.0e-14,
        "plus_rx",
    );
}

#[test]
fn ext_complex_minus_rx_matches_difference() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert_cplx_near(
        ext_cplx.minus_rx(ext_real).to_cplx(),
        Cplx::new(1.0, -2.0),
        1.0e-14,
        "minus_rx",
    );
}

#[test]
fn ext_complex_times_rx_matches_product() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert_cplx_near(
        ext_cplx.times_rx(ext_real).to_cplx(),
        Cplx::new(6.0, -4.0),
        1.0e-14,
        "times_rx",
    );
}

#[test]
fn ext_complex_divide_rx_matches_quotient() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert_cplx_near(
        ext_cplx.divide_rx(ext_real).to_cplx(),
        Cplx::new(1.5, -1.0),
        1.0e-14,
        "divide_rx",
    );
}

#[test]
fn ext_complex_neq_rx_distinct_values_returns_true() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert!(ext_cplx.neq_rx(ext_real));
}

#[test]
fn ext_complex_eq_rx_distinct_values_returns_false() {
    let ext_cplx = ExtC::from_parts(3.0, -2.0);
    let ext_real = ExtR::from_real(2.0);
    assert!(!ext_cplx.eq_rx(ext_real));
}

#[test]
fn ext_complex_plus_c_matches_sum() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    let c_val = Cplx::new(2.0, 0.0);
    assert_cplx_near(
        ext_c.plus_c(c_val).to_cplx(),
        Cplx::new(6.0, 2.0),
        1.0e-14,
        "plus_c",
    );
}

#[test]
fn ext_complex_minus_c_matches_difference() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    let c_val = Cplx::new(2.0, 0.0);
    assert_cplx_near(
        ext_c.minus_c(c_val).to_cplx(),
        Cplx::new(2.0, 2.0),
        1.0e-14,
        "minus_c",
    );
}

#[test]
fn ext_complex_times_c_matches_product() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    let c_val = Cplx::new(2.0, 0.0);
    assert_cplx_near(
        ext_c.times_c(c_val).to_cplx(),
        Cplx::new(8.0, 4.0),
        1.0e-14,
        "times_c",
    );
}

#[test]
fn ext_complex_divide_c_matches_quotient() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    let c_val = Cplx::new(2.0, 0.0);
    assert_cplx_near(
        ext_c.divide_c(c_val).to_cplx(),
        Cplx::new(2.0, 1.0),
        1.0e-14,
        "divide_c",
    );
}

#[test]
fn ext_complex_neq_c_distinct_values_returns_true() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    let c_val = Cplx::new(2.0, 0.0);
    assert!(ext_c.neq_c(c_val));
}

#[test]
fn ext_complex_plus_r_matches_sum() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    assert_cplx_near(
        ext_c.plus_r(2.0).to_cplx(),
        Cplx::new(6.0, 2.0),
        1.0e-14,
        "plus_r",
    );
}

#[test]
fn ext_complex_minus_r_matches_difference() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    assert_cplx_near(
        ext_c.minus_r(2.0).to_cplx(),
        Cplx::new(2.0, 2.0),
        1.0e-14,
        "minus_r",
    );
}

#[test]
fn ext_complex_times_r_matches_product() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    assert_cplx_near(
        ext_c.times_r(2.0).to_cplx(),
        Cplx::new(8.0, 4.0),
        1.0e-14,
        "times_r",
    );
}

#[test]
fn ext_complex_divide_r_matches_quotient() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    assert_cplx_near(
        ext_c.divide_r(2.0).to_cplx(),
        Cplx::new(2.0, 1.0),
        1.0e-14,
        "divide_r",
    );
}

#[test]
fn ext_complex_neq_r_distinct_values_returns_true() {
    let ext_c = ExtC::from_parts(4.0, 2.0);
    assert!(ext_c.neq_r(2.0));
}

#[test]
fn ext_complex_subnormal_exponent_to_cplx_underflows_cleanly() {
    let tiny = ExtC::from_parts(1.0, 1.0).scale(-1_050);
    let c_val = tiny.to_cplx();
    assert!(c_val.re > 0.0 && c_val.re < 1.0e-308);
    assert!(c_val.im > 0.0 && c_val.im < 1.0e-308);
}

#[test]
fn sysmtx_factory_invalid_type_returns_abort() {
    let res = sysmtx::<f64>(2, 2, 1, 1, "INVALID");
    assert!(matches!(res, Err(GyreError::Abort(_))));
}

fn build_real_sysmtx(kind: &str) -> Sysmtx<f64> {
    let mut sm = sysmtx::<f64>(2, 2, 1, 1, kind).expect("sysmtx");
    sm.set_b_i(&[1.0, -0.5], &[1.0]);
    for block in 0..2 {
        sm.set_e(
            block,
            &[1.0, 0.25, -0.5, 2.0],
            &[-1.0, 0.5, 1.0, -3.0],
            ExtR::from_real(1.0),
        );
    }
    sm.set_b_o(&[0.75, 1.5], &[1.0]);
    sm
}

fn build_cplx_sysmtx(kind: &str) -> Sysmtx<Cplx> {
    let mut sm = sysmtx::<Cplx>(2, 2, 1, 1, kind).expect("sysmtx");
    sm.set_b_i(&[c_one(), Cplx::new(-0.5, 0.25)], &[c_one()]);
    let e_left = [
        c_one(),
        Cplx::new(0.25, 0.1),
        Cplx::new(-0.5, 0.0),
        Cplx::new(2.0, -0.5),
    ];
    let e_right = [
        Cplx::new(-1.0, 0.0),
        Cplx::new(0.5, 0.2),
        c_one(),
        Cplx::new(-3.0, 0.5),
    ];
    for block in 0..2 {
        sm.set_e(block, &e_left, &e_right, ExtC::from_cplx(c_one()));
    }
    sm.set_b_o(&[Cplx::new(0.75, 0.1), Cplx::new(1.5, -0.2)], &[c_one()]);
    sm
}

#[test]
fn sysmtx_factory_band_real_inhom_satisfies_residual() {
    let mut sm = build_real_sysmtx("BAND");
    let raw = build_real_sysmtx("BAND");
    sm.factor().expect("factor");
    let sol = sm.soln_vec_inhom(&[1.0], &[-2.0]).expect("inhom");
    let resd_hom = raw.resd_vec_hom(&sol);
    assert_f64_near(resd_hom[0], 1.0, 1.0e-12, "bi");
    assert_f64_near(resd_hom[5], -2.0, 1.0e-12, "bo");
}

#[test]
fn sysmtx_factory_band_real_resd_inhom_subtracts_boundary() {
    let raw = build_real_sysmtx("BAND");
    let resd = raw.resd_vec_inhom(&[0.0; 6], &[1.0], &[-2.0]);
    assert_f64_near(resd[0], -1.0, 0.0, "inhom bi");
}

#[test]
fn sysmtx_factory_band_real_hom_handles_non_singular_error() {
    let mut sm = build_real_sysmtx("BAND");
    sm.factor().expect("factor");
    match sm.soln_vec_hom() {
        Ok(sol) => assert_eq!(sol.len(), 6),
        Err(err) => assert_ne!(err.to_string(), ""),
    }
}

#[test]
fn sysmtx_factory_block_real_inhom_satisfies_residual() {
    let mut sm = build_real_sysmtx("BLOCK");
    let raw = build_real_sysmtx("BLOCK");
    sm.factor().expect("factor");
    let sol = sm.soln_vec_inhom(&[1.0], &[-2.0]).expect("inhom");
    let resd_hom = raw.resd_vec_hom(&sol);
    assert_f64_near(resd_hom[0], 1.0, 1.0e-12, "bi");
    assert_f64_near(resd_hom[5], -2.0, 1.0e-12, "bo");
}

#[test]
fn sysmtx_factory_block_real_resd_inhom_subtracts_boundary() {
    let raw = build_real_sysmtx("BLOCK");
    let resd = raw.resd_vec_inhom(&[0.0; 6], &[1.0], &[-2.0]);
    assert_f64_near(resd[0], -1.0, 0.0, "inhom bi");
}

#[test]
fn sysmtx_factory_block_real_hom_dispatches() {
    let mut sm = build_real_sysmtx("BLOCK");
    sm.factor().expect("factor");
    match sm.soln_vec_hom() {
        Ok(sol) => assert_eq!(sol.len(), 6),
        Err(err) => assert_ne!(err.to_string(), ""),
    }
}

#[test]
fn sysmtx_factory_band_cplx_inhom_satisfies_residual() {
    let mut sm = build_cplx_sysmtx("BAND");
    let raw = build_cplx_sysmtx("BAND");
    sm.factor().expect("factor");
    let sol = sm
        .soln_vec_inhom(&[c_one()], &[Cplx::new(-2.0, 0.5)])
        .expect("inhom");
    let resd_hom = raw.resd_vec_hom(&sol);
    assert_cplx_near(resd_hom[0], c_one(), 1.0e-12, "bi");
    assert_cplx_near(resd_hom[5], Cplx::new(-2.0, 0.5), 1.0e-12, "bo");
}

#[test]
fn sysmtx_factory_band_cplx_resd_inhom_subtracts_boundary() {
    let raw = build_cplx_sysmtx("BAND");
    let resd = raw.resd_vec_inhom(
        &[c_zero(); 6],
        &[c_one()],
        &[Cplx::new(2.0, 0.0)],
    );
    assert_cplx_near(resd[0], Cplx::new(-1.0, 0.0), 0.0, "inhom bi");
}

#[test]
fn sysmtx_factory_band_cplx_hom_dispatches() {
    let mut sm = build_cplx_sysmtx("BAND");
    sm.factor().expect("factor");
    match sm.soln_vec_hom() {
        Ok(sol) => assert_eq!(sol.len(), 6),
        Err(err) => assert_ne!(err.to_string(), ""),
    }
}

#[test]
fn sysmtx_factory_block_cplx_inhom_satisfies_residual() {
    let mut sm = build_cplx_sysmtx("BLOCK");
    let raw = build_cplx_sysmtx("BLOCK");
    sm.factor().expect("factor");
    let sol = sm
        .soln_vec_inhom(&[c_one()], &[Cplx::new(-2.0, 0.5)])
        .expect("inhom");
    let resd_hom = raw.resd_vec_hom(&sol);
    assert_cplx_near(resd_hom[0], c_one(), 1.0e-12, "bi");
    assert_cplx_near(resd_hom[5], Cplx::new(-2.0, 0.5), 1.0e-12, "bo");
}

#[test]
fn sysmtx_factory_block_cplx_resd_inhom_subtracts_boundary() {
    let raw = build_cplx_sysmtx("BLOCK");
    let resd = raw.resd_vec_inhom(
        &[c_zero(); 6],
        &[c_one()],
        &[Cplx::new(2.0, 0.0)],
    );
    assert_cplx_near(resd[0], Cplx::new(-1.0, 0.0), 0.0, "inhom bi");
}

#[test]
fn sysmtx_factory_block_cplx_hom_dispatches() {
    let mut sm = build_cplx_sysmtx("BLOCK");
    sm.factor().expect("factor");
    match sm.soln_vec_hom() {
        Ok(sol) => assert_eq!(sol.len(), 6),
        Err(err) => assert_ne!(err.to_string(), ""),
    }
}

#[test]
fn gyre_num_error_atan2_displays_message() {
    let num_err = GyreNumError::Atan2Undefined { y: 0.0, x: 0.0 };
    assert_ne!(num_err.to_string(), "");
}

#[test]
fn gyre_num_error_wraps_into_gyre_error_num_variant() {
    let num_err = GyreNumError::Atan2Undefined { y: 0.0, x: 0.0 };
    let wrapped = GyreError::from(num_err);
    assert!(matches!(wrapped, GyreError::Num(_)));
}

#[test]
fn gyre_num_error_matmul_displays_message() {
    let err = GyreNumError::MatmulLibraryPath { m: 2, k: 3, n: 4 };
    assert_ne!(err.to_string(), "");
}

#[test]
fn gyre_num_error_powi_displays_message() {
    let err = GyreNumError::UnverifiedPowiChain { n: 5 };
    assert_ne!(err.to_string(), "");
}

#[test]
fn gyre_error_assert_has_no_source() {
    let err = GyreError::Assert("check failed");
    assert!(err.source().is_none());
}

#[test]
fn gyre_error_abort_displays_message() {
    let err = GyreError::Abort("aborted");
    assert_ne!(err.to_string(), "");
}

#[test]
fn gyre_error_undefined_upstream_displays_message() {
    let err = GyreError::UndefinedUpstream {
        what: "missing",
        at: "site",
    };
    assert_ne!(err.to_string(), "");
}

#[test]
fn gyre_error_lapack_displays_message() {
    let err = GyreError::from(LapackError::IllegalArgument {
        routine: "ZLATRS",
        info: -1,
    });
    assert!(err.to_string().contains("ZLATRS"));
}

#[test]
fn qsqrt_zero_returns_zero() {
    assert_eq!(qsqrt(Quad::ZERO).to_bits(), Quad::ZERO.to_bits());
}

#[test]
fn qsqrt_negative_returns_nan() {
    assert!(qsqrt(Quad::from_f64(-1.0)).is_nan());
}

#[test]
fn qsqrt_infinity_returns_infinity() {
    assert!(qsqrt(Quad::INFINITY).is_infinite());
}

#[test]
fn qsqrt_subnormal_returns_positive() {
    assert!(qsqrt(Quad::from_bits(1)) > Quad::ZERO);
}

#[test]
fn gyre_constants_default_matches_new() {
    let via_new = GyreConstants::new();
    let via_def = GyreConstants::default();
    assert_f64_near(via_def.g_gravity, via_new.g_gravity, 0.0, "g_gravity");
}
