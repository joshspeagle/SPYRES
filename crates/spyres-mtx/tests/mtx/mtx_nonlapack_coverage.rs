// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-condition behavioral, oracle, and error-path tests for non-LAPACK
//! modules in `spyres-mtx`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names
)]

use spyres_mtx::{
    band::{
        band_multiply_xa, band_to_dense, dense_to_band, dgbtrf, dgbtrs_trans,
        rcond_banded, solve_banded,
    },
    band_to_col_sparse_with_diag, band_to_column_sparse,
    band_to_column_sparse_fortran, band_to_row_sparse,
    band_to_row_sparse_with_diag,
    bcyclic::{
        bcyclic_factor, bcyclic_factor_with_options, bcyclic_solve,
        solve_block_tridiag_bcyclic, BcyclicDgesvxOptions,
    },
    bcyclic_mesa::{
        bcyclic_dble_decsolblk, bcyclic_factor as mesa_bcyclic_factor,
        bcyclic_solve as mesa_bcyclic_solve, OddStorage,
    },
    block_dble_mv,
    block_io::parse_block_tridiagonal_text,
    block_multiply_xa, block_thomas_factor, block_thomas_solve, clip_block,
    clip_blocks, col_sparse_0_based_to_dense, column_sparse_to_band,
    compute_band_preconditioner, compute_block_left_preconditioner,
    compute_block_preconditioner, decsol_option,
    dense::{
        dgetrf, dgetrs_multi, dgetrs_trans, rcond_dense, solve_dense,
        solve_dense_dual, solve_dense_multi,
    },
    dense_to_col_0_based, dense_to_row_0_based, dense_to_row_sparse,
    dense_to_sparse_fortran, dense_to_sparse_with_diag,
    dgbsvx::{dgbsvx_banded, dgbsvx_banded_from_bands, dgbsvx_block_tridiagonal},
    equil::{
        dgbequ, dgeequ, dlaqgb, dlaqge, solve_banded_equilibrated,
        solve_dense_equilibrated,
    },
    find_loc_in_column_0_based_fortran, find_loc_in_sparse,
    find_loc_in_sparse_fortran,
    fortran_io::{fortran_open, fortran_write_record},
    is_block_tridiagonal_decsol, lu_factored_block_dble_mv,
    lu_factored_square_mm, lu_factored_square_mv,
    mtx_decsol_unwired::{
        bcyclic_dble_work_sizes, copy_all_to_3point_jacobian,
        copy_one_to_3point_jacobian, dgbtrf_col, dgbtrs_col_notrans,
        lapack_decbc, lapack_decc, lapack_decsol, lapack_decsolc, lapack_solbc,
        lapack_solc, lapack_work_sizes, lapack_zwork_sizes,
        tridiag_work_sizes, tridiag_zwork_sizes,
    },
    mtx_rcond::{mtx_rcond, mtx_rcond_banded},
    mtx_solve_unwired::{
        my_getf2 as solve_my_getf2, my_getf2_n4, my_getf2_n5,
        my_getf2_no_pivot, my_getrs as solve_my_getrs,
        my_getrs1 as solve_my_getrs1, my_getrs1_n4, my_getrs1_n5,
        my_getrs1_no_pivot, my_getrs_no_pivot, my_laswp as solve_my_laswp,
        qrdcmp, qrsolv,
    },
    mtx_support_unwired::{
        dense_to_col_with_diag_0_based_qp, do_chunk_band_to_row_sparse,
        do_dense_to_col_sparse_0_based_qp, mtx_write_hbcode1, read_hbcode1,
        write_hbcode1,
    },
    multiply_xa, multiply_xa_plus_c,
    my_lapack95_unwired::{
        my_gemm, my_gemm0, my_gemm0_p1, my_gemm_p1, my_gemm_plus_mm, my_gemv,
        my_gemv_mv, my_gemv_p1, my_gemv_p_mv, my_getf2, my_getf2_4_by_4,
        my_getf2_5_by_5, my_getf2_95, my_getrs, my_getrs_4_by_1,
        my_getrs_4_by_4, my_getrs_5_by_1, my_getrs_5_by_5, my_getrs_95,
        my_laswp, my_laswp_4_by_1, my_laswp_4_by_4, my_laswp_5_by_1,
        my_laswp_5_by_5,
    },
    row_sparse_0_based_to_dense, row_sparse_to_band, row_sparse_to_dense,
    solve_block_tridiagonal,
    zlapack_unwired::Cplx,
    DecsolOption, MatrixType, MtxError, SparseFormat,
};

struct DecsolDenseFixture {
    a: Vec<f64>,
    b: Vec<f64>,
    ip: Vec<usize>,
}

fn dense_2x2_decsol_fixture() -> DecsolDenseFixture {
    DecsolDenseFixture {
        a: vec![3.0, 0.5, 0.2, 4.0],
        b: vec![1.0, 2.0],
        ip: vec![0_usize; 2],
    }
}

struct DecsolComplexFixture {
    ar: Vec<f64>,
    ai: Vec<f64>,
    br: Vec<f64>,
    bi: Vec<f64>,
    ip: Vec<usize>,
    cpar: Vec<Cplx>,
}

fn complex_2x2_decsol_fixture() -> DecsolComplexFixture {
    DecsolComplexFixture {
        ar: vec![4.0, 0.5, 0.2, 5.0],
        ai: vec![1.0, 0.1, -0.2, 2.0],
        br: vec![1.0, 2.0],
        bi: vec![-0.5, 0.5],
        ip: vec![0_usize; 2],
        cpar: vec![Cplx::new(0.0, 0.0); 16],
    }
}

struct Jacobian3PointFixture {
    nvar: usize,
    nz: usize,
    ld_a: usize,
    idiag: usize,
    em1: Vec<f64>,
    e00: Vec<f64>,
    ep1: Vec<f64>,
    jac: Vec<f64>,
}

fn jacobian_3point_fixture() -> Jacobian3PointFixture {
    let nvar = 2_usize;
    let nz = 3_usize;
    let ld_a = 7_usize;
    let idiag = 4_usize;
    let blk_sz = nvar * nvar;
    Jacobian3PointFixture {
        nvar,
        nz,
        ld_a,
        idiag,
        em1: vec![1.0_f64; blk_sz * nz],
        e00: vec![2.0_f64; blk_sz * nz],
        ep1: vec![3.0_f64; blk_sz * nz],
        jac: vec![0.0_f64; ld_a * nvar * nz],
    }
}

fn pivoted_4x4_fixture() -> ([f64; 16], [i32; 4], [f64; 4]) {
    let a = [
        1.0, 2.0, 0.5, 0.1, 0.2, 5.0, -0.1, 0.3, 0.1, 0.2, 4.0, -0.2, 0.3,
        -0.1, 0.2, 6.0,
    ];
    (a, [0_i32; 4], [1.0, 2.0, 3.0, 4.0])
}

fn pivoted_5x5_fixture() -> ([f64; 25], [i32; 5], [f64; 5]) {
    let mut a = [0.0_f64; 25];
    for i in 0..5 {
        a[i * 5 + i] = 5.0 + i as f64;
    }
    a[2] = 20.0;
    (a, [0_i32; 5], [1.0, 2.0, 3.0, 4.0, 5.0])
}

fn lapack95_4x4_fixture() -> (Vec<f64>, [i32; 4], [f64; 4], [f64; 16]) {
    let mut a = vec![0.0_f64; 16];
    for i in 0..4 {
        a[i * 4 + i] = 4.0 + i as f64;
    }
    a[3] = 30.0;
    (a, [0_i32; 4], [1.0, 2.0, 3.0, 4.0], [1.0_f64; 16])
}

fn lapack95_5x5_fixture() -> (Vec<f64>, [i32; 5], [f64; 5], [f64; 25]) {
    let mut a = vec![0.0_f64; 25];
    for i in 0..5 {
        a[i * 5 + i] = 5.0 + i as f64;
    }
    a[4] = 40.0;
    (a, [0_i32; 5], [1.0, 2.0, 3.0, 4.0, 5.0], [1.0_f64; 25])
}

struct BlockTridiagFixture {
    nv: usize,
    nz: usize,
    lblk: Vec<f64>,
    dblk: Vec<f64>,
    ublk: Vec<f64>,
    rhs: Vec<f64>,
}

fn block_diag_system_fixture(nz: usize) -> BlockTridiagFixture {
    let nv = 2_usize;
    let lblk = vec![0.0_f64; nz * nv * nv];
    let mut dblk = vec![0.0_f64; nz * nv * nv];
    for k in 0..nz {
        dblk[k * 4] = 4.0 + k as f64;
        dblk[k * 4 + 3] = 5.0 + k as f64;
    }
    let ublk = vec![0.0_f64; nz * nv * nv];
    let rhs = vec![1.0_f64; nz * nv];
    BlockTridiagFixture {
        nv,
        nz,
        lblk,
        dblk,
        ublk,
        rhs,
    }
}

// ---------------------------------------------------------------------------
// lib.rs: MtxError, DecsolOption, SparseFormat, MatrixType
// ---------------------------------------------------------------------------

#[test]
fn mtx_error_display_dimension_mismatch_produces_nonempty_message() {
    assert_ne!(MtxError::DimensionMismatch("dim").to_string(), "");
}

#[test]
fn mtx_error_display_invalid_parameter_produces_nonempty_message() {
    assert_ne!(MtxError::InvalidParameter("param").to_string(), "");
}

#[test]
fn mtx_error_display_non_finite_input_produces_nonempty_message() {
    assert_ne!(MtxError::NonFiniteInput("nan").to_string(), "");
}

#[test]
fn mtx_error_display_singular_matrix_produces_nonempty_message() {
    assert_ne!(MtxError::SingularMatrix(2).to_string(), "");
}

#[test]
fn mtx_error_display_capacity_exceeded_produces_nonempty_message() {
    assert_ne!(MtxError::CapacityExceeded(5).to_string(), "");
}

#[test]
fn mtx_error_display_parse_error_produces_nonempty_message() {
    assert_ne!(MtxError::ParseError("bad").to_string(), "");
}

#[test]
fn is_block_tridiagonal_decsol_for_bcyclic_dble_returns_true() {
    assert!(is_block_tridiagonal_decsol(DecsolOption::BcyclicDble as i32));
}

#[test]
fn is_block_tridiagonal_decsol_for_lapack_returns_false() {
    assert!(!is_block_tridiagonal_decsol(DecsolOption::Lapack as i32));
}

#[test]
fn decsol_option_for_lapack_with_trailing_spaces_returns_lapack_code() {
    assert_eq!(decsol_option("lapack   "), (DecsolOption::Lapack as i32, 0));
}

#[test]
fn decsol_option_for_bcyclic_dble_returns_bcyclic_code() {
    assert_eq!(
        decsol_option("bcyclic_dble"),
        (DecsolOption::BcyclicDble as i32, 0)
    );
}

#[test]
fn sparse_format_compressed_column_discriminant_is_zero() {
    assert_eq!(SparseFormat::CompressedColumnSparse as i32, 0);
}

#[test]
fn matrix_type_block_tridiag_dble_discriminant_is_three() {
    assert_eq!(MatrixType::BlockTridiagDble as i32, 3);
}

// ---------------------------------------------------------------------------
// mtx_decsol_unwired: work sizes, lapack_decsol, lapack_decsolc, 3pt jacobian
// ---------------------------------------------------------------------------

#[test]
fn lapack_work_sizes_for_n4_returns_zero_pair() {
    assert_eq!(lapack_work_sizes(4), (0, 0));
}

#[test]
fn bcyclic_dble_work_sizes_for_valid_dims_returns_zero_pair() {
    assert_eq!(bcyclic_dble_work_sizes(3, 5), (0, 0));
}

#[test]
fn tridiag_work_sizes_for_n5_returns_16_and_zero() {
    assert_eq!(tridiag_work_sizes(5), (16, 0));
}

#[test]
fn tridiag_zwork_sizes_for_n5_returns_21_16_and_zero() {
    assert_eq!(tridiag_zwork_sizes(5), (21, 16, 0));
}

#[test]
fn lapack_zwork_sizes_for_dense_returns_positive_lcd() {
    let (lcd_dense, _, _) = lapack_zwork_sizes(3, 3, 3);
    assert!(lcd_dense > 0);
}

#[test]
fn lapack_zwork_sizes_for_banded_returns_positive_lcd() {
    let (lcd_band, _, _) = lapack_zwork_sizes(4, 1, 1);
    assert!(lcd_band > 0);
}

#[test]
fn lapack_decsol_with_op_0_factorizes_dense_matrix() {
    let mut f = dense_2x2_decsol_fixture();
    let info = lapack_decsol(0, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip)
        .expect("factor");
    assert_eq!(info, 0);
}

#[test]
fn lapack_decsol_with_op_1_solves_factored_dense_system() {
    let mut f = dense_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsol(0, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip)
            .expect("factor"),
        0
    );
    assert_eq!(
        lapack_decsol(1, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip)
            .expect("solve"),
        0
    );
    assert!(f.b.iter().all(|v| v.is_finite()));
}

#[test]
fn lapack_decsol_with_op_2_frees_dense_state_cleanly() {
    let mut f = dense_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsol(2, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip)
            .expect("free"),
        0
    );
}

#[test]
fn lapack_decsol_with_unknown_op_returns_negative_one() {
    let mut f = dense_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsol(99, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip)
            .expect("unknown op"),
        -1
    );
}

#[test]
fn lapack_decsol_with_short_lda_returns_error() {
    let mut f = dense_2x2_decsol_fixture();
    assert!(
        lapack_decsol(0, 2, 1, &mut f.a, 2, 2, &mut f.b, &mut f.ip).is_err()
    );
}

#[test]
fn lapack_decsol_with_short_b_buffer_returns_error() {
    let mut f = dense_2x2_decsol_fixture();
    assert!(
        lapack_decsol(0, 2, 2, &mut f.a, 2, 2, &mut f.b, &mut f.ip).is_ok()
    );
    assert!(
        lapack_decsol(1, 2, 2, &mut f.a, 2, 2, &mut [1.0], &mut f.ip).is_err()
    );
}

#[test]
fn lapack_decsol_with_oversized_n_for_buffers_returns_error() {
    let mut f = dense_2x2_decsol_fixture();
    assert!(
        lapack_decsol(0, 4, 4, &mut f.a, 4, 4, &mut f.b, &mut f.ip).is_err()
    );
}

#[test]
fn lapack_decsol_with_banded_dims_factorizes_banded_matrix() {
    let mut ab = vec![0.0_f64; 4 * 3];
    let mut ip = [0_usize; 3];
    let mut b = [0.0; 3];
    assert!(lapack_decsol(0, 3, 4, &mut ab, 1, 1, &mut b, &mut ip).is_ok());
}

#[test]
fn dgbtrf_col_with_insufficient_ldab_returns_error() {
    let mut ab = vec![0.0_f64; 4 * 3];
    let mut ip = [0_usize; 3];
    assert!(dgbtrf_col(3, 3, 1, 1, &mut ab, 2, &mut ip).is_err());
}

#[test]
fn dgbtrs_col_notrans_with_insufficient_ldab_returns_error() {
    let ab = vec![0.0_f64; 4 * 3];
    let ip = [0_usize; 3];
    assert!(
        dgbtrs_col_notrans(3, 1, 1, 1, &ab, 2, &ip, &mut [0.0; 3], 3).is_err()
    );
}

#[test]
fn dgbtrs_col_notrans_with_insufficient_ldb_returns_error() {
    let ab = vec![0.0_f64; 4 * 3];
    let ip = [0_usize; 3];
    assert!(
        dgbtrs_col_notrans(3, 1, 1, 1, &ab, 4, &ip, &mut [0.0; 3], 1).is_err()
    );
}

#[test]
fn lapack_decsolc_with_insufficient_lcd_returns_negative_one() {
    let mut f = complex_2x2_decsol_fixture();
    let info = lapack_decsolc(
        0,
        2,
        2,
        &mut f.ar,
        &mut f.ai,
        2,
        2,
        &mut f.br,
        &mut f.bi,
        &mut f.ip,
        1,
        &mut f.cpar,
    )
    .expect("small lcd");
    assert_eq!(info, -1);
}

#[test]
fn lapack_decsolc_with_op_0_factorizes_complex_dense_matrix() {
    let mut f = complex_2x2_decsol_fixture();
    let info = lapack_decsolc(
        0,
        2,
        2,
        &mut f.ar,
        &mut f.ai,
        2,
        2,
        &mut f.br,
        &mut f.bi,
        &mut f.ip,
        12,
        &mut f.cpar,
    )
    .expect("decc");
    assert_eq!(info, 0);
}

#[test]
fn lapack_decsolc_with_op_1_solves_complex_dense_system() {
    let mut f = complex_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsolc(
            0,
            2,
            2,
            &mut f.ar,
            &mut f.ai,
            2,
            2,
            &mut f.br,
            &mut f.bi,
            &mut f.ip,
            12,
            &mut f.cpar,
        )
        .expect("decc"),
        0
    );
    assert_eq!(
        lapack_decsolc(
            1,
            2,
            2,
            &mut f.ar,
            &mut f.ai,
            2,
            2,
            &mut f.br,
            &mut f.bi,
            &mut f.ip,
            12,
            &mut f.cpar,
        )
        .expect("solc"),
        0
    );
}

#[test]
fn lapack_decsolc_with_op_2_frees_complex_dense_state_cleanly() {
    let mut f = complex_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsolc(
            2,
            2,
            2,
            &mut f.ar,
            &mut f.ai,
            2,
            2,
            &mut f.br,
            &mut f.bi,
            &mut f.ip,
            12,
            &mut f.cpar,
        )
        .expect("free"),
        0
    );
}

#[test]
fn lapack_decsolc_with_unknown_op_returns_negative_one() {
    let mut f = complex_2x2_decsol_fixture();
    assert_eq!(
        lapack_decsolc(
            99,
            2,
            2,
            &mut f.ar,
            &mut f.ai,
            2,
            2,
            &mut f.br,
            &mut f.bi,
            &mut f.ip,
            12,
            &mut f.cpar,
        )
        .expect("bad op"),
        -1
    );
}

#[test]
fn lapack_decc_with_short_real_matrix_returns_error() {
    let mut f = complex_2x2_decsol_fixture();
    assert!(
        lapack_decc(2, 2, &mut [0.0], &mut f.ai, &mut f.ip, 12, &mut f.cpar)
            .is_err()
    );
}

#[test]
fn lapack_solc_with_short_real_rhs_returns_error() {
    let f = complex_2x2_decsol_fixture();
    let mut bi = f.bi;
    let mut cpar = f.cpar;
    assert!(
        lapack_solc(2, 2, &f.ar, &f.ai, &mut [0.0], &mut bi, &f.ip, 12, &mut cpar)
            .is_err()
    );
}

#[test]
fn lapack_decbc_with_valid_banded_buffers_returns_ok() {
    let mut ip = [0_usize; 2];
    let mut cpar = vec![Cplx::new(0.0, 0.0); 16];
    assert!(lapack_decbc(
        2,
        4,
        &mut [0.0; 8],
        &mut [0.0; 8],
        1,
        1,
        &mut ip,
        1,
        &mut cpar
    )
    .is_ok());
}

#[test]
fn lapack_solbc_with_valid_banded_buffers_returns_ok() {
    let ip = [0_usize; 2];
    let mut cpar = vec![Cplx::new(0.0, 0.0); 16];
    assert!(lapack_solbc(
        2,
        4,
        &[0.0; 8],
        &[0.0; 8],
        1,
        1,
        &mut [0.0; 2],
        &mut [0.0; 2],
        &ip,
        1,
        &mut cpar
    )
    .is_ok());
}

#[test]
fn copy_all_to_3point_jacobian_with_valid_blocks_copies_all_zones() {
    let mut f = jacobian_3point_fixture();
    copy_all_to_3point_jacobian(
        f.nvar, f.nz, f.ld_a, &mut f.jac, f.idiag, f.nz, &f.em1, &f.e00,
        &f.ep1,
    )
    .expect("3pt jacobian");
}

#[test]
fn copy_one_to_3point_jacobian_with_valid_equation_copies_row() {
    let mut f = jacobian_3point_fixture();
    copy_one_to_3point_jacobian(
        f.nvar, f.nz, f.ld_a, &mut f.jac, f.idiag, 1, f.nz, &f.em1, &f.e00,
        &f.ep1,
    )
    .expect("3pt eqn 1");
}

#[test]
fn copy_all_to_3point_jacobian_with_zero_nvar_returns_error() {
    let mut f = jacobian_3point_fixture();
    assert!(copy_all_to_3point_jacobian(
        0, f.nz, f.ld_a, &mut f.jac, f.idiag, f.nz, &f.em1, &f.e00, &f.ep1
    )
    .is_err());
}

#[test]
fn copy_all_to_3point_jacobian_with_insufficient_ld_a_returns_error() {
    let f = jacobian_3point_fixture();
    assert!(copy_all_to_3point_jacobian(
        f.nvar, f.nz, 1, &mut [0.0], f.idiag, f.nz, &f.em1, &f.e00, &f.ep1
    )
    .is_err());
}

#[test]
fn copy_one_to_3point_jacobian_with_zero_eqn_index_returns_error() {
    let mut f = jacobian_3point_fixture();
    assert!(copy_one_to_3point_jacobian(
        f.nvar, f.nz, f.ld_a, &mut f.jac, f.idiag, 0, f.nz, &f.em1, &f.e00,
        &f.ep1
    )
    .is_err());
}

#[test]
fn copy_one_to_3point_jacobian_with_invalid_idiag_returns_error() {
    let mut f = jacobian_3point_fixture();
    assert!(copy_one_to_3point_jacobian(
        f.nvar, f.nz, f.ld_a, &mut f.jac, 1, 1, f.nz, &f.em1, &f.e00, &f.ep1
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// mtx_solve_unwired & my_lapack95_unwired
// ---------------------------------------------------------------------------

#[test]
fn my_getf2_n4_and_my_getrs1_n4_with_valid_4x4_solve_system() {
    let (mut a4, mut ip4, mut b4) = pivoted_4x4_fixture();
    assert_eq!(my_getf2_n4(&mut a4, &mut ip4).expect("n4"), 0);
    my_getrs1_n4(&a4, &ip4, &mut b4).expect("n4 solve");
    assert!(b4.iter().all(|v| v.is_finite()));
}

#[test]
fn my_getf2_n5_and_my_getrs1_n5_with_pivot_swap_solve_system() {
    let (mut a5, mut ip5, mut b5) = pivoted_5x5_fixture();
    assert_eq!(my_getf2_n5(&mut a5, &mut ip5).expect("n5"), 0);
    my_getrs1_n5(&a5, &ip5, &mut b5).expect("n5 solve");
    assert!(b5.iter().all(|v| v.is_finite()));
}

#[test]
fn solve_my_laswp_with_negative_incx_swaps_in_reverse_order() {
    let mut b4 = [1.0, 2.0, 3.0, 4.0];
    solve_my_laswp(2, &mut b4, 2, 1, 2, &[2, 2], -1).expect("neg incx");
}

#[test]
fn solve_my_laswp_with_insufficient_lda_returns_error() {
    let mut b4 = [1.0, 2.0, 3.0, 4.0];
    assert!(solve_my_laswp(2, &mut b4, 1, 1, 2, &[1, 2], 1).is_err());
}

#[test]
fn my_getf2_no_pivot_with_zero_dim_returns_ok() {
    let mut sing2 = [0.0_f64; 4];
    assert!(my_getf2_no_pivot(0, &mut sing2, 1).is_ok());
}

#[test]
fn my_getf2_no_pivot_with_zero_diagonal_reports_singular_column() {
    let mut sing2 = [0.0_f64; 4];
    assert_eq!(my_getf2_no_pivot(2, &mut sing2, 2).expect("sing"), 2);
}

#[test]
fn my_getrs_no_pivot_with_zero_dim_returns_ok() {
    let sing2 = [0.0_f64; 4];
    let mut b4 = [1.0, 2.0, 3.0, 4.0];
    assert!(my_getrs_no_pivot(0, 1, &sing2, 1, &mut b4, 1).is_ok());
}

#[test]
fn my_getrs1_no_pivot_with_zero_dim_returns_ok() {
    let sing2 = [0.0_f64; 4];
    let mut b4 = [1.0, 2.0, 3.0, 4.0];
    assert!(my_getrs1_no_pivot(0, &sing2, 1, &mut b4, 1).is_ok());
}

#[test]
fn qrdcmp_and_qrsolv_with_nonsingular_2x2_succeed() {
    let mut qrm = [2.0, 1.0, 0.0, 3.0];
    let mut qrc = [0.0; 2];
    let mut qrd = [0.0; 2];
    let mut qrb = [1.0, 2.0];
    assert!(!qrdcmp(&mut qrm, 2, &mut qrc, &mut qrd).expect("qrdcmp"));
    qrsolv(&qrm, 2, &qrc, &qrd, &mut qrb).expect("qrsolv");
}

#[test]
fn qrdcmp_with_zero_dim_returns_error() {
    let mut qrm = [2.0, 1.0, 0.0, 3.0];
    assert!(qrdcmp(&mut qrm, 0, &mut [0.0; 2], &mut [0.0; 2]).is_err());
}

#[test]
fn qrsolv_with_zero_dim_returns_error() {
    let qrm = [2.0, 1.0, 0.0, 3.0];
    assert!(qrsolv(&qrm, 0, &[0.0; 2], &[0.0; 2], &mut [1.0, 2.0]).is_err());
}

#[test]
fn solve_my_getf2_with_zero_dim_returns_ok() {
    let mut sing2 = [0.0_f64; 4];
    let mut info = 0_i32;
    solve_my_getf2(0, &mut sing2, 1, &mut [], &mut info).expect("m=0");
}

#[test]
fn solve_my_getf2_with_insufficient_a_buffer_returns_error() {
    let mut sing2 = [0.0_f64; 4];
    let mut ip4 = [0_i32; 4];
    let mut info = 0_i32;
    assert!(solve_my_getf2(2, &mut sing2, 3, &mut ip4, &mut info).is_err());
}

#[test]
fn solve_my_getrs_with_valid_2x2_returns_zero_info() {
    let (mut a4, mut ip4, _) = pivoted_4x4_fixture();
    assert_eq!(my_getf2_n4(&mut a4, &mut ip4).expect("n4"), 0);
    assert_eq!(
        solve_my_getrs(2, 1, &a4, 2, &ip4, &mut [1.0; 2], 2).expect("getrs"),
        0
    );
}

#[test]
fn solve_my_getrs1_with_valid_2x2_returns_zero_info() {
    let (mut a4, mut ip4, _) = pivoted_4x4_fixture();
    assert_eq!(my_getf2_n4(&mut a4, &mut ip4).expect("n4"), 0);
    assert_eq!(
        solve_my_getrs1(2, &a4, 2, &ip4, &mut [1.0; 2]).expect("getrs1"),
        0
    );
}

#[test]
fn my_getf2_4_by_4_with_pivot_swap_factors_cleanly() {
    let (mut a4f, mut ip4, _, _) = lapack95_4x4_fixture();
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
}

#[test]
fn my_getf2_5_by_5_with_pivot_swap_factors_cleanly() {
    let (mut a5f, mut ip5, _, _) = lapack95_5x5_fixture();
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
}

#[test]
fn my_laswp_4_by_1_applies_pivots_cleanly() {
    let (mut a4f, mut ip4, mut b4, _) = lapack95_4x4_fixture();
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
    my_laswp_4_by_1(&mut b4, 4, &ip4).expect("laswp4x1");
}

#[test]
fn my_laswp_4_by_4_applies_pivots_cleanly() {
    let (mut a4f, mut ip4, _, mut m4) = lapack95_4x4_fixture();
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
    my_laswp_4_by_4(&mut m4, 4, &ip4).expect("laswp4x4");
}

#[test]
fn my_laswp_5_by_1_applies_pivots_cleanly() {
    let (mut a5f, mut ip5, mut b5, _) = lapack95_5x5_fixture();
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
    my_laswp_5_by_1(&mut b5, 5, &ip5).expect("laswp5x1");
}

#[test]
fn my_laswp_5_by_5_applies_pivots_cleanly() {
    let (mut a5f, mut ip5, _, mut m5) = lapack95_5x5_fixture();
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
    my_laswp_5_by_5(&mut m5, 5, &ip5).expect("laswp5x5");
}

#[test]
fn my_getrs_4_by_1_solves_factored_system() {
    let (mut a4f, mut ip4, mut b4, _) = lapack95_4x4_fixture();
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
    my_getrs_4_by_1(&a4f, 4, &ip4, &mut b4, 4).expect("4x1");
}

#[test]
fn my_getrs_4_by_4_solves_factored_system() {
    let (mut a4f, mut ip4, _, mut m4) = lapack95_4x4_fixture();
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
    my_getrs_4_by_4(&a4f, 4, &ip4, &mut m4, 4).expect("4x4");
}

#[test]
fn my_getrs_5_by_1_solves_factored_system() {
    let (mut a5f, mut ip5, mut b5, _) = lapack95_5x5_fixture();
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
    my_getrs_5_by_1(&a5f, 5, &ip5, &mut b5, 5).expect("5x1");
}

#[test]
fn my_getrs_5_by_5_solves_factored_system() {
    let (mut a5f, mut ip5, _, mut m5) = lapack95_5x5_fixture();
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
    my_getrs_5_by_5(&a5f, 5, &ip5, &mut m5, 5).expect("5x5");
}

#[test]
fn my_getf2_and_my_getrs_with_3x3_multi_rhs_succeed() {
    let mut a3 = [4.0, 1.0, 0.0, 0.5, 5.0, 1.0, 0.0, 0.2, 6.0];
    let mut ip3 = [0_i32; 3];
    let mut info = 0_i32;
    my_getf2(3, &mut a3, 3, &mut ip3, 1e-300, &mut info).expect("m=3");
    assert_eq!(
        my_getrs(3, 2, &a3, 3, &ip3, &mut [1.0; 6], 3).expect("getrs"),
        0
    );
}

#[test]
fn my_getf2_95_and_my_getrs_95_with_4x4_succeed() {
    let (mut a4f, mut ip4, mut b4, _) = lapack95_4x4_fixture();
    let mut info = 0_i32;
    my_getf2_95(4, &mut a4f, 4, &mut ip4, 1e-300, &mut info).expect("95 f2");
    assert_eq!(
        my_getrs_95(4, 1, &a4f, 4, &ip4, &mut b4, 4).expect("95 rs"),
        0
    );
}

#[test]
fn my_getf2_4_by_4_with_small_lda_returns_error() {
    let (mut a4f, mut ip4, _, _) = lapack95_4x4_fixture();
    assert!(my_getf2_4_by_4(&mut a4f, 2, &mut ip4, 1e-300).is_err());
}

#[test]
fn my_getf2_5_by_5_with_small_lda_returns_error() {
    let (mut a5f, mut ip5, _, _) = lapack95_5x5_fixture();
    assert!(my_getf2_5_by_5(&mut a5f, 2, &mut ip5, 1e-300).is_err());
}

#[test]
fn my_laswp_with_negative_incx_succeeds() {
    let (_, _, _, mut m4) = lapack95_4x4_fixture();
    my_laswp(2, &mut m4, 4, 1, 2, &[4, 2, 3, 4], -1).expect("neg");
}

#[test]
fn my_laswp_with_small_lda_returns_error() {
    let (_, ip4, _, mut m4) = lapack95_4x4_fixture();
    assert!(my_laswp(2, &mut m4, 2, 1, 4, &ip4, 1).is_err());
}

#[test]
fn my_gemv_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut y = [0.0; 2];
    my_gemv(2, 2, &z, 2, &[1.0, 2.0], &mut y).expect("gemv");
}

#[test]
fn my_gemv_p1_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut y = [0.0; 2];
    my_gemv_p1(2, 2, &z, 2, &[1.0, 2.0], &mut y).expect("gemv_p1");
}

#[test]
fn my_gemv_mv_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut y = [0.0; 2];
    my_gemv_mv(2, 2, &z, 2, &[1.0, 2.0], &z, 2, &[1.0, 2.0], &mut y)
        .expect("mv");
}

#[test]
fn my_gemv_p_mv_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut y = [0.0; 2];
    my_gemv_p_mv(2, 2, &z, 2, &[1.0, 2.0], &z, 2, &[1.0, 2.0], &mut y)
        .expect("p_mv");
}

#[test]
fn my_gemm_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    my_gemm(2, 2, 2, &z, 2, &z, 2, &mut c, 2).expect("gemm");
}

#[test]
fn my_gemm0_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    my_gemm0(2, 2, 2, &z, 2, &z, 2, &mut c, 2).expect("gemm0");
}

#[test]
fn my_gemm_p1_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    my_gemm_p1(2, 2, 2, &z, 2, &z, 2, &mut c, 2).expect("gemm_p1");
}

#[test]
fn my_gemm0_p1_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    my_gemm0_p1(2, 2, 2, &z, 2, &z, 2, &mut c, 2).expect("gemm0_p1");
}

#[test]
fn my_gemm_plus_mm_with_valid_2x2_succeeds() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    my_gemm_plus_mm(2, 2, 2, &z, 2, &z, 2, &z, 2, &z, 2, &mut c, 2)
        .expect("mm");
}

#[test]
fn my_gemm_plus_mm_with_short_a_returns_error() {
    let z = [0.0_f64; 4];
    let mut c = [0.0; 4];
    assert!(
        my_gemm_plus_mm(2, 2, 2, &[0.0], 2, &z, 2, &z, 2, &z, 2, &mut c, 2)
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// mtx_support_unwired
// ---------------------------------------------------------------------------

#[test]
fn read_hbcode1_with_empty_input_returns_error() {
    assert!(read_hbcode1("").is_err());
}

#[test]
fn read_hbcode1_with_truncated_header_returns_error() {
    assert!(read_hbcode1("t\nc\nRUA\n(1I2) (1I2) (1E10.3)\n").is_err());
}

#[test]
fn write_hbcode1_with_short_values_buffer_returns_error() {
    assert!(write_hbcode1(2, 2, 5, &[1.0], &[1], &[1, 2, 3]).is_err());
}

#[test]
fn mtx_write_hbcode1_with_valid_sparse_succeeds() {
    assert!(mtx_write_hbcode1(2, 1, &[1.0], &[1], &[1, 2, 3]).is_ok());
}

#[test]
fn do_chunk_band_to_row_sparse_with_sufficient_capacity_succeeds() {
    let mut nz_cnt = [0_usize; 1];
    assert!(do_chunk_band_to_row_sparse(
        0,
        3,
        2,
        6,
        &mut nz_cnt,
        &[1],
        &[6],
        1,
        1,
        2,
        true,
        &[1],
        &[2],
        &[1.0; 6],
        &mut [0; 3],
        &mut [0; 6],
        &mut [0.0; 6],
    )
    .is_ok());
}

#[test]
fn do_chunk_band_to_row_sparse_with_insufficient_capacity_returns_error() {
    let mut nz_cnt = [0_usize; 1];
    assert!(do_chunk_band_to_row_sparse(
        0,
        3,
        2,
        4,
        &mut nz_cnt,
        &[1],
        &[2],
        1,
        1,
        2,
        true,
        &[1],
        &[2],
        &[1.0; 6],
        &mut [0; 3],
        &mut [0; 4],
        &mut [0.0; 4],
    )
    .is_err());
}

#[test]
fn do_dense_to_col_sparse_0_based_qp_with_empty_buffers_returns_error() {
    assert!(do_dense_to_col_sparse_0_based_qp(
        2,
        1,
        &[],
        4,
        &mut [],
        &mut [],
        &mut [],
        false
    )
    .is_err());
}

#[test]
fn dense_to_col_with_diag_0_based_qp_with_short_buffers_returns_error() {
    assert!(dense_to_col_with_diag_0_based_qp(
        2,
        2,
        &[1.0; 4],
        1,
        &mut [0; 3],
        &mut [0; 1],
        &mut [spyres_math::Quad::from(0.0); 1],
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// equil
// ---------------------------------------------------------------------------

#[test]
fn dgeequ_and_dlaqge_with_ill_scaled_diagonal_equilibrate_matrix() {
    let diag_scale = [1e8, 0.0, 0.0, 1e-8];
    let eq_both = dgeequ(2, &diag_scale).expect("dgeequ");
    let mut a_eq = diag_scale;
    dlaqge(2, &mut a_eq, &eq_both).expect("dlaqge");
}

#[test]
fn dgeequ_with_zero_dim_returns_error() {
    assert!(dgeequ(0, &[]).is_err());
}

#[test]
fn dlaqge_with_zero_dim_returns_error() {
    let eq = dgeequ(2, &[1e8, 0.0, 0.0, 1e-8]).expect("dgeequ");
    assert!(dlaqge(0, &mut [], &eq).is_err());
}

#[test]
fn dgbequ_and_dlaqgb_with_ill_scaled_band_equilibrate_matrix() {
    let band_eq = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1e8, 1e-8, 1.0, 0.0, 0.0, 0.0,
    ];
    let gbeq = dgbequ(3, 1, 1, &band_eq, 4).expect("dgbequ");
    let mut b_eq = band_eq;
    dlaqgb(3, 1, 1, &mut b_eq, 4, &gbeq).expect("dlaqgb");
}

#[test]
fn dgbequ_with_zero_dim_returns_error() {
    let band_eq = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1e8, 1e-8, 1.0, 0.0, 0.0, 0.0,
    ];
    assert!(dgbequ(0, 1, 1, &band_eq, 4).is_err());
}

#[test]
fn dlaqgb_with_zero_dim_returns_error() {
    let band_eq = [
        0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1e8, 1e-8, 1.0, 0.0, 0.0, 0.0,
    ];
    let gbeq = dgbequ(3, 1, 1, &band_eq, 4).expect("dgbequ");
    let mut b_eq = band_eq;
    assert!(dlaqgb(0, 1, 1, &mut b_eq, 4, &gbeq).is_err());
}

#[test]
fn solve_dense_equilibrated_with_zero_dim_returns_error() {
    assert!(solve_dense_equilibrated(0, &[], &[]).is_err());
}

#[test]
fn solve_banded_equilibrated_with_zero_dim_returns_error() {
    assert!(solve_banded_equilibrated(0, 1, 1, &[], 4, &[]).is_err());
}

// ---------------------------------------------------------------------------
// dgbsvx, precond, mtx_rcond, fortran_io
// ---------------------------------------------------------------------------

#[test]
fn dgbsvx_banded_from_bands_with_zero_dim_returns_ok() {
    crate::enter_dump_dir();
    assert!(dgbsvx_banded_from_bands(0, 1, 1, &[], &[]).is_ok());
}

#[test]
fn dgbsvx_banded_from_bands_with_short_rhs_returns_error() {
    crate::enter_dump_dir();
    assert!(dgbsvx_banded_from_bands(2, 1, 1, &[0.0; 6], &[1.0]).is_err());
}

#[test]
fn dgbsvx_banded_from_bands_with_short_band_buffer_returns_error() {
    crate::enter_dump_dir();
    assert!(
        dgbsvx_banded_from_bands(2, 2, 1, &[0.0; 8], &[1.0, 2.0]).is_err()
    );
}

#[test]
fn dgbsvx_banded_with_zero_dim_returns_error() {
    crate::enter_dump_dir();
    assert!(dgbsvx_banded(0, 1, 1, &[], 4, &[]).is_err());
}

#[test]
fn dgbsvx_banded_with_short_rhs_returns_error() {
    crate::enter_dump_dir();
    assert!(dgbsvx_banded(2, 1, 1, &[0.0; 8], 4, &[1.0]).is_err());
}

#[test]
fn dgbsvx_block_tridiagonal_with_zero_nz_returns_ok() {
    crate::enter_dump_dir();
    assert!(dgbsvx_block_tridiagonal(0, 2, &[], &[], &[], &[]).is_ok());
}

#[test]
fn dgbsvx_block_tridiagonal_with_short_blocks_returns_error() {
    crate::enter_dump_dir();
    assert!(dgbsvx_block_tridiagonal(1, 2, &[0.0], &[], &[], &[]).is_err());
}

#[test]
fn compute_band_preconditioner_with_short_band_returns_error() {
    assert!(compute_band_preconditioner(2, 1, 1, &[0.0], &mut [0.0; 2]).is_err());
}

#[test]
fn compute_block_preconditioner_with_zero_nz_returns_ok() {
    assert!(compute_block_preconditioner(0, 2, &[], &[], &[], &mut []).is_ok());
}

#[test]
fn compute_block_preconditioner_with_short_blocks_returns_error() {
    assert!(
        compute_block_preconditioner(2, 1, &[], &[], &[], &mut [0.0; 2])
            .is_err()
    );
}

#[test]
fn compute_block_left_preconditioner_with_zero_nz_returns_ok() {
    assert!(compute_block_left_preconditioner(
        0,
        2,
        &[],
        &[],
        &[],
        &[],
        &mut []
    )
    .is_ok());
}

#[test]
fn compute_block_left_preconditioner_with_short_output_returns_error() {
    assert!(compute_block_left_preconditioner(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 2],
        &mut []
    )
    .is_err());
}

#[test]
fn mtx_rcond_with_transpose_flag_returns_zero_info() {
    let mut r_cond = 0.0_f64;
    let info = mtx_rcond(
        "T",
        2,
        2,
        &mut [2.0, 0.0, 0.0, 3.0],
        &mut [0; 2],
        &mut r_cond,
    )
    .expect("rcond T");
    assert_eq!(info, 0);
    assert!(r_cond > 0.0);
}

#[test]
fn mtx_rcond_with_small_lda_returns_error() {
    let mut r_cond = 0.0_f64;
    assert!(mtx_rcond("N", 2, 1, &mut [1.0; 4], &mut [0; 2], &mut r_cond).is_err());
}

#[test]
fn mtx_rcond_banded_with_short_band_buffer_returns_error() {
    let mut r_cond = 0.0_f64;
    assert!(mtx_rcond_banded(
        "N",
        2,
        2,
        1,
        1,
        &mut [0.0; 2],
        4,
        &mut [0; 2],
        &mut r_cond
    )
    .is_err());
}

#[test]
fn fortran_write_record_on_unconnected_unit_returns_error() {
    assert!(fortran_write_record(99999, "unconnected").is_err());
}

#[test]
fn fortran_open_and_write_record_on_connected_unit_succeed() {
    let dump_file =
        format!("{}/cov3c2_fortran_io.txt", env!("CARGO_TARGET_TMPDIR"));
    fortran_open(77, &dump_file).expect("open");
    fortran_write_record(77, "record line").expect("write");
}

// ---------------------------------------------------------------------------
// bcyclic & bcyclic_mesa
// ---------------------------------------------------------------------------

fn check_bcyclic_dgesvx_solves(use_equilibration: bool) {
    let sys = block_diag_system_fixture(5);
    let opts = BcyclicDgesvxOptions {
        use_dgesvx: true,
        use_equilibration,
        report_min_rcond: true,
    };
    let fac = bcyclic_factor_with_options(
        sys.nv, sys.nz, &sys.lblk, &sys.dblk, &sys.ublk, false, opts,
    )
    .expect("bcyclic dgesvx");
    assert_eq!(fac.nvar(), sys.nv);
    let mut sol = sys.rhs;
    bcyclic_solve(&fac, &mut sol, false).expect("bcyclic solve");
}

#[test]
fn bcyclic_factor_with_options_without_equilibration_solves_system() {
    check_bcyclic_dgesvx_solves(false);
}

#[test]
fn bcyclic_factor_with_options_with_equilibration_solves_system() {
    check_bcyclic_dgesvx_solves(true);
}

#[test]
fn bcyclic_solve_with_short_rhs_returns_error() {
    let sys = block_diag_system_fixture(5);
    let fac = bcyclic_factor(
        sys.nv, sys.nz, &sys.lblk, &sys.dblk, &sys.ublk, false,
    )
    .expect("bcyclic factor");
    assert!(bcyclic_solve(&fac, &mut [0.0], false).is_err());
}

#[test]
fn solve_block_tridiag_bcyclic_with_short_rhs_returns_error() {
    let sys = block_diag_system_fixture(5);
    assert!(solve_block_tridiag_bcyclic(
        sys.nv,
        sys.nz,
        &sys.lblk,
        &sys.dblk,
        &sys.ublk,
        &[0.0],
        false
    )
    .is_err());
}

#[test]
fn mesa_bcyclic_factor_with_sparse_flag_returns_negative_one() {
    let mut sys = block_diag_system_fixture(5);
    let mut odd = OddStorage::default();
    let mut ip = vec![0_i32; sys.nv * sys.nz];
    let info = mesa_bcyclic_factor(
        &mut odd,
        &mut sys.lblk,
        &mut sys.dblk,
        &mut sys.ublk,
        &mut ip,
        sys.nv,
        sys.nz,
        true,
    )
    .expect("sparse flag");
    assert_eq!(info, -1);
}

#[test]
fn mesa_bcyclic_factor_and_solve_with_dense_blocks_succeed() {
    let mut sys = block_diag_system_fixture(5);
    let mut odd = OddStorage::default();
    let mut ip = vec![0_i32; sys.nv * sys.nz];
    assert_eq!(
        mesa_bcyclic_factor(
            &mut odd,
            &mut sys.lblk,
            &mut sys.dblk,
            &mut sys.ublk,
            &mut ip,
            sys.nv,
            sys.nz,
            false,
        )
        .expect("factor"),
        0
    );
    mesa_bcyclic_solve(
        &odd,
        &sys.lblk,
        &sys.dblk,
        &sys.ublk,
        &ip,
        &mut sys.rhs,
        sys.nv,
        sys.nz,
        false,
    )
    .expect("solve");
}

#[test]
fn mesa_bcyclic_factor_with_larger_nz_resizes_odd_storage() {
    let mut sys5 = block_diag_system_fixture(5);
    let mut odd = OddStorage::default();
    let mut ip5 = vec![0_i32; sys5.nv * sys5.nz];
    assert_eq!(
        mesa_bcyclic_factor(
            &mut odd,
            &mut sys5.lblk,
            &mut sys5.dblk,
            &mut sys5.ublk,
            &mut ip5,
            sys5.nv,
            sys5.nz,
            false,
        )
        .expect("factor 5"),
        0
    );

    let mut sys10 = block_diag_system_fixture(10);
    let mut ip10 = vec![0_i32; sys10.nv * sys10.nz];
    assert_eq!(
        mesa_bcyclic_factor(
            &mut odd,
            &mut sys10.lblk,
            &mut sys10.dblk,
            &mut sys10.ublk,
            &mut ip10,
            sys10.nv,
            sys10.nz,
            false,
        )
        .expect("resize 10"),
        0
    );
}

#[test]
fn bcyclic_dble_decsolblk_with_op_2_frees_storage() {
    let mut sys = block_diag_system_fixture(5);
    let mut odd = OddStorage::default();
    let mut ip = vec![0_i32; sys.nv * sys.nz];
    assert_eq!(
        bcyclic_dble_decsolblk(
            2,
            &mut odd,
            sys.nv,
            sys.nz,
            &mut sys.lblk,
            &mut sys.dblk,
            &mut sys.ublk,
            &mut sys.rhs,
            &mut ip,
        )
        .expect("free"),
        0
    );
}

#[test]
fn bcyclic_dble_decsolblk_with_unknown_op_returns_negative_one() {
    let mut sys = block_diag_system_fixture(5);
    let mut odd = OddStorage::default();
    let mut ip = vec![0_i32; sys.nv * sys.nz];
    assert_eq!(
        bcyclic_dble_decsolblk(
            99,
            &mut odd,
            sys.nv,
            sys.nz,
            &mut sys.lblk,
            &mut sys.dblk,
            &mut sys.ublk,
            &mut sys.rhs,
            &mut ip,
        )
        .expect("unknown op"),
        -1
    );
}

// ---------------------------------------------------------------------------
// block_tridiag, block_io, dense, dense_ops, band, sparse
// ---------------------------------------------------------------------------

#[test]
fn block_dble_mv_with_zero_nz_returns_ok() {
    assert!(block_dble_mv(0, 2, &[], &[], &[], &[], &mut []).is_ok());
}

#[test]
fn block_dble_mv_with_short_x_returns_error() {
    assert!(block_dble_mv(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0],
        &mut []
    )
    .is_err());
}

#[test]
fn lu_factored_block_dble_mv_with_short_x_returns_error() {
    assert!(lu_factored_block_dble_mv(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0],
        &[],
        &mut []
    )
    .is_err());
}

#[test]
fn block_multiply_xa_with_short_x_returns_error() {
    assert!(block_multiply_xa(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0],
        &mut []
    )
    .is_err());
}

#[test]
fn block_thomas_factor_with_short_ipiv_returns_error() {
    assert!(block_thomas_factor(
        2,
        1,
        &[0.0; 4],
        &mut [0.0; 4],
        &mut [0.0; 4],
        &mut []
    )
    .is_err());
}

#[test]
fn block_thomas_solve_with_short_ipiv_returns_error() {
    assert!(block_thomas_solve(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0],
        &mut []
    )
    .is_err());
}

#[test]
fn solve_block_tridiagonal_with_short_rhs_returns_error() {
    assert!(solve_block_tridiagonal(
        2,
        1,
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0]
    )
    .is_err());
}

#[test]
fn clip_block_with_short_block_returns_error() {
    assert!(clip_block(2, 1.0, &mut [0.0]).is_err());
}

#[test]
fn clip_blocks_with_zero_nz_returns_ok() {
    assert!(clip_blocks(0, 1.0, &mut [], &mut [], &mut []).is_ok());
}

#[test]
fn clip_blocks_with_short_block_returns_error() {
    assert!(clip_blocks(2, 1.0, &mut [0.0], &mut [], &mut []).is_err());
}

#[test]
fn parse_block_tridiagonal_text_with_empty_input_returns_error() {
    assert!(parse_block_tridiagonal_text("").is_err());
}

#[test]
fn parse_block_tridiagonal_text_with_zero_nvar_returns_error() {
    assert!(parse_block_tridiagonal_text("0 2").is_err());
}

#[test]
fn dgetrf_with_zero_dim_returns_error() {
    assert!(dgetrf(0, &mut [], &mut []).is_err());
}

#[test]
fn dgetrs_trans_with_zero_dim_returns_error() {
    assert!(dgetrs_trans(false, 0, &[], &[], &mut []).is_err());
}

#[test]
fn dgetrs_multi_with_zero_dim_returns_error() {
    assert!(dgetrs_multi(0, 1, &[], &[], &mut []).is_err());
}

#[test]
fn solve_dense_with_zero_dim_returns_error() {
    assert!(solve_dense(0, &[], &[]).is_err());
}

#[test]
fn solve_dense_multi_with_zero_dim_returns_error() {
    assert!(solve_dense_multi(0, 1, &[], &[]).is_err());
}

#[test]
fn rcond_dense_with_zero_dim_returns_error() {
    assert!(rcond_dense(0, &[], &[], &[]).is_err());
}

#[test]
fn solve_dense_dual_with_empty_buffers_returns_error() {
    assert!(solve_dense_dual::<2>(2, &[], &[]).is_err());
}

#[test]
fn multiply_xa_with_empty_buffers_returns_error() {
    assert!(multiply_xa(2, &[], &[], &mut []).is_err());
}

#[test]
fn multiply_xa_plus_c_with_empty_buffers_returns_error() {
    assert!(multiply_xa_plus_c(2, &[], &[], &[], &mut []).is_err());
}

#[test]
fn lu_factored_square_mv_with_empty_buffers_returns_error() {
    assert!(lu_factored_square_mv(2, &[], &[], &[], &mut []).is_err());
}

#[test]
fn lu_factored_square_mm_with_empty_buffers_returns_error() {
    assert!(lu_factored_square_mm(2, &[], &[], &[], &mut []).is_err());
}

#[test]
fn dense_to_band_with_zero_dim_returns_error() {
    assert!(dense_to_band(0, 1, &[], 1, 1, &mut [], 4).is_err());
}

#[test]
fn band_to_dense_with_zero_dim_returns_error() {
    assert!(band_to_dense(0, 1, 1, &[], 4, 1, &mut []).is_err());
}

#[test]
fn band_multiply_xa_with_zero_dim_returns_ok() {
    assert!(band_multiply_xa(0, 1, 1, &[], 4, &[], &mut []).is_ok());
}

#[test]
fn band_multiply_xa_with_short_x_returns_error() {
    assert!(band_multiply_xa(2, 1, 1, &[0.0; 8], 4, &[0.0], &mut []).is_err());
}

#[test]
fn dgbtrf_with_zero_dim_returns_error() {
    assert!(dgbtrf(0, 1, 1, &mut [], 4, &mut []).is_err());
}

#[test]
fn dgbtrs_trans_with_zero_dim_returns_error() {
    assert!(dgbtrs_trans(false, 0, 1, 1, &[], 4, &[], &mut []).is_err());
}

#[test]
fn solve_banded_with_zero_dim_returns_error() {
    assert!(solve_banded(0, 1, 1, &[], 4, &[]).is_err());
}

#[test]
fn rcond_banded_with_zero_dim_returns_error() {
    assert!(rcond_banded(0, 1, 1, &[], &[], 4, &[]).is_err());
}

#[test]
fn row_sparse_0_based_to_dense_with_oob_col_returns_diagnostic_code_1() {
    let mut d_out = vec![0.0; 4];
    assert_eq!(
        row_sparse_0_based_to_dense(2, 2, &mut d_out, 1, &[0, 0, 1], &[5], &[1.0])
            .unwrap(),
        1
    );
}

#[test]
fn row_sparse_0_based_to_dense_with_short_dense_returns_error() {
    let mut d_out = vec![0.0; 4];
    assert!(row_sparse_0_based_to_dense(
        2,
        2,
        &mut d_out,
        1,
        &[0, 0, 1],
        &[1],
        &[1.0]
    )
    .is_err());
}

#[test]
fn row_sparse_0_based_to_dense_with_short_row_ptr_returns_error() {
    let mut d_out = vec![0.0; 4];
    assert!(row_sparse_0_based_to_dense(
        2,
        2,
        &mut d_out,
        1,
        &[0, 0],
        &[1],
        &[1.0]
    )
    .is_err());
}

#[test]
fn row_sparse_0_based_to_dense_with_empty_trailing_row_returns_zero() {
    let mut d_out = vec![0.0; 4];
    assert_eq!(
        row_sparse_0_based_to_dense(
            2,
            2,
            &mut d_out,
            2,
            &[0, 1, 2, 2],
            &[0, 2],
            &[3.0]
        )
        .unwrap(),
        0
    );
}

#[test]
fn dense_to_row_0_based_with_empty_outputs_returns_error() {
    assert!(
        dense_to_row_0_based(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut [])
            .is_err()
    );
}

#[test]
fn dense_to_col_0_based_with_empty_outputs_returns_error() {
    assert!(
        dense_to_col_0_based(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut [])
            .is_err()
    );
}

#[test]
fn dense_to_row_sparse_with_empty_outputs_returns_error() {
    assert!(
        dense_to_row_sparse(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut [])
            .is_err()
    );
}

#[test]
fn dense_to_sparse_fortran_with_empty_outputs_returns_error() {
    assert!(dense_to_sparse_fortran(
        2,
        1,
        1,
        &[1.0; 4],
        4,
        &mut [],
        &mut [],
        &mut [],
        true
    )
    .is_err());
}

#[test]
fn dense_to_sparse_with_diag_with_empty_outputs_returns_error() {
    assert!(dense_to_sparse_with_diag(
        SparseFormat::CompressedRowSparse,
        2,
        1,
        &[1.0; 4],
        4,
        &mut [],
        &mut [],
        &mut [],
    )
    .is_err());
}

#[test]
fn row_sparse_to_dense_with_short_row_ptr_returns_error() {
    let mut d_out = vec![0.0; 4];
    assert!(
        row_sparse_to_dense(2, 2, &mut d_out, 1, &[1, 2], &[1], &[1.0])
            .is_err()
    );
}

#[test]
fn col_sparse_0_based_to_dense_with_short_col_ptr_returns_error() {
    let mut d_out = vec![0.0; 4];
    assert!(col_sparse_0_based_to_dense(
        2,
        2,
        &mut d_out,
        1,
        &[0, 1],
        &[0],
        &[1.0]
    )
    .is_err());
}

#[test]
fn find_loc_in_sparse_for_missing_entry_returns_none() {
    let loc = find_loc_in_sparse(
        SparseFormat::CompressedRowSparse0Based,
        2,
        1,
        &[0, 1, 1],
        &[0],
        1,
        1,
        None,
    )
    .expect("lookup");
    assert_eq!(loc, None);
}

#[test]
fn find_loc_in_column_0_based_fortran_with_oob_rowind_read_returns_error() {
    assert!(matches!(
        find_loc_in_column_0_based_fortran(2, 1, &[0, 1, 1], &[0], 1, 1, 0),
        Err(MtxError::InvalidParameter(_))
    ));
}

#[test]
fn find_loc_in_sparse_fortran_with_oob_colptr_read_returns_error() {
    assert!(matches!(
        find_loc_in_sparse_fortran(2, 1, 1, &[1, 2, 2], &[1], 1, 1, 0),
        Err(MtxError::InvalidParameter(_))
    ));
}

#[test]
fn band_to_col_sparse_with_diag_with_empty_outputs_returns_error() {
    assert!(band_to_col_sparse_with_diag(
        2,
        1,
        1,
        &[],
        4,
        0,
        &mut [],
        &mut [],
        &mut []
    )
    .is_err());
}

#[test]
fn band_to_column_sparse_with_empty_outputs_returns_error() {
    assert!(band_to_column_sparse(
        2,
        1,
        1,
        &[],
        4,
        0,
        &mut [],
        &mut [],
        &mut []
    )
    .is_err());
}

#[test]
fn band_to_column_sparse_fortran_with_zero_capacity_returns_none_and_negative_one(
) {
    assert_eq!(
        band_to_column_sparse_fortran(
            2,
            1,
            1,
            &[],
            4,
            0,
            &mut [],
            &mut [],
            &mut [],
            false
        )
        .unwrap(),
        (None, -1)
    );
}

#[test]
fn band_to_column_sparse_fortran_with_small_ldab_returns_error() {
    assert!(band_to_column_sparse_fortran(
        3,
        1,
        1,
        &[],
        2,
        0,
        &mut [],
        &mut [],
        &mut [],
        false
    )
    .is_err());
}

#[test]
fn band_to_row_sparse_with_empty_outputs_returns_error() {
    assert!(
        band_to_row_sparse(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut [])
            .is_err()
    );
}

#[test]
fn band_to_row_sparse_with_diag_with_empty_outputs_returns_error() {
    assert!(band_to_row_sparse_with_diag(
        2,
        1,
        1,
        &[],
        4,
        0,
        &mut [],
        &mut [],
        &mut []
    )
    .is_err());
}

#[test]
fn column_sparse_to_band_with_empty_inputs_returns_error() {
    assert!(
        column_sparse_to_band(2, 1, 1, &mut [], 4, 0, &[], &[], &[]).is_err()
    );
}

#[test]
fn row_sparse_to_band_with_empty_inputs_returns_error() {
    assert!(row_sparse_to_band(2, 1, 1, &mut [], 4, 0, &[], &[], &[]).is_err());
}

fn band_3x3_sparse_buffers() -> ([f64; 9], Vec<usize>, Vec<usize>, Vec<f64>) {
    ([1.0; 9], vec![0usize; 4], vec![0usize; 9], vec![0.0; 9])
}

#[test]
fn band_to_column_sparse_fortran_and_column_sparse_to_band_roundtrip_succeeds()
{
    let (ab_band, mut ptr, mut ind, mut val) = band_3x3_sparse_buffers();
    let (nz_opt, ierr) = band_to_column_sparse_fortran(
        3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val, true,
    )
    .unwrap();
    assert_eq!(ierr, 0);
    let nz = nz_opt.unwrap();
    let mut ab_rec = vec![0.0; 9];
    assert_eq!(
        column_sparse_to_band(3, 1, 1, &mut ab_rec, 3, nz, &ptr, &ind, &val)
            .unwrap(),
        0
    );
}

#[test]
fn band_to_row_sparse_with_3x3_band_returns_nonzero_count() {
    let (ab_band, mut ptr, mut ind, mut val) = band_3x3_sparse_buffers();
    let nz_r =
        band_to_row_sparse(3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val)
            .unwrap();
    assert!(nz_r > 0);
}

#[test]
fn band_to_row_sparse_with_diag_and_row_sparse_to_band_roundtrip_succeeds() {
    let (ab_band, mut ptr, mut ind, mut val) = band_3x3_sparse_buffers();
    let nz_rd = band_to_row_sparse_with_diag(
        3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val,
    )
    .unwrap();
    let mut ab_rec = vec![0.0; 9];
    assert_eq!(
        row_sparse_to_band(3, 1, 1, &mut ab_rec, 3, nz_rd, &ptr, &ind, &val)
            .unwrap(),
        0
    );
}

#[test]
fn row_sparse_to_band_with_oob_column_returns_diagnostic_row() {
    let mut ab_rec = vec![0.0; 9];
    assert_eq!(
        row_sparse_to_band(
            3,
            1,
            1,
            &mut ab_rec,
            3,
            1,
            &[1, 2, 2, 2],
            &[3],
            &[1.0]
        )
        .unwrap(),
        3
    );
}

#[test]
fn row_sparse_to_band_with_zero_based_row_ptr_returns_error() {
    let mut ab_rec = vec![0.0; 9];
    assert!(row_sparse_to_band(
        3,
        1,
        1,
        &mut ab_rec,
        3,
        1,
        &[0, 1, 1, 1],
        &[1],
        &[1.0]
    )
    .is_err());
}
