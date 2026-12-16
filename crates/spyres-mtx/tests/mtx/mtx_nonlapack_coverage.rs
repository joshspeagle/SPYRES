// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted behavioral, oracle, and error-path tests for non-LAPACK modules in `spyres-mtx`.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use spyres_mtx::{
    band::{
        band_multiply_xa, band_to_dense, dense_to_band, dgbtrf, dgbtrs_trans, rcond_banded,
        solve_banded,
    },
    band_to_col_sparse_with_diag, band_to_column_sparse, band_to_column_sparse_fortran,
    band_to_row_sparse, band_to_row_sparse_with_diag, bcyclic::{bcyclic_factor, bcyclic_factor_with_options, bcyclic_solve, solve_block_tridiag_bcyclic, BcyclicDgesvxOptions},
    bcyclic_mesa::{bcyclic_dble_decsolblk, bcyclic_factor as mesa_bcyclic_factor, bcyclic_solve as mesa_bcyclic_solve, OddStorage},
    block_dble_mv, block_io::parse_block_tridiagonal_text, block_multiply_xa, block_thomas_factor,
    block_thomas_solve, clip_block, clip_blocks, col_sparse_0_based_to_dense, column_sparse_to_band,
    compute_band_preconditioner, compute_block_left_preconditioner, compute_block_preconditioner,
    decsol_option, dense::{dgetrf, dgetrs_multi, dgetrs_trans, rcond_dense, solve_dense, solve_dense_dual, solve_dense_multi},
    dense_to_col_0_based, dense_to_row_0_based, dense_to_row_sparse, dense_to_sparse_fortran,
    dense_to_sparse_with_diag,
    dgbsvx::{dgbsvx_banded, dgbsvx_banded_from_bands, dgbsvx_block_tridiagonal},
    equil::{dgbequ, dgeequ, dlaqgb, dlaqge, solve_banded_equilibrated, solve_dense_equilibrated},
    find_loc_in_column_0_based_fortran, find_loc_in_sparse, find_loc_in_sparse_fortran,
    fortran_io::{fortran_open, fortran_write_record},
    is_block_tridiagonal_decsol,
    lu_factored_block_dble_mv, lu_factored_square_mm, lu_factored_square_mv,
    mtx_decsol_unwired::{
        bcyclic_dble_work_sizes, copy_all_to_3point_jacobian, copy_one_to_3point_jacobian,
        dgbtrf_col, dgbtrs_col_notrans, lapack_decbc, lapack_decc, lapack_decsol, lapack_decsolc,
        lapack_solbc, lapack_solc, lapack_work_sizes, lapack_zwork_sizes, tridiag_work_sizes,
        tridiag_zwork_sizes,
    },
    mtx_rcond::{mtx_rcond, mtx_rcond_banded},
    mtx_solve_unwired::{
        my_getf2 as solve_my_getf2, my_getf2_n4, my_getf2_n5, my_getf2_no_pivot,
        my_getrs as solve_my_getrs, my_getrs1 as solve_my_getrs1, my_getrs1_n4, my_getrs1_n5,
        my_getrs1_no_pivot, my_getrs_no_pivot, my_laswp as solve_my_laswp, qrdcmp, qrsolv,
    },
    mtx_support_unwired::{
        dense_to_col_with_diag_0_based_qp, do_chunk_band_to_row_sparse,
        do_dense_to_col_sparse_0_based_qp, mtx_write_hbcode1, read_hbcode1, write_hbcode1,
    },
    multiply_xa, multiply_xa_plus_c,
    my_lapack95_unwired::{
        my_gemm, my_gemm0, my_gemm0_p1, my_gemm_p1, my_gemm_plus_mm, my_gemv, my_gemv_mv,
        my_gemv_p1, my_gemv_p_mv, my_getf2, my_getf2_4_by_4, my_getf2_5_by_5, my_getf2_95,
        my_getrs, my_getrs_4_by_1, my_getrs_4_by_4, my_getrs_5_by_1, my_getrs_5_by_5, my_getrs_95,
        my_laswp, my_laswp_4_by_1, my_laswp_4_by_4, my_laswp_5_by_1, my_laswp_5_by_5,
    },
    row_sparse_0_based_to_dense, row_sparse_to_band, row_sparse_to_dense, solve_block_tridiagonal,
    zlapack_unwired::Cplx,
    DecsolOption, MatrixType, MtxError, SparseFormat,
};

#[test]
fn mtx_lib_errors_and_options_cover_all_variants() {
    let errs = [
        MtxError::DimensionMismatch("dim"),
        MtxError::InvalidParameter("param"),
        MtxError::NonFiniteInput("nan"),
        MtxError::SingularMatrix(2),
        MtxError::CapacityExceeded(5),
        MtxError::ParseError("bad"),
    ];
    for err in errs {
        assert_ne!(err.to_string(), "");
    }
    assert!(is_block_tridiagonal_decsol(DecsolOption::BcyclicDble as i32));
    assert!(!is_block_tridiagonal_decsol(DecsolOption::Lapack as i32));
    assert_eq!(decsol_option("lapack   "), (DecsolOption::Lapack as i32, 0));
    assert_eq!(
        decsol_option("bcyclic_dble"),
        (DecsolOption::BcyclicDble as i32, 0)
    );
    let _ = (
        SparseFormat::CompressedColumnSparse as i32,
        MatrixType::BlockTridiagDble as i32,
    );
}

#[test]
fn mtx_decsol_and_3point_jacobian_cover_complex_and_error_paths() {
    assert_eq!(lapack_work_sizes(4), (0, 0));
    assert_eq!(bcyclic_dble_work_sizes(3, 5), (0, 0));
    assert_eq!(tridiag_work_sizes(5), (16, 0));
    assert_eq!(tridiag_zwork_sizes(5), (21, 16, 0));
    let (lcd_dense, _, _) = lapack_zwork_sizes(3, 3, 3);
    let (lcd_band, _, _) = lapack_zwork_sizes(4, 1, 1);
    assert!(lcd_dense > 0 && lcd_band > 0);

    // Dense and banded lapack_decsol error and control flow
    let mut a_dense = vec![3.0, 0.5, 0.2, 4.0];
    let mut b_dense = vec![1.0, 2.0];
    let mut ip2 = vec![0_usize; 2];
    assert_eq!(lapack_decsol(0, 2, 2, &mut a_dense, 2, 2, &mut b_dense, &mut ip2).expect("dec"), 0);
    assert_eq!(lapack_decsol(1, 2, 2, &mut a_dense, 2, 2, &mut b_dense, &mut ip2).expect("sol"), 0);
    assert_eq!(lapack_decsol(2, 2, 2, &mut a_dense, 2, 2, &mut b_dense, &mut ip2).expect("free"), 0);
    assert_eq!(lapack_decsol(99, 2, 2, &mut a_dense, 2, 2, &mut b_dense, &mut ip2).expect("bad"), -1);
    assert!(lapack_decsol(0, 2, 1, &mut a_dense, 2, 2, &mut b_dense, &mut ip2).is_err());
    assert!(lapack_decsol(1, 2, 2, &mut a_dense, 2, 2, &mut [1.0], &mut ip2).is_err());
    assert!(lapack_decsol(0, 4, 4, &mut a_dense, 4, 4, &mut b_dense, &mut ip2).is_err());

    // Banded dgbtrf_col / dgbtrs_col_notrans errors + singular
    let mut ab = vec![0.0_f64; 4 * 3];
    let mut ip3 = [0_usize; 3];
    assert!(dgbtrf_col(3, 3, 1, 1, &mut ab, 2, &mut ip3).is_err());
    assert!(dgbtrs_col_notrans(3, 1, 1, 1, &ab, 2, &ip3, &mut [0.0; 3], 3).is_err());
    assert!(dgbtrs_col_notrans(3, 1, 1, 1, &ab, 4, &ip3, &mut [0.0; 3], 1).is_err());
    assert!(lapack_decsol(0, 3, 4, &mut ab, 1, 1, &mut [0.0; 3], &mut ip3).is_ok());

    // Complex dense/banded lapack_decsolc + errors (insufficient lcd returns -1)
    let mut ar = vec![4.0, 0.5, 0.2, 5.0];
    let mut ai = vec![1.0, 0.1, -0.2, 2.0];
    let mut br = vec![1.0, 2.0];
    let mut bi = vec![-0.5, 0.5];
    let mut cpar = vec![Cplx::new(0.0, 0.0); 16];
    assert_eq!(
        lapack_decsolc(0, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip2, 1, &mut cpar)
            .expect("small lcd"),
        -1
    );
    assert_eq!(
        lapack_decsolc(0, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip2, 12, &mut cpar)
            .expect("decc"),
        0
    );
    assert_eq!(
        lapack_decsolc(1, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip2, 12, &mut cpar)
            .expect("solc"),
        0
    );
    assert_eq!(
        lapack_decsolc(2, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip2, 12, &mut cpar)
            .expect("free"),
        0
    );
    assert_eq!(
        lapack_decsolc(99, 2, 2, &mut ar, &mut ai, 2, 2, &mut br, &mut bi, &mut ip2, 12, &mut cpar)
            .expect("bad op"),
        -1
    );
    assert!(lapack_decc(2, 2, &mut [0.0], &mut ai, &mut ip2, 12, &mut cpar).is_err());
    assert!(lapack_solc(2, 2, &ar, &ai, &mut [0.0], &mut bi, &ip2, 12, &mut cpar).is_err());
    assert!(lapack_decbc(2, 4, &mut [0.0; 8], &mut [0.0; 8], 1, 1, &mut ip2, 1, &mut cpar).is_ok());
    assert!(lapack_solbc(2, 4, &[0.0; 8], &[0.0; 8], 1, 1, &mut [0.0; 2], &mut [0.0; 2], &ip2, 1, &mut cpar).is_ok());

    // 3-point Jacobian copies + invalid dimensions
    let nvar = 2_usize;
    let nz = 3_usize;
    let ld_a = 7_usize;
    let idiag = 4_usize;
    let blk_sz = nvar * nvar;
    let em1 = vec![1.0_f64; blk_sz * nz];
    let e00 = vec![2.0_f64; blk_sz * nz];
    let ep1 = vec![3.0_f64; blk_sz * nz];
    let mut jac = vec![0.0_f64; ld_a * nvar * nz];
    copy_all_to_3point_jacobian(nvar, nz, ld_a, &mut jac, idiag, nz, &em1, &e00, &ep1)
        .expect("3pt jacobian");
    copy_one_to_3point_jacobian(nvar, nz, ld_a, &mut jac, idiag, 1, nz, &em1, &e00, &ep1)
        .expect("3pt eqn 1");
    assert!(copy_all_to_3point_jacobian(0, nz, ld_a, &mut jac, idiag, nz, &em1, &e00, &ep1).is_err());
    assert!(copy_all_to_3point_jacobian(nvar, nz, 1, &mut [0.0], idiag, nz, &em1, &e00, &ep1).is_err());
    assert!(copy_one_to_3point_jacobian(nvar, nz, ld_a, &mut jac, idiag, 0, nz, &em1, &e00, &ep1).is_err());
    assert!(copy_one_to_3point_jacobian(nvar, nz, ld_a, &mut jac, 1, 1, nz, &em1, &e00, &ep1).is_err());
}

#[test]
fn mtx_solve_and_lapack95_cover_pivots_errors_and_edge_cases() {
    // mtx_solve_unwired
    let mut a4 = [1.0, 2.0, 0.5, 0.1, 0.2, 5.0, -0.1, 0.3, 0.1, 0.2, 4.0, -0.2, 0.3, -0.1, 0.2, 6.0];
    let mut ip4 = [0_i32; 4];
    let mut b4 = [1.0, 2.0, 3.0, 4.0];
    assert_eq!(my_getf2_n4(&mut a4, &mut ip4).expect("n4"), 0);
    my_getrs1_n4(&a4, &ip4, &mut b4).expect("n4 solve");
    let mut a5 = [0.0_f64; 25];
    for i in 0..5 {
        a5[i * 5 + i] = 5.0 + i as f64;
    }
    a5[2] = 20.0; // force pivot swap on col 0
    let mut ip5 = [0_i32; 5];
    let mut b5 = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(my_getf2_n5(&mut a5, &mut ip5).expect("n5"), 0);
    my_getrs1_n5(&a5, &ip5, &mut b5).expect("n5 solve");

    solve_my_laswp(2, &mut b4, 2, 1, 2, &[2, 2], -1).expect("neg incx");
    assert!(solve_my_laswp(2, &mut b4, 1, 1, 2, &[1, 2], 1).is_err());
    let mut sing2 = [0.0_f64; 4];
    assert!(my_getf2_no_pivot(0, &mut sing2, 1).is_ok());
    assert_eq!(my_getf2_no_pivot(2, &mut sing2, 2).expect("sing"), 2);
    assert!(my_getrs_no_pivot(0, 1, &sing2, 1, &mut b4, 1).is_ok());
    assert!(my_getrs1_no_pivot(0, &sing2, 1, &mut b4, 1).is_ok());

    let mut qrm = [2.0, 1.0, 0.0, 3.0];
    let mut qrc = [0.0; 2];
    let mut qrd = [0.0; 2];
    let mut qrb = [1.0, 2.0];
    assert!(!qrdcmp(&mut qrm, 2, &mut qrc, &mut qrd).expect("qrdcmp"));
    qrsolv(&qrm, 2, &qrc, &qrd, &mut qrb).expect("qrsolv");
    assert!(qrdcmp(&mut qrm, 0, &mut qrc, &mut qrd).is_err());
    assert!(qrsolv(&qrm, 0, &qrc, &qrd, &mut qrb).is_err());

    let mut info = 0_i32;
    solve_my_getf2(0, &mut sing2, 1, &mut [], &mut info).expect("m=0");
    assert!(solve_my_getf2(2, &mut sing2, 3, &mut ip4, &mut info).is_err());
    assert_eq!(solve_my_getrs(2, 1, &a4, 2, &ip4, &mut [1.0; 2], 2).expect("getrs"), 0);
    assert_eq!(solve_my_getrs1(2, &a4, 2, &ip4, &mut [1.0; 2]).expect("getrs1"), 0);

    // my_lapack95_unwired
    let mut a4f = vec![0.0_f64; 16];
    for i in 0..4 {
        a4f[i * 4 + i] = 4.0 + i as f64;
    }
    a4f[3] = 30.0; // force row swap on col 0 -> last row
    let mut a5f = vec![0.0_f64; 25];
    for i in 0..5 {
        a5f[i * 5 + i] = 5.0 + i as f64;
    }
    a5f[4] = 40.0;
    assert_eq!(my_getf2_4_by_4(&mut a4f, 4, &mut ip4, 1e-300).expect("4x4"), 0);
    assert_eq!(my_getf2_5_by_5(&mut a5f, 5, &mut ip5, 1e-300).expect("5x5"), 0);
    my_laswp_4_by_1(&mut b4, 4, &ip4).expect("laswp4x1");
    my_laswp_5_by_1(&mut b5, 5, &ip5).expect("laswp5x1");
    let mut m4 = [1.0_f64; 16];
    let mut m5 = [1.0_f64; 25];
    my_laswp_4_by_4(&mut m4, 4, &ip4).expect("laswp4x4");
    my_laswp_5_by_5(&mut m5, 5, &ip5).expect("laswp5x4");
    my_getrs_4_by_1(&a4f, 4, &ip4, &mut b4, 4).expect("4x1");
    my_getrs_4_by_4(&a4f, 4, &ip4, &mut m4, 4).expect("4x4");
    my_getrs_5_by_1(&a5f, 5, &ip5, &mut b5, 5).expect("5x1");
    my_getrs_5_by_5(&a5f, 5, &ip5, &mut m5, 5).expect("5x5");
    let mut a3 = [4.0, 1.0, 0.0, 0.5, 5.0, 1.0, 0.0, 0.2, 6.0];
    let mut ip3 = [0_i32; 3];
    my_getf2(3, &mut a3, 3, &mut ip3, 1e-300, &mut info).expect("m=3");
    my_getf2_95(4, &mut a4f, 4, &mut ip4, 1e-300, &mut info).expect("95 f2");
    assert_eq!(my_getrs(3, 2, &a3, 3, &ip3, &mut [1.0; 6], 3).expect("getrs"), 0);
    assert_eq!(my_getrs_95(4, 1, &a4f, 4, &ip4, &mut b4, 4).expect("95 rs"), 0);
    assert!(my_getf2_4_by_4(&mut a4f, 2, &mut ip4, 1e-300).is_err());
    assert!(my_getf2_5_by_5(&mut a5f, 2, &mut ip5, 1e-300).is_err());
    my_laswp(2, &mut m4, 4, 1, 2, &ip4, -1).expect("neg");
    assert!(my_laswp(2, &mut m4, 2, 1, 4, &ip4, 1).is_err());

    let mut y2 = [0.0; 2];
    my_gemv(2, 2, &sing2, 2, &[1.0, 2.0], &mut y2).expect("gemv");
    my_gemv_p1(2, 2, &sing2, 2, &[1.0, 2.0], &mut y2).expect("gemv_p1");
    my_gemv_mv(2, 2, &sing2, 2, &[1.0, 2.0], &sing2, 2, &[1.0, 2.0], &mut y2).expect("mv");
    my_gemv_p_mv(2, 2, &sing2, 2, &[1.0, 2.0], &sing2, 2, &[1.0, 2.0], &mut y2).expect("p_mv");
    let mut c2 = [0.0; 4];
    my_gemm(2, 2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).expect("gemm");
    my_gemm0(2, 2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).expect("gemm0");
    my_gemm_p1(2, 2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).expect("gemm_p1");
    my_gemm0_p1(2, 2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).expect("gemm0_p1");
    my_gemm_plus_mm(2, 2, 2, &sing2, 2, &sing2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).expect("mm");
    assert!(my_gemm_plus_mm(2, 2, 2, &[0.0], 2, &sing2, 2, &sing2, 2, &sing2, 2, &mut c2, 2).is_err());
}

#[test]
fn mtx_support_equil_precond_rcond_dgbsvx_and_core_cover_edges() {
    crate::enter_dump_dir();

    // mtx_support_unwired HB error paths & sparse QP errors
    assert!(read_hbcode1("").is_err());
    assert!(read_hbcode1("t\nc\nRUA\n(1I2) (1I2) (1E10.3)\n").is_err());
    assert!(write_hbcode1(2, 2, 5, &[1.0], &[1], &[1, 2, 3]).is_err());
    assert!(mtx_write_hbcode1(2, 1, &[1.0], &[1], &[1, 2, 3]).is_ok());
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
        &mut [0.0; 6]
    )
    .is_ok());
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
        &mut [0.0; 4]
    )
    .is_err());
    assert!(do_dense_to_col_sparse_0_based_qp(2, 1, &[], 4, &mut [], &mut [], &mut [], false).is_err());
    assert!(dense_to_col_with_diag_0_based_qp(2, 2, &[1.0; 4], 1, &mut [0; 3], &mut [0; 1], &mut [spyres_math::Quad::from(0.0); 1]).is_err());

    // equil error + scaling branches
    let diag_scale = [1e8, 0.0, 0.0, 1e-8];
    let eq_both = dgeequ(2, &diag_scale).expect("dgeequ");
    let mut a_eq = diag_scale;
    let _ = dlaqge(2, &mut a_eq, &eq_both).expect("dlaqge");
    assert!(dgeequ(0, &[]).is_err());
    assert!(dlaqge(0, &mut [], &eq_both).is_err());
    let band_eq = [
        0.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        1e8, 1e-8, 1.0,
        0.0, 0.0, 0.0,
    ];
    let gbeq = dgbequ(3, 1, 1, &band_eq, 4).expect("dgbequ");
    let mut b_eq = band_eq;
    let _ = dlaqgb(3, 1, 1, &mut b_eq, 4, &gbeq).expect("dlaqgb");
    assert!(dgbequ(0, 1, 1, &band_eq, 4).is_err());
    assert!(dlaqgb(0, 1, 1, &mut b_eq, 4, &gbeq).is_err());
    assert!(solve_dense_equilibrated(0, &[], &[]).is_err());
    assert!(solve_banded_equilibrated(0, 1, 1, &[], 4, &[]).is_err());

    // dgbsvx + precond + mtx_rcond + fortran_io
    assert!(dgbsvx_banded_from_bands(0, 1, 1, &[], &[]).is_ok());
    assert!(dgbsvx_banded_from_bands(2, 1, 1, &[0.0; 6], &[1.0]).is_err());
    assert!(dgbsvx_banded_from_bands(2, 2, 1, &[0.0; 8], &[1.0, 2.0]).is_err());
    assert!(dgbsvx_banded(0, 1, 1, &[], 4, &[]).is_err());
    assert!(dgbsvx_banded(2, 1, 1, &[0.0; 8], 4, &[1.0]).is_err());
    assert!(dgbsvx_block_tridiagonal(0, 2, &[], &[], &[], &[]).is_ok());
    assert!(dgbsvx_block_tridiagonal(1, 2, &[0.0], &[], &[], &[]).is_err());
    assert!(compute_band_preconditioner(2, 1, 1, &[0.0], &mut [0.0; 2]).is_err());
    assert!(compute_block_preconditioner(0, 2, &[], &[], &[], &mut []).is_ok());
    assert!(compute_block_preconditioner(2, 1, &[], &[], &[], &mut [0.0; 2]).is_err());
    assert!(compute_block_left_preconditioner(0, 2, &[], &[], &[], &[], &mut []).is_ok());
    assert!(compute_block_left_preconditioner(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0; 2], &mut []).is_err());

    let mut r_cond = 0.0_f64;
    assert_eq!(mtx_rcond("T", 2, 2, &mut [2.0, 0.0, 0.0, 3.0], &mut [0; 2], &mut r_cond).expect("rcond T"), 0);
    assert!(mtx_rcond("N", 2, 1, &mut [1.0; 4], &mut [0; 2], &mut r_cond).is_err());
    assert!(mtx_rcond_banded("N", 2, 2, 1, 1, &mut [0.0; 2], 4, &mut [0; 2], &mut r_cond).is_err());
    assert!(fortran_write_record(99999, "unconnected").is_err());
    let dump_file = format!("{}/cov3c2_fortran_io.txt", env!("CARGO_TARGET_TMPDIR"));
    fortran_open(77, &dump_file).expect("open");
    fortran_write_record(77, "record line").expect("write");

    // bcyclic + bcyclic_mesa + block_tridiag + dense + band + sparse + block_io errors
    let nz_b = 5_usize;
    let nv = 2_usize;
    let lblk = vec![0.0_f64; nz_b * nv * nv];
    let mut dblk = vec![0.0_f64; nz_b * nv * nv];
    for k in 0..nz_b {
        dblk[k * 4] = 4.0 + k as f64;
        dblk[k * 4 + 3] = 5.0 + k as f64;
    }
    let ublk = vec![0.0_f64; nz_b * nv * nv];
    let rhs_b = vec![1.0_f64; nz_b * nv];
    for &equil_flag in &[false, true] {
        let opts = BcyclicDgesvxOptions {
            use_dgesvx: true,
            use_equilibration: equil_flag,
            report_min_rcond: true,
        };
        let fac = bcyclic_factor_with_options(nv, nz_b, &lblk, &dblk, &ublk, false, opts)
            .expect("bcyclic dgesvx");
        assert_eq!(fac.nvar(), nv);
        let mut sol = rhs_b.clone();
        bcyclic_solve(&fac, &mut sol, false).expect("bcyclic solve");
    }
    let fac0 = bcyclic_factor(nv, nz_b, &lblk, &dblk, &ublk, false).expect("bcyclic factor");
    assert!(bcyclic_solve(&fac0, &mut [0.0], false).is_err());
    assert!(solve_block_tridiag_bcyclic(nv, nz_b, &lblk, &dblk, &ublk, &[0.0], false).is_err());

    let mut odd = OddStorage::default();
    let mut lb_m = lblk.clone();
    let mut db_m = dblk.clone();
    let mut ub_m = ublk.clone();
    let mut ip_m = vec![0_i32; nv * nz_b];
    assert_eq!(mesa_bcyclic_factor(&mut odd, &mut lb_m, &mut db_m, &mut ub_m, &mut ip_m, nv, nz_b, true).expect("sparse"), -1);
    assert_eq!(mesa_bcyclic_factor(&mut odd, &mut lb_m, &mut db_m, &mut ub_m, &mut ip_m, nv, nz_b, false).expect("factor"), 0);
    let mut r_m = rhs_b.clone();
    mesa_bcyclic_solve(&odd, &lb_m, &db_m, &ub_m, &ip_m, &mut r_m, nv, nz_b, false).expect("solve");
    // Larger nz triggers OddStorage::clear_storage
    let mut lb8 = vec![0.0; 10 * 4];
    let mut db8 = vec![4.0; 10 * 4];
    for k in 0..10 {
        db8[k * 4 + 1] = 0.0;
        db8[k * 4 + 2] = 0.0;
    }
    let mut ub8 = vec![0.0; 10 * 4];
    let mut ip8 = vec![0_i32; 20];
    assert_eq!(mesa_bcyclic_factor(&mut odd, &mut lb8, &mut db8, &mut ub8, &mut ip8, 2, 10, false).expect("resize"), 0);
    let _ = bcyclic_dble_decsolblk(2, &mut odd, nv, nz_b, &mut lb_m, &mut db_m, &mut ub_m, &mut r_m, &mut ip_m);
    let _ = bcyclic_dble_decsolblk(99, &mut odd, nv, nz_b, &mut lb_m, &mut db_m, &mut ub_m, &mut r_m, &mut ip_m);

    // Dimension errors on block_tridiag, dense, dense_ops, band, sparse, block_io
    assert!(block_dble_mv(0, 2, &[], &[], &[], &[], &mut []).is_ok());
    assert!(block_dble_mv(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0], &mut []).is_err());
    assert!(lu_factored_block_dble_mv(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0], &[], &mut []).is_err());
    assert!(block_multiply_xa(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0], &mut []).is_err());
    assert!(block_thomas_factor(2, 1, &[0.0; 4], &mut [0.0; 4], &mut [0.0; 4], &mut []).is_err());
    assert!(block_thomas_solve(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0], &mut []).is_err());
    assert!(solve_block_tridiagonal(2, 1, &[0.0; 4], &[0.0; 4], &[0.0; 4], &[0.0]).is_err());
    assert!(clip_block(2, 1.0, &mut [0.0]).is_err());
    assert!(clip_blocks(0, 1.0, &mut [], &mut [], &mut []).is_ok());
    assert!(clip_blocks(2, 1.0, &mut [0.0], &mut [], &mut []).is_err());
    assert!(parse_block_tridiagonal_text("").is_err());
    assert!(parse_block_tridiagonal_text("0 2").is_err());

    assert!(dgetrf(0, &mut [], &mut []).is_err());
    assert!(dgetrs_trans(false, 0, &[], &[], &mut []).is_err());
    assert!(dgetrs_multi(0, 1, &[], &[], &mut []).is_err());
    assert!(solve_dense(0, &[], &[]).is_err());
    assert!(solve_dense_multi(0, 1, &[], &[]).is_err());
    assert!(rcond_dense(0, &[], &[], &[]).is_err());
    assert!(solve_dense_dual::<2>(2, &[], &[]).is_err());
    assert!(multiply_xa(2, &[], &[], &mut []).is_err());
    assert!(multiply_xa_plus_c(2, &[], &[], &[], &mut []).is_err());
    assert!(lu_factored_square_mv(2, &[], &[], &[], &mut []).is_err());
    assert!(lu_factored_square_mm(2, &[], &[], &[], &mut []).is_err());

    assert!(dense_to_band(0, 1, &[], 1, 1, &mut [], 4).is_err());
    assert!(band_to_dense(0, 1, 1, &[], 4, 1, &mut []).is_err());
    assert!(band_multiply_xa(0, 1, 1, &[], 4, &[], &mut []).is_ok());
    assert!(band_multiply_xa(2, 1, 1, &[0.0; 8], 4, &[0.0], &mut []).is_err());
    assert!(dgbtrf(0, 1, 1, &mut [], 4, &mut []).is_err());
    assert!(dgbtrs_trans(false, 0, 1, 1, &[], 4, &[], &mut []).is_err());
    assert!(solve_banded(0, 1, 1, &[], 4, &[]).is_err());
    assert!(rcond_banded(0, 1, 1, &[], &[], 4, &[]).is_err());

    let mut d_out = vec![0.0; 4];
    assert_eq!(row_sparse_0_based_to_dense(2, 2, &mut d_out, 1, &[0, 0, 1], &[5], &[1.0]).unwrap(), 1);
    assert!(row_sparse_0_based_to_dense(2, 2, &mut d_out, 1, &[0, 0, 1], &[1], &[1.0]).is_err());
    assert!(row_sparse_0_based_to_dense(2, 2, &mut d_out, 1, &[0, 0], &[1], &[1.0]).is_err());
    assert_eq!(row_sparse_0_based_to_dense(2, 2, &mut d_out, 2, &[0, 1, 2, 2], &[0, 2], &[3.0]).unwrap(), 0);
    assert!(dense_to_row_0_based(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut []).is_err());
    assert!(dense_to_col_0_based(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut []).is_err());
    assert!(dense_to_row_sparse(2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut []).is_err());
    assert!(dense_to_sparse_fortran(2, 1, 1, &[1.0; 4], 4, &mut [], &mut [], &mut [], true).is_err());
    assert!(dense_to_sparse_with_diag(SparseFormat::CompressedRowSparse, 2, 1, &[1.0; 4], 4, &mut [], &mut [], &mut []).is_err());
    assert!(row_sparse_to_dense(2, 2, &mut d_out, 1, &[1, 2], &[1], &[1.0]).is_err());
    assert!(col_sparse_0_based_to_dense(2, 2, &mut d_out, 1, &[0, 1], &[0], &[1.0]).is_err());
    let _ = find_loc_in_sparse(SparseFormat::CompressedRowSparse0Based, 2, 1, &[0, 1, 1], &[0], 1, 1, None);
    let _ = find_loc_in_column_0_based_fortran(2, 1, &[0, 1, 1], &[0], 1, 1, 0);
    let _ = find_loc_in_sparse_fortran(2, 1, 1, &[1, 2, 2], &[1], 1, 1, 0);
    assert!(band_to_col_sparse_with_diag(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut []).is_err());
    assert!(band_to_column_sparse(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut []).is_err());
    assert_eq!(band_to_column_sparse_fortran(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut [], false).unwrap(), (None, -1));
    assert!(band_to_column_sparse_fortran(3, 1, 1, &[], 2, 0, &mut [], &mut [], &mut [], false).is_err());
    assert!(band_to_row_sparse(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut []).is_err());
    assert!(band_to_row_sparse_with_diag(2, 1, 1, &[], 4, 0, &mut [], &mut [], &mut []).is_err());
    assert!(column_sparse_to_band(2, 1, 1, &mut [], 4, 0, &[], &[], &[]).is_err());
    assert!(row_sparse_to_band(2, 1, 1, &mut [], 4, 0, &[], &[], &[]).is_err());

    let ab_band = [1.0; 9];
    let mut ptr = vec![0usize; 4];
    let mut ind = vec![0usize; 9];
    let mut val = vec![0.0; 9];
    let (nz_opt, ierr) = band_to_column_sparse_fortran(3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val, true).unwrap();
    assert_eq!(ierr, 0);
    let nz = nz_opt.unwrap();
    let mut ab_rec = vec![0.0; 9];
    assert_eq!(column_sparse_to_band(3, 1, 1, &mut ab_rec, 3, nz, &ptr, &ind, &val).unwrap(), 0);
    let nz_r = band_to_row_sparse(3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val).unwrap();
    assert!(nz_r > 0);
    let nz_rd = band_to_row_sparse_with_diag(3, 1, 1, &ab_band, 3, 9, &mut ptr, &mut ind, &mut val).unwrap();
    assert_eq!(row_sparse_to_band(3, 1, 1, &mut ab_rec, 3, nz_rd, &ptr, &ind, &val).unwrap(), 0);
    assert_eq!(row_sparse_to_band(3, 1, 1, &mut ab_rec, 3, 1, &[1, 2, 2, 2], &[3], &[1.0]).unwrap(), 3);
    assert!(row_sparse_to_band(3, 1, 1, &mut ab_rec, 3, 1, &[0, 1, 1, 1], &[1], &[1.0]).is_err());
}
