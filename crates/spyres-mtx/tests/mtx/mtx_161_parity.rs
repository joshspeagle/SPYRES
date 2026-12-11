// SPDX-License-Identifier: GPL-3.0-or-later
//! Standalone zero-`$MESA_DIR` MESA `26.4.1` parity tests for issue #161.
//!
//! Covers:
//! - Hardcoded 0-ULP verification of all 22 `mtx` module-hex outputs
//! - Banded transpose solver (`dgbtrs_trans`) and Hager 1-norm `rcond_banded`
//! - Matrix preconditioners (`pre_conditioners.f90`) and `dgbsvx_*` wrappers
//!   (`DGBSVX_wrapper.f90`, including bounded lower-band loop)
//! - LAPACK dense/banded equilibration (`dgeequ`, `dlaqge`, `dgbequ`, `dlaqgb`)
//! - Reusable `bcyclic_factor` / `bcyclic_solve` (`bcyclic.f90`) 0-ULP parity
//! - Harwell-Boeing malformed input bounds, sparse `usize::MAX` hint,
//!   and `check_blocks` overflow guard
//! - Reference `DGEEV` (`spyres_mtx::lapack::eig::dgeev`) on the branches
//!   the RSP oracle does not reach: norm scaling for `ANRM > BIGNUM` and
//!   `ANRM < SMLNUM`, balancing of extreme couplings, and `DTREVC3`'s
//!   overflow-guarded back-substitution

#![forbid(unsafe_code)]
#![allow(
    clippy::approx_constant,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal
)]

use spyres_math::{with_numerics_mode, NumericsMode};
use spyres_mtx::bcyclic::{bcyclic_factor_with_options, BcyclicDgesvxOptions};
use spyres_mtx::lapack::eig::dgeev;
use spyres_mtx::{
    bcyclic_factor, bcyclic_solve, block_dble_mv, compute_band_preconditioner,
    compute_block_left_preconditioner, compute_block_preconditioner,
    dense_to_band, dgbequ, dgbsvx_banded, dgbsvx_banded_from_bands,
    dgbsvx_block_tridiagonal, dgbtrf, dgbtrs, dgbtrs_trans, dgeequ, dgetrf,
    dgetrs, dgetrs_multi, dgetrs_trans, find_loc_in_sparse, multiply_xa,
    parse_block_tridiagonal_text, rcond_banded, rcond_dense,
    solve_banded_equilibrated, solve_block_tridiag_bcyclic,
    solve_block_tridiagonal, solve_dense_equilibrated,
    write_block_tridiagonal_text, Equilibration, MtxError, SparseFormat,
};

fn transpose_square(n: usize, a: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            out[j * n + i] = a[i * n + j];
        }
    }
    out
}

#[test]
fn standalone_zero_mesa_dir_22_module_hex_zero_ulp() {
    with_numerics_mode(NumericsMode::Strict, || {
        // 1. `test_square1` (`mtx/test/src/test_square.f90:140-171`, 4 values).
        {
            const N: usize = 4;
            let mut a = [
                1.80_f64, 2.88, 2.05, 0.00, //
                5.25, -2.95, -0.95, -3.80, //
                0.00, 0.00, -2.90, -1.04, //
                -1.11, 0.00, -0.59, 0.80, //
            ];
            let b_init = [4.35_f64, 5.05, 3.04, -2.05];
            let mut b_multi = b_init;
            let mut b_single = b_init;
            let mut ipiv = [0_usize; N];
            dgetrf(N, &mut a, &mut ipiv).expect("dgetrf");
            dgetrs_multi(N, 1, &a, &ipiv, &mut b_multi).expect("dgetrs_multi");
            dgetrs(N, &a, &ipiv, &mut b_single).expect("dgetrs");
            let want: [u64; 4] = [
                0xbfc4c177092c02bd,
                0x3ffa39e584f7db24,
                0xbfa3b045d1de547c,
                0xc00686dbba29edb4,
            ];
            for i in 0..N {
                assert_eq!(b_single[i].to_bits(), want[i]);
                assert_eq!(b_multi[i].to_bits(), want[i]);
            }
        }

        // 2. `test_square2` (`mtx/test/src/test_square.f90:95-138`, 6 values).
        {
            const N: usize = 3;
            let mut a1 = [
                3.14_f64, 7.50, 0.00, //
                4.10, 3.20, 0.30, //
                0.00, 1.00, 4.10, //
            ];
            let mut b1 = [1.0_f64, 2.0, 3.0];
            let mut ipiv1 = [0_usize; N];
            dgetrf(N, &mut a1, &mut ipiv1).expect("dgetrf a1");
            dgetrs(N, &a1, &ipiv1, &mut b1).expect("dgetrs b1");
            let want1: [u64; 3] =
                [0x3fdf44e36b892df7, 0xbfb23b62e955aff7, 0x3fe7f871d848db38];
            for i in 0..N {
                assert_eq!(b1[i].to_bits(), want1[i]);
            }

            let mut a2 = [
                4.70_f64, 6.20, 0.00, //
                3.20, 0.00, 0.31, //
                0.00, 3.10, 0.00, //
            ];
            let mut b2 = [1.1_f64, 2.1, 3.1];
            let mut ipiv2 = [0_usize; N];
            dgetrf(N, &mut a2, &mut ipiv2).expect("dgetrf a2");
            dgetrs(N, &a2, &ipiv2, &mut b2).expect("dgetrs b2");
            let want2: [u64; 3] =
                [0xbff15c9882b93105, 0x3ff0000000000000, 0x4031f9acb76f3867];
            for i in 0..N {
                assert_eq!(b2[i].to_bits(), want2[i]);
            }
        }

        // 3. `test_square_inv` (`mtx/test/src/test_square.f90:36-93`, 12 values).
        {
            const N: usize = 3;
            let a1_init = [
                3.14_f64, 7.50, 0.00, //
                4.10, 3.20, 0.30, //
                0.00, 1.00, 4.10, //
            ];
            let mut a1 = a1_init;
            let b1 = [1.0_f64, 2.0, 3.0];
            let mut x1 = b1;
            let mut ipiv1 = [0_usize; N];
            dgetrf(N, &mut a1, &mut ipiv1).expect("dgetrf inv1");
            dgetrs(N, &a1, &ipiv1, &mut x1).expect("dgetrs inv1");
            let a1_t = transpose_square(N, &a1_init);
            let mut prod1 = [0.0_f64; N];
            multiply_xa(N, &a1_t, &x1, &mut prod1).expect("multiply_xa inv1");
            let want_b1: [u64; 3] =
                [0x3ff0000000000000, 0x4000000000000000, 0x4008000000000000];
            let want_prod1: [u64; 3] =
                [0x3ff0000000000000, 0x4000000000000000, 0x4007ffffffffffff];
            for i in 0..N {
                assert_eq!(b1[i].to_bits(), want_b1[i]);
                assert_eq!(prod1[i].to_bits(), want_prod1[i]);
            }

            let a2_init = [
                0.00_f64, 3.10, 0.00, //
                4.70, 6.20, 0.00, //
                3.20, 0.00, 0.31, //
            ];
            let mut a2 = a2_init;
            let b2 = [1.1_f64, 2.1, 3.1];
            let mut x2 = b2;
            let mut ipiv2 = [0_usize; N];
            dgetrf(N, &mut a2, &mut ipiv2).expect("dgetrf inv2");
            dgetrs(N, &a2, &ipiv2, &mut x2).expect("dgetrs inv2");
            let a2_t = transpose_square(N, &a2_init);
            let mut prod2 = [0.0_f64; N];
            multiply_xa(N, &a2_t, &x2, &mut prod2).expect("multiply_xa inv2");
            let want_b2: [u64; 3] =
                [0x3ff199999999999a, 0x4000cccccccccccd, 0x4008cccccccccccd];
            for i in 0..N {
                assert_eq!(b2[i].to_bits(), want_b2[i]);
                assert_eq!(prod2[i].to_bits(), want_b2[i]);
            }
        }
    });
}

#[test]
fn dgbtrs_trans_solves_banded_transpose_with_pivoting() {
    const N: usize = 5;
    const KL: usize = 1;
    const KU: usize = 2;
    const LDAB: usize = 2 * KL + KU + 1;
    // Large subdiagonals at (1,0) and (2,1) force actual partial pivoting.
    let a_dense = [
        2.0, -1.0, 0.5, 0.0, 0.0, //
        10.0, 3.0, -2.0, 1.2, 0.0, //
        0.0, 12.0, 2.5, -0.5, 2.5, //
        0.0, 0.0, -4.0, 7.0, 1.0, //
        0.0, 0.0, 0.0, 2.0, 8.0, //
    ];
    let mut ab = vec![0.0_f64; LDAB * N];
    dense_to_band(N, N, &a_dense, KL, KU, &mut ab, LDAB)
        .expect("dense_to_band");
    let mut lu_band = ab.clone();
    let mut ipiv_band = vec![0_usize; N];
    dgbtrf(N, KL, KU, &mut lu_band, LDAB, &mut ipiv_band).expect("dgbtrf");
    assert_ne!(ipiv_band[0], 0, "test expects pivoting on column 0");
    assert_ne!(ipiv_band[1], 1, "test expects pivoting on column 1");

    let mut lu_dense = a_dense.to_vec();
    let mut ipiv_dense = vec![0_usize; N];
    dgetrf(N, &mut lu_dense, &mut ipiv_dense).expect("dgetrf");

    let rhs = [1.0, -2.5, 3.25, 0.5, -4.0];

    let mut x_fwd_a = rhs;
    let mut x_fwd_b = rhs;
    dgbtrs(N, KL, KU, &lu_band, LDAB, &ipiv_band, &mut x_fwd_a)
        .expect("dgbtrs");
    dgbtrs_trans(false, N, KL, KU, &lu_band, LDAB, &ipiv_band, &mut x_fwd_b)
        .expect("dgbtrs_trans(false)");
    for i in 0..N {
        assert_eq!(x_fwd_a[i].to_bits(), x_fwd_b[i].to_bits());
    }

    let mut x_trans_band = rhs;
    let mut x_trans_dense = rhs;
    dgbtrs_trans(
        true,
        N,
        KL,
        KU,
        &lu_band,
        LDAB,
        &ipiv_band,
        &mut x_trans_band,
    )
    .expect("dgbtrs_trans(true)");
    dgetrs_trans(true, N, &lu_dense, &ipiv_dense, &mut x_trans_dense)
        .expect("dgetrs_trans(true)");

    for i in 0..N {
        assert!(
            (x_trans_band[i] - x_trans_dense[i]).abs() < 1e-13,
            "transpose solve mismatch at {i}: {} vs {}",
            x_trans_band[i],
            x_trans_dense[i]
        );
        let mut at_x_i = 0.0;
        for row in 0..N {
            at_x_i += a_dense[row * N + i] * x_trans_band[row];
        }
        assert!(
            (at_x_i - rhs[i]).abs() < 1e-12,
            "A^T x residual mismatch at {i}: got {at_x_i}, want {}",
            rhs[i]
        );
    }

    // Trailing slack beyond `ldab * n` must be ignored during banded solve.
    let mut lu_with_slack = lu_band.clone();
    lu_with_slack.push(f64::NAN);
    let mut x_slack = rhs;
    dgbtrs(N, KL, KU, &lu_with_slack, LDAB, &ipiv_band, &mut x_slack)
        .expect("slack past ldab * n should be ignored");

    // Out-of-bounds pivot must error cleanly without mutating.
    let mut bad_ipiv = ipiv_band;
    bad_ipiv[N - 1] = N;
    let mut x_bad = rhs;
    let err =
        dgbtrs_trans(true, N, KL, KU, &lu_band, LDAB, &bad_ipiv, &mut x_bad)
            .unwrap_err();
    assert!(matches!(err, MtxError::InvalidParameter(_)));
    assert_eq!(x_bad, rhs);
}

#[test]
fn rcond_banded_and_dense_hager_parity_and_validation() {
    // Upper bidiagonal 4x4 matrix where ||A||_1 = 11, ||A^-1||_1 = 1111, so
    // exact rcond_1 = 1 / 12221; single-shot [1/n; n] misses the worst column.
    const N: usize = 4;
    const KL: usize = 0;
    const KU: usize = 1;
    const LDAB: usize = 2 * KL + KU + 1;
    #[rustfmt::skip]
    let a_dense = [
        1.0, 10.0,  0.0,  0.0,
        0.0,  1.0, 10.0,  0.0,
        0.0,  0.0,  1.0, 10.0,
        0.0,  0.0,  0.0,  1.0,
    ];
    let mut ab = vec![0.0_f64; LDAB * N];
    dense_to_band(N, N, &a_dense, KL, KU, &mut ab, LDAB).unwrap();
    let mut lu_band = ab.clone();
    let mut ipiv_band = vec![0_usize; N];
    dgbtrf(N, KL, KU, &mut lu_band, LDAB, &mut ipiv_band).unwrap();

    let mut lu_dense = a_dense.to_vec();
    let mut ipiv_dense = vec![0_usize; N];
    dgetrf(N, &mut lu_dense, &mut ipiv_dense).unwrap();

    let rc_band =
        rcond_banded(N, KL, KU, &ab, &lu_band, LDAB, &ipiv_band).unwrap();
    let rc_dense = rcond_dense(N, &a_dense, &lu_dense, &ipiv_dense).unwrap();
    let exact_rcond = 1.0 / (11.0 * 1111.0);
    assert!(
        (rc_band - exact_rcond).abs() < 1e-14,
        "expected exact Hager rcond {exact_rcond}, got {rc_band}"
    );
    assert!((rc_band - rc_dense).abs() < 1e-15);

    // SPYRES regression snapshots (#1213, #1326, #146):
    // - Unfactored `ab`/`a_mat` NaN propagates through `anorm` (`dlangb.f:183` / `dlange`).
    // - Factored-NaN or singular LU returns an explicit error in `hager_rcond_1norm`
    //   instead of `Ok(0.0)` because upstream `mtx/public/mtx_rcond.dek:26,60`
    //   leaves `rcond` unset (#1326).
    let mut ab_nan = ab.clone();
    ab_nan[LDAB * N - 1] = f64::NAN;
    let rc_ab_nan =
        rcond_banded(N, KL, KU, &ab_nan, &lu_band, LDAB, &ipiv_band)
            .expect("rcond_banded propagates IEEE NaN from ab");
    assert_eq!(rc_ab_nan.to_bits(), 0x7FF8_0000_0000_0000);
    let mut lu_band_nan = ab_nan.clone();
    let mut ipiv_nan = vec![0_usize; N];
    dgbtrf(N, KL, KU, &mut lu_band_nan, LDAB, &mut ipiv_nan).unwrap();
    assert!(matches!(
        rcond_banded(N, KL, KU, &ab_nan, &lu_band_nan, LDAB, &ipiv_nan),
        Err(MtxError::NonFiniteInput(_))
    ));
    let mut lu_band_sing = lu_band.clone();
    lu_band_sing[(LDAB - 1 - KL) * N] = 0.0;
    assert_eq!(
        rcond_banded(N, KL, KU, &ab, &lu_band_sing, LDAB, &ipiv_band),
        Err(MtxError::SingularMatrix(0))
    );

    let mut dense_nan = a_dense;
    dense_nan[0] = f64::NAN;
    let rc_dense_nan = rcond_dense(N, &dense_nan, &lu_dense, &ipiv_dense)
        .expect("rcond_dense propagates IEEE NaN from a_mat");
    assert_eq!(rc_dense_nan.to_bits(), 0x7FF8_0000_0000_0000);
    let mut lu_dense_nan = dense_nan.to_vec();
    dgetrf(N, &mut lu_dense_nan, &mut ipiv_nan).unwrap();
    assert!(matches!(
        rcond_dense(N, &dense_nan, &lu_dense_nan, &ipiv_nan),
        Err(MtxError::NonFiniteInput(_))
    ));
    let mut lu_dense_sing = lu_dense.clone();
    lu_dense_sing[0] = 0.0;
    assert_eq!(
        rcond_dense(N, &a_dense, &lu_dense_sing, &ipiv_dense),
        Err(MtxError::SingularMatrix(0))
    );
}

#[test]
fn preconditioners_and_dgbsvx_wrappers_match_upstream() {
    // 4x4 left-aligned banded system with kl = 2: the preconditioner is
    // computed, and dgbsvx_banded_from_bands returns the #695 error because
    // upstream DGBSVX_wrapper.f90:86-87 reads out of bounds for kl >= 2.
    const N: usize = 4;
    const KL: usize = 2;
    const KU: usize = 1;
    crate::enter_dump_dir();
    let s0 = 1e-18;
    let s1 = 1.0;
    let s2 = 1e18;
    let s3 = 1e-12;
    let row_scales = [s0, s1, s2, s3];
    // Original matrix rows before scaling:
    // row 0: [ 4.0, -1.0,  0.0,  0.0]
    // row 1: [-1.0,  5.0, -1.0,  0.0]
    // row 2: [ 0.5, -1.0,  6.0, -1.5]
    // row 3: [ 0.0,  0.4, -0.8,  4.5]
    #[rustfmt::skip]
    let bands = [
        // u1 (superdiag 1, cols 0..3): (0,1), (1,2), (2,3), pad
        -s0, -s1, -1.5 * s2, 0.0,
        // diag (cols 0..4)
         4.0 * s0,  5.0 * s1,  6.0 * s2, 4.5 * s3,
        // l1 (subdiag 1, cols 0..3): (1,0), (2,1), (3,2), pad
        -s1, -s2, -0.8 * s3, 0.0,
        // l2 (subdiag 2, cols 0..2): (2,0), (3,1), pad, pad
         0.5 * s2,  0.4 * s3, 0.0, 0.0,
    ];
    let mut pc = vec![0.0_f64; N];
    compute_band_preconditioner(N, KL, KU, &bands, &mut pc).unwrap();
    assert!((pc[0] - 4.0 * s0).abs() <= 1e-32);
    assert!((pc[1] - 5.0 * s1).abs() <= 1e-15);
    assert!((pc[2] - 6.0 * s2).abs() / (6.0 * s2) <= 1e-15);
    assert!((pc[3] - 4.5 * s3).abs() <= 1e-27);

    let x_true = [1.25, -0.75, 2.5, -1.5];
    #[rustfmt::skip]
    let a_full = [
         4.0 * s0, -s0,       0.0,       0.0,
        -s1,        5.0 * s1, -s1,       0.0,
         0.5 * s2, -s2,       6.0 * s2, -1.5 * s2,
         0.0,       0.4 * s3, -0.8 * s3,  4.5 * s3,
    ];
    let mut rhs = [0.0_f64; N];
    for r in 0..N {
        rhs[r] = (0..N).map(|c| a_full[r * N + c] * x_true[c]).sum::<f64>();
    }

    match dgbsvx_banded_from_bands(N, KL, KU, &bands, &rhs) {
        Err(MtxError::InvalidParameter(msg)) => {
            assert!(msg.contains("#695"), "{msg}");
        }
        other => panic!("kl = 2 must return the #695 error, got {other:?}"),
    }

    let ldab: usize = 2 * KL + KU + 1;
    let mut ab = vec![0.0_f64; ldab * N];
    dense_to_band(N, N, &a_full, KL, KU, &mut ab, ldab).unwrap();
    let sol_ab = dgbsvx_banded(N, KL, KU, &ab, ldab, &rhs).expect("dgbsvx_ab");
    for i in 0..N {
        assert!((sol_ab.x[i] - x_true[i]).abs() < 1e-12);
        assert_eq!(
            sol_ab.row_scale[i],
            row_scales[i] * [4.0, 5.0, 6.0, 4.5][i]
        );
    }

    // Block-tridiagonal preconditioner & two-sided `dgbsvx_block_tridiagonal`.
    let nvar = 2_usize;
    let nz = 3_usize;
    let blk_sz = nvar * nvar;
    let lblk = vec![
        0.0, 0.0, 0.0, 0.0, // row 0 unused
        0.5e-10, -0.2, 0.1e10, 0.4, // row 1
        -0.3, 0.2e-10, 0.4e10, -0.5, // row 2
    ];
    let dblk = vec![
        4.0e-10, 1.0, -0.5e10, 5.0, // row 0
        3.5e-10, -0.4, 0.3e10, 6.0, // row 1
        5.0e-10, 0.7, -0.2e10, 4.5, // row 2
    ];
    let ublk = vec![
        0.2e-10, 0.3, 0.1e10, -0.2, // row 0
        -0.1e-10, 0.6, -0.2e10, 0.5, // row 1
        0.0, 0.0, 0.0, 0.0, // row 2 unused
    ];
    let mut right_pc = vec![0.0_f64; nz * nvar];
    compute_block_preconditioner(nvar, nz, &lblk, &dblk, &ublk, &mut right_pc)
        .unwrap();
    let mut left_pc = vec![0.0_f64; nz * nvar];
    compute_block_left_preconditioner(
        nvar,
        nz,
        &lblk,
        &dblk,
        &ublk,
        &right_pc,
        &mut left_pc,
    )
    .unwrap();
    assert!(right_pc.iter().all(|&v| v > 0.0));
    assert!(left_pc.iter().all(|&v| v > 0.0));
    assert_eq!(lblk.len(), nz * blk_sz);

    let x_blk_true = [1.0, -2.0, 0.5, 1.5, -0.75, 2.25];
    let mut b_blk = vec![0.0_f64; nz * nvar];
    block_dble_mv(nvar, nz, &lblk, &dblk, &ublk, &x_blk_true, &mut b_blk)
        .unwrap();

    let sol_blk =
        dgbsvx_block_tridiagonal(nvar, nz, &lblk, &dblk, &ublk, &b_blk)
            .expect("dgbsvx_block_tridiagonal");
    for i in 0..(nz * nvar) {
        assert!(
            (sol_blk.x[i] - x_blk_true[i]).abs() < 1e-10,
            "block pc solve mismatch at {i}: {} vs {}",
            sol_blk.x[i],
            x_blk_true[i]
        );
    }
    assert!(sol_blk.rcond > 0.01);
}

#[test]
fn equilibration_dgeequ_dgbequ_and_extreme_scale_solves() {
    // Exact powers of two (`2^80` and `2^-80`) create extreme ~10^48 dynamic
    // range across rows and columns while keeping exact IEEE-754 representation.
    let big = f64::from_bits(0x44f0000000000000); // 2^80
    let small = f64::from_bits(0x3af0000000000000); // 2^-80
    let inv_small = big;
    #[rustfmt::skip]
    let a = [
        4.0 * big, -big,        2.0 * big * inv_small,
        small,      5.0 * small, -1.0,
        0.5,       -2.0,        6.0 * inv_small,
    ];
    let x_true = [1.5_f64, -2.25, 0.75 * small];
    let b: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| a[i * 3 + j] * x_true[j]).sum())
        .collect();

    let eq = dgeequ(3, &a).expect("dgeequ");
    assert_eq!(eq.equed, Equilibration::Both);
    let sol =
        solve_dense_equilibrated(3, &a, &b).expect("solve_dense_equilibrated");
    for i in 0..3 {
        let tol = 1e-12 * x_true[i].abs().max(1e-30);
        assert!(
            (sol.x[i] - x_true[i]).abs() <= tol,
            "equilibrated dense mismatch at {i}: got {}, want {}",
            sol.x[i],
            x_true[i]
        );
    }
    assert!(sol.rcond > 0.05);

    // Banded tridiagonal equilibration (kl = 1, ku = 1), balanced RHS scales.
    #[rustfmt::skip]
    let a_band = [
        4.0 * big, -big,        0.0,
        small,      5.0 * small, -small * small,
        0.0,       -2.0,        6.0 * small,
    ];
    let x_band_true = [1.5_f64, -2.25, 0.75 * big];
    let b_band: Vec<f64> = (0..3)
        .map(|i| (0..3).map(|j| a_band[i * 3 + j] * x_band_true[j]).sum())
        .collect();
    let ldab = 4_usize;
    let mut ab = vec![0.0_f64; ldab * 3];
    dense_to_band(3, 3, &a_band, 1, 1, &mut ab, ldab).unwrap();
    let eq_b = dgbequ(3, 1, 1, &ab, ldab).expect("dgbequ");
    assert_eq!(eq_b.equed, Equilibration::Both);
    let sol_b = solve_banded_equilibrated(3, 1, 1, &ab, ldab, &b_band)
        .expect("solve_banded_equilibrated");
    for i in 0..3 {
        let tol = 1e-12 * x_band_true[i].abs().max(1e-30);
        assert!(
            (sol_b.x[i] - x_band_true[i]).abs() <= tol,
            "equilibrated band mismatch at {i}: got {}, want {}",
            sol_b.x[i],
            x_band_true[i]
        );
    }

    // Zero row returns Equilibration::None and SingularMatrix during solve.
    let a_zero_row = [1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 3.0];
    let eq_zero = dgeequ(3, &a_zero_row).unwrap();
    assert_eq!(eq_zero.equed, Equilibration::None);
    assert!(matches!(
        solve_dense_equilibrated(3, &a_zero_row, &[1.0, 0.0, 2.0]),
        Err(MtxError::SingularMatrix(_))
    ));
}

#[test]
fn bcyclic_factor_and_solve_zero_ulp_vs_oneshot_and_multi_rhs() {
    let nvar = 3_usize;
    let blk_sz = nvar * nvar;
    for &nz in &[1_usize, 2, 5, 7, 16, 35] {
        let mut lblk = vec![0.0_f64; nz * blk_sz];
        let mut dblk = vec![0.0_f64; nz * blk_sz];
        let mut ublk = vec![0.0_f64; nz * blk_sz];
        let mut rhs1 = vec![0.0_f64; nz * nvar];
        let mut rhs2 = vec![0.0_f64; nz * nvar];

        for k in 0..nz {
            let kf = (k + 1) as f64;
            for r in 0..nvar {
                rhs1[k * nvar + r] =
                    ((k * 3 + r + 1) as f64) * 0.37 - 0.11 * kf;
                rhs2[k * nvar + r] =
                    ((nz - k + r) as f64) * -0.23 + 0.5 * ((r + 1) as f64);
                for c in 0..nvar {
                    let off = k * blk_sz + r * nvar + c;
                    let diag_shift = if r == c { 8.0 + 0.1 * kf } else { 0.0 };
                    dblk[off] = diag_shift + 0.25 * ((r + 1) as f64)
                        - 0.15 * ((c + 1) as f64);
                    if k > 0 {
                        lblk[off] = if r == c {
                            -0.8
                        } else {
                            0.05 * ((r + c) as f64)
                        };
                    }
                    if k + 1 < nz {
                        ublk[off] = if r == c {
                            -0.6
                        } else {
                            -0.04 * ((r + 1) as f64)
                        };
                    }
                }
            }
        }

        for &parallel in &[false, true] {
            let factor =
                bcyclic_factor(nvar, nz, &lblk, &dblk, &ublk, parallel)
                    .expect("bcyclic_factor");
            assert_eq!(factor.nvar(), nvar);
            assert_eq!(factor.nz(), nz);

            let mut x1 = rhs1.clone();
            bcyclic_solve(&factor, &mut x1, parallel).expect("bcyclic_solve 1");
            let ref1 = solve_block_tridiag_bcyclic(
                nvar, nz, &lblk, &dblk, &ublk, &rhs1, parallel,
            )
            .expect("oneshot 1");
            let x2 = factor.solve(&rhs2, parallel).expect("factor.solve 2");
            let ref2 = solve_block_tridiag_bcyclic(
                nvar, nz, &lblk, &dblk, &ublk, &rhs2, parallel,
            )
            .expect("oneshot 2");

            for i in 0..(nz * nvar) {
                assert_eq!(
                    x1[i].to_bits(),
                    ref1[i].to_bits(),
                    "nz={nz} parallel={parallel} rhs1 0-ULP mismatch at {i}"
                );
                assert_eq!(
                    x2[i].to_bits(),
                    ref2[i].to_bits(),
                    "nz={nz} parallel={parallel} rhs2 0-ULP mismatch at {i}"
                );
            }

            let mut mv1 = vec![0.0_f64; nz * nvar];
            block_dble_mv(nvar, nz, &lblk, &dblk, &ublk, &x1, &mut mv1)
                .unwrap();
            for i in 0..(nz * nvar) {
                assert!((mv1[i] - rhs1[i]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn edge_cases_io_and_sparse() {
    // 1. Malformed Harwell-Boeing block with extra token on colptr line.
    let hb_ok = write_block_tridiagonal_text(
        2,
        1,
        &[0.0; 4],
        &[1.0, 0.0, 0.0, 2.0],
        &[0.0; 4],
    )
    .expect("write hb");
    let mut lines: Vec<String> = hb_ok.lines().map(ToOwned::to_owned).collect();
    // Line 0 is "<nvar> <nz>", lines 1..=4 are HB block header, line 5 is colptr.
    lines[5].push_str(" 99");
    let hb_bad = lines.join("\n");
    assert!(matches!(
        parse_block_tridiagonal_text(&hb_bad),
        Err(MtxError::ParseError(_))
    ));

    // 2. `find_loc_in_sparse` with `hint = Some(usize::MAX)` avoids overflow.
    let ia = [1_usize, 3, 4];
    let ja = [1_usize, 2, 2];
    let loc = find_loc_in_sparse(
        SparseFormat::CompressedRowSparse,
        2,
        3,
        &ia,
        &ja,
        1,
        2,
        Some(usize::MAX),
    )
    .expect("usize::MAX hint");
    assert_eq!(loc, Some(2));

    // 3. `check_blocks` multiplication overflow returns clean error.
    let empty: [f64; 0] = [];
    assert!(matches!(
        solve_block_tridiagonal(usize::MAX, 2, &empty, &empty, &empty, &empty),
        Err(MtxError::InvalidParameter(_))
    ));
}

/// Right eigenpairs of the row-major `n x n` matrix `a` from Reference
/// `DGEEV` (`JOBVL = 'N'`, `JOBVR = 'V'`, `LWORK = 4N`, the minimum for
/// right vectors in `SRC/dgeev.f`), returned as `(wr, wi, vr)` with `vr`
/// row-major: column `j` (and `j + 1` for a complex pair) holds the vector.
fn dgeev_right(n: usize, a: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut a_cm = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            a_cm[i + j * n] = a[i * n + j];
        }
    }
    let mut vl = vec![0.0_f64; 1];
    let mut vr_cm = vec![0.0_f64; n * n];
    let res = dgeev(
        b'N',
        b'V',
        n,
        &mut a_cm,
        n,
        &mut vl,
        1,
        &mut vr_cm,
        n,
        4 * n,
    )
    .expect("dgeev");
    assert_eq!(res.info, 0, "DHSEQR did not converge");
    let mut vr = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..n {
            vr[i * n + j] = vr_cm[i + j * n];
        }
    }
    (res.wr, res.wi, vr)
}

/// `DGEEV` normalizes every right eigenvector to unit Euclidean norm
/// (`SRC/dgeev.f`, "normalized to have Euclidean norm equal to 1"); `A v =
/// lambda v` must hold to `1e-10 * norm_a` for each pair.
fn verify_eigen_residuals(
    n: usize,
    a: &[f64],
    wr_all: &[f64],
    wi_all: &[f64],
    vr: &[f64],
    norm_a: f64,
) {
    let mut j = 0usize;
    while j < n {
        if wi_all[j] == 0.0 {
            let wr = wr_all[j];
            let mut norm2 = 0.0_f64;
            for i in 0..n {
                let v = vr[i * n + j];
                assert!(v.is_finite(), "non-finite real eigvec component");
                norm2 += v * v;
            }
            assert!((norm2.sqrt() - 1.0).abs() < 1e-12);
            for i in 0..n {
                let mut av = 0.0_f64;
                for c in 0..n {
                    av += a[i * n + c] * vr[c * n + j];
                }
                let err = (av - wr * vr[i * n + j]).abs();
                assert!(
                    err <= 1e-10 * norm_a,
                    "real residual {err} exceeds scale {norm_a}"
                );
            }
            j += 1;
        } else {
            let wr = wr_all[j];
            let wi = wi_all[j];
            let mut norm2 = 0.0_f64;
            for i in 0..n {
                let vr_i = vr[i * n + j];
                let vi_i = vr[i * n + j + 1];
                assert!(vr_i.is_finite() && vi_i.is_finite());
                norm2 += vr_i * vr_i + vi_i * vi_i;
            }
            assert!((norm2.sqrt() - 1.0).abs() < 1e-12);
            for i in 0..n {
                let (mut avr, mut avi) = (0.0_f64, 0.0_f64);
                for c in 0..n {
                    avr += a[i * n + c] * vr[c * n + j];
                    avi += a[i * n + c] * vr[c * n + j + 1];
                }
                let target_r = wr * vr[i * n + j] - wi * vr[i * n + j + 1];
                let target_i = wr * vr[i * n + j + 1] + wi * vr[i * n + j];
                assert!((avr - target_r).abs() <= 1e-10 * norm_a);
                assert!((avi - target_i).abs() <= 1e-10 * norm_a);
            }
            j += 2;
        }
    }
}

#[test]
fn dgeev_extreme_scale_balancing_and_overflow_inputs_give_unit_norm_eigenpairs()
{
    // 1. Norms above BIGNUM and below SMLNUM (`> 1e150`, `< 1e-150`) take
    // DGEEV's scaling branch (`SRC/dgeev.f`, `SCALEA`).
    let big = 1.0e200_f64;
    #[rustfmt::skip]
    let a_big = [
         1.0 * big, -2.0 * big,  0.3 * big,  0.0,
         2.0 * big,  1.0 * big,  0.4 * big, -0.2 * big,
         0.0,        0.1 * big, -3.0 * big,  0.5 * big,
         0.1 * big,  0.0,       -0.5 * big, -3.0 * big,
    ];
    let (wr, wi, vr) = dgeev_right(4, &a_big);
    verify_eigen_residuals(4, &a_big, &wr, &wi, &vr, 4.0 * big);

    let tiny = 1.0e-200_f64;
    let a_tiny: Vec<f64> = a_big.iter().map(|&v| (v / big) * tiny).collect();
    let (wr, wi, vr) = dgeev_right(4, &a_tiny);
    verify_eigen_residuals(4, &a_tiny, &wr, &wi, &vr, 4.0 * tiny);

    // 2. Extreme off-diagonal couplings exercise DGEBAL's scaling loop.
    #[rustfmt::skip]
    let a_isolated = [
        2.0, 1.0e290, 0.0, 0.0,
        0.0, 1.0,     1.0e20, 0.0,
        0.0, 1.0e-20, 3.0,    1.0,
        0.0, 0.0,     1.0,    4.0,
    ];
    let (wr, wi, vr) = dgeev_right(4, &a_isolated);
    assert!(
        wr.iter().all(|v| v.is_finite()) && wi.iter().all(|v| v.is_finite())
    );
    assert!(vr.iter().all(|v| v.is_finite()));
    for j in 0..4 {
        if wi[j] == 0.0 {
            let norm2: f64 =
                (0..4).map(|i| vr[i * 4 + j] * vr[i * 4 + j]).sum();
            assert!((norm2.sqrt() - 1.0).abs() < 1e-12);
        }
    }

    // 3. Highly non-normal 23x23 upper-triangular chain where unscaled
    // eigenvector back-substitution would exceed f64::MAX (`1e308`); DTREVC3
    // rescales to avoid overflow.
    let nt: usize = 23;
    let mut a_tri = vec![0.0_f64; nt * nt];
    for i in 0..nt {
        a_tri[i * nt + i] = 1.0 + 0.5 * (i as f64);
        if i + 1 < nt {
            a_tri[i * nt + (i + 1)] = 1.0e15;
        }
    }
    let (wr, wi, vr) = dgeev_right(nt, &a_tri);
    verify_eigen_residuals(nt, &a_tri, &wr, &wi, &vr, 1.0e15);
}

#[test]
fn bcyclic_dgesvx_and_lu_match_mesa_26_4_1_zero_ulp() {
    use std::collections::HashMap;

    const SOLVER_ORACLES_TSV: &str = include_str!(
        "../../../../benchmarks/fortran_mesa/solver_oracles/mesa_26_4_1_solver_oracles.tsv"
    );

    #[derive(Default)]
    struct BcyclicOracleCase {
        ints: HashMap<String, usize>,
        reals: HashMap<String, f64>,
        strs: HashMap<String, String>,
    }

    fn parse_hex_f64(raw: &str) -> f64 {
        let hex = raw
            .trim()
            .strip_prefix("0x")
            .or_else(|| raw.trim().strip_prefix("0X"))
            .unwrap_or_else(|| panic!("expected hex float, got {raw:?}"));
        f64::from_bits(
            u64::from_str_radix(hex, 16)
                .unwrap_or_else(|e| panic!("bad hex {raw:?}: {e}")),
        )
    }

    let mut cases: HashMap<String, BcyclicOracleCase> = HashMap::new();
    for line in SOLVER_ORACLES_TSV.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || trimmed.starts_with("case_id\t")
        {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() != 6 || !cols[0].starts_with("bcyclic_") {
            continue;
        }
        let key = format!("{}:{}", cols[1], cols[2]);
        let entry = cases.entry(cols[0].to_string()).or_default();
        match cols[3] {
            "val" => {
                entry.reals.insert(key, parse_hex_f64(cols[4]));
            }
            "int" => {
                let v = cols[5]
                    .trim()
                    .parse::<usize>()
                    .unwrap_or_else(|e| panic!("bad int {}: {e}", cols[5]));
                entry.ints.insert(key, v);
            }
            "str" => {
                entry
                    .strs
                    .insert(key, cols[5].trim().trim_matches('"').to_string());
            }
            other => panic!("unexpected part {other:?}"),
        }
    }

    let expected_cases = [
        "bcyclic_dgesvx_noequil_nz5_nvar4",
        "bcyclic_dgesvx_equil_nz7_nvar5",
        "bcyclic_dgesvx_equil_nz17_nvar3",
        "bcyclic_dgesvx_nz1_nvar4",
        "bcyclic_lu_nz5_nvar4",
    ];

    with_numerics_mode(NumericsMode::Strict, || {
        for case_id in expected_cases {
            let c = cases
                .get(case_id)
                .unwrap_or_else(|| panic!("missing oracle case {case_id}"));
            let nvar = c.ints["in:nvar"];
            let nz = c.ints["in:nz"];
            let opts = BcyclicDgesvxOptions {
                use_dgesvx: c.ints["in:use_dgesvx"] != 0,
                use_equilibration: c.ints["in:use_equilibration"] != 0,
                report_min_rcond: c.ints["in:report_min_rcond"] != 0,
                // `star/private/star_bcyclic.f90` oracle cases.
                solve_routines: true,
            };
            let nblk = nz * nvar * nvar;
            let neq = nz * nvar;
            let lblk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:lblk_{i}")])
                .collect();
            let dblk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:dblk_{i}")])
                .collect();
            let ublk: Vec<f64> = (0..nblk)
                .map(|i| c.reals[&format!("in:ublk_{i}")])
                .collect();
            let rhs1: Vec<f64> =
                (0..neq).map(|i| c.reals[&format!("in:rhs1_{i}")]).collect();
            let rhs2: Vec<f64> =
                (0..neq).map(|i| c.reals[&format!("in:rhs2_{i}")]).collect();
            let want1: Vec<f64> = (0..neq)
                .map(|i| c.reals[&format!("out:soln1_{i}")])
                .collect();
            let want2: Vec<f64> = (0..neq)
                .map(|i| c.reals[&format!("out:soln2_{i}")])
                .collect();

            for parallel in [false, true] {
                let factor = bcyclic_factor_with_options(
                    nvar, nz, &lblk, &dblk, &ublk, parallel, opts,
                )
                .unwrap_or_else(|e| panic!("{case_id} factor failed: {e}"));

                let mut soln1 = rhs1.clone();
                bcyclic_solve(&factor, &mut soln1, parallel)
                    .unwrap_or_else(|e| panic!("{case_id} solve1 failed: {e}"));
                let mut soln2 = rhs2.clone();
                bcyclic_solve(&factor, &mut soln2, parallel)
                    .unwrap_or_else(|e| panic!("{case_id} solve2 failed: {e}"));

                for i in 0..neq {
                    assert_eq!(
                        soln1[i].to_bits(),
                        want1[i].to_bits(),
                        "{case_id} parallel={parallel} soln1[{i}] mismatch: \
                         got={:#018x} ({:.17e}) vs want={:#018x} ({:.17e})",
                        soln1[i].to_bits(),
                        soln1[i],
                        want1[i].to_bits(),
                        want1[i]
                    );
                    assert_eq!(
                        soln2[i].to_bits(),
                        want2[i].to_bits(),
                        "{case_id} parallel={parallel} soln2[{i}] mismatch: \
                         got={:#018x} ({:.17e}) vs want={:#018x} ({:.17e})",
                        soln2[i].to_bits(),
                        soln2[i],
                        want2[i].to_bits(),
                        want2[i]
                    );
                }
                if opts.use_dgesvx && opts.report_min_rcond {
                    let diag = factor
                        .dgesvx_diagnostics()
                        .expect("DGESVX diagnostics populated when requested");
                    assert!(diag.min_rcond > 0.0 && diag.min_rcond <= 1.0);
                    assert!(diag.min_rcond_row < nz);
                    assert!(diag.rpvgrw.is_finite() && diag.rpvgrw > 0.0);
                } else {
                    assert!(factor.dgesvx_diagnostics().is_none());
                }
            }
        }
    });

    // nvar > 64 takes the blocked DGETRF inside DGESVX; the all-ones block is
    // exactly singular, so DGESVX returns INFO in 1..=nvar.
    let nvar_big = 65;
    let blk = vec![1.0_f64; nvar_big * nvar_big];
    let err = bcyclic_factor_with_options(
        nvar_big,
        1,
        &vec![0.0; nvar_big * nvar_big],
        &blk,
        &vec![0.0; nvar_big * nvar_big],
        false,
        BcyclicDgesvxOptions {
            use_dgesvx: true,
            use_equilibration: false,
            report_min_rcond: false,
            solve_routines: true,
        },
    )
    .expect_err("singular nvar > 64 block must be reported");
    assert!(matches!(err, MtxError::SingularMatrix(_)));

    // dgecon.f:204-210: a NaN `anorm` returns RCOND = ANORM, INFO = -5 and
    // an overflowing one RCOND = 0, INFO = -5, both without XERBLA.
    let af_id = [1.0_f64, 0.0, 0.0, 1.0];
    let (rc, info) =
        spyres_mtx::lapack::lu::dgecon(b'1', 2, &af_id, 2, f64::NAN).unwrap();
    assert!(rc.is_nan() && info == -5);
    let (rc, info) =
        spyres_mtx::lapack::lu::dgecon(b'1', 2, &af_id, 2, f64::INFINITY)
            .unwrap();
    assert_eq!((rc.to_bits(), info), (0, -5));
}
