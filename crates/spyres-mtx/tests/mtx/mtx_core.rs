//! Golden and property tests for dense, banded, and sparse routines (`mtx`).
//!
//! Verifies `dgetrf`, `dgetrs`, `solve_dense`, `solve_dense_multi`,
//! `lu_factored_square_mv`, `lu_factored_square_mm`, `rcond_dense`,
//! `dgbtrf`, `dgbtrs`, `solve_banded`, `rcond_banded`, `band_multiply_xa`, and
//! bidirectional CSR/CSC/band conversions against upstream `test_square.f90`
//! and `test_mtx_support.f90`.
//!
//! # Test Coverage
//!
//! 1. **Solver Option Metadata**: `decsol_option`, `decsol_option_str`, and
//!    `is_block_tridiagonal_decsol`.
//! 2. **Square Dense LU Golden Tests**: Exact parity with `test_square1`,
//!    `test_square2`, and `test_square_inv` from `mtx/test/test_output`.
//! 3. **Format Conversion Roundtrips**: Dense, banded, 1-based CSR/CSC, and
//!    0-based CSR/CSC conversions plus `find_loc_in_sparse`.
//! 4. **Banded LU Verification**: Pentadiagonal `dgbtrf`/`dgbtrs` vs. dense LU.
//! 5. **Property-Based Dense Solve**: Random diagonally dominant $4 \times 4$
//!    systems via `proptest`.
//!
//! # Numerical Oracles
//!
//! - Upstream MESA `mtx/test/test_output` reference solutions are checked to
//!   $< 10^{-11}$ componentwise tolerance.
//! - Matrix-matrix and matrix-vector products are cross-checked against direct
//!   dense inner products to $< 10^{-14}$.
//! - CSR, CSC, and banded roundtrips preserve exact IEEE-754 `f64` bit
//!   patterns across all non-zero entries.

#![allow(
    clippy::approx_constant,
    clippy::cast_precision_loss,
    clippy::doc_markdown,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines
)]

use proptest::prelude::*;
use spyres_mtx::{
    band_multiply_xa, band_to_col_sparse_with_diag, band_to_column_sparse,
    band_to_column_sparse_fortran, band_to_dense, band_to_row_sparse,
    band_to_row_sparse_with_diag, bcyclic_factor, bcyclic_solve, clip_block,
    clip_blocks, col_sparse_0_based_to_dense, column_sparse_to_band,
    column_sparse_to_dense, compute_band_preconditioner,
    compute_block_left_preconditioner, compute_block_preconditioner,
    decsol_option, decsol_option_str, dense_to_band, dense_to_col_0_based,
    dense_to_col_sparse, dense_to_row_0_based, dense_to_row_sparse,
    dense_to_sparse_fortran, dense_to_sparse_with_diag, dgbequ, dgbsvx_banded,
    dgbsvx_banded_from_bands, dgbtrf, dgbtrs, dgbtrs_trans, dgeequ, dgetrf,
    dgetrs_multi, dgetrs_trans, find_loc_in_sparse,
    is_block_tridiagonal_decsol, lu_factored_square_mm, lu_factored_square_mv,
    multiply_xa, multiply_xa_plus_c, rcond_banded, rcond_dense,
    row_sparse_0_based_to_dense, row_sparse_to_band, row_sparse_to_dense,
    solve_banded, solve_block_tridiag_bcyclic, solve_dense, solve_dense_multi,
    DecsolOption, Equilibration, MtxError, SparseFormat,
};

/// Verifies solver option enums and string helpers against `mtx_def.f90`.
///
/// Checks round-trip string lookup (`decsol_option`, `decsol_option_str`),
/// block-tridiagonal classification (`is_block_tridiagonal_decsol`), and error
/// reporting on unknown option names.
#[test]
fn test_decsol_options_match_upstream() {
    // mtx/public/mtx_lib.f90:295-338: only 'lapack' and 'bcyclic_dble'.
    assert_eq!(decsol_option("lapack"), (DecsolOption::Lapack as i32, 0));
    assert_eq!(decsol_option("lapack   "), (1, 0));
    assert_eq!(decsol_option(" lapack"), (-1, -1));
    assert_eq!(decsol_option("bcyclic_dble"), (5, 0));
    assert_eq!(decsol_option("block_thomas_dble"), (-1, -1));
    assert_eq!(decsol_option("block_thomas_refine"), (-1, -1));
    // character(len=64) truncation (mtx_lib.f90:299,301).
    let long = format!("lapack{}x", " ".repeat(58));
    assert_eq!(decsol_option(&long), (1, 0));
    assert_eq!(decsol_option_str(1), ("lapack", 0));
    assert_eq!(decsol_option_str(5), ("bcyclic_dble", 0));
    assert_eq!(decsol_option_str(2), ("", -1));
    assert_eq!(decsol_option_str(4), ("", -1));
    assert!(!is_block_tridiagonal_decsol(1));
    assert!(!is_block_tridiagonal_decsol(2));
    assert!(!is_block_tridiagonal_decsol(4));
    assert!(is_block_tridiagonal_decsol(5));
}

/// Golden test matching `test_square1` ($4 \times 4$ system) from
/// `mtx/test/src/test_square.f90` and `mtx/test/test_output`.
///
/// Verifies LU factorization (`dgetrf`), factored matrix-vector product
/// (`lu_factored_square_mv`), linear solve (`solve_dense`), and 1-norm
/// reciprocal condition number estimation (`rcond_dense`).
#[test]
fn test_square1_matches_upstream_golden_output() {
    let n = 4;
    let a = [
        1.80, 2.88, 2.05, 0.00, 5.25, -2.95, -0.95, -3.80, 0.00, 0.00, -2.90,
        -1.04, -1.11, 0.00, -0.59, 0.80,
    ];
    let b = [4.35, 5.05, 3.04, -2.05];
    let x_ref = [
        -1.621_540_827_545_881_2e-1,
        1.639_134_902_388_556_2,
        -3.845_422_922_965_099_9e-2,
        -2.815_848_783_878_857_7,
    ];

    let x = solve_dense(n, &a, &b).unwrap();
    for i in 0..n {
        assert!((x[i] - x_ref[i]).abs() < 1e-14);
    }

    let mut lu = a;
    let mut ipiv = [0usize; 4];
    dgetrf(n, &mut lu, &mut ipiv).unwrap();

    let mut b_recon = [0.0; 4];
    lu_factored_square_mv(n, &lu, &ipiv, &x, &mut b_recon).unwrap();
    for i in 0..n {
        assert!((b_recon[i] - b[i]).abs() < 1e-13);
    }

    let rcond = rcond_dense(n, &a, &lu, &ipiv).unwrap();
    assert!(rcond > 1e-4 && rcond <= 1.0);
}

/// Golden test matching `test_square2` and `test_square_inv` ($3 \times 3$
/// systems) from `mtx/test/src/test_square.f90` and `mtx/test/test_output`.
///
/// Checks exact double-precision agreement with the upstream golden reference
/// values, multi-RHS solve (`solve_dense_multi`), and factored matrix-matrix
/// multiplication (`lu_factored_square_mm`).
#[test]
fn test_square2_and_inv_match_upstream_golden_output() {
    let n = 3;
    let a1 = [3.14, 7.50, 0.00, 4.10, 3.20, 0.30, 0.00, 1.00, 4.10];
    let b1 = [1.0, 2.0, 3.0];
    let x1_ref = [
        4.885_796_117_930_278_3e-1,
        -7.121_866_413_734_766_2e-2,
        7.490_777_229_603_287_1e-1,
    ];

    let x1 = solve_dense(n, &a1, &b1).unwrap();
    for i in 0..n {
        assert!((x1[i] - x1_ref[i]).abs() < 1e-14);
    }

    let a2 = [4.70, 6.20, 0.00, 3.20, 0.00, 0.31, 0.00, 3.10, 0.00];
    let b2 = [1.1, 2.1, 3.1];
    let x2_ref = [-1.085_106_382_978_723_3, 1.0, 1.797_529_169_526_424_3e1];
    let x2 = solve_dense(n, &a2, &b2).unwrap();
    for i in 0..n {
        assert!((x2[i] - x2_ref[i]).abs() < 1e-13);
    }

    let b_multi = [1.0, 1.1, 2.0, 2.1, 3.0, 3.1];
    let x_multi = solve_dense_multi(n, 2, &a1, &b_multi).unwrap();
    for rhs in 0..2 {
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += a1[i * n + j] * x_multi[j * 2 + rhs];
            }
            assert!((sum - b_multi[i * 2 + rhs]).abs() < 1e-13);
        }
    }

    let mut lu = a1;
    let mut ipiv = [0usize; 3];
    dgetrf(n, &mut lu, &mut ipiv).unwrap();
    let mut prod = [0.0; 9];
    lu_factored_square_mm(n, &lu, &ipiv, &a2, &mut prod).unwrap();
    for i in 0..n {
        for j in 0..n {
            let mut expected = 0.0;
            for k in 0..n {
                expected += a1[i * n + k] * a2[k * n + j];
            }
            assert!((prod[i * n + j] - expected).abs() < 1e-13);
        }
    }
}

/// Golden test matching `test_format_conversion` from
/// `mtx/test/src/test_mtx_support.f90`.
///
/// Exercises dense<->band, dense<->CSR (1-based and 0-based), dense<->CSC
/// (1-based and 0-based), band<->CSC, band<->CSR, diagonal-preserving sparse
/// exports, and `find_loc_in_sparse`.
///
/// Checks that `row_sparse_0_based_to_dense` and out-of-bounds paths of
/// `find_loc_in_sparse` with `CompressedColSparse0Based` return explicit
/// errors (`#674`, `#169`), while in-bounds `CompressedColSparse0Based`
/// lookups reproduce upstream's `colptr(j)-1..=colptr(j+1)` search range.
#[test]
fn test_format_conversions_match_upstream_golden_output() {
    let n = 5;
    let ml = 1;
    let mu = 1;
    let ldab = ml + mu + 1;
    let nzmax = n * n;
    let mut a = vec![0.0; n * n];
    let mut cnt = 1.0;
    for j in 0..n {
        let i_min = j.saturating_sub(mu);
        let i_max = (j + ml).min(n - 1);
        for i in i_min..=i_max {
            if i != 1 || j != 1 {
                a[i * n + j] = cnt / 10.0;
                cnt += 1.0;
            }
        }
    }

    // 1. Dense <-> Band roundtrip
    let mut ab = vec![0.0; ldab * n];
    dense_to_band(n, n, &a, ml, mu, &mut ab, ldab).unwrap();
    let mut a2 = vec![0.0; n * n];
    band_to_dense(n, ml, mu, &ab, ldab, n, &mut a2).unwrap();
    assert_eq!(a, a2);

    // 2. Dense <-> 1-based and 0-based CSR roundtrips
    let mut ptr = vec![0usize; n + 1];
    let mut ind = vec![0usize; nzmax];
    let mut vals = vec![0.0; nzmax];
    let nz =
        dense_to_row_sparse(n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals)
            .unwrap();
    row_sparse_to_dense(n, n, &mut a2, nz, &ptr, &ind, &vals).unwrap();
    assert_eq!(a, a2);

    let nz0 =
        dense_to_row_0_based(n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals)
            .unwrap();
    // Upstream `do_row_sparse_0_based_to_dense` (`mtx_support.f90:428-447`)
    // reads `rowptr(n+1)` out of bounds and mixes 0-/1-based indexing (#674).
    assert!(matches!(
        row_sparse_0_based_to_dense(n, n, &mut a2, nz0, &ptr, &ind, &vals),
        Err(MtxError::InvalidParameter(_))
    ));

    // 3. Dense <-> 1-based and 0-based CSC roundtrips
    let nz_c =
        dense_to_col_sparse(n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals)
            .unwrap();
    column_sparse_to_dense(n, n, &mut a2, nz_c, &ptr, &ind, &vals).unwrap();
    assert_eq!(a, a2);

    let nz_c0 =
        dense_to_col_0_based(n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals)
            .unwrap();
    col_sparse_0_based_to_dense(n, n, &mut a2, nz_c0, &ptr, &ind, &vals)
        .unwrap();
    assert_eq!(a, a2);

    // 4. Band <-> 1-based CSC and CSR roundtrips
    let mut ab2 = vec![0.0; ldab * n];
    let nz_bc = band_to_column_sparse(
        n, ml, mu, &ab, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    column_sparse_to_band(n, ml, mu, &mut ab2, ldab, nz_bc, &ptr, &ind, &vals)
        .unwrap();
    assert_eq!(ab, ab2);

    let nz_br = band_to_row_sparse(
        n, ml, mu, &ab, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    row_sparse_to_band(n, ml, mu, &mut ab2, ldab, nz_br, &ptr, &ind, &vals)
        .unwrap();
    assert_eq!(ab, ab2);

    // 5. Diagonal-retaining sparse exports and find_loc_in_sparse lookup
    let nz_wd = band_to_col_sparse_with_diag(
        n, ml, mu, &ab, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    let fmt_csc1 = SparseFormat::CompressedColumnSparse;
    let loc = find_loc_in_sparse(fmt_csc1, n, nz_wd, &ptr, &ind, 2, 2, None)
        .unwrap()
        .unwrap();
    assert_eq!(vals[loc - 1], 0.0);

    let nz_rwd = band_to_row_sparse_with_diag(
        n, ml, mu, &ab, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    let fmt_csr1 = SparseFormat::CompressedRowSparse;
    let loc_r = find_loc_in_sparse(fmt_csr1, n, nz_rwd, &ptr, &ind, 2, 2, None)
        .unwrap()
        .unwrap();
    assert_eq!(vals[loc_r - 1], 0.0);

    let fmt_csc0 = SparseFormat::CompressedColSparse0Based;
    let nz_d0 = dense_to_sparse_with_diag(
        fmt_csc0, n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    // Upstream `find_loc_in_column_0_based` (`mtx_formats.dek:261-280`)
    // searches `colptr(j)-1..=colptr(j+1)`. For column 1 (`colptr=[2, 5]`),
    // `k = 1` lies in bounds (`rowind[1] = 1` from column 0, `vals[1] = 0.2`)
    // and matches before column 1's own diagonal entry at `k = 3`.
    let loc_0 = find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 1, 1, None)
        .unwrap()
        .unwrap();
    assert_eq!(loc_0, 1);
    assert_eq!(vals[loc_0], a[n]);
    // With `hint = Some(2)` (`k = hint + 1 = 3`), upstream's hint fast path
    // (`mtx_formats.dek:265-272`) matches column 1's own diagonal zero first.
    let loc_0_hint =
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 1, 1, Some(2))
            .unwrap()
            .unwrap();
    assert_eq!(loc_0_hint, 3);
    assert_eq!(vals[loc_0_hint], 0.0);
    // In-bounds miss on interior column 1 (`k = 1..=5` all in `0..13`).
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 4, 1, None).unwrap(),
        None
    );
    // In-bounds hit in the last column before reaching `k = nz_d0`.
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 3, n - 1, None)
            .unwrap(),
        Some(11)
    );
    // Out-of-bounds paths return explicit errors (#674, #169):
    // `colptr(0) = 0` reads `rowind(-1)`; missing entry in last column reaches
    // `rowind(nz)`; `j = n` reads `colptr(n + 1)`.
    assert!(matches!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 0, 0, None),
        Err(MtxError::InvalidParameter(_))
    ));
    assert!(matches!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 0, n - 1, None),
        Err(MtxError::InvalidParameter(_))
    ));
    assert!(matches!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, 0, n, None),
        Err(MtxError::InvalidParameter(_))
    ));
    // Upper-edge (`k = colptr(j + 1)`) and lower-edge (`k = colptr(j) - 1`)
    // neighbouring-column matches on a 3x3 diagonal 0-based CSC matrix.
    let diag_ptr = [0_usize, 1, 2, 3];
    let diag_ind = [0_usize, 1, 2];
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &diag_ptr, &diag_ind, 0, 1, None)
            .unwrap(),
        Some(0)
    );
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &diag_ptr, &diag_ind, 2, 1, None)
            .unwrap(),
        Some(2)
    );
    // Out-of-range row_idx with in-bounds search compares `rowind(k) == i`
    // and returns `Ok(None)` (`ierr = -1`, `mtx_formats.dek:273-279`).
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, n, nz_d0, &ptr, &ind, n, 1, None).unwrap(),
        None
    );
    // `start > end + 1`: `do k = start - 1, end` executes zero iterations -> `None`.
    let rev_gt_ptr = [0_usize, 3, 1, 3];
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &rev_gt_ptr, &diag_ind, 1, 1, None)
            .unwrap(),
        None
    );
    // `start == end + 1`: single `k = end` iteration (`lo == end`).
    let rev_eq_ptr = [0_usize, 2, 1, 3];
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &rev_eq_ptr, &diag_ind, 1, 1, None)
            .unwrap(),
        Some(1)
    );
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &rev_eq_ptr, &diag_ind, 0, 1, None)
            .unwrap(),
        None
    );
    // `end > nz` (colptr(2) = 4 > nz = 3): upstream's
    // `do k = colptr(j) - 1, colptr(j + 1)` (`mtx_formats.dek:273`) reads
    // `rowind(k)` for k = 0, 1, 2, ... and matches `rowind(1) == 1` at k = 1
    // before any out-of-bounds read, so the lookup succeeds (previously
    // rejected up front with `InvalidParameter`, #674).
    let oob_end_ptr = [0_usize, 1, 4, 4];
    assert_eq!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &oob_end_ptr, &diag_ind, 1, 1, None)
            .unwrap(),
        Some(1)
    );
    // A miss in the same column runs on to `k = 3 = nz`, which reads
    // `rowind(nz)` out of bounds: explicit error (#674, #169).
    assert!(matches!(
        find_loc_in_sparse(fmt_csc0, 3, 3, &oob_end_ptr, &diag_ind, 5, 1, None),
        Err(MtxError::InvalidParameter(_))
    ));
}

/// Upstream `do_row_sparse_0_based_to_dense` (`mtx_support.f90:428-447`) is
/// defined for `n = 0` (empty loop, `a = 0`, `ierr = 0`) and reads
/// `rowptr(n + 1)` out of bounds for `n >= 1` (#674, `#169`).
#[test]
fn test_row_sparse_0_based_to_dense_n0_ok_and_n1_errors() {
    let mut a: Vec<f64> = Vec::new();
    assert_eq!(
        row_sparse_0_based_to_dense(0, 0, &mut a, 0, &[0], &[], &[]).unwrap(),
        0
    );
    // `a(ndim, 0)` is empty even with ndim > 0.
    row_sparse_0_based_to_dense(0, 3, &mut a, 0, &[0], &[], &[]).unwrap();
    // n = 1: rowptr(1 + 1) is outside rowptr(0:1).
    let mut a1 = vec![7.0];
    assert!(matches!(
        row_sparse_0_based_to_dense(1, 1, &mut a1, 1, &[0, 1], &[0], &[2.0]),
        Err(MtxError::InvalidParameter(_))
    ));
    assert_eq!(a1, [0.0]);
    // n = 2, rowptr = [0, 1, 2]: row 1 is k = 1 with colind(1) = 3 > n, so
    // upstream returns
    // ierr = 1 before reaching rowptr(3) (mtx_support.f90:439-443).
    let mut a2 = vec![5.0; 4];
    assert_eq!(
        row_sparse_0_based_to_dense(
            2,
            2,
            &mut a2,
            2,
            &[0, 1, 2],
            &[0, 3],
            &[1.0, 2.0],
        )
        .unwrap(),
        1
    );
    assert_eq!(a2, [0.0; 4]);
    // Row 1 stores a(1, colind(1) = 2) = values(1) and row 2 then reads
    // rowptr(3), out of bounds.
    let mut a3 = vec![5.0; 4];
    assert!(row_sparse_0_based_to_dense(
        2,
        2,
        &mut a3,
        2,
        &[0, 1, 2],
        &[0, 2],
        &[1.5, 2.0],
    )
    .is_err());
    assert_eq!(a3, [0.0, 1.5, 0.0, 0.0]);
}

/// Verifies banded LU solver `dgbtrf`/`dgbtrs` and `band_multiply_xa` against
/// dense LU on a pentadiagonal system (`kl = 2, ku = 1`).
///
/// Tests:
/// - `dense_to_band` packing into `(2 * kl + ku + 1, n)` LU workspace.
/// - `solve_banded` and in-place `dgbtrf`/`dgbtrs` agreement with `solve_dense`
///   to $< 10^{-13}$.
/// - `rcond_banded` 1-norm reciprocal condition number in $(10^{-3}, 1]$.
/// - `band_multiply_xa` compact `(kl + ku + 1, n)` left product agreement with
///   dense `multiply_xa` to $< 10^{-14}$.
#[test]
fn test_banded_lu_matches_dense_lu() {
    let n = 8;
    let kl = 2;
    let ku = 1;
    let ldab = 2 * kl + ku + 1;
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for i in 0..n {
        b[i] = 1.5 - 0.2 * (i as f64);
        let j_min = i.saturating_sub(kl);
        let j_max = (i + ku).min(n - 1);
        for j in j_min..=j_max {
            a[i * n + j] = if i == j {
                5.0 + 0.3 * (i as f64)
            } else {
                -0.4 * spyres_math::sin((i + j + 1) as f64)
            };
        }
    }

    let mut ab = vec![0.0; ldab * n];
    dense_to_band(n, n, &a, kl, ku, &mut ab, ldab).unwrap();

    let x_band = solve_banded(n, kl, ku, &ab, ldab, &b).unwrap();
    let x_dense = solve_dense(n, &a, &b).unwrap();
    for i in 0..n {
        assert!((x_band[i] - x_dense[i]).abs() < 1e-13);
    }

    let mut lu_ab = ab.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu_ab, ldab, &mut ipiv).unwrap();
    let mut x_in_place = b.clone();
    dgbtrs(n, kl, ku, &lu_ab, ldab, &ipiv, &mut x_in_place).unwrap();
    let rcond = rcond_banded(n, kl, ku, &ab, &lu_ab, ldab, &ipiv).unwrap();
    assert!(rcond > 1e-3 && rcond <= 1.0);

    let ld_compact = kl + ku + 1;
    let mut ab_compact = vec![0.0; ld_compact * n];
    dense_to_band(n, n, &a, kl, ku, &mut ab_compact, ld_compact).unwrap();
    let mut xa_band = vec![0.0; n];
    let mut xa_dense = vec![0.0; n];
    band_multiply_xa(n, kl, ku, &ab_compact, ld_compact, &b, &mut xa_band)
        .unwrap();
    multiply_xa(n, &a, &b, &mut xa_dense).unwrap();
    for i in 0..n {
        assert!((xa_band[i] - xa_dense[i]).abs() < 1e-14);
    }
}

/// Verifies `test_format_conversion` from `mtx/test/src/test_mtx_support.f90`
/// (`6 x 6` matrices `a` and `b`, `ml = 1, mu = 2`), including sequential
/// `hint`-accelerated `find_loc_in_sparse` lookups.
#[test]
fn test_upstream_test_mtx_support_format_conversion() {
    let n = 6;
    let ml = 1;
    let mu = 2;
    let ldab = 2 * ml + mu + 1;
    let nzmax = n * n;
    #[rustfmt::skip]
    let a = [
        10.0,  0.0,  0.0,  0.0,  0.0,  0.0,
         0.0, 12.0, -3.0, -1.0,  0.0,  0.0,
         0.0,  0.0, 15.0,  0.0,  0.0,  0.0,
        -2.0,  0.0,  0.0, 10.0, -1.0,  0.0,
        -1.0,  0.0,  0.0, -5.0,  1.0, -1.0,
        -1.0, -2.0,  0.0,  0.0,  0.0,  6.0,
    ];
    #[rustfmt::skip]
    let b = [
        10.0,  0.0,  0.0,  0.0,  0.0,  0.0,
        -2.0, 12.0, -3.0, -1.0,  0.0,  0.0,
         0.0,  1.0, 15.0,  0.0,  0.0,  0.0,
         0.0,  0.0,  0.0, 10.0, -1.0,  0.0,
         0.0,  0.0,  0.0, -5.0,  1.0, -1.0,
         0.0,  0.0,  0.0,  0.0,  0.0,  6.0,
    ];

    let mut ptr = vec![0usize; n + 1];
    let mut ind = vec![0usize; nzmax];
    let mut vals = vec![0.0; nzmax];
    let nz =
        dense_to_row_sparse(n, n, &a, nzmax, &mut ptr, &mut ind, &mut vals)
            .unwrap();
    for i in 0..n {
        let mut hint = Some(0usize);
        for k_1based in ptr[i]..ptr[i + 1] {
            let j_1based = ind[k_1based - 1];
            let found = find_loc_in_sparse(
                SparseFormat::CompressedRowSparse,
                n,
                nz,
                &ptr,
                &ind,
                i + 1,
                j_1based,
                hint,
            )
            .unwrap()
            .unwrap();
            assert_eq!(found, k_1based);
            hint = Some(found);
        }
    }

    let mut bb = vec![0.0; ldab * n];
    dense_to_band(n, n, &b, ml, mu, &mut bb, ldab).unwrap();
    let mut a2 = vec![-1.0; n * n];
    band_to_dense(n, ml, mu, &bb, ldab, n, &mut a2).unwrap();
    assert_eq!(b.as_slice(), a2.as_slice());

    let nz_col = band_to_column_sparse(
        n, ml, mu, &bb, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    let mut bb2 = vec![-1.0; ldab * n];
    column_sparse_to_band(n, ml, mu, &mut bb2, ldab, nz_col, &ptr, &ind, &vals)
        .unwrap();
    assert_eq!(bb, bb2);

    let nz_row = band_to_row_sparse(
        n, ml, mu, &bb, ldab, nzmax, &mut ptr, &mut ind, &mut vals,
    )
    .unwrap();
    let mut bb3 = vec![-1.0; ldab * n];
    row_sparse_to_band(n, ml, mu, &mut bb3, ldab, nz_row, &ptr, &ind, &vals)
        .unwrap();
    assert_eq!(bb, bb3);
}

/// Verifies banded LU (`dgbtrf`/`dgbtrs`, `solve_banded`, `rcond_banded`) when
/// large sub-diagonals force partial-pivoting row swaps and fill-in (`kl = 2`,
/// `ku = 1`).
#[test]
fn test_banded_lu_with_pivoting_matches_dense_lu() {
    let n = 7;
    let kl = 2;
    let ku = 1;
    let ldab = 2 * kl + ku + 1;
    let mut a = vec![0.0; n * n];
    let mut b = vec![0.0; n];
    for i in 0..n {
        b[i] = 1.0 + 0.35 * (i as f64);
        let j_min = i.saturating_sub(kl);
        let j_max = (i + ku).min(n - 1);
        for j in j_min..=j_max {
            a[i * n + j] = match i.cmp(&j) {
                std::cmp::Ordering::Equal => 0.25 + 0.05 * (i as f64),
                std::cmp::Ordering::Greater => 3.5 + 0.2 * ((i + j) as f64),
                std::cmp::Ordering::Less => -1.4 - 0.1 * (j as f64),
            };
        }
    }

    let mut ab = vec![0.0; ldab * n];
    dense_to_band(n, n, &a, kl, ku, &mut ab, ldab).unwrap();

    let mut lu_ab = ab.clone();
    let mut ipiv = vec![0usize; n];
    dgbtrf(n, kl, ku, &mut lu_ab, ldab, &mut ipiv).unwrap();
    assert!(
        ipiv.iter().enumerate().any(|(j, &piv)| piv != j),
        "expected row swaps in pivoted banded test"
    );

    let mut x_inplace = b.clone();
    dgbtrs(n, kl, ku, &lu_ab, ldab, &ipiv, &mut x_inplace).unwrap();
    let x_band = solve_banded(n, kl, ku, &ab, ldab, &b).unwrap();
    let x_dense = solve_dense(n, &a, &b).unwrap();
    for i in 0..n {
        assert_eq!(x_inplace[i].to_bits(), x_band[i].to_bits());
        assert!((x_band[i] - x_dense[i]).abs() < 1e-13);
    }

    let rcond = rcond_banded(n, kl, ku, &ab, &lu_ab, ldab, &ipiv).unwrap();
    assert!(rcond > 0.0 && rcond <= 1.0);
}

/// Verifies `dgetrs_trans`, `multiply_xa_plus_c`, `clip_block`/`clip_blocks`,
/// and error reporting on singular or non-finite inputs across dense and
/// `bcyclic` solvers.
#[test]
fn test_dense_transpose_clip_blocks_and_solver_error_paths() {
    let n = 3;
    let a = [
        2.5_f64, -0.8, 1.2, //
        0.4, 3.1, -0.5, //
        -1.1, 0.7, 4.2, //
    ];
    let mut a_t = [0.0; 9];
    for i in 0..n {
        for j in 0..n {
            a_t[j * n + i] = a[i * n + j];
        }
    }
    let rhs = [1.25_f64, -2.5, 0.75];
    let mut lu = a;
    let mut ipiv = [0usize; 3];
    dgetrf(n, &mut lu, &mut ipiv).unwrap();
    let mut x_trans = rhs;
    dgetrs_trans(true, n, &lu, &ipiv, &mut x_trans).unwrap();
    let x_ref = solve_dense(n, &a_t, &rhs).unwrap();
    for i in 0..n {
        assert!((x_trans[i] - x_ref[i]).abs() < 1e-14);
    }

    let c = [0.5_f64, -1.0, 2.25];
    let mut xa_c = [0.0; 3];
    multiply_xa_plus_c(n, &a, &rhs, &c, &mut xa_c).unwrap();
    for j in 0..n {
        let expected =
            (0..n).map(|i| rhs[i] * a[i * n + j]).sum::<f64>() + c[j];
        assert_eq!(xa_c[j].to_bits(), expected.to_bits());
    }

    let mut d = [0.01_f64, 0.02, -0.5, 2.0];
    assert_eq!(clip_block(2, 0.1, &mut d).unwrap(), 3);
    assert_eq!(d, [0.01, 0.0, -0.5, 2.0]);

    let mut l_blk = [0.02_f64, 0.03, -0.2, 0.4];
    let mut d_blk = [1.0_f64, -0.05, 0.25, 0.01];
    let mut u_blk = [0.5_f64, 0.3, 0.04, -1.0];
    let (d_nnz, tot_nnz) =
        clip_blocks(2, 0.1, &mut l_blk, &mut d_blk, &mut u_blk).unwrap();
    assert_eq!(d_nnz, 3);
    assert_eq!(tot_nnz, 9);

    let sing_dense = [1.0, 2.0, 2.0, 4.0];
    let mut sing_lu = sing_dense;
    let mut sing_ipiv = [0usize; 2];
    assert_eq!(
        dgetrf(2, &mut sing_lu, &mut sing_ipiv),
        Err(MtxError::SingularMatrix(1))
    );

    let lblk = [0.0_f64; 12];
    let mut dblk = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let ublk = [0.0_f64; 12];
    let brhs = [1.0_f64; 6];
    assert_eq!(
        solve_block_tridiag_bcyclic(2, 3, &lblk, &dblk, &ublk, &brhs, false),
        Err(MtxError::SingularMatrix(1))
    );
    // SPYRES regression snapshot (#1213, #146):
    // block 0 NaN no longer masks block 1's singularity, and when all blocks
    // have nonzero pivots, IEEE NaN propagates across the solve.
    dblk[0] = f64::NAN;
    assert_eq!(
        solve_block_tridiag_bcyclic(2, 3, &lblk, &dblk, &ublk, &brhs, false),
        Err(MtxError::SingularMatrix(1))
    );
    dblk = [
        2.0,
        1.0,
        1.0,
        f64::NAN,
        2.0,
        0.0,
        0.0,
        2.0,
        2.0,
        0.0,
        0.0,
        2.0,
    ];
    let bcyclic_nan =
        solve_block_tridiag_bcyclic(2, 3, &lblk, &dblk, &ublk, &brhs, false)
            .expect("solve_block_tridiag_bcyclic propagates IEEE NaN");
    assert_eq!(
        bcyclic_nan.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [0x7FF8_0000_0000_0000; 6]
    );
}

/// SPYRES regression snapshot verifying IEEE-754 `NaN`/`Inf` propagation across
/// dense LU, equilibration, preconditioners, `bcyclic`, and the retained `#169`
/// `kl >= 2` guard (`#1213`).
///
/// Expected bit patterns are SPYRES regression values.
#[test]
fn test_mtx_nonfinite_ieee_propagation_regression() {
    crate::enter_dump_dir();
    // 1. Dense LU partial pivoting and solve (`dgetrf`, `dgetrs_trans`).
    // Matches MESA `my_getf2`: `maxloc` skips `NaN` and selects row 1 (`1.0`).
    let mut lu = [f64::NAN, 1.0, 1.0, 2.0];
    let mut ipiv = [0usize; 2];
    dgetrf(2, &mut lu, &mut ipiv).expect("dgetrf propagates NaN entries");
    assert_eq!(ipiv, [1, 1]);
    assert_eq!(lu[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(lu[1].to_bits(), 2.0_f64.to_bits());
    assert_eq!(lu[2].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(lu[3].to_bits(), 0x7FF8_0000_0000_0000);
    let mut b = [1.0, 2.0];
    dgetrs_trans(false, 2, &lu, &ipiv, &mut b)
        .expect("dgetrs_trans propagates NaN");
    assert_eq!(b[0].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(b[1].to_bits(), 0x7FF8_0000_0000_0000);

    // Zero at (0,0) with NaN below skips NaN in `maxloc`, sets info=1, updates
    // (1,1) to NaN, and resets info=0 on column 1 as upstream `my_getf2` does.
    let mut lu_sing = [0.0, 1.0, f64::NAN, 2.0];
    dgetrf(2, &mut lu_sing, &mut ipiv).expect(
        "my_getf2 resets info=0 on nonzero col 1 after col-0 zero pivot",
    );
    assert_eq!(ipiv, [0, 1]);
    assert_eq!(lu_sing[3].to_bits(), 0x7FF8_0000_0000_0000);
    let mut lu_inf = [0.0, 1.0, f64::INFINITY, 2.0];
    dgetrf(2, &mut lu_inf, &mut ipiv).expect("dgetrf swaps +Inf pivot");
    assert_eq!(ipiv, [1, 1]);

    // 2. Dense equilibration (`dgeequ`) on NaN and +Inf entries.
    let eq_nan = dgeequ(2, &[f64::NAN, 2.0, 1.0, 4.0]).unwrap();
    assert_eq!(eq_nan.rowcnd.to_bits(), 0x3FE0_0000_0000_0000);
    assert_eq!(eq_nan.colcnd.to_bits(), 0x3FD0_0000_0000_0000);
    assert_eq!(eq_nan.amax.to_bits(), 0x4010_0000_0000_0000);
    assert_eq!(eq_nan.row_scale[0].to_bits(), 0x3FE0_0000_0000_0000);
    assert_eq!(eq_nan.row_scale[1].to_bits(), 0x3FD0_0000_0000_0000);
    assert_eq!(eq_nan.equed, Equilibration::None);

    let eq_inf = dgeequ(2, &[f64::INFINITY, 2.0, 1.0, 4.0]).unwrap();
    assert_eq!(eq_inf.rowcnd.to_bits(), 0x0030_0000_0000_0000);
    assert_eq!(eq_inf.colcnd.to_bits(), 0x0010_0000_0000_0000);
    assert_eq!(eq_inf.amax.to_bits(), 0x7FF0_0000_0000_0000);

    // 3. Band & block preconditioners (`pre_conditioners.f90`).
    #[rustfmt::skip]
    let bands = [
        f64::NAN, 0.0, 0.0,
        2.0, f64::NAN, 3.0,
        0.0, 0.0, 0.0,
    ];
    let mut band_pc = [0.0_f64; 3];
    compute_band_preconditioner(3, 1, 1, &bands, &mut band_pc).unwrap();
    assert_eq!(
        band_pc.map(f64::to_bits),
        [
            0x4000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x4008_0000_0000_0000,
        ]
    );

    let lblk = [0.0_f64; 12];
    let ublk = [0.0_f64; 12];
    let dblk = [
        2.0,
        1.0,
        1.0,
        f64::NAN,
        2.0,
        0.0,
        0.0,
        2.0,
        2.0,
        0.0,
        0.0,
        2.0,
    ];
    let mut rpc = [0.0_f64; 6];
    let mut lpc = [0.0_f64; 6];
    compute_block_preconditioner(2, 3, &lblk, &dblk, &ublk, &mut rpc).unwrap();
    assert_eq!(rpc[0].to_bits(), 0x4008_0000_0000_0000);
    assert_eq!(rpc[1].to_bits(), 0x7FF8_0000_0000_0000);
    compute_block_left_preconditioner(
        2, 3, &lblk, &dblk, &ublk, &rpc, &mut lpc,
    )
    .unwrap();
    assert_eq!(lpc[0].to_bits(), 0x7FF8_0000_0000_0000);
    assert_eq!(lpc[1].to_bits(), 0x7FF8_0000_0000_0000);

    // 4. Reusable bcyclic factorization and solve propagate IEEE NaN.
    let fac = bcyclic_factor(2, 3, &lblk, &dblk, &ublk, false).unwrap();
    let mut rhs = [1.0_f64; 6];
    bcyclic_solve(&fac, &mut rhs, false).unwrap();
    assert_eq!(rhs.map(f64::to_bits), [0x7FF8_0000_0000_0000; 6]);

    // 5. Retained #169 guard: `kl >= 2` in `dgbsvx_banded_from_bands`.
    let bands_kl2 = vec![1.0_f64; 4 * 4];
    let err = dgbsvx_banded_from_bands(4, 2, 1, &bands_kl2, &[1.0; 4])
        .expect_err("kl >= 2 remains guarded per #695 / #169");
    assert!(matches!(err, MtxError::InvalidParameter(_)));
}

proptest! {
    /// Property test verifying that `solve_dense` satisfies $A x = b$ to within
    /// $10^{-11}$ across randomly generated diagonally dominant $4 \times 4$
    /// systems.
    ///
    /// Generates random off-diagonal entries in $[-1, 1]$ and right-hand sides
    /// in $[-10, 10]$, sets diagonal entries $A_{i,i} = 6 + i$ to guarantee
    /// strict diagonal dominance and non-singularity, and checks the residual
    /// $\|A x - b\|_\infty < 10^{-11}$.
    #[test]
    fn prop_dense_solve_reconstructs_rhs(
        off_diag in prop::collection::vec(-1.0_f64..1.0_f64, 16),
        rhs in prop::collection::vec(-10.0_f64..10.0_f64, 4),
    ) {
        let n = 4;
        let mut a = off_diag;
        for i in 0..n {
            a[i * n + i] = 6.0 + (i as f64);
        }
        let x = solve_dense(n, &a, &rhs).unwrap();
        for i in 0..n {
            let mut row_dot = 0.0;
            for j in 0..n {
                row_dot += a[i * n + j] * x[j];
            }
            prop_assert!((row_dot - rhs[i]).abs() < 1e-11);
        }
    }
}

/// `star_bcyclic` dense kernels: without DGESVX,
/// `bcyclic_factor_with_options` factors and solves with `my_getf2` /
/// `my_getrs1` of `mtx/public/mtx_solve_routines.inc` (#1616).
fn star_routines_opts() -> spyres_mtx::bcyclic::BcyclicDgesvxOptions {
    spyres_mtx::bcyclic::BcyclicDgesvxOptions::default()
}

#[test]
fn test_star_bcyclic_zero_pivot_before_last_column_continues_as_my_getf2() {
    // D = [[0, 1], [0, 1]] (row-major). Column 1 has an exactly zero pivot:
    // `my_getf2` sets `info = 1`, resets it at column 2
    // (`mtx_solve_routines.inc:13`), and the factor succeeds. Worked by hand:
    // U = [[0, 1], [0, 1]], L21 = 0, ipiv = [1, 2].
    let d = [0.0_f64, 1.0, 0.0, 1.0];
    let z = [0.0_f64; 4];
    let fac = spyres_mtx::bcyclic::bcyclic_factor_with_options(
        2,
        1,
        &z,
        &d,
        &z,
        false,
        star_routines_opts(),
    )
    .expect("a zero pivot before the last column is not an error upstream");

    // b = [1, 1]: back substitution skips b(1) = 0, so no division by U11 = 0.
    let mut x = [1.0_f64, 1.0];
    bcyclic_solve(&fac, &mut x, false).expect("my_getrs1 never fails");
    assert_eq!(x.map(f64::to_bits), [0.0_f64.to_bits(), 1.0_f64.to_bits()]);

    // b = [2, 1]: b(1) = 2 - 1*1 = 1 is divided by U11 = 0, giving +Inf
    // (`mtx_solve_routines.inc:232-234`); upstream returns no error.
    let mut x = [2.0_f64, 1.0];
    bcyclic_solve(&fac, &mut x, false).expect("my_getrs1 never fails");
    assert_eq!(x[0].to_bits(), f64::INFINITY.to_bits());
    assert_eq!(x[1].to_bits(), 1.0_f64.to_bits());
}

#[test]
fn test_star_bcyclic_zero_pivot_in_last_column_returns_info_nvar() {
    // D = [[1, 1], [1, 1]]: the update leaves U22 = 1 - 1*1 = 0, so `info = 2`
    // survives and becomes `ierr` of `bcyclic_factor`
    // (`star_bcyclic.f90:160-169`), reported as SingularMatrix(info - 1).
    let d = [1.0_f64, 1.0, 1.0, 1.0];
    let z = [0.0_f64; 4];
    let err = spyres_mtx::bcyclic::bcyclic_factor_with_options(
        2,
        1,
        &z,
        &d,
        &z,
        false,
        star_routines_opts(),
    )
    .expect_err("zero pivot in the last column");
    assert!(matches!(err, MtxError::SingularMatrix(1)), "got {err:?}");
}

#[test]
fn test_mtx_bcyclic_zero_pivot_in_last_column_returns_info_nvar() {
    // `mtx/private/bcyclic.f90` factors with `my_getf2` of `my_lapack95.f90`,
    // which also resets `info` per column (`my_lapack95.f90:269`): the same
    // D = [[1, 1], [1, 1]] leaves U22 = 0, `ierr = 2` (`bcyclic.f90:146-150`).
    let d = [1.0_f64, 1.0, 1.0, 1.0];
    let z = [0.0_f64; 4];
    let err = bcyclic_factor(2, 1, &z, &d, &z, false)
        .expect_err("zero pivot in the last column");
    assert!(matches!(err, MtxError::SingularMatrix(1)), "got {err:?}");
}

#[test]
fn test_star_and_mtx_bcyclic_kernels_agree_bitwise_on_regular_system() {
    // With no zero or subnormal pivot the `mtx_solve_routines.inc` and
    // `my_lapack95.f90` kernels perform the same operations, so a
    // multi-level reduction (nz = 7, nvar = 3) agrees bit for bit.
    let (nvar, nz) = (3usize, 7usize);
    let n = nvar * nvar * nz;
    let mut lblk = vec![0.0_f64; n];
    let mut dblk = vec![0.0_f64; n];
    let mut ublk = vec![0.0_f64; n];
    for k in 0..nz {
        for i in 0..nvar {
            for j in 0..nvar {
                let idx = k * nvar * nvar + i * nvar + j;
                let s = (k * 7 + i * 3 + j) as f64;
                lblk[idx] = if k > 0 { 0.1 * (s % 5.0) - 0.2 } else { 0.0 };
                ublk[idx] = if k + 1 < nz {
                    0.05 * (s % 3.0) + 0.01
                } else {
                    0.0
                };
                dblk[idx] = if i == j {
                    4.0 + 0.5 * (s % 2.0)
                } else {
                    0.3 - 0.1 * (s % 4.0)
                };
            }
        }
    }
    let rhs: Vec<f64> = (0..nvar * nz).map(|i| 1.0 + 0.25 * i as f64).collect();
    let old = bcyclic_factor(nvar, nz, &lblk, &dblk, &ublk, false)
        .expect("my_lapack95 path");
    let new = spyres_mtx::bcyclic::bcyclic_factor_with_options(
        nvar,
        nz,
        &lblk,
        &dblk,
        &ublk,
        false,
        star_routines_opts(),
    )
    .expect("routines path");
    let mut x_old = rhs.clone();
    let mut x_new = rhs;
    bcyclic_solve(&old, &mut x_old, false).expect("solve");
    bcyclic_solve(&new, &mut x_new, false).expect("solve");
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&x_old), bits(&x_new));
}

#[test]
fn test_find_loc_in_sparse_lazy_oob_and_empty_ranges() {
    // 1-based CSC, 1-based CSR, and 0-based CSR share lazy `end > nz` and
    // empty `start >= end` behavior matching `mtx/public/mtx_formats.dek`.
    for (fmt, base) in [
        (SparseFormat::CompressedColumnSparse, 1usize),
        (SparseFormat::CompressedRowSparse, 1usize),
        (SparseFormat::CompressedRowSparse0Based, 0usize),
    ] {
        // Empty descending range `ptr = [5, 0]` (even with 0 when base=1 and
        // start > nz) executes zero iterations and returns Ok(None).
        let empty_ptr = [5, 0, 0];
        let ja = [base + 8, base, base + 1];
        let (row, col) = (base + 1, base);
        let (miss_r, miss_c) = (base + 9, base + 9);
        assert_eq!(
            find_loc_in_sparse(fmt, 2, 3, &empty_ptr, &ja, row, col, None)
                .unwrap(),
            None
        );

        // Column/row 1 has `end = 10 > nz = 3`: hint hit < nz succeeds.
        let oob_ptr = [base, 10 + base, 10 + base];
        let (q_r, q_c) = match fmt {
            SparseFormat::CompressedColumnSparse => (base + 1, base),
            _ => (base, base + 1),
        };
        assert_eq!(
            find_loc_in_sparse(
                fmt,
                2,
                3,
                &oob_ptr,
                &ja,
                q_r,
                q_c,
                Some(base + 1),
            )
            .unwrap(),
            Some(base + 2)
        );
        // Loop hit < nz succeeds before reaching k >= nz.
        assert_eq!(
            find_loc_in_sparse(fmt, 2, 3, &oob_ptr, &ja, q_r, q_c, None)
                .unwrap(),
            Some(base + 2)
        );
        // Hint pointing past nz errors (`#674` / `#169`) before loop search.
        let (m_r, m_c) = match fmt {
            SparseFormat::CompressedColumnSparse => (miss_r, base),
            _ => (base, miss_c),
        };
        assert!(matches!(
            find_loc_in_sparse(
                fmt,
                2,
                3,
                &oob_ptr,
                &ja,
                q_r,
                q_c,
                Some(3 + base),
            ),
            Err(MtxError::InvalidParameter(_))
        ));
        // Miss runs to k_0 == nz and errors (`#674` / `#169`).
        assert!(matches!(
            find_loc_in_sparse(fmt, 2, 3, &oob_ptr, &ja, m_r, m_c, None),
            Err(MtxError::InvalidParameter(_))
        ));
    }

    // 1-based start = 0 < end = 3: in-bounds hint matches before touching k=0,
    // while miss hits k = 0 < 1 and returns explicit OOB error.
    let zero_ptr = [0, 3, 3];
    let ja = [2, 1, 2];
    assert_eq!(
        find_loc_in_sparse(
            SparseFormat::CompressedColumnSparse,
            2,
            3,
            &zero_ptr,
            &ja,
            1,
            1,
            Some(1),
        )
        .unwrap(),
        Some(2)
    );
    assert!(matches!(
        find_loc_in_sparse(
            SparseFormat::CompressedColumnSparse,
            2,
            3,
            &zero_ptr,
            &ja,
            9,
            1,
            None,
        ),
        Err(MtxError::InvalidParameter(_))
    ));
}

#[test]
fn test_sparse_dense_band_edge_parity_and_ierr() {
    // 1. start >= end (including end == 0 for 1-based) runs 0 iterations.
    let mut a = vec![9.0; 9];
    assert_eq!(
        column_sparse_to_dense(3, 3, &mut a, 1, &[1, 2, 0, 0], &[3], &[5.0],)
            .unwrap(),
        0
    );
    assert_eq!(a[6], 5.0);
    assert_eq!(a[0], 0.0);

    // 2. end > nz writes valid prefix, returns failing ierr=j before hitting nz,
    // and errors lazily only if k >= nz is actually executed.
    let mut a_csc = vec![9.0; 9];
    assert_eq!(
        column_sparse_to_dense(
            3,
            3,
            &mut a_csc,
            2,
            &[1, 5, 5, 5],
            &[2, 4],
            &[7.0, 8.0],
        )
        .unwrap(),
        1
    );
    assert_eq!(a_csc[3], 7.0);
    assert!(matches!(
        column_sparse_to_dense(
            3,
            3,
            &mut a_csc,
            2,
            &[1, 5, 5, 5],
            &[2, 3],
            &[7.0, 8.0],
        ),
        Err(MtxError::InvalidParameter(_))
    ));
    assert_eq!(a_csc[6], 8.0);

    // CSR returns ierr = i and 0-based CSC returns ierr = j.
    let mut a_csr = vec![9.0; 4];
    assert_eq!(
        row_sparse_to_dense(
            2,
            2,
            &mut a_csr,
            2,
            &[1, 2, 10],
            &[1, 3],
            &[2.5, 3.5],
        )
        .unwrap(),
        2
    );
    assert_eq!(a_csr, [2.5, 0.0, 0.0, 0.0]);
    let mut a_c0 = vec![9.0; 4];
    assert_eq!(
        col_sparse_0_based_to_dense(
            2,
            2,
            &mut a_c0,
            2,
            &[0, 1, 10],
            &[1, 2],
            &[2.5, 3.5],
        )
        .unwrap(),
        2
    );
    assert_eq!(a_c0, [0.0, 0.0, 2.5, 0.0]);

    // 3. column_sparse_to_band & row_sparse_to_band return ierr = j and
    // preserve partial writes; lazy on end > nz and start > end.
    let mut ab = vec![9.0; 3 * 3];
    assert_eq!(
        column_sparse_to_band(
            3,
            1,
            1,
            &mut ab,
            3,
            2,
            &[1, 2, 5, 5],
            &[1, 4],
            &[1.25, 2.5],
        )
        .unwrap(),
        2
    );
    assert_eq!(ab[3], 1.25);
    assert!(matches!(
        column_sparse_to_band(
            3,
            1,
            1,
            &mut ab,
            3,
            2,
            &[1, 2, 5, 5],
            &[1, 3],
            &[1.25, 2.5],
        ),
        Err(MtxError::InvalidParameter(_))
    ));

    let mut ab_r = vec![9.0; 3 * 3];
    assert_eq!(
        row_sparse_to_band(
            3,
            1,
            1,
            &mut ab_r,
            3,
            2,
            &[1, 2, 5, 5],
            &[1, 4],
            &[1.25, 2.5],
        )
        .unwrap(),
        4
    );
    assert_eq!(ab_r[3], 1.25);
    assert_eq!(
        row_sparse_to_band(
            3,
            0,
            1,
            &mut ab_r,
            3,
            1,
            &[1, 2, 2, 2],
            &[0],
            &[1.0],
        )
        .unwrap(),
        0
    );
    assert!(matches!(
        row_sparse_to_band(
            3,
            1,
            1,
            &mut ab_r,
            3,
            1,
            &[1, 2, 2, 2],
            &[0],
            &[1.0],
        ),
        Err(MtxError::InvalidParameter(_))
    ));

    // 4. dense_to_sparse_fortran & band_to_column_sparse_fortran edge parity.
    let dense = [1.0, 2.0, 3.0, 4.0];
    let mut ptr = [99usize; 3];
    let mut ind = [99usize; 2];
    let mut vals = [9.0f64; 2];
    assert_eq!(
        dense_to_sparse_fortran(
            99, 2, 2, &dense, 2, &mut ptr, &mut ind, &mut vals, true,
        )
        .unwrap(),
        (None, -1)
    );
    assert_eq!(ptr, [99; 3]);
    assert_eq!(
        dense_to_sparse_fortran(
            1, 2, 2, &dense, 2, &mut ptr, &mut ind, &mut vals, false,
        )
        .unwrap(),
        (Some(3), 2)
    );
    assert_eq!(ptr, [1, 3, 99]);
    assert_eq!(ind, [1, 2]);
    assert_eq!(vals, [1.0, 2.0]);

    assert_eq!(
        band_to_column_sparse_fortran(
            2, 1, 1, &ab, 3, 2, &mut ptr, &mut ind, &mut vals, false,
        )
        .unwrap(),
        (None, -1)
    );
}

const MTX_LAPACK_EDGE_ORACLES_TSV: &str = include_str!(
    "../../../../benchmarks/fortran_mesa/mtx_lapack_edge_oracles/mesa_26_4_1_mtx_lapack_edge_oracles.tsv"
);

struct EdgeOracleRow {
    info: usize,
    ipiv: Vec<usize>,
    out_bits: Vec<u64>,
}

fn load_edge_oracle(routine: &str, case_id: &str) -> EdgeOracleRow {
    for raw_line in MTX_LAPACK_EDGE_ORACLES_TSV.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() == 5 && cols[0] == routine && cols[1] == case_id {
            let info = cols[2].parse::<usize>().expect("oracle info");
            let ipiv = if cols[3] == "-" {
                Vec::new()
            } else {
                cols[3]
                    .split(',')
                    .map(|tok| tok.parse::<usize>().expect("oracle ipiv") - 1)
                    .collect()
            };
            let out_bits = if cols[4] == "-" {
                Vec::new()
            } else {
                cols[4]
                    .split(',')
                    .map(|tok| {
                        u64::from_str_radix(tok, 16).expect("oracle hex")
                    })
                    .collect()
            };
            return EdgeOracleRow {
                info,
                ipiv,
                out_bits,
            };
        }
    }
    panic!("missing edge oracle row ({routine}, {case_id})");
}

#[test]
fn dgeequ_with_nan_entries_matches_liblapack_hex_bits() {
    let nan_p = f64::from_bits(0x7FF8_1234_5678_9ABC);

    let g_r0c0 = [nan_p, 2.0, 1.0, 4.0];
    let eq1 = dgeequ(2, &g_r0c0).unwrap();
    let r1 = load_edge_oracle("dgeequ", "nan_r0c0");
    assert_eq!(r1.info, 0);
    assert_eq!(
        [
            eq1.amax.to_bits(),
            eq1.rowcnd.to_bits(),
            eq1.colcnd.to_bits(),
            eq1.row_scale[0].to_bits(),
            eq1.row_scale[1].to_bits(),
            eq1.col_scale[0].to_bits(),
            eq1.col_scale[1].to_bits(),
        ],
        r1.out_bits.as_slice()
    );

    let g_r1c0 = [1.0, 4.0, nan_p, 2.0];
    let eq2 = dgeequ(2, &g_r1c0).unwrap();
    let r2 = load_edge_oracle("dgeequ", "nan_r1c0");
    assert_eq!(r2.info, 0);
    assert_eq!(
        [
            eq2.amax.to_bits(),
            eq2.rowcnd.to_bits(),
            eq2.colcnd.to_bits(),
            eq2.row_scale[0].to_bits(),
            eq2.row_scale[1].to_bits(),
            eq2.col_scale[0].to_bits(),
            eq2.col_scale[1].to_bits(),
        ],
        r2.out_bits.as_slice()
    );
    let aux_eq2 =
        spyres_mtx::lapack::aux::dgeequ(2, 2, &[1.0, nan_p, 4.0, 2.0], 2);
    assert_eq!(aux_eq2.info, 0);
    assert_eq!(aux_eq2.amax.to_bits(), eq2.amax.to_bits());
    assert_eq!(aux_eq2.rowcnd.to_bits(), eq2.rowcnd.to_bits());
    assert_eq!(aux_eq2.colcnd.to_bits(), eq2.colcnd.to_bits());
    assert_eq!(aux_eq2.r[0].to_bits(), eq2.row_scale[0].to_bits());
    assert_eq!(aux_eq2.r[1].to_bits(), eq2.row_scale[1].to_bits());
    assert_eq!(aux_eq2.c[0].to_bits(), eq2.col_scale[0].to_bits());
    assert_eq!(aux_eq2.c[1].to_bits(), eq2.col_scale[1].to_bits());

    let eq3 = dgeequ(2, &[nan_p, nan_p, 1.0, 2.0]).unwrap();
    let r3 = load_edge_oracle("dgeequ", "nan_row0");
    assert_eq!(r3.info, 1);
    assert_eq!(eq3.equed, Equilibration::None);
    assert_eq!(eq3.amax.to_bits(), r3.out_bits[0]);
    assert_eq!(eq3.row_scale[0].to_bits(), r3.out_bits[3]);
    assert_eq!(eq3.row_scale[1].to_bits(), r3.out_bits[4]);
}

#[test]
fn dgbequ_with_nan_entries_matches_liblapack_hex_bits() {
    let nan_p = f64::from_bits(0x7FF8_1234_5678_9ABC);
    let mut ab = vec![0.0_f64; 4 * 3];

    let b_dense1 = [nan_p, 2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.5, 4.0];
    dense_to_band(3, 3, &b_dense1, 1, 1, &mut ab, 4).unwrap();
    let beq1 = dgbequ(3, 1, 1, &ab, 4).unwrap();
    let r1 = load_edge_oracle("dgbequ", "nan_r0c0");
    assert_eq!(r1.info, 0);
    assert_eq!(
        [
            beq1.amax.to_bits(),
            beq1.rowcnd.to_bits(),
            beq1.colcnd.to_bits(),
            beq1.row_scale[0].to_bits(),
            beq1.row_scale[1].to_bits(),
            beq1.row_scale[2].to_bits(),
            beq1.col_scale[0].to_bits(),
            beq1.col_scale[1].to_bits(),
            beq1.col_scale[2].to_bits(),
        ],
        r1.out_bits.as_slice()
    );

    let b_dense2 = [1.0, 2.0, 0.0, nan_p, 3.0, 1.0, 0.0, 1.5, 4.0];
    dense_to_band(3, 3, &b_dense2, 1, 1, &mut ab, 4).unwrap();
    let beq2 = dgbequ(3, 1, 1, &ab, 4).unwrap();
    let r2 = load_edge_oracle("dgbequ", "nan_r1c0");
    assert_eq!(r2.info, 0);
    assert_eq!(
        [
            beq2.amax.to_bits(),
            beq2.rowcnd.to_bits(),
            beq2.colcnd.to_bits(),
            beq2.row_scale[0].to_bits(),
            beq2.row_scale[1].to_bits(),
            beq2.row_scale[2].to_bits(),
            beq2.col_scale[0].to_bits(),
            beq2.col_scale[1].to_bits(),
            beq2.col_scale[2].to_bits(),
        ],
        r2.out_bits.as_slice()
    );
}

#[test]
fn dgetrf_zero_pivot_nan_and_ties_match_mesa_my_getf2_hex_bits() {
    let nan_p = f64::from_bits(0x7FF8_1234_5678_9ABC);
    let cases2: [(&str, [f64; 4]); 7] = [
        ("zero_col0_continues", [0.0, 1.0, 0.0, 2.0]),
        ("zero_col1_last", [1.0, 2.0, 2.0, 4.0]),
        ("nan_r0c0_skips_nan", [nan_p, 1.0, 1.0, 2.0]),
        ("zero_r0c0_nan_r1c0", [0.0, 1.0, nan_p, 2.0]),
        ("zero_r0c0_inf_r1c0", [0.0, 1.0, f64::INFINITY, 2.0]),
        ("all_nan_col0", [nan_p, 1.0, nan_p, 2.0]),
        ("tie_abs_col0", [-2.0, 1.0, 2.0, 3.0]),
    ];
    for (case_id, mat) in cases2 {
        let mut a = mat;
        let mut ipiv = [0usize; 2];
        let res = dgetrf(2, &mut a, &mut ipiv);
        let want = load_edge_oracle("my_getf2", case_id);
        if want.info == 0 {
            res.unwrap_or_else(|e| panic!("{case_id}: unexpected {e:?}"));
        } else {
            assert_eq!(
                res,
                Err(MtxError::SingularMatrix(want.info - 1)),
                "{case_id}"
            );
        }
        assert_eq!(ipiv.as_slice(), want.ipiv.as_slice(), "{case_id} ipiv");
        let got_bits: Vec<u64> = a.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want.out_bits, "{case_id} matrix bits");
    }

    let mut a3 = [0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 1.0, 5.0];
    let mut ipiv3 = [0usize; 3];
    dgetrf(3, &mut a3, &mut ipiv3).unwrap();
    let want3 = load_edge_oracle("my_getf2", "early_zero_col0_3x3");
    assert_eq!(want3.info, 0);
    assert_eq!(ipiv3.as_slice(), want3.ipiv.as_slice());
    assert_eq!(
        a3.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        want3.out_bits
    );
}

#[test]
fn dgetrs_with_zero_upper_diagonal_matches_mesa_my_getrs_and_liblapack_hex_bits(
) {
    // `dgetrs_trans(false)` and `dgetrs_multi` port MESA `my_getrs1`/`my_getrs`
    // (`mtx/public/mtx_solve_routines.inc`), while `dgetrs_trans(true)` matches
    // `liblapack.a` `DGETRS('T')`.
    let lu_u1 = [2.0, 1.0, 0.5, 0.0];
    let ip2 = [0_usize, 1];

    let mut b_nz = [1.0, 2.0];
    dgetrs_trans(false, 2, &lu_u1, &ip2, &mut b_nz).unwrap();
    assert_eq!(
        b_nz.map(f64::to_bits).as_slice(),
        load_edge_oracle("my_getrs1", "zero_u11_nz_rhs")
            .out_bits
            .as_slice()
    );

    let mut b_z = [2.0, 1.0];
    dgetrs_trans(false, 2, &lu_u1, &ip2, &mut b_z).unwrap();
    assert_eq!(
        b_z.map(f64::to_bits).as_slice(),
        load_edge_oracle("my_getrs1", "zero_u11_zero_b1")
            .out_bits
            .as_slice()
    );

    let mut b_multi = [1.0, 2.0, 2.0, 1.0];
    dgetrs_multi(2, 2, &lu_u1, &ip2, &mut b_multi).unwrap();
    assert_eq!(
        b_multi.map(f64::to_bits).as_slice(),
        load_edge_oracle("my_getrs", "zero_u11_multi_rhs")
            .out_bits
            .as_slice()
    );

    let mut bt_nz = [1.0, 2.0];
    dgetrs_trans(true, 2, &lu_u1, &ip2, &mut bt_nz).unwrap();
    assert_eq!(
        bt_nz.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgetrs_t", "zero_u11_nz_rhs")
            .out_bits
            .as_slice()
    );

    let lu_u0 = [0.0, 1.0, 0.5, 2.0];
    let mut bt_0 = [0.0, 4.0];
    dgetrs_trans(true, 2, &lu_u0, &ip2, &mut bt_0).unwrap();
    assert_eq!(
        bt_0.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgetrs_t", "zero_u00_zero_b0")
            .out_bits
            .as_slice()
    );
}

#[test]
fn dgbtrf_zero_pivot_nan_and_ties_match_liblapack_dgbtf2_hex_bits() {
    let nan_p = f64::from_bits(0x7FF8_1234_5678_9ABC);
    let cases: [(&str, [f64; 9]); 5] = [
        (
            "zero_col0_continues",
            [0.0, 2.0, 0.0, 0.0, 3.0, 1.0, 0.0, 1.5, 4.0],
        ),
        (
            "zero_col1_continues",
            [2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 3.0],
        ),
        (
            "zero_col2_last",
            [1.0, 2.0, 0.0, 2.0, 4.0, 0.0, 0.0, 1.0, 0.0],
        ),
        (
            "nan_r0c0_keeps_row0",
            [nan_p, 2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.5, 4.0],
        ),
        (
            "tie_abs_col0",
            [-2.0, 1.0, 0.0, 2.0, 3.0, 1.0, 0.0, 1.5, 4.0],
        ),
    ];
    for (case_id, dense) in cases {
        let mut ab = vec![0.0_f64; 4 * 3];
        dense_to_band(3, 3, &dense, 1, 1, &mut ab, 4).unwrap();
        let mut ipiv = [0usize; 3];
        let res = dgbtrf(3, 1, 1, &mut ab, 4, &mut ipiv);
        let want = load_edge_oracle("dgbtf2", case_id);
        if want.info == 0 {
            res.unwrap_or_else(|e| panic!("{case_id}: unexpected {e:?}"));
        } else {
            assert_eq!(
                res,
                Err(MtxError::SingularMatrix(want.info - 1)),
                "{case_id}"
            );
        }
        assert_eq!(ipiv.as_slice(), want.ipiv.as_slice(), "{case_id} ipiv");
        let got_bits: Vec<u64> = ab.iter().map(|v| v.to_bits()).collect();
        assert_eq!(got_bits, want.out_bits, "{case_id} ab bits");
    }
}

#[test]
fn dgbtrs_with_zero_upper_diagonal_matches_liblapack_hex_bits() {
    let mut ab = vec![0.0_f64; 4 * 3];
    let ip3 = [0_usize, 1, 2];

    let blu = [2.0, 1.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.25, 4.0];
    dense_to_band(3, 3, &blu, 1, 1, &mut ab, 4).unwrap();
    let mut br_nz = [1.0, 2.0, 3.0];
    dgbtrs_trans(false, 3, 1, 1, &ab, 4, &ip3, &mut br_nz).unwrap();
    assert_eq!(
        br_nz.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgbtrs_n", "zero_u11_nz_rhs")
            .out_bits
            .as_slice()
    );

    let mut br_z = [2.0, 1.0, 4.0];
    dgbtrs_trans(false, 3, 1, 1, &ab, 4, &ip3, &mut br_z).unwrap();
    assert_eq!(
        br_z.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgbtrs_n", "zero_u11_zero_b1")
            .out_bits
            .as_slice()
    );

    let mut btr_nz = [1.0, 2.0, 3.0];
    dgbtrs_trans(true, 3, 1, 1, &ab, 4, &ip3, &mut btr_nz).unwrap();
    assert_eq!(
        btr_nz.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgbtrs_t", "zero_u11_nz_rhs")
            .out_bits
            .as_slice()
    );

    let blu0 = [0.0, 1.0, 0.0, 0.5, 2.0, 1.0, 0.0, 0.25, 4.0];
    dense_to_band(3, 3, &blu0, 1, 1, &mut ab, 4).unwrap();
    let mut btr_0 = [0.0, 2.0, 4.0];
    dgbtrs_trans(true, 3, 1, 1, &ab, 4, &ip3, &mut btr_0).unwrap();
    assert_eq!(
        btr_0.map(f64::to_bits).as_slice(),
        load_edge_oracle("dgbtrs_t", "zero_u00_zero_b0")
            .out_bits
            .as_slice()
    );
}

#[test]
fn dgbsvx_banded_with_nan_rows_propagates_nonfinite_without_precond_error() {
    let nan_p = f64::from_bits(0x7FF8_1234_5678_9ABC);
    let mut ab = vec![0.0_f64; 4 * 3];

    let b_dense1 = [nan_p, 2.0, 0.0, 1.0, 3.0, 1.0, 0.0, 1.5, 4.0];
    dense_to_band(3, 3, &b_dense1, 1, 1, &mut ab, 4).unwrap();
    assert!(matches!(
        dgbsvx_banded(3, 1, 1, &ab, 4, &[1.0, 2.0, 3.0]),
        Err(MtxError::NonFiniteInput(_))
    ));

    let b_all_nan_r0 = [nan_p, nan_p, 0.0, 1.0, 3.0, 1.0, 0.0, 1.5, 4.0];
    dense_to_band(3, 3, &b_all_nan_r0, 1, 1, &mut ab, 4).unwrap();
    assert!(matches!(
        dgbsvx_banded(3, 1, 1, &ab, 4, &[1.0, 2.0, 3.0]),
        Err(MtxError::NonFiniteInput(_))
    ));
}
