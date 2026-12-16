# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition branch, oracle, and error tests for ``spyres.mtx``."""

from __future__ import annotations

from typing import Literal

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.mtx import band, block_tridiag, dense, sparse


def _dense_pivot_fixture() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return square matrix requiring pivoting alongside a vector and matrix."""
    a = np.array(
        [[0.5, 2.0, -1.0], [4.0, 1.0, 0.5], [1.0, -3.0, 2.0]],
        dtype=np.float64,
    )
    x = np.array([1.2, -0.5, 2.0], dtype=np.float64)
    b_mat = np.array([[1.0, 2.0], [-1.0, 0.5], [3.0, -1.0]], dtype=np.float64)
    return a, x, b_mat


def _band_tridiag_fixture() -> tuple[
    np.ndarray, int, int, np.ndarray, np.ndarray
]:
    """Return a 4x4 diagonally dominant tridiagonal system and compact band."""
    a = np.array(
        [
            [0.2, 1.5, 0.0, 0.0],
            [3.0, 0.1, -2.0, 0.0],
            [0.0, 4.0, 0.5, 1.0],
            [0.0, 0.0, 2.5, 3.5],
        ],
        dtype=np.float64,
    )
    kl, ku = 1, 1
    ab_min = band.dense_to_band(a, kl, ku)
    ab_solve = band.dense_to_band(a, kl, ku, ldab=2 * kl + ku + 1)
    return a, kl, ku, ab_min, ab_solve


def _block_tridiag_fixture() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Return a diagonally dominant 5x(4x4) block-tridiagonal system."""
    rng = np.random.default_rng(7)
    nz, nvar = 5, 4
    lblk = 0.1 * rng.standard_normal((nz, nvar, nvar))
    dblk = 4.0 * np.eye(nvar)[None, :, :] + 0.1 * rng.standard_normal(
        (nz, nvar, nvar)
    )
    ublk = 0.1 * rng.standard_normal((nz, nvar, nvar))
    rhs_2d = rng.standard_normal((nz, nvar))
    return lblk, dblk, ublk, rhs_2d


def _sparse_csr_fixture() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Return a 3x3 sparse matrix and its 1-based CSR arrays."""
    a = np.array(
        [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]],
        dtype=np.float64,
    )
    rowptr, colind, vals = sparse.dense_to_row_sparse(a)
    return a, rowptr, colind, vals


def test_lu_factored_square_mv_with_pivoted_lu_reconstructs_ax() -> None:
    """Factored square matvec matches A @ x under partial pivoting."""
    a, x, _ = _dense_pivot_fixture()
    lu, ipiv = dense.dgetrf(a)
    np.testing.assert_allclose(
        dense.lu_factored_square_mv(lu, ipiv, x), a @ x, atol=1e-12
    )


def test_lu_factored_square_mm_with_pivoted_lu_reconstructs_ab() -> None:
    """Factored square matmul matches A @ B under partial pivoting."""
    a, _, b_mat = _dense_pivot_fixture()
    lu, ipiv = dense.dgetrf(a)
    np.testing.assert_allclose(
        dense.lu_factored_square_mm(lu, ipiv, b_mat), a @ b_mat, atol=1e-12
    )


def test_multiply_xa_with_offset_c_returns_x_times_a_plus_c() -> None:
    """Dense x @ A + c honors non-zero bias vector c."""
    a, x, _ = _dense_pivot_fixture()
    c = np.array([0.5, -1.0, 2.5], dtype=np.float64)
    np.testing.assert_allclose(
        dense.multiply_xa(a, x, c=c), x @ a + c, atol=1e-12
    )


def test_rcond_dense_with_zero_matrix_returns_zero() -> None:
    """Reciprocal condition number vanishes for an exact zero matrix."""
    assert dense.rcond_dense(np.zeros((2, 2)), np.eye(2), [0, 1]) == 0.0


def test_dgetrf_with_non_square_matrix_raises_value_error() -> None:
    """LU factorization rejects non-square inputs."""
    with pytest.raises(ValueError):
        dense.dgetrf(np.ones((2, 3)))


def test_dgetrf_with_empty_matrix_raises_value_error() -> None:
    """LU factorization rejects zero-sized matrices."""
    with pytest.raises(ValueError):
        dense.dgetrf(np.empty((0, 0)))


def test_dgetrf_with_nan_entry_raises_value_error() -> None:
    """LU factorization rejects non-finite matrix entries."""
    with pytest.raises(ValueError):
        dense.dgetrf(np.array([[np.nan]]))


def test_dgetrf_with_zero_matrix_raises_singular_value_error() -> None:
    """LU factorization fails on an exactly zero matrix."""
    with pytest.raises(ValueError):
        dense.dgetrf(np.zeros((2, 2)))


def test_dgetrs_with_non_square_lu_raises_value_error() -> None:
    """LU solve rejects non-square factored matrices."""
    with pytest.raises(ValueError):
        dense.dgetrs(np.ones((2, 3)), [0, 1], np.ones(2))


def test_dgetrs_with_out_of_range_ipiv_raises_value_error() -> None:
    """LU solve rejects out-of-range pivot indices."""
    with pytest.raises(ValueError):
        dense.dgetrs(np.eye(2), [0, 5], np.ones(2))


def test_dgetrs_with_zero_diagonal_factor_raises_value_error() -> None:
    """LU solve rejects singular upper-triangular factors."""
    with pytest.raises(ValueError):
        dense.dgetrs(np.array([[1.0, 0.0], [0.0, 0.0]]), [0, 1], np.ones(2))


def test_multiply_xa_with_mismatched_x_length_raises_value_error() -> None:
    """multiply_xa rejects incompatible left vector length."""
    a, _, _ = _dense_pivot_fixture()
    with pytest.raises(ValueError):
        dense.multiply_xa(a, np.ones(2))


def test_multiply_xa_with_mismatched_c_length_raises_value_error() -> None:
    """multiply_xa rejects incompatible additive offset length."""
    a, x, _ = _dense_pivot_fixture()
    with pytest.raises(ValueError):
        dense.multiply_xa(a, x, c=np.ones(2))


def test_lu_factored_square_mv_with_2d_rhs_raises_value_error() -> None:
    """Factored matvec rejects non-1D vectors."""
    a, _, b_mat = _dense_pivot_fixture()
    lu, ipiv = dense.dgetrf(a)
    with pytest.raises(ValueError):
        dense.lu_factored_square_mv(lu, ipiv, b_mat)


def test_lu_factored_square_mm_with_wrong_rows_raises_value_error() -> None:
    """Factored matmul rejects incompatible row dimension."""
    a, _, _ = _dense_pivot_fixture()
    lu, ipiv = dense.dgetrf(a)
    with pytest.raises(ValueError):
        dense.lu_factored_square_mm(lu, ipiv, np.ones((2, 2)))


def test_lu_factored_square_mm_with_bad_ipiv_raises_value_error() -> None:
    """Factored matmul rejects invalid pivot index arrays."""
    a, _, b_mat = _dense_pivot_fixture()
    lu, _ = dense.dgetrf(a)
    with pytest.raises(ValueError):
        dense.lu_factored_square_mm(lu, np.array([0, 99, 2]), b_mat)


def test_band_to_dense_from_compact_and_solve_layouts_recovers_matrix() -> None:
    """band_to_dense reproduces A from both minimal and LAPACK ldab layouts."""
    a, kl, ku, ab_min, ab_solve = _band_tridiag_fixture()
    np.testing.assert_allclose(
        band.band_to_dense(ab_min, kl, ku), a, atol=1e-12
    )
    np.testing.assert_allclose(
        band.band_to_dense(ab_solve, kl, ku), a, atol=1e-12
    )


def test_solve_banded_with_pivoted_tridiagonal_satisfies_ax_equals_rhs() -> (
    None
):
    """Banded solve satisfies A @ sol == rhs to machine precision."""
    a, kl, ku, _, ab_solve = _band_tridiag_fixture()
    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    sol = band.solve_banded(ab_solve, kl, ku, rhs)
    np.testing.assert_allclose(a @ sol, rhs, atol=1e-12)


def test_rcond_banded_with_well_conditioned_and_zero_matrices() -> None:
    """Banded rcond lies in (0, 1] for invertible A and vanishes for zero A."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    rc = band.rcond_banded(ab_solve, lu_ab, kl, ku, ipiv)
    assert 0.0 < rc <= 1.0
    assert (
        band.rcond_banded(np.zeros_like(ab_solve), lu_ab, kl, ku, ipiv) == 0.0
    )


def test_band_multiply_xa_compact_layout_matches_dense_x_a() -> None:
    """Banded x @ A matches dense matrix product on compact layout."""
    a, kl, ku, ab_min, _ = _band_tridiag_fixture()
    x_vec = np.array([1.5, -0.5, 2.0, -1.0], dtype=np.float64)
    np.testing.assert_allclose(
        band.band_multiply_xa(ab_min, kl, ku, x_vec), x_vec @ a, atol=1e-12
    )


def test_band_multiply_xa_with_zero_width_returns_empty_array() -> None:
    """Zero-column banded matvec returns an empty array cleanly."""
    out = band.band_multiply_xa(np.zeros((2, 0)), 1, 1, np.zeros(0))
    assert out.size == 0


def test_dense_to_band_with_non_square_matrix_raises_value_error() -> None:
    """dense_to_band rejects rectangular inputs."""
    with pytest.raises(ValueError):
        band.dense_to_band(np.ones((2, 3)), 1, 1)


def test_dense_to_band_with_negative_kl_raises_value_error() -> None:
    """dense_to_band rejects negative lower bandwidth."""
    with pytest.raises(ValueError):
        band.dense_to_band(np.eye(3), -1, 1)


def test_dense_to_band_with_too_small_ldab_raises_value_error() -> None:
    """dense_to_band rejects leading dimension smaller than kl + ku + 1."""
    with pytest.raises(ValueError):
        band.dense_to_band(np.eye(3), 1, 1, 1)


def test_band_to_dense_with_zero_width_raises_value_error() -> None:
    """band_to_dense rejects zero-column band storage."""
    with pytest.raises(ValueError):
        band.band_to_dense(np.zeros((2, 0)), 0, 0)


def test_band_to_dense_with_insufficient_rows_raises_value_error() -> None:
    """band_to_dense rejects band storage with fewer than kl + ku + 1 rows."""
    with pytest.raises(ValueError):
        band.band_to_dense(np.zeros((1, 3)), 1, 1)


def test_band_multiply_xa_with_wrong_x_len_raises_value_error() -> None:
    """band_multiply_xa rejects mismatched left vector length."""
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((3, 3)), 1, 1, np.zeros(2))


def test_band_multiply_xa_with_negative_kl_raises_value_error() -> None:
    """band_multiply_xa rejects negative bandwidth."""
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((3, 3)), -1, 1, np.zeros(3))


def test_band_multiply_xa_with_insufficient_rows_raises_value_error() -> None:
    """band_multiply_xa rejects band arrays shorter than kl + ku + 1."""
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((2, 4)), 1, 1, np.zeros(4))


def test_dgbtrf_with_empty_band_raises_value_error() -> None:
    """Banded LU factorization rejects empty arrays."""
    with pytest.raises(ValueError):
        band.dgbtrf(np.zeros((4, 0)), 1, 1)


def test_dgbtrf_with_compact_ldab_raises_value_error() -> None:
    """Banded LU factorization rejects arrays without kl super-fill rows."""
    _, kl, ku, ab_min, _ = _band_tridiag_fixture()
    with pytest.raises(ValueError):
        band.dgbtrf(ab_min, kl, ku)


def test_dgbtrf_with_nan_entry_raises_value_error() -> None:
    """Banded LU factorization rejects non-finite entries."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    bad_ab = ab_solve.copy()
    bad_ab[0, 0] = np.nan
    with pytest.raises(ValueError):
        band.dgbtrf(bad_ab, kl, ku)


def test_dgbtrf_with_zero_band_raises_singular_value_error() -> None:
    """Banded LU factorization rejects singular zero arrays."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    with pytest.raises(ValueError):
        band.dgbtrf(np.zeros_like(ab_solve), kl, ku)


def test_dgbtrs_with_rhs_length_mismatch_raises_value_error() -> None:
    """Banded solve rejects RHS vectors whose length differs from n."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, kl, ku, ipiv, np.ones(2))


def test_dgbtrs_with_negative_kl_raises_value_error() -> None:
    """Banded solve rejects negative lower bandwidth."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, -1, ku, ipiv, rhs)


def test_dgbtrs_with_bad_ipiv_raises_value_error() -> None:
    """Banded solve rejects out-of-range pivot arrays."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, _ = band.dgbtrf(ab_solve, kl, ku)
    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, kl, ku, np.array([0, 1, 99, 3]), rhs)


def test_dgbtrs_with_nan_factor_raises_value_error() -> None:
    """Banded solve rejects non-finite factored arrays."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    bad_ab = lu_ab.copy()
    bad_ab[0, 0] = np.nan
    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    with pytest.raises(ValueError):
        band.dgbtrs(bad_ab, kl, ku, ipiv, rhs)


def test_dgbtrs_with_zero_diagonal_factor_raises_value_error() -> None:
    """Banded solve rejects factored arrays with a zero U diagonal."""
    _, kl, ku, _, ab_solve = _band_tridiag_fixture()
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    sing_lu = lu_ab.copy()
    sing_lu[sing_lu.shape[0] - 1 - kl, 2] = 0.0
    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    with pytest.raises(ValueError):
        band.dgbtrs(sing_lu, kl, ku, ipiv, rhs)


def test_block_thomas_solve_1d_and_2d_rhs_reconstructs_b() -> None:
    """Block Thomas solve satisfies A @ x == rhs for both 1D and 2D RHS."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    nz, nvar = rhs_2d.shape
    d_fac, u_fac, ipiv = block_tridiag.block_thomas_factor(lblk, dblk, ublk)
    sol_2d = block_tridiag.block_thomas_solve(lblk, d_fac, u_fac, ipiv, rhs_2d)
    sol_1d = block_tridiag.block_thomas_solve(
        lblk, d_fac, u_fac, ipiv, rhs_2d.reshape(-1)
    )
    np.testing.assert_allclose(sol_1d.reshape(nz, nvar), sol_2d, atol=1e-13)
    np.testing.assert_allclose(
        block_tridiag.block_dble_mv(lblk, dblk, ublk, sol_2d),
        rhs_2d,
        atol=1e-12,
    )


def test_block_multiply_xa_jax_backend_matches_rust_backend() -> None:
    """JAX block_multiply_xa reproduces the Rust backend output."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    np.testing.assert_allclose(
        block_tridiag.block_multiply_xa(
            lblk, dblk, ublk, rhs_2d, backend="jax"
        ),
        block_tridiag.block_multiply_xa(
            lblk, dblk, ublk, rhs_2d, backend="rust"
        ),
        atol=1e-12,
    )


@pytest.mark.parametrize("backend", ["rust", "jax"])
@pytest.mark.parametrize("method", ["thomas", "bcyclic"])
def test_solve_block_tridiagonal_methods_match_thomas_reference(
    backend: Literal["rust", "jax"],
    method: Literal["thomas", "bcyclic"],
) -> None:
    """Thomas and bcyclic solvers agree across Rust and JAX backends."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    d_fac, u_fac, ipiv = block_tridiag.block_thomas_factor(lblk, dblk, ublk)
    ref = block_tridiag.block_thomas_solve(lblk, d_fac, u_fac, ipiv, rhs_2d)
    sol = block_tridiag.solve_block_tridiagonal(
        lblk,
        dblk,
        ublk,
        rhs_2d,
        method=method,
        backend=backend,
    )
    np.testing.assert_allclose(sol, ref, atol=1e-11)


def test_solve_block_tridiagonal_jax_rust_ffi_matches_thomas_reference() -> (
    None
):
    """Direct JAX rust_ffi solver mode matches the Thomas reference."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    d_fac, u_fac, ipiv = block_tridiag.block_thomas_factor(lblk, dblk, ublk)
    ref = block_tridiag.block_thomas_solve(lblk, d_fac, u_fac, ipiv, rhs_2d)
    sol_ffi = block_tridiag.solve_block_tridiagonal_jax(
        jnp.asarray(lblk),
        jnp.asarray(dblk),
        jnp.asarray(ublk),
        jnp.asarray(rhs_2d),
        solver_mode="rust_ffi",
    )
    np.testing.assert_allclose(np.asarray(sol_ffi), ref, atol=1e-11)


def test_solve_block_tridiagonal_jax_single_zone_matches_dense_solve() -> None:
    """Single-block scan solve matches direct numpy dense solve."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    sol_nz1 = block_tridiag.solve_block_tridiagonal_jax(
        jnp.asarray(lblk[:1]),
        jnp.asarray(dblk[:1]),
        jnp.asarray(ublk[:1]),
        jnp.asarray(rhs_2d[:1]),
        solver_mode="scan",
    )
    np.testing.assert_allclose(
        np.asarray(sol_nz1[0]), np.linalg.solve(dblk[0], rhs_2d[0]), atol=1e-12
    )


def test_block_thomas_factor_with_mismatched_lblk_raises_value_error() -> None:
    """Block Thomas factorization rejects block count mismatches."""
    lblk, dblk, ublk, _ = _block_tridiag_fixture()
    with pytest.raises(ValueError):
        block_tridiag.block_thomas_factor(lblk[:2], dblk, ublk)


def test_block_thomas_factor_with_nan_dblk_raises_value_error() -> None:
    """Block Thomas factorization rejects non-finite diagonal blocks."""
    lblk, dblk, ublk, _ = _block_tridiag_fixture()
    bad_d = dblk.copy()
    bad_d[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        block_tridiag.block_thomas_factor(lblk, bad_d, ublk)


def test_block_dble_mv_with_wrong_x_length_raises_value_error() -> None:
    """Block matvec rejects mismatched state vector length."""
    lblk, dblk, ublk, _ = _block_tridiag_fixture()
    with pytest.raises(ValueError):
        block_tridiag.block_dble_mv(lblk, dblk, ublk, np.ones(2))


def test_solve_block_tridiagonal_with_invalid_method_raises_value_error() -> (
    None
):
    """Block tridiagonal dispatcher rejects unsupported method names."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal(
            lblk,
            dblk,
            ublk,
            rhs_2d,
            method="invalid",  # type: ignore[arg-type]
        )


def test_solve_block_tridiagonal_with_nan_rhs_raises_value_error() -> None:
    """Block tridiagonal solve rejects non-finite RHS arrays."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal(
            lblk, dblk, ublk, np.full_like(rhs_2d, np.nan)
        )


def test_solve_block_tridiagonal_jax_with_bad_mode_raises_value_error() -> None:
    """JAX block tridiagonal wrapper rejects unknown solver_mode strings."""
    lblk, dblk, ublk, rhs_2d = _block_tridiag_fixture()
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal_jax(
            jnp.asarray(lblk),
            jnp.asarray(dblk),
            jnp.asarray(ublk),
            jnp.asarray(rhs_2d),
            solver_mode="invalid",  # type: ignore[arg-type]
        )


def test_row_sparse_to_dense_roundtrip_recovers_original_matrix() -> None:
    """CSR round-trip recovers the exact dense matrix entries."""
    a, rowptr, colind, vals = _sparse_csr_fixture()
    np.testing.assert_allclose(
        sparse.row_sparse_to_dense(3, rowptr, colind, vals), a, atol=1e-15
    )


def test_find_loc_in_sparse_returns_one_based_index_and_uses_hint() -> None:
    """1-based CSR lookup finds present entries with or without hint."""
    _, rowptr, colind, _ = _sparse_csr_fixture()
    assert (
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE,
            3,
            rowptr,
            colind,
            2,
            2,
        )
        == 3
    )
    assert (
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE,
            3,
            rowptr,
            colind,
            2,
            3,
            hint=3,
        )
        == 4
    )


def test_find_loc_in_sparse_for_structural_zero_returns_none() -> None:
    """Lookup for a zero entry not stored in CSR returns None."""
    _, rowptr, colind, _ = _sparse_csr_fixture()
    assert (
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE,
            3,
            rowptr,
            colind,
            1,
            3,
        )
        is None
    )


def test_dense_to_row_sparse_with_non_square_raises_value_error() -> None:
    """CSR conversion rejects rectangular matrices."""
    with pytest.raises(ValueError):
        sparse.dense_to_row_sparse(np.ones((2, 3)))


def test_row_sparse_to_dense_with_zero_n_raises_value_error() -> None:
    """row_sparse_to_dense rejects non-positive dimension n."""
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(0, [1], [], [])


def test_row_sparse_to_dense_with_short_rowptr_raises_value_error() -> None:
    """row_sparse_to_dense rejects rowptr shorter than n + 1."""
    _, _, colind, vals = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, [1, 2], colind, vals)


def test_row_sparse_to_dense_with_non_monotone_rowptr_raises_value_error() -> (
    None
):
    """row_sparse_to_dense rejects decreasing row pointers."""
    _, _, colind, vals = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, [1, 5, 2, 7], colind, vals)


def test_row_sparse_to_dense_with_oob_colind_raises_value_error() -> None:
    """row_sparse_to_dense rejects column indices outside 1..n."""
    _, rowptr, _, vals = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, rowptr, [1, 99, 2, 3, 1, 3], vals)


def test_find_loc_in_sparse_with_short_rowptr_raises_value_error() -> None:
    """Sparse lookup rejects invalid pointer arrays."""
    _, _, colind, _ = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE, 3, [1, 2], colind, 1, 1
        )


def test_find_loc_in_sparse_with_zero_index_raises_value_error() -> None:
    """Sparse lookup rejects 0-based coordinates outside 1..n."""
    _, rowptr, colind, _ = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE, 3, rowptr, colind, 0, 1
        )


def test_find_loc_in_sparse_with_pointer_exceeding_colind_raises_error() -> (
    None
):
    """Sparse lookup rejects row pointers pointing past colind length."""
    _, _, colind, _ = _sparse_csr_fixture()
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE,
            3,
            [1, 9, 9, 9],
            colind,
            1,
            1,
        )
