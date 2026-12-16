# SPDX-License-Identifier: GPL-3.0-or-later
"""Targeted branch, oracle, and error-path tests for ``spyres.mtx``."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.mtx import band, block_tridiag, dense, sparse


def test_dense_lu_reconstruct_xa_and_error_paths() -> None:
    """Exercise dense pivoting products, rcond zero case, and errors."""
    # Upper diagonal swaps first and second rows under partial pivoting.
    a = np.array(
        [[0.5, 2.0, -1.0], [4.0, 1.0, 0.5], [1.0, -3.0, 2.0]], dtype=np.float64
    )
    lu, ipiv = dense.dgetrf(a)
    x = np.array([1.2, -0.5, 2.0], dtype=np.float64)
    b_mat = np.array([[1.0, 2.0], [-1.0, 0.5], [3.0, -1.0]], dtype=np.float64)

    np.testing.assert_allclose(
        dense.lu_factored_square_mv(lu, ipiv, x), a @ x, atol=1e-12
    )
    np.testing.assert_allclose(
        dense.lu_factored_square_mm(lu, ipiv, b_mat), a @ b_mat, atol=1e-12
    )
    c = np.array([0.5, -1.0, 2.5], dtype=np.float64)
    np.testing.assert_allclose(
        dense.multiply_xa(a, x, c=c), x @ a + c, atol=1e-12
    )
    assert dense.rcond_dense(np.zeros((2, 2)), np.eye(2), [0, 1]) == 0.0

    for bad_a in (np.ones((2, 3)), np.empty((0, 0)), np.array([[np.nan]])):
        with pytest.raises(ValueError):
            dense.dgetrf(bad_a)

    with pytest.raises(ValueError):
        dense.dgetrf(np.zeros((2, 2)))
    with pytest.raises(ValueError):
        dense.dgetrs(np.ones((2, 3)), [0, 1], np.ones(2))
    with pytest.raises(ValueError):
        dense.dgetrs(np.eye(2), [0, 5], np.ones(2))
    with pytest.raises(ValueError):
        dense.dgetrs(np.array([[1.0, 0.0], [0.0, 0.0]]), [0, 1], np.ones(2))
    with pytest.raises(ValueError):
        dense.multiply_xa(a, np.ones(2))
    with pytest.raises(ValueError):
        dense.multiply_xa(a, x, c=np.ones(2))
    with pytest.raises(ValueError):
        dense.lu_factored_square_mv(lu, ipiv, b_mat)
    with pytest.raises(ValueError):
        dense.lu_factored_square_mm(lu, ipiv, np.ones((2, 2)))
    with pytest.raises(ValueError):
        dense.lu_factored_square_mm(lu, np.array([0, 99, 2]), b_mat)


def test_band_conversions_pivoting_and_error_paths() -> None:
    """Exercise banded roundtrips, compact xa, pivoted solve, and errors."""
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
    np.testing.assert_allclose(
        band.band_to_dense(ab_min, kl, ku), a, atol=1e-12
    )
    np.testing.assert_allclose(
        band.band_to_dense(ab_solve, kl, ku), a, atol=1e-12
    )

    rhs = np.array([1.0, -2.0, 3.5, 0.5], dtype=np.float64)
    lu_ab, ipiv = band.dgbtrf(ab_solve, kl, ku)
    sol = band.solve_banded(ab_solve, kl, ku, rhs)
    np.testing.assert_allclose(a @ sol, rhs, atol=1e-12)
    rc = band.rcond_banded(ab_solve, lu_ab, kl, ku, ipiv)
    assert 0.0 < rc <= 1.0
    assert (
        band.rcond_banded(np.zeros_like(ab_solve), lu_ab, kl, ku, ipiv) == 0.0
    )

    x_vec = np.array([1.5, -0.5, 2.0, -1.0], dtype=np.float64)
    # Compact band format puts A[i, j] at ab[ku + i - j, j].
    np.testing.assert_allclose(
        band.band_multiply_xa(ab_min, kl, ku, x_vec), x_vec @ a, atol=1e-12
    )
    assert (
        band.band_multiply_xa(np.zeros((2, 0)), kl, ku, np.zeros(0)).size == 0
    )

    for call_args in (
        (np.ones((2, 3)), 1, 1),
        (np.eye(3), -1, 1),
        (np.eye(3), 1, 1, 1),
    ):
        with pytest.raises(ValueError):
            band.dense_to_band(*call_args)

    with pytest.raises(ValueError):
        band.band_to_dense(np.zeros((2, 0)), 0, 0)
    with pytest.raises(ValueError):
        band.band_to_dense(np.zeros((1, 3)), 1, 1)
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((3, 3)), 1, 1, np.zeros(2))
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((3, 3)), -1, 1, np.zeros(3))
    with pytest.raises(ValueError):
        band.band_multiply_xa(np.zeros((2, 4)), 1, 1, np.zeros(4))
    with pytest.raises(ValueError):
        band.dgbtrf(np.zeros((4, 0)), 1, 1)
    with pytest.raises(ValueError):
        band.dgbtrf(ab_min, kl, ku)
    bad_ab = ab_solve.copy()
    bad_ab[0, 0] = np.nan
    with pytest.raises(ValueError):
        band.dgbtrf(bad_ab, kl, ku)
    with pytest.raises(ValueError):
        band.dgbtrf(np.zeros_like(ab_solve), kl, ku)
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, kl, ku, ipiv, np.ones(2))
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, -1, ku, ipiv, rhs)
    with pytest.raises(ValueError):
        band.dgbtrs(lu_ab, kl, ku, np.array([0, 1, 99, 3]), rhs)
    with pytest.raises(ValueError):
        band.dgbtrs(bad_ab, kl, ku, ipiv, rhs)
    sing_lu = lu_ab.copy()
    sing_lu[sing_lu.shape[0] - 1 - kl, 2] = 0.0
    with pytest.raises(ValueError):
        band.dgbtrs(sing_lu, kl, ku, ipiv, rhs)


def test_block_tridiag_factor_solve_backends_and_errors() -> None:
    """Verify block Thomas/bcyclic/JAX solvers and block error handling."""
    rng = np.random.default_rng(7)
    nz, nvar = 5, 4
    lblk = 0.1 * rng.standard_normal((nz, nvar, nvar))
    dblk = 4.0 * np.eye(nvar)[None, :, :] + 0.1 * rng.standard_normal(
        (nz, nvar, nvar)
    )
    ublk = 0.1 * rng.standard_normal((nz, nvar, nvar))
    rhs_2d = rng.standard_normal((nz, nvar))
    rhs_1d = rhs_2d.reshape(-1)

    d_fac, u_fac, ipiv = block_tridiag.block_thomas_factor(lblk, dblk, ublk)
    sol_2d = block_tridiag.block_thomas_solve(lblk, d_fac, u_fac, ipiv, rhs_2d)
    sol_1d = block_tridiag.block_thomas_solve(lblk, d_fac, u_fac, ipiv, rhs_1d)
    np.testing.assert_allclose(sol_1d.reshape(nz, nvar), sol_2d, atol=1e-13)
    np.testing.assert_allclose(
        block_tridiag.block_dble_mv(lblk, dblk, ublk, sol_2d),
        rhs_2d,
        atol=1e-12,
    )

    for backend in ("rust", "jax"):
        np.testing.assert_allclose(
            block_tridiag.block_multiply_xa(
                lblk, dblk, ublk, rhs_2d, backend=backend
            ),
            block_tridiag.block_multiply_xa(
                lblk, dblk, ublk, rhs_2d, backend="rust"
            ),
            atol=1e-12,
        )
        for method in ("thomas", "bcyclic"):
            sol_m = block_tridiag.solve_block_tridiagonal(
                lblk, dblk, ublk, rhs_2d, method=method, backend=backend
            )
            np.testing.assert_allclose(sol_m, sol_2d, atol=1e-11)

    sol_ffi = block_tridiag.solve_block_tridiagonal_jax(
        jnp.asarray(lblk),
        jnp.asarray(dblk),
        jnp.asarray(ublk),
        jnp.asarray(rhs_2d),
        solver_mode="rust_ffi",
    )
    np.testing.assert_allclose(np.asarray(sol_ffi), sol_2d, atol=1e-11)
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

    with pytest.raises(ValueError):
        block_tridiag.block_thomas_factor(lblk[:2], dblk, ublk)
    bad_d = dblk.copy()
    bad_d[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        block_tridiag.block_thomas_factor(lblk, bad_d, ublk)
    with pytest.raises(ValueError):
        block_tridiag.block_dble_mv(lblk, dblk, ublk, np.ones(2))
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal(
            lblk,
            dblk,
            ublk,
            rhs_2d,
            method="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal(
            lblk, dblk, ublk, np.full_like(rhs_2d, np.nan)
        )
    with pytest.raises(ValueError):
        block_tridiag.solve_block_tridiagonal_jax(
            jnp.asarray(lblk),
            jnp.asarray(dblk),
            jnp.asarray(ublk),
            jnp.asarray(rhs_2d),
            solver_mode="invalid",  # type: ignore[arg-type]
        )


def test_sparse_lookup_and_error_paths() -> None:
    """Verify 1-based CSR/CSC find_loc_in_sparse and conversion validation."""
    a = np.array(
        [[1.0, 2.0, 0.0], [0.0, 3.0, 4.0], [5.0, 0.0, 6.0]], dtype=np.float64
    )
    rowptr, colind, vals = sparse.dense_to_row_sparse(a)
    np.testing.assert_allclose(
        sparse.row_sparse_to_dense(3, rowptr, colind, vals), a, atol=1e-15
    )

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

    with pytest.raises(ValueError):
        sparse.dense_to_row_sparse(np.ones((2, 3)))
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(0, [1], [], [])
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, [1, 2], colind, vals)
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, [1, 5, 2, 7], colind, vals)
    with pytest.raises(ValueError):
        sparse.row_sparse_to_dense(3, rowptr, [1, 99, 2, 3, 1, 3], vals)
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE, 3, [1, 2], colind, 1, 1
        )
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE, 3, rowptr, colind, 0, 1
        )
    with pytest.raises(ValueError):
        sparse.find_loc_in_sparse(
            sparse.SparseFormat.COMPRESSED_ROW_SPARSE,
            3,
            [1, 9, 9, 9],
            colind,
            1,
            1,
        )
