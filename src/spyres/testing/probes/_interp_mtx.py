# SPDX-License-Identifier: GPL-3.0-or-later
"""Level-2 hex probes for ``interp_1d``, ``mtx``, and ``interp_2d``."""

from __future__ import annotations

import pathlib

import numpy as np

from spyres import _rust
from spyres.testing.probes import _hex_helpers


def _solve_dense_list(
    a_rows: list[list[float]], b_vals: list[float]
) -> list[float]:
    """Solve ``A * x = b`` via ``spyres._rust.mtx_solve_dense``."""
    a_arr = np.asarray(a_rows, dtype=np.float64)
    b_arr = np.asarray(b_vals, dtype=np.float64)
    x_arr = np.asarray(
        _rust.mtx_solve_dense(
            len(b_vals), np.ascontiguousarray(a_arr.ravel()), b_arr
        ),
        dtype=np.float64,
    )
    return [float(v) for v in x_arr]


def _probe_interp_1d(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Verify all 234 ``interp_1d`` ``f64``/``f32`` test-suite values."""
    return _hex_helpers.compare_hex_suite(
        hex_root,
        "interp_1d",
        _rust.interp_1d_test_suite_values(),
        "All 234 interp_1d f64/f32 test-suite outputs at 0 ULP.",
    )


def _probe_mtx(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Verify all 22 ``mtx/test/src/test_square.f90`` LU and product outputs."""
    a1 = [
        [1.80, 2.88, 2.05, 0.00],
        [5.25, -2.95, -0.95, -3.80],
        [0.00, 0.00, -2.90, -1.04],
        [-1.11, 0.00, -0.59, 0.80],
    ]
    b1 = [4.35, 5.05, 3.04, -2.05]
    a2_1 = [[3.14, 7.50, 0.00], [4.10, 3.20, 0.30], [0.00, 1.00, 4.10]]
    b2_1 = [1.0, 2.0, 3.0]
    a2_2 = [[4.70, 6.20, 0.00], [3.20, 0.00, 0.31], [0.00, 3.10, 0.00]]
    b2_2 = [1.1, 2.1, 3.1]
    a3_2 = [[0.00, 3.10, 0.00], [4.70, 6.20, 0.00], [3.20, 0.00, 0.31]]

    actual: list[float] = []
    for a_mat, b_vec in ((a1, b1), (a2_1, b2_1), (a2_2, b2_2)):
        actual.extend(_solve_dense_list(a_mat, b_vec))

    for a_mat, b_vec in ((a2_1, b2_1), (a3_2, b2_2)):
        x_sol = _solve_dense_list(a_mat, b_vec)
        a_col_flat = [
            float(v)
            for v in np.asfortranarray(a_mat, dtype=np.float64).ravel(order="F")
        ]
        prod = _rust.mtx_dgemv(len(b_vec), a_col_flat, x_sol)
        actual.extend(b_vec)
        actual.extend(float(v) for v in prod)

    return _hex_helpers.compare_hex_suite(
        hex_root,
        "mtx",
        actual,
        (
            "All 22 test_square1/2/inv rows at 0 ULP (16 computed LU/dgemv "
            "outputs + 6 echoed RHS vector literals B1, B2)."
        ),
    )


def _probe_interp_2d(hex_root: pathlib.Path) -> _hex_helpers.ProbeOutcome:
    """Verify all 104 ``interp_2d`` ``f64_arr``/``f64``/``f32`` outputs."""
    return _hex_helpers.compare_hex_suite(
        hex_root,
        "interp_2d",
        _rust.interp_2d_test_suite_values(),
        "All 104 interp_2d f64_arr/f64/f32 test outputs at 0 ULP.",
    )
