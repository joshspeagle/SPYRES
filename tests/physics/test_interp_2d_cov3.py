# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition branch and oracle tests for ``spyres.interp_2d``."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from spyres.interp_2d import (
    akima_pd,
    bicub,
    bicub_eval,
    bipm,
    renka790,
    spline1d,
)


def _exact_cubic_1d(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return f(x), f'(x), f''(x) for exact cubic x^3 - 2x^2 + 3x - 1."""
    f = x**3 - 2.0 * x**2 + 3.0 * x - 1.0
    df = 3.0 * x**2 - 4.0 * x + 3.0
    d2f = 6.0 * x - 4.0
    return f, df, d2f


def _bicub_fixture() -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Any,
    bool,
    bool,
]:
    """Build bicubic exact polynomial surface, BCs, and JAX spline coeffs."""
    x = np.linspace(0.0, 1.5, 6)
    y = np.linspace(-0.5, 1.0, 5)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    z = (xx**3 - xx) * (yy**2 + 1.0)
    dz_dx = (3.0 * xx**2 - 1.0) * (yy**2 + 1.0)
    d2z_dy2 = 2.0 * (xx**3 - xx)
    c_jax, ilx, ily = bicub.interp_mkbicub_db(
        x,
        y,
        z,
        ibcxmin=bicub.BicubicBc.FIRST_DERIV,
        bcxmin=dz_dx[0, :],
        ibcxmax=bicub.BicubicBc.FIRST_DERIV,
        bcxmax=dz_dx[-1, :],
        ibcymin=bicub.BicubicBc.SECOND_DERIV,
        bcymin=d2z_dy2[:, 0],
        ibcymax=bicub.BicubicBc.SECOND_DERIV,
        bcymax=d2z_dy2[:, -1],
        backend="jax",
    )
    return x, y, z, dz_dx, d2z_dy2, c_jax, ilx, ily


def _bipm_fixture() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Build smooth 2D field and JAX/Rust BIPM coefficient tables."""
    x = np.linspace(0.0, 2.0, 6)
    y = np.linspace(-1.0, 2.0, 6)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    z = np.sin(0.7 * xx) + 0.3 * yy**2 + 0.1 * xx * yy
    c_jax = np.asarray(bipm.interp_mkbipm_db(x, y, z, backend="jax"))
    c_rust = np.asarray(bipm.interp_mkbipm_db(x, y, z, backend="rust"))
    return x, y, z, c_jax, c_rust


def _renka_cubic_scatter() -> tuple[
    np.ndarray, np.ndarray, np.ndarray, renka790.Cshep2Interpolant
]:
    """Build deterministic non-collinear scatter and Cshep2 interpolator."""
    n = 48
    k = np.arange(n, dtype=np.float64)
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    x = np.mod((k + 0.5) / n + 0.15 * np.sin(2.3 * k), 1.0)
    y = np.mod((k * (phi - 1.0)) + 0.12 * np.cos(1.7 * k), 1.0)
    f = x**3 - 2.0 * x * y**2 + y**2 + 3.0 * x - y + 1.0
    interp = renka790.interp_cshep2_db(x, y, f, nc=14, nw=18, nr=4)
    return x, y, f, interp


@pytest.mark.parametrize(
    "bc_code",
    [spline1d.BicubicBc.NOT_A_KNOT, spline1d.BicubicBc.DIVIDED_DIFF_3],
)
def test_spline1d_with_exact_cubic_bc_reproduces_d2y(
    bc_code: spline1d.BicubicBc,
) -> None:
    """Not-a-knot and 3rd divided-difference BCs match exact cubic d2y."""
    x = np.linspace(0.0, 1.0, 6)
    y, _, d2y = _exact_cubic_1d(x)
    fxx, _ = spline1d.interp_mkspline_db(x, y, ibcxmin=bc_code, ibcxmax=bc_code)
    np.testing.assert_allclose(np.asarray(fxx), d2y, atol=1e-11, rtol=1e-11)


def test_spline1d_with_first_deriv_bc_reproduces_exact_cubic_d2y() -> None:
    """Clamped first-derivative BCs recover exact cubic second derivatives."""
    x = np.linspace(0.0, 1.0, 6)
    y, dy, d2y = _exact_cubic_1d(x)
    fxx, _ = spline1d.interp_mkspline_db(
        x,
        y,
        ibcxmin=spline1d.BicubicBc.FIRST_DERIV,
        bcxmin=float(dy[0]),
        ibcxmax=spline1d.BicubicBc.FIRST_DERIV,
        bcxmax=float(dy[-1]),
    )
    np.testing.assert_allclose(np.asarray(fxx), d2y, atol=1e-11, rtol=1e-11)


def test_spline1d_with_second_deriv_bc_reproduces_exact_cubic_d2y() -> None:
    """Fixed second-derivative BCs recover exact cubic second derivatives."""
    x = np.linspace(0.0, 1.0, 6)
    y, _, d2y = _exact_cubic_1d(x)
    fxx, _ = spline1d.interp_mkspline_db(
        x,
        y,
        ibcxmin=spline1d.BicubicBc.SECOND_DERIV,
        bcxmin=float(d2y[0]),
        ibcxmax=spline1d.BicubicBc.SECOND_DERIV,
        bcxmax=float(d2y[-1]),
    )
    np.testing.assert_allclose(np.asarray(fxx), d2y, atol=1e-11, rtol=1e-11)


@pytest.mark.parametrize(
    ("bcl", "bcr"),
    [
        (
            spline1d.BicubicBc.ZERO_FIRST_DERIV,
            spline1d.BicubicBc.ZERO_SECOND_DERIV,
        ),
        (spline1d.BicubicBc.DIVIDED_DIFF_1, spline1d.BicubicBc.DIVIDED_DIFF_2),
    ],
)
def test_spline1d_with_homogeneous_and_dd_bcs_returns_finite_coeffs(
    bcl: spline1d.BicubicBc,
    bcr: spline1d.BicubicBc,
) -> None:
    """Homogeneous derivative and 1st/2nd DD BCs produce finite coefficients."""
    x = np.linspace(0.0, 1.0, 6)
    y, _, _ = _exact_cubic_1d(x)
    fxx, _ = spline1d.interp_mkspline_db(x, y, ibcxmin=bcl, ibcxmax=bcr)
    assert np.all(np.isfinite(np.asarray(fxx)))


def test_spline1d_with_periodic_bc_matches_endpoint_curvatures() -> None:
    """Periodic spline matches second derivatives across both endpoints."""
    xp = np.linspace(0.0, 2.0 * np.pi, 17)
    yp = np.sin(xp)
    fxx_per, _ = spline1d.interp_mkspline_db(
        xp,
        yp,
        ibcxmin=spline1d.BicubicBc.PERIODIC,
        ibcxmax=spline1d.BicubicBc.PERIODIC,
    )
    np.testing.assert_allclose(
        float(fxx_per[0]), float(fxx_per[-1]), atol=1e-12
    )


def test_splinck_db_with_single_point_returns_true() -> None:
    """Single-point grid passes monotonicity check and flags uniform."""
    assert spline1d.splinck_db(np.array([2.0]), 1e-3, "x") is True


def test_splinck_db_with_2d_input_raises_value_error() -> None:
    """splinck_db rejects non-1D coordinate arrays."""
    with pytest.raises(ValueError):
        spline1d.splinck_db(np.ones((2, 2)), 1e-3, "x")


def test_splinck_db_with_non_increasing_grid_raises_value_error() -> None:
    """splinck_db rejects non-monotone coordinate grids."""
    with pytest.raises(ValueError):
        spline1d.splinck_db(np.array([0.0, 2.0, 1.0]), 1e-3, "x")


def test_reshape_grid_2d_with_size_mismatch_raises_value_error() -> None:
    """reshape_grid_2d rejects arrays whose length != nx * ny."""
    with pytest.raises(ValueError):
        spline1d.reshape_grid_2d(np.zeros(5), 2, 3, "z")


def test_reshape_grid_2d_with_nan_entry_raises_value_error() -> None:
    """reshape_grid_2d rejects non-finite entries."""
    with pytest.raises(ValueError):
        spline1d.reshape_grid_2d(np.array([1.0, np.nan, 2.0, 3.0]), 2, 2, "z")


def test_interp_mkspline_db_with_too_few_points_raises_value_error() -> None:
    """1D spline construction requires at least 2 grid points."""
    x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x[:1], x[:1])


def test_interp_mkspline_db_with_invalid_bc_code_raises_value_error() -> None:
    """1D spline construction rejects invalid boundary condition codes."""
    x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x, x, ibcxmin=99)


def test_interp_mkspline_db_with_length_mismatch_raises_value_error() -> None:
    """1D spline construction rejects mismatched x and y lengths."""
    x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x, x[:4])


@pytest.mark.parametrize("backend", ["jax", "rust"])
def test_bicub_with_exact_polynomial_and_inhomogeneous_bcs_matches_derivs(
    backend: str,
) -> None:
    """Both JAX and Rust bicubic evaluators recover f and all partial derivs."""
    x, y, _, _, _, c_jax, ilx, ily = _bicub_fixture()
    xq, yq = 0.72, 0.31
    ev = bicub_eval.interp_evbicub_db(
        xq,
        yq,
        x,
        y,
        ilx,
        ily,
        c_jax,
        backend=backend,  # type: ignore[arg-type]
    )
    f_ref = (xq**3 - xq) * (yq**2 + 1.0)
    fx_ref = (3.0 * xq**2 - 1.0) * (yq**2 + 1.0)
    fy_ref = (xq**3 - xq) * (2.0 * yq)
    fxx_ref = (6.0 * xq) * (yq**2 + 1.0)
    fyy_ref = 2.0 * (xq**3 - xq)
    fxy_ref = (3.0 * xq**2 - 1.0) * (2.0 * yq)
    np.testing.assert_allclose(float(ev.f), f_ref, atol=1e-11)
    np.testing.assert_allclose(float(ev.df_dx), fx_ref, atol=1e-11)
    np.testing.assert_allclose(float(ev.df_dy), fy_ref, atol=1e-11)
    np.testing.assert_allclose(float(ev.d2f_dx2), fxx_ref, atol=1e-10)
    np.testing.assert_allclose(float(ev.d2f_dy2), fyy_ref, atol=1e-10)
    np.testing.assert_allclose(float(ev.d2f_dxdy), fxy_ref, atol=1e-10)


def test_interp_mkbicub_db_with_empty_bc_array_accepts_default_zeros() -> None:
    """Empty bcxmin array triggers zero-padded default handling."""
    x, y, z, _, _, _, _, _ = _bicub_fixture()
    c_empty_bc, _, _ = bicub.interp_mkbicub_db(
        x, y, z, bcxmin=np.array([], dtype=np.float64), backend="jax"
    )
    assert c_empty_bc.shape == (6, 5, 4)


def test_interp_mkbicub_db_with_wrong_bc_length_raises_value_error() -> None:
    """Bicubic constructor rejects boundary arrays of incorrect length."""
    x, y, z, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub.interp_mkbicub_db(
            x,
            y,
            z,
            ibcxmin=bicub.BicubicBc.FIRST_DERIV,
            bcxmin=np.zeros(2),
            backend="jax",
        )


def test_interp_mkbicub_db_with_nan_bcymin_raises_value_error() -> None:
    """Bicubic constructor rejects non-finite boundary derivative values."""
    x, y, z, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub.interp_mkbicub_db(
            x,
            y,
            z,
            ibcymin=bicub.BicubicBc.SECOND_DERIV,
            bcymin=np.array([np.nan] + [0.0] * (x.size - 1)),
            backend="jax",
        )


def test_herm2xy_db_with_small_x_grid_raises_value_error() -> None:
    """herm2xy_db requires at least 2 points in x."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(0.5, 0.2, x[:1], y, True, True)


def test_herm2xy_db_with_x_out_of_range_raises_value_error() -> None:
    """herm2xy_db rejects query x outside [x[0], x[-1]]."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(-5.0, 0.2, x, y, True, True)


def test_herm2xy_db_with_y_out_of_range_raises_value_error() -> None:
    """herm2xy_db rejects query y outside [y[0], y[-1]]."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(0.5, 5.0, x, y, True, True)


def test_herm2xy_db_with_nan_query_raises_value_error() -> None:
    """herm2xy_db rejects non-finite query coordinates."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(np.nan, 0.2, x, y, True, True)


def test_interp_evbicub_db_with_small_grid_raises_value_error() -> None:
    """Bicubic evaluation rejects grids smaller than 4 points in x."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x[:3], y, False, False, np.zeros((3, 5, 4)), backend="jax"
        )


def test_interp_evbicub_db_with_bad_coeff_shape_raises_value_error() -> None:
    """Bicubic evaluation rejects coefficient arrays not sized (nx, ny, 4)."""
    x, y, _, _, _, _, _, _ = _bicub_fixture()
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x, y, False, False, np.zeros((2, 2, 4)), backend="jax"
        )


def test_interp_evbicub_db_with_nan_coeffs_raises_value_error() -> None:
    """Bicubic evaluation rejects non-finite spline coefficient arrays."""
    x, y, _, _, _, c_jax, _, _ = _bicub_fixture()
    bad_c = np.zeros_like(c_jax)
    bad_c[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x, y, False, False, bad_c, backend="jax"
        )


def test_interp_mkbipm_db_jax_matches_rust_coeffs() -> None:
    """JAX and Rust BIPM spline tables match across the 2D grid."""
    _, _, _, c_jax, c_rust = _bipm_fixture()
    np.testing.assert_allclose(c_jax, c_rust, atol=1e-12)


@pytest.mark.parametrize("yq", [-0.85, 0.45, 1.75])
def test_interp_evbipm_db_jax_matches_rust_across_y_stencils(
    yq: float,
) -> None:
    """BIPM evaluator matches across lower, interior, and upper y stencils."""
    x, y, _, c_jax, c_rust = _bipm_fixture()
    v_j = float(bipm.interp_evbipm_db(0.83, yq, x, y, c_jax, backend="jax"))
    v_r = float(bipm.interp_evbipm_db(0.83, yq, x, y, c_rust, backend="rust"))
    np.testing.assert_allclose(v_j, v_r, atol=1e-12)


def test_interp_mkbipm_db_with_short_x_raises_value_error() -> None:
    """BIPM constructor requires at least 4 grid points per axis."""
    x, y, z, _, _ = _bipm_fixture()
    with pytest.raises(ValueError):
        bipm.interp_mkbipm_db(x[:3], y, z[:3, :], backend="jax")


def test_interp_evbipm_db_with_short_x_raises_value_error() -> None:
    """BIPM evaluator rejects grids shorter than 4 points."""
    x, y, _, c_jax, _ = _bipm_fixture()
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(0.5, 0.5, x[:3], y, c_jax[:3], backend="jax")


def test_interp_evbipm_db_with_bad_coeff_shape_raises_value_error() -> None:
    """BIPM evaluator rejects mismatched coefficient array shapes."""
    x, y, _, _, _ = _bipm_fixture()
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(
            0.5, 0.5, x, y, np.zeros((2, 2, 4)), backend="jax"
        )


def test_interp_evbipm_db_with_nan_query_raises_value_error() -> None:
    """BIPM evaluator rejects non-finite query coordinates."""
    x, y, _, c_jax, _ = _bipm_fixture()
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(np.nan, 0.5, x, y, c_jax, backend="jax")


def test_interp_evbipm_db_with_oob_query_raises_value_error() -> None:
    """BIPM evaluator rejects query coordinates outside domain bounds."""
    x, y, _, c_jax, _ = _bipm_fixture()
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(5.0, 0.5, x, y, c_jax, backend="jax")


def test_renka790_cshep2_value_gradient_and_hessian_recover_exact_cubic() -> (
    None
):
    """Cshep2 value, gradient, and Hessian recover exact cubic polynomial."""
    _, _, _, interp = _renka_cubic_scatter()
    px, py = 0.41, 0.63
    f_ref = px**3 - 2.0 * px * py**2 + py**2 + 3.0 * px - py + 1.0
    fx_ref = 3.0 * px**2 - 2.0 * py**2 + 3.0
    fy_ref = -4.0 * px * py + 2.0 * py - 1.0
    fxx_ref = 6.0 * px
    fxy_ref = -4.0 * py
    fyy_ref = -4.0 * px + 2.0

    np.testing.assert_allclose(
        renka790.interp_cs2val_db(interp, px, py), f_ref, atol=1e-9
    )
    v, gx, gy = renka790.interp_cs2grd_db(interp, px, py)
    np.testing.assert_allclose((v, gx, gy), (f_ref, fx_ref, fy_ref), atol=1e-9)
    hv, hgx, hgy, hxx, hxy, hyy = renka790.cs2hes_db(interp, px, py)
    np.testing.assert_allclose(
        (hv, hgx, hgy, hxx, hxy, hyy),
        (f_ref, fx_ref, fy_ref, fxx_ref, fxy_ref, fyy_ref),
        atol=1e-8,
    )


def test_renka790_cs2hes_at_exact_node_returns_exact_data_value() -> None:
    """Evaluating Hessian at a data node returns f_k without 0/0 NaN."""
    x, y, f, interp = _renka_cubic_scatter()
    h_node = renka790.cs2hes_db(interp, float(x[5]), float(y[5]))
    np.testing.assert_allclose(h_node[0], float(f[5]), atol=1e-12)


def test_renka790_cs2hes_far_outside_support_returns_zeros() -> None:
    """Evaluating outside all influence radii returns all zero tuple."""
    _, _, _, interp = _renka_cubic_scatter()
    assert renka790.cs2hes_db(interp, 100.0, 100.0) == (0.0,) * 6


def test_renka790_with_small_scatter_caps_neighbor_search_cleanly() -> None:
    """Small N=16 scatter yields finite Cshep2 values without error."""
    x, y, f, _ = _renka_cubic_scatter()
    interp_small = renka790.interp_cshep2_db(
        x[:16], y[:16], f[:16], nc=10, nw=12, nr=3
    )
    assert np.isfinite(renka790.interp_cs2val_db(interp_small, 0.4, 0.4))


def test_renka790_with_too_few_points_raises_value_error() -> None:
    """Cshep2 rejects fewer than 10 scattered points."""
    x, y, f, _ = _renka_cubic_scatter()
    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(x[:9], y[:9], f[:9])


def test_renka790_with_nc_too_small_raises_value_error() -> None:
    """Cshep2 rejects invalid neighbor parameter nc < 9."""
    x, y, f, _ = _renka_cubic_scatter()
    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(x, y, f, nc=5, nw=10, nr=4)


def test_renka790_with_duplicate_nodes_raises_value_error() -> None:
    """Cshep2 rejects duplicate (x, y) sample nodes."""
    x, y, f, _ = _renka_cubic_scatter()
    dup_x = x[:14].copy()
    dup_y = y[:14].copy()
    dup_x[1] = dup_x[0]
    dup_y[1] = dup_y[0]
    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(dup_x, dup_y, f[:14], nc=10, nw=10, nr=3)


def test_akima_rgpd3p_on_2x2_bilinear_grid_recovers_exact_partials() -> None:
    """Akima 2x2 branch recovers exact bilinear partial derivatives."""
    x2 = np.array([0.0, 2.0])
    y2 = np.array([-1.0, 3.0])
    xx2, yy2 = np.meshgrid(x2, y2, indexing="ij")
    z2 = 1.0 + 2.0 * xx2 - 3.0 * yy2 + 0.5 * xx2 * yy2
    p2 = np.asarray(akima_pd.rgpd3p_db(x2, y2, z2))
    np.testing.assert_allclose(p2[:, :, 0], 2.0 + 0.5 * yy2, atol=1e-12)
    np.testing.assert_allclose(p2[:, :, 1], -3.0 + 0.5 * xx2, atol=1e-12)
    np.testing.assert_allclose(p2[:, :, 2], 0.5, atol=1e-12)


def test_akima_rgpd3p_on_3x3_quadratic_grid_recovers_exact_partials() -> None:
    """Akima 3x3 branch recovers exact quadratic partial derivatives."""
    x3 = np.array([0.0, 0.7, 1.5])
    y3 = np.array([0.0, 1.0, 2.2])
    xx3, yy3 = np.meshgrid(x3, y3, indexing="ij")
    z3 = xx3**2 + 2.0 * yy3**2 - xx3 * yy3 + 3.0 * xx3 - yy3 + 1.0
    p3 = np.asarray(akima_pd.rgpd3p_db(x3, y3, z3))
    np.testing.assert_allclose(p3[:, :, 0], 2.0 * xx3 - yy3 + 3.0, atol=1e-11)
    np.testing.assert_allclose(p3[:, :, 1], 4.0 * yy3 - xx3 - 1.0, atol=1e-11)
    np.testing.assert_allclose(p3[:, :, 2], -1.0, atol=1e-11)


def test_akima_rgpd3p_on_6x6_trig_grid_returns_finite_derivatives() -> None:
    """Akima general >=4x4 branch returns finite derivatives on 6x6 grid."""
    x6 = np.linspace(0.0, 1.0, 6)
    y6 = np.linspace(0.0, 1.0, 6)
    xx6, yy6 = np.meshgrid(x6, y6, indexing="ij")
    z6 = np.sin(2.0 * xx6) * np.cos(1.5 * yy6)
    p6 = np.asarray(akima_pd.rgpd3p_db(x6, y6, z6))
    assert p6.shape == (6, 6, 3) and np.all(np.isfinite(p6))


def test_akima_rgpd3p_with_single_x_point_raises_value_error() -> None:
    """Akima estimator requires at least 2 points along each grid axis."""
    y2 = np.array([-1.0, 3.0])
    with pytest.raises(ValueError):
        akima_pd.rgpd3p_db(np.array([0.0]), y2, np.zeros((1, 2)))
