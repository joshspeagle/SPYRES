# SPDX-License-Identifier: GPL-3.0-or-later
"""Targeted branch and oracle tests for ``spyres.interp_2d`` modules."""

from __future__ import annotations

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


def test_spline1d_bc_variants_and_oracles() -> None:
    """Verify 1D cubic spline BCs -1..7 vs exact cubic and periodic data."""
    x = np.linspace(0.0, 1.0, 6)
    y, dy, d2y = _exact_cubic_1d(x)

    for bc_code in (
        spline1d.BicubicBc.NOT_A_KNOT,
        spline1d.BicubicBc.DIVIDED_DIFF_3,
    ):
        fxx, _ = spline1d.interp_mkspline_db(
            x, y, ibcxmin=bc_code, ibcxmax=bc_code
        )
        np.testing.assert_allclose(np.asarray(fxx), d2y, atol=1e-11, rtol=1e-11)

    fxx_d1, _ = spline1d.interp_mkspline_db(
        x,
        y,
        ibcxmin=spline1d.BicubicBc.FIRST_DERIV,
        bcxmin=float(dy[0]),
        ibcxmax=spline1d.BicubicBc.FIRST_DERIV,
        bcxmax=float(dy[-1]),
    )
    np.testing.assert_allclose(np.asarray(fxx_d1), d2y, atol=1e-11, rtol=1e-11)

    fxx_d2, _ = spline1d.interp_mkspline_db(
        x,
        y,
        ibcxmin=spline1d.BicubicBc.SECOND_DERIV,
        bcxmin=float(d2y[0]),
        ibcxmax=spline1d.BicubicBc.SECOND_DERIV,
        bcxmax=float(d2y[-1]),
    )
    np.testing.assert_allclose(np.asarray(fxx_d2), d2y, atol=1e-11, rtol=1e-11)

    for bcl, bcr in (
        (
            spline1d.BicubicBc.ZERO_FIRST_DERIV,
            spline1d.BicubicBc.ZERO_SECOND_DERIV,
        ),
        (spline1d.BicubicBc.DIVIDED_DIFF_1, spline1d.BicubicBc.DIVIDED_DIFF_2),
    ):
        fxx_mix, _ = spline1d.interp_mkspline_db(x, y, ibcxmin=bcl, ibcxmax=bcr)
        assert np.all(np.isfinite(np.asarray(fxx_mix)))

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


def test_spline1d_and_reshape_validation_errors() -> None:
    """Exercise splinck_db, reshape_grid_2d, and interp_mkspline_db errors."""
    assert spline1d.splinck_db(np.array([2.0]), 1e-3, "x") is True
    with pytest.raises(ValueError):
        spline1d.splinck_db(np.ones((2, 2)), 1e-3, "x")
    with pytest.raises(ValueError):
        spline1d.splinck_db(np.array([0.0, 2.0, 1.0]), 1e-3, "x")
    with pytest.raises(ValueError):
        spline1d.reshape_grid_2d(np.zeros(5), 2, 3, "z")
    with pytest.raises(ValueError):
        spline1d.reshape_grid_2d(np.array([1.0, np.nan, 2.0, 3.0]), 2, 2, "z")

    x = np.linspace(0.0, 1.0, 5)
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x[:1], x[:1])
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x, x, ibcxmin=99)
    with pytest.raises(ValueError):
        spline1d.interp_mkspline_db(x, x[:4])


def test_bicub_inhomogeneous_bc_and_eval_errors() -> None:
    """Exercise inhomogeneous bicub JAX path and evaluation error checks."""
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
    xq, yq = 0.72, 0.31
    ev_jax = bicub_eval.interp_evbicub_db(
        xq, yq, x, y, ilx, ily, c_jax, backend="jax"
    )
    ev_rust = bicub_eval.interp_evbicub_db(
        xq, yq, x, y, ilx, ily, c_jax, backend="rust"
    )
    f_ref = (xq**3 - xq) * (yq**2 + 1.0)
    fx_ref = (3.0 * xq**2 - 1.0) * (yq**2 + 1.0)
    fy_ref = (xq**3 - xq) * (2.0 * yq)
    fxx_ref = (6.0 * xq) * (yq**2 + 1.0)
    fyy_ref = 2.0 * (xq**3 - xq)
    fxy_ref = (3.0 * xq**2 - 1.0) * (2.0 * yq)

    for ev in (ev_jax, ev_rust):
        np.testing.assert_allclose(float(ev.f), f_ref, atol=1e-11)
        np.testing.assert_allclose(float(ev.df_dx), fx_ref, atol=1e-11)
        np.testing.assert_allclose(float(ev.df_dy), fy_ref, atol=1e-11)
        np.testing.assert_allclose(float(ev.d2f_dx2), fxx_ref, atol=1e-10)
        np.testing.assert_allclose(float(ev.d2f_dy2), fyy_ref, atol=1e-10)
        np.testing.assert_allclose(float(ev.d2f_dxdy), fxy_ref, atol=1e-10)

    c_empty_bc, _, _ = bicub.interp_mkbicub_db(
        x, y, z, bcxmin=np.array([], dtype=np.float64), backend="jax"
    )
    assert c_empty_bc.shape == (6, 5, 4)

    with pytest.raises(ValueError):
        bicub.interp_mkbicub_db(
            x,
            y,
            z,
            ibcxmin=bicub.BicubicBc.FIRST_DERIV,
            bcxmin=np.zeros(2),
            backend="jax",
        )
    with pytest.raises(ValueError):
        bicub.interp_mkbicub_db(
            x,
            y,
            z,
            ibcymin=bicub.BicubicBc.SECOND_DERIV,
            bcymin=np.array([np.nan] + [0.0] * (x.size - 1)),
            backend="jax",
        )
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(0.5, 0.2, x[:1], y, True, True)
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(-5.0, 0.2, x, y, True, True)
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(0.5, 5.0, x, y, True, True)
    with pytest.raises(ValueError):
        bicub_eval.herm2xy_db(np.nan, 0.2, x, y, True, True)
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x[:3], y, False, False, np.zeros((3, 5, 4)), backend="jax"
        )
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x, y, False, False, np.zeros((2, 2, 4)), backend="jax"
        )
    bad_c = np.zeros_like(c_jax)
    bad_c[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        bicub_eval.interp_evbicub_db(
            0.5, 0.2, x, y, False, False, bad_c, backend="jax"
        )


def test_bipm_jax_rust_parity_and_errors() -> None:
    """Exercise bipm lower, interior, and upper y stencils plus validation."""
    x = np.linspace(0.0, 2.0, 6)
    y = np.linspace(-1.0, 2.0, 6)
    xx, yy = np.meshgrid(x, y, indexing="ij")
    z = np.sin(0.7 * xx) + 0.3 * yy**2 + 0.1 * xx * yy

    c_jax = bipm.interp_mkbipm_db(x, y, z, backend="jax")
    c_rust = bipm.interp_mkbipm_db(x, y, z, backend="rust")
    np.testing.assert_allclose(
        np.asarray(c_jax), np.asarray(c_rust), atol=1e-12
    )

    for yq in (-0.85, 0.45, 1.75):
        v_j = float(bipm.interp_evbipm_db(0.83, yq, x, y, c_jax, backend="jax"))
        v_r = float(
            bipm.interp_evbipm_db(0.83, yq, x, y, c_rust, backend="rust")
        )
        np.testing.assert_allclose(v_j, v_r, atol=1e-12)

    with pytest.raises(ValueError):
        bipm.interp_mkbipm_db(x[:3], y, z[:3, :], backend="jax")
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(0.5, 0.5, x[:3], y, c_jax[:3], backend="jax")
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(
            0.5, 0.5, x, y, np.zeros((2, 2, 4)), backend="jax"
        )
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(np.nan, 0.5, x, y, c_jax, backend="jax")
    with pytest.raises(ValueError):
        bipm.interp_evbipm_db(5.0, 0.5, x, y, c_jax, backend="jax")


def test_renka790_cshep2_exact_cubic_and_errors() -> None:
    """Verify Cshep2 exact cubic recovery, Hessian, node hits, and errors."""
    n = 48
    k = np.arange(n, dtype=np.float64)
    # Golden-angle Halton-like non-collinear scatter in [0, 1]^2.
    phi = 0.5 * (1.0 + np.sqrt(5.0))
    x = np.mod((k + 0.5) / n + 0.15 * np.sin(2.3 * k), 1.0)
    y = np.mod((k * (phi - 1.0)) + 0.12 * np.cos(1.7 * k), 1.0)
    f = x**3 - 2.0 * x * y**2 + y**2 + 3.0 * x - y + 1.0

    interp = renka790.interp_cshep2_db(x, y, f, nc=14, nw=18, nr=4)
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

    # Exact node lookup (d == 0.0) and far outside radius (sw <= 0.0).
    h_node = renka790.cs2hes_db(interp, float(x[5]), float(y[5]))
    np.testing.assert_allclose(h_node[0], float(f[5]), atol=1e-12)
    assert renka790.cs2hes_db(interp, 100.0, 100.0) == (0.0,) * 6

    # Smaller scattered set where lmax = n - 1 caps neighbor search.
    interp_small = renka790.interp_cshep2_db(
        x[:16], y[:16], f[:16], nc=10, nw=12, nr=3
    )
    assert np.isfinite(renka790.interp_cs2val_db(interp_small, 0.4, 0.4))

    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(x[:9], y[:9], f[:9])
    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(x, y, f, nc=5, nw=10, nr=4)

    dup_x = x[:14].copy()
    dup_y = y[:14].copy()
    dup_x[1] = dup_x[0]
    dup_y[1] = dup_y[0]
    with pytest.raises(ValueError):
        renka790.interp_cshep2_db(dup_x, dup_y, f[:14], nc=10, nw=10, nr=3)


def test_akima_rgpd3p_small_and_nonlinear_grids() -> None:
    """Exercise 2x2, 3x3, 6x6 Akima partial derivative estimation paths."""
    x2 = np.array([0.0, 2.0])
    y2 = np.array([-1.0, 3.0])
    xx2, yy2 = np.meshgrid(x2, y2, indexing="ij")
    z2 = 1.0 + 2.0 * xx2 - 3.0 * yy2 + 0.5 * xx2 * yy2
    p2 = np.asarray(akima_pd.rgpd3p_db(x2, y2, z2))
    np.testing.assert_allclose(p2[:, :, 0], 2.0 + 0.5 * yy2, atol=1e-12)
    np.testing.assert_allclose(p2[:, :, 1], -3.0 + 0.5 * xx2, atol=1e-12)
    np.testing.assert_allclose(p2[:, :, 2], 0.5, atol=1e-12)

    x3 = np.array([0.0, 0.7, 1.5])
    y3 = np.array([0.0, 1.0, 2.2])
    xx3, yy3 = np.meshgrid(x3, y3, indexing="ij")
    z3 = xx3**2 + 2.0 * yy3**2 - xx3 * yy3 + 3.0 * xx3 - yy3 + 1.0
    p3 = np.asarray(akima_pd.rgpd3p_db(x3, y3, z3))
    np.testing.assert_allclose(p3[:, :, 0], 2.0 * xx3 - yy3 + 3.0, atol=1e-11)
    np.testing.assert_allclose(p3[:, :, 1], 4.0 * yy3 - xx3 - 1.0, atol=1e-11)
    np.testing.assert_allclose(p3[:, :, 2], -1.0, atol=1e-11)

    x6 = np.linspace(0.0, 1.0, 6)
    y6 = np.linspace(0.0, 1.0, 6)
    xx6, yy6 = np.meshgrid(x6, y6, indexing="ij")
    z6 = np.sin(2.0 * xx6) * np.cos(1.5 * yy6)
    p6 = np.asarray(akima_pd.rgpd3p_db(x6, y6, z6))
    assert p6.shape == (6, 6, 3) and np.all(np.isfinite(p6))

    with pytest.raises(ValueError):
        akima_pd.rgpd3p_db(np.array([0.0]), y2, np.zeros((1, 2)))
