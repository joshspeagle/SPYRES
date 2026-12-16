# SPDX-License-Identifier: GPL-3.0-or-later
"""Analytic JAX & dispatch coverage tests for ``spyres.colors``."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.colors import synthetic, utils


def test_colors_jax_integration_photometry_and_zero_points() -> None:
    """Verify JAX quadrature, interpolation, dilution, and magnitudes."""
    x = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    y_quad = 3.0 * x * x + 1.0
    # Exact integral of (3x^2 + 1) on [0, 2] is 8 + 2 = 10.
    simp_val = float(utils.simpson_integration(x, y_quad, backend="jax"))
    np.testing.assert_allclose(simp_val, 10.0, rtol=1e-12, atol=1e-12)

    # Even number of points exercises trapezoidal tail branch.
    x_even = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)
    simp_even = float(
        utils.simpson_integration(x_even, 2.0 * x_even, backend="jax")
    )
    np.testing.assert_allclose(simp_even, 1.0, rtol=1e-12, atol=1e-12)

    trap_val = float(
        utils.trapezoidal_integration(x, 2.0 * x + 1.0, backend="jax")
    )
    np.testing.assert_allclose(trap_val, 6.0, rtol=1e-12, atol=1e-12)

    diluted = np.asarray(
        utils.dilute_flux(jnp.asarray([4.0, 8.0]), r=2.0, d=4.0, backend="jax")
    )
    np.testing.assert_allclose(diluted, [1.0, 2.0], rtol=1e-13)

    interp = np.asarray(
        utils.interpolate_array(
            jnp.asarray([10.0, 20.0, 30.0]),
            jnp.asarray([1.0, 3.0, 5.0]),
            jnp.asarray([5.0, 15.0, 35.0]),
            backend="jax",
        )
    )
    np.testing.assert_allclose(interp, [1.0, 2.0, 5.0], rtol=1e-13)
    assert utils.remove_dat("Bessell_V.dat ") == "Bessell_V"

    # Bolometric flux/magnitude and synthetic passband vs analytic values.
    assert synthetic.flux_to_magnitude(0.0) == 99.0
    assert float(synthetic.flux_to_magnitude(jnp.asarray(-1.0))) == 99.0
    assert synthetic.flux_to_magnitude(100.0) == pytest.approx(-5.0)

    lam = jnp.linspace(4000.0, 6000.0, 11, dtype=jnp.float64)
    sed_f = jnp.full_like(lam, 1.0e-3)
    bol_mag, bol_flux = synthetic.calculate_bolometric_phot(
        lam, sed_f, backend="jax"
    )
    np.testing.assert_allclose(float(bol_flux), 2.0, rtol=1e-12)
    np.testing.assert_allclose(
        float(bol_mag), -2.5 * math.log10(2.0), rtol=1e-12
    )

    filt_w = jnp.asarray([3500.0, 4500.0, 5500.0, 6500.0], dtype=jnp.float64)
    filt_t = jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
    # Uniform SED f_lambda = c gives F_syn == c and mag == -2.5*log10(c/zp)
    mag = float(
        synthetic.calculate_synthetic(
            lam, sed_f, filt_w, filt_t, zero_point_flux=1.0e-3, backend="jax"
        )
    )
    np.testing.assert_allclose(mag, 0.0, rtol=1e-12, atol=1e-12)
    zp = float(
        synthetic.compute_vega_zero_point(
            lam, sed_f, filt_w, filt_t, backend="jax"
        )
    )
    np.testing.assert_allclose(zp, 1.0e-3, rtol=1e-12)
