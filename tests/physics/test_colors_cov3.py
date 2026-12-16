# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition JAX & dispatch tests for ``spyres.colors``."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
import pytest

from spyres.colors import synthetic, utils


def test_simpson_integration_odd_points_jax_recovers_exact_integral() -> None:
    """Odd-point Simpson quadrature in JAX integrates 3x^2 + 1 to 10.0."""
    x = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    y_quad = 3.0 * x * x + 1.0
    simp_val = float(utils.simpson_integration(x, y_quad, backend="jax"))
    np.testing.assert_allclose(simp_val, 10.0, rtol=1e-12, atol=1e-12)


def test_simpson_integration_even_points_jax_includes_trapezoid_tail() -> None:
    """Even-point Simpson quadrature in JAX integrates 2x on [0, 1] to 1.0."""
    x_even = jnp.linspace(0.0, 1.0, 6, dtype=jnp.float64)
    simp_even = float(
        utils.simpson_integration(x_even, 2.0 * x_even, backend="jax")
    )
    np.testing.assert_allclose(simp_even, 1.0, rtol=1e-12, atol=1e-12)


def test_trapezoidal_integration_jax_recovers_exact_linear_integral() -> None:
    """Trapezoidal rule in JAX integrates 2x + 1 on [0, 2] to 6.0."""
    x = jnp.linspace(0.0, 2.0, 9, dtype=jnp.float64)
    trap_val = float(
        utils.trapezoidal_integration(x, 2.0 * x + 1.0, backend="jax")
    )
    np.testing.assert_allclose(trap_val, 6.0, rtol=1e-12, atol=1e-12)


def test_dilute_flux_jax_scales_by_r_over_d_squared() -> None:
    """JAX geometric dilution scales flux by (r / d)^2."""
    diluted = np.asarray(
        utils.dilute_flux(jnp.asarray([4.0, 8.0]), r=2.0, d=4.0, backend="jax")
    )
    np.testing.assert_allclose(diluted, [1.0, 2.0], rtol=1e-13)


def test_interpolate_array_jax_clamps_endpoints_and_interpolates() -> None:
    """JAX piecewise-linear interpolation clamps out-of-range wavelengths."""
    interp = np.asarray(
        utils.interpolate_array(
            jnp.asarray([10.0, 20.0, 30.0]),
            jnp.asarray([1.0, 3.0, 5.0]),
            jnp.asarray([5.0, 15.0, 35.0]),
            backend="jax",
        )
    )
    np.testing.assert_allclose(interp, [1.0, 2.0, 5.0], rtol=1e-13)


def test_remove_dat_strips_extension_and_trailing_space() -> None:
    """Filter name helper strips .dat suffix and trailing whitespace."""
    assert utils.remove_dat("Bessell_V.dat ") == "Bessell_V"


def test_flux_to_magnitude_nonpositive_flux_returns_sentinel_99() -> None:
    """Zero or negative flux maps to MESA sentinel magnitude 99.0."""
    assert synthetic.flux_to_magnitude(0.0) == 99.0
    assert float(synthetic.flux_to_magnitude(jnp.asarray(-1.0))) == 99.0


def test_flux_to_magnitude_positive_flux_matches_pogson_formula() -> None:
    """Positive flux f=100 maps to -2.5 * log10(100) = -5.0 mag."""
    assert synthetic.flux_to_magnitude(100.0) == pytest.approx(-5.0)


def test_calculate_bolometric_phot_jax_matches_uniform_sed_integral() -> None:
    """Uniform SED bolometric integral over [4000, 6000] equals 2.0."""
    lam = jnp.linspace(4000.0, 6000.0, 11, dtype=jnp.float64)
    sed_f = jnp.full_like(lam, 1.0e-3)
    bol_mag, bol_flux = synthetic.calculate_bolometric_phot(
        lam, sed_f, backend="jax"
    )
    np.testing.assert_allclose(float(bol_flux), 2.0, rtol=1e-12)
    np.testing.assert_allclose(
        float(bol_mag), -2.5 * math.log10(2.0), rtol=1e-12
    )


def test_calculate_synthetic_jax_with_box_filter_returns_zero_mag() -> None:
    """Flat unit passband gives synthetic mag 0.0 at matching zero-point."""
    lam = jnp.linspace(4000.0, 6000.0, 11, dtype=jnp.float64)
    sed_f = jnp.full_like(lam, 1.0e-3)
    filt_w = jnp.asarray([3500.0, 4500.0, 5500.0, 6500.0], dtype=jnp.float64)
    filt_t = jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
    mag = float(
        synthetic.calculate_synthetic(
            lam, sed_f, filt_w, filt_t, zero_point_flux=1.0e-3, backend="jax"
        )
    )
    np.testing.assert_allclose(mag, 0.0, rtol=1e-12, atol=1e-12)


def test_compute_vega_zero_point_jax_with_box_filter_equals_flux_level() -> (
    None
):
    """Flat unit passband Vega zero point equals constant SED level."""
    lam = jnp.linspace(4000.0, 6000.0, 11, dtype=jnp.float64)
    sed_f = jnp.full_like(lam, 1.0e-3)
    filt_w = jnp.asarray([3500.0, 4500.0, 5500.0, 6500.0], dtype=jnp.float64)
    filt_t = jnp.asarray([1.0, 1.0, 1.0, 1.0], dtype=jnp.float64)
    zp = float(
        synthetic.compute_vega_zero_point(
            lam, sed_f, filt_w, filt_t, backend="jax"
        )
    )
    np.testing.assert_allclose(zp, 1.0e-3, rtol=1e-12)
