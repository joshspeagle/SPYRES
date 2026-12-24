# SPDX-License-Identifier: GPL-3.0-or-later
"""Smoke tests for the SPYRES package initialization and precision."""

from __future__ import annotations

import jax
import jax.numpy as jnp

import spyres


def test_spyres_enables_jax_float64_by_default() -> None:
    """Verify that spyres enables and restores 64-bit JAX arrays."""
    sample = jnp.asarray([1.0, 2.0, 3.0])
    assert sample.dtype == jnp.float64
    assert spyres.__version__ == "0.2.0"

    jax.config.update("jax_enable_x64", False)
    assert jnp.asarray([1.0]).dtype == jnp.float32
    assert spyres.enable_float64() is True
    assert jnp.asarray([1.0]).dtype == jnp.float64
