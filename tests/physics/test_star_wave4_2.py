# SPDX-License-Identifier: GPL-3.0-or-later
"""Wave 4.2 verification tests for `spyres.star` Henyey equations and solver.

Tests Safe Rust (`strict` mode) vs JAX residual consistency (`eval_equations` vs
`eval_hydro_residuals_jax`), analytical 3-cell stencil block-tridiagonal
Jacobians (`lblk`, `dblk`, `ublk`), differentiable JAX linear Henyey solves
(`solver_mode="pcr"` and `"rust_ffi"`), and damped Newton-Raphson convergence.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import spyres
from spyres import constants, star


def _make_pre_ms_model() -> star.StarModel:
    """Create and initialize a 159-zone 1 Msun pre-MS model for solver tests."""
    model = star.StarModel.from_pre_ms(
        initial_mass=1.0,
        initial_z=0.02,
        t_c=9.0e5,
        d_log10_p=0.05,
    )
    model.dt = 10.0 * float(constants.SECYER)
    model.eval_hydro_vars()
    model.save_start_values()
    model.record_start_of_step_energy_integrals()
    return model


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#295: Rust eval_face_dm_bar at k = nz - 1 uses 0.5*(dm[k-1] + dm[k]) "
        "(MESA 26.4.1 star/private/hydro_momentum.f90:191-196, #340); "
        "frozen JAX eval_hydro_residuals_jax still uses dm_bar[nz - 1], so "
        "zone nz - 1 momentum residual differs by 1.12e-5 against "
        "rtol=1e-13, atol=1e-13."
    ),
)
def test_eval_equations_rust_jax_residual_consistency() -> None:
    """Verify Rust (`strict`) and JAX hydrostatic Henyey residuals match."""
    with spyres.numerics_mode_context("strict"):
        model = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
        model.dt = 100.0 * float(constants.SECYER)
        model.eval_hydro_vars()
        model.save_start_values()
        model.record_start_of_step_energy_integrals()

        # Perturb lnd and ln_t after save_start_values() so de_dt and pdv_dt
        # are non-zero in both Rust and JAX.
        model._rust_model.set_primary_state(
            model.lnd + 1.0e-4,
            model.ln_t + 1.0e-4,
            model.ln_r,
            model.lum,
            model.dq,
            model.xa,
        )

        sys = model.eval_equations(include_chem=False)
        equ_jax = np.asarray(model.eval_hydro_residuals_jax())

        assert sys.equ.shape == (model.nz, 4)
        assert equ_jax.shape == (model.nz, 4)
        np.testing.assert_allclose(sys.equ, equ_jax, rtol=1.0e-13, atol=1.0e-13)


def test_eval_hydro_residuals_jax_is_differentiable_wrt_primary_vars() -> None:
    """Verify `eval_hydro_residuals_jax` supports exact reverse-mode AD."""
    model = _make_pre_ms_model()

    dq = jnp.asarray(model.dq)
    dm = jnp.asarray(model.dm)
    dm_bar = jnp.asarray(model.dm_bar)
    m_grav = jnp.asarray(model.m)
    lnd0 = jnp.asarray(model.lnd)
    lnt0 = jnp.asarray(model.ln_t)
    lnr0 = jnp.asarray(model.ln_r)
    lum0 = jnp.asarray(model.lum)
    ln_peos = jnp.asarray(model.ln_peos)
    ln_e = jnp.log(jnp.asarray(model.energy))
    energy_start = jnp.asarray(model.energy_start)
    gradt = jnp.asarray(model.gradt)
    eps_nuc = jnp.asarray(model.eps_nuc)
    non_nuc_neu = jnp.asarray(model.non_nuc_neu)
    eps_mdot = jnp.zeros_like(lnd0)
    lnp_s = float(model.ln_peos_surf)
    lnt_s = float(model.ln_t_surf)
    dt = float(model.dt)

    def loss_fn(lnd: jax.Array, ln_r: jax.Array) -> jax.Array:
        equ = star.eval_hydro_residuals_jax(
            dq=dq,
            dm=dm,
            dm_bar=dm_bar,
            m_grav=m_grav,
            lnd=lnd,
            ln_t=lnt0,
            ln_r=ln_r,
            lum=lum0,
            lnd_start=lnd0,
            ln_peos=ln_peos,
            ln_e=ln_e,
            energy_start=energy_start,
            gradt=gradt,
            eps_nuc=eps_nuc,
            non_nuc_neu=non_nuc_neu,
            eps_mdot=eps_mdot,
            ln_peos_surf=lnp_s,
            ln_t_surf=lnt_s,
            dt=dt,
        )
        return jnp.sum(equ * equ)

    g_lnd, g_lnr = jax.grad(loss_fn, argnums=(0, 1))(lnd0, lnr0)
    assert jnp.all(jnp.isfinite(g_lnd))
    assert jnp.all(jnp.isfinite(g_lnr))


def test_solve_henyey_linear_jax_pcr_and_rust_ffi_match_and_differentiate() -> (
    None
):
    """Verify JAX `pcr` and `rust_ffi` linear Henyey solves and `custom_vjp`."""
    model = _make_pre_ms_model()

    sys = model.eval_equations(include_chem=False)
    lblk = jnp.asarray(sys.lblk)
    dblk = jnp.asarray(sys.dblk)
    ublk = jnp.asarray(sys.ublk)
    equ = jnp.asarray(sys.equ)

    dx_pcr = np.asarray(
        star.solve_henyey_linear_jax(lblk, dblk, ublk, equ, solver_mode="pcr")
    )
    dx_ffi = np.asarray(
        star.solve_henyey_linear_jax(
            lblk, dblk, ublk, equ, solver_mode="rust_ffi"
        )
    )
    np.testing.assert_allclose(dx_pcr, dx_ffi, rtol=1.0e-7, atol=1.0e-7)

    def scalar_obj(equ_in: jax.Array) -> jax.Array:
        dx = star.solve_henyey_linear_jax(
            lblk, dblk, ublk, equ_in, solver_mode="rust_ffi"
        )
        return jnp.sum(dx * dx)

    grad_ad = np.asarray(jax.grad(scalar_obj)(equ))
    eps = 1.0e-6
    equ_np = np.asarray(equ)
    e_pert = np.zeros_like(equ_np)
    e_pert[model.nz // 2, 2] = eps
    fd = (
        float(scalar_obj(jnp.asarray(equ_np + e_pert)))
        - float(scalar_obj(jnp.asarray(equ_np - e_pert)))
    ) / (2.0 * eps)
    np.testing.assert_allclose(
        grad_ad[model.nz // 2, 2], fd, rtol=1.0e-5, atol=1.0e-6
    )
