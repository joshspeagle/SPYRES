# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for Wave 4.3 convective boundaries, overshooting, structure-burn-mix,
rotational angular momentum diffusion, and stellar winds (`spyres.star`).
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import jax.test_util as jtu
import numpy as np
import pytest

import spyres
from spyres import constants as const
from spyres import star


def test_convective_boundaries_overshoot_and_jax_mixing_consistency() -> None:
    """Verify boundary detection, overshooting, and mixing consistency."""
    with spyres.numerics_mode_context("strict"):
        zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
        dt = 1.0e8

        n_bdy = zams.update_mixing(
            dt=dt, overshoot_f=0.014, overshoot_f0=0.004, scheme="exponential"
        )
        assert n_bdy >= 1
        assert np.any(zams.mixing_type == 2)  # OvershootMixing == 2

        sig_rust = zams.sig
        sig_jax = np.asarray(
            star.eval_convection_sigmas_jax(
                jnp.asarray(zams.r),
                jnp.asarray(zams.rho),
                jnp.asarray(zams.dq),
                jnp.asarray(zams.d_mix),
                float(zams.mstar),
                dt,
            )
        )
        np.testing.assert_allclose(
            sig_jax, sig_rust, rtol=1.0e-12, atol=1.0e-12
        )

        # save_start_values preserves computed `sig` rather than clobbering.
        zams.save_start_values()
        np.testing.assert_allclose(
            zams.sig, sig_rust, rtol=1.0e-14, atol=1.0e-14
        )

        # Create a slight composition gradient for non-zero diffusive fluxes.
        xa_mod = zams.xa.copy()
        xa_mod[:, 0] += 1.0e-4 * np.linspace(-1.0, 1.0, zams.nz)
        xa_mod[:, 2] -= 1.0e-4 * np.linspace(-1.0, 1.0, zams.nz)
        zams._rust_model.set_primary_state(
            zams.lnd, zams.ln_t, zams.ln_r, zams.lum, zams.dq, xa_mod
        )

        dxdt_rust = zams.eval_dxdt_mix()
        dxdt_jax = np.asarray(
            star.eval_dxdt_mix_jax(
                jnp.asarray(zams.xa),
                jnp.asarray(zams.sig),
                jnp.asarray(zams.dm),
            )
        )
        np.testing.assert_allclose(
            dxdt_jax, dxdt_rust, rtol=1.0e-12, atol=1.0e-20
        )

    # Total species mass rate `sum_k dm[k] * dxdt_mix[k, j]` must vanish.
    mass_rates = np.sum(zams.dm[:, None] * dxdt_rust, axis=0)
    scale = np.maximum(
        np.sum(np.abs(zams.dm[:, None] * dxdt_rust), axis=0), 1.0
    )
    np.testing.assert_allclose(mass_rates / scale, 0.0, atol=1.0e-12)

    # Verify autodiff gradients on JAX mixing kernels.
    r_sub = jnp.asarray(zams.r[-12:])
    rho_sub = jnp.asarray(zams.rho[-12:])
    dq_sub = jnp.asarray(zams.dq[-12:])
    dmix_sub = jnp.asarray(np.maximum(zams.d_mix[-12:], 1.0e12))
    jtu.check_grads(
        lambda rho_v, d_v: jnp.sum(
            star.eval_convection_sigmas_jax(
                r_sub, rho_v, dq_sub, d_v, float(zams.mstar), dt
            )
        ),
        (rho_sub, dmix_sub),
        order=1,
        rtol=1.0e-5,
        atol=1.0e-5,
    )
    xa_sub = jnp.asarray(zams.xa[-12:, :3])
    sig_sub = jnp.asarray(zams.sig[-12:]).at[0].set(0.0)
    dm_sub = jnp.asarray(zams.dm[-12:])
    jtu.check_grads(
        lambda x_v, s_v: jnp.sum(star.eval_dxdt_mix_jax(x_v, s_v, dm_sub) ** 2),
        (xa_sub, sig_sub),
        order=1,
        rtol=1.0e-5,
        atol=1.0e-5,
    )

    # Step overshooting also populates overshoot zones cleanly.
    n_bdy_step = zams.update_mixing(
        dt=dt, overshoot_f=0.02, overshoot_f0=0.005, scheme="step"
    )
    assert n_bdy_step >= 1


def test_implicit_diffusion_and_omega_mix_conservation() -> None:
    """Verify conservation in `solve_diffusion` and `run_omega_mix`."""
    zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
    dt = 1.0e9
    zams.update_mixing(dt=dt, overshoot_f=0.014, overshoot_f0=0.004)

    xa_init = zams.xa.copy()
    xa_init[-300:, 0] -= 0.05
    xa_init[-300:, 2] += 0.05
    zams._rust_model.set_primary_state(
        zams.lnd, zams.ln_t, zams.ln_r, zams.lum, zams.dq, xa_init
    )
    species_mass_before = (
        np.sum(zams.dm[:, None] * zams.xa, axis=0) / zams.mstar
    )

    zams.solve_diffusion(dt)
    species_mass_after = np.sum(zams.dm[:, None] * zams.xa, axis=0) / zams.mstar
    np.testing.assert_allclose(
        species_mass_after, species_mass_before, rtol=1.0e-12, atol=1.0e-14
    )
    np.testing.assert_allclose(np.sum(zams.xa, axis=1), 1.0, atol=1.0e-14)

    # Rotational AM diffusion (`do_solve_omega_mix` via `run_omega_mix`)
    omega_init = np.linspace(1.0e-5, 5.0e-5, zams.nz)
    nu_omega = np.full(zams.nz, 1.0e12)

    zams.rotation_flag = True
    zams.run_omega_mix(dt=1.0e7, omega=omega_init, nu_omega=nu_omega)
    # `do_solve_omega_mix` uses upstream Roche `i_rot` (`set1_i_rot`, constant
    # over this fixed-structure solve so `i_rot = j_rot / omega`).
    i_rot_upstream = zams.j_rot / zams.omega
    np.testing.assert_allclose(
        i_rot_upstream, (2.0 / 3.0) * (zams.r**2), rtol=1.0e-2
    )
    j_tot_before = float(np.sum(zams.dm_bar * i_rot_upstream * omega_init))
    j_tot_after = float(np.sum(zams.dm_bar * zams.j_rot))
    np.testing.assert_allclose(j_tot_after, j_tot_before, rtol=1.0e-12)
    assert float(np.ptp(zams.omega)) < float(np.ptp(omega_init))


def test_run_omega_mix_without_rotation_flag_raises_value_error() -> None:
    """Reject `run_omega_mix` when `rotation_flag` is disabled."""
    zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
    assert zams.rotation_flag is False
    omega_init = np.linspace(1.0e-5, 5.0e-5, zams.nz)
    nu_omega = np.full(zams.nz, 1.0e12)
    with pytest.raises(ValueError, match="rotation_flag"):
        zams.run_omega_mix(dt=1.0e7, omega=omega_init, nu_omega=nu_omega)


def test_stellar_winds_rust_jax_consistency_and_mass_adjustment() -> None:
    """Verify Rust (`strict`) and JAX wind schemes, grads, and adjust mass."""
    with spyres.numerics_mode_context("strict"):
        zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
        winds_jax = zams.eval_winds_jax(eta=1.0)
        secyer = float(const.SECYER)
        m_sun = float(const.M_SUN)

        for scheme, jax_key in [
            ("Reimers", "w_reimers"),
            ("Blocker", "w_blocker"),
            ("Vink", "w_vink"),
            ("Nieuwenhuijzen", "w_nieuwenhuijzen"),
            ("de Jager", "w_de_jager"),
            ("van Loon", "w_van_loon"),
            ("Dutch", "w_dutch"),
            ("Bjorklund", "w_bjorklund"),
        ]:
            mdot_rust = zams.apply_wind_and_adjust_mass(
                scheme=scheme, eta=1.0, dt=0.0
            )
            w_rust = -mdot_rust * secyer / m_sun
            w_jax = float(winds_jax[jax_key])
            np.testing.assert_allclose(w_rust, w_jax, rtol=1.0e-11)

    # Verify autodiff gradients on `eval_winds_jax` via `check_grads`.
    l_s0 = jnp.asarray(float(zams.lum[0]))
    m_s0 = jnp.asarray(float(zams.mstar))
    t_s0 = jnp.asarray(float(zams.teff))
    for key in ("w_dutch", "w_bjorklund"):
        jtu.check_grads(
            lambda l_s, m_s, t_s, k=key: star.eval_winds_jax(l_s, m_s, t_s)[k],
            (l_s0, m_s0, t_s0),
            order=1,
            rtol=1.0e-4,
            atol=1.0e-8,
        )
    dutch_dz = jax.grad(
        lambda z_s: star.eval_winds_jax(l_s0, m_s0, t_s0, z_surf=z_s)["w_dutch"]
    )(jnp.float64(0.0))
    assert bool(jnp.isfinite(dutch_dz))

    # Impose a composition step inside Region II (`0.95 < q < 0.98`) while
    # keeping the lost outer shell (`q > 0.98`) uniform so species mass loss
    # has an exact analytical oracle `delta_m * X_surf`.
    xa_grad = zams.xa.copy()
    x_surf_h1 = float(xa_grad[0, 0])
    for k in range(zams.nz):
        if 0.95 < zams.q[k] <= 0.98:
            xa_grad[k, 0] -= 0.10
            xa_grad[k, 2] += 0.10
    zams._rust_model.set_primary_state(
        zams.lnd, zams.ln_t, zams.ln_r, zams.lum, zams.dq, xa_grad
    )

    m_before = zams.mstar
    m_h1_before = math.fsum(zams.dm * zams.xa[:, 0])
    dt_wind = 1.0e6 * secyer
    mdot = zams.apply_wind_and_adjust_mass(scheme="Dutch", eta=10.0, dt=dt_wind)
    assert mdot < 0.0
    delta_m = zams.mstar - m_before
    m_h1_after = math.fsum(zams.dm * zams.xa[:, 0])
    np.testing.assert_allclose(delta_m, mdot * dt_wind, rtol=1.0e-11)
    # Upstream `revise_q_and_dq` (`star/private/adjust_mass.f90:661-664,
    # 792-795, 813-821`) accumulates `sumdq` left-to-right in `real(dp)`
    # and closes `dq[nz-1] = 1 - sumdq`. The left-to-right sum equals 1.0
    # exactly, while pairwise `np.sum(dq)` differs by ~22 ULPs (-4.885e-15
    # across 2464 cells). Subtracting `delta_m * x_surf_h1` (~1.019e29 g)
    # from total H1 mass (~5.54e33 g) amplifies that closure drift 54,334x
    # to 2.62e-10 relative error on `m_h1_after - m_h1_before`. Isolating
    # the exact `sum(dm) - mstar` closure drift preserves the strict 1e-11
    # species-remap oracle alongside 1e-14 global H1 conservation. The mass
    # sums are exact (`math.fsum`): with `adjust_mass` bit-identical to MESA
    # 26.4.1 zone by zone (`tests/physics/test_adjust_mass_385.py`), the
    # identity holds to 3.5e-13, while pairwise `np.sum` rounding in sums of
    # ~5.5e33 g alone reaches ~1.1e-11 of the ~1e29 g difference (#385).
    dq_ltr = 0.0
    for d in zams.dq:
        dq_ltr += float(d)
    assert dq_ltr == 1.0
    dm_closure_drift = math.fsum(zams.dm) - zams.mstar
    np.testing.assert_allclose(
        (m_h1_after - m_h1_before) - dm_closure_drift * float(zams.xa[-1, 0]),
        delta_m * x_surf_h1,
        rtol=1.0e-11,
    )
    np.testing.assert_allclose(
        m_h1_after, m_h1_before + delta_m * x_surf_h1, rtol=1.0e-14
    )
    np.testing.assert_allclose(float(np.sum(zams.dq)), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(zams.xq, 1.0 - zams.q, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(zams.xa, axis=1), 1.0, atol=1.0e-14)
