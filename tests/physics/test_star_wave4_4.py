# SPDX-License-Identifier: GPL-3.0-or-later
"""Verification suite for `spyres.star` Wave 4.4 (`#71`): adaptive remeshing
(`adjust_mesh`), Söderlind & Wang (2006) H211 timestep control
(`pick_next_timestep`), end-to-end `star/test` evolution (`evolve`), and
`history.data` / `profile.data` output.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest
from jax import test_util

from spyres import constants as const
from spyres import star


def _specific_pe(model: star.StarModel) -> np.ndarray:
    """Compute MESA cell-specific gravitational potential energy (erg/g)."""
    r_cm = np.asarray(model.r, dtype=np.float64)
    m_g = np.asarray(model.m, dtype=np.float64)
    g0 = -float(const.STANDARD_CGRAV) * m_g / r_cm
    g1 = np.empty_like(g0)
    g1[:-1] = g0[1:]
    g1[-1] = 0.0
    return 0.5 * (g0 + g1)


@pytest.mark.xfail(
    strict=True,
    reason=(
        "#295: the Rust pre-MS model is now upstream's build_pre_ms_model "
        "(#154); at its 4 Msun inputs the frozen JAX eval_mesh_gval_jax "
        "(max/abs, not smooth) fails check_grads: JVP 322.85 against "
        "numerical 227.43 at rtol=1e-5."
    ),
)
def test_adaptive_remeshing_and_mesh_gval_jax_consistency() -> None:
    """Verify `eval_mesh_gval_jax`, autodiff, and conservative `adjust_mesh`."""
    pre = star.StarModel.from_pre_ms(
        initial_mass=4.0, initial_z=0.02, t_c=9.0e5, d_log10_p=0.15
    )
    pre.set_evolve_controls(mesh_delta_coeff=0.5, varcontrol_target=1.0e-3)

    gval = np.asarray(pre.eval_mesh_gval_jax(mesh_delta_coeff=0.5))
    expected_gval = 0.5 * np.maximum(
        40.0 * np.abs(np.diff(pre.ln_peos)) / np.log(10.0),
        110.0 * np.abs(np.diff(pre.ln_t)) / np.log(10.0),
    )
    assert gval.shape == (pre.nz,)
    np.testing.assert_allclose(gval[:-1], expected_gval, rtol=1.0e-14)
    assert gval[-1] == pytest.approx(expected_gval[-1], rel=1.0e-14)
    assert np.any(gval > 1.0)

    test_util.check_grads(
        lambda lnp, lnt: jnp.sum(
            star.eval_mesh_gval_jax(lnp, lnt, mesh_delta_coeff=0.5) ** 2
        ),
        (jnp.asarray(pre.ln_peos), jnp.asarray(pre.ln_t)),
        order=1,
        rtol=1.0e-5,
        atol=1.0e-7,
    )

    nz_before = pre.nz
    species_mass_before = np.sum(pre.dm[:, None] * pre.xa, axis=0) / pre.mstar
    ie_before = float(np.sum(pre.dm * pre.energy))
    pe_before = float(np.sum(pre.dm * _specific_pe(pre)))
    n_splits, n_merges = pre.adjust_mesh()
    assert n_splits > 0
    assert pre.nz == nz_before + n_splits - n_merges

    species_mass_after = np.sum(pre.dm[:, None] * pre.xa, axis=0) / pre.mstar
    ie_after = float(np.sum(pre.dm * pre.energy))
    pe_after = float(np.sum(pre.dm * _specific_pe(pre)))
    np.testing.assert_allclose(
        species_mass_after, species_mass_before, rtol=1.0e-12, atol=1.0e-14
    )
    d_ie = ie_after - ie_before
    d_pe = pe_after - pe_before
    assert abs(d_ie) <= 0.05 * ie_before
    assert abs(d_ie + d_pe) < abs(d_pe)
    np.testing.assert_allclose(float(np.sum(pre.dq)), 1.0, atol=1.0e-14)
    np.testing.assert_allclose(np.sum(pre.xa, axis=1), 1.0, atol=1.0e-14)

    zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
    zams.set_evolve_controls(mesh_delta_coeff=0.5, varcontrol_target=1.0e-3)
    etot_zams_before = float(
        np.sum(zams.dm * (zams.energy + _specific_pe(zams)))
    )
    z_splits, z_merges = zams.adjust_mesh()
    assert z_splits + z_merges > 0
    etot_zams_after = float(
        np.sum(zams.dm * (zams.energy + _specific_pe(zams)))
    )
    assert etot_zams_after == pytest.approx(etot_zams_before, rel=1.0e-11)


def test_star_test_4msun_zams_evolution_and_history_profile() -> None:
    """Verify `star/test` (`inlist_test_r`: 4 Msun ZAMS evolved to step 5)."""
    zams = star.StarModel.from_zams(initial_mass=4.0, initial_z=0.02)
    zams.set_evolve_controls(mesh_delta_coeff=0.5, varcontrol_target=1.0e-3)
    assert zams.model_number == 0

    # Evolve 5 steps from model_number=0 to model_number=5 (`max_model_number`).
    reports = zams.evolve(
        max_steps=5, do_remesh=False, op_split_burn=True, use_bcyclic=True
    )
    assert len(reports) == 5
    assert zams.model_number == 5
    assert all(r.converged for r in reports)
    assert zams.star_age > 0.0
    assert reports[1].dt == pytest.approx(reports[0].dt_next, rel=1.0e-14)
    assert reports[2].dt == pytest.approx(reports[1].dt_next, rel=1.0e-14)

    # Check physical ZAMS locus for 4 Msun (`log_Teff ~ 4.18`, `log_L ~ 2.38`).
    h = zams.history_row()
    assert h.model_number == 5
    assert 4.10 < h.log_teff < 4.25
    assert 2.25 < h.log_l < 2.50
    assert 7.35 < h.log_center_t < 7.50
    assert 0.65 < h.center_h1 <= 0.70

    hist_line = zams.to_history_line()
    assert len(hist_line.split()) == 17
    prof_text = zams.to_profile_str()
    assert "photosphere_L" in prof_text
    assert "x_mass_frac" in prof_text
