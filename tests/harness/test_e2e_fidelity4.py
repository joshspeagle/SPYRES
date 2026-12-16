# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage `Fidelity-4` (`#115`, closing Epic `#109`) end-to-end verification
tests for `.mod` checkpoint round-trip fidelity (`M_center`,
`cumulative_energy_error`, `w`, `w_div_wc`, `alpha_RTI`), multi-step physical
relaxation loops (`relax.rs`), and 106-case active MESA `test_suite` plus
`dev_cases_*` inventory checks.
"""

from __future__ import annotations

import pathlib
import shutil

from spyres import star
from spyres.testing.harness import case_manifest, gap_markers
from tests.case_extras import resolve_case_extras


def test_fidelity4_mod_and_photo_roundtrip_and_step_redo_reproducibility() -> (
    None
):
    """Verify `.mod` and `.photo` round-trip serialization and 1-step photo
    restart reproducibility on a solar-calibrated ZAMS model (`#115`).
    """
    m = star.StarModel.from_zams(initial_mass=1.0, initial_z=0.02)
    m.eval_hydro_vars()
    h1, h2 = m.verify_photo_restart(n_steps=1)
    assert h1 == h2

    mod_text = m.to_mod_str()
    assert "M/Msun" in mod_text
    assert "n_shells" in mod_text
    m_restored = star.StarModel.from_mod_str(mod_text)
    assert m_restored.nz == m.nz
    assert m_restored.species == m.species
    assert abs(m_restored.mstar - m.mstar) <= 1.0e-12 * m.mstar

    photo_bytes = m.to_photo_bytes()
    m_photo = star.StarModel.from_photo_bytes(photo_bytes)
    assert m_photo.to_photo_bytes() == photo_bytes


def test_fidelity4_representative_multi_tier_physical_e2e_execution(
    tmp_path: pathlib.Path,
) -> None:
    """Verify representative physical E2E runs with test-side extras and default
    hook fallbacks execute strict 2-step smoke checks.
    """
    entries = case_manifest.load_case_manifest().cases
    assert sum(1 for e in entries if e.suite == "star") == 90
    assert sum(1 for e in entries if e.suite == "astero") == 8
    assert sum(1 for e in entries if e.suite == "binary") == 8

    base = gap_markers.require_mesa_test_inputs_dir()
    if base is None:
        return
    star_ts = base / "star" / "test_suite"
    assert star_ts.is_dir(), f"Missing upstream star/test_suite: {star_ts}"
    for cname in (
        "1M_pre_ms_to_wd",
        "20M_z2m2_high_rotation",
        "gyre_in_mesa_ms",
    ):
        cdir = star_ts / cname
        assert cdir.is_dir(), f"Missing upstream case directory: {cdir}"
        if cname == "1M_pre_ms_to_wd":
            # Without its run_star_extras hooks, Stage 5 (`inlist_to_end_agb`)
            # runs upstream `default_other_mesh_delta_coeff_factor` (#859,
            # `star/other/other_mesh_delta_coeff_factor.f90:30-39`); run Stage 5
            # directly rather than relying on `#641`'s removed cross-stage
            # `.mod` synthesis after a 2-step Stage 1 cap.
            agb_dir = tmp_path / "agb_no_hook" / cname
            shutil.copytree(cdir, agb_dir)
            shutil.copy2(
                agb_dir / "standard_start_he_core_flash.mod",
                agb_dir / "end_core_he_burn.mod",
            )
            (agb_dir / "rn").write_text(
                "#!/usr/bin/env bash\n"
                "do_one inlist_to_end_agb_header end_agb.mod\n",
                encoding="utf-8",
            )
            rep_agb = star.run_test_suite_case(
                agb_dir, max_steps_per_stage=2, verify_restart=False
            )
            assert rep_agb["tier"] == 0
            assert rep_agb["passed"] is False
            assert rep_agb["assertions_passed"]
        run_dir = tmp_path / "raw" / cname
        shutil.copytree(cdir, run_dir)
        # Every control is ported, so each raw copy runs strictly with the
        # case's own run_star_extras hooks. `20M_z2m2_high_rotation` sets
        # `use_other_alpha_mlt` (`inlist_to_end_core_he_burn:134`) with no
        # hook of its own, so upstream runs `default_other_alpha_mlt`
        # (`star/other/other_alpha_mlt.f90:30-39`), which SPYRES reproduces.
        rep = star.run_test_suite_case(
            run_dir,
            max_steps_per_stage=2,
            verify_restart=True,
            extras=resolve_case_extras("star", cdir),
        )
        assert rep["tier"] == 0
        assert rep["passed"] is False
        assert rep["assertions_passed"]
        assert rep["photo_restart_verified"]
