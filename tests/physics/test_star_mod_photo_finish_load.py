# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for standalone `.mod` and `.photo` `finish_load_model` parity."""

from __future__ import annotations

import pathlib

import numpy as np

from spyres import star


def _zams_4msun_mod_str() -> str:
    """Serialize a 4.0 Msun Z=0.02 ZAMS model to `.mod` text."""
    return star.StarModel.from_zams(
        initial_mass=4.0, initial_z=0.02, eval_hydro=False
    ).to_mod_str()


def _zams_4msun_photo_bytes() -> bytes:
    """Serialize a 4.0 Msun Z=0.02 ZAMS model to `.photo` bytes."""
    return star.StarModel.from_zams(
        initial_mass=4.0, initial_z=0.02, eval_hydro=False
    ).to_photo_bytes()


def test_from_mod_str_eval_hydro_true_populates_brunt_n2() -> None:
    """`from_mod_str(..., eval_hydro=True, zbase=...)` runs Brunt setup."""
    mod_text = _zams_4msun_mod_str()
    model = star.StarModel.from_mod_str(mod_text, eval_hydro=True, zbase=0.02)
    assert np.any(model.brunt_n2 != 0.0)


def test_from_mod_str_eval_hydro_true_sets_teff_and_mlt_vc() -> None:
    """`from_mod_str(..., eval_hydro=True, zbase=...)` sets `teff`/`mlt_vc`."""
    mod_text = _zams_4msun_mod_str()
    model = star.StarModel.from_mod_str(mod_text, eval_hydro=True, zbase=0.02)
    assert model.okay_to_set_mlt_vc is True
    assert model.teff > 0.0
    assert np.any(model.mlt_vc > 0.0)


def test_from_mod_file_eval_hydro_true_matches_from_mod_str(
    tmp_path: pathlib.Path,
) -> None:
    """`from_mod_file(..., eval_hydro=True, zbase=...)` matches str."""
    mod_text = _zams_4msun_mod_str()
    mod_path = tmp_path / "zams4.mod"
    mod_path.write_text(mod_text, encoding="utf-8")

    by_str = star.StarModel.from_mod_str(mod_text, eval_hydro=True, zbase=0.02)
    by_file = star.StarModel.from_mod_file(
        mod_path, eval_hydro=True, zbase=0.02
    )
    assert by_file.teff == by_str.teff
    np.testing.assert_array_equal(
        by_file.mlt_vc.view(np.uint64), by_str.mlt_vc.view(np.uint64)
    )
    np.testing.assert_array_equal(
        by_file.brunt_n2.view(np.uint64), by_str.brunt_n2.view(np.uint64)
    )


def test_from_mod_str_default_skips_finish_load_model() -> None:
    """`from_mod_str` defaults to `eval_hydro=False`."""
    mod_text = _zams_4msun_mod_str()
    model = star.StarModel.from_mod_str(mod_text, zbase=0.02)
    assert model.teff == -1.0
    assert np.all(model.brunt_n2 == 0.0)


def test_from_photo_bytes_eval_hydro_true_populates_brunt_n2() -> None:
    """`from_photo_bytes(..., eval_hydro=True)` runs Brunt setup."""
    photo_bytes = _zams_4msun_photo_bytes()
    model = star.StarModel.from_photo_bytes(photo_bytes, eval_hydro=True)
    assert np.any(model.brunt_n2 != 0.0)


def test_from_photo_bytes_eval_hydro_true_sets_teff_and_mlt_vc() -> None:
    """`from_photo_bytes(..., eval_hydro=True)` sets `teff` and `mlt_vc`."""
    photo_bytes = _zams_4msun_photo_bytes()
    model = star.StarModel.from_photo_bytes(photo_bytes, eval_hydro=True)
    assert model.teff > 0.0
    assert np.any(model.mlt_vc > 0.0)


def test_from_photo_bytes_default_skips_finish_load_model() -> None:
    """`from_photo_bytes` defaults to `eval_hydro=False`."""
    photo_bytes = _zams_4msun_photo_bytes()
    model = star.StarModel.from_photo_bytes(photo_bytes)
    assert model.teff == -1.0
    assert np.all(model.brunt_n2 == 0.0)
