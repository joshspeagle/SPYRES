# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for `spyres.testing.harness.stage_resets` (#2234)."""

from __future__ import annotations

import pathlib

from spyres.testing.harness import stage_resets


def test_split_qualified_key_handles_scalars_and_subscripts() -> None:
    split = stage_resets.split_qualified_key
    assert split("controls.mesh_delta_coeff") == (
        "controls",
        "mesh_delta_coeff",
        None,
    )
    assert split("controls.x_ctrl(3)") == ("controls", "x_ctrl", "3")
    assert split("star_job.a(1,2)") == ("star_job", "a", "1,2")


def test_loaded_and_written_keys_separate_static_and_runtime() -> None:
    prov = {
        "controls.a": {"history": [{"kind": "InlistAssignment"}]},
        "controls.b": {
            "history": [{"kind": "MesaInternalWrite", "model_number": 4}]
        },
        "controls.c": {
            "history": [
                {"kind": "MesaDefault", "actor": stage_resets.STAGE_RESET_ACTOR}
            ]
        },
        "controls.__freeze_initial__": {"history": [{"kind": "StageDefault"}]},
    }
    assert stage_resets.stage_loaded_keys(prov) == {"controls.a", "controls.c"}
    assert stage_resets.stage_written_keys(prov) == {"controls.a", "controls.b"}


def test_mesa_defaults_lookup_reads_defaults_files(
    tmp_path: pathlib.Path,
) -> None:
    defaults = tmp_path / "star" / "defaults"
    defaults.mkdir(parents=True)
    (defaults / "controls.defaults").write_text(
        "      max_model_number = -1\n"
        "      mesh_delta_coeff = 1d0\n"
        "      x_ctrl(1:3) = 0d0\n",
        encoding="utf-8",
    )
    (defaults / "controls_dev.defaults").write_text(
        "      max_model_number = 7\n", encoding="utf-8"
    )
    lookup = stage_resets.mesa_defaults_lookup(tmp_path)
    mmn = lookup("controls", "MAX_MODEL_NUMBER", None)
    assert mmn is not None
    assert (mmn.value, mmn.file) == (7, "star/defaults/controls_dev.defaults")
    mdc = lookup("controls", "mesh_delta_coeff", None)
    assert mdc is not None and mdc.value == 1.0 and mdc.line == 2
    x2 = lookup("controls", "x_ctrl", "2")
    assert x2 is not None and x2.value == 0.0
    assert lookup("controls", "no_such_key", None) is None
    assert lookup("kap", "Zbase", None) is None
