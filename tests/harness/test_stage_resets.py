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


def test_mesa_defaults_lookup_broadcast_and_array_slot(
    tmp_path: pathlib.Path,
) -> None:
    defaults = tmp_path / "star" / "defaults"
    defaults.mkdir(parents=True)
    (defaults / "controls.defaults").write_text(
        "      overshoot_f(:) = 0d0\n      overshoot_f(2) = 1d0\n",
        encoding="utf-8",
    )
    (defaults / "star_job.defaults").write_text(
        "      required_termination_code_string(:) = ''\n",
        encoding="utf-8",
    )
    lookup = stage_resets.mesa_defaults_lookup(tmp_path)
    # `x(:) = v` reaches every slot, an explicit element overrides it.
    s3 = lookup("controls", "overshoot_f", "3")
    s2 = lookup("controls", "overshoot_f", "2")
    assert s3 is not None and s3.value == 0.0
    assert s2 is not None and s2.value == 1.0
    bare = lookup("star_job", "required_termination_code_string", None)
    assert bare is not None and bare.array_slot == "1"


def test_canonical_provenance_names_array_writes_by_first_element(
    tmp_path: pathlib.Path,
) -> None:
    defaults = tmp_path / "star" / "defaults"
    defaults.mkdir(parents=True)
    (defaults / "star_job.defaults").write_text(
        "      required_termination_code_string(:) = ''\n"
        "      pgstar_flag = .false.\n",
        encoding="utf-8",
    )
    lookup = stage_resets.mesa_defaults_lookup(tmp_path)
    key = "star_job.required_termination_code_string"
    prov = {
        key: {
            "effective_value": "b",
            "history": [{"kind": "InlistAssignment", "value": "b", "seq": 3}],
        },
        f"{key}(1)": {
            "effective_value": "a",
            "history": [{"kind": "InlistAssignment", "value": "a", "seq": 1}],
        },
        "star_job.pgstar_flag": {
            "effective_value": True,
            "history": [{"kind": "InlistAssignment", "value": True}],
        },
    }
    out = stage_resets.canonical_provenance(prov, lookup)
    assert set(out) == {f"{key}(1)", "star_job.pgstar_flag"}
    merged = out[f"{key}(1)"]
    # One slot under two spellings: events merge in seq order.
    assert [ev["value"] for ev in merged["history"]] == ["a", "b"]
    assert merged["effective_value"] == "b"
    assert all(ev["subscript"] == "1" for ev in merged["history"][1:])
    assert out["star_job.pgstar_flag"] is prov["star_job.pgstar_flag"]
