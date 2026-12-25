# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the frozen-engine resolution-ladder runner and summarizer."""

from __future__ import annotations

import json
import math
import pathlib
import tomllib

import numpy as np
import pytest

from spyres.lab.drift import ladder, spec

MINIMAL_NOTE = """
schema = "spyres-drift-target/1"
canary = "toy"
spec_sha256 = ""

[purpose]
summary = "Synthetic ladder test note."
sources = ["synthetic"]

[[windows]]
id = "main"
suite = "star"
case = "toy"
reference_part = 2
stage_inlist = "inlist_toy"
histories = { star = "LOGS/history.data" }

[windows.termination]
class = "physical_threshold"
code = "log_L_upper_limit"
pinned = ["log_L"]
description = "toy"

[[clocks]]
name = "tams"
window = "main"
quantity = "center_h1"
value = 1e-4
direction = "falling"
interp = "log10"
description = "tams"

[[clocks]]
name = "end"
window = "main"
at = "end"
description = "end"

[[observables]]
name = "age_at_end"
tier = 1
kind = "event"
window = "main"
quantity = "star_age"
clock = "end"
units = "yr"
floor = 1.0
floor_reason = "toy"
description = "end age"

[[observables]]
name = "he_core_mass_at_end"
tier = 1
kind = "event"
window = "main"
quantity = "he_core_mass"
clock = "end"
units = "Msun"
floor = 1e-4
floor_reason = "toy"
description = "end core mass"
"""


def _write_mesa_history(
    path: pathlib.Path,
    *,
    models: list[int],
    star_age: list[float],
    log_l: list[float],
    center_h1: list[float],
    mass_conv_core: list[float],
    he_core_mass: list[float],
    log_r: list[float],
    conv_mx1_top: list[float],
    conv_mx1_bot: list[float],
    star_mass: list[float],
) -> None:
    cols = (
        "model_number",
        "star_age",
        "log_L",
        "center_h1",
        "mass_conv_core",
        "he_core_mass",
        "log_R",
        "conv_mx1_top",
        "conv_mx1_bot",
        "star_mass",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        " 1 2 3",
        " version_number compiler build",
        ' "r26.4.1" "rustc" "spyres"',
        "",
        " " + " ".join(str(i + 1) for i in range(len(cols))),
        " " + " ".join(cols),
    ]
    rows = []
    for row in zip(
        models,
        star_age,
        log_l,
        center_h1,
        mass_conv_core,
        he_core_mass,
        log_r,
        conv_mx1_top,
        conv_mx1_bot,
        star_mass,
        strict=True,
    ):
        rows.append(" " + " ".join(f"{v:.16E}" for v in row))
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def test_build_inlist_overlay_replaces_and_inserts_without_duplicates() -> None:
    base = (
        "&controls\n"
        "   max_model_number = 500\n"
        "   max_timestep_factor = 1.2d0\n"
        "   max_timestep_factor = 1.1d0\n"
        "   history_interval = 1\n"
        "/ ! end of controls namelist\n"
    )
    out = ladder.build_inlist_overlay(
        base,
        {
            "max_model_number": "4000",
            "max_timestep_factor": "1.05d0",
            "mesh_delta_coeff": "1d0",
            "time_delta_coeff": "0.25d0",
        },
    )
    assert out.count("max_timestep_factor") == 1
    assert "max_model_number = 4000" in out
    assert "max_timestep_factor = 1.05d0" in out
    assert "mesh_delta_coeff = 1d0" in out
    assert "time_delta_coeff = 0.25d0" in out
    assert "history_interval = 1" in out
    assert out.index("mesh_delta_coeff") < out.index("/ ! end of controls")


def test_build_inlist_overlay_rejects_missing_controls_namelist() -> None:
    with pytest.raises(ValueError, match="&controls"):
        ladder.build_inlist_overlay("&star_job\n/\n", {"mesh_delta_coeff": "1"})


def test_stage_mesa_root_copies_only_target_case_and_keeps_source_clean(
    tmp_path: pathlib.Path,
) -> None:
    src = tmp_path / "mesa_src"
    case_dir = src / "star" / "test_suite" / "toy"
    case_dir.mkdir(parents=True)
    inlist = case_dir / "inlist_toy"
    orig = "&controls\n   max_model_number = 500\n/\n"
    inlist.write_text(orig, encoding="utf-8")
    (src / "star" / "test_suite" / "other").mkdir()
    (src / "data").mkdir()

    dst = tmp_path / "mesa_dst"
    ladder.stage_mesa_root(
        src, dst, "star", "toy", "inlist_toy", {"mesh_delta_coeff": "0.9d0"}
    )
    assert (dst / "data").is_symlink()
    assert (dst / "star" / "test_suite" / "other").is_symlink()
    assert not (dst / "star" / "test_suite" / "toy").is_symlink()
    assert "mesh_delta_coeff = 0.9d0" in (
        dst / "star" / "test_suite" / "toy" / "inlist_toy"
    ).read_text(encoding="utf-8")
    assert inlist.read_text(encoding="utf-8") == orig


def test_parse_trace_summary_extracts_last_suite_line() -> None:
    log = (
        "rates cache: warm\n"
        "suite=star case=1.3M_ms_high_Z status=ok term=log_L_upper_limit "
        "steps=931 retries=0 wall_s=417.76 peak_rss_gb=3.12 "
        "history=LOGS/history.data\n"
    )
    kv = ladder.parse_trace_summary(log)
    assert kv["steps"] == "931"
    assert kv["term"] == "log_L_upper_limit"
    assert float(kv["peak_rss_gb"]) == pytest.approx(3.12)


def test_extract_windowed_diagnostics_matches_closed_form() -> None:
    # Linear age 0..1000, log_L rises linearly 0.0 -> 0.8 (hits 0.7 at age 875).
    # center_h1 drops geometrically from 1.0 to 1e-4 (hits 1e-3 at age 750).
    ages = np.array([0.0, 250.0, 500.0, 750.0, 1000.0])
    hist = {
        "star_age": ages,
        "log_L": ages * 0.0008,
        "center_h1": np.array([1.0, 1e-1, 1e-2, 1e-3, 1e-4]),
        "mass_conv_core": np.array([0.1, 0.08, 0.06, 0.04, 0.0]),
        "he_core_mass": np.array([0.0, 0.05, 0.1, 0.12, 0.15]),
        "log_R": np.array([0.1, 0.2, 0.3, 0.4, 0.5]),
        "conv_mx1_top": np.array([0.0, 0.0, 0.0, 1.0, 1.0]),
        "conv_mx1_bot": np.array([0.0, 0.0, 0.0, 0.9, 0.8]),
        "star_mass": np.full(5, 1.3),
    }
    diag = ladder.extract_windowed_diagnostics(hist, log_l_fixed=0.58)
    assert diag["age_end_yr"] == pytest.approx(875.0, rel=1e-12)
    assert diag["age_xh_yr"] == pytest.approx(750.0, rel=1e-12)
    # Mean of linear 0.0008 * t over [0, 750] is 0.0008 * 375 = 0.3 exactly.
    assert diag["mean_log_L_ms"] == pytest.approx(0.3, abs=1e-12)
    assert diag["mean_log_L_full"] == pytest.approx(0.4, abs=1e-12)
    assert diag["he_core_mass_end_msun"] == pytest.approx(0.15, rel=1e-12)
    # At age 875 (midpoint of [750, 1000]), env mass is avg(0.13, 0.26)=0.195.
    assert diag["menv_end_msun"] == pytest.approx(0.195, rel=1e-12)
    assert math.isnan(diag["age_L0p58_yr"])


def test_summarize_runs_and_render_toml_round_trip(
    tmp_path: pathlib.Path,
) -> None:
    note_path = tmp_path / "toy.toml"
    note_path.write_text(MINIMAL_NOTE, encoding="utf-8")
    note = spec.load_note(note_path)

    run_dirs: list[tuple[float, pathlib.Path]] = []
    for mesh, end_age in ((0.9, 100.0), (1.0, 110.0), (1.1, 120.0)):
        rdir = tmp_path / f"run_m{mesh:g}"
        _write_mesa_history(
            rdir / "LOGS" / "history.data",
            models=[10, 11, 12],
            star_age=[0.0, 50.0, end_age],
            log_l=[0.2, 0.5, 0.72],
            center_h1=[0.6, 1e-3, 5e-5],
            mass_conv_core=[0.08, 0.04, 0.0],
            he_core_mass=[0.0, 0.1, 0.16],
            log_r=[0.1, 0.3, 0.5],
            conv_mx1_top=[0.0, 1.0, 1.0],
            conv_mx1_bot=[0.0, 0.9, 0.8],
            star_mass=[1.3, 1.3, 1.3],
        )
        (rdir / "run.json").write_text(
            json.dumps(
                {
                    "termination_code": "log_L_upper_limit",
                    "wall_s": 12.5,
                    "wait4_peak_rss_kib": 1024 * 1024,
                    "steps": 3,
                    "retries": 0,
                    "trace_peak_rss_gb": 1.05,
                }
            ),
            encoding="utf-8",
        )
        run_dirs.append((mesh, rdir))

    summary = ladder.summarize_runs(
        note=note,
        window_id="main",
        run_dirs=run_dirs,
        controls={"time_delta_coeff": "0.25d0"},
        shared_prestart_photo="x009 (model 9, default mesh_delta_coeff=1.0)",
        frozen_engine_commit="deadbeef",
    )
    rendered = ladder.render_summary_toml(summary)
    parsed = tomllib.loads(rendered)
    assert parsed["n_meshes"] == 3
    assert "x009" in parsed["shared_prestart_photo"]
    assert parsed["pinned_summary"]["age_at_end"]["mean"] == pytest.approx(
        110.0, rel=1e-12
    )
    assert parsed["pinned_summary"]["age_at_end"]["sd"] == pytest.approx(
        10.0, rel=1e-12
    )
    assert len(parsed["members"]) == 3
    assert parsed["members"][1]["termination_code"] == "log_L_upper_limit"
    assert parsed["members"][1]["last_star_age_raw"] == "1.1000000000000000E+02"
    assert parsed["members"][1]["last_log_L_raw"] == "7.1999999999999997E-01"
