# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the input validation behind the ``mesa-overlay`` workflow."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load() -> types.ModuleType:
    path = REPO_ROOT / "scripts" / "ci" / "mesa_overlay_inputs.py"
    spec = importlib.util.spec_from_file_location("mesa_overlay_inputs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


moi = _load()


def _env(**over: str) -> dict[str, str]:
    env = {"MODE": "gcov", "CASES": "star/1.3M_ms_high_Z"}
    env.update(over)
    return env


def test_build_mode_plans_a_build_and_no_case_jobs() -> None:
    out = moi.plan({"MODE": "build"}, REPO_ROOT)
    assert out["build"] == "true"
    assert out["has_cases"] == "false"
    assert json.loads(out["matrix"]) == {"include": []}


def test_gcov_timeout_follows_run_gcov_cases_rule() -> None:
    walls = moi.mesa_wall_table(REPO_ROOT)
    out = moi.plan(_env(CASES="star/1.3M_ms_high_Z star/timing"), REPO_ROOT)
    rows = json.loads(out["matrix"])["include"]
    for row in rows:
        wall = walls.get((row["suite"], row["case"]))
        want = 1800 if wall is None else max(1800, int(6.0 * wall))
        assert row["timeout_sec"] == min(14400, want)
        assert row["job_minutes"] == min(
            moi.MAX_JOB_MIN, -(-row["timeout_sec"] // 60) + moi.HEADROOM_MIN
        )
    assert out["build"] == "true"
    assert out["capture_args"] == "[]"


def test_gcov_timeout_caps_long_cases_at_14400_seconds() -> None:
    assert moi.gcov_timeout(10_000.0, None) == 14400
    assert moi.gcov_timeout(None, None) == 1800
    assert moi.gcov_timeout(100.0, None) == 1800
    assert moi.gcov_timeout(10_000.0, 60) == 60


def test_gcov_memory_cap_defaults_to_the_census_value() -> None:
    out = moi.plan(_env(), REPO_ROOT)
    assert json.loads(out["matrix"])["include"][0]["max_rss_gb"] == 8.0
    out = moi.plan(_env(MAX_RSS_GB="12"), REPO_ROOT)
    assert json.loads(out["matrix"])["include"][0]["max_rss_gb"] == 12.0


def test_build_run_id_skips_the_build() -> None:
    out = moi.plan(_env(BUILD_RUN_ID="123456789"), REPO_ROOT)
    assert out["build"] == "false"
    assert out["build_run_id"] == "123456789"


def test_case_with_op_mono_bundles_carries_them_into_the_matrix() -> None:
    bundles = moi.manifest_data_bundles(REPO_ROOT)
    case = next(k for k, v in bundles.items() if v)
    out = moi.plan(_env(CASES=f"{case[0]}/{case[1]}"), REPO_ROOT)
    row = json.loads(out["matrix"])["include"][0]
    assert row["data_bundles"].split() == bundles[case]


def test_capture_options_become_run_capture_arguments() -> None:
    out = moi.plan(
        _env(
            MODE="capture",
            CASES="star/tzo",
            MODELS="3",
            FIRST_MODEL="5",
            ZONES="1,5,10-20",
            FAMILIES="TDC,MLT",
            PROBES="benchmarks/fortran_mesa/replay/probes.toml",
        ),
        REPO_ROOT,
    )
    assert json.loads(out["capture_args"]) == [
        "--models",
        "3",
        "--first-model",
        "5",
        "--zones",
        "1,5,10-20",
        "--families",
        "TDC,MLT",
        "--probes",
        "benchmarks/fortran_mesa/replay/probes.toml",
    ]
    row = json.loads(out["matrix"])["include"][0]
    assert row["timeout_sec"] == 1800


def test_capture_defaults_to_two_models() -> None:
    out = moi.plan(_env(MODE="capture", CASES="star/tzo"), REPO_ROOT)
    assert json.loads(out["capture_args"]) == ["--models", "2"]


@pytest.mark.parametrize(
    "case", ["astero/example_astero", "star/gyre_in_mesa_ms", "star/rsp_gyre"]
)
def test_capture_refuses_cases_that_link_pulse_taps(case: str) -> None:
    with pytest.raises(moi.InputError, match="pulse-tap"):
        moi.plan(_env(MODE="capture", CASES=case), REPO_ROOT)


@pytest.mark.parametrize(
    "over",
    [
        {"MODE": "bogus"},
        {"MODE": "build", "CASES": "star/tzo"},
        {"MODE": "build", "BUILD_RUN_ID": "1"},
        {"CASES": ""},
        {"CASES": "star/unknown"},
        {"BUILD_RUN_ID": "12;rm"},
        {"BUILD_RUN_ID": "0"},
        {"TIMEOUT_SEC": "0"},
        {"TIMEOUT_SEC": "x"},
        {"TIMEOUT_SEC": str(moi.MAX_TIMEOUT_SEC + 1)},
        {"MAX_RSS_GB": "nan"},
        {"MAX_RSS_GB": "16"},
        {"MAX_RSS_GB": "x"},
        {"MODE": "capture", "MODELS": "0"},
        {"MODE": "capture", "MODELS": "two"},
        {"MODE": "capture", "FIRST_MODEL": "-1"},
        {"MODE": "capture", "ZONES": "1;id"},
        {"MODE": "capture", "FAMILIES": "TDC MLT"},
        {"MODE": "capture", "PROBES": "../probes.toml"},
        {"MODE": "capture", "PROBES": "benchmarks/fortran_mesa/replay/x.toml"},
    ],
)
def test_plan_rejects_invalid_inputs(over: dict[str, str]) -> None:
    with pytest.raises(moi.InputError):
        moi.plan(_env(**over), REPO_ROOT)


def test_main_writes_github_outputs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.setenv("MODE", "gcov")
    monkeypatch.setenv("CASES", "star/timing")
    out = tmp_path / "out"
    assert moi.main(["plan", "--github-output", str(out)]) == 0
    keys = [ln.split("=", 1)[0] for ln in out.read_text().splitlines()]
    assert keys == [
        "build",
        "build_run_id",
        "has_cases",
        "matrix",
        "capture_args",
    ]
