# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for gcov coverage runner input staging and strict step gates."""

from __future__ import annotations

import hashlib
import pathlib
import sys
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
COVERAGE_DIR = REPO_ROOT / "benchmarks" / "fortran_mesa" / "coverage"
if str(COVERAGE_DIR) not in sys.path:
    sys.path.insert(0, str(COVERAGE_DIR))

import run_gcov_cases  # noqa: E402

from spyres.testing.harness import regenerated_inputs  # noqa: E402


def test_load_manifest_cases_carries_regenerated_inputs_and_stages(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_gcov_cases carries regenerated_inputs and stages replacement .mod."""
    specs = run_gcov_cases.load_manifest_cases(
        run_gcov_cases.DEFAULT_MANIFEST,
        {},
        {"star"},
        ["star/make_pre_ccsn_13bvn"],
        None,
        "manifest",
        None,
    )
    assert len(specs) == 1
    (rep,) = specs[0].regenerated_inputs
    assert rep.file == "standard_after_si_burn.mod"
    root = tmp_path / "inputs" / "star" / "test_suite" / "make_pre_ccsn_13bvn"
    root.mkdir(parents=True)
    (root / "rn").write_text("#!/bin/bash\n", encoding="utf-8")
    (root / rep.file).write_text("shipped\n", encoding="utf-8")
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "tmp"))
    (tmp_path / "tmp").mkdir()
    staged = regenerated_inputs.stage_case_dir(
        "star",
        root,
        specs[0].regenerated_inputs,
        run_gcov_cases.REPO_ROOT,
    )
    got = hashlib.sha256((staged / rep.file).read_bytes()).hexdigest()
    assert got == rep.sha256


def test_parse_mesa_telemetry_uses_step_table_without_runtime_footer() -> None:
    """Cases without runtime footers extract their final model step count."""
    sample = (
        "        682   8.311000   4470.000   3.15   3.43   7.0\n"
        "        683   8.311612   4470.477   3.15   3.43   7.0\n"
        "termination code: xa_central_lower_limit\n"
    )
    telem = run_gcov_cases.parse_mesa_telemetry(sample, suite="star")
    assert telem["stage_steps"] == [683]
    assert telem["steps"] == 683
    assert telem["stage_codes"] == ["xa_central_lower_limit"]


def test_check_reference_match_fails_closed_on_empty_or_wrong_steps() -> None:
    """Empty stage_steps or mismatch against mesa_stage_steps.json fails."""
    ref_entry = {
        "run_status": "ok",
        "stage_codes": ["xa_central_lower_limit"],
        "stage_steps": [683],
        "steps_from_case_result_only": True,
    }
    empty_telem = {
        "stage_codes": ["xa_central_lower_limit"],
        "stage_steps": [],
    }
    ok_empty, reason_empty = run_gcov_cases.check_reference_match(
        "star", "custom_colors", "", empty_telem, ref_entry, [683]
    )
    assert not ok_empty
    assert reason_empty is not None and "stage_steps" in reason_empty

    good_telem = {
        "stage_codes": ["xa_central_lower_limit"],
        "stage_steps": [683],
    }
    ok_bad_json, reason_bad_json = run_gcov_cases.check_reference_match(
        "star", "custom_colors", "", good_telem, ref_entry, [684]
    )
    assert not ok_bad_json
    assert reason_bad_json is not None and "mesa_stage_steps.json" in (
        reason_bad_json
    )

    ok_match, reason_match = run_gcov_cases.check_reference_match(
        "star", "custom_colors", "", good_telem, ref_entry, [683]
    )
    assert ok_match and reason_match is None


def test_check_reference_match_without_reference_stages_uses_evidence() -> None:
    """A no-stage reference (RSP LINA scan) ignores scan rows as steps."""
    ref_entry = {
        "run_status": "ok",
        "stage_codes": [],
        "stage_steps": [],
        "evidence": ["failed in other_rsp_build_model"],
    }
    # The fallback reads the last model row of the scan as a step count.
    scan_telem = {"stage_codes": [], "stage_steps": [951], "stages": []}
    out_text = "...\nfailed in other_rsp_build_model\n"
    ok, reason = run_gcov_cases.check_reference_match(
        "star", "lina_scan", out_text, scan_telem, ref_entry, []
    )
    assert ok and reason is None

    ok_missing, reason_missing = run_gcov_cases.check_reference_match(
        "star", "lina_scan", "...\n", scan_telem, ref_entry, []
    )
    assert not ok_missing
    assert reason_missing is not None and "evidence" in reason_missing

    staged_telem = {
        "stage_codes": [],
        "stage_steps": [951],
        "stages": [{"steps": 951, "retries": 0}],
    }
    ok_staged, reason_staged = run_gcov_cases.check_reference_match(
        "star", "lina_scan", out_text, staged_telem, ref_entry, []
    )
    assert not ok_staged
    assert reason_staged is not None and "expected none" in reason_staged

    ok_json, reason_json = run_gcov_cases.check_reference_match(
        "star", "lina_scan", out_text, scan_telem, ref_entry, [951]
    )
    assert not ok_json
    assert reason_json is not None and "expected none" in reason_json

    no_evidence = {**ref_entry, "evidence": []}
    ok_vacuous, reason_vacuous = run_gcov_cases.check_reference_match(
        "star", "lina_scan", out_text, scan_telem, no_evidence, []
    )
    assert not ok_vacuous
    assert reason_vacuous is not None and "no termination evidence" in (
        reason_vacuous
    )


def test_load_stage_steps_reference_covers_all_manifest_cases() -> None:
    """mesa_stage_steps.json supplies stage steps for every manifest case."""
    table = run_gcov_cases.load_stage_steps_reference(
        run_gcov_cases.DEFAULT_STAGE_STEPS
    )
    assert len(table) == 106
    assert table[("star", "make_pre_ccsn_13bvn")] == [3920]
    assert table[("star", "custom_colors")] == [683]
