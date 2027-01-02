# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and workflow-wiring tests for ``scripts/ci/ladder_overlay.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import re
import subprocess
import sys
import types
from typing import Any

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "ladder_overlay.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ladder-overlay.yml"


def _load_module() -> types.ModuleType:
    name = "ladder_overlay_under_test"
    spec = importlib.util.spec_from_file_location(name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _load_yaml(path: pathlib.Path) -> dict[Any, Any]:
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    return doc


def _make_mesa_fixture(
    tmp_path: pathlib.Path,
    *,
    suite: str = "star",
    case: str = "1.3M_ms_high_Z",
    with_header: bool = True,
    main_inlist_name: str = "inlist_1.3M_ms_high_Z",
    extra_controls: str = "   history_interval = 10\n",
) -> pathlib.Path:
    mesa_dir = tmp_path / "mesa"
    ts_dir = mesa_dir / suite / "test_suite"
    case_dir = ts_dir / case
    case_dir.mkdir(parents=True)
    (ts_dir / "test_suite_helpers").write_text("# helpers\n", encoding="utf-8")
    if with_header:
        header_name = f"{main_inlist_name}_header"
        (case_dir / "rn").write_text(
            f"#!/usr/bin/env bash\ndo_one {header_name} final.mod\n",
            encoding="utf-8",
        )
        (case_dir / header_name).write_text(
            "&star_job\n"
            f"   read_extra_star_job_inlist(1) = .true.\n"
            f"   extra_star_job_inlist_name(1) = '{main_inlist_name}'\n"
            "/\n"
            "&controls\n"
            f"   read_extra_controls_inlist(1) = .true.\n"
            f"   extra_controls_inlist_name(1) = '{main_inlist_name}'\n"
            "/\n",
            encoding="utf-8",
        )
    else:
        (case_dir / "rn").write_text(
            f"#!/usr/bin/env bash\ndo_one {main_inlist_name} final.mod\n",
            encoding="utf-8",
        )

    (case_dir / main_inlist_name).write_text(
        "&star_job\n"
        "   load_saved_model = .true.\n"
        "/ ! end of star_job\n"
        "&eos\n"
        "/\n"
        "&kap\n"
        "   Zbase = 0.04d0\n"
        "/\n"
        "&controls\n"
        "   max_model_number = 500\n"
        "   mesh_delta_coeff = 1.0 ! default\n"
        f"{extra_controls}"
        "/ ! end of controls\n",
        encoding="utf-8",
    )
    return mesa_dir


def test_plan_builds_valid_matrix_and_injects_history_interval_one() -> None:
    """``plan`` merges base + point overlays and enforces history_interval."""
    mod = _load_module()
    outputs = mod.plan(
        {
            "CASE": "star/1.3M_ms_high_Z",
            "BASE_OVERLAY_JSON": json.dumps(
                {"controls": {"time_delta_coeff": 0.25}}
            ),
            "OVERLAYS_JSON": json.dumps(
                [
                    {
                        "label": "m0.9",
                        "overlay": {"controls": {"mesh_delta_coeff": 0.9}},
                    },
                    {"overlay": {"controls": {"mesh_delta_coeff": 1.0}}},
                ]
            ),
            "PHOTO_RESTART_MODEL": "9",
        },
        REPO_ROOT,
    )
    assert outputs["suite"] == "star"
    assert outputs["case"] == "1.3M_ms_high_Z"
    assert outputs["photo_restart_model"] == "9"
    assert outputs["history_interval_one"] == "true"
    matrix = json.loads(outputs["matrix"])["include"]
    assert [row["label"] for row in matrix] == ["m0.9", "p02"]
    ov0 = json.loads(matrix[0]["overlay_json"])
    assert ov0["controls"] == {
        "history_interval": 1,
        "mesh_delta_coeff": 0.9,
        "time_delta_coeff": 0.25,
    }


def test_plan_rejects_bad_sections_duplicates_and_conflicts() -> None:
    """``plan`` fails closed on disallowed sections, duplicates, and types."""
    mod = _load_module()
    good_ov = json.dumps(
        [{"label": "m1", "overlay": {"controls": {"mesh_delta_coeff": 1.0}}}]
    )
    bad_envs = [
        # Unknown case
        {"CASE": "star/does_not_exist", "OVERLAYS_JSON": good_ov},
        # Disallowed namelist section
        {
            "CASE": "star/1.3M_ms_high_Z",
            "OVERLAYS_JSON": json.dumps(
                [{"overlay": {"pgstar": {"Grid1_win_flag": True}}}]
            ),
        },
        # Case-insensitive duplicate key inside JSON
        {
            "CASE": "star/1.3M_ms_high_Z",
            "OVERLAYS_JSON": (
                '[{"overlay":{"controls":'
                '{"mesh_delta_coeff":0.9,"MESH_DELTA_COEFF":1.0}}}]'
            ),
        },
        # Conflict between base overlay and point overlay
        {
            "CASE": "star/1.3M_ms_high_Z",
            "BASE_OVERLAY_JSON": json.dumps(
                {"controls": {"mesh_delta_coeff": 0.8}}
            ),
            "OVERLAYS_JSON": good_ov,
        },
        # Conflict with history_interval_one=true
        {
            "CASE": "star/1.3M_ms_high_Z",
            "BASE_OVERLAY_JSON": json.dumps(
                {"controls": {"history_interval": 5}}
            ),
            "OVERLAYS_JSON": good_ov,
        },
        # Duplicate labels
        {
            "CASE": "star/1.3M_ms_high_Z",
            "OVERLAYS_JSON": json.dumps(
                [
                    {"label": "dup", "overlay": {"controls": {"a": 1}}},
                    {"label": "dup", "overlay": {"controls": {"a": 2}}},
                ]
            ),
        },
        # Non-star photo restart
        {
            "CASE": "binary/evolve_both_stars",
            "PHOTO_RESTART_MODEL": "5",
            "OVERLAYS_JSON": good_ov,
        },
        # Unsafe string injection attempt
        {
            "CASE": "star/1.3M_ms_high_Z",
            "OVERLAYS_JSON": json.dumps(
                [{"overlay": {"controls": {"mlt_option": "Henyey\n/"}}}]
            ),
        },
        # Invalid timeout / RSS
        {
            "CASE": "star/1.3M_ms_high_Z",
            "TIMEOUT_SEC": "0",
            "OVERLAYS_JSON": good_ov,
        },
        {
            "CASE": "star/1.3M_ms_high_Z",
            "MAX_RSS_GB": "20.0",
            "OVERLAYS_JSON": good_ov,
        },
        # Too many points
        {
            "CASE": "star/1.3M_ms_high_Z",
            "OVERLAYS_JSON": json.dumps(
                [
                    {"overlay": {"controls": {"mesh_delta_coeff": 1.0}}}
                    for _ in range(mod.MAX_POINTS + 1)
                ]
            ),
        },
    ]
    for env in bad_envs:
        with pytest.raises(mod.InputError):
            mod.plan(env, REPO_ROOT)


def test_prepare_patches_copy_preserves_source_and_writes_record(
    tmp_path: pathlib.Path,
) -> None:
    """``prepare`` leaves source untouched and logs exact overlay + SHA-256."""
    mod = _load_module()
    mesa_dir = _make_mesa_fixture(tmp_path)
    orig_inlist = (
        mesa_dir
        / "star"
        / "test_suite"
        / "1.3M_ms_high_Z"
        / "inlist_1.3M_ms_high_Z"
    )
    orig_bytes = orig_inlist.read_bytes()

    overlay_root = tmp_path / "overlay_root"
    out_dir = tmp_path / "out"
    summary_path = tmp_path / "summary.md"
    rec = mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=overlay_root,
        out_dir=out_dir,
        suite="star",
        case="1.3M_ms_high_Z",
        label="m0.9",
        mode="point",
        overlay_json=json.dumps(
            {
                "controls": {
                    "mesh_delta_coeff": 0.9,
                    "time_delta_coeff": 0.25,
                    "history_interval": 1,
                }
            }
        ),
        photo_model=9,
        history_interval_one=True,
        target_inlist_name="",
        step_summary_path=summary_path,
    )

    # Source case directory is untouched.
    assert orig_inlist.read_bytes() == orig_bytes
    assert (
        overlay_root / "star" / "test_suite" / "test_suite_helpers"
    ).is_file()

    patched_inlist = (
        overlay_root
        / "star"
        / "test_suite"
        / "1.3M_ms_high_Z"
        / "inlist_1.3M_ms_high_Z"
    )
    patched_text = patched_inlist.read_text(encoding="utf-8")
    assert "mesh_delta_coeff = 0.9d0 ! default" in patched_text
    assert "time_delta_coeff = 0.25d0" in patched_text
    assert "history_interval = 1" in patched_text

    saved = json.loads(
        (out_dir / "overlay_record.json").read_text(encoding="utf-8")
    )
    assert saved == rec
    assert saved["accuracy_only"] is True
    assert saved["timing_comparable"] is False
    assert saved["target_inlist"] == "inlist_1.3M_ms_high_Z"
    assert (
        saved["original_inlist_sha256"]
        == hashlib.sha256(orig_bytes).hexdigest()
    )
    assert (
        saved["patched_inlist_sha256"]
        == hashlib.sha256(patched_inlist.read_bytes()).hexdigest()
    )
    assert "-   mesh_delta_coeff = 1.0 ! default" in saved["unified_diff"]
    summary_text = summary_path.read_text(encoding="utf-8")
    assert "Accuracy only (no timing)" in summary_text
    assert "mesh_delta_coeff = 0.9d0" in summary_text


def test_prepare_pre_photo_and_fail_closed_edge_cases(
    tmp_path: pathlib.Path,
) -> None:
    """``pre-photo`` patches only photo/model limits; bad targets fail."""
    mod = _load_module()
    mesa_dir = _make_mesa_fixture(
        tmp_path,
        extra_controls="   history_interval = 10\n   mesh_delta_coeff = 0.9\n",
    )
    out_dir = tmp_path / "pre_out"
    overlay_root = tmp_path / "pre_root"
    rec = mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=overlay_root,
        out_dir=out_dir,
        suite="star",
        case="1.3M_ms_high_Z",
        label="pre-photo-m9",
        mode="pre-photo",
        overlay_json="{}",
        photo_model=9,
        history_interval_one=True,
        target_inlist_name="",
        step_summary_path=None,
    )
    assert rec["rendered_overlay"] == {
        "controls": {
            "photo_interval": "9",
            "max_model_number": "9",
            "history_interval": "1",
        }
    }

    # Refuse overlay_root inside mesa_dir.
    with pytest.raises(mod.InputError, match="outside mesa_dir"):
        mod.prepare(
            mesa_dir=mesa_dir,
            overlay_root=mesa_dir / "inside",
            out_dir=tmp_path / "o2",
            suite="star",
            case="1.3M_ms_high_Z",
            label="bad",
            mode="point",
            overlay_json='{"controls":{"mesh_delta_coeff":1.0}}',
            photo_model=None,
            history_interval_one=False,
            target_inlist_name="",
            step_summary_path=None,
        )

    # Duplicate existing key in target inlist fails closed.
    with pytest.raises(mod.InputError, match="duplicate existing key"):
        mod.prepare(
            mesa_dir=mesa_dir,
            overlay_root=tmp_path / "dup_root",
            out_dir=tmp_path / "o3",
            suite="star",
            case="1.3M_ms_high_Z",
            label="dup",
            mode="point",
            overlay_json='{"controls":{"mesh_delta_coeff":0.8}}',
            photo_model=None,
            history_interval_one=False,
            target_inlist_name="",
            step_summary_path=None,
        )


def test_find_photo_matches_padded_name_and_rejects_ambiguous(
    tmp_path: pathlib.Path,
) -> None:
    """``find-photo`` resolves ``xNNN`` uniquely and fails on 0 or >1 hits."""
    mod = _load_module()
    pdir = tmp_path / "photos"
    pdir.mkdir()
    with pytest.raises(mod.InputError, match="found 0"):
        mod.find_photo(pdir, 9)

    (pdir / "x009").write_bytes(b"photo9")
    assert mod.find_photo(pdir, 9) == pdir / "x009"

    (pdir / "x0009").write_bytes(b"photo9dup")
    with pytest.raises(mod.InputError, match="found 2"):
        mod.find_photo(pdir, 9)


def test_ladder_overlay_workflow_wiring_and_safety() -> None:
    """Workflow is dispatch-only, least-privilege, and records overlays."""
    doc = _load_yaml(WORKFLOW_PATH)
    # PyYAML 1.1 loads bare `on:` as boolean True.
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    assert list(triggers.keys()) == ["workflow_dispatch"]
    assert doc["permissions"] == {"contents": "read"}

    jobs = doc["jobs"]
    assert set(jobs) == {"plan", "build", "pre-photo", "point"}
    assert "if" in jobs["pre-photo"]
    assert (
        jobs["pre-photo"]["timeout-minutes"]
        == "${{ fromJSON(needs.plan.outputs.job_minutes) }}"
    )
    assert "pre-photo.result == 'skipped'" in str(jobs["point"]["if"])

    for job_name, job in jobs.items():
        for step in job["steps"]:
            run = step.get("run")
            if isinstance(run, str):
                assert "${{ inputs." not in run, (
                    f"{job_name} interpolates inputs directly in shell"
                )

    upload_steps = [
        step
        for step in jobs["point"]["steps"]
        if str(step.get("uses", "")).startswith("actions/upload-artifact@")
    ]
    assert len(upload_steps) == 1
    assert upload_steps[0]["if"] == "always()"

    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "accuracy only" in wf_text.lower()
    assert "--step-summary" in wf_text
    assert "scripts/ci/ladder_overlay.py" in wf_text

    # case-run.yml must remain untouched by this PR.
    proc = subprocess.run(
        [
            "git",
            "diff",
            "--name-only",
            "origin/main",
            "--",
            ".github/workflows/case-run.yml",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == ""


_NUMERIC_WORKFLOW_KEYS = frozenset(
    {"timeout-minutes", "max-parallel", "retention-days"}
)
_FROM_JSON_OUTPUT_EXPR = re.compile(
    r"^\s*\$\{\{\s*fromJSON\(\s*[^()]*outputs\.[^()]*\s*\)\s*\}\}\s*$"
)
_MATRIX_EXPR = re.compile(r"^\s*\$\{\{\s*matrix\.[A-Za-z0-9_.-]+\s*\}\}\s*$")


def _iter_mappings(node: Any, path: str) -> list[tuple[str, dict[Any, Any]]]:
    found: list[tuple[str, dict[Any, Any]]] = []
    if isinstance(node, dict):
        found.append((path, node))
        for key, value in node.items():
            found.extend(_iter_mappings(value, f"{path}.{key}"))
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            found.extend(_iter_mappings(item, f"{path}[{idx}]"))
    return found


def _assert_numeric_outputs_use_from_json(jobs: dict[Any, Any]) -> None:
    """Fails if any numeric workflow field reads a raw string ``outputs.*``."""
    for job_name, job in jobs.items():
        for path, mapping in _iter_mappings(job, f"jobs.{job_name}"):
            for key in _NUMERIC_WORKFLOW_KEYS:
                if key not in mapping:
                    continue
                value = mapping[key]
                loc = f"{path}.{key}"
                if isinstance(value, (int, float)) and not isinstance(
                    value, bool
                ):
                    continue
                if isinstance(value, str):
                    if "outputs." in value:
                        assert _FROM_JSON_OUTPUT_EXPR.match(value), (
                            f"{loc} reads outputs.* without fromJSON(): "
                            f"{value!r}"
                        )
                        continue
                    if _MATRIX_EXPR.match(value):
                        continue
                raise AssertionError(
                    f"{loc} must be a literal number, matrix.*, or "
                    f"fromJSON(...outputs.*), got {value!r}"
                )


def test_ladder_overlay_numeric_fields_wrap_outputs_in_from_json() -> None:
    """Every numeric field reading job/step outputs uses ``fromJSON``."""
    doc = _load_yaml(WORKFLOW_PATH)
    jobs = doc["jobs"]
    _assert_numeric_outputs_use_from_json(jobs)

    # Confirm the checker rejects an unwrapped outputs.* numeric field.
    bad_jobs = {
        "pre-photo": {
            "timeout-minutes": "${{ needs.plan.outputs.job_minutes }}",
            "steps": [],
        }
    }
    with pytest.raises(AssertionError, match="without fromJSON"):
        _assert_numeric_outputs_use_from_json(bad_jobs)

    # Confirm step-level numeric fields are also checked.
    bad_step_jobs = {
        "point": {
            "steps": [
                {
                    "timeout-minutes": "${{ steps.cfg.outputs.mins }}",
                }
            ]
        }
    }
    with pytest.raises(AssertionError, match="without fromJSON"):
        _assert_numeric_outputs_use_from_json(bad_step_jobs)


def test_prepare_unlinks_symlinked_inlist_without_mutating_target(
    tmp_path: pathlib.Path,
) -> None:
    """``prepare`` replaces a symlinked inlist copy instead of mutating src."""
    mod = _load_module()
    mesa_dir = _make_mesa_fixture(tmp_path)
    case_dir = mesa_dir / "star" / "test_suite" / "1.3M_ms_high_Z"
    inlist_path = case_dir / "inlist_1.3M_ms_high_Z"
    external_target = tmp_path / "shared_inlist"
    orig_bytes = inlist_path.read_bytes()
    external_target.write_bytes(orig_bytes)
    inlist_path.unlink()
    inlist_path.symlink_to(external_target)

    overlay_root = tmp_path / "overlay_root"
    mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=overlay_root,
        out_dir=tmp_path / "out",
        suite="star",
        case="1.3M_ms_high_Z",
        label="m0.9",
        mode="point",
        overlay_json='{"controls":{"mesh_delta_coeff":0.9}}',
        photo_model=None,
        history_interval_one=False,
        target_inlist_name="",
        step_summary_path=None,
    )

    # Original symlink target is completely untouched.
    assert external_target.read_bytes() == orig_bytes
    assert inlist_path.is_symlink()

    # Workspace copy is a regular file containing the patch.
    copied = (
        overlay_root
        / "star"
        / "test_suite"
        / "1.3M_ms_high_Z"
        / "inlist_1.3M_ms_high_Z"
    )
    assert copied.is_file()
    assert not copied.is_symlink()
    assert "mesh_delta_coeff = 0.9d0 ! default" in copied.read_text(
        encoding="utf-8"
    )


def _trace_log(
    *,
    suite: str = "star",
    case: str = "1.3M_ms_high_Z",
    status: str = "ok",
    term: str = "log_L_upper_limit",
    steps: str = "940/219",
    retries: str = "0/0",
) -> str:
    return (
        "some diagnostic output\n"
        f"suite={suite} case={case} status={status} term={term} "
        f"steps={steps} retries={retries} wall_s=12.34 peak_rss_gb=2.50 "
        "history=LOGS/history.data\n"
    )


def test_check_result_handles_finished_cut_and_failed_runs(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``check_result`` refuses cut runs unless explicitly allowed."""
    mod = _load_module()

    def run_case(
        tag: str,
        *,
        case: str = "1.3M_ms_high_Z",
        exit_status: int = 0,
        status: str = "ok",
        term: str = "log_L_upper_limit",
        allow_max: bool = False,
    ) -> tuple[int, dict[str, Any], str]:
        out_dir = tmp_path / tag
        out_dir.mkdir()
        run_log = out_dir / "run.log"
        run_log.write_text(
            _trace_log(case=case, status=status, term=term),
            encoding="utf-8",
        )
        summary = out_dir / "summary.md"
        rc = mod.check_result(
            run_log=run_log,
            exit_status=exit_status,
            suite="star",
            case=case,
            label=tag,
            repo_root=REPO_ROOT,
            out_dir=out_dir,
            step_summary_path=summary,
            allow_max_model_number=allow_max,
        )
        payload = json.loads(
            (out_dir / "result.json").read_text(encoding="utf-8")
        )
        return rc, payload, summary.read_text(encoding="utf-8")

    # (a) 1.3M_ms_high_Z stopping on max_model_number is refused.
    rc, res, md = run_case("cut-refused", term="max_model_number")
    assert rc == 1
    assert res["finished"] is False
    assert res["verdict"] == "not_finished"
    assert res["required_termination"] == "log_L_upper_limit"
    assert "NOT FINISHED" in md
    assert "Raise controls.max_model_number" in md
    assert "::error::" in capsys.readouterr().err

    # (b) Same with allow_max_model_number=True exits 0 but stays NOT FINISHED.
    rc, res, md = run_case(
        "cut-allowed", term="max_model_number", allow_max=True
    )
    assert rc == 0
    assert res["finished"] is False
    assert res["verdict"] == "not_finished_allowed"
    assert "NOT FINISHED" in md
    assert "do NOT compare as a completed rung" in md

    # (c) 1.4M_ms_op_mono requires max_model_number -> FINISHED.
    rc, res, md = run_case(
        "op-mono-ok", case="1.4M_ms_op_mono", term="max_model_number"
    )
    assert rc == 0
    assert res["finished"] is True
    assert res["verdict"] == "finished"
    assert res["required_termination"] == "max_model_number"
    assert "**FINISHED**" in md

    # (d) 1.3M_ms_high_Z ending on log_L_upper_limit -> FINISHED.
    rc, res, md = run_case("hz-ok", term="log_L_upper_limit")
    assert rc == 0
    assert res["finished"] is True
    assert res["verdict"] == "finished"
    assert "**FINISHED**" in md

    # (e) Unexpected termination (min_timestep_limit) is refused.
    rc, res, md = run_case("unexpected", term="min_timestep_limit")
    assert rc == 1
    assert res["finished"] is False
    assert res["verdict"] == "not_finished"
    assert "NOT FINISHED" in md
    assert "min_timestep_limit" in md
    assert "::error::" in capsys.readouterr().err

    # (f) Trace failure / timeout returns non-zero with FAILED verdict.
    rc, res, md = run_case(
        "timeout", exit_status=1, status="timeout", term="none"
    )
    assert rc == 1
    assert res["finished"] is False
    assert res["verdict"] == "failed"
    assert "**FAILED**" in md


def test_plan_and_workflow_plumb_allow_max_model_number() -> None:
    """``plan`` and workflow plumb ``allow_max_model_number`` into check."""
    mod = _load_module()
    base_env = {
        "CASE": "star/1.3M_ms_high_Z",
        "OVERLAYS_JSON": json.dumps(
            [
                {
                    "label": "m1",
                    "overlay": {"controls": {"mesh_delta_coeff": 1.0}},
                }
            ]
        ),
    }
    assert mod.plan(base_env, REPO_ROOT)["allow_max_model_number"] == "false"
    assert (
        mod.plan({**base_env, "ALLOW_MAX_MODEL_NUMBER": "true"}, REPO_ROOT)[
            "allow_max_model_number"
        ]
        == "true"
    )

    doc = _load_yaml(WORKFLOW_PATH)
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    assert (
        triggers["workflow_dispatch"]["inputs"]["allow_max_model_number"][
            "default"
        ]
        is False
    )
    assert (
        doc["jobs"]["plan"]["outputs"]["allow_max_model_number"]
        == "${{ steps.plan.outputs.allow_max_model_number }}"
    )
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "ladder_overlay.py check-result" in wf_text
    assert "--allow-max-model-number" in wf_text


def test_plan_and_workflow_plumb_keep_artifacts() -> None:
    """``plan`` and the point job pass ``--keep-artifacts`` only on request."""
    mod = _load_module()
    base_env = {
        "CASE": "star/1.3M_ms_high_Z",
        "OVERLAYS_JSON": json.dumps(
            [
                {
                    "label": "m1",
                    "overlay": {"controls": {"mesh_delta_coeff": 1.0}},
                }
            ]
        ),
    }
    assert mod.plan(base_env, REPO_ROOT)["keep_artifacts"] == "false"
    assert (
        mod.plan({**base_env, "KEEP_ARTIFACTS": "true"}, REPO_ROOT)[
            "keep_artifacts"
        ]
        == "true"
    )

    doc = _load_yaml(WORKFLOW_PATH)
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    assert (
        triggers["workflow_dispatch"]["inputs"]["keep_artifacts"]["default"]
        is False
    )
    assert (
        doc["jobs"]["plan"]["outputs"]["keep_artifacts"]
        == "${{ steps.plan.outputs.keep_artifacts }}"
    )
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "TRACE_ARGS+=(--keep-artifacts)" in wf_text


def _make_binary_mesa_fixture(
    tmp_path: pathlib.Path,
    *,
    case: str = "evolve_both_stars",
    evolve_both: bool = True,
    inlist1_name: str = "inlist1",
    inlist2_name: str = "inlist2",
) -> pathlib.Path:
    mesa_dir = tmp_path / "mesa"
    star_ts = mesa_dir / "star" / "test_suite"
    star_ts.mkdir(parents=True)
    (star_ts / "test_suite_helpers").write_text("# helpers\n", encoding="utf-8")

    case_dir = mesa_dir / "binary" / "test_suite" / case
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "#!/usr/bin/env bash\ndo_one\n", encoding="utf-8"
    )
    (case_dir / "inlist").write_text(
        "&binary_job\n"
        "   read_extra_binary_job_inlist(1) = .true.\n"
        "   extra_binary_job_inlist_name(1) = 'inlist_project'\n"
        "/\n"
        "&binary_controls\n"
        "   read_extra_binary_controls_inlist(1) = .true.\n"
        "   extra_binary_controls_inlist_name(1) = 'inlist_project'\n"
        "/\n",
        encoding="utf-8",
    )
    both_lit = ".true." if evolve_both else ".false."
    (case_dir / "inlist_project").write_text(
        "&binary_job\n"
        f"   inlist_names(1) = '{inlist1_name}'\n"
        f"   inlist_names(2) = '{inlist2_name}'\n"
        f"   evolve_both_stars = {both_lit}\n"
        "/ ! end binary_job\n"
        "&binary_controls\n"
        "   m1 = 1.0d0\n"
        "   m2 = 0.8d0\n"
        "/ ! end binary_controls\n",
        encoding="utf-8",
    )
    star_text = (
        "&star_job\n"
        "   show_log_description_at_start = .false.\n"
        "/\n"
        "&eos\n/\n"
        "&kap\n"
        "   Zbase = 0.02\n"
        "/\n"
        "&controls\n"
        "   history_interval = 10\n"
        "   varcontrol_target = 1d-3\n"
        "/\n"
    )
    for fname in (inlist1_name, inlist2_name):
        if "/" in fname or ".." in fname:
            continue
        (case_dir / fname).write_text(star_text, encoding="utf-8")
    return mesa_dir


def test_plan_binary_injects_both_history_intervals_and_rejects_bad() -> None:
    """Binary ``plan`` injects binary + star history_interval and validates."""
    mod = _load_module()
    outputs = mod.plan(
        {
            "CASE": "binary/evolve_both_stars",
            "BASE_OVERLAY_JSON": json.dumps(
                {
                    "binary_controls": {"m1": 1.0},
                    "controls": {"mesh_delta_coeff": 0.5},
                }
            ),
            "OVERLAYS_JSON": json.dumps(
                [
                    {
                        "label": "T_plus",
                        "overlay": {
                            "binary_controls": {"time_delta_coeff": 0.5},
                            "controls": {"time_delta_coeff": 0.5},
                        },
                    }
                ]
            ),
        },
        REPO_ROOT,
    )
    assert outputs["suite"] == "binary"
    matrix = json.loads(outputs["matrix"])["include"]
    ov = json.loads(matrix[0]["overlay_json"])
    assert ov["binary_controls"] == {
        "history_interval": 1,
        "m1": 1.0,
        "time_delta_coeff": 0.5,
    }
    assert ov["controls"] == {
        "history_interval": 1,
        "mesh_delta_coeff": 0.5,
        "time_delta_coeff": 0.5,
    }

    # Conflict on non-1 binary_controls.history_interval fails closed.
    with pytest.raises(
        mod.InputError, match=r"binary_controls\.history_interval"
    ):
        mod.plan(
            {
                "CASE": "binary/evolve_both_stars",
                "BASE_OVERLAY_JSON": json.dumps(
                    {"binary_controls": {"history_interval": 5}}
                ),
                "OVERLAYS_JSON": json.dumps(
                    [
                        {
                            "label": "b",
                            "overlay": {"controls": {"time_delta_coeff": 1.0}},
                        }
                    ]
                ),
            },
            REPO_ROOT,
        )

    # binary_controls / binary_job must remain rejected on star suite.
    for sec in ("binary_controls", "binary_job"):
        with pytest.raises(
            mod.InputError, match="not allowed for suite 'star'"
        ):
            mod.plan(
                {
                    "CASE": "star/1.3M_ms_high_Z",
                    "OVERLAYS_JSON": json.dumps(
                        [{"label": "bad", "overlay": {sec: {"foo": 1}}}]
                    ),
                },
                REPO_ROOT,
            )


def test_prepare_binary_patches_project_and_both_star_inlists(
    tmp_path: pathlib.Path,
) -> None:
    """Binary ``prepare`` patches project + star inlists and records files."""
    mod = _load_module()
    mesa_dir = _make_binary_mesa_fixture(tmp_path, evolve_both=True)
    case_dir = mesa_dir / "binary" / "test_suite" / "evolve_both_stars"
    orig_proj = (case_dir / "inlist_project").read_bytes()
    orig_s1 = (case_dir / "inlist1").read_bytes()
    orig_s2 = (case_dir / "inlist2").read_bytes()

    # Replace inlist1 and inlist2 with symlinks to verify symlink-safe unlink.
    ext1 = tmp_path / "ext_inlist1"
    ext2 = tmp_path / "ext_inlist2"
    ext1.write_bytes(orig_s1)
    ext2.write_bytes(orig_s2)
    (case_dir / "inlist1").unlink()
    (case_dir / "inlist2").unlink()
    (case_dir / "inlist1").symlink_to(ext1)
    (case_dir / "inlist2").symlink_to(ext2)

    overlay_root = tmp_path / "overlay_root"
    out_dir = tmp_path / "out"
    rec = mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=overlay_root,
        out_dir=out_dir,
        suite="binary",
        case="evolve_both_stars",
        label="F",
        mode="point",
        overlay_json=json.dumps(
            {
                "binary_controls": {
                    "history_interval": 1,
                    "time_delta_coeff": 0.5,
                },
                "controls": {
                    "history_interval": 1,
                    "mesh_delta_coeff": 0.5,
                    "time_delta_coeff": 0.5,
                },
            }
        ),
        photo_model=None,
        history_interval_one=True,
        target_inlist_name="",
        step_summary_path=None,
    )

    # Originals and symlink targets are untouched.
    assert (case_dir / "inlist_project").read_bytes() == orig_proj
    assert ext1.read_bytes() == orig_s1
    assert ext2.read_bytes() == orig_s2

    dst_case = overlay_root / "binary" / "test_suite" / "evolve_both_stars"
    proj_text = (dst_case / "inlist_project").read_text(encoding="utf-8")
    assert "history_interval = 1" in proj_text
    assert "time_delta_coeff = 0.5d0" in proj_text

    for name in ("inlist1", "inlist2"):
        p = dst_case / name
        assert p.is_file() and not p.is_symlink()
        txt = p.read_text(encoding="utf-8")
        assert "history_interval = 1" in txt
        assert "mesh_delta_coeff = 0.5d0" in txt
        assert "time_delta_coeff = 0.5d0" in txt

    patched_files = rec["patched_files"]
    assert isinstance(patched_files, list)
    assert [f["path"] for f in patched_files] == [
        "inlist_project",
        "inlist1",
        "inlist2",
    ]
    assert rec["target_inlist"] == "inlist_project"
    assert (
        rec["original_inlist_sha256"] == hashlib.sha256(orig_proj).hexdigest()
    )
    assert (
        rec["patched_inlist_sha256"]
        == hashlib.sha256(
            (dst_case / "inlist_project").read_bytes()
        ).hexdigest()
    )
    assert "a/inlist_project" in str(rec["unified_diff"])
    assert "a/inlist1" in str(rec["unified_diff"])
    assert "a/inlist2" in str(rec["unified_diff"])


def test_prepare_binary_single_star_and_rejects_traversal(
    tmp_path: pathlib.Path,
) -> None:
    """1-star binary patches only inlist1; traversal in inlist_names fails."""
    mod = _load_module()
    mesa_single = _make_binary_mesa_fixture(
        tmp_path / "single", evolve_both=False
    )
    rec = mod.prepare(
        mesa_dir=mesa_single,
        overlay_root=tmp_path / "single_root",
        out_dir=tmp_path / "single_out",
        suite="binary",
        case="evolve_both_stars",
        label="Base",
        mode="point",
        overlay_json=json.dumps(
            {
                "binary_controls": {"history_interval": 1},
                "controls": {"history_interval": 1},
            }
        ),
        photo_model=None,
        history_interval_one=True,
        target_inlist_name="",
        step_summary_path=None,
    )
    assert [f["path"] for f in rec["patched_files"]] == [
        "inlist_project",
        "inlist1",
    ]

    mesa_evil = _make_binary_mesa_fixture(
        tmp_path / "evil", evolve_both=True, inlist2_name="../outside"
    )
    with pytest.raises(mod.InputError, match="plain filename"):
        mod.prepare(
            mesa_dir=mesa_evil,
            overlay_root=tmp_path / "evil_root",
            out_dir=tmp_path / "evil_out",
            suite="binary",
            case="evolve_both_stars",
            label="bad",
            mode="point",
            overlay_json=json.dumps({"controls": {"history_interval": 1}}),
            photo_model=None,
            history_interval_one=True,
            target_inlist_name="",
            step_summary_path=None,
        )


def test_plan_validates_extra_columns_and_rejects_traversal() -> None:
    """``plan`` validates extra column lists and fails closed on injection."""
    mod = _load_module()
    base_env = {
        "CASE": "star/make_metals",
        "OVERLAYS_JSON": json.dumps(
            [
                {
                    "label": "base",
                    "overlay": {"controls": {"mesh_delta_coeff": 1.0}},
                }
            ]
        ),
    }
    empty = mod.plan(base_env, REPO_ROOT)
    assert empty["extra_history_columns_json"] == "[]"
    assert empty["extra_profile_columns_json"] == "[]"

    valid = mod.plan(
        {
            **base_env,
            "EXTRA_HISTORY_COLUMNS": (
                "center   n14,\n surf_avg_omega_div_omega_crit"
            ),
            "EXTRA_PROFILE_COLUMNS": "log_opacity, add_abundances\nj_rot",
        },
        REPO_ROOT,
    )
    assert json.loads(valid["extra_history_columns_json"]) == [
        "center n14",
        "surf_avg_omega_div_omega_crit",
    ]
    assert json.loads(valid["extra_profile_columns_json"]) == [
        "log_opacity",
        "add_abundances",
        "j_rot",
    ]

    bad_columns = [
        "include '../../etc/passwd'",
        "include history_columns.list",
        "../secret_col",
        "dir/col",
        "col\\bad",
        "center n14 ! comment",
        "col;rm",
        "center n14, CENTER n14",
        "too many tokens here",
        ",".join(f"col_{i}" for i in range(mod.MAX_EXTRA_COLUMNS + 1)),
    ]
    for bad in bad_columns:
        with pytest.raises(mod.InputError):
            mod.plan({**base_env, "EXTRA_HISTORY_COLUMNS": bad}, REPO_ROOT)
        with pytest.raises(mod.InputError):
            mod.plan({**base_env, "EXTRA_PROFILE_COLUMNS": bad}, REPO_ROOT)


def test_prepare_appends_extra_columns_and_seeds_missing_defaults(
    tmp_path: pathlib.Path,
) -> None:
    """``prepare`` appends to existing lists and seeds missing ones safely."""
    mod = _load_module()
    mesa_dir = _make_mesa_fixture(tmp_path)
    case_dir = mesa_dir / "star" / "test_suite" / "1.3M_ms_high_Z"

    # Existing symlinked history_columns.list must never mutate its target.
    ext_hist = tmp_path / "shared_history_columns.list"
    orig_hist = b"model_number\nstar_age\n"
    ext_hist.write_bytes(orig_hist)
    (case_dir / "history_columns.list").symlink_to(ext_hist)

    # No profile_columns.list in case dir -> seeds from star/defaults/.
    defaults_dir = mesa_dir / "star" / "defaults"
    defaults_dir.mkdir(parents=True)
    (defaults_dir / "profile_columns.list").write_text(
        "zone\nmass\nlogR\n", encoding="utf-8"
    )

    overlay_root = tmp_path / "overlay_root"
    out_dir = tmp_path / "out"
    summary_path = tmp_path / "summary.md"
    rec = mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=overlay_root,
        out_dir=out_dir,
        suite="star",
        case="1.3M_ms_high_Z",
        label="cols",
        mode="point",
        overlay_json='{"controls":{"mesh_delta_coeff":1.0}}',
        photo_model=None,
        history_interval_one=False,
        target_inlist_name="",
        step_summary_path=summary_path,
        extra_history_columns=["center n14", "log_rel_run_E_err"],
        extra_profile_columns=["log_opacity", "add_abundances"],
    )

    # Source symlink target untouched and case dir still lacks profile list.
    assert ext_hist.read_bytes() == orig_hist
    assert not (case_dir / "profile_columns.list").exists()

    dst_case = overlay_root / "star" / "test_suite" / "1.3M_ms_high_Z"
    dst_hist = dst_case / "history_columns.list"
    assert dst_hist.is_file() and not dst_hist.is_symlink()
    hist_txt = dst_hist.read_text(encoding="utf-8")
    assert "model_number\nstar_age\n" in hist_txt
    assert "center n14\nlog_rel_run_E_err\n" in hist_txt

    dst_prof = dst_case / "profile_columns.list"
    assert dst_prof.is_file()
    prof_txt = dst_prof.read_text(encoding="utf-8")
    assert "zone\nmass\nlogR\n" in prof_txt
    assert "log_opacity\nadd_abundances\n" in prof_txt

    col_files = rec["extra_column_files"]
    assert isinstance(col_files, list)
    assert [c["path"] for c in col_files] == [
        "history_columns.list",
        "profile_columns.list",
    ]
    assert col_files[0]["seeded_from"] == "case"
    assert col_files[1]["seeded_from"] == "mesa_defaults"
    assert "Appended Column Lists" in summary_path.read_text(encoding="utf-8")

    # Fallback to embedded 12-column default when star/defaults/ is absent.
    (defaults_dir / "profile_columns.list").unlink()
    rec2 = mod.prepare(
        mesa_dir=mesa_dir,
        overlay_root=tmp_path / "overlay_root2",
        out_dir=tmp_path / "out2",
        suite="star",
        case="1.3M_ms_high_Z",
        label="cols_emb",
        mode="point",
        overlay_json='{"controls":{"mesh_delta_coeff":1.0}}',
        photo_model=None,
        history_interval_one=False,
        target_inlist_name="",
        step_summary_path=None,
        extra_profile_columns=["j_rot", "dm"],
    )
    emb_prof = (
        tmp_path
        / "overlay_root2"
        / "star"
        / "test_suite"
        / "1.3M_ms_high_Z"
        / "profile_columns.list"
    ).read_text(encoding="utf-8")
    assert "zone\nmass\nlogR\n" in emb_prof
    assert "j_rot\ndm\n" in emb_prof
    assert rec2["extra_column_files"][0]["seeded_from"] == "embedded_defaults"


def test_collect_case_outputs_and_workflow_wiring(
    tmp_path: pathlib.Path,
) -> None:
    """``collect_case_outputs`` stages LINA/case files inside ``out_dir``."""
    mod = _load_module()
    overlay_root = tmp_path / "overlay"
    case_dir = overlay_root / "star" / "test_suite" / "rsp_BEP"
    case_dir.mkdir(parents=True)
    out_dir = tmp_path / "ladder-point"
    out_dir.mkdir()
    (out_dir / "overlay_record.json").write_text(
        json.dumps(
            {
                "overlay": {
                    "controls": {"x_character_ctrl(10)": "custom_modes.out"}
                }
            }
        ),
        encoding="utf-8",
    )
    (case_dir / "custom_modes.out").write_text("0.5D+00\n", encoding="utf-8")
    (case_dir / "LINA_data.dat").write_text("0.6D+00\n", encoding="utf-8")
    (case_dir / "target_vals.dat").write_text("6000.0\n1.0\n", encoding="utf-8")
    (case_dir / "eigfunc.1.dat").write_text("x\n", encoding="utf-8")
    (case_dir / "inlist_rsp_BEP").write_text("&controls\n/\n", encoding="utf-8")

    collected = mod.collect_case_outputs(
        overlay_root=overlay_root,
        suite="star",
        case="rsp_BEP",
        out_dir=out_dir,
    )
    assert collected == [
        "LINA_data.dat",
        "custom_modes.out",
        "eigfunc.1.dat",
        "target_vals.dat",
    ]
    for name in collected:
        assert (out_dir / "case_outputs" / name).is_file()
    assert not (out_dir / "case_outputs" / "inlist_rsp_BEP").exists()
    manifest = json.loads(
        (out_dir / "case_outputs" / "manifest.json").read_text(encoding="utf-8")
    )
    assert [f["name"] for f in manifest["files"]] == collected

    doc = _load_yaml(WORKFLOW_PATH)
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["extra_history_columns"]["default"] == ""
    assert inputs["extra_profile_columns"]["default"] == ""
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "collect-case-outputs" in wf_text
    assert "--extra-history-columns-env" in wf_text
    assert "--extra-profile-columns-env" in wf_text
