# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and workflow-wiring tests for ``scripts/ci/capture_batch.py``."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import types
from typing import Any

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "capture_batch.py"
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "capture-batch.yml"


def _load_module() -> types.ModuleType:
    name = "capture_batch_under_test"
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


def _write_recipe(tmp_path: pathlib.Path) -> pathlib.Path:
    recipe = tmp_path / "capture_targets.toml"
    recipe.write_text(
        'schema = "spyres-capture-targets/1"\n'
        "\n"
        "[[targets]]\n"
        'name = "alpha"\n'
        'suite = "star"\n'
        'case = "alpha_case"\n'
        "part = 1\n"
        "[[targets.windows]]\n"
        'label = "start"\n'
        'models = "1-2"\n'
        "[[targets.windows]]\n"
        'label = "mid"\n'
        'models = "10-12"\n'
        "\n"
        "[[targets]]\n"
        'name = "beta"\n'
        'suite = "star"\n'
        'case = "beta_case"\n'
        "part = 2\n"
        "[[targets.windows]]\n"
        'label = "start"\n'
        'models = "5-6"\n',
        encoding="utf-8",
    )
    return recipe


def _sha_and_size(path: pathlib.Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _write_snapshot(
    snap_dir: pathlib.Path,
    *,
    include_raw: bool = True,
    engine_commit: str = "1111111111111111111111111111111111111111",
    capture_commit: str | None = "2222222222222222222222222222222222222222",
) -> pathlib.Path:
    snap_dir.mkdir(parents=True)
    stepdump = snap_dir / "stepdump.txt"
    stepdump.write_text("STEPDUMP\n", encoding="utf-8")
    elog = snap_dir / "engine.log"
    elog.write_text("ok\n", encoding="utf-8")
    if include_raw:
        (snap_dir / "stepdump.raw.txt").write_text(
            "RAW_BIG_DUMP\n", encoding="utf-8"
        )
    s_sha, s_sz = _sha_and_size(stepdump)
    e_sha, e_sz = _sha_and_size(elog)
    cap_line = (
        f'capture_commit = "{capture_commit}"\n'
        if capture_commit is not None
        else ""
    )
    (snap_dir / "manifest.toml").write_text(
        'schema = "spyres-capture/1"\n'
        "[engine]\n"
        'name = "mesa-26.4.1"\n'
        f'commit = "{engine_commit}"\n'
        f"{cap_line}"
        "[case]\n"
        'suite = "star"\n'
        'case = "alpha_case"\n'
        "part = 1\n"
        "[request]\n"
        'window = "start"\n'
        "first_model = 1\n"
        "last_model = 2\n"
        "missing_models = []\n"
        "incomplete_models = []\n"
        "missing_artifacts = []\n"
        "[[files]]\n"
        'path = "stepdump.txt"\n'
        f'sha256 = "{s_sha}"\n'
        f"bytes = {s_sz}\n"
        "[[files]]\n"
        'path = "engine.log"\n'
        f'sha256 = "{e_sha}"\n'
        f"bytes = {e_sz}\n"
        "[[snapshots]]\n"
        "model = 1\n"
        "nz = 400\n"
        "[[snapshots]]\n"
        "model = 2\n"
        "nz = 402\n",
        encoding="utf-8",
    )
    return snap_dir


def test_parse_target_specs_and_plan_matrix(tmp_path: pathlib.Path) -> None:
    """``plan`` parses ``target`` and ``target:window`` specs into matrix."""
    mod = _load_module()
    recipe = _write_recipe(tmp_path)

    outputs = mod.plan(
        {
            "CAPTURE_REF": "lab/v030",
            "RECIPE": "benchmarks/v030/capture_targets.toml",
            "TARGETS": "alpha alpha:mid beta",
            "DEFAULT_WINDOW": "start",
            "TIMEOUT_SEC": "1800",
            "MAX_RSS_GB": "6.0",
            "KEEP_RAW_DUMP": "false",
        },
        recipe,
    )
    assert outputs["target_count"] == "3"
    assert outputs["keep_raw_dump"] == "false"
    matrix = json.loads(outputs["matrix"])["include"]
    assert [(r["target"], r["window"], r["snapshot_rel"]) for r in matrix] == [
        ("alpha", "start", "star/alpha_case/p1_start"),
        ("alpha", "mid", "star/alpha_case/p1_mid"),
        ("beta", "start", "star/beta_case/p2_start"),
    ]
    assert matrix[0]["artifact_name"] == "capture-alpha-start"


def test_plan_rejects_cap_exceeded_missing_and_bad_specs(
    tmp_path: pathlib.Path,
) -> None:
    """``plan`` enforces 1..16 cap, recipe existence, and safe inputs."""
    mod = _load_module()
    recipe = _write_recipe(tmp_path)

    # 17 targets exceeds MAX_TARGETS (16).
    with pytest.raises(mod.InputError, match="at most 16"):
        mod.plan(
            {"TARGETS": " ".join(f"alpha:w{i}" for i in range(17))},
            recipe,
        )

    bad_envs = [
        {"TARGETS": ""},
        {"TARGETS": "missing"},
        {"TARGETS": "alpha:missing"},
        {"TARGETS": "alpha alpha"},
        {"TARGETS": "alpha:start:extra"},
        {"TARGETS": "alpha", "CAPTURE_REF": "../evil"},
        {"TARGETS": "alpha", "RECIPE": "/etc/passwd.toml"},
        {"TARGETS": "alpha", "TIMEOUT_SEC": "0"},
        {"TARGETS": "alpha", "MAX_RSS_GB": "20.0"},
    ]
    for env in bad_envs:
        with pytest.raises(mod.InputError):
            mod.plan(env, recipe)


def test_verify_snapshot_prunes_raw_and_preserves_manifest(
    tmp_path: pathlib.Path,
) -> None:
    """Deleting ``stepdump.raw.txt`` keeps ``manifest.toml`` verification ok."""
    mod = _load_module()
    snap = _write_snapshot(tmp_path / "snap_prune", include_raw=True)
    summary_md = tmp_path / "summary.md"
    result_json = tmp_path / "result.json"

    rc, res = mod.verify_snapshot(
        snapshot_dir=snap,
        keep_raw_dump=False,
        wall_s=12.34,
        target="alpha",
        window="start",
        expected_engine_commit="1111111111111111111111111111111111111111",
        expected_capture_commit="2222222222222222222222222222222222222222",
        step_summary_path=summary_md,
        result_json_path=result_json,
    )
    assert rc == 0
    assert res["status"] == "ok"
    assert res["engine_commit"] == "1111111111111111111111111111111111111111"
    assert res["capture_commit"] == "2222222222222222222222222222222222222222"
    assert res["raw_dump_pruned"] is True
    assert not (snap / "stepdump.raw.txt").exists()
    assert (snap / "stepdump.txt").is_file()
    assert res["verify_problems"] == []
    assert res["first_model"] == 1
    assert res["nz"] == [400, 402]
    summary_text = summary_md.read_text(encoding="utf-8")
    assert "alpha:start" in summary_text
    assert "1111111111111111111111111111111111111111" in summary_text
    assert "2222222222222222222222222222222222222222" in summary_text

    # Summary aggregation reads result.json cleanly.
    agg_md = tmp_path / "agg.md"
    text = mod.summarize(tmp_path, agg_md)
    assert "1/1 ok" in text
    assert "alpha:start" in text
    assert "111111111111" in text
    assert "222222222222" in text

    # Keep raw dump when requested.
    snap_keep = _write_snapshot(tmp_path / "snap_keep", include_raw=True)
    rc2, res2 = mod.verify_snapshot(
        snapshot_dir=snap_keep,
        keep_raw_dump=True,
        wall_s=1.0,
        target="alpha",
        window="start",
    )
    assert rc2 == 0
    assert res2["raw_dump_pruned"] is False
    assert (snap_keep / "stepdump.raw.txt").is_file()

    # Corrupt file fails verification and does not prune raw dump.
    snap_bad = _write_snapshot(tmp_path / "snap_bad", include_raw=True)
    (snap_bad / "stepdump.txt").write_text("CORRUPTED\n", encoding="utf-8")
    rc3, res3 = mod.verify_snapshot(
        snapshot_dir=snap_bad,
        keep_raw_dump=False,
        wall_s=1.0,
        target="alpha",
        window="start",
    )
    assert rc3 == 1
    assert res3["status"] == "failed"
    assert res3["raw_dump_pruned"] is False
    assert (snap_bad / "stepdump.raw.txt").is_file()
    assert res3["verify_problems"]


def test_capture_batch_workflow_schema_and_safety() -> None:
    """Workflow YAML matches required inputs, jobs, fan-out cap, and safety."""
    doc: Any = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(doc, dict)
    triggers = doc.get("on", doc.get(True))
    assert isinstance(triggers, dict)
    assert list(triggers.keys()) == ["workflow_dispatch"]
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert set(inputs) == {
        "capture_ref",
        "recipe",
        "targets",
        "default_window",
        "timeout_sec",
        "max_rss_gb",
        "keep_raw_dump",
    }
    assert inputs["capture_ref"]["default"] == "lab/v030"
    assert inputs["recipe"]["default"] == "benchmarks/v030/capture_targets.toml"
    assert inputs["default_window"]["default"] == "start"
    assert inputs["timeout_sec"]["default"] == "1800"
    assert inputs["max_rss_gb"]["default"] == "6.0"
    assert inputs["keep_raw_dump"]["default"] is False
    assert doc["permissions"] == {"contents": "read"}
    assert "concurrency" in doc

    jobs = doc["jobs"]
    assert set(jobs) == {"plan", "build-wheel", "capture", "summary"}
    assert jobs["capture"]["strategy"]["fail-fast"] is False
    assert jobs["capture"]["strategy"]["max-parallel"] == 8
    assert jobs["summary"]["if"] == "always()"
    assert "capture_commit" in jobs["plan"]["outputs"]
    assert "wheel_commit" in jobs["build-wheel"]["outputs"]
    cap_steps = jobs["capture"]["steps"]
    cap_checkout = next(
        s
        for s in cap_steps
        if s.get("name") == "Checkout capture_ref (shallow)"
    )
    expected_ref = "${{ needs.plan.outputs.capture_commit }}"
    assert cap_checkout["with"]["ref"] == expected_ref
    run_step = next(
        s
        for s in cap_steps
        if s.get("name") == "Run capture and verify snapshot"
    )
    assert "--engine-commit" in run_step["run"]
    assert "--capture-commit" in run_step["run"]
    assert "--expected-engine-commit" in run_step["run"]
    assert "--expected-capture-commit" in run_step["run"]
    install_step = next(
        s for s in cap_steps if s.get("name") == "Install SPYRES from the wheel"
    )
    assert "capture-src/src/spyres/lab" in install_step["run"]
    assert "src/spyres/testing/harness" in install_step["run"]
    assert "PYTHONPATH=" not in install_step["run"]
    assert "--stage-inlist" in install_step["run"]
    assert "--list-bundles" in install_step["run"]

    for job_name, job in jobs.items():
        for step in job["steps"]:
            run = step.get("run")
            if isinstance(run, str):
                assert "${{ inputs." not in run, (
                    f"{job_name} interpolates inputs directly in shell"
                )


def test_verify_snapshot_enforces_engine_and_capture_commits(
    tmp_path: pathlib.Path,
) -> None:
    """``verify-snapshot`` refuses empty or mismatched commit provenance."""
    mod = _load_module()

    snap_empty = _write_snapshot(
        tmp_path / "snap_empty", include_raw=True, engine_commit="   "
    )
    rc_empty, res_empty = mod.verify_snapshot(
        snapshot_dir=snap_empty,
        keep_raw_dump=False,
        wall_s=1.0,
        target="alpha",
        window="start",
    )
    assert rc_empty == 1
    assert res_empty["status"] == "failed"
    assert res_empty["raw_dump_pruned"] is False
    assert (snap_empty / "stepdump.raw.txt").is_file()
    assert any("engine.commit" in str(p) for p in res_empty["verify_problems"])

    snap_eng = _write_snapshot(
        tmp_path / "snap_eng_mismatch",
        include_raw=True,
        engine_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        capture_commit="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )
    rc_eng, res_eng = mod.verify_snapshot(
        snapshot_dir=snap_eng,
        keep_raw_dump=False,
        wall_s=1.0,
        target="alpha",
        window="start",
        expected_engine_commit="cccccccccccccccccccccccccccccccccccccccc",
        expected_capture_commit="bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    )
    assert rc_eng == 1
    assert res_eng["raw_dump_pruned"] is False
    assert any("engine.commit" in str(p) for p in res_eng["verify_problems"])

    rc_cap, res_cap = mod.verify_snapshot(
        snapshot_dir=snap_eng,
        keep_raw_dump=False,
        wall_s=1.0,
        target="alpha",
        window="start",
        expected_engine_commit="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        expected_capture_commit="dddddddddddddddddddddddddddddddddddddddd",
    )
    assert rc_cap == 1
    assert res_cap["raw_dump_pruned"] is False
    assert any(
        "engine.capture_commit" in str(p) for p in res_cap["verify_problems"]
    )
