# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``spyres harness run --via-config`` (#1843).

Runs without requiring a compiled ``spyres._rust`` extension (``SO=0``) by
testing ``config_stage`` directly and injecting a lightweight fake ``_rust``
module when exercising ``_stage_logs_runner`` and ``harness_runner``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import pathlib
import sys
import tomllib
import types
from typing import Any

import pytest
import yaml

from spyres.testing.harness import (
    config_stage,
    harness_shards,
    run_record_gate,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_sample_record(
    config_path: pathlib.Path,
    digest: str,
) -> dict[str, Any]:
    provenance: dict[str, Any] = {
        "controls.max_model_number": {
            "effective_value": 1,
            "history": [
                {
                    "file": str(config_path),
                    "kind": "InlistAssignment",
                    "line": 1,
                    "namelist": "controls",
                    "raw_token": "1",
                    "seq": 1,
                    "stage_id": "stage_1",
                    "subscript": None,
                    "value": 1,
                }
            ],
        }
    }
    canonical = json.dumps(provenance, indent=2, sort_keys=True).encode("utf-8")
    return {
        "config_digest_sha256": hashlib.sha256(canonical).hexdigest(),
        "errors": [],
        "inputs": [
            {
                "includes": [],
                "kind": "spyres_config_v1",
                "path": str(config_path),
                "sha256": digest,
                "stage": "stage_1",
            }
        ],
        "internal_write_notes": [],
        "mesa_release": "26.4.1",
        "policy": {
            "acknowledged_ids": [],
            "config_path": None,
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
        },
        "provenance": provenance,
        "runtime_overrides": [],
        "schema": "spyres-run-record/1",
        "spyres_version": "0.2.0",
        "stale_acknowledgements": [],
        "strict_numerics": True,
        "triggered_warnings": [],
        "warnings_acknowledged": [],
        "warnings_emitted": [],
    }


def _load_stage_logs_with_fake_rust(
    fake_rust: types.SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> types.ModuleType:
    """Import ``_stage_logs_runner`` and ``harness_runner`` with fake Rust."""
    monkeypatch.setitem(sys.modules, "spyres._rust", fake_rust)
    import spyres

    monkeypatch.setattr(spyres, "_rust", fake_rust, raising=False)
    mod_name = "_test_stage_logs_via_config"
    path = (
        REPO_ROOT
        / "src"
        / "spyres"
        / "testing"
        / "harness"
        / "_stage_logs_runner.py"
    )
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_convert_result(
    case_dir: pathlib.Path,
    *,
    extras_status: str = "unported_fortran_stub",
    suite: str = "star",
) -> types.SimpleNamespace:
    if extras_status == "unported_fortran_stub":
        extras_block = (
            "[extras]\n"
            'language = "rust"\n'
            'status = "unported_fortran_stub"\n'
            'fortran_source = "src/run_star_extras.f90"\n'
            'fortran_sha256 = "' + "a" * 64 + '"\n'
            'detected_hooks = ["other_wind"]\n'
            'stub_path = "extras/extras_skeleton.rs"\n\n'
        )
    else:
        extras_block = '[extras]\nlanguage = "none"\n\n'
    cfg_toml = (
        'schema = "spyres-config/1"\n'
        'mesa_release = "26.4.1"\n\n'
        "[run]\n"
        f'suite = "{suite}"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n\n' + extras_block + "[controls]\n"
        "max_model_number = 1\n"
    )
    sha = hashlib.sha256(cfg_toml.encode("utf-8")).hexdigest()
    prov_toml = (
        'schema = "spyres-provenance/1"\n'
        'config_file = "spyres.toml"\n'
        f'config_sha256 = "{sha}"\n'
    )
    return types.SimpleNamespace(
        case_dir=str(case_dir),
        suite=suite,
        config_toml=cfg_toml,
        config_sha256=sha,
        provenance_toml=prov_toml,
    )


def test_activate_python_extras_toml_rewrites_stub_preserving_meta() -> None:
    src = (
        'schema = "spyres-config/1"\n\n'
        "[extras]\n"
        'language = "rust"\n'
        'status = "unported_fortran_stub"\n'
        'fortran_source = "src/run_star_extras.f90"\n'
        'fortran_sha256 = "' + "b" * 64 + '"\n'
        'detected_hooks = ["other_wind"]\n'
        'stub_path = "extras/extras_skeleton.rs"\n\n'
        "[controls]\n"
        'other_flag = "unported_fortran_stub"\n'
    )
    updated, changed = config_stage.activate_python_extras_toml(
        src, "tests.case_extras:resolve_case_extras"
    )
    assert changed is True
    parsed = tomllib.loads(updated)
    assert parsed["extras"]["language"] == "python"
    assert parsed["extras"]["status"] == "active"
    assert (
        parsed["extras"]["handler"] == "tests.case_extras:resolve_case_extras"
    )
    assert parsed["extras"]["fortran_source"] == "src/run_star_extras.f90"
    assert parsed["extras"]["detected_hooks"] == ["other_wind"]
    # Non-extras tables remain untouched.
    assert parsed["controls"]["other_flag"] == "unported_fortran_stub"


def test_stage_case_config_binds_active_handler_and_keeps_unported_stub(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.migrate import convert

    case_dir = tmp_path / "mesa_case"
    case_dir.mkdir()
    marker = case_dir / "inlist"
    marker.write_text("&controls\n max_model_number = 1\n/\n", encoding="utf-8")
    before_bytes = marker.read_bytes()

    captured_calls: list[dict[str, Any]] = []

    def fake_convert(cdir: pathlib.Path, **kwargs: Any) -> Any:
        captured_calls.append({"case_dir": cdir, **kwargs})
        return _stub_convert_result(cdir)

    monkeypatch.setattr(convert, "convert_case", fake_convert)

    unported = config_stage.stage_case_config(
        case_dir,
        tmp_path / "cfg_unported",
        suite="star",
        extras_active=False,
    )
    assert unported.extras_activated is False
    assert unported.extras_status == "unported_fortran_stub"
    assert (
        tomllib.loads(unported.config_path.read_text(encoding="utf-8"))[
            "extras"
        ]["status"]
        == "unported_fortran_stub"
    )
    assert captured_calls[-1]["validate"] is True

    active = config_stage.stage_case_config(
        case_dir,
        tmp_path / "cfg_active",
        suite="star",
        extras_active=True,
        extras_handler="tests.case_extras:resolve_case_extras",
        allow_unsupported_controls=True,
    )
    assert active.extras_activated is True
    assert active.extras_status == "active"
    assert active.inputs_base_dir == case_dir.resolve()
    raw_cfg = active.config_path.read_bytes()
    assert active.config_sha256 == hashlib.sha256(raw_cfg).hexdigest()
    prov = tomllib.loads(active.provenance_path.read_text(encoding="utf-8"))
    assert prov["config_sha256"] == active.config_sha256
    assert captured_calls[-1]["validate"] is False
    # Source case directory was never mutated.
    assert marker.read_bytes() == before_bytes


def test_via_config_routes_all_three_suites_and_stages_binary(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.migrate import convert

    calls: list[tuple[str, dict[str, Any]]] = []

    def make_tracer(name: str) -> Any:
        def _trace(config_path: str, out_target: str, **kwargs: Any) -> Any:
            cfg = pathlib.Path(config_path)
            sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
            rec = _make_sample_record(cfg, sha)
            out_dir = pathlib.Path(out_target)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "run_record.json").write_text(
                json.dumps(rec, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            calls.append(
                (
                    name,
                    {
                        "config_path": config_path,
                        "out_target": out_target,
                        **kwargs,
                    },
                )
            )
            return {
                "passed": True,
                "termination_code": "max_model_number",
                "total_steps": 1,
                "stages": [{"model_number": 1}],
                "run_record_json": json.dumps(rec),
            }

        return _trace

    fake_rust = types.SimpleNamespace(
        star_parse_rn_stages=lambda _cdir, _skip: [
            ("do_one", "inlist", "final.mod")
        ],
        trace_star_config=make_tracer("trace_star_config"),
        trace_binary_config=make_tracer("trace_binary_config"),
        trace_astero_config=make_tracer("trace_astero_config"),
    )
    slr = _load_stage_logs_with_fake_rust(fake_rust, monkeypatch)
    monkeypatch.setattr(
        convert,
        "convert_case",
        lambda cdir, **kw: _stub_convert_result(
            cdir, extras_status="none", suite=str(kw.get("suite", "star"))
        ),
    )

    for suite in ("star", "binary", "astero"):
        case_dir = tmp_path / suite / "test_suite" / f"{suite}_case"
        case_dir.mkdir(parents=True)
        (case_dir / "inlist").write_text(
            "&controls\n max_model_number = 1\n/\n", encoding="utf-8"
        )
        out_dir = tmp_path / "out" / suite
        if suite == "star":
            slr.run_star_case_with_stage_logs(
                case_dir, out_dir, via_config=True
            )
        else:
            slr.run_binary_or_astero_via_config(suite, case_dir, out_dir)
        rr = json.loads((out_dir / "run_record.json").read_text("utf-8"))
        errs, _ = run_record_gate.validate_run_record(rr, label=suite)
        assert errs == []
        assert rr["inputs"][0]["kind"] == "spyres_config_v1"

    assert [c[0] for c in calls] == [
        "trace_star_config",
        "trace_binary_config",
        "trace_astero_config",
    ]
    # Binary runs inside a temporary staged copy rather than source case_dir.
    bin_source = (tmp_path / "binary" / "test_suite" / "binary_case").resolve()
    bin_base = pathlib.Path(calls[1][1]["inputs_base_dir"]).resolve()
    assert bin_base != bin_source


def test_via_config_multistage_star_merges_config_run_records(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.migrate import convert

    case_dir = tmp_path / "star" / "test_suite" / "multi_case"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "do_one inlist_a a.mod\ndo_one inlist_b b.mod\n",
        encoding="utf-8",
    )
    for name in ("inlist_a", "inlist_b"):
        (case_dir / name).write_text(
            "&controls\n max_model_number = 1\n/\n", encoding="utf-8"
        )
    stage_calls: list[str] = []

    def fake_trace_star_config(
        config_path: str,
        out_target: str,
        inputs_base_dir: str | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        cfg = pathlib.Path(config_path)
        sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
        rec = _make_sample_record(cfg, sha)
        out_dir = pathlib.Path(out_target)
        logs_dir = out_dir / "LOGS"
        logs_dir.mkdir(parents=True, exist_ok=True)
        (logs_dir / "history.data").write_text("1\n", encoding="utf-8")
        (out_dir / "run_record.json").write_text(
            json.dumps(rec, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        assert inputs_base_dir is not None
        base = pathlib.Path(inputs_base_dir)
        stage_rn = (base / "rn").read_text(encoding="utf-8")
        out_mod = "a.mod" if "inlist_a" in stage_rn else "b.mod"
        (base / out_mod).write_text("model\n", encoding="utf-8")
        stage_calls.append(out_mod)
        return {
            "passed": True,
            "termination_code": "max_model_number",
            "total_steps": 1,
            "stages": [{"model_number": 1}],
            "run_record_json": json.dumps(rec),
        }

    fake_rust = types.SimpleNamespace(
        star_parse_rn_stages=lambda _cdir, _skip: [
            ("do_one", "inlist_a", "a.mod"),
            ("do_one", "inlist_b", "b.mod"),
        ],
        trace_star_config=fake_trace_star_config,
    )
    slr = _load_stage_logs_with_fake_rust(fake_rust, monkeypatch)
    monkeypatch.setattr(
        convert,
        "convert_case",
        lambda cdir, **kw: _stub_convert_result(
            cdir, extras_status="none", suite=str(kw.get("suite", "star"))
        ),
    )

    out_dir = tmp_path / "out_multi"
    slr.run_star_case_with_stage_logs(case_dir, out_dir, via_config=True)
    assert stage_calls == ["a.mod", "b.mod"]
    merged = json.loads((out_dir / "run_record.json").read_text("utf-8"))
    errs, _ = run_record_gate.validate_run_record(merged, label="multi_case")
    assert errs == []
    assert [inp["stage"] for inp in merged["inputs"]] == ["stage_1", "stage_2"]
    assert all(inp["kind"] == "spyres_config_v1" for inp in merged["inputs"])
    assert (
        out_dir / "stage_logs" / "part_01_inlist_a" / "run_record.json"
    ).is_file()
    assert (
        out_dir / "stage_logs" / "part_02_inlist_b" / "run_record.json"
    ).is_file()


def test_via_config_cli_flag_shard_key_and_worker_bootstrap() -> None:
    assert "via_config" in harness_shards.RUN_SETTING_KEYS
    cli_path = (
        REPO_ROOT
        / "src"
        / "spyres"
        / "testing"
        / "harness"
        / "cli"
        / "harness.py"
    )
    cli_text = cli_path.read_text(encoding="utf-8")
    assert '"--via-config"' in cli_text
    assert '"via_config": bool(getattr(ns, "via_config", False))' in cli_text

    runner_text = (
        REPO_ROOT
        / "src"
        / "spyres"
        / "testing"
        / "harness"
        / "harness_runner.py"
    ).read_text(encoding="utf-8")
    assert "p.add_argument('--via-config', action='store_true')" in runner_text
    assert "p.add_argument('--mesa-dir', default=None)" in runner_text
    assert "run_binary_or_astero_via_config" in runner_text

    trace_cli_text = (
        REPO_ROOT
        / "src"
        / "spyres"
        / "testing"
        / "harness"
        / "cli"
        / "trace.py"
    ).read_text(encoding="utf-8")
    assert 'parser.add_argument("--via-config", action="store_true")' in (
        trace_cli_text
    )
    assert "via_config=bool(ns.via_config)" in trace_cli_text


def test_via_config_workflow_wiring() -> None:
    wf_dir = REPO_ROOT / ".github" / "workflows"
    case_run = yaml.safe_load((wf_dir / "case-run.yml").read_text("utf-8"))
    on_key = True if True in case_run else "on"
    cr_inputs = case_run[on_key]["workflow_dispatch"]["inputs"]
    assert cr_inputs["via_config"]["type"] == "boolean"
    assert cr_inputs["via_config"]["default"] is False
    assert "via_config" in case_run["jobs"]["plan"]["outputs"]
    plan_env = case_run["jobs"]["plan"]["steps"][-1]["env"]
    assert "VIA_CONFIG" in plan_env
    run_step = next(
        s for s in case_run["jobs"]["case"]["steps"] if s.get("id") == "run"
    )
    assert "VIA_CONFIG" in run_step["env"]
    assert "--via-config" in run_step["run"]

    campaign = yaml.safe_load((wf_dir / "campaign.yml").read_text("utf-8"))
    camp_inputs = campaign[on_key]["workflow_dispatch"]["inputs"]
    assert camp_inputs["via_config"]["type"] == "boolean"
    assert camp_inputs["via_config"]["default"] is False
    for job_name in (
        "full-history-harness-shard",
        "full-history-harness-shard-retry",
    ):
        assert "via_config" in campaign["jobs"][job_name]["with"]

    shard = yaml.safe_load((wf_dir / "campaign-shard.yml").read_text("utf-8"))
    shard_inputs = shard[on_key]["workflow_call"]["inputs"]
    assert shard_inputs["via_config"]["type"] == "boolean"
    assert shard_inputs["via_config"]["default"] is False
    exec_step = next(
        s
        for s in shard["jobs"]["shard"]["steps"]
        if "spyres harness run" in s.get("run", "")
    )
    assert "VIA_CONFIG" in exec_step["env"]
    assert "--via-config" in exec_step["run"]
