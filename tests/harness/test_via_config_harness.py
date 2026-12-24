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

    decide_run = campaign["jobs"]["decide"]["steps"][0]["run"]
    assert "inputs.via_config" in decide_run
    assert "inputs.rust_extras" in decide_run
    assert "via_config and rust_extras are mutually exclusive" in decide_run

    merge_run = next(
        s["run"]
        for s in campaign["jobs"]["full-history-harness"]["steps"]
        if "known_gaps_gate" in s.get("run", "")
    )
    assert "--require-photo-restart --min-photo-restarts 67" in merge_run


def test_via_config_photo_restart_routes_through_config_runner(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``via_config=True`` forwards through worker and ``run_*_config``."""
    cfg_calls: list[dict[str, object]] = []
    direct_calls: list[str] = []

    def _fake_run_star_config(
        cfg_path: str, od: str, **kw: object
    ) -> dict[str, object]:
        cfg_calls.append({"cfg_path": cfg_path, "out_dir": od, **kw})
        pathlib.Path(od, "final.mod").write_text("mod\n", encoding="utf-8")
        return {"passed": True, "termination_code": "max_age", "total_steps": 5}

    def _fake_trace_direct(*_a: object, **_kw: object) -> dict[str, object]:
        direct_calls.append("star")
        return {}

    fake_rust = types.SimpleNamespace(
        run_star_config=_fake_run_star_config,
        run_binary_config=lambda *_a, **_kw: {},
        trace_star_photo_restart=_fake_trace_direct,
        trace_binary_photo_restart=_fake_trace_direct,
        trace_star_case=lambda *_a, **_kw: {},
        trace_star_config=lambda *_a, **_kw: {},
        trace_binary_case=lambda *_a, **_kw: {},
        trace_binary_config=lambda *_a, **_kw: {},
        trace_astero_case=lambda *_a, **_kw: {},
        trace_astero_config=lambda *_a, **_kw: {},
        mesa_read_log_file=lambda _p: {},
        get_numerics_mode=lambda: "strict",
    )
    monkeypatch.setitem(sys.modules, "spyres._rust", fake_rust)
    import spyres

    monkeypatch.setattr(spyres, "_rust", fake_rust, raising=False)
    for mod_name in (
        "spyres.testing.harness.harness_runner",
        "spyres.testing.harness.cli.harness",
    ):
        if mod_name in sys.modules:
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    from spyres.testing.harness import (
        _verdict_types,
        case_manifest,
        config_stage,
        harness_runner,
        photo_restart,
        runner_paths,
    )
    from spyres.testing.harness.cli import harness as cli_harness

    monkeypatch.setattr(harness_runner, "_rust", fake_rust)

    case_dir = tmp_path / "star" / "demo"
    case_dir.mkdir(parents=True)
    (tmp_path / "star" / "test_suite" / "ppisn").mkdir(parents=True)
    (tmp_path / "star" / "test_suite" / "do1_test_source").write_text(
        'do_one ppisn "ok" "final.mod" x150\n', encoding="utf-8"
    )
    photo_path = tmp_path / "photos" / "x010"
    photo_path.parent.mkdir(parents=True)
    photo_path.write_bytes(b"photo")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    hist_dir = out_dir / "LOGS"
    hist_dir.mkdir()
    hist_file = hist_dir / "history.data"
    hist_file.write_text("history\n", encoding="utf-8")
    mod_file = out_dir / "final.mod"

    # 1. _with_photo_restart forwards via_config into run_photo_restart_case.
    seen_case_kwargs: list[dict[str, object]] = []

    def _fake_run_pr(
        suite: str,
        cdir: pathlib.Path,
        odir: pathlib.Path,
        **kwargs: object,
    ) -> photo_restart.RestartCheck:
        seen_case_kwargs.append({"suite": suite, **kwargs})
        return photo_restart.RestartCheck("pass", photo="x150")

    monkeypatch.setattr(harness_runner, "run_photo_restart_case", _fake_run_pr)
    manifest = case_manifest.load_case_manifest()
    entry = next(e for e in manifest.cases if e.key == ("star", "ppisn"))
    rec = _verdict_types.CaseHarnessRecord(
        suite="star",
        case="ppisn",
        reference_status="mesa_26_4_1",
        reference_path="star/ppisn/LOGS/history.data",
        required_termination="max_age",
        verdict="pass",
        executed=True,
        run_status="ok",
        observed_termination="max_age",
        termination_matches=True,
        steps=10,
        retries=0,
        wall_time_sec=0.0,
        peak_rss_gb=0.0,
        known_gap_issue="",
        known_gap_reason="",
        comparison=None,
    )
    cli_harness._with_photo_restart(
        [rec],
        str(tmp_path),
        work_root=tmp_path / "work",
        manifest_by_key={entry.key: entry},
        via_config=True,
    )
    assert len(seen_case_kwargs) == 1
    assert seen_case_kwargs[0]["via_config"] is True

    # 2. run_photo_restart_inprocess(via_config=True) calls run_star_config
    #    with restart_photo and the final active stage for multi-stage configs.
    def _fake_stage(
        cdir: pathlib.Path,
        cfg_dir: pathlib.Path,
        **kwargs: object,
    ) -> config_stage.StagedConfig:
        cfg_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = cfg_dir / "spyres.toml"
        cfg_path.write_text(
            'schema = "spyres-config/1"\n'
            '[[stages]]\nname = "stage_1"\n'
            '[[stages]]\nname = "stage_2"\n'
            '[[stages]]\nname = "stage_opt"\noptional = true\n',
            encoding="utf-8",
        )
        prov_path = cfg_dir / "spyres.provenance.toml"
        prov_path.write_text("", encoding="utf-8")
        return config_stage.StagedConfig(
            config_path=cfg_path,
            provenance_path=prov_path,
            inputs_base_dir=cdir,
            config_sha256="0" * 64,
            extras_activated=False,
            extras_status=None,
        )

    monkeypatch.setattr(config_stage, "stage_case_config", _fake_stage)
    monkeypatch.setattr(
        runner_paths, "_clear_stale_history_outputs", lambda *_a, **_kw: None
    )
    monkeypatch.setattr(
        photo_restart,
        "_read_photo_model_and_time",
        lambda *_a, **_kw: (10, 1.0),
    )

    rep = harness_runner.run_photo_restart_inprocess(
        "star",
        case_dir,
        photo_path,
        out_dir,
        via_config=True,
    )
    assert direct_calls == []
    assert len(cfg_calls) == 1
    assert cfg_calls[0]["restart_photo"] == str(photo_path)
    assert cfg_calls[0]["restart_stage"] == "stage_2"
    assert rep["photo_model_number"] == 10
    assert rep["saved_model_path"] == str(mod_file)
    assert rep["history_path"] == str(hist_file)

    # 3. Worker CLI emits --via-config when requested.
    assert "--via-config" in (
        REPO_ROOT
        / "src"
        / "spyres"
        / "testing"
        / "harness"
        / "harness_runner.py"
    ).read_text(encoding="utf-8")


def test_via_config_astero_sets_save_search_tracks_by_is_logs_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.migrate import convert

    seen: list[tuple[bool, bool, bool]] = []

    def fake_trace_astero_config(
        config_path: str,
        out_target: str,
        **kwargs: Any,
    ) -> dict[str, Any]:
        cfg = pathlib.Path(config_path)
        sha = hashlib.sha256(cfg.read_bytes()).hexdigest()
        rec = _make_sample_record(cfg, sha)
        out_path = pathlib.Path(out_target)
        if kwargs.get("is_logs_dir"):
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "run_record.json").write_text(
                json.dumps(rec, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        seen.append(
            (
                bool(kwargs.get("is_logs_dir")),
                bool(kwargs.get("save_search_tracks")),
                False,
            )
        )
        return {
            "passed": True,
            "termination_code": "max_model_number",
            "total_steps": 1,
            "stages": [{"model_number": 1}],
            "run_record_json": json.dumps(rec),
        }

    fake_rust = types.SimpleNamespace(
        trace_astero_config=fake_trace_astero_config,
    )
    slr = _load_stage_logs_with_fake_rust(fake_rust, monkeypatch)
    monkeypatch.setattr(
        convert,
        "convert_case",
        lambda cdir, **_kw: _stub_convert_result(
            cdir, extras_status="none", suite="astero"
        ),
    )
    case_dir = tmp_path / "astero" / "test_suite" / "example_astero"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist").write_text(
        "&controls\n max_model_number = 1\n/\n", encoding="utf-8"
    )

    for idx, (is_logs_dir, keep_artifacts, want_save) in enumerate(
        [(True, False, True), (True, True, True), (False, False, False)]
    ):
        out = (
            tmp_path / f"out_{idx}"
            if is_logs_dir
            else tmp_path / f"out_{idx}" / "history.data"
        )
        slr.run_binary_or_astero_via_config(
            "astero",
            case_dir,
            out,
            is_logs_dir=is_logs_dir,
            keep_artifacts=keep_artifacts,
        )
        got_is_logs, got_save, _ = seen[-1]
        assert got_is_logs is is_logs_dir
        assert got_save is want_save
