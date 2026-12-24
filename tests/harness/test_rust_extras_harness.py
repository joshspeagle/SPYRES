# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the ``--rust-extras`` harness runner and CI wiring."""

from __future__ import annotations

import hashlib
import json
import pathlib
import stat
import sys
import types
from typing import Any

import pytest
import yaml

from spyres.testing.harness import (
    harness_shards,
    run_record_gate,
    rust_extras_runner,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _make_valid_run_record(
    case_name: str, suite: str = "star"
) -> dict[str, Any]:
    provenance: dict[str, Any] = {}
    canonical = json.dumps(provenance, indent=2, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    return {
        "schema": run_record_gate.RUN_RECORD_SCHEMA,
        "spyres_version": "0.2.0",
        "mesa_release": "26.4.1",
        "strict_numerics": True,
        "config_digest_sha256": digest,
        "policy": {
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
            "acknowledged_ids": [],
            "config_path": None,
        },
        "inputs": [
            {
                "stage": "stage_1",
                "kind": f"{suite}_case",
                "path": case_name,
                "sha256": None,
                "includes": [],
            }
        ],
        "triggered_warnings": [],
        "warnings_emitted": [],
        "warnings_acknowledged": [],
        "stale_acknowledgements": [],
        "runtime_overrides": [],
        "internal_write_notes": [],
        "errors": [],
        "provenance": provenance,
    }


def _write_fake_runner(
    tmp_path: pathlib.Path,
    *,
    handlers: dict[str, list[str]],
    exit_code: int = 0,
    stderr_msg: str = "",
    write_record: bool = True,
) -> pathlib.Path:
    log_path = tmp_path / "invocations.jsonl"
    script = tmp_path / "fake_extras_runner.py"
    handlers_json = json.dumps(handlers)
    body = f"""#!{sys.executable}
import json, pathlib, sys

args = sys.argv[1:]
if "--list-handlers-json" in args:
    print({handlers_json!r})
    raise SystemExit(0)

with pathlib.Path({str(log_path)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")

def _arg(flag):
    if flag in args:
        return args[args.index(flag) + 1]
    return None

if {exit_code} != 0:
    sys.stderr.write({stderr_msg!r} + "\\n")
    raise SystemExit({exit_code})

suite = _arg("--suite")
case_dir = pathlib.Path(_arg("--case-dir"))
out_dir = _arg("--output-dir")
out_target = _arg("--out-target")
report_json = pathlib.Path(_arg("--report-json"))
rr_arg = _arg("--run-record-path")

if out_dir:
    root = pathlib.Path(out_dir)
    if suite == "binary":
        hist = root / "LOGS" / "binary_history.data"
    else:
        hist = root / "LOGS" / "history.data"
    hist.parent.mkdir(parents=True, exist_ok=True)
    hist.write_text("stub history\\n", encoding="utf-8")
    if "--save-search-tracks" in args:
        track = root / "tracks" / "sample_0001_history.data"
        track.parent.mkdir(parents=True, exist_ok=True)
        track.write_text("stub track\\n", encoding="utf-8")
elif out_target:
    hist = pathlib.Path(out_target)
    hist.parent.mkdir(parents=True, exist_ok=True)
    hist.write_text("stub history\\n", encoding="utf-8")

if {write_record!r} and rr_arg:
    rr_path = pathlib.Path(rr_arg)
    rr_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {json.dumps(_make_valid_run_record("stub_case"))!r}
    payload = json.loads(rec)
    payload["inputs"][0]["kind"] = f"{{suite}}_case"
    payload["inputs"][0]["path"] = case_dir.name
    rr_path.write_text(json.dumps(payload, indent=2) + "\\n", encoding="utf-8")

if suite == "binary":
    rep = {{
        "case_name": case_dir.name,
        "passed": True,
        "termination_code": "max_age",
        "total_steps": 4,
        "binary_retries": 1,
    }}
else:
    rep = {{
        "case_name": case_dir.name,
        "passed": True,
        "termination_code": "max_age",
        "total_steps": 3,
        "total_retries": 0,
        "stages": [
            {{
                "inlist_name": "inlist",
                "model_number": 3,
                "num_retries": 0,
                "total_num_solver_iterations": 6,
                "total_num_solver_calls": 3,
            }}
        ],
    }}
report_json.parent.mkdir(parents=True, exist_ok=True)
report_json.write_text(json.dumps(rep), encoding="utf-8")
"""
    script.write_text(body, encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _write_case_dir(
    root: pathlib.Path,
    suite: str,
    case_name: str,
    *,
    fortran_text: str,
    rn_text: str | None = None,
) -> pathlib.Path:
    cdir = root / suite / "test_suite" / case_name
    src = cdir / "src"
    src.mkdir(parents=True, exist_ok=True)
    rel = (
        "run_binary_extras.f90" if suite == "binary" else "run_star_extras.f90"
    )
    (src / rel).write_text(fortran_text, encoding="utf-8")
    (cdir / "inlist").write_text(
        "&star_job\n/\n&controls\n/\n", encoding="utf-8"
    )
    if rn_text is not None:
        (cdir / "rn").write_text(rn_text, encoding="utf-8")
    return cdir


def test_query_linked_handlers_parses_json_and_rejects_malformed(
    tmp_path: pathlib.Path,
) -> None:
    expected = {
        "star": ["examples_extras::TTauGradrExtras"],
        "binary": [],
        "astero": [],
    }
    runner = _write_fake_runner(tmp_path, handlers=expected)
    got = rust_extras_runner.query_linked_handlers(runner, use_cache=False)
    assert got == {
        "star": ("examples_extras::TTauGradrExtras",),
        "binary": (),
        "astero": (),
    }

    bad = tmp_path / "bad_runner.py"
    bad.write_text(
        f'#!{sys.executable}\nprint(\'{{"star": "oops"}}\')\n',
        encoding="utf-8",
    )
    bad.chmod(bad.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(
        rust_extras_runner.RustExtrasDispatchError, match="list of strings"
    ):
        rust_extras_runner.query_linked_handlers(bad, use_cache=False)


def test_resolve_dispatch_linked_stock_and_fail_closed(
    tmp_path: pathlib.Path,
) -> None:
    linked = {
        "star": (
            "examples_extras::TTauGradrExtras",
            "examples_extras::star::rsp_Cepheid",
        ),
        "binary": (),
        "astero": (),
    }
    stock_text = "subroutine extras_controls\nend subroutine\n"
    stock_dir = _write_case_dir(
        tmp_path, "star", "high_z", fortran_text=stock_text
    )
    stock_digest = rust_extras_runner.extras_source_digest(stock_dir)

    # Stock case without custom Python handler uses --language none.
    assert rust_extras_runner.resolve_case_rust_dispatch(
        "star",
        stock_dir,
        linked,
        stock_digests=frozenset({stock_digest}),
        has_python_handler=False,
    ) == ("none", None)

    # Linked custom case selects its exact Rust handler key.
    cepheid_dir = _write_case_dir(
        tmp_path, "star", "rsp_Cepheid", fortran_text="custom cepheid"
    )
    assert rust_extras_runner.resolve_case_rust_dispatch(
        "star",
        cepheid_dir,
        linked,
        stock_digests=frozenset({stock_digest}),
        has_python_handler=True,
    ) == ("rust", "examples_extras::star::rsp_Cepheid")

    # T_tau_gradr falls back to legacy TTauGradrExtras alias when needed.
    ttau_dir = _write_case_dir(
        tmp_path, "star", "T_tau_gradr", fortran_text="custom ttau"
    )
    assert rust_extras_runner.resolve_case_rust_dispatch(
        "star",
        ttau_dir,
        linked,
        stock_digests=frozenset({stock_digest}),
        has_python_handler=True,
    ) == ("rust", "examples_extras::TTauGradrExtras")

    # Unlinked custom case fails closed, never falling back to Python or none.
    custom_dir = _write_case_dir(
        tmp_path, "star", "unported_custom", fortran_text="custom hook logic"
    )
    with pytest.raises(
        rust_extras_runner.RustExtrasDispatchError,
        match="no linked Rust handler",
    ):
        rust_extras_runner.resolve_case_rust_dispatch(
            "star",
            custom_dir,
            linked,
            stock_digests=frozenset({stock_digest}),
            has_python_handler=True,
        )

    # Even if Python matching reports False, non-stock Fortran fails closed.
    with pytest.raises(
        rust_extras_runner.RustExtrasDispatchError,
        match="non-stock Fortran extras",
    ):
        rust_extras_runner.resolve_case_rust_dispatch(
            "star",
            custom_dir,
            linked,
            stock_digests=frozenset({stock_digest}),
            has_python_handler=False,
        )

    # Stock digest with a Python handler flag still fails closed.
    with pytest.raises(
        rust_extras_runner.RustExtrasDispatchError,
        match="custom Python extras handler",
    ):
        rust_extras_runner.resolve_case_rust_dispatch(
            "star",
            stock_dir,
            linked,
            stock_digests=frozenset({stock_digest}),
            has_python_handler=True,
        )


def test_run_rust_extras_case_subprocess_report_and_run_record(
    tmp_path: pathlib.Path,
) -> None:
    handlers = {
        "star": ["examples_extras::star::rsp_Cepheid"],
        "binary": [],
        "astero": [],
    }
    runner = _write_fake_runner(tmp_path, handlers=handlers)
    cdir = _write_case_dir(
        tmp_path,
        "star",
        "rsp_Cepheid",
        fortran_text="custom cepheid",
        rn_text="#!/usr/bin/env bash\ndo_one inlist final.mod\n",
    )
    out_dir = tmp_path / "out_star"
    outcome = rust_extras_runner.run_rust_extras_case(
        "star",
        cdir,
        out_dir,
        rust_extras_bin=runner,
        max_steps=5,
        skip_optional=True,
        respect_intervals=True,
        write_profiles=False,
        numerics_mode="strict",
        has_python_handler=True,
    )
    assert outcome.status == "ok", outcome.error_message
    assert outcome.termination_code == "max_age"
    assert outcome.steps == 3
    assert outcome.numerics_mode == "strict"
    assert outcome.stages_total == 1
    assert outcome.stage_reached == 1
    assert len(outcome.stage_counters) == 1
    assert outcome.extras_language == "rust"
    assert outcome.extras_handler == "examples_extras::star::rsp_Cepheid"
    rr_payload = json.loads(
        (out_dir / "run_record.json").read_text(encoding="utf-8")
    )
    assert rr_payload["extras"] == {
        "language": "rust",
        "handler": "examples_extras::star::rsp_Cepheid",
    }
    assert outcome.history_path == out_dir / "LOGS" / "history.data"

    logged = json.loads(
        (tmp_path / "invocations.jsonl").read_text(encoding="utf-8").strip()
    )
    assert logged[logged.index("--language") + 1] == "rust"
    assert (
        logged[logged.index("--handler") + 1]
        == "examples_extras::star::rsp_Cepheid"
    )
    assert "--skip-optional" in logged
    assert "--respect-intervals" in logged
    assert "--max-steps" in logged


def test_run_rust_extras_case_multistage_shared_logs_merges_records(
    tmp_path: pathlib.Path,
) -> None:
    handlers = {
        "star": ["examples_extras::star::rsp_BEP"],
        "binary": [],
        "astero": [],
    }
    runner = _write_fake_runner(tmp_path, handlers=handlers)
    rn_text = (
        "#!/usr/bin/env bash\n"
        "do_one inlist_p1 part1.mod\n"
        "do_one inlist_p2 final.mod\n"
    )
    cdir = _write_case_dir(
        tmp_path, "star", "rsp_BEP", fortran_text="bep", rn_text=rn_text
    )
    (cdir / "inlist_p1").write_text("&controls\n/\n", encoding="utf-8")
    (cdir / "inlist_p2").write_text("&controls\n/\n", encoding="utf-8")
    out_dir = tmp_path / "out_multi"
    outcome = rust_extras_runner.run_rust_extras_case(
        "star",
        cdir,
        out_dir,
        rust_extras_bin=runner,
        skip_optional=False,
        numerics_mode="strict",
        has_python_handler=True,
    )
    assert outcome.status == "ok", outcome.error_message
    assert outcome.steps == 6
    assert outcome.stages_total == 2
    assert outcome.stage_reached == 2
    assert (
        out_dir / "stage_logs" / "part_01_inlist_p1" / "history.data"
    ).is_file()
    assert (
        out_dir / "stage_logs" / "part_02_inlist_p2" / "history.data"
    ).is_file()
    merged = json.loads(
        (out_dir / "run_record.json").read_text(encoding="utf-8")
    )
    errs, _ = run_record_gate.validate_run_record(merged, label="star/rsp_BEP")
    assert errs == []
    assert outcome.extras_language == "rust"
    assert outcome.extras_handler == "examples_extras::star::rsp_BEP"
    assert merged["extras"] == {
        "language": "rust",
        "handler": "examples_extras::star::rsp_BEP",
    }
    assert [inp["stage"] for inp in merged["inputs"]] == ["stage_1", "stage_2"]


def test_run_rust_extras_case_missing_run_record_fails_closed(
    tmp_path: pathlib.Path,
) -> None:
    handlers = {
        "star": ["examples_extras::star::rsp_Cepheid"],
        "binary": [],
        "astero": [],
    }
    runner = _write_fake_runner(tmp_path, handlers=handlers, write_record=False)
    cdir = _write_case_dir(
        tmp_path, "star", "rsp_Cepheid", fortran_text="cepheid"
    )
    outcome = rust_extras_runner.run_rust_extras_case(
        "star",
        cdir,
        tmp_path / "out_missing_rr",
        rust_extras_bin=runner,
        has_python_handler=True,
    )
    assert outcome.status == "error"
    assert "run_record.json" in outcome.error_message


def test_run_setting_keys_include_rust_extras_and_detect_mismatch() -> None:
    assert "rust_extras" in harness_shards.RUN_SETTING_KEYS
    base_run: dict[str, Any] = {
        key: False if key == "compare_artifacts" else None
        for key in harness_shards.RUN_SETTING_KEYS
    }
    base_run["shard"] = [1, 2]
    base_run["rust_extras"] = False
    other_run = dict(base_run, shard=[2, 2], rust_extras=True)
    with pytest.raises(ValueError, match="rust_extras"):
        harness_shards.merge_shard_payloads(
            [{"run": base_run, "cases": []}, {"run": other_run, "cases": []}]
        )


def test_harness_cli_parses_rust_extras_and_refuses_bad_combinations(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    if "spyres._rust" not in sys.modules:
        fake_rust = types.ModuleType("spyres._rust")
        fake_rust.get_numerics_mode = lambda: "strict"  # type: ignore[attr-defined]
        fake_rust.set_numerics_mode = lambda _m: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "spyres._rust", fake_rust)
    from spyres.testing.harness.cli import harness as cli_harness

    parser = cli_harness._build_harness_parser()
    ns = parser.parse_args(
        ["run", "--rust-extras", "--rust-extras-bin", "/bin/true"]
    )
    assert ns.rust_extras is True
    assert ns.rust_extras_bin == "/bin/true"

    rc_bin_only = cli_harness.harness_main(
        ["run", "--rust-extras-bin", "/bin/true"]
    )
    assert rc_bin_only == 1
    assert "--rust-extras-bin requires --rust-extras" in capsys.readouterr().err

    rc_pr = cli_harness.harness_main(
        ["run", "--rust-extras", "--photo-restart-check"]
    )
    assert rc_pr == 1
    assert "--photo-restart-check" in capsys.readouterr().err


def test_workflows_wire_rust_extras_boolean_default_false() -> None:
    case_run = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "case-run.yml").read_text(
            encoding="utf-8"
        )
    )
    cr_inputs = case_run[True]["workflow_dispatch"]["inputs"]
    assert cr_inputs["rust_extras"]["type"] == "boolean"
    assert cr_inputs["rust_extras"]["default"] is False
    assert "rust_extras" in case_run["jobs"]["plan"]["outputs"]
    build_steps = [
        s.get("name", "") for s in case_run["jobs"]["build"]["steps"]
    ]
    assert "Build Rust extras runner binary" in build_steps
    assert "Upload Rust extras runner binary" in build_steps
    case_steps = [s.get("name", "") for s in case_run["jobs"]["case"]["steps"]]
    assert "Download Rust extras runner binary" in case_steps

    campaign_text = (
        REPO_ROOT / ".github" / "workflows" / "campaign.yml"
    ).read_text(encoding="utf-8")
    campaign = yaml.safe_load(campaign_text)
    camp_inputs = campaign[True]["workflow_dispatch"]["inputs"]
    assert camp_inputs["rust_extras"]["type"] == "boolean"
    assert camp_inputs["rust_extras"]["default"] is False
    for job_id in (
        "full-history-harness-shard",
        "full-history-harness-shard-retry",
    ):
        assert "rust_extras" in campaign["jobs"][job_id]["with"]
    for retry_job in (
        "full-history-harness-retry-plan",
        "full-history-harness-shard-retry",
    ):
        cond = str(campaign["jobs"][retry_job]["if"])
        assert "!cancelled()" in cond
        assert "always()" not in cond
    merge_steps = campaign["jobs"]["full-history-harness"]["steps"]
    merge_step = next(s for s in merge_steps if s.get("id") == "merge")
    assert (
        merge_step["env"]["RUST_EXTRAS"] == "${{ inputs.rust_extras || false }}"
    )
    merge_run = merge_step["run"]
    assert (
        "KNOWN_GAPS_PHOTO_ARGS=("
        "--require-photo-restart --min-photo-restarts 67)" in merge_run
    )
    assert 'if [ "$RUST_EXTRAS" = "true" ]; then' in merge_run
    assert "KNOWN_GAPS_PHOTO_ARGS=()" in merge_run
    assert '"${KNOWN_GAPS_PHOTO_ARGS[@]}"' in merge_run

    shard_text = (
        REPO_ROOT / ".github" / "workflows" / "campaign-shard.yml"
    ).read_text(encoding="utf-8")
    shard = yaml.safe_load(shard_text)
    shard_inputs = shard[True]["workflow_call"]["inputs"]
    assert shard_inputs["rust_extras"]["type"] == "boolean"
    assert shard_inputs["rust_extras"]["default"] is False
    shard_steps = [s.get("name", "") for s in shard["jobs"]["shard"]["steps"]]
    assert "Build Rust extras runner binary" in shard_steps
    assert shard_steps.index(
        "Build Rust extras runner binary"
    ) < shard_steps.index("Mark that the cases have started")
    run_step = next(
        s
        for s in shard["jobs"]["shard"]["steps"]
        if s.get("name")
        == "Execute one shard of the strict harness with the step cap"
    )
    run_script = run_step["run"]
    assert "PHOTO_RESTART_ARGS=(--photo-restart-check)" in run_script
    assert 'if [ "$RUST_EXTRAS" = "true" ]; then' in run_script
    assert "PHOTO_RESTART_ARGS=()" in run_script
    assert '"${PHOTO_RESTART_ARGS[@]}"' in run_script


def test_extras_provenance_stock_and_case_table_round_trip(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "spyres._rust" not in sys.modules:
        fake_rust = types.ModuleType("spyres._rust")
        monkeypatch.setitem(sys.modules, "spyres._rust", fake_rust)
    import dataclasses

    from spyres.testing.harness import (
        _case_verdict,
        _stage_logs_runner,
        case_manifest,
        report_inventory,
        report_json,
        report_markdown,
    )

    handlers = {
        "star": ["examples_extras::star::rsp_Cepheid"],
        "binary": [],
        "astero": [],
    }
    runner = _write_fake_runner(tmp_path, handlers=handlers)
    stock_text = "subroutine extras_controls\nend subroutine\n"
    stock_dir = _write_case_dir(
        tmp_path, "star", "high_z", fortran_text=stock_text
    )
    stock_digest = rust_extras_runner.extras_source_digest(stock_dir)
    monkeypatch.setattr(
        rust_extras_runner,
        "load_stock_extras_digests",
        lambda _root=None: frozenset({stock_digest}),
    )
    monkeypatch.setattr(
        rust_extras_runner,
        "_history_telemetry",
        lambda _hist, _suite: (3, 0, 6, 2.0),
    )
    stock_out = tmp_path / "shards" / "shard-1" / "logs" / "star" / "high_z"
    stock_outcome = rust_extras_runner.run_rust_extras_case(
        "star",
        stock_dir,
        stock_out,
        rust_extras_bin=runner,
        has_python_handler=False,
    )
    assert stock_outcome.status == "ok", stock_outcome.error_message
    assert stock_outcome.extras_language == "none"
    assert stock_outcome.extras_handler is None
    stock_rr = json.loads(
        (stock_out / "run_record.json").read_text(encoding="utf-8")
    )
    assert stock_rr["extras"] == {"language": "none", "handler": None}

    rust_dir = _write_case_dir(
        tmp_path, "star", "rsp_Cepheid", fortran_text="custom cepheid"
    )
    rust_out = tmp_path / "shards" / "shard-1" / "logs" / "star" / "rsp_Cepheid"
    rust_outcome = rust_extras_runner.run_rust_extras_case(
        "star",
        rust_dir,
        rust_out,
        rust_extras_bin=runner,
        has_python_handler=True,
    )
    assert rust_outcome.status == "ok", rust_outcome.error_message
    assert rust_outcome.extras_language == "rust"
    assert rust_outcome.extras_handler == "examples_extras::star::rsp_Cepheid"
    rust_rr = json.loads(
        (rust_out / "run_record.json").read_text(encoding="utf-8")
    )
    assert rust_rr["extras"] == {
        "language": "rust",
        "handler": "examples_extras::star::rsp_Cepheid",
    }

    spec_stock = case_manifest.CaseManifestEntry(
        suite="star",
        case="high_z",
        reference_status="no_reference_yet",
        reference_path="",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={},
        track_tolerances={},
    )
    spec_rust = case_manifest.CaseManifestEntry(
        suite="star",
        case="rsp_Cepheid",
        reference_status="no_reference_yet",
        reference_path="",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={},
        track_tolerances={},
    )
    spec_unrun = case_manifest.CaseManifestEntry(
        suite="star",
        case="not_run_case",
        reference_status="no_reference_yet",
        reference_path="",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={},
        track_tolerances={},
    )
    manifest = case_manifest.HarnessManifest(
        "26.4.1", "19722306", (spec_stock, spec_rust, spec_unrun)
    )
    rec_stock = _case_verdict.evaluate_case_record(
        spec_stock, {}, dataclasses.replace(stock_outcome, history_path=None)
    )
    rec_rust = _case_verdict.evaluate_case_record(
        spec_rust, {}, dataclasses.replace(rust_outcome, history_path=None)
    )
    rec_unrun = _case_verdict.evaluate_case_record(spec_unrun, {}, None)
    payload = report_json.build_report_payload(
        manifest, [rec_stock, rec_rust, rec_unrun]
    )
    payload["run"] = {"rust_extras": True}
    assert payload["cases"][0]["extras"] == {
        "language": "none",
        "handler": None,
    }
    assert payload["cases"][1]["extras"] == {
        "language": "rust",
        "handler": "examples_extras::star::rsp_Cepheid",
    }
    assert "extras" not in payload["cases"][2]

    stored_by_key = {
        (row["suite"], row["case"]): row
        for row in payload["cases"]
        if row["executed"]
    }
    rebuilt = report_inventory.records_from_stored_rows(
        manifest, {}, stored_by_key
    )
    assert rebuilt[0].extras_language == "none"
    assert rebuilt[0].extras_handler is None
    assert rebuilt[1].extras_language == "rust"
    assert rebuilt[1].extras_handler == "examples_extras::star::rsp_Cepheid"
    assert rebuilt[2].extras_language == ""
    assert rebuilt[2].extras_handler is None

    md = report_markdown.render_case_table_markdown(manifest, rebuilt)
    assert "| Run Mode | Extras | Observed Term |" in md
    assert "| none |" in md
    assert "| `rust:examples_extras::star::rsp_Cepheid` |" in md
    assert "| - |" in md

    table_path = tmp_path / "case_table.json"
    table_path.write_text(json.dumps(payload), encoding="utf-8")
    gate = run_record_gate.verify_run_record_gate(
        tmp_path / "shards", table_path, require_all_measured=True
    )
    assert gate.ok, gate.to_dict()
    assert gate.validated_cases == 2

    # Check _stage_logs_runner helper records python and none metadata cleanly.
    class _DummyExtras:
        pass

    assert _stage_logs_runner._extras_provenance_meta(None) == {
        "language": "none",
        "handler": None,
    }
    py_meta = _stage_logs_runner._extras_provenance_meta(_DummyExtras())
    assert py_meta["language"] == "python"
    assert isinstance(py_meta["handler"], str)
    assert py_meta["handler"].endswith("_DummyExtras")
    _stage_logs_runner._attach_extras_to_run_record(
        stock_out / "run_record.json", py_meta
    )
    updated_rr = json.loads(
        (stock_out / "run_record.json").read_text(encoding="utf-8")
    )
    assert updated_rr["extras"] == py_meta

    from spyres.testing.harness import harness_runner

    assert harness_runner._extract_extras({"extras": py_meta}) == (
        "python",
        py_meta["handler"],
    )
    assert harness_runner._extract_extras(
        {"extras": {"language": "none", "handler": None}}
    ) == ("none", None)
    assert harness_runner._extract_extras({}) == ("", None)


def test_build_rust_extras_command_save_search_tracks_flag(
    tmp_path: pathlib.Path,
) -> None:
    cmd_default = rust_extras_runner.build_rust_extras_command(
        tmp_path / "runner",
        suite="astero",
        language="rust",
        handler="examples_extras::astero::example_astero",
        case_dir=tmp_path / "case",
        out_target=tmp_path / "out",
        is_logs_dir=True,
        report_json=tmp_path / "report.json",
    )
    assert "--save-search-tracks" not in cmd_default

    cmd_on = rust_extras_runner.build_rust_extras_command(
        tmp_path / "runner",
        suite="astero",
        language="rust",
        handler="examples_extras::astero::example_astero",
        case_dir=tmp_path / "case",
        out_target=tmp_path / "out",
        is_logs_dir=True,
        report_json=tmp_path / "report.json",
        save_search_tracks=True,
    )
    assert "--save-search-tracks" in cmd_on


def test_run_traced_case_rust_extras_save_search_tracks_flag_and_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if "spyres._rust" not in sys.modules:
        fake_rust = types.ModuleType("spyres._rust")
        fake_rust.get_numerics_mode = lambda: "strict"  # type: ignore[attr-defined]
        fake_rust.set_numerics_mode = lambda _m: None  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "spyres._rust", fake_rust)
    from spyres.testing.harness import harness_runner

    handlers = {
        "star": ["examples_extras::star::rsp_Cepheid"],
        "binary": ["examples_extras::binary::double_bh"],
        "astero": ["examples_extras::astero::example_astero"],
    }
    runner = _write_fake_runner(tmp_path, handlers=handlers)
    log_path = tmp_path / "invocations.jsonl"
    monkeypatch.setattr(
        rust_extras_runner,
        "_history_telemetry",
        lambda _hist, _suite: (3, 0, 6, 2.0),
    )

    cases = [
        ("astero", "example_astero", True, False, True),
        ("astero", "example_astero", True, True, True),
        ("astero", "example_astero", False, False, False),
        ("star", "rsp_Cepheid", True, False, False),
        ("binary", "double_bh", True, False, False),
    ]
    for idx, (suite, name, is_logs_dir, keep_artifacts, want_flag) in enumerate(
        cases
    ):
        cdir = _write_case_dir(
            tmp_path / f"c{idx}", suite, name, fortran_text=name
        )
        out = (
            tmp_path / f"out_{idx}"
            if is_logs_dir
            else tmp_path / f"out_{idx}" / "history.data"
        )
        outcome = harness_runner.run_traced_case(
            suite,
            cdir,
            out,
            is_logs_dir=is_logs_dir,
            keep_artifacts=keep_artifacts,
            rates_cache="cold",
            rust_extras=True,
            rust_extras_bin=runner,
        )
        assert outcome.status == "ok", outcome.error_message
        logged = json.loads(
            log_path.read_text(encoding="utf-8").splitlines()[-1]
        )
        assert ("--save-search-tracks" in logged) is want_flag
        if want_flag:
            assert outcome.track_history_paths == (
                out / "tracks" / "sample_0001_history.data",
            )
        else:
            assert outcome.track_history_paths == ()
