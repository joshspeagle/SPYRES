# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``scripts/ci/compare_acceptance_campaigns.py`` (#1844)."""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys
from typing import Any

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "compare_acceptance_campaigns.py"


def _load_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_compare_acceptance_campaigns_mod", _SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_run_record(
    *,
    config_path: str,
    input_kind: str,
    extras_language: str,
    extras_handler: str | None,
    prov_value: float = 1.5,
    override_count: int = 1,
    internal_count: int = 2,
) -> dict[str, Any]:
    overrides = [
        {
            "rule": "CFG-RTW-001",
            "severity": "warn",
            "stage": "stage_1",
            "message": f"override {idx}",
        }
        for idx in range(override_count)
    ]
    notes = (
        [
            {
                "rule": "CFG-RTW-003",
                "severity": "note",
                "stage": "stage_1",
                "message": f"internal ({internal_count}x)",
                "details": {
                    "site_id": "relax:max_model_number:l1",
                    "key": "max_model_number",
                    "count": internal_count,
                },
            }
        ]
        if internal_count > 0
        else []
    )
    history: list[dict[str, Any]] = [
        {
            "seq": 1,
            "kind": "ExplicitOverride",
            "stage_id": "stage_1",
            "value": prov_value,
            "bits": "0x3ff8000000000000",
        }
        for _ in range(override_count)
    ]
    history.extend(
        [
            {
                "seq": 2 + idx,
                "kind": "MesaInternalWrite",
                "stage_id": "stage_1",
                "value": 100,
                "site_id": "relax:max_model_number:l1",
            }
            for idx in range(internal_count)
        ]
    )
    return {
        "schema": "spyres-run-record/1",
        "spyres_version": "0.2.0",
        "mesa_release": "26.4.1",
        "strict_numerics": True,
        "config_digest_sha256": "a" * 64,
        "policy": {
            "acknowledged_ids": [],
            "config_path": config_path,
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
        },
        "inputs": [{"kind": input_kind, "path": config_path}],
        "extras": {"language": extras_language, "handler": extras_handler},
        "triggered_warnings": overrides + notes,
        "warnings_emitted": overrides + notes,
        "warnings_acknowledged": [],
        "stale_acknowledgements": [],
        "runtime_overrides": overrides,
        "internal_write_notes": notes,
        "errors": [],
        "provenance": {
            "controls.mesh_delta_coeff": {
                "effective_value": prov_value,
                "history": history,
            }
        },
    }


def _make_case_row(
    suite: str,
    case: str,
    *,
    verdict: str = "pass",
    steps: int = 10,
    differing_files: int = 0,
    include_pr: bool = True,
    pr_status: str = "pass",
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "suite": suite,
        "case": case,
        "executed": True,
        "verdict": verdict,
        "bit_identical": True,
        "steps": steps,
        "stage_steps": [steps],
        "observed_termination": "max_age",
        "artifacts_comparison": {
            "status": "ok" if differing_files == 0 else "differs",
            "byte_identical": differing_files == 0,
            "total_ref_files": 4,
            "total_run_files": 4,
            "identical_files": 4 - differing_files,
            "differing_files": differing_files,
            "missing_run_files": 0,
            "extra_run_files": 0,
        },
    }
    if include_pr:
        row["photo_restart"] = {
            "status": pr_status,
            "photo_model_number": 5,
            "steps_taken": 5,
        }
    return row


def _write_fixture(
    root: pathlib.Path,
) -> dict[str, tuple[pathlib.Path, pathlib.Path]]:
    sha = "1" * 40
    cases_spec = [("star", "c1"), ("star", "c2"), ("binary", "b1")]
    out: dict[str, tuple[pathlib.Path, pathlib.Path]] = {}
    for mode in ("direct", "via_config", "rust_extras"):
        mode_dir = root / mode
        shards_dir = mode_dir / "shards"
        include_pr = mode != "rust_extras"
        rows = [
            _make_case_row(
                suite,
                case,
                include_pr=include_pr,
                pr_status=("pass" if idx < 2 else "not restarted upstream"),
            )
            for idx, (suite, case) in enumerate(cases_spec)
        ]
        summary: dict[str, Any] = {}
        if include_pr:
            summary["photo_restart_summary"] = {
                "total": len(rows),
                "checked": 2,
                "passed": 2,
                "failed": 0,
            }
        table = {
            "run": {
                "head_sha": sha,
                "photo_restart_check": include_pr,
                "rust_extras": mode == "rust_extras",
            },
            "summary": summary,
            "cases": rows,
        }
        table_path = mode_dir / "case_table.json"
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(json.dumps(table), encoding="utf-8")

        for suite, case in cases_spec:
            rr_dir = shards_dir / "shard-1-attempt-1" / "logs" / suite / case
            rr_dir.mkdir(parents=True, exist_ok=True)
            is_custom = suite == "star" and case == "c1"
            if mode == "rust_extras":
                lang = "rust" if is_custom else "none"
                handler = "examples_extras::C1" if is_custom else None
            else:
                lang = "python" if is_custom else "none"
                handler = "tests.case_extras:C1" if is_custom else None
            cfg_path = (
                "/tmp/stage/spyres.toml"
                if mode == "via_config"
                else f"/src/{case}/inlist"
            )
            inp_kind = (
                "spyres_config_v1" if mode == "via_config" else "mesa_inlist"
            )
            rr = _make_run_record(
                config_path=cfg_path,
                input_kind=inp_kind,
                extras_language=lang,
                extras_handler=handler,
            )
            (rr_dir / "run_record.json").write_text(
                json.dumps(rr), encoding="utf-8"
            )
        out[mode] = (table_path, shards_dir)
    return out


def _cli_args(
    fixture: dict[str, tuple[pathlib.Path, pathlib.Path]],
    *,
    expected_cases: int = 3,
    expected_restarts: int = 2,
    extra: list[str] | None = None,
) -> list[str]:
    args: list[str] = []
    for mode in ("direct", "via_config", "rust_extras"):
        flag = mode.replace("_", "-")
        table_path, shards_dir = fixture[mode]
        args.extend(
            [
                f"--{flag}-table",
                str(table_path),
                f"--{flag}-shards",
                str(shards_dir),
            ]
        )
    args.extend(
        [
            "--expected-cases",
            str(expected_cases),
            "--expected-photo-restarts",
            str(expected_restarts),
        ]
    )
    if extra:
        args.extend(extra)
    return args


def _mutate_table(path: pathlib.Path, fn: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _mutate_record(path: pathlib.Path, fn: Any) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    fn(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_matching_three_mode_fixture_passes(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    fixture = _write_fixture(tmp_path)
    out_json = tmp_path / "cmp.json"
    out_md = tmp_path / "cmp.md"
    rc = mod.main(
        _cli_args(
            fixture,
            extra=["--json-out", str(out_json), "--markdown-out", str(out_md)],
        )
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert payload["checked_cases"] == 3
    assert payload["photo_restart_counts"] == {
        "direct": 2,
        "via_config": 2,
        "rust_extras": None,
    }
    assert "PASS" in out_md.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("mode", "mutator", "expected_token"),
    [
        (
            "via_config",
            lambda d: d["cases"][0].__setitem__("verdict", "fail (diverged)"),
            "verdict",
        ),
        (
            "rust_extras",
            lambda d: d["cases"][0].__setitem__("steps", 11),
            "steps",
        ),
        (
            "via_config",
            lambda d: d["cases"][0]["artifacts_comparison"].update(
                {"status": "differs", "differing_files": 1}
            ),
            "artifacts_comparison",
        ),
        (
            "via_config",
            lambda d: (
                d["cases"][0]["photo_restart"].__setitem__("status", "fail"),
                d["summary"]["photo_restart_summary"].update(
                    {"passed": 1, "failed": 1}
                ),
            ),
            "photo_restart",
        ),
        (
            "direct",
            lambda d: d["run"].__setitem__("head_sha", "2" * 40),
            "SHA mismatch",
        ),
        (
            "rust_extras",
            lambda d: d["cases"].pop(),
            "missing 1 case",
        ),
        (
            "rust_extras",
            lambda d: d["run"].__setitem__("photo_restart_check", True),
            "photo_restart_check",
        ),
    ],
)
def test_table_mismatches_fail_nonzero(
    tmp_path: pathlib.Path,
    mode: str,
    mutator: Any,
    expected_token: str,
) -> None:
    mod = _load_module()
    fixture = _write_fixture(tmp_path)
    _mutate_table(fixture[mode][0], mutator)
    out_json = tmp_path / "cmp.json"
    rc = mod.main(_cli_args(fixture, extra=["--json-out", str(out_json)]))
    assert rc == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["ok"] is False
    assert any(expected_token in m for m in payload["mismatches"])


def test_restart_count_below_expected_fails(tmp_path: pathlib.Path) -> None:
    mod = _load_module()
    fixture = _write_fixture(tmp_path)
    out_json = tmp_path / "cmp.json"
    rc = mod.main(
        _cli_args(
            fixture,
            expected_restarts=3,
            extra=["--json-out", str(out_json)],
        )
    )
    assert rc == 1
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert any("photo_restart" in m for m in payload["mismatches"])


def test_provenance_diff_and_unrecorded_write_fail(
    tmp_path: pathlib.Path,
) -> None:
    mod = _load_module()
    # 1. Provenance effective value mismatch.
    f1 = _write_fixture(tmp_path / "prov")
    rr1 = (
        f1["via_config"][1]
        / "shard-1-attempt-1"
        / "logs"
        / "star"
        / "c1"
        / "run_record.json"
    )

    def _bump_val(rec: dict[str, Any]) -> None:
        entry = rec["provenance"]["controls.mesh_delta_coeff"]
        entry["effective_value"] = 2.0
        entry["history"][0]["value"] = 2.0

    _mutate_record(rr1, _bump_val)
    out1 = tmp_path / "prov.json"
    assert mod.main(_cli_args(f1, extra=["--json-out", str(out1)])) == 1
    assert any(
        "provenance mismatch" in m
        for m in json.loads(out1.read_text(encoding="utf-8"))["mismatches"]
    )

    # 2. Invalid run_record (provenance override count mismatch).
    f2 = _write_fixture(tmp_path / "unrec")
    rr2 = (
        f2["direct"][1]
        / "shard-1-attempt-1"
        / "logs"
        / "star"
        / "c1"
        / "run_record.json"
    )

    def _drop_event(rec: dict[str, Any]) -> None:
        hist = rec["provenance"]["controls.mesh_delta_coeff"]["history"]
        rec["provenance"]["controls.mesh_delta_coeff"]["history"] = (
            copy.deepcopy(hist[1:])
        )

    _mutate_record(rr2, _drop_event)
    out2 = tmp_path / "unrec.json"
    assert mod.main(_cli_args(f2, extra=["--json-out", str(out2)])) == 1
    assert any(
        "provenance override events" in m
        for m in json.loads(out2.read_text(encoding="utf-8"))["mismatches"]
    )

    # 3. rust_extras erroneously using Python extras.
    f3 = _write_fixture(tmp_path / "rx_py")
    rr3 = (
        f3["rust_extras"][1]
        / "shard-1-attempt-1"
        / "logs"
        / "star"
        / "c1"
        / "run_record.json"
    )
    _mutate_record(
        rr3,
        lambda rec: rec["extras"].__setitem__("language", "python"),
    )
    out3 = tmp_path / "rx_py.json"
    assert mod.main(_cli_args(f3, extra=["--json-out", str(out3)])) == 1
    assert any(
        "extras.language" in m
        for m in json.loads(out3.read_text(encoding="utf-8"))["mismatches"]
    )


def _ev(kind: str, value: Any, **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "value": value, "stage_id": "stage_1", **extra}


def _direct_provenance() -> dict[str, Any]:
    """A direct-mode map: superseded inlist writes, a stage reset, a runtime
    write and the ``__freeze_initial__`` marker."""
    return {
        "controls.max_model_number": {
            "effective_value": 6000,
            "history": [
                _ev("InlistAssignment", 1000, file="inlist_zams", line=36),
                _ev(
                    "MesaInternalWrite",
                    1234,
                    model_number=3,
                    site_id="relax:max_model_number",
                ),
                _ev("InlistAssignment", 6000, stage_id="stage_3", line=35),
            ],
        },
        "controls.mesh_delta_coeff": {
            "effective_value": 1.0,
            "history": [
                _ev("InlistAssignment", 0.8, line=12),
                _ev("InlistAssignment", 0.5, line=40),
                _ev("MesaDefault", 1.0, stage_id="stage_3", line=5817),
            ],
        },
        "controls.__freeze_initial__": {
            "effective_value": "inlist_15M_dynamo_header",
            "history": [_ev("StageDefault", "inlist_15M_dynamo_header")],
        },
    }


def _config_provenance() -> dict[str, Any]:
    """The same run through ``--via-config``: one ``StageDefault`` per key,
    config stage labels, and an extra converted default."""
    return {
        "controls.max_model_number": {
            "effective_value": 6000,
            "history": [
                _ev("StageDefault", 1000, stage_id="zams", file="spyres.toml"),
                _ev(
                    "MesaInternalWrite",
                    1234,
                    model_number=3,
                    site_id="relax:max_model_number",
                ),
                _ev("InlistAssignment", 6000, stage_id="final"),
            ],
        },
        "controls.mesh_delta_coeff": {
            "effective_value": 1,
            "history": [
                _ev("StageDefault", 0.5, stage_id="zams"),
                _ev("MesaDefault", 1, stage_id="stage_3"),
            ],
        },
        "star_job.history_columns_file": {
            "effective_value": "history_columns.list",
            "history": [_ev("InlistAssignment", "history_columns.list")],
        },
        "controls.__freeze_initial__": {
            "effective_value": "spyres.toml:stage_3",
            "history": [_ev("StageDefault", "spyres.toml:stage_3")],
        },
    }


def _mismatches(
    direct: dict[str, Any], other: dict[str, Any], *, via_config: bool = True
) -> list[str]:
    mod = _load_module()
    result: list[str] = mod._provenance_mismatches(
        mod._provenance_view(direct),
        mod._provenance_view(other),
        other_is_via_config=via_config,
    )
    return result


def test_provenance_ignores_static_load_shape_and_freeze_marker() -> None:
    # Different load-event kinds, counts, sources, stage labels and a
    # config-only static key, but equal effective values and runtime events.
    assert _mismatches(_direct_provenance(), _config_provenance()) == []


def test_provenance_stale_effective_value_fails() -> None:
    # The #2234 failure: a direct record without stage-3 load events keeps
    # the stage-1 runtime value.
    stale = _direct_provenance()
    entry = stale["controls.max_model_number"]
    entry["history"] = entry["history"][:2]
    entry["effective_value"] = 1234
    assert _mismatches(stale, _config_provenance()) == [
        "controls.max_model_number"
    ]


def test_provenance_bool_never_equals_number() -> None:
    direct = {"controls.flag": {"effective_value": True, "history": []}}
    other = {"controls.flag": {"effective_value": 1, "history": []}}
    assert _mismatches(direct, other) == ["controls.flag"]


def test_provenance_runtime_event_difference_fails() -> None:
    other = _config_provenance()
    other["controls.max_model_number"]["history"][1]["model_number"] = 4
    assert _mismatches(_direct_provenance(), other) == [
        "controls.max_model_number"
    ]


def test_provenance_one_sided_keys() -> None:
    direct = _direct_provenance()
    other = _config_provenance()
    # A control direct mode records is required in the other mode.
    del other["controls.mesh_delta_coeff"]
    assert _mismatches(direct, other) == ["controls.mesh_delta_coeff"]
    # A static-only extra key is allowed only for via_config.
    assert _mismatches(direct, _config_provenance(), via_config=False) == [
        "star_job.history_columns_file"
    ]
    # An extra key with runtime events always fails.
    other = _config_provenance()
    other["controls.dt_extra"] = {
        "effective_value": 2.0,
        "history": [_ev("ExtrasHook", 2.0, model_number=7)],
    }
    assert _mismatches(direct, other) == ["controls.dt_extra"]


def test_provenance_converter_consumed_keys_are_named_and_via_config_only() -> (
    None
):
    mod = _load_module()
    assert mod.CONVERTER_CONSUMED_KEYS == frozenset(
        {"binary_job.inlist_names(1)", "binary_job.inlist_names(2)"}
    )
    direct = _direct_provenance()
    direct["binary_job.inlist_names(1)"] = {
        "effective_value": "inlist1",
        "history": [_ev("InlistAssignment", "inlist1")],
    }
    direct["binary_job.inlist_names(3)"] = {
        "effective_value": "inlist3",
        "history": [_ev("InlistAssignment", "inlist3")],
    }
    # Only the named slots are exempt, and only against via_config.
    assert _mismatches(direct, _config_provenance()) == [
        "binary_job.inlist_names(3)"
    ]
    other = _config_provenance()
    del other["star_job.history_columns_file"]
    assert _mismatches(direct, other, via_config=False) == [
        "binary_job.inlist_names(1)",
        "binary_job.inlist_names(3)",
    ]


def test_provenance_runtime_stage_label_must_match() -> None:
    # Runtime events are compared with their stage label, so a mode that
    # labels the same write differently fails (#2234 astero search
    # controls, now labelled `astero` in both modes).
    other = _config_provenance()
    other["controls.max_model_number"]["history"][1]["stage_id"] = "astero"
    assert _mismatches(_direct_provenance(), other) == [
        "controls.max_model_number"
    ]
