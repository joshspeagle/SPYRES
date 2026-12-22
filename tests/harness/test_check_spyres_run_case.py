# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``scripts/ci/check_spyres_run_case.py`` (#1828)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import sys
import types
from typing import Any

import pytest

from spyres.extras import StarExtras
from spyres.testing.compare import declared_artifacts
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import _verdict_types, case_manifest, config_stage

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "ci" / "check_spyres_run_case.py"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "check_spyres_run_case", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_spyres_run_case"] = mod
    spec.loader.exec_module(mod)
    return mod


def _valid_run_record(extras: dict[str, str | None]) -> dict[str, Any]:
    return {
        "schema": "spyres-run-record/1",
        "spyres_version": "0.2.0",
        "mesa_release": "26.4.1",
        "strict_numerics": True,
        "config_digest_sha256": "0" * 64,
        "policy": {
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
            "acknowledged_ids": [],
            "config_path": "spyres.toml",
        },
        "inputs": [],
        "extras": extras,
        "triggered_warnings": [],
        "warnings_emitted": [],
        "warnings_acknowledged": [],
        "stale_acknowledgements": [],
        "runtime_overrides": [],
        "internal_write_notes": [],
        "errors": [],
        "provenance": {},
    }


class _DirectExtras(StarExtras):
    def extras_finish_step(self, model: Any) -> None:
        del model
        return None


class _ParamExtras(StarExtras):
    def __init__(self, *, flag: bool) -> None:
        self.flag = flag

    def extras_finish_step(self, model: Any) -> None:
        del model
        return None


def test_resolve_handler_spec_direct_none_and_wrapped(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Direct zero-arg classes stay direct; parameterized ones get a wrapper."""
    mod = _load_script_module()

    pkg = tmp_path / "tests"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    monkeypatch.setattr(_DirectExtras, "__module__", "fake_direct_mod")
    monkeypatch.setattr(_ParamExtras, "__module__", "fake_param_mod")

    fake_direct = types.SimpleNamespace(_DirectExtras=_DirectExtras)
    fake_param = types.SimpleNamespace(_ParamExtras=_ParamExtras)
    monkeypatch.setitem(sys.modules, "fake_direct_mod", fake_direct)
    monkeypatch.setitem(sys.modules, "fake_param_mod", fake_param)

    active_obj: Any = None

    def _resolve_case_extras(suite: str, case_dir: Any) -> Any:
        del suite, case_dir
        return active_obj

    fake_case_extras = types.SimpleNamespace(
        resolve_case_extras=_resolve_case_extras
    )
    monkeypatch.setitem(
        sys.modules,
        "tests.case_extras",
        fake_case_extras,
    )
    monkeypatch.setitem(
        sys.modules,
        "tests",
        types.SimpleNamespace(case_extras=fake_case_extras),
    )

    cdir = tmp_path / "case"
    cdir.mkdir()

    # None -> language="none"
    none_res = mod.resolve_handler_spec(
        "star", cdir, tmp_path / "s0", repo_root=tmp_path
    )
    assert none_res.active is False
    assert none_res.spec is None

    # Zero-arg class -> direct module:qualname
    active_obj = _DirectExtras()
    dir_res = mod.resolve_handler_spec(
        "star", cdir, tmp_path / "s1", repo_root=tmp_path
    )
    assert dir_res.active is True
    assert dir_res.wrapped is False
    assert dir_res.spec == "fake_direct_mod:_DirectExtras"

    # Parameterized class -> generated zero-arg wrapper module
    active_obj = _ParamExtras(flag=True)
    wrap_res = mod.resolve_handler_spec(
        "star", cdir, tmp_path / "s2", repo_root=tmp_path
    )
    assert wrap_res.active is True
    assert wrap_res.wrapped is True
    assert wrap_res.spec == "spyres_run_extras_factory:make_handler"
    assert (tmp_path / "s2" / "spyres_run_extras_factory.py").is_file()


def test_negative_control_rejects_zero_exit_and_accepts_explicit_failure(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Broken handler returning 0 fails loudly; exit 1 with error passes."""
    mod = _load_script_module()
    base_toml = (
        'schema = "spyres-config/1"\n'
        'mesa_release = "26.4.1"\n\n'
        "[run]\n"
        'suite = "star"\n'
        'physics = "mesa-26.4.1"\n'
        'arithmetic = "strict"\n'
        'backend = "rust"\n'
    )

    def _fake_ok(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        return subprocess.CompletedProcess(["spyres"], 0, "", "")

    monkeypatch.setattr(subprocess, "run", _fake_ok)
    bad_res = mod.run_negative_control(base_toml, tmp_path / "neg_bad")
    assert bad_res["passed"] is False
    assert bad_res["returncode"] == 0

    def _fake_fail(
        *args: Any, **kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
        del args, kwargs
        return subprocess.CompletedProcess(
            ["spyres"],
            1,
            "",
            f"error: failed to import module for {mod.BROKEN_HANDLER_SPEC}",
        )

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    ok_res = mod.run_negative_control(base_toml, tmp_path / "neg_ok")
    assert ok_res["passed"] is True
    assert ok_res["returncode"] == 1


def test_run_check_writes_case_table_json_and_md_with_mocked_subprocesses(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end orchestration writes case_table.{json,md} and run_record."""
    mod = _load_script_module()
    manifest = case_manifest.load_case_manifest()
    entry = next(
        c
        for c in manifest.cases
        if c.suite == "star" and c.case == "make_planets"
    )
    case_dir = tmp_path / "case_src"
    case_dir.mkdir()
    (case_dir / "history_columns.list").write_text(
        "model_number\n", encoding="utf-8"
    )
    out_dir = tmp_path / "out"
    seen_stage: dict[str, Any] = {}
    seen_env_pp: list[str] = []

    monkeypatch.setattr(mod, "_resolve_case_dir", lambda *a, **kw: case_dir)
    monkeypatch.setattr(
        mod,
        "resolve_handler_spec",
        lambda *a, **kw: mod.ResolvedHandlerSpec(
            active=False, spec=None, extras_paths=()
        ),
    )

    def _fake_stage(
        src: pathlib.Path,
        dst: pathlib.Path,
        **kwargs: Any,
    ) -> config_stage.StagedConfig:
        seen_stage["src"] = src
        seen_stage["dst"] = dst
        seen_stage["inputs_base_dir"] = kwargs.get("inputs_base_dir")
        seen_stage["has_hist_cols"] = (dst / "history_columns.list").is_file()
        dst.mkdir(parents=True, exist_ok=True)
        cfg = dst / "spyres.toml"
        prov = dst / "spyres.provenance.toml"
        cfg.write_text(
            'schema = "spyres-config/1"\nmesa_release = "26.4.1"\n\n'
            '[run]\nsuite = "star"\nphysics = "mesa-26.4.1"\n'
            'arithmetic = "strict"\nbackend = "rust"\n',
            encoding="utf-8",
        )
        prov.write_text("", encoding="utf-8")
        return config_stage.StagedConfig(
            config_path=cfg,
            provenance_path=prov,
            inputs_base_dir=dst,
            config_sha256="0" * 64,
            extras_activated=False,
            extras_status=None,
        )

    monkeypatch.setattr(config_stage, "stage_case_config", _fake_stage)

    def _fake_run(
        cmd: list[str],
        **kwargs: Any,
    ) -> subprocess.CompletedProcess[str]:
        env_arg = kwargs.get("env")
        if isinstance(env_arg, dict):
            seen_env_pp.append(env_arg.get("PYTHONPATH", ""))
        out_idx = cmd.index("--out") + 1
        target_out = pathlib.Path(cmd[out_idx])
        if "negative_control" in str(target_out):
            return subprocess.CompletedProcess(
                cmd,
                1,
                "",
                f"error: failed to import module {mod.BROKEN_HANDLER_SPEC}",
            )
        target_out.mkdir(parents=True, exist_ok=True)
        (target_out / "LOGS").mkdir(parents=True, exist_ok=True)
        (target_out / "LOGS" / "history.data").write_text("", encoding="utf-8")
        rec = _valid_run_record({"language": "none", "handler": None})
        (target_out / "run_record.json").write_text(
            json.dumps(rec), encoding="utf-8"
        )
        report = {
            "passed": True,
            "termination_code": entry.required_termination,
            "total_steps": 1,
            "total_retries": 0,
            "numerics_mode": "strict",
            "stages": [{"inlist_name": "inlist", "model_number": 1}],
        }
        return subprocess.CompletedProcess(
            cmd,
            0,
            "fortran banner line\n" + json.dumps(report) + "\n",
            "",
        )

    monkeypatch.setattr(subprocess, "run", _fake_run)

    arts_ok = declared_artifacts.CaseArtifactsComparison(
        suite="star",
        case="make_planets",
        status="ok",
        byte_identical=True,
        total_ref_files=0,
        total_run_files=0,
        identical_files=0,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=(),
        files=(),
    )
    monkeypatch.setattr(
        mod,
        "_compare_artifacts_for_spyres_run",
        lambda *a, **kw: (arts_ok, []),
    )
    monkeypatch.setattr(
        mod,
        "_compare_shared_logs_top_level_history",
        lambda *a, **kw: (None, []),
    )

    full_ok = _hist_types.FullHistoryComparison(
        suite="star",
        case="make_planets",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="LOGS/history.data",
        identical_rows=1,
        total_ref_rows=1,
        total_run_rows=1,
        compared_rows=1,
        identical_cols=1,
        total_ref_cols=1,
        total_run_cols=1,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=(),
        parts=(),
    )
    fake_rec = _verdict_types.CaseHarnessRecord(
        suite="star",
        case="make_planets",
        reference_status=entry.reference_status,
        reference_path=entry.reference_path,
        required_termination=entry.required_termination,
        verdict="pass",
        executed=True,
        run_status="ok",
        observed_termination=entry.required_termination,
        termination_matches=True,
        steps=1,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        known_gap_issue="",
        known_gap_reason="",
        comparison=None,
        full_comparison=full_ok,
        artifacts_comparison=arts_ok,
        numerics_mode="strict",
        extras_language="none",
        extras_handler=None,
    )
    monkeypatch.setattr(
        mod._case_verdict, "evaluate_case_record", lambda *a, **kw: fake_rec
    )

    rc = mod.run_check("star", "make_planets", out_dir, repo_root=REPO_ROOT)
    assert rc == 0
    assert seen_stage["src"] == seen_stage["dst"]
    assert seen_stage["inputs_base_dir"] == seen_stage["dst"]
    assert seen_stage["dst"].name == "make_planets"
    assert seen_stage["has_hist_cols"] is True
    assert seen_env_pp
    for pp in seen_env_pp:
        parts = pp.split(":")
        assert str(REPO_ROOT / "src") in parts
        assert str(REPO_ROOT) in parts
        assert parts.index(str(REPO_ROOT / "src")) < parts.index(str(REPO_ROOT))
    assert (out_dir / "case_table.json").is_file()
    assert (out_dir / "case_table.md").is_file()
    assert (
        out_dir / "logs" / "star" / "make_planets" / "run_record.json"
    ).is_file()
    payload = json.loads((out_dir / "case_table.json").read_text("utf-8"))
    check_info = payload["spyres_run_check"]
    assert check_info["negative_control"]["passed"] is True
    assert check_info["expected_extras"] == {
        "language": "none",
        "handler": None,
    }
    assert check_info["run_record_errors"] == []
    assert check_info["artifacts_ok"] is True
    md = (out_dir / "case_table.md").read_text("utf-8")
    assert "## `spyres run` Check" in md
    assert "negative control" in md.lower()


def test_run_check_uses_mesa_dir_not_spyres_data_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case input resolution reads MESA_DIR and ignores SPYRES_DATA_DIR."""
    mod = _load_script_module()
    data_dir = tmp_path / "data"
    mesa_dir = tmp_path / "mesa_test_inputs"
    case_dir = mesa_dir / "star" / "test_suite" / "make_planets"
    case_dir.mkdir(parents=True)
    data_dir.mkdir(parents=True)
    monkeypatch.setenv("SPYRES_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MESA_DIR", str(mesa_dir))

    seen: dict[str, Any] = {}
    real_resolve = mod._resolve_case_dir

    def _capture_resolve(
        suite: str, case: str, resolved_mesa_dir: pathlib.Path | None
    ) -> pathlib.Path:
        seen["mesa_dir"] = resolved_mesa_dir
        raise FileNotFoundError(f"stop after capture: {suite}/{case}")

    monkeypatch.setattr(mod, "_resolve_case_dir", _capture_resolve)
    with pytest.raises(FileNotFoundError, match="stop after capture"):
        mod.run_check("star", "make_planets", tmp_path / "out")

    assert seen["mesa_dir"] == mesa_dir
    assert real_resolve("star", "make_planets", None) == case_dir
    monkeypatch.delenv("MESA_DIR")
    assert real_resolve("star", "make_planets", None) == case_dir


def test_resolve_handler_spec_adds_repo_root_to_sys_path(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """resolve_handler_spec inserts repo_root so tests.case_extras imports."""
    mod = _load_script_module()
    fake_repo = tmp_path / "fake_repo"
    tests_pkg = fake_repo / "tests"
    tests_pkg.mkdir(parents=True)
    (tests_pkg / "__init__.py").write_text("", encoding="utf-8")
    (tests_pkg / "case_extras.py").write_text(
        "def resolve_case_extras(suite, case_dir):\n"
        "    del suite, case_dir\n"
        "    return None\n",
        encoding="utf-8",
    )
    cdir = tmp_path / "make_planets"
    cdir.mkdir()
    monkeypatch.delitem(sys.modules, "tests.case_extras", raising=False)
    monkeypatch.delitem(sys.modules, "tests", raising=False)
    monkeypatch.setattr(
        sys, "path", [p for p in sys.path if p != str(fake_repo.resolve())]
    )

    res = mod.resolve_handler_spec(
        "star", cdir, tmp_path / "stage", repo_root=fake_repo
    )
    assert res.active is False
    assert str(fake_repo.resolve()) in sys.path


def test_build_trace_outcome_requires_explicit_per_suite_retry_key(
    tmp_path: pathlib.Path,
) -> None:
    """Passing reports require binary_retries (binary) or total_retries."""
    mod = _load_script_module()
    bin_extras = {
        "language": "python",
        "handler": "tests.case_extras.binary_extras:JdotGrCheckBinaryExtras",
    }
    outcome = mod._build_trace_outcome(
        "binary",
        "jdot_gr_check",
        {
            "passed": True,
            "termination_code": "extras_binary_check_model",
            "total_steps": 5,
            "binary_retries": 7,
        },
        work_dir=tmp_path,
        returncode=0,
        elapsed_sec=0.2,
        stdout_text="",
        stderr_text="",
        expected_extras=bin_extras,
    )
    assert outcome.retries == 7
    assert outcome.steps == 5

    # Missing binary_retries on a passing binary report raises even if
    # total_retries is present.
    with pytest.raises(KeyError, match="binary_retries"):
        mod._build_trace_outcome(
            "binary",
            "jdot_gr_check",
            {
                "passed": True,
                "termination_code": "extras_binary_check_model",
                "total_steps": 5,
                "total_retries": 3,
            },
            work_dir=tmp_path,
            returncode=0,
            elapsed_sec=0.2,
            stdout_text="",
            stderr_text="",
            expected_extras=bin_extras,
        )

    # Missing total_retries on a passing star report raises.
    with pytest.raises(KeyError, match="total_retries"):
        mod._build_trace_outcome(
            "star",
            "make_planets",
            {
                "passed": True,
                "termination_code": "max_age",
                "total_steps": 5,
            },
            work_dir=tmp_path,
            returncode=0,
            elapsed_sec=0.2,
            stdout_text="",
            stderr_text="",
            expected_extras={"language": "none", "handler": None},
        )

    # A failed run with an empty report still returns retries=0 so diagnostics
    # can be written.
    failed = mod._build_trace_outcome(
        "star",
        "make_planets",
        {},
        work_dir=tmp_path,
        returncode=1,
        elapsed_sec=0.1,
        stdout_text="",
        stderr_text="boom",
        expected_extras={"language": "none", "handler": None},
    )
    assert failed.retries == 0


def test_stage_logs_not_applicable_only_for_shared_logs_multistage_star(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_logs/ is N/A on shared-LOGS multi-stage star cases only."""
    mod = _load_script_module()
    manifest = case_manifest.load_case_manifest()
    mp = next(
        c
        for c in manifest.cases
        if c.suite == "star" and c.case == "make_planets"
    )
    rr = next(
        c
        for c in manifest.cases
        if c.suite == "star" and c.case == "rsp_RR_Lyrae"
    )
    assert mod._is_shared_logs_multistage_star_case(mp, repo_root=REPO_ROOT)
    assert not mod._is_shared_logs_multistage_star_case(rr, repo_root=REPO_ROOT)

    def _build_fixture(
        suite: str, case: str
    ) -> tuple[pathlib.Path, pathlib.Path]:
        ref_root = tmp_path / f"ref_{case}"
        ref_case = ref_root / "runs" / suite / case
        run_case = tmp_path / f"run_{case}"
        (ref_case / "LOGS").mkdir(parents=True)
        (ref_case / "stage_logs" / "part_01").mkdir(parents=True)
        (run_case / "LOGS").mkdir(parents=True)
        (ref_case / "final.mod").write_bytes(b"mod")
        (run_case / "final.mod").write_bytes(b"mod")
        (ref_case / "LOGS" / "profile1.data").write_bytes(b"prof")
        (run_case / "LOGS" / "profile1.data").write_bytes(b"prof")
        (ref_case / "stage_logs" / "part_01" / "profile1.data").write_bytes(
            b"stage-prof"
        )
        return ref_root, run_case

    mp_ref, mp_run = _build_fixture("star", "make_planets")
    mp_comp, mp_na = mod._compare_artifacts_for_spyres_run(
        "star",
        "make_planets",
        [mp_ref],
        mp_run,
        shared_logs_multistage=True,
        ignored_header_keys=(),
        masks=(),
    )
    assert mp_comp.ok is True
    assert mp_comp.missing_run_files == 0
    assert mp_comp.identical_files == 2
    assert mp_na == ["stage_logs/part_01/profile1.data"]

    rr_ref, rr_run = _build_fixture("star", "rsp_RR_Lyrae")
    rr_comp, rr_na = mod._compare_artifacts_for_spyres_run(
        "star",
        "rsp_RR_Lyrae",
        [rr_ref],
        rr_run,
        shared_logs_multistage=False,
        ignored_header_keys=(),
        masks=(),
    )
    assert rr_comp.ok is False
    assert rr_comp.missing_run_files == 1
    assert rr_na == []

    # Shared-LOGS top-level history helper omits stage_logs/ from ref_view and
    # reports stage_logs/ files as N/A.
    hist_txt = "1 2\nmodel_number star_age\n1 0.0\n"
    (
        mp_ref / "runs" / "star" / "make_planets" / "LOGS" / "history.data"
    ).write_text(hist_txt, encoding="utf-8")
    (mp_run / "LOGS" / "history.data").write_text(hist_txt, encoding="utf-8")
    (
        mp_ref
        / "runs"
        / "star"
        / "make_planets"
        / "stage_logs"
        / "part_01"
        / "history.data"
    ).write_text(hist_txt, encoding="utf-8")
    seen_ref_view: dict[str, Any] = {}

    def _fake_compare_case_runs(
        ref_view: pathlib.Path,
        run_dir: pathlib.Path,
        **kwargs: Any,
    ) -> _hist_types.FullHistoryComparison:
        seen_ref_view["children"] = sorted(p.name for p in ref_view.iterdir())
        seen_ref_view["has_stage_logs"] = (ref_view / "stage_logs").exists()
        seen_ref_view["has_logs_hist"] = (
            ref_view / "LOGS" / "history.data"
        ).is_file()
        seen_ref_view["run_dir"] = run_dir
        seen_ref_view["exact_row_match"] = kwargs.get("exact_row_match")
        return _hist_types.FullHistoryComparison(
            suite="star",
            case="make_planets",
            status="bit_identical",
            bit_identical=True,
            byte_identical=True,
            judged_part="LOGS/history.data",
            identical_rows=1,
            total_ref_rows=1,
            total_run_rows=1,
            compared_rows=1,
            identical_cols=1,
            total_ref_cols=1,
            total_run_cols=1,
            columns_only_in_ref=(),
            columns_only_in_run=(),
            first_diff=None,
            max_abs_diff_per_col={},
            max_rel_diff_per_col={},
            max_ulp_diff_per_col={},
            differing_columns=(),
            parts=(),
        )

    monkeypatch.setattr(
        mod._hist_case_diff, "compare_case_runs", _fake_compare_case_runs
    )
    full_cmp, na_hist = mod._compare_shared_logs_top_level_history(
        mp,
        mp_ref,
        mp_run,
        tmp_path / "stage_view",
        shared_logs_multistage=True,
    )
    assert full_cmp is not None
    assert full_cmp.bit_identical is True
    assert seen_ref_view["has_stage_logs"] is False
    assert seen_ref_view["has_logs_hist"] is True
    assert "stage_logs" not in seen_ref_view["children"]
    assert seen_ref_view["exact_row_match"] is True
    assert na_hist == [
        "stage_logs/part_01/history.data",
        "stage_logs/part_01/profile1.data",
    ]
    md = mod._render_check_markdown(
        "# Base\n",
        neg_ctrl={"passed": True, "returncode": 1},
        expected_extras={"language": "none", "handler": None},
        run_record_errors=[],
        run_record_path=None,
        not_applicable_stage_logs=na_hist,
    )
    assert "Not-applicable `stage_logs/` entries" in md
    assert "stage_logs/part_01/history.data" in md
