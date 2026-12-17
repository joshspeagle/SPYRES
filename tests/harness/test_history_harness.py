# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and smoke integration tests for the upstream MESA history harness."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pathlib
import subprocess
import time
from typing import Any

import numpy as np
import pytest

from spyres import _rust, cli
from spyres.testing.compare import history_compare, history_types
from spyres.testing.compare.history import types as fhc_types
from spyres.testing.harness import (
    _case_verdict,
    _reference_paths,
    _step_gate,
    _verdict_types,
    baseline_regression,
    case_manifest,
    harness_runner,
    report_inventory,
    report_json,
    report_markdown,
    report_sections,
    runner_paths,
)
from spyres.testing.harness.cli import common as cli_common
from spyres.testing.harness.cli import trace as cli_trace

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def test_case_manifest_covers_all_106_mesa_26_4_1_cases_and_known_gaps() -> (
    None
):
    """Manifest must cover 90 star, 8 binary, and 8 astero cases cleanly."""
    manifest = case_manifest.load_case_manifest()
    gaps = case_manifest.load_known_gaps()

    assert manifest.mesa_release == "26.4.1"
    assert manifest.zenodo_record == "19722306"
    assert len(manifest.cases) == 106

    by_suite = {
        s: [c for c in manifest.cases if c.suite == s]
        for s in case_manifest.VALID_SUITES
    }
    assert len(by_suite["star"]) == 90
    assert len(by_suite["binary"]) == 8
    assert len(by_suite["astero"]) == 8

    n_interim = sum(
        1 for c in manifest.cases if c.reference_status == "interim_0b2e6bb"
    )
    n_none = sum(
        1 for c in manifest.cases if c.reference_status == "no_reference_yet"
    )
    n_art = sum(
        1
        for c in manifest.cases
        if c.reference_status == "mesa_26_4_1_artifact"
    )
    n_26 = sum(1 for c in manifest.cases if c.reference_status == "mesa_26_4_1")
    assert (n_26, n_art, n_interim, n_none) == (105, 1, 0, 0)

    by_key = manifest.by_key()
    assert (
        by_key[("star", "1.3M_ms_high_Z")].required_termination
        == "log_L_upper_limit"
    )
    assert {
        k for k, v in gaps.items() if v.gap_kind != "photo_restart"
    } == set()
    assert set(gaps) == {
        ("star", "ccsn_IIp"),
        ("star", "ppisn"),
        ("star", "wd_acc_small_dm"),
    }
    assert all(
        spec.gap_kind == "photo_restart" and spec.issue == "#1904"
        for spec in gaps.values()
    )

    root = case_manifest.repo_root()
    for entry in manifest.cases:
        if entry.reference_status == "mesa_26_4_1_artifact":
            assert entry.artifact is not None
            assert entry.reference_path == entry.artifact.reference
            assert (root / entry.reference_path).is_file()
            if entry.artifact.stdout_reference:
                assert (root / entry.artifact.stdout_reference).is_file()
        elif entry.reference_status != "no_reference_yet":
            ref_file = _reference_paths.resolve_reference_history_path(
                entry.reference_path, root_dir=root
            )
            assert ref_file.is_file()
            ref_tbl = history_types.load_history_file(ref_file)
            assert ref_tbl.mesa_version_number == "r26.4.1"

    for key, spec in gaps.items():
        assert key in by_key
        assert spec.issue.startswith("#")


def test_generated_baseline_case_table_matches_committed_file() -> None:
    """Committed notes/audit/case_table.md must match script output exactly."""
    assert cli.main(["harness", "table", "--check"]) == 0
    manifest, gaps, records = (
        report_inventory.build_manifest_inventory_records()
    )
    summary = report_json.summarize_records(manifest, records, gaps)
    assert summary["executed_cases"] == summary["total_cases"]
    assert summary["undeclared_failures"] == []
    assert summary["stale_known_gaps"] == []


def test_compare_histories_detects_first_diverging_step_and_late_spikes(
    tmp_path: pathlib.Path,
) -> None:
    """Comparator detects diverging steps, late spikes, and span truncation."""
    ref_tsv = tmp_path / "ref.tsv"
    run_log = tmp_path / "history.data"

    ref_tsv.write_text(
        "# test reference\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\tlog_R\n"
        "1\t0.0\t0.00\t3.76\t0.00\n"
        "2\t1.0e7\t0.10\t3.77\t0.02\n"
        "3\t1.99999e7\t0.20\t3.78\t0.04\n"
        "4\t2.0e7\t0.30\t3.79\t0.06\n",
        encoding="utf-8",
    )
    run_log.write_text(
        "  1  2\n"
        "  version_number  compiler\n"
        '  "r26.4.1"  "rustc"\n'
        "\n"
        "  1  2  3  4  5\n"
        "  model_number  star_age  log_L  log_Teff  log_R\n"
        "  10  0.0        0.00   3.760  0.00\n"
        "  15  1.5e7      9.99   3.760  0.00\n"
        "  12  1.0e7      0.10   3.770  0.02\n"
        "  30  1.99999e7  1.50   3.780  1.20-105\n"
        "  31  1.99999e7  1.60   3.780  0.04\n"
        "  40  2.0e7      0.31   3.790  0.06\n",
        encoding="utf-8",
    )

    ref_tbl = history_types.load_history_file(ref_tsv)
    run_tbl = history_types.load_history_file(run_log)
    # Row model_number=15 before 12 must be scrubbed as a restart backup.
    assert run_tbl.num_rows == 5
    parsed_rust = _rust.mesa_read_log_file(str(run_log))
    assert int(parsed_rust["num_rows"]) == 6

    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="synthetic",
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.02, "log_L": 0.02},
        track_tolerances={"log_L": 0.10, "log_Teff": 0.01},
    )
    # Constant-x plateau self-comparison must have zero divergence.
    self_comp = history_compare.compare_histories(run_tbl, run_tbl, spec)
    assert self_comp.within_final_tolerances
    assert self_comp.within_track_tolerances
    assert self_comp.first_diverging_step is None

    # Late narrow spike at 1.99999e7 (between linspace points) must fail!
    comp = history_compare.compare_histories(ref_tbl, run_tbl, spec)
    assert comp.within_final_tolerances
    assert not comp.within_track_tolerances
    assert comp.failed_track_columns == ("log_L",)
    assert comp.first_diverging_step == 30

    # Truncated prefix covering only [1.99e7, 2.0e7] must fail span coverage.
    trunc_tsv = tmp_path / "trunc.tsv"
    trunc_tsv.write_text(
        "# truncated\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\tlog_R\n"
        "1\t1.99e7\t0.20\t3.78\t0.04\n"
        "2\t2.0e7\t0.30\t3.79\t0.06\n",
        encoding="utf-8",
    )
    trunc_comp = history_compare.compare_histories(
        ref_tbl, history_types.load_history_file(trunc_tsv), spec
    )
    assert not trunc_comp.within_track_tolerances

    # NaN / -1e99 sentinels must fail tolerances and serialize safely to JSON.
    sentinel_tsv = tmp_path / "sentinel.tsv"
    sentinel_tsv.write_text(
        "# sentinel\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\tlog_R\n"
        "1\t0.0\t0.00\t3.76\t0.00\n"
        "2\t2.0e7\t-1.0e99\tNaN\t0.06\n",
        encoding="utf-8",
    )
    bad_comp = history_compare.compare_histories(
        ref_tbl, history_types.load_history_file(sentinel_tsv), spec
    )
    assert not bad_comp.within_final_tolerances
    assert not bad_comp.within_track_tolerances
    json_str = json.dumps(
        history_types.comparison_to_dict(bad_comp), allow_nan=False
    )
    assert "NaN" not in json_str


def test_governance_verdict_semantics_and_negative_gate_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Positive and negative verdicts, missing refs, and --gate obey #145."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo"): (2,)},
    )
    ref_file = tmp_path / "ref.tsv"
    run_file = tmp_path / "run.tsv"
    bad_file = tmp_path / "bad.tsv"
    ref_text = (
        "# test\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\n"
        "1\t1.0e6\t0.0\t3.76\n"
        "2\t2.0e6\t0.1\t3.77\n"
    )
    ref_file.write_text(ref_text, encoding="utf-8")
    run_file.write_text(ref_text, encoding="utf-8")
    bad_file.write_text(
        "# bad\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\n"
        "1\t1.0e6\t0.0\t3.76\n"
        "2\t2.0e6\t0.9\t3.77\n",
        encoding="utf-8",
    )

    ok_out = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="xa_central_lower_limit(h1)",
        steps=2,
        stage_steps=(2,),
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.2,
        history_path=run_file,
        numerics_mode="strict",
    )
    err_out = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="error",
        termination_code="",
        steps=1,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.2,
        history_path=run_file,
        error_message="solver failed",
        numerics_mode="strict",
    )
    bad_tol_out = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="xa_central_lower_limit(h1)",
        steps=2,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.2,
        history_path=bad_file,
        numerics_mode="strict",
    )

    base_kw: dict[str, Any] = {
        "suite": "star",
        "case": "demo",
        "required_termination": "xa_central_lower_limit",
        "independent_var": "star_age",
        "final_tolerances": {"log_L": 0.02},
        "track_tolerances": {"log_L": 0.10},
    }
    no_ref = case_manifest.CaseManifestEntry(
        reference_status="no_reference_yet", reference_path="", **base_kw
    )
    assert (
        _case_verdict.evaluate_case_record(
            no_ref, {}, ok_out, root_dir=tmp_path
        ).verdict
        == "no reference yet"
    )
    assert (
        _case_verdict.evaluate_case_record(
            no_ref, {}, ok_out, max_steps=2, root_dir=tmp_path
        ).verdict
        == "smoke: 2 steps"
    )

    scaff = case_manifest.CaseManifestEntry(
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
        uses_pulsation_scaffolding=True,
        scaffolding_issue="#170",
        **base_kw,
    )
    assert (
        _case_verdict.evaluate_case_record(
            scaff, {}, ok_out, root_dir=tmp_path
        ).verdict
        == "scaffolding (#170)"
    )
    # Crashed scaffolding case without a known gap MUST fail undeclared!
    scaff_crash = _case_verdict.evaluate_case_record(
        scaff, {}, err_out, root_dir=tmp_path
    )
    assert scaff_crash.verdict == "fail (undeclared)"
    assert scaff_crash.is_undeclared_failure

    mesa_spec = case_manifest.CaseManifestEntry(
        reference_status="mesa_26_4_1", reference_path="ref.tsv", **base_kw
    )
    assert (
        _case_verdict.evaluate_case_record(
            mesa_spec, {}, ok_out, root_dir=tmp_path
        ).verdict
        == "pass (history only)"
    )
    rec_fail = _case_verdict.evaluate_case_record(
        mesa_spec, {}, bad_tol_out, root_dir=tmp_path
    )
    assert rec_fail.verdict == "fail (undeclared)"
    assert rec_fail.is_undeclared_failure

    gaps = {
        ("star", "demo"): case_manifest.KnownGapSpec(
            suite="star", case="demo", issue="#152", reason="known divergence"
        )
    }
    rec_gap = _case_verdict.evaluate_case_record(
        mesa_spec, gaps, bad_tol_out, root_dir=tmp_path
    )
    assert rec_gap.verdict == "declared gap (#152)"
    assert not rec_gap.is_undeclared_failure

    rec_stale = _case_verdict.evaluate_case_record(
        mesa_spec, gaps, ok_out, root_dir=tmp_path
    )
    assert rec_stale.is_stale_known_gap

    # Missing reference file must raise FileNotFoundError loudly.
    missing_spec = case_manifest.CaseManifestEntry(
        reference_status="mesa_26_4_1",
        reference_path="does_not_exist.tsv",
        **base_kw,
    )
    with pytest.raises(FileNotFoundError):
        _case_verdict.evaluate_case_record(
            missing_spec, gaps, ok_out, root_dir=tmp_path
        )


def test_diagnostic_run_never_passes_and_is_labelled(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run that ignored unsupported controls can never be a pass (#147)."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo"): (2,)},
    )
    ref_file = tmp_path / "ref.tsv"
    text = (
        "# test\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\n"
        "1\t1.0e6\t0.0\t3.76\n"
        "2\t2.0e6\t0.1\t3.77\n"
    )
    ref_file.write_text(text, encoding="utf-8")
    run_file = tmp_path / "run.tsv"
    run_file.write_text(text, encoding="utf-8")
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo",
        required_termination="xa_central_lower_limit",
        independent_var="star_age",
        final_tolerances={"log_L": 0.02},
        track_tolerances={"log_L": 0.10},
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
    )
    rejection = (
        'invalid star input: control "<inlist>" at line 1: unsupported '
        "control(s) (3): &controls::a, &controls::b, &star_job::c (pass "
        "--allow-unsupported-controls / allow_unsupported_controls=true to "
        "opt out)"
    )
    assert _verdict_types.is_unsupported_controls_rejection(rejection)
    assert _verdict_types.count_unsupported_controls(rejection) == 3
    with_section = (
        "unsupported upstream namelist section(s): &colors, &stella; "
        "unsupported control(s) (25 total, showing first 20): ..."
    )
    assert _verdict_types.count_unsupported_controls(with_section) == 27
    # Unknown or misspelled keys fail with or without the opt-out, so a
    # diagnostic rerun must not be attempted for them.
    assert not _verdict_types.is_unsupported_controls_rejection(
        "unknown/misspelled control(s) (1): &controls::typo; "
        "unsupported control(s) (2): &controls::a, &controls::b"
    )
    assert not _verdict_types.is_unsupported_controls_rejection("solver died")

    identical = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="xa_central_lower_limit(h1)",
        steps=2,
        stage_steps=(2,),
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.2,
        history_path=run_file,
        numerics_mode="strict",
    )
    # The same history from a strict run passes.
    assert (
        _case_verdict.evaluate_case_record(
            spec, {}, identical, root_dir=tmp_path
        ).verdict
        == "pass (history only)"
    )
    diag = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="xa_central_lower_limit(h1)",
        steps=2,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.2,
        history_path=run_file,
        controls_ignored=True,
        n_controls_ignored=3,
        strict_rejection=rejection,
        numerics_mode="strict",
    )
    rec_undeclared = _case_verdict.evaluate_case_record(
        spec, {}, diag, root_dir=tmp_path
    )
    assert rec_undeclared.verdict == "fail (undeclared)"
    assert rec_undeclared.is_undeclared_failure
    assert rec_undeclared.run_mode == "diagnostic (3 controls ignored)"
    gaps = {
        ("star", "demo"): case_manifest.KnownGapSpec(
            suite="star", case="demo", issue="#152", reason="demo gap"
        )
    }
    rec_gap = _case_verdict.evaluate_case_record(
        spec, gaps, diag, root_dir=tmp_path
    )
    assert rec_gap.verdict == "declared gap (#152)"
    assert not rec_gap.is_stale_known_gap
    assert rec_gap.comparison is not None
    assert rec_gap.comparison.within_track_tolerances
    assert (
        _case_verdict.evaluate_case_record(
            spec, gaps, diag, max_steps=2, root_dir=tmp_path
        ).verdict
        == "smoke: 2 steps (controls ignored)"
    )

    # The stored record round-trips through the baseline JSON form.
    as_dict = report_json.record_to_dict(rec_gap)
    assert as_dict["controls_ignored"] is True
    assert as_dict["n_controls_ignored"] == 3
    assert as_dict["strict_rejection"] == rejection

    # run_case_with_diagnostic reruns only on a strict control rejection,
    # forwarding respect_intervals=True by default so strict harness runs match
    # MESA's history_interval row cadence.
    calls: list[tuple[bool, bool]] = []

    def fake_run(
        suite: str,
        case_dir: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: Any,
    ) -> _verdict_types.TraceRunOutcome:
        allow = bool(kwargs["allow_unsupported_controls"])
        calls.append((allow, bool(kwargs["respect_intervals"])))
        if allow:
            return identical
        return _verdict_types.TraceRunOutcome(
            suite=suite,
            case=case_dir.name,
            status="error",
            termination_code="",
            steps=0,
            retries=0,
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            history_path=None,
            error_message=rejection,
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_run)
    out = harness_runner.run_case_with_diagnostic(
        "star", tmp_path / "demo", tmp_path / "out"
    )
    assert calls == [(False, True), (True, True)]
    assert out.controls_ignored
    assert out.n_controls_ignored == 3
    assert out.strict_rejection == rejection

    calls.clear()

    def fake_other_error(
        suite: str,
        case_dir: pathlib.Path,
        out_target: pathlib.Path,
        **kwargs: Any,
    ) -> _verdict_types.TraceRunOutcome:
        calls.append(
            (
                bool(kwargs["allow_unsupported_controls"]),
                bool(kwargs["respect_intervals"]),
            )
        )
        return _verdict_types.TraceRunOutcome(
            suite=suite,
            case=case_dir.name,
            status="error",
            termination_code="",
            steps=4,
            retries=0,
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            history_path=None,
            error_message="solver failed to converge",
            numerics_mode="strict",
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_other_error)
    out_err = harness_runner.run_case_with_diagnostic(
        "star", tmp_path / "demo", tmp_path / "out"
    )
    assert calls == [(False, True)]
    assert not out_err.controls_ignored


def test_guarded_subprocess_worker_and_timeout_partial_history_recovery(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Guarded subprocess passes PYTHONPATH and recovers partial logs."""
    ok_dir = tmp_path / "guarded_ok"
    cdir = runner_paths.resolve_case_dir("star", "wd_cool_0.6M")
    out_ok = harness_runner.run_traced_case(
        "star",
        cdir,
        ok_dir,
        max_steps=2,
        timeout_sec=60.0,
        max_rss_gb=6.0,
        # Exercises process guards and log streaming only; the real case sets
        # controls that are not ported yet (declared gap), so the documented
        # exploratory opt-out is used and no parity is claimed.
        allow_unsupported_controls=True,
    )
    assert out_ok.status == "ok"
    assert out_ok.steps == 2
    assert out_ok.history_path is not None and out_ok.history_path.is_file()

    # Simulate a slow worker flushing 2 rows to LOGS/history.data then hanging,
    # verifying SIGKILL timeout cleanup and partial-track recovery.
    real_popen = subprocess.Popen

    def slow_flushing_popen(cmd: list[str], **kwargs: Any) -> Any:
        out_root = pathlib.Path(cmd[6])
        logs_d = out_root / "LOGS"
        logs_d.mkdir(parents=True, exist_ok=True)
        (logs_d / "history.data").write_text(
            '  1\n  version_number\n  "r26.4.1"\n\n  1  2\n'
            "  model_number  star_age\n  1  100.0\n  2  200.0\n",
            encoding="utf-8",
        )
        return real_popen(
            [cmd[0], "-c", "import time; time.sleep(10)"],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", slow_flushing_popen)
    t0 = time.monotonic()
    out_to = harness_runner.run_traced_case(
        "star",
        cdir,
        tmp_path / "guarded_timeout",
        timeout_sec=0.15,
    )
    assert time.monotonic() - t0 < 3.0
    assert out_to.status == "timeout"
    assert out_to.steps == 2
    assert out_to.history_path is not None


def test_spyres_trace_and_harness_run_cli_smoke(
    tmp_path: pathlib.Path,
) -> None:
    """CLI trace and harness run subcommands stream logs and enforce --gate."""
    star_out = tmp_path / "star_out"
    assert (
        cli.main(
            [
                "trace",
                "star",
                "wd_cool_0.6M",
                "--out",
                str(star_out),
                "--max-steps",
                "2",
                "--allow-unsupported-controls",
            ]
        )
        == 0
    )
    star_hist = star_out / "LOGS" / "history.data"
    assert int(_rust.mesa_read_log_file(str(star_hist))["num_rows"]) == 2

    bin_out = tmp_path / "bin_out"
    assert (
        cli.main(
            [
                "trace",
                "binary",
                "jdot_gr_check",
                "--out",
                str(bin_out),
                "--max-steps",
                "2",
                "--allow-unsupported-controls",
            ]
        )
        == 0
    )
    assert (bin_out / "binary_history.data").is_file()

    ast_out = tmp_path / "ast_out"
    assert (
        cli.main(
            [
                "trace",
                "astero",
                "surface_effects",
                "--out",
                str(ast_out),
                "--max-steps",
                "1",
                "--allow-unsupported-controls",
            ]
        )
        == 0
    )
    assert (ast_out / "LOGS" / "history.data").is_file()
    # `freqs.dat` is written into staged `state["case_dir"]` by
    # `SurfaceEffectsExtras` (`#569`), never into the `--out` directory.
    assert not (ast_out / "freqs.dat").exists()

    # Smoke harness run writes Markdown + JSON with full 106-case counts.
    # `1.3M_ms_high_Z` is a `pr_ci = true` strict MESA `26.4.1` case that
    # loads a saved model directly instead of running `starspots`'s pre-MS
    # relaxation, so two steps complete in ~6 s vs ~50 s with zero ignored
    # controls and zero weakened assertions.
    md_out = tmp_path / "smoke_table.md"
    js_out = tmp_path / "smoke_table.json"
    rc_h = cli.main(
        [
            "harness",
            "run",
            "--cases",
            "1.3M_ms_high_Z",
            "--max-steps",
            "2",
            "--timeout-sec",
            "60",
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(js_out),
            "--gate",
        ]
    )
    assert rc_h == 0
    payload = json.loads(js_out.read_text(encoding="utf-8"))
    assert payload["summary"]["total_cases"] == 106
    assert payload["summary"]["selected_cases"] == 1
    smoke_case = payload["cases"][0]
    assert smoke_case["verdict"] == "smoke: 2 steps"
    assert smoke_case["controls_ignored"] is False
    assert smoke_case["n_controls_ignored"] == 0
    assert not smoke_case["strict_rejection"]
    assert payload["summary"]["diagnostic_cases"] == 0
    assert payload["summary"]["strict_validated_cases"] == 1

    # Undeclared failure under --gate must return exit code 1. `timing` is
    # the shortest uncapped star case (50 steps); the reference below is
    # deliberately wrong, so the run fails on termination and history.
    custom_manifest = tmp_path / "custom_manifest.toml"
    custom_gaps = tmp_path / "empty_gaps.toml"
    (tmp_path / "ref_fail.tsv").write_text(
        "# ref\nmodel_number\tstar_age\tlog_L\n1\t1.0e9\t5.0\n2\t2.0e9\t6.0\n",
        encoding="utf-8",
    )
    custom_manifest.write_text(
        '[metadata]\nmesa_release = "26.4.1"\nzenodo_record = "19722306"\n'
        '[defaults.star]\nindependent_var = "star_age"\n'
        "[defaults.star.final_tolerances]\nlog_L = 0.01\n"
        "[defaults.star.track_tolerances]\nlog_L = 0.01\n"
        '[[cases]]\nsuite = "star"\ncase = "timing"\n'
        'reference_status = "mesa_26_4_1"\nreference_path = "ref_fail.tsv"\n'
        'required_termination = "max_age"\n',
        encoding="utf-8",
    )
    custom_gaps.write_text("gaps = []\n", encoding="utf-8")
    rc_fail = cli.main(
        [
            "harness",
            "run",
            "--manifest",
            str(custom_manifest),
            "--known-gaps",
            str(custom_gaps),
            "--cases",
            "timing",
            "--gate",
        ]
    )
    assert rc_fail == 1

    # Fast mode must never be accepted under --gate (#165).
    rc_fast_gate = cli.main(
        [
            "harness",
            "run",
            "--cases",
            "wd_cool_0.6M",
            "--max-steps",
            "1",
            "--numerics-mode",
            "fast",
            "--gate",
        ]
    )
    assert rc_fast_gate == 1


def test_comparison_json_roundtrip_preserves_nan_and_signed_infinity() -> None:
    """JSON serialization must keep NaN, +inf, and -inf distinct."""
    import math

    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=4,
        run_rows=4,
        overlap_min=0.0,
        overlap_max=10.0,
        final_diffs={
            "star_age": 0.0,
            "rel_star_age": float("nan"),
            "log_L": float("inf"),
            "log_Teff": float("-inf"),
        },
        within_final_tolerances=False,
        failed_final_columns=("rel_star_age", "log_L", "log_Teff"),
        track_deviations=(
            history_types.TrackDeviation(
                column="log_L",
                max_abs_diff=float("inf"),
                median_abs_diff=float("nan"),
                x_at_max=0.0,
                tolerance=0.005,
                within_tolerance=False,
            ),
        ),
        within_track_tolerances=False,
        failed_track_columns=("log_L",),
        first_diverging_step=1,
        first_diverging_x=0.0,
        ref_span=10.0,
    )
    dumped = json.dumps(history_types.comparison_to_dict(comp), allow_nan=False)
    restored = history_types.comparison_from_dict(json.loads(dumped))
    assert math.isnan(restored.final_diffs["rel_star_age"])
    assert math.isinf(restored.final_diffs["log_L"])
    assert restored.final_diffs["log_L"] > 0.0
    assert math.isinf(restored.final_diffs["log_Teff"])
    assert restored.final_diffs["log_Teff"] < 0.0
    assert math.isnan(restored.track_deviations[0].median_abs_diff)


def test_precomputed_comparison_re_evaluates_updated_manifest_tolerances() -> (
    None
):
    """Tightening tolerances on precomputed comparisons flips verdict."""
    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=100.0,
        final_diffs={"star_age": 0.0, "rel_star_age": 0.0, "log_L": 0.002},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(
            history_types.TrackDeviation(
                column="log_L",
                max_abs_diff=0.003,
                median_abs_diff=0.001,
                x_at_max=50.0,
                tolerance=0.01,
                within_tolerance=True,
            ),
        ),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=100.0,
    )
    tight_spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="1.3M_ms_high_Z",
        reference_status="mesa_26_4_1",
        reference_path="dummy.data",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.001, "log_L": 0.001},
        track_tolerances={"log_L": 0.002},
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="1.3M_ms_high_Z",
        status="ok",
        termination_code="max_age",
        steps=10,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        history_path=None,
        numerics_mode="strict",
    )
    rec = _case_verdict.evaluate_case_record(
        tight_spec, {}, outcome, precomputed_comparison=comp
    )
    assert rec.verdict == "fail (undeclared)"
    assert rec.is_undeclared_failure is True
    assert rec.comparison is not None
    assert rec.comparison.failed_final_columns == ("log_L",)
    assert rec.comparison.failed_track_columns == ("log_L",)


def test_library_extras_flag_prevents_pass_verdict_until_148_lands(
    tmp_path: pathlib.Path,
) -> None:
    """Cases with uses_library_extras=True emit declared gap (#148)."""
    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=10.0,
        final_diffs={"star_age": 0.0, "rel_star_age": 0.0, "log_L": 0.0},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=10.0,
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="rsp_BLAP",
        reference_status="mesa_26_4_1",
        reference_path="dummy.data",
        required_termination="extras_finish_step",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.001, "log_L": 0.001},
        track_tolerances={"log_L": 0.005},
        uses_library_extras=True,
        library_extras_issue="#148",
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="rsp_BLAP",
        status="ok",
        termination_code="extras_finish_step",
        steps=7318,
        retries=0,
        wall_time_sec=1.0,
        peak_rss_gb=0.2,
        history_path=None,
        numerics_mode="strict",
    )
    rec_undecl = _case_verdict.evaluate_case_record(
        spec, {}, outcome, precomputed_comparison=comp
    )
    assert rec_undecl.verdict == "fail (undeclared)"
    assert rec_undecl.is_undeclared_failure is True

    gap = case_manifest.KnownGapSpec(
        suite="star",
        case="rsp_BLAP",
        issue="#152",
        reason="Step retry divergence (#152).",
    )
    rec_decl = _case_verdict.evaluate_case_record(
        spec, {("star", "rsp_BLAP"): gap}, outcome, precomputed_comparison=comp
    )
    assert rec_decl.verdict == "declared gap (#152)"
    assert rec_decl.is_undeclared_failure is False
    assert rec_decl.is_stale_known_gap is False

    with pytest.raises(FileNotFoundError, match="missing baseline JSON"):
        report_inventory.build_manifest_inventory_records(
            baseline_json_path=tmp_path / "nonexistent_baseline.json"
        )


def test_harness_gate_rejects_fast_mode_from_flag_env_and_process_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`spyres harness run --gate` rejects fast mode via CLI, env, or API."""
    from spyres import _dispatch

    assert (
        cli.main(["harness", "run", "--gate", "--numerics-mode", "fast"]) == 1
    )

    monkeypatch.setenv("SPYRES_NUMERICS_MODE", "fast")
    assert cli.main(["harness", "run", "--gate"]) == 1
    monkeypatch.delenv("SPYRES_NUMERICS_MODE", raising=False)

    with _dispatch.numerics_mode_context("fast"):
        assert cli.main(["harness", "run", "--gate"]) == 1


def test_check_strict_determinism_rejects_same_arch_duplicates_and_bad_records(
    tmp_path: pathlib.Path,
) -> None:
    """`check_strict_determinism.py` enforces distinct x86_64+aarch64 JSONs."""
    import importlib.util
    import os
    import sys

    # Verify invalid SPYRES_NUMERICS_MODE raises ValueError cleanly on import.
    env = dict(os.environ, SPYRES_NUMERICS_MODE="bogus_mode")
    proc = subprocess.run(
        [sys.executable, "-c", "import spyres"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "ValueError" in proc.stderr
    assert "bogus_mode" in proc.stderr

    script_path = (
        case_manifest.repo_root() / "scripts" / "check_strict_determinism.py"
    )
    spec = importlib.util.spec_from_file_location(
        "check_strict_determinism", script_path
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    valid_sha = "a" * 64
    base_rec = {
        "os": "Linux",
        "arch": "x86_64",
        "numerics_mode": "strict",
        "math_vector_count": 474_062,
        "math_vectors_sha256": valid_sha,
        "evolution_suite": "star",
        "evolution_case": "1.3M_ms_high_Z",
        "evolution_max_steps": 5,
        "history_bytes": 4096,
        "history_1t_sha256": valid_sha,
        "history_4t_sha256": valid_sha,
        "thread_1_vs_4_byte_identical": True,
    }
    p_x86 = tmp_path / "x86_64.json"
    p_x86_dup = tmp_path / "x86_64_b.json"
    p_arm = tmp_path / "aarch64.json"
    p_bad = tmp_path / "bad.json"

    p_x86.write_text(json.dumps(base_rec), encoding="utf-8")
    p_x86_dup.write_text(json.dumps(base_rec), encoding="utf-8")
    arm_rec = dict(base_rec, os="Darwin", arch="arm64")
    p_arm.write_text(json.dumps(arm_rec), encoding="utf-8")
    bad_rec = dict(arm_rec, numerics_mode="fast")
    p_bad.write_text(json.dumps(bad_rec), encoding="utf-8")

    # Duplicate path must fail even with --allow-same-arch.
    assert (
        mod.main(["--compare", str(p_x86), str(p_x86), "--allow-same-arch"])
        == 1
    )
    # Two x86_64 files without --allow-same-arch must fail.
    assert mod.main(["--compare", str(p_x86), str(p_x86_dup)]) == 1
    # With --allow-same-arch, two distinct identical x86_64 records pass.
    assert (
        mod.main(["--compare", str(p_x86), str(p_x86_dup), "--allow-same-arch"])
        == 0
    )
    # Distinct x86_64 + arm64 records pass without --allow-same-arch.
    assert mod.main(["--compare", str(p_x86), str(p_arm)]) == 0
    # Non-strict record must fail.
    assert mod.main(["--compare", str(p_x86), str(p_bad)]) == 1


def test_baseline_regressions_flag_cases_that_get_worse() -> None:
    """A declared gap that stops evolving is reported (``#143``)."""
    _, _, base = report_inventory.build_manifest_inventory_records()
    by_key = {(r.suite, r.case): r for r in base}
    ok = by_key[("star", "1.3M_ms_high_Z")]
    assert ok.executed
    assert ok.steps > 0
    assert ok.termination_matches

    find = baseline_regression.find_baseline_regressions
    assert find([ok], base) == []

    stopped = dataclasses.replace(
        ok, steps=0, run_status="error", termination_matches=False
    )
    (reg,) = find([stopped], base)
    assert reg.kind == "stopped taking steps"
    assert reg.label.startswith("star/1.3M_ms_high_Z: stopped taking steps")

    lost = dataclasses.replace(
        ok, termination_matches=False, observed_termination="max_age"
    )
    (reg,) = find([lost], base)
    assert reg.kind == "lost upstream termination"
    assert "max_age" in reg.detail

    # A run cut off by its budget is inconclusive, not a regression.
    cut_off = dataclasses.replace(
        ok, run_status="timeout", termination_matches=False
    )
    assert find([cut_off], base) == []

    within = [
        r
        for r in base
        if r.comparison is not None
        and r.comparison.within_final_tolerances
        and r.comparison.within_track_tolerances
    ]
    if within:
        outside = dataclasses.replace(within[0], comparison=None)
        (reg,) = find([outside], base)
        assert reg.kind == "left tolerance"

    merged = baseline_regression.merge_records_into_baseline([lost], base)
    assert len(merged) == len(base)
    assert merged[base.index(ok)] is lost
    assert sum(1 for m, b in zip(merged, base, strict=True) if m is not b) == 1


def test_unported_extras_never_count_as_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A case whose upstream extras logic is not executed cannot pass."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo"): (10,)},
    )
    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=10.0,
        final_diffs={"star_age": 0.0, "rel_star_age": 0.0, "log_L": 0.0},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=10.0,
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="max_age",
        steps=10,
        stage_steps=(10,),
        retries=0,
        wall_time_sec=1.0,
        peak_rss_gb=0.2,
        history_path=None,
        numerics_mode="strict",
    )

    full_comp = fhc_types.FullHistoryComparison(
        suite="star",
        case="demo",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="history.data",
        identical_rows=10,
        total_ref_rows=10,
        total_run_rows=10,
        compared_rows=10,
        identical_cols=3,
        total_ref_cols=3,
        total_run_cols=3,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={"log_L": 0.0},
        max_rel_diff_per_col={"log_L": 0.0},
        max_ulp_diff_per_col={"log_L": 0},
        differing_columns=(),
        parts=(),
    )

    def _verdict(status: str) -> str:
        spec = case_manifest.CaseManifestEntry(
            suite="star",
            case="demo",
            reference_status="mesa_26_4_1",
            reference_path="dummy.data",
            required_termination="max_age",
            independent_var="star_age",
            final_tolerances={"rel_star_age": 0.001, "log_L": 0.001},
            track_tolerances={},
            extras_status=status,
            extras_issue="#231" if status == "unported" else "",
        )
        rec = _case_verdict.evaluate_case_record(
            spec,
            {},
            outcome,
            precomputed_comparison=comp,
            precomputed_full_comparison=full_comp,
        )
        return str(rec.verdict)

    assert _verdict("stock") == "pass (history only)"
    assert _verdict("ported") == "pass (history only)"
    assert _verdict("unported") == "fail (undeclared)"


def test_unported_extras_run_is_labelled_diagnostic_and_not_strict() -> None:
    """A run without its upstream extras is diagnostic, like ignored controls.

    The label names the issue that owns the port (#147, #148), and
    both reasons appear when a rerun also ignored unsupported controls.
    """
    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=10.0,
        final_diffs={"star_age": 0.0, "rel_star_age": 0.0},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=10.0,
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo",
        status="ok",
        termination_code="max_age",
        steps=10,
        stage_steps=(10,),
        retries=0,
        wall_time_sec=1.0,
        peak_rss_gb=0.2,
        history_path=None,
        numerics_mode="strict",
    )

    def _record(
        status: str, run: _verdict_types.TraceRunOutcome
    ) -> _verdict_types.CaseHarnessRecord:
        spec = case_manifest.CaseManifestEntry(
            suite="star",
            case="demo",
            reference_status="mesa_26_4_1",
            reference_path="dummy.data",
            required_termination="max_age",
            independent_var="star_age",
            final_tolerances={"rel_star_age": 0.001},
            track_tolerances={},
            extras_status=status,
            extras_issue="#231" if status == "unported" else "",
        )
        return _case_verdict.evaluate_case_record(
            spec, {}, run, precomputed_comparison=comp
        )

    for status in ("stock", "ported"):
        rec = _record(status, outcome)
        assert rec.run_mode == "strict"
        assert not rec.is_diagnostic
    rec = _record("unported", outcome)
    assert rec.run_mode == "diagnostic (extras unported: #231)"
    assert rec.is_diagnostic
    assert rec.verdict != "pass"
    rerun = dataclasses.replace(
        outcome, controls_ignored=True, n_controls_ignored=3
    )
    assert _record("unported", rerun).run_mode == (
        "diagnostic (3 controls ignored; extras unported: #231)"
    )
    assert _record("stock", rerun).run_mode == (
        "diagnostic (3 controls ignored)"
    )


# Cases whose upstream extras logic SPYRES does not execute at the MESA
# 26.4.1 baseline (`extras_status.toml`); a case leaves this set only when
# its handler is served.
_UNPORTED_EXTRAS_CASES: frozenset[tuple[str, str]] = frozenset()


def test_committed_baseline_labels_unported_extras_and_keeps_passes() -> None:
    """Re-judging the committed baseline labels every unported-extras case
    diagnostic and leaves every committed pass a strict pass."""
    manifest, _gaps, records = (
        report_inventory.build_manifest_inventory_records()
    )
    unported = {
        e.key: e.extras_issue
        for e in manifest.cases
        if e.extras_status == "unported"
    }
    assert set(unported) == _UNPORTED_EXTRAS_CASES
    by_key = {(r.suite, r.case): r for r in records}
    for key, issue in unported.items():
        rec = by_key[key]
        assert rec.executed, key
        assert rec.run_mode.startswith("diagnostic ("), key
        assert rec.run_mode.endswith(f"extras unported: {issue})"), key
        assert rec.is_diagnostic, key
        assert rec.verdict != "pass", key

    stored = json.loads(
        report_json.default_baseline_json_path().read_text(encoding="utf-8")
    )
    committed_passes = {
        (str(row["suite"]), str(row["case"]))
        for row in stored["cases"]
        if row["verdict"] == "pass"
    }
    rebuilt_passes = {k for k, r in by_key.items() if r.verdict == "pass"}
    rebuilt_unmeasured = {
        k for k, r in by_key.items() if r.verdict == "unmeasured (pre-strict)"
    }
    assert rebuilt_passes == committed_passes
    assert rebuilt_unmeasured == set()
    assert not committed_passes & _UNPORTED_EXTRAS_CASES
    assert all(by_key[k].verdict != "unmeasured (pre-strict)" for k in unported)
    assert all(by_key[k].run_mode == "strict" for k in committed_passes)


def test_extras_status_ledger_covers_every_case_and_is_current() -> None:
    """Every manifest case has a classified, up-to-date extras status."""
    manifest = case_manifest.load_case_manifest()
    statuses = {e.extras_status for e in manifest.cases}
    assert statuses <= {"ported", "stock", "unported"}
    assert all(
        e.extras_issue.startswith("#")
        for e in manifest.cases
        if e.extras_status == "unported"
    )
    spec = importlib.util.spec_from_file_location(
        "render_extras_status",
        REPO_ROOT / "scripts" / "audit" / "render_extras_status.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0


def test_binary_references_fall_back_to_the_bundle_for_another_root(
    tmp_path: pathlib.Path,
) -> None:
    """A root other than this checkout still finds the bundle's references.

    A harness run whose manifest root is another checkout must keep the
    binary LOGS1/LOGS2 tracks and the full MESA history (#409).
    """
    other_root = tmp_path / "other_checkout"
    other_root.mkdir()
    comp_paths = _reference_paths.resolve_binary_component_reference_paths(
        "double_bh", root_dir=other_root
    )
    assert set(comp_paths) == {"LOGS1", "LOGS2"}
    full = _reference_paths.resolve_full_reference_history_path(
        "binary", "double_bh", root_dir=other_root
    )
    assert full is not None and full.name == "binary_history.data"


def test_binary_harness_compares_component_logs1_and_logs2_tracks(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binary harness enforces LOGS1/LOGS2 stellar tolerances with binary."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("binary", "demo_bin"): (2,)},
    )
    # Verify real cached MESA 26.4.1 component logs resolve for all 8 cases.
    manifest = case_manifest.load_case_manifest()
    bin_cases = [c for c in manifest.cases if c.suite == "binary"]
    assert len(bin_cases) == 8
    for entry in bin_cases:
        comp_paths = _reference_paths.resolve_binary_component_reference_paths(
            entry.case
        )
        assert "LOGS1" in comp_paths
        if entry.case in ("double_bh", "evolve_both_stars"):
            assert "LOGS2" in comp_paths

    # Hermetic synthetic two-star binary run under tmp_path.
    bin_ref = tmp_path / "ref_bin.tsv"
    bin_ref.write_text(
        "# test binary reference\n"
        "model_number\tage\tstar_1_mass\tstar_2_mass\tperiod_days\n"
        "1\t0.0\t2.000\t1.500\t1.200\n"
        "2\t1.0e6\t1.950\t1.550\t1.250\n",
        encoding="utf-8",
    )
    star_ref_txt = (
        "# test component reference\n"
        "model_number\tstar_age\tlog_L\tlog_Teff\tlog_R\tlog_center_T\tlog_center_Rho\n"
        "1\t0.0\t0.800\t3.900\t0.200\t7.300\t1.800\n"
        "2\t1.0e6\t0.850\t3.890\t0.240\t7.310\t1.790\n"
    )
    for sub in ("LOGS1", "LOGS2"):
        rpath = tmp_path / "runs" / "binary" / "demo_bin" / sub / "history.data"
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(star_ref_txt, encoding="utf-8")

    spec = case_manifest.CaseManifestEntry(
        suite="binary",
        case="demo_bin",
        reference_status="mesa_26_4_1",
        reference_path="ref_bin.tsv",
        required_termination="max_age",
        independent_var="age",
        final_tolerances={
            "rel_age": 0.001,
            "star_1_mass": 0.001,
            "star_2_mass": 0.001,
            "period_days": 0.001,
        },
        track_tolerances={"star_1_mass": 0.002, "star_2_mass": 0.002},
        extras_status="stock",
    )

    out_ok = tmp_path / "run_ok"
    out_ok.mkdir()
    (out_ok / "binary_history.data").write_text(
        bin_ref.read_text(encoding="utf-8"), encoding="utf-8"
    )
    for sub in ("LOGS1", "LOGS2"):
        p = out_ok / sub / "history.data"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(star_ref_txt, encoding="utf-8")

    rec_ok = _case_verdict.evaluate_case_record(
        spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="binary",
            case="demo_bin",
            status="ok",
            termination_code="max_age",
            steps=2,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=out_ok / "binary_history.data",
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    assert rec_ok.verdict == "pass (history only)"
    assert rec_ok.is_within_tolerances
    assert set(rec_ok.component_comparisons) == {"LOGS1", "LOGS2"}

    # Diverging LOGS2 must block a pass even when binary_history.data matches.
    out_bad_comp = tmp_path / "run_bad_comp"
    out_bad_comp.mkdir()
    (out_bad_comp / "binary_history.data").write_text(
        bin_ref.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (out_bad_comp / "LOGS1").mkdir()
    (out_bad_comp / "LOGS1" / "history.data").write_text(
        star_ref_txt, encoding="utf-8"
    )
    (out_bad_comp / "LOGS2").mkdir()
    (out_bad_comp / "LOGS2" / "history.data").write_text(
        star_ref_txt.replace("0.850", "1.250"), encoding="utf-8"
    )
    rec_bad_comp = _case_verdict.evaluate_case_record(
        spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="binary",
            case="demo_bin",
            status="ok",
            termination_code="max_age",
            steps=2,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=out_bad_comp / "binary_history.data",
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    assert rec_bad_comp.verdict == "fail (undeclared)"
    assert not rec_bad_comp.is_within_tolerances
    assert rec_bad_comp.comparison is not None
    assert rec_bad_comp.comparison.within_final_tolerances
    assert not rec_bad_comp.component_comparisons[
        "LOGS2"
    ].within_final_tolerances

    # Round-trip serialization preserves component failure on baseline reload.
    manifest_toml = tmp_path / "manifest.toml"
    manifest_toml.write_text(
        '[metadata]\nmesa_release = "26.4.1"\nzenodo_record = "19722306"\n'
        '[defaults.star]\nindependent_var = "star_age"\n'
        "[defaults.star.final_tolerances]\nlog_L = 0.001\n"
        "[defaults.star.track_tolerances]\nlog_L = 0.005\n"
        '[defaults.binary]\nindependent_var = "age"\n'
        "[defaults.binary.final_tolerances]\nstar_1_mass = 0.001\n"
        "[[cases]]\n"
        'suite = "binary"\ncase = "demo_bin"\n'
        'reference_status = "mesa_26_4_1"\nreference_path = "ref_bin.tsv"\n'
        'required_termination = "max_age"\n',
        encoding="utf-8",
    )
    gaps_toml = tmp_path / "gaps.toml"
    gaps_toml.write_text("gaps = []\n", encoding="utf-8")
    bjson = tmp_path / "baseline.json"
    mini_manifest = case_manifest.load_case_manifest(manifest_toml)
    bjson.write_text(
        json.dumps(
            report_json.build_deterministic_baseline_payload(
                mini_manifest, [rec_bad_comp], {}
            )
        ),
        encoding="utf-8",
    )
    _, _, reloaded = report_inventory.build_manifest_inventory_records(
        manifest_toml, gaps_toml, bjson
    )
    assert reloaded[0].verdict == "fail (undeclared)"
    assert not reloaded[0].is_within_tolerances

    # Missing LOGS2/history.data when reference has LOGS2 must fail.
    out_missing = tmp_path / "run_missing"
    out_missing.mkdir()
    (out_missing / "binary_history.data").write_text(
        bin_ref.read_text(encoding="utf-8"), encoding="utf-8"
    )
    (out_missing / "LOGS1").mkdir()
    (out_missing / "LOGS1" / "history.data").write_text(
        star_ref_txt, encoding="utf-8"
    )
    rec_missing = _case_verdict.evaluate_case_record(
        spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="binary",
            case="demo_bin",
            status="ok",
            termination_code="max_age",
            steps=2,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=out_missing / "binary_history.data",
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    assert rec_missing.verdict == "fail (undeclared)"
    assert rec_missing.has_component_error
    assert "missing LOGS2/history.data" in rec_missing.error_message


def test_extract_history_run_stats_and_rel_num_zones_and_mass_loss_tables(
    tmp_path: pathlib.Path,
) -> None:
    """Verify #152/#153/#155/#159 stats, rel_num_zones, and table sections."""
    # 1. Step/retry/iter extraction across full, interval, and .mod-offset logs.
    full_ref = tmp_path / "full.tsv"
    full_ref.write_text(
        "# full every-step reference\n"
        "model_number\tstar_age\tnum_zones\tnum_retries\tnum_iters\t"
        "log_L\tmass_conv_core\tstar_mass\tlog_abs_mdot\n"
        "1\t0.0\t1000\t0\t5\t1.000\t0.200\t7.000\t-8.000\n"
        "2\t1.0e6\t1020\t1\t7\t1.010\t0.220\t6.990\t-7.800\n"
        "3\t2.0e6\t1040\t2\t6\t1.020\t0.240\t6.980\t-7.600\n",
        encoding="utf-8",
    )
    full_tbl = history_types.load_history_file(full_ref)
    full_stats = history_types.extract_history_run_stats(full_tbl, "star")
    assert full_stats.steps == 3
    assert full_stats.retries == 2
    assert full_stats.iters_sum == 18
    assert full_stats.mean_iters == 6.0
    assert full_stats.iters_rows == 3

    mod_offset = tmp_path / "mod_offset.tsv"
    mod_offset.write_text(
        "# started from .mod at model 10\n"
        "model_number\tstar_age\tnum_retries\tnum_iters\n"
        "11\t1.0e5\t0\t6\n"
        "20\t2.0e5\t1\t8\n"
        "30\t3.0e5\t3\t7\n"
        "387\t4.0e5\t3\t5\n",
        encoding="utf-8",
    )
    mod_stats = history_types.extract_history_run_stats(
        history_types.load_history_file(mod_offset), "star"
    )
    assert mod_stats.steps == 377
    assert mod_stats.retries == 3
    assert mod_stats.iters_sum == 26
    assert mod_stats.mean_iters == 6.5
    assert mod_stats.iters_rows == 4

    zero_stride = tmp_path / "zero_stride.tsv"
    zero_stride.write_text(
        "# started at model 0 with history_interval=5\n"
        "model_number\tstar_age\tnum_retries\tnum_iters\n"
        "5\t1.0e4\t0\t4\n"
        "10\t2.0e4\t0\t6\n"
        "15\t3.0e4\t1\t5\n"
        "61\t4.0e4\t1\t5\n",
        encoding="utf-8",
    )
    zs_stats = history_types.extract_history_run_stats(
        history_types.load_history_file(zero_stride), "star"
    )
    assert zs_stats.steps == 61
    assert zs_stats.retries == 1

    # 2. Along-track rel_num_zones tolerance, mass_conv_core, and log_abs_mdot.
    run_good = tmp_path / "run_good.tsv"
    run_good.write_text(
        "# run within rel_num_zones=0.02\n"
        "model_number\tstar_age\tnum_zones\tnum_retries\tnum_iters\t"
        "log_L\tmass_conv_core\tstar_mass\tlog_abs_mdot\n"
        "1\t0.0\t1005\t0\t5\t1.000\t0.200\t7.000\t-8.000\n"
        "2\t1.0e6\t1030\t1\t8\t1.010\t0.221\t6.989\t-7.790\n"
        "3\t2.0e6\t1050\t2\t5\t1.020\t0.240\t6.979\t-7.590\n",
        encoding="utf-8",
    )
    run_bad_nz = tmp_path / "run_bad_nz.tsv"
    run_bad_nz.write_text(
        "# run exceeding rel_num_zones=0.02 at step 2\n"
        "model_number\tstar_age\tnum_zones\tnum_retries\tnum_iters\t"
        "log_L\tmass_conv_core\tstar_mass\tlog_abs_mdot\n"
        "1\t0.0\t1000\t0\t5\t1.000\t0.200\t7.000\t-8.000\n"
        "2\t1.0e6\t1100\t1\t7\t1.010\t0.220\t6.990\t-7.800\n"
        "3\t2.0e6\t1040\t2\t6\t1.020\t0.240\t6.980\t-7.600\n",
        encoding="utf-8",
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="hot_cool_wind",
        reference_status="mesa_26_4_1",
        reference_path="full.tsv",
        required_termination="log_L_upper_limit",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.001, "log_L": 0.001},
        track_tolerances={"log_L": 0.005, "rel_num_zones": 0.02},
        extras_status="stock",
    )
    comp_ok = history_compare.compare_histories(
        full_tbl, history_types.load_history_file(run_good), spec
    )
    assert comp_ok.within_track_tolerances
    nz_dev = next(
        d for d in comp_ok.track_deviations if d.column == "num_zones"
    )
    assert nz_dev.max_rel_diff is not None
    assert nz_dev.max_rel_diff < 0.02
    assert any(d.column == "mass_conv_core" for d in comp_ok.track_deviations)
    assert any(d.column == "star_mass" for d in comp_ok.track_deviations)
    assert any(d.column == "log_abs_mdot" for d in comp_ok.track_deviations)

    # JSON round-trip preserves max_rel_diff and re-evaluation enforces it.
    rt = history_types.comparison_from_dict(
        history_types.comparison_to_dict(comp_ok)
    )
    rt_nz = next(d for d in rt.track_deviations if d.column == "num_zones")
    assert rt_nz.max_rel_diff == pytest.approx(nz_dev.max_rel_diff)
    tight_spec = dataclasses.replace(
        spec, track_tolerances={"log_L": 0.005, "rel_num_zones": 0.001}
    )
    re_eval = history_compare.re_evaluate_comparison(rt, tight_spec)
    assert not re_eval.within_track_tolerances
    assert "rel_num_zones" in re_eval.failed_track_columns

    comp_bad = history_compare.compare_histories(
        full_tbl, history_types.load_history_file(run_bad_nz), spec
    )
    assert not comp_bad.within_track_tolerances
    assert "rel_num_zones" in comp_bad.failed_track_columns
    assert comp_bad.first_diverging_step == 2

    # 3. Render A2 case table with Steps/Retries/Iters/num_zones & #155/#159.
    hb_spec = dataclasses.replace(
        spec,
        case="hb_2M",
        track_tolerances={
            "log_L": 0.005,
            "rel_num_zones": 0.02,
            "mass_conv_core": 0.002,
        },
    )
    mini_manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec, hb_spec),
    )
    rec_wind = _case_verdict.evaluate_case_record(
        spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="star",
            case="hot_cool_wind",
            status="ok",
            termination_code="log_L_upper_limit",
            steps=3,
            retries=2,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=run_good,
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    rec_hb = _case_verdict.evaluate_case_record(
        hb_spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="star",
            case="hb_2M",
            status="ok",
            termination_code="log_L_upper_limit",
            steps=3,
            retries=2,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=run_good,
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    assert rec_wind.mesa_steps == 3
    assert rec_wind.mesa_retries == 2
    assert rec_wind.mesa_iters == 18
    assert rec_wind.iters == 18
    md = report_markdown.render_case_table_markdown(
        mini_manifest, [rec_wind, rec_hb], known_gaps={}
    )
    assert "| Steps (MESA) | Retries (MESA) | Iters (MESA) |" in md
    assert "| Iters (MESA) | Peak RSS | num_zones Track Diff |" in md
    assert "| num_zones Track Diff |" in md
    assert "3 (3) | 2 (2) | 6.0 [18] (6.0 [18]) | 0.10 GB |" in md
    assert (
        "## Convective-Core Track Comparisons (`mass_conv_core`, `#155`)" in md
    )
    assert (
        "## Mass-Loss Track Comparisons (`star_mass` and `mdot`, `#159`)" in md
    )
    assert "`log_abs_mdot`" in md
    assert "`hb_2M`" in md
    assert "`hot_cool_wind`" in md

    # 4. Full-history runs/ augmentation merges log_abs_mdot onto thinned refs.
    thin_ref = tmp_path / "thin_wind.tsv"
    thin_ref.write_text(
        "# thinned ref without log_abs_mdot\n"
        "model_number\tstar_age\tnum_zones\tnum_retries\tnum_iters\t"
        "log_L\tstar_mass\n"
        "1\t0.0\t1000\t0\t5\t1.000\t7.000\n"
        "2\t1.0e6\t1020\t1\t7\t1.010\t6.990\n"
        "3\t2.0e6\t1040\t2\t6\t1.020\t6.980\n",
        encoding="utf-8",
    )
    full_run_dir = tmp_path / "runs" / "star" / "hot_cool_wind" / "LOGS"
    full_run_dir.mkdir(parents=True)
    (full_run_dir / "history.data").write_text(
        full_ref.read_text(encoding="utf-8"), encoding="utf-8"
    )
    thin_spec = dataclasses.replace(spec, reference_path="thin_wind.tsv")
    rec_aug = _case_verdict.evaluate_case_record(
        thin_spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="star",
            case="hot_cool_wind",
            status="ok",
            termination_code="log_L_upper_limit",
            steps=3,
            retries=2,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            history_path=run_good,
            numerics_mode="strict",
        ),
        root_dir=tmp_path,
    )
    assert rec_aug.comparison is not None
    assert "log_abs_mdot" in rec_aug.comparison.final_diffs
    assert any(
        d.column == "log_abs_mdot" for d in rec_aug.comparison.track_deviations
    )

    # 5. Discrete num_zones avoids false chord errors across history_interval>1.
    sparse_ref = tmp_path / "sparse_nz_ref.tsv"
    sparse_ref.write_text(
        "# MESA logged at history_interval=10 (models 1, 10, 20)\n"
        "model_number\tstar_age\tnum_zones\tlog_L\n"
        "1\t1.0e5\t800\t1.000\n"
        "10\t1.0e6\t1600\t1.010\n"
        "20\t2.0e6\t1600\t1.020\n",
        encoding="utf-8",
    )
    dense_run = tmp_path / "dense_nz_run.tsv"
    dense_run.write_text(
        "# SPYRES logged every step; step-2 remesh jumps 800->1600\n"
        "model_number\tstar_age\tnum_zones\tlog_L\n"
        "1\t1.0e5\t800\t1.000\n"
        "2\t2.0e5\t1600\t1.001\n"
        "10\t1.0e6\t1600\t1.010\n"
        "20\t2.0e6\t1600\t1.020\n",
        encoding="utf-8",
    )
    nz_spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="sparse_nz",
        reference_status="mesa_26_4_1",
        reference_path="sparse_nz_ref.tsv",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.001, "log_L": 0.001},
        track_tolerances={"log_L": 0.005, "rel_num_zones": 0.02},
    )
    nz_comp = history_compare.compare_histories(
        history_types.load_history_file(sparse_ref),
        history_types.load_history_file(dense_run),
        nz_spec,
    )
    assert nz_comp.within_track_tolerances
    nz_dev_s = next(
        d for d in nz_comp.track_deviations if d.column == "num_zones"
    )
    assert nz_dev_s.max_abs_diff == pytest.approx(0.0)
    assert nz_dev_s.max_rel_diff == pytest.approx(0.0)
    assert nz_comp.first_diverging_step is None


def _make_energy_harness_fixture(
    tmp_path: pathlib.Path,
) -> tuple[
    case_manifest.CaseManifestEntry,
    pathlib.Path,
    pathlib.Path,
    _verdict_types.TraceRunOutcome,
]:
    ref_file = tmp_path / "energy_ref.tsv"
    run_file = tmp_path / "energy_run.tsv"
    run_file.write_text(
        "# SPYRES run with log_rel_run_E_err\n"
        "model_number\tstar_age\tlog_L\tlog_rel_run_E_err\n"
        "1\t0.0\t0.000\t-10.400\n"
        "2\t1.0e6\t0.010\t-9.050\n"
        "3\t2.0e6\t0.020\t-8.150\n",
        encoding="utf-8",
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="hse_riemann",
        reference_status="mesa_26_4_1",
        reference_path="energy_ref.tsv",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.01, "log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="hse_riemann",
        status="ok",
        termination_code="max_age",
        steps=3,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        history_path=run_file,
        numerics_mode="strict",
    )
    return spec, ref_file, run_file, outcome


def test_energy_conservation_log_rel_run_e_err_section_and_roundtrip(
    tmp_path: pathlib.Path,
) -> None:
    """Verify #151 log_rel_run_E_err comparison, JSON roundtrip, and table."""
    spec, ref_file, run_file, outcome = _make_energy_harness_fixture(tmp_path)
    ref_file.write_text(
        "# MESA 26.4.1 reference with log_rel_run_E_err\n"
        "model_number\tstar_age\tlog_L\tlog_rel_run_E_err\n"
        "1\t0.0\t0.000\t-10.500\n"
        "2\t1.0e6\t0.010\t-9.200\n"
        "3\t2.0e6\t0.020\t-8.400\n",
        encoding="utf-8",
    )
    comp = history_compare.compare_histories(
        history_types.load_history_file(ref_file),
        history_types.load_history_file(run_file),
        spec,
    )
    assert comp.final_run_values["log_rel_run_E_err"] == pytest.approx(-8.15)
    assert comp.final_ref_values["log_rel_run_E_err"] == pytest.approx(-8.40)
    assert comp.final_diffs["log_rel_run_E_err"] == pytest.approx(0.25)

    raw = history_types.comparison_to_dict(comp)
    json_blob = json.dumps(raw, allow_nan=False)
    restored = history_types.comparison_from_dict(json.loads(json_blob))
    assert restored.final_run_values == comp.final_run_values
    assert restored.final_ref_values == comp.final_ref_values
    assert restored.final_diffs["log_rel_run_E_err"] == pytest.approx(0.25)

    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    rec = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        root_dir=tmp_path,
        precomputed_comparison=restored,
    )
    md = report_markdown.render_case_table_markdown(manifest, [rec])
    assert (
        "## Energy Conservation Track Comparisons (`log_rel_run_E_err`, `#151`)"
        in md
    )
    assert "| `star` | `hse_riemann` |" in md
    assert "| `log_rel_run_E_err` | -8.150 | -8.400 | +2.500e-01 |" in md

    # Records lacking energy-error columns omit the #151 section cleanly.
    plain_comp = dataclasses.replace(
        restored,
        final_diffs={
            k: v
            for k, v in restored.final_diffs.items()
            if k != "log_rel_run_E_err"
        },
        track_deviations=tuple(
            d
            for d in restored.track_deviations
            if d.column != "log_rel_run_E_err"
        ),
        final_run_values={},
        final_ref_values={},
    )
    rec_plain = dataclasses.replace(rec, comparison=plain_comp)
    md_plain = report_markdown.render_case_table_markdown(manifest, [rec_plain])
    assert "Energy Conservation Track Comparisons" not in md_plain


def test_evaluate_case_record_augments_energy_columns_from_full_history(
    tmp_path: pathlib.Path,
) -> None:
    """Verify full-run energy columns augment thinned MESA reference tracks."""
    spec, ref_file, _, outcome = _make_energy_harness_fixture(tmp_path)
    ref_file.write_text(
        "# MESA 26.4.1 thinned reference without energy columns\n"
        "model_number\tstar_age\tlog_L\n"
        "1\t0.0\t0.000\n"
        "2\t1.0e6\t0.010\n"
        "3\t2.0e6\t0.020\n",
        encoding="utf-8",
    )
    full_hist = (
        tmp_path / "runs" / "star" / "hse_riemann" / "LOGS" / "history.data"
    )
    full_hist.parent.mkdir(parents=True, exist_ok=True)
    full_hist.write_text(
        "# MESA 26.4.1 full history with log_rel_run_E_err\n"
        "model_number\tstar_age\tlog_L\tlog_rel_run_E_err\n"
        "1\t0.0\t0.000\t-10.500\n"
        "2\t1.0e6\t0.010\t-9.200\n"
        "3\t2.0e6\t0.020\t-8.400\n",
        encoding="utf-8",
    )
    rec = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        root_dir=tmp_path,
    )
    assert rec.comparison is not None
    comp = rec.comparison
    assert comp.final_ref_values["log_rel_run_E_err"] == pytest.approx(-8.40)
    assert comp.final_run_values["log_rel_run_E_err"] == pytest.approx(-8.15)
    assert comp.final_diffs["log_rel_run_E_err"] == pytest.approx(0.25)


def test_render_case_table_markdown_peak_rss_formatting(
    tmp_path: pathlib.Path,
) -> None:
    """Peak RSS renders `X.XX GB` for positive runs and `-` for 0/unexecuted."""
    spec, ref_file, _, outcome = _make_energy_harness_fixture(tmp_path)
    ref_file.write_text(
        "# MESA 26.4.1 reference\n"
        "model_number\tstar_age\tlog_L\n"
        "1\t0.0\t0.000\n"
        "2\t1.0e6\t0.010\n"
        "3\t2.0e6\t0.020\n",
        encoding="utf-8",
    )
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    rec_live = _case_verdict.evaluate_case_record(
        spec,
        {},
        dataclasses.replace(outcome, peak_rss_gb=3.847),
        root_dir=tmp_path,
    )
    rec_baseline = dataclasses.replace(rec_live, peak_rss_gb=0.0)
    rec_unexecuted = dataclasses.replace(
        rec_live, executed=False, peak_rss_gb=2.5
    )

    md_live = report_markdown.render_case_table_markdown(manifest, [rec_live])
    md_base = report_markdown.render_case_table_markdown(
        manifest, [rec_baseline]
    )
    md_skip = report_markdown.render_case_table_markdown(
        manifest, [rec_unexecuted]
    )

    assert "| Iters (MESA) | Peak RSS | num_zones Track Diff |" in md_live
    assert "| 3 (3) | 0 (-) | - | 3.85 GB | - |" in md_live
    assert "| 3 (3) | 0 (-) | - | - | - |" in md_base
    assert "| 2.50 GB |" not in md_skip
    assert "| - (3) | - | - | - | - |" in md_skip


def test_spyres_import_respects_worker_rust_only_env(
    tmp_path: pathlib.Path,
) -> None:
    """`SPYRES_WORKER_RUST_ONLY=1` skips JAX/plotting while keeping checks."""
    import os
    import sys

    src_root = str(case_manifest.repo_root() / "src")
    base_env = dict(os.environ, PYTHONPATH=src_root)
    base_env.pop("SPYRES_WORKER_RUST_ONLY", None)

    probe = (
        "import json, sys, spyres; "
        "before = {"
        "'jax': 'jax' in sys.modules, "
        "'mpl': 'matplotlib' in sys.modules, "
        "'scipy': 'scipy' in sys.modules, "
        "'rust': 'spyres._rust' in sys.modules"
        "}; "
        "_ = spyres._rust; "
        "after = {"
        "'jax': 'jax' in sys.modules, "
        "'mpl': 'matplotlib' in sys.modules, "
        "'scipy': 'scipy' in sys.modules, "
        "'rust': 'spyres._rust' in sys.modules"
        "}; "
        "print(json.dumps({'before': before, 'after': after}))"
    )
    proc_full = subprocess.run(
        [sys.executable, "-c", probe],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    full_mods = json.loads(proc_full.stdout)
    assert full_mods["before"]["jax"] is True
    assert full_mods["before"]["rust"] is False
    assert full_mods["after"]["rust"] is True

    rust_env = dict(base_env, SPYRES_WORKER_RUST_ONLY="1")
    proc_rust = subprocess.run(
        [sys.executable, "-c", probe],
        env=rust_env,
        capture_output=True,
        text=True,
        check=True,
    )
    rust_mods = json.loads(proc_rust.stdout)
    for phase in ("before", "after"):
        assert rust_mods[phase]["jax"] is False
        assert rust_mods[phase]["mpl"] is False
        assert rust_mods[phase]["scipy"] is False
    assert rust_mods["before"]["rust"] is False
    assert rust_mods["after"]["rust"] is True

    bad_env = dict(rust_env, SPYRES_NUMERICS_MODE="bogus_mode")
    proc_bad = subprocess.run(
        [sys.executable, "-c", "import spyres"],
        env=bad_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode != 0
    assert "ValueError" in proc_bad.stderr
    assert "bogus_mode" in proc_bad.stderr

    # Verify _build_worker_env only enables SPYRES_WORKER_RUST_ONLY for
    # rust_only=True and explicitly clears it otherwise.
    env_rust = harness_runner._build_worker_env(
        tmp_path, "strict", rust_only=True
    )
    assert env_rust["SPYRES_WORKER_RUST_ONLY"] == "1"
    env_orig = os.environ.get("SPYRES_WORKER_RUST_ONLY")
    os.environ["SPYRES_WORKER_RUST_ONLY"] = "1"
    try:
        env_extras = harness_runner._build_worker_env(
            tmp_path, "strict", rust_only=False
        )
    finally:
        if env_orig is None:
            os.environ.pop("SPYRES_WORKER_RUST_ONLY", None)
        else:
            os.environ["SPYRES_WORKER_RUST_ONLY"] = env_orig
    assert "SPYRES_WORKER_RUST_ONLY" not in env_extras

    # Verify _has_active_extras_handler classifies empty, no-op, active, and
    # malformed factory specs cleanly.
    amj_dir = runner_paths.resolve_case_dir("star", "accreted_material_j")
    cam_dir = runner_paths.resolve_case_dir("star", "conserve_angular_momentum")
    # A stock case: upstream ships no custom extras, so no handler is active.
    unserved_dir = runner_paths.resolve_case_dir("star", "1.3M_ms_high_Z")
    assert not harness_runner._has_active_extras_handler("star", amj_dir, None)
    assert not harness_runner._has_active_extras_handler(
        "star", unserved_dir, "tests.case_extras:resolve_case_extras"
    )
    assert harness_runner._has_active_extras_handler(
        "star", amj_dir, "tests.case_extras:resolve_case_extras"
    )
    assert harness_runner._has_active_extras_handler(
        "star", cam_dir, "tests.case_extras:resolve_case_extras"
    )
    assert harness_runner._has_active_extras_handler(
        "star", amj_dir, "bad_factory_spec"
    )


def test_compare_histories_sparse_reference_is_judged_only_at_its_rows(
    tmp_path: pathlib.Path,
) -> None:
    """A reference written every 10 models is compared at its rows (#459).

    The run follows a curved track that agrees with the reference at every
    reference row; the chord between the sparse rows departs from it by far
    more than the tolerance, which must not count as a divergence. A run
    that differs at a reference row must still fail.
    """
    ages = np.linspace(0.0, 1.0e7, 31)
    curve = np.sin(np.pi * ages / 1.0e7)
    ref_rows = range(0, 31, 10)
    ref_tsv = tmp_path / "ref.tsv"
    ref_tsv.write_text(
        "# sparse reference\nmodel_number\tstar_age\tlog_L\n"
        + "".join(
            f"{i + 1}\t{float(ages[i])!r}\t{float(curve[i])!r}\n"
            for i in ref_rows
        ),
        encoding="utf-8",
    )
    ref_tbl = history_types.load_history_file(ref_tsv)

    def run_table(values: np.ndarray, name: str) -> history_types.HistoryTable:
        path = tmp_path / name
        path.write_text(
            "# run\nmodel_number\tstar_age\tlog_L\n"
            + "".join(
                f"{i + 1}\t{float(ages[i])!r}\t{float(values[i])!r}\n"
                for i in range(31)
            ),
            encoding="utf-8",
        )
        return history_types.load_history_file(path)

    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="synthetic",
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 0.02},
        track_tolerances={"log_L": 1.0e-3},
    )
    comp = history_compare.compare_histories(
        ref_tbl, run_table(curve, "run.tsv"), spec
    )
    assert comp.within_track_tolerances
    assert comp.first_diverging_step is None

    shifted = curve.copy()
    shifted[20] += 2.0e-3
    bad = history_compare.compare_histories(
        ref_tbl, run_table(shifted, "bad.tsv"), spec
    )
    assert bad.failed_track_columns == ("log_L",)
    assert bad.first_diverging_step == 21


def _write_mesa_hist(
    path: pathlib.Path,
    rows: list[tuple[int, float, float, float, float]],
) -> None:
    hdr_keys = ("version_number", "compiler", "build")
    hdr_vals = ('"r26.4.1"', '"gfortran"', '"15.2.0"')
    cols = ("model_number", "star_age", "log_L", "log_Teff", "extra_col")
    lines = [
        " ".join(f"{i:24d}" for i in range(1, len(hdr_keys) + 1)),
        " ".join(f"{k:>24s}" for k in hdr_keys),
        " ".join(f"{v:>24s}" for v in hdr_vals),
        "",
        " ".join(f"{i:24d}" for i in range(1, len(cols) + 1)),
        " ".join(f"{c:>24s}" for c in cols),
    ]
    for m_num, age, log_l, log_teff, extra in rows:
        lines.append(
            f"{m_num:24d} {age:24.16e} {log_l:24.16e} "
            f"{log_teff:24.16e} {extra:24.16e}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_decisions_103_full_history_verdict_separates_pass_tol_fail(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#143 separates bit-identical pass, tolerance pass, and fail."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {
            ("star", "demo_pass"): (3,),
            ("star", "demo_tol"): (3,),
            ("star", "demo_fail"): (3,),
        },
    )
    ref_rows = [
        (1, 0.0, 0.1, 3.8, 1.0),
        (2, 1.0e6, 0.2, 3.81, 2.0),
        (3, 2.0e6, 0.3, 3.82, 3.0),
    ]
    ref_rel = "runs/star/demo_strict/LOGS/history.data"
    _write_mesa_hist(tmp_path / ref_rel, ref_rows)

    spec_pass = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_pass",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    spec_tol = dataclasses.replace(spec_pass, case="demo_tol")
    spec_fail = dataclasses.replace(spec_pass, case="demo_fail")
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec_pass, spec_tol, spec_fail),
    )
    gaps = {
        ("star", "demo_tol"): case_manifest.KnownGapSpec(
            suite="star",
            case="demo_tol",
            issue="#152",
            reason="extra_col differs at model 2",
        )
    }

    run_pass_hist = tmp_path / "run_pass" / "LOGS" / "history.data"
    _write_mesa_hist(run_pass_hist, ref_rows)
    tol_rows = [
        (1, 0.0, 0.1, 3.8, 1.0),
        (2, 1.0e6, 0.2, 3.81, 2.0 + 1.0e-6),
        (3, 2.0e6, 0.3, 3.82, 3.0),
    ]
    run_tol_hist = tmp_path / "run_tol" / "LOGS" / "history.data"
    _write_mesa_hist(run_tol_hist, tol_rows)
    run_fail_hist = tmp_path / "run_fail" / "LOGS" / "history.data"
    _write_mesa_hist(run_fail_hist, tol_rows)

    def _outcome(
        case_name: str, hist_path: pathlib.Path
    ) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case=case_name,
            status="ok",
            termination_code="max_age",
            steps=3,
            stage_steps=(3,),
            retries=0,
            wall_time_sec=0.5,
            peak_rss_gb=0.1,
            history_path=hist_path,
            numerics_mode="strict",
        )

    rec_pass = _case_verdict.evaluate_case_record(
        spec_pass, gaps, _outcome("demo_pass", run_pass_hist), root_dir=tmp_path
    )
    assert rec_pass.verdict == "pass (history only)"
    assert rec_pass.bit_identical is True
    assert rec_pass.first_diff is None
    assert rec_pass.is_tolerance_pass is False

    rec_tol = _case_verdict.evaluate_case_record(
        spec_tol, gaps, _outcome("demo_tol", run_tol_hist), root_dir=tmp_path
    )
    assert rec_tol.verdict == "tolerance pass (#152)"
    assert rec_tol.bit_identical is False
    assert rec_tol.is_tolerance_pass is True
    assert rec_tol.is_stale_known_gap is False
    assert rec_tol.is_undeclared_failure is False
    assert rec_tol.first_diff is not None
    assert rec_tol.first_diff.model_number == 2
    assert rec_tol.first_diff.column == "extra_col"

    rec_fail = _case_verdict.evaluate_case_record(
        spec_fail, gaps, _outcome("demo_fail", run_fail_hist), root_dir=tmp_path
    )
    assert rec_fail.verdict == "fail (not bit-identical)"
    assert rec_fail.bit_identical is False
    assert rec_fail.is_undeclared_failure is True

    records = [rec_pass, rec_tol, rec_fail]
    summary = report_json.summarize_records(manifest, records, gaps)
    assert summary["passing_mesa_26_4_1"] == 0
    assert summary["tolerance_passing_mesa_26_4_1"] == 1
    assert summary["bit_identical_mesa_26_4_1"] == 1
    assert summary["undeclared_failures"] == ["star/demo_fail"]

    tol_dict = report_json.record_to_dict(rec_tol)
    assert tol_dict["bit_identical"] is False
    fc_dict = tol_dict["full_history_comparison"]
    assert fc_dict is not None
    assert fc_dict["first_diff"]["model_number"] == 2
    assert fc_dict["first_diff"]["column"] == "extra_col"
    assert fc_dict["max_abs_diff_per_col"]["extra_col"] == pytest.approx(1e-6)
    assert fc_dict["max_rel_diff_per_col"]["extra_col"] > 0.0

    # Baseline payload must strip temporary host paths.
    det = report_json.build_deterministic_baseline_payload(
        manifest, records, gaps
    )
    det_text = json.dumps(det)
    assert str(tmp_path) not in det_text

    # Stored row round-trip preserves #143 verdicts & diffs.
    stored = {(str(r["suite"]), str(r["case"])): r for r in det["cases"]}
    rebuilt = report_inventory.records_from_stored_rows(
        manifest, gaps, stored, base_dir=tmp_path
    )
    assert [r.verdict for r in rebuilt] == [
        "pass (history only)",
        "tolerance pass (#152)",
        "fail (not bit-identical)",
    ]
    assert rebuilt[1].first_diff is not None
    assert rebuilt[1].first_diff.column == "extra_col"

    # Legacy stored "pass" rows without full_history_comparison stay unmeasured.
    legacy_row = {
        k: v
        for k, v in stored[("star", "demo_pass")].items()
        if k not in ("bit_identical", "full_history_comparison")
    }
    legacy_rebuilt = report_inventory.records_from_stored_rows(
        case_manifest.HarnessManifest(
            mesa_release="26.4.1",
            zenodo_record="19722306",
            cases=(spec_pass,),
        ),
        {},
        {("star", "demo_pass"): legacy_row},
        base_dir=tmp_path,
    )
    assert legacy_rebuilt[0].verdict == "unmeasured (pre-strict)"
    assert legacy_rebuilt[0].bit_identical is None
    assert legacy_rebuilt[0].is_undeclared_failure is False

    md = report_markdown.render_case_table_markdown(
        manifest, records, known_gaps=gaps
    )
    assert (
        "| Acceptance passes against MESA `26.4.1` (`pass`, bit-identical)"
        " | 0 |"
    ) in md
    assert (
        "| Tolerance passes against MESA `26.4.1` "
        "(`tolerance pass (#NNN)`, not bit-identical) | 1 |"
    ) in md
    assert "## Full-History First Divergence and Per-Column Max Diffs" in md
    assert "`m2 extra_col`" in md

    # Extra-row and non-bit-identical strict statuses never earn `pass`.
    assert rec_tol.full_comparison is not None
    non_strict_statuses: tuple[fhc_types.StatusType, ...] = (
        "prefix_identical",
        "subset_identical",
    )
    for fc_status in non_strict_statuses:
        non_strict = dataclasses.replace(
            rec_tol.full_comparison, status=fc_status, bit_identical=False
        )
        r_non_strict = _case_verdict.evaluate_case_record(
            spec_fail,
            gaps,
            _outcome("demo_fail", run_pass_hist),
            root_dir=tmp_path,
            precomputed_full_comparison=non_strict,
        )
        assert r_non_strict.verdict == "fail (not bit-identical)"
    no_hist = dataclasses.replace(
        rec_tol.full_comparison, status="no_history", bit_identical=False
    )
    r_no_hist = _case_verdict.evaluate_case_record(
        spec_fail,
        gaps,
        _outcome("demo_fail", run_pass_hist),
        root_dir=tmp_path,
        precomputed_full_comparison=no_hist,
    )
    assert r_no_hist.verdict == "fail (undeclared)"

    # Extra row failing exact_row_match blocks `pass` under strict check.
    extra_row_hist = tmp_path / "run_extra_row" / "LOGS" / "history.data"
    _write_mesa_hist(extra_row_hist, [*ref_rows, (4, 3.0e6, 0.3, 3.82, 3.0)])
    rec_extra_row = _case_verdict.evaluate_case_record(
        spec_fail,
        gaps,
        _outcome("demo_fail", extra_row_hist),
        root_dir=tmp_path,
    )
    assert rec_extra_row.verdict == "fail (not bit-identical)"
    assert rec_extra_row.bit_identical is False

    # Non-ignored header mismatch (e.g. version_number) blocks `pass`.
    hdr_diff_hist = tmp_path / "run_hdr_diff" / "LOGS" / "history.data"
    _write_mesa_hist(hdr_diff_hist, ref_rows)
    hdr_diff_hist.write_text(
        hdr_diff_hist.read_text(encoding="utf-8").replace(
            '"r26.4.1"', '"r26.4.0"'
        ),
        encoding="utf-8",
    )
    rec_hdr_diff = _case_verdict.evaluate_case_record(
        spec_fail,
        gaps,
        _outcome("demo_fail", hdr_diff_hist),
        root_dir=tmp_path,
    )
    assert rec_hdr_diff.verdict == "fail (not bit-identical)"
    assert rec_hdr_diff.bit_identical is False
    assert rec_hdr_diff.first_diff is not None
    assert rec_hdr_diff.first_diff.kind == "header_mismatch"
    assert rec_hdr_diff.first_diff.column == "version_number"
    md_hdr = report_markdown.render_case_table_markdown(
        manifest, [rec_hdr_diff], known_gaps=gaps
    )
    assert "`header version_number`" in md_hdr


def test_v4_stage_logs_judged_across_all_parts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-part ``stage_logs/`` diffs fail even when final LOGS matches."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_multi"): (2, 2)},
    )
    p1_rows = [(1, 0.0, 0.05, 3.7, 1.0), (2, 1.0e5, 0.08, 3.72, 1.5)]
    p2_rows = [(3, 2.0e5, 0.12, 3.75, 2.0), (4, 3.0e5, 0.16, 3.78, 2.5)]
    ref_case = tmp_path / "runs" / "star" / "demo_multi"
    _write_mesa_hist(
        ref_case / "stage_logs" / "part_01_inlist_p1" / "history.data", p1_rows
    )
    _write_mesa_hist(
        ref_case / "stage_logs" / "part_02_inlist_p2" / "history.data", p2_rows
    )
    _write_mesa_hist(ref_case / "LOGS" / "history.data", p2_rows)

    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_multi",
        reference_status="mesa_26_4_1",
        reference_path="runs/star/demo_multi/LOGS/history.data",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )

    def _run_outcome(hist_path: pathlib.Path) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case="demo_multi",
            status="ok",
            termination_code="max_age",
            steps=4,
            stage_steps=(2, 2),
            retries=0,
            wall_time_sec=0.2,
            peak_rss_gb=0.1,
            history_path=hist_path,
            numerics_mode="strict",
        )

    run_ok = tmp_path / "run_ok"
    _write_mesa_hist(
        run_ok / "stage_logs" / "part_01_inlist_p1" / "history.data", p1_rows
    )
    _write_mesa_hist(
        run_ok / "stage_logs" / "part_02_inlist_p2" / "history.data", p2_rows
    )
    _write_mesa_hist(run_ok / "LOGS" / "history.data", p2_rows)
    rec_ok = _case_verdict.evaluate_case_record(
        spec,
        {},
        _run_outcome(run_ok / "LOGS" / "history.data"),
        root_dir=tmp_path,
    )
    assert rec_ok.verdict == "pass (history only)"
    assert rec_ok.bit_identical is True

    # Earlier stage 1 diff fails even though final LOGS/history.data is exact.
    run_p1_diff = tmp_path / "run_p1_diff"
    _write_mesa_hist(
        run_p1_diff / "stage_logs" / "part_01_inlist_p1" / "history.data",
        [(1, 0.0, 0.05, 3.7, 1.0), (2, 1.0e5, 0.08, 3.72, 1.5 + 1.0e-5)],
    )
    _write_mesa_hist(
        run_p1_diff / "stage_logs" / "part_02_inlist_p2" / "history.data",
        p2_rows,
    )
    _write_mesa_hist(run_p1_diff / "LOGS" / "history.data", p2_rows)
    rec_diff = _case_verdict.evaluate_case_record(
        spec,
        {},
        _run_outcome(run_p1_diff / "LOGS" / "history.data"),
        root_dir=tmp_path,
    )
    assert rec_diff.verdict == "fail (not bit-identical)"
    assert rec_diff.first_diff is not None
    assert rec_diff.first_diff.part == (
        "stage_logs/part_01_inlist_p1/history.data"
    )
    assert rec_diff.first_diff.column == "extra_col"

    # Missing run stage_logs/ fails as an explicit missing stage_logs error,
    # even when known_gaps declares an issue on the case.
    run_asym = tmp_path / "run_asym"
    _write_mesa_hist(run_asym / "LOGS" / "history.data", p2_rows)
    gap = case_manifest.KnownGapSpec(
        suite="star", case="demo_multi", issue="#999", reason="drift"
    )
    for gaps_arg in ({}, {("star", "demo_multi"): gap}):
        rec_asym = _case_verdict.evaluate_case_record(
            spec,
            gaps_arg,
            _run_outcome(run_asym / "LOGS" / "history.data"),
            root_dir=tmp_path,
        )
        assert rec_asym.verdict == "fail (missing stage_logs)"
        assert rec_asym.is_undeclared_failure is True
        assert rec_asym.bit_identical is False
        assert rec_asym.first_diff is not None
        assert rec_asym.first_diff.kind == "asymmetric_stage_logs"

    # Multi-part shared-LOGS case lacking stage_logs/ on BOTH sides also fails.
    ref_no_sl = tmp_path / "runs" / "star" / "demo_both_no_sl"
    _write_mesa_hist(ref_no_sl / "LOGS" / "history.data", p2_rows)
    spec_no_sl = dataclasses.replace(
        spec,
        case="demo_both_no_sl",
        reference_path="runs/star/demo_both_no_sl/LOGS/history.data",
    )
    rec_both_missing = _case_verdict.evaluate_case_record(
        spec_no_sl,
        {("star", "demo_both_no_sl"): gap},
        dataclasses.replace(
            _run_outcome(run_asym / "LOGS" / "history.data"),
            case="demo_both_no_sl",
            stages_total=2,
            stage_reached=2,
            stage_steps=(2, 4),
        ),
        root_dir=tmp_path,
    )
    assert rec_both_missing.verdict == "fail (missing stage_logs)"
    assert rec_both_missing.is_undeclared_failure is True
    assert rec_both_missing.bit_identical is False
    assert rec_both_missing.full_comparison is not None
    assert rec_both_missing.full_comparison.status == "error"


def test_stage_logs_runner_snapshots_shared_logs_and_skips_distinct(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Runner snapshots stage_logs/ on shared LOGS and skips distinct dirs."""
    from spyres.testing.harness import _stage_logs_runner

    shared_case = tmp_path / "suite" / "multi_shared"
    shared_case.mkdir(parents=True)
    (shared_case / "rn").write_text(
        "do_one inlist_p1 p1.mod\n"
        "cp p1.mod ready.mod\n"
        "do_one inlist_p2 final.mod\n",
        encoding="utf-8",
    )
    (shared_case / "inlist_p1").write_text("! p1\n", encoding="utf-8")
    (shared_case / "inlist_p2").write_text("! p2\n", encoding="utf-8")
    (shared_case / "p1.mod").write_text("seed\n", encoding="utf-8")

    staged_calls: list[tuple[str, str]] = []

    def fake_trace_star(
        case_dir: str,
        out_target: str,
        **kwargs: object,
    ) -> dict[str, object]:
        cpath = pathlib.Path(case_dir)
        opath = pathlib.Path(out_target)
        rn_text = (cpath / "rn").read_text(encoding="utf-8")
        assert kwargs["skip_optional"] is False
        logs_dir = opath / "LOGS"
        logs_dir.mkdir(parents=True, exist_ok=True)
        if "inlist_p1" in rn_text:
            staged_calls.append(("p1", rn_text))
            _write_mesa_hist(
                logs_dir / "history.data", [(1, 0.0, 0.0, 3.7, 1.0)]
            )
            _write_mesa_hist(
                logs_dir / "map_history.data", [(1, 0.0, 0.0, 3.7, 1.0)]
            )
            return {
                "termination_code": "max_age",
                "total_steps": 1,
                "total_retries": 0,
                "stages": [
                    {
                        "inlist_name": "inlist_p1",
                        "model_number": 1,
                        "num_retries": 0,
                        "total_num_solver_iterations": 2,
                        "total_num_solver_calls": 1,
                    }
                ],
            }
        assert "cp p1.mod ready.mod" in rn_text
        assert "inlist_p2" in rn_text
        staged_calls.append(("p2", rn_text))
        _write_mesa_hist(
            logs_dir / "history.data", [(2, 1.0e5, 0.1, 3.72, 2.0)]
        )
        return {
            "termination_code": "xa_central_lower_limit",
            "total_steps": 2,
            "total_retries": 1,
            "stages": [
                {
                    "inlist_name": "inlist_p2",
                    "model_number": 2,
                    "num_retries": 1,
                    "total_num_solver_iterations": 5,
                    "total_num_solver_calls": 2,
                }
            ],
        }

    monkeypatch.setattr(_rust, "trace_star_case", fake_trace_star)

    out_dir = tmp_path / "out_shared"
    rep = harness_runner.run_trace_inprocess("star", shared_case, out_dir)
    assert len(staged_calls) == 2
    assert rep["total_steps"] == 3
    assert rep["total_retries"] == 1
    assert rep["termination_code"] == "xa_central_lower_limit"
    assert runner_paths.stage_model_numbers(rep) == (1, 2)

    p1_hist = out_dir / "stage_logs" / "part_01_inlist_p1" / "history.data"
    p1_map = out_dir / "stage_logs" / "part_01_inlist_p1" / "map_history.data"
    p2_hist = out_dir / "stage_logs" / "part_02_inlist_p2" / "history.data"
    p2_map = out_dir / "stage_logs" / "part_02_inlist_p2" / "map_history.data"
    final_hist = out_dir / "LOGS" / "history.data"
    assert p1_hist.is_file() and p1_map.is_file()
    assert p2_hist.is_file() and not p2_map.is_file()
    assert final_hist.read_bytes() == p2_hist.read_bytes()
    assert p1_hist.read_bytes() != p2_hist.read_bytes()
    assert runner_paths.locate_written_history("star", out_dir, True) == (
        final_hist
    )
    assert runner_paths._sole_history(out_dir) is True

    # Stale stage_logs/ is removed cleanly at the start of a fresh run.
    runner_paths._clear_stale_history_outputs(out_dir, True)
    assert not (out_dir / "stage_logs").exists()

    # Cases with distinct per-stage LOGS_* directories stay direct (no snap).
    distinct_case = tmp_path / "suite" / "multi_distinct"
    distinct_case.mkdir(parents=True)
    (distinct_case / "rn").write_text(
        "do_one inlist_a a.mod LOGS_a\ndo_one inlist_b b.mod LOGS_b\n",
        encoding="utf-8",
    )
    (distinct_case / "inlist_a").write_text("! a\n", encoding="utf-8")
    (distinct_case / "inlist_b").write_text("! b\n", encoding="utf-8")
    direct_calls: list[str] = []

    def fake_distinct(
        case_dir: str, out_target: str, **kwargs: object
    ) -> dict[str, object]:
        direct_calls.append(case_dir)
        return {"termination_code": "max_age", "total_steps": 2, "stages": []}

    monkeypatch.setattr(_rust, "trace_star_case", fake_distinct)
    out_distinct = tmp_path / "out_distinct"
    _stage_logs_runner.run_star_case_with_stage_logs(
        distinct_case, out_distinct
    )
    assert direct_calls == [str(distinct_case)]
    assert not (out_distinct / "stage_logs").exists()


def test_stage_logs_runner_keeps_rust_worker_free_of_jax() -> None:
    """Importing ``spyres.testing.harness._stage_logs_runner`` skips JAX."""
    import os
    import sys

    src_root = str(case_manifest.repo_root() / "src")
    env = dict(os.environ, PYTHONPATH=src_root, SPYRES_WORKER_RUST_ONLY="1")
    probe = (
        "import json, sys; "
        "from spyres.testing.harness import _stage_logs_runner; "
        "print(json.dumps({"
        "'jax': 'jax' in sys.modules, "
        "'mpl': 'matplotlib' in sys.modules, "
        "'plotting': 'spyres.plotting' in sys.modules, "
        "'compare': 'spyres.testing.compare' in sys.modules, "
        "'harness_runner': "
        "'spyres.testing.harness.harness_runner' in sys.modules, "
        "'harness_cli': 'spyres.testing.harness.cli' in sys.modules, "
        "'rust': 'spyres._rust' in sys.modules"
        "}))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    mods = json.loads(proc.stdout)
    assert mods["jax"] is False
    assert mods["mpl"] is False
    assert mods["plotting"] is False
    assert mods["compare"] is False
    assert mods["harness_runner"] is False
    assert mods["harness_cli"] is False
    assert mods["rust"] is True


@pytest.mark.parametrize(
    ("undeclared", "stale", "regressions", "problems", "expected"),
    [
        ([], [], False, False, 0),
        ([], ["star/a"], False, False, 3),
        (["star/b"], ["star/a"], False, False, 1),
        ([], ["star/a"], True, False, 1),
        ([], ["star/a"], False, True, 1),
        ([], [], True, False, 1),
    ],
)
def test_gate_status_reports_stale_gaps_alone_with_their_own_status(
    undeclared: list[str],
    stale: list[str],
    regressions: bool,
    problems: bool,
    expected: int,
) -> None:
    """A stale-gaps-only result maps to --stale-gap-status (#682)."""
    summary = {"undeclared_failures": undeclared, "stale_known_gaps": stale}
    assert (
        cli_common.gate_status(
            summary,
            has_regressions=regressions,
            has_problems=problems,
            stale_gap_status=3,
        )
        == expected
    )


def test_extract_reference_total_counts_uses_all_stage_totals(
    tmp_path: pathlib.Path,
) -> None:
    """Multi-stage traces compare total steps/retries from case_result.json."""
    ref_rel = "runs/star/ns_h/LOGS/history.data"
    _write_mesa_hist(
        tmp_path / ref_rel,
        [(1, 0.0, 0.1, 3.8, 1.0), (377, 1.0e6, 0.2, 3.81, 2.0)],
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="ns_h",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )

    # Multi-stage without case_result.json never substitutes final-stage steps.
    missing_steps, missing_ret = (
        _reference_paths.extract_reference_total_counts(
            spec,
            root_dir=tmp_path,
            mesa_stages=(119, 377),
        )
    )
    assert missing_steps is None
    assert missing_ret is None

    # Single-stage without case_result.json falls back to LOGS/history.data.
    single_steps, _ = _reference_paths.extract_reference_total_counts(
        spec,
        root_dir=tmp_path,
        mesa_stages=(377,),
    )
    assert single_steps == 377

    # With case_result.json, multi-stage totals override final-stage counts.
    cr_path = tmp_path / "runs" / "star" / "ns_h" / "case_result.json"
    cr_path.write_text(
        json.dumps(
            {
                "steps": 377,
                "total_steps_all_stages": 496,
                "retries": 2,
                "total_retries_all_stages": 4,
            }
        ),
        encoding="utf-8",
    )
    tot_steps, tot_ret = _reference_paths.extract_reference_total_counts(
        spec,
        root_dir=tmp_path,
        mesa_stages=(119, 377),
    )
    assert (tot_steps, tot_ret) == (496, 4)

    # Full record evaluation + round-trip preserves final vs all-stage counts.
    run_hist = tmp_path / "run" / "LOGS" / "history.data"
    _write_mesa_hist(
        run_hist,
        [(1, 0.0, 0.1, 3.8, 1.0), (377, 1.0e6, 0.2, 3.81, 2.0)],
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="ns_h",
        status="ok",
        termination_code="max_age",
        steps=496,
        retries=4,
        wall_time_sec=1.5,
        peak_rss_gb=0.4,
        history_path=run_hist,
        numerics_mode="strict",
    )
    rec = _case_verdict.evaluate_case_record(
        spec, {}, outcome, root_dir=tmp_path
    )
    assert rec.mesa_steps == 377
    assert rec.mesa_total_steps == 496
    assert rec.mesa_total_retries == 4

    mini_manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    restored = report_inventory.records_from_stored_rows(
        mini_manifest,
        {},
        {(spec.suite, spec.case): report_json.record_to_dict(rec)},
        base_dir=tmp_path,
    )
    assert len(restored) == 1
    assert restored[0].mesa_total_steps == 496
    assert restored[0].mesa_total_retries == 4

    progress = report_inventory.format_harness_progress_line(1, 1, restored[0])
    assert "steps=496/496" in progress
    assert "steps=496/377" not in progress


def test_trace_summary_line_and_cli_show_multistage_totals(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Trace CLI summary reports all-stage step/retry totals (496/496)."""
    known = report_inventory.format_trace_summary_line(
        suite="star",
        case="ns_h",
        status="ok",
        termination_code="max_age",
        steps=496,
        retries=4,
        wall_time_sec=2.0,
        peak_rss_gb=0.5,
        history_path=tmp_path / "LOGS" / "history.data",
        mesa_total_steps=496,
        mesa_total_retries=4,
    )
    assert "steps=496/496 retries=4/4" in known

    unknown = report_inventory.format_trace_summary_line(
        suite="star",
        case="ns_h",
        status="ok",
        termination_code="max_age",
        steps=496,
        retries=4,
        wall_time_sec=2.0,
        peak_rss_gb=0.5,
        history_path=None,
    )
    assert "steps=496 retries=4" in unknown
    assert "/None" not in unknown

    fake_case = tmp_path / "case_ns_h"
    fake_case.mkdir()
    ref_case = tmp_path / "ref_ns_h"
    ref_case.mkdir()
    (ref_case / "case_result.json").write_text(
        json.dumps(
            {
                "steps": 377,
                "total_steps_all_stages": 496,
                "retries": 2,
                "total_retries_all_stages": 4,
            }
        ),
        encoding="utf-8",
    )
    run_hist = tmp_path / "out_ns_h" / "LOGS" / "history.data"
    _write_mesa_hist(run_hist, [(377, 1.0e6, 0.2, 3.81, 2.0)])

    monkeypatch.setattr(
        runner_paths,
        "resolve_case_dir",
        lambda _s, _c, mesa_dir=None: fake_case,
    )
    monkeypatch.setattr(
        _reference_paths,
        "resolve_full_reference_case_dir",
        lambda _s, _c, root_dir=None: ref_case,
    )
    monkeypatch.setattr(
        harness_runner,
        "run_traced_case",
        lambda suite, case_dir, out_dir, **kwargs: (
            _verdict_types.TraceRunOutcome(
                suite=suite,
                case=case_dir.name if case_dir.name == "ns_h" else "ns_h",
                status="ok",
                termination_code="max_age",
                steps=496,
                retries=4,
                wall_time_sec=1.25,
                peak_rss_gb=0.5,
                history_path=run_hist,
                numerics_mode="strict",
            )
        ),
    )

    rc = cli_trace.trace_main(
        ["star", "ns_h", "--out", str(tmp_path / "out_ns_h")]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "steps=496/496 retries=4/4" in out
    assert "steps=496/377" not in out
    assert "retries=4/2" not in out


def test_stage_logs_runner_stops_on_first_non_ok_stage_and_keeps_error(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-stage failures stop early and preserve failed stage status."""
    from spyres.testing.harness import _stage_logs_runner

    merged = _stage_logs_runner._merge_stage_reports(
        [
            {
                "case_name": "demo_multi",
                "status": "error",
                "termination": "min_timestep_limit",
                "termination_code": "min_timestep_limit",
                "error": "stage 1 dt crash",
                "passed": False,
                "total_steps": 5,
                "total_retries": 1,
                "stages": [{"inlist_name": "inlist_1", "model_number": 5}],
            },
            {
                "case_name": "demo_multi",
                "status": "ok",
                "termination": "max_age",
                "termination_code": "max_age",
                "passed": True,
                "total_steps": 10,
                "total_retries": 0,
                "stages": [{"inlist_name": "inlist_2", "model_number": 10}],
            },
        ]
    )
    assert merged["status"] == "error"
    assert merged["termination"] == "min_timestep_limit"
    assert merged["termination_code"] == "min_timestep_limit"
    assert merged["error"] == "stage 1 dt crash"
    assert merged["passed"] is False

    case_dir = tmp_path / "case_multi"
    case_dir.mkdir()
    (case_dir / "rn").write_text(
        "#!/bin/bash\n"
        "do_one inlist_stage1_header mid.mod\n"
        "do_one inlist_stage2_header final.mod\n",
        encoding="utf-8",
    )
    for iname in ("inlist_stage1_header", "inlist_stage2_header"):
        (case_dir / iname).write_text("&star_job\n/\n&controls\n/\n")

    out_dir = tmp_path / "out_multi"
    seen_inlists: list[str] = []

    def fake_trace_star_case(
        staged_dir: str,
        out_target: str,
        **_kwargs: object,
    ) -> dict[str, Any]:
        rn_txt = (pathlib.Path(staged_dir) / "rn").read_text(encoding="utf-8")
        seen_inlists.append(rn_txt)
        _write_mesa_hist(
            pathlib.Path(out_target) / "LOGS" / "history.data",
            [(1, 0.0, 0.1, 3.8, 1.0), (5, 1.0e5, 0.2, 3.81, 2.0)],
        )
        return {
            "case_name": "case_multi",
            "status": "error",
            "termination": "min_timestep_limit",
            "termination_code": "min_timestep_limit",
            "error": "stage 1 failed",
            "passed": False,
            "stages": [
                {
                    "inlist_name": "inlist_stage1_header",
                    "model_number": 5,
                    "num_retries": 1,
                    "total_num_solver_iterations": 20,
                    "total_num_solver_calls": 5,
                }
            ],
            "total_steps": 5,
            "total_retries": 1,
        }

    monkeypatch.setattr(_rust, "trace_star_case", fake_trace_star_case)
    rep = _stage_logs_runner.run_star_case_with_stage_logs(
        case_dir, out_dir, skip_optional=True
    )
    assert len(seen_inlists) == 1
    assert "inlist_stage1_header" in seen_inlists[0]
    assert rep["status"] == "error"
    assert rep["termination_code"] == "min_timestep_limit"
    assert rep["error"] == "stage 1 failed"
    assert rep["passed"] is False

    seen_inlists.clear()
    outcome = harness_runner.run_traced_case("star", case_dir, out_dir)
    assert len(seen_inlists) == 1
    assert outcome.status == "error"
    assert outcome.termination_code == "min_timestep_limit"
    assert outcome.error_message == "stage 1 failed"


def test_runs_reference_with_non_runs_layout_returns_full_compare_error(
    tmp_path: pathlib.Path,
) -> None:
    """A runs/ reference with a non-runs run file errors, never subsets."""
    ref_rel = "runs/star/demo_layout/LOGS/history.data"
    rows = [
        (1, 0.0, 0.1, 3.8, 1.0),
        (2, 1.0e6, 0.2, 3.81, 2.0),
    ]
    _write_mesa_hist(tmp_path / ref_rel, rows)
    _write_mesa_hist(
        tmp_path / "runs/star/demo_layout/stage_logs/part_01/history.data",
        rows,
    )
    bad_run_file = tmp_path / "run_flat" / "flat_history.data"
    _write_mesa_hist(bad_run_file, rows)

    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_layout",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo_layout",
        status="ok",
        termination_code="max_age",
        steps=2,
        stage_steps=(1, 2),
        stages_total=2,
        stage_reached=2,
        retries=0,
        wall_time_sec=0.2,
        peak_rss_gb=0.1,
        history_path=bad_run_file,
        numerics_mode="strict",
    )
    rec = _case_verdict.evaluate_case_record(
        spec, {}, outcome, root_dir=tmp_path
    )
    assert rec.full_comparison is not None
    assert rec.full_comparison.status == "error"
    assert rec.full_comparison.bit_identical is False
    assert rec.full_comparison.first_diff is not None
    assert rec.full_comparison.first_diff.kind == "missing_run_dir"
    assert rec.verdict == "fail (undeclared)"
    assert rec.is_undeclared_failure is True


def test_end_to_end_verdict_fails_on_one_ulp_missing_col_and_missing_part(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end verdict fails on 1-ULP diff, missing col, and missing part."""
    import math

    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_e2e"): (2, 2)},
    )
    ref_rel = "runs/star/demo_e2e/LOGS/history.data"
    stage1_rows = [(1, 0.0, 0.1, 3.8, 1.0), (2, 1.0e5, 0.15, 3.805, 1.5)]
    stage2_rows = [(1, 1.0e5, 0.2, 3.81, 2.0), (2, 2.0e5, 0.3, 3.82, 3.0)]
    ref_root = tmp_path / "runs" / "star" / "demo_e2e"
    _write_mesa_hist(ref_root / "LOGS" / "history.data", stage2_rows)
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_e2e",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )

    def _outcome(run_dir: pathlib.Path) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case="demo_e2e",
            status="ok",
            termination_code="max_age",
            steps=2,
            stage_steps=(2, 2),
            stages_total=2,
            stage_reached=2,
            retries=0,
            wall_time_sec=0.3,
            peak_rss_gb=0.1,
            history_path=run_dir / "LOGS" / "history.data",
            numerics_mode="strict",
        )

    # Baseline clean match passes strictly.
    run_ok = tmp_path / "run_ok"
    _write_mesa_hist(run_ok / "LOGS" / "history.data", stage2_rows)
    _write_mesa_hist(
        run_ok / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    rec_ok = _case_verdict.evaluate_case_record(
        spec, {}, _outcome(run_ok), root_dir=tmp_path
    )
    assert rec_ok.verdict == "pass (history only)"
    assert rec_ok.bit_identical is True

    # (a) 1-ULP difference in log_L fails strict verdict with ulp_diff == 1.
    run_ulp = tmp_path / "run_ulp"
    ulp_rows = [
        stage2_rows[0],
        (2, 2.0e5, math.nextafter(0.3, math.inf), 3.82, 3.0),
    ]
    _write_mesa_hist(run_ulp / "LOGS" / "history.data", ulp_rows)
    _write_mesa_hist(
        run_ulp / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    rec_ulp = _case_verdict.evaluate_case_record(
        spec, {}, _outcome(run_ulp), root_dir=tmp_path
    )
    assert rec_ulp.verdict == "fail (not bit-identical)"
    assert rec_ulp.bit_identical is False
    assert rec_ulp.is_undeclared_failure is True
    assert rec_ulp.first_diff is not None
    assert rec_ulp.first_diff.column == "log_L"
    assert rec_ulp.first_diff.ulp_diff == 1

    # (b) Missing column (extra_col omitted) fails strict verdict.
    run_col = tmp_path / "run_col"
    _write_mesa_hist(
        run_col / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    cols_short = ("model_number", "star_age", "log_L", "log_Teff")
    lines_short = [
        " ".join(f"{i:24d}" for i in range(1, 4)),
        " ".join(f"{k:>24s}" for k in ("version_number", "compiler", "build")),
        " ".join(f"{v:>24s}" for v in ('"r26.4.1"', '"gfortran"', '"15.2.0"')),
        "",
        " ".join(f"{i:24d}" for i in range(1, len(cols_short) + 1)),
        " ".join(f"{c:>24s}" for c in cols_short),
        *(
            f"{m:24d} {age:24.16e} {ll:24.16e} {lt:24.16e}"
            for m, age, ll, lt, _ in stage2_rows
        ),
    ]
    (run_col / "LOGS").mkdir(parents=True, exist_ok=True)
    (run_col / "LOGS" / "history.data").write_text(
        "\n".join(lines_short) + "\n", encoding="utf-8"
    )
    rec_col = _case_verdict.evaluate_case_record(
        spec, {}, _outcome(run_col), root_dir=tmp_path
    )
    assert rec_col.verdict == "fail (not bit-identical)"
    assert rec_col.bit_identical is False
    assert rec_col.is_undeclared_failure is True
    assert rec_col.first_diff is not None
    assert rec_col.first_diff.kind == "missing_column"
    assert rec_col.first_diff.column == "extra_col"

    # (c) Missing part (stage_logs absent on run side) fails explicitly.
    run_part = tmp_path / "run_part"
    _write_mesa_hist(run_part / "LOGS" / "history.data", stage2_rows)
    rec_part = _case_verdict.evaluate_case_record(
        spec, {}, _outcome(run_part), root_dir=tmp_path
    )
    assert rec_part.verdict == "fail (missing stage_logs)"
    assert rec_part.bit_identical is False
    assert rec_part.is_undeclared_failure is True
    assert rec_part.first_diff is not None
    assert rec_part.first_diff.kind == "asymmetric_stage_logs"


def test_strict_pass_enforces_per_stage_step_counts(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enforced strict pass rejects any per-stage or stage-count mismatch."""
    ref_rel = "runs/star/demo_steps/LOGS/history.data"
    stage1_rows = [(1, 0.0, 0.1, 3.8, 1.0), (10, 1.0e5, 0.15, 3.805, 1.5)]
    stage2_rows = [(11, 1.0e5, 0.2, 3.81, 2.0), (20, 2.0e5, 0.25, 3.815, 2.5)]
    stage3_rows = [(31, 2.0e5, 0.3, 3.82, 3.0), (35, 3.0e5, 0.35, 3.825, 3.5)]
    ref_root = tmp_path / "runs" / "star" / "demo_steps"
    _write_mesa_hist(ref_root / "LOGS" / "history.data", stage3_rows)
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_02_inlist_2" / "history.data",
        stage2_rows,
    )
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_03_inlist_3" / "history.data",
        stage3_rows,
    )
    run_root = tmp_path / "run_steps"
    _write_mesa_hist(run_root / "LOGS" / "history.data", stage3_rows)
    _write_mesa_hist(
        run_root / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    _write_mesa_hist(
        run_root / "stage_logs" / "part_02_inlist_2" / "history.data",
        stage2_rows,
    )
    _write_mesa_hist(
        run_root / "stage_logs" / "part_03_inlist_3" / "history.data",
        stage3_rows,
    )

    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_steps",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_steps"): (10, 20, 35)},
    )

    def _outcome(
        stage_steps: tuple[int, ...],
    ) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case="demo_steps",
            status="ok",
            termination_code="max_age",
            steps=25,
            stage_steps=stage_steps,
            stages_total=3,
            stage_reached=3,
            retries=0,
            wall_time_sec=0.3,
            peak_rss_gb=0.1,
            history_path=run_root / "LOGS" / "history.data",
            numerics_mode="strict",
        )

    rec_ok = _case_verdict.evaluate_case_record(
        spec,
        {},
        _outcome((10, 20, 35)),
        enforce_step_counts=True,
        root_dir=tmp_path,
    )
    assert rec_ok.verdict == "pass (history only)"
    assert rec_ok.bit_identical is True
    assert rec_ok.final_stage_steps == 5

    # Even with bit-identical history evidence, any stage mismatch or
    # missing/extra stage must fail the strict step-count gate.
    mismatches = (
        ((11, 20, 35), "stage 1 (11 vs 10)"),
        ((10, 19, 35), "stage 2 (19 vs 20)"),
        ((10, 20, 36), "stage 3 (36 vs 35)"),
        ((10, 20), "step count differs from MESA at stage 1 (10 vs 20)"),
        ((20, 35), "stage count differs from MESA (2 vs 3 stages)"),
        ((10, 20, 35, 40), "step count differs from MESA at stage 1"),
        ((), "no SPYRES stage step count"),
    )
    for bad_stages, expected_note in mismatches:
        rec_bad = _case_verdict.evaluate_case_record(
            spec,
            {},
            _outcome(bad_stages),
            enforce_step_counts=True,
            precomputed_full_comparison=rec_ok.full_comparison,
            root_dir=tmp_path,
        )
        assert rec_bad.verdict == "fail (step count)"
        assert rec_bad.is_undeclared_failure is True
        assert expected_note in rec_bad.error_message


def test_numerics_mode_fast_routes_to_diagnostic_and_roundtrips(
    tmp_path: pathlib.Path,
) -> None:
    """Non-strict numerics_mode cannot pass silently and round-trips cleanly."""
    rows = [(1, 0.0, 0.1, 3.8, 1.0), (2, 1.0e5, 0.2, 3.81, 2.0)]
    ref_rel = "runs/star/demo_diag/LOGS/history.data"
    _write_mesa_hist(tmp_path / ref_rel, rows)
    run_hist = tmp_path / "run_diag" / "LOGS" / "history.data"
    _write_mesa_hist(run_hist, rows)
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_diag",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo_diag",
        status="ok",
        termination_code="max_age",
        steps=2,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        stage_steps=(2,),
        stages_total=1,
        stage_reached=1,
        history_path=run_hist,
        numerics_mode="fast",
    )
    rec = _case_verdict.evaluate_case_record(
        spec, {}, outcome, enforce_step_counts=False, root_dir=tmp_path
    )
    assert rec.bit_identical is None
    assert rec.is_diagnostic is True
    assert rec.numerics_mode == "fast"
    assert rec.run_mode == "diagnostic (numerics_mode=fast)"
    assert rec.verdict == "diagnostic (numerics_mode=fast)"
    assert rec.is_undeclared_failure is True

    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    roundtrip = report_inventory.records_from_stored_rows(
        manifest,
        {},
        {(spec.suite, spec.case): report_json.record_to_dict(rec)},
    )
    assert len(roundtrip) == 1
    assert roundtrip[0].numerics_mode == "fast"
    assert roundtrip[0].run_mode == "diagnostic (numerics_mode=fast)"
    assert roundtrip[0].verdict == "diagnostic (numerics_mode=fast)"

    capped_outcome = dataclasses.replace(
        outcome, termination_code="max_steps_cap"
    )
    rec_smoke = _case_verdict.evaluate_case_record(
        spec,
        {},
        capped_outcome,
        max_steps=5,
        enforce_step_counts=False,
        root_dir=tmp_path,
    )
    assert rec_smoke.verdict.startswith("smoke: 2 steps (numerics_mode=fast)")
    assert rec_smoke.is_diagnostic is True
    assert rec_smoke.bit_identical is None


def test_strict_pass_enforces_stage_step_counts_even_with_enforce_false(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bit-identical history cannot pass when stage step counts differ."""
    rows = [(1, 0.0, 0.1, 3.8, 1.0), (2, 1.0e5, 0.2, 3.81, 2.0)]
    ref_root = tmp_path / "runs" / "star" / "demo_strict_steps"
    run_root = tmp_path / "run_strict_steps"
    ref_rel = "runs/star/demo_strict_steps/LOGS/history.data"
    run_hist = run_root / "LOGS" / "history.data"
    for root_dir in (ref_root, run_root):
        _write_mesa_hist(root_dir / "LOGS" / "history.data", rows)
        for idx in (1, 2, 3):
            _write_mesa_hist(
                root_dir
                / "stage_logs"
                / f"part_{idx:02d}_inlist_{idx}"
                / "history.data",
                rows,
            )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_strict_steps",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_strict_steps"): (10, 20, 35)},
    )
    rec_bad = _case_verdict.evaluate_case_record(
        spec,
        {},
        _verdict_types.TraceRunOutcome(
            suite="star",
            case="demo_strict_steps",
            status="ok",
            termination_code="max_age",
            steps=66,
            retries=0,
            wall_time_sec=0.1,
            peak_rss_gb=0.1,
            stage_steps=(10, 20, 36),
            stages_total=3,
            stage_reached=3,
            history_path=run_hist,
            numerics_mode="strict",
        ),
        enforce_step_counts=False,
        root_dir=tmp_path,
    )
    assert rec_bad.verdict == "fail (step count)"
    assert rec_bad.is_undeclared_failure is True
    assert "stage 3 (36 vs 35)" in rec_bad.error_message


def test_stage_logs_runner_errors_without_rglob_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Shared-LOGS runner errors if expected history.data is absent."""
    from spyres.testing.harness import _stage_logs_runner

    case_dir = tmp_path / "suite" / "multi_missing"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "do_one inlist_p1 p1.mod\ndo_one inlist_p2 final.mod\n",
        encoding="utf-8",
    )
    (case_dir / "inlist_p1").write_text("! p1\n", encoding="utf-8")
    (case_dir / "inlist_p2").write_text("! p2\n", encoding="utf-8")
    (case_dir / "p1.mod").write_text("seed\n", encoding="utf-8")

    def fake_trace_star(
        _case_dir: str,
        out_target: str,
        **_kwargs: object,
    ) -> dict[str, object]:
        rogue = pathlib.Path(out_target) / "rogue_logs" / "history.data"
        _write_mesa_hist(rogue, [(1, 0.0, 0.0, 3.7, 1.0)])
        return {
            "status": "ok",
            "termination_code": "max_age",
            "total_steps": 1,
            "total_retries": 0,
            "stages": [
                {
                    "inlist_name": "inlist_p1",
                    "model_number": 1,
                    "num_retries": 0,
                    "total_num_solver_iterations": 1,
                    "total_num_solver_calls": 1,
                }
            ],
        }

    monkeypatch.setattr(_rust, "trace_star_case", fake_trace_star)
    out_dir = tmp_path / "out_missing"
    rep = _stage_logs_runner.run_star_case_with_stage_logs(case_dir, out_dir)
    assert rep["status"] == "error"
    assert rep["passed"] is False
    assert "expected stage history file missing: LOGS/history.data" in str(
        rep.get("error", "")
    )


def test_multistage_case_report_reports_matching_scope_step_pairs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Case table JSON and Markdown pair per-stage counts on matching scope."""
    ref_rel = "runs/star/demo_nsh/LOGS/history.data"
    stage1_rows = [(1, 0.0, 0.1, 3.8, 1.0), (119, 1.0e5, 0.15, 3.805, 1.5)]
    stage2_rows = [(1, 1.0e5, 0.2, 3.81, 2.0), (377, 2.0e5, 0.3, 3.82, 3.0)]
    ref_root = tmp_path / "runs" / "star" / "demo_nsh"
    _write_mesa_hist(ref_root / "LOGS" / "history.data", stage2_rows)
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    _write_mesa_hist(
        ref_root / "stage_logs" / "part_02_inlist_2" / "history.data",
        stage2_rows,
    )
    run_root = tmp_path / "run_nsh"
    _write_mesa_hist(run_root / "LOGS" / "history.data", stage2_rows)
    _write_mesa_hist(
        run_root / "stage_logs" / "part_01_inlist_1" / "history.data",
        stage1_rows,
    )
    _write_mesa_hist(
        run_root / "stage_logs" / "part_02_inlist_2" / "history.data",
        stage2_rows,
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_nsh",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_nsh"): (119, 377)},
    )
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo_nsh",
        status="ok",
        termination_code="max_age",
        steps=496,
        stage_steps=(119, 377),
        stages_total=2,
        stage_reached=2,
        retries=0,
        wall_time_sec=0.4,
        peak_rss_gb=0.1,
        history_path=run_root / "LOGS" / "history.data",
        numerics_mode="strict",
    )
    rec = _case_verdict.evaluate_case_record(
        spec, {}, outcome, enforce_step_counts=True, root_dir=tmp_path
    )
    assert rec.verdict == "pass (history only)"
    assert rec.steps == 496
    assert rec.mesa_steps == 377
    assert rec.final_stage_steps == 377

    row = report_json.record_to_dict(rec)
    assert row["steps"] == 496
    assert row["mesa_steps"] == 377
    assert row["final_stage_steps"] == 377
    assert row["steps_pair"] == "[119, 377] ([119, 377])"
    assert row["stage_step_pairs"] == [
        {"stage": 1, "spyres": 119, "mesa": 119, "delta": 0},
        {"stage": 2, "spyres": 377, "mesa": 377, "delta": 0},
    ]

    payload = report_json.build_report_payload(
        manifest, [rec], {}, numerics_mode="strict"
    )
    assert payload["cases"][0]["steps_pair"] == "[119, 377] ([119, 377])"
    assert payload["cases"][0]["stage_step_pairs"] == row["stage_step_pairs"]

    md = report_markdown.render_case_table_markdown(manifest, [rec])
    assert "[119, 377] ([119, 377])" in md
    assert "496 (377)" not in md

    (rebuilt,) = report_inventory.records_from_stored_rows(
        manifest,
        {},
        {spec.key: row},
        base_dir=tmp_path,
        enforce_step_counts=True,
    )
    assert rebuilt.final_stage_steps == 377
    assert rebuilt.verdict == "pass (history only)"

    # Multi-stage early stop without MESA stage counts avoids scalar fallback.
    early = dataclasses.replace(
        rec,
        stages_total=3,
        stage_steps=(119,),
        mesa_stage_steps=(),
    )
    assert report_sections._fmt_steps_pair(early) == "[119] (-)"
    assert (
        report_sections._fmt_steps_pair(
            dataclasses.replace(early, stage_steps=())
        )
        == "-"
    )
    assert report_sections.stage_step_pairs((), (119, 377)) == [
        {"stage": 1, "spyres": None, "mesa": 119, "delta": None},
        {"stage": 2, "spyres": None, "mesa": 377, "delta": None},
    ]


def test_missing_numerics_mode_defaults_to_unknown_and_cannot_pass(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absent numerics_mode defaults to 'unknown' and never passes."""
    rows = [(1, 0.0, 0.1, 3.8, 1.0), (2, 1.0e5, 0.2, 3.81, 2.0)]
    ref_rel = "runs/star/demo_unknown_mode/LOGS/history.data"
    _write_mesa_hist(tmp_path / ref_rel, rows)
    run_hist = tmp_path / "run_unknown" / "LOGS" / "history.data"
    _write_mesa_hist(run_hist, rows)
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_unknown_mode",
        reference_status="mesa_26_4_1",
        reference_path=ref_rel,
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.01},
        track_tolerances={"log_L": 0.01},
    )
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "demo_unknown_mode"): (2,)},
    )
    omitted = _verdict_types.TraceRunOutcome(
        suite="star",
        case="demo_unknown_mode",
        status="ok",
        termination_code="max_age",
        steps=2,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        stage_steps=(2,),
        stages_total=1,
        stage_reached=1,
        history_path=run_hist,
    )
    assert omitted.numerics_mode == "unknown"
    rec = _case_verdict.evaluate_case_record(
        spec, {}, omitted, root_dir=tmp_path
    )
    assert rec.verdict == "diagnostic (numerics_mode=unknown)"
    assert rec.is_diagnostic is True
    assert rec.bit_identical is None
    assert rec.is_undeclared_failure is True

    not_run = _case_verdict.evaluate_case_record(
        spec, {}, None, root_dir=tmp_path
    )
    assert not_run.executed is False
    assert not_run.numerics_mode == "unknown"
    assert not_run.is_diagnostic is False

    strict_rec = _case_verdict.evaluate_case_record(
        spec,
        {},
        dataclasses.replace(omitted, numerics_mode="strict"),
        root_dir=tmp_path,
    )
    assert strict_rec.verdict == "pass (history only)"
    row_no_mode = report_json.record_to_dict(strict_rec)
    row_no_mode.pop("numerics_mode", None)
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1", zenodo_record="19722306", cases=(spec,)
    )
    (rebuilt,) = report_inventory.records_from_stored_rows(
        manifest, {}, {spec.key: row_no_mode}, base_dir=tmp_path
    )
    assert rebuilt.numerics_mode == "unknown"
    assert rebuilt.verdict == "diagnostic (numerics_mode=unknown)"
    assert rebuilt.bit_identical is None
    assert rebuilt.is_undeclared_failure is True


def test_stage_logs_runner_preserves_history_across_stages_for_append(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Shared-LOGS runner clears stale logs once and keeps append state."""
    from spyres.testing.harness import _stage_logs_runner

    case_dir = tmp_path / "suite" / "multi_append"
    case_dir.mkdir(parents=True)
    (case_dir / "rn").write_text(
        "do_one inlist_p1 p1.mod\n"
        "do_one inlist_p2 p2.mod\n"
        "do_one inlist_p3 final.mod\n",
        encoding="utf-8",
    )
    for iname in ("inlist_p1", "inlist_p2", "inlist_p3"):
        (case_dir / iname).write_text("! stage\n", encoding="utf-8")

    out_dir = tmp_path / "out_append"
    _write_mesa_hist(
        out_dir / "LOGS" / "history.data",
        [(999, 9.0e9, 0.9, 3.9, 9.0)],
    )

    def _stage_report(inlist_name: str, mnum: int) -> dict[str, Any]:
        return {
            "status": "ok",
            "termination_code": "max_age",
            "total_steps": 1,
            "total_retries": 0,
            "stages": [
                {
                    "inlist_name": inlist_name,
                    "model_number": mnum,
                    "num_retries": 0,
                    "total_num_solver_iterations": 1,
                    "total_num_solver_calls": 1,
                }
            ],
        }

    def fake_trace_star(
        staged_dir: str,
        out_target: str,
        **_kwargs: object,
    ) -> dict[str, Any]:
        rn_text = (pathlib.Path(staged_dir) / "rn").read_text(encoding="utf-8")
        hist_path = pathlib.Path(out_target) / "LOGS" / "history.data"
        if "inlist_p1" in rn_text:
            assert not hist_path.exists()
            _write_mesa_hist(hist_path, [(1, 0.0, 0.0, 3.7, 1.0)])
            (pathlib.Path(staged_dir) / "p1.mod").write_text(
                "p1\n", encoding="utf-8"
            )
            return _stage_report("inlist_p1", 1)
        if "inlist_p2" in rn_text:
            assert hist_path.is_file()
            tmp_row = tmp_path / "append_row.data"
            _write_mesa_hist(tmp_row, [(2, 1.0e5, 0.1, 3.75, 2.0)])
            appended_lines = tmp_row.read_text(encoding="utf-8").splitlines()
            with hist_path.open("a", encoding="utf-8") as fh:
                fh.write(appended_lines[6] + "\n")
            (pathlib.Path(staged_dir) / "p2.mod").write_text(
                "p2\n", encoding="utf-8"
            )
            return _stage_report("inlist_p2", 2)
        assert "inlist_p3" in rn_text
        _write_mesa_hist(hist_path, [(3, 2.0e5, 0.2, 3.8, 3.0)])
        (pathlib.Path(staged_dir) / "final.mod").write_text(
            "p3\n", encoding="utf-8"
        )
        return _stage_report("inlist_p3", 3)

    monkeypatch.setattr(_rust, "trace_star_case", fake_trace_star)
    rep = _stage_logs_runner.run_star_case_with_stage_logs(case_dir, out_dir)
    assert rep["status"] == "ok"

    def _models(path: pathlib.Path) -> list[int]:
        tbl = history_types.load_history_file(path)
        return [int(v) for v in tbl.columns["model_number"]]

    slogs = out_dir / "stage_logs"
    assert _models(slogs / "part_01_inlist_p1" / "history.data") == [1]
    assert _models(slogs / "part_02_inlist_p2" / "history.data") == [1, 2]
    assert _models(slogs / "part_03_inlist_p3" / "history.data") == [3]
    assert _models(out_dir / "LOGS" / "history.data") == [3]


def _make_slim_test_fixtures() -> tuple[
    case_manifest.CaseManifestEntry,
    history_types.HistoryComparison,
    fhc_types.FullHistoryComparison,
]:
    """Create a synthetic manifest entry, history diff, and FHC bundle."""
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo_slim",
        reference_status="mesa_26_4_1",
        reference_path="runs/star/demo_slim/LOGS/history.data",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"rel_star_age": 1.0e-3, "log_L": 1.0e-3},
        track_tolerances={"log_L": 1.0e-3},
    )
    comp = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=4,
        run_rows=4,
        overlap_min=0.0,
        overlap_max=10.0,
        final_diffs={
            "star_age": 0.0,
            "rel_star_age": 0.0,
            "log_L": 0.0,
            "unused_col": 0.0,
        },
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(
            history_types.TrackDeviation(
                column="log_L",
                max_abs_diff=0.0,
                median_abs_diff=0.0,
                x_at_max=0.0,
                tolerance=1.0e-3,
                within_tolerance=True,
                max_rel_diff=0.0,
            ),
            history_types.TrackDeviation(
                column="unused_col",
                max_abs_diff=0.0,
                median_abs_diff=0.0,
                x_at_max=0.0,
                tolerance=None,
                within_tolerance=True,
                max_rel_diff=0.0,
            ),
        ),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=10.0,
        final_run_values={"log_rel_run_E_err": -9.5},
        final_ref_values={"log_rel_run_E_err": -9.5},
    )
    cols = ("model_number", "star_age", "log_L", "unused_col")
    part = fhc_types.PartComparison(
        part="LOGS/history.data",
        ref_path="LOGS/history.data",
        run_path="LOGS/history.data",
        reference_kind="full",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        ref_rows=4,
        run_rows=4,
        compared_rows=4,
        identical_rows=4,
        ref_columns=cols,
        run_columns=cols,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        shared_cols=len(cols),
        identical_cols=len(cols),
        first_diff=None,
        max_abs_diff_per_col={c: 0.0 for c in cols},
        max_rel_diff_per_col={c: 0.0 for c in cols},
        max_ulp_diff_per_col={c: 0 for c in cols},
        differing_columns=(),
    )
    full = fhc_types.FullHistoryComparison(
        suite="star",
        case="demo_slim",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part=part.part,
        identical_rows=4,
        total_ref_rows=4,
        total_run_rows=4,
        compared_rows=4,
        identical_cols=len(cols),
        total_ref_cols=len(cols),
        total_run_cols=len(cols),
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col=dict(part.max_abs_diff_per_col),
        max_rel_diff_per_col=dict(part.max_rel_diff_per_col),
        max_ulp_diff_per_col=dict(part.max_ulp_diff_per_col),
        differing_columns=(),
        parts=(part,),
    )
    return spec, comp, full


def _make_record_from_parts(
    spec: case_manifest.CaseManifestEntry,
    comp: history_types.HistoryComparison,
    full: fhc_types.FullHistoryComparison,
    *,
    verdict: str = "pass",
) -> _verdict_types.CaseHarnessRecord:
    return _verdict_types.CaseHarnessRecord(
        suite=spec.suite,
        case=spec.case,
        reference_status=spec.reference_status,
        reference_path=spec.reference_path,
        required_termination=spec.required_termination,
        verdict=verdict,
        numerics_mode="strict",
        executed=True,
        run_status="ok",
        observed_termination=spec.required_termination,
        termination_matches=True,
        steps=4,
        retries=0,
        iters=4,
        mean_iters=1.0,
        mesa_steps=4,
        mesa_retries=0,
        mesa_iters=4,
        mesa_mean_iters=1.0,
        mesa_iters_rows=4,
        stage_steps=(4,),
        mesa_stage_steps=(4,),
        wall_time_sec=1.2,
        peak_rss_gb=0.5,
        known_gap_issue="",
        known_gap_reason="",
        comparison=comp,
        full_comparison=full,
    )


def test_build_deterministic_baseline_payload_preserves_non_qualifying() -> (
    None
):
    """Non-bit-identical or diagnostic rows stay byte-for-byte identical."""
    spec_ok, comp_ok, full_ok = _make_slim_test_fixtures()
    spec_div = dataclasses.replace(spec_ok, case="demo_div")
    part_div = dataclasses.replace(
        full_ok.parts[0],
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        identical_rows=3,
        identical_cols=3,
        differing_columns=("unused_col",),
        max_abs_diff_per_col={
            **full_ok.max_abs_diff_per_col,
            "unused_col": 1.0e-5,
        },
    )
    full_div = dataclasses.replace(
        full_ok,
        case="demo_div",
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        identical_rows=3,
        identical_cols=3,
        differing_columns=("unused_col",),
        max_abs_diff_per_col=dict(part_div.max_abs_diff_per_col),
        parts=(part_div,),
    )
    spec_miss = dataclasses.replace(spec_ok, case="demo_missing_col")
    part_miss = dataclasses.replace(
        full_ok.parts[0],
        columns_only_in_ref=("missing_col",),
    )
    full_miss = dataclasses.replace(
        full_ok,
        case="demo_missing_col",
        columns_only_in_ref=("missing_col",),
        parts=(part_miss,),
    )

    rec_ok = _make_record_from_parts(spec_ok, comp_ok, full_ok, verdict="pass")
    rec_div = _make_record_from_parts(
        spec_div, comp_ok, full_div, verdict="fail (not bit-identical)"
    )
    rec_miss = _make_record_from_parts(
        spec_miss, comp_ok, full_miss, verdict="fail (not bit-identical)"
    )

    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec_ok, spec_div, spec_miss),
    )
    det = report_json.build_deterministic_baseline_payload(
        manifest, [rec_ok, rec_div, rec_miss], {}
    )
    rows = {r["case"]: r for r in det["cases"]}

    row_ok = rows["demo_slim"]
    assert row_ok["comparison"]["slimmed"] is True
    assert "unused_col" not in row_ok["comparison"]["final_diffs"]
    assert all(
        d["column"] != "unused_col"
        for d in row_ok["comparison"]["track_deviations"]
    )
    assert row_ok["comparison"]["final_run_values"] == {
        "log_rel_run_E_err": -9.5
    }
    assert "max_abs_diff_per_col" not in row_ok["full_history_comparison"]
    assert "ref_columns" not in row_ok["full_history_comparison"]["parts"][0]
    assert row_ok["full_history_comparison"]["parts"][0]["total_ref_cols"] == 4

    for non_q_case, non_q_rec in (
        ("demo_div", rec_div),
        ("demo_missing_col", rec_miss),
    ):
        expected = report_json.record_to_dict(
            dataclasses.replace(
                non_q_rec, wall_time_sec=0.0, peak_rss_gb=0.0, max_rss_gb=None
            )
        )
        assert "slimmed" not in rows[non_q_case]["comparison"]
        assert json.dumps(rows[non_q_case], allow_nan=False) == json.dumps(
            expected, allow_nan=False
        )


def test_slimmed_baseline_raises_loudly_on_new_tolerance_column(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Adding tolerances on a stripped column raises ValueError loudly."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {
            ("star", "demo_slim"): (4,),
            ("binary", "demo_bin_slim"): (4,),
        },
    )
    spec_star, comp_star, full_star = _make_slim_test_fixtures()
    spec_bin = case_manifest.CaseManifestEntry(
        suite="binary",
        case="demo_bin_slim",
        reference_status="mesa_26_4_1",
        reference_path="runs/binary/demo_bin_slim/binary_history.data",
        required_termination="max_age",
        independent_var="age",
        final_tolerances={"rel_age": 1.0e-3},
        track_tolerances={},
        component_independent_var="star_age",
        component_final_tolerances={"rel_star_age": 1.0e-3},
        component_track_tolerances={"log_L": 1.0e-3},
    )
    comp_bin = dataclasses.replace(
        comp_star,
        independent_var="age",
        final_diffs={**comp_star.final_diffs, "age": 0.0, "rel_age": 0.0},
    )
    full_bin = dataclasses.replace(
        full_star, suite="binary", case="demo_bin_slim"
    )
    rec_star = _make_record_from_parts(spec_star, comp_star, full_star)
    rec_bin = dataclasses.replace(
        _make_record_from_parts(spec_bin, comp_bin, full_bin),
        component_comparisons={"LOGS1": comp_star},
    )

    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec_star, spec_bin),
    )
    det = report_json.build_deterministic_baseline_payload(
        manifest, [rec_star, rec_bin], {}
    )
    stored = {(r["suite"], r["case"]): r for r in det["cases"]}

    # Unmodified manifest reloads cleanly.
    reloaded = report_inventory.records_from_stored_rows(
        manifest, {}, stored, base_dir=tmp_path
    )
    assert [r.verdict for r in reloaded] == [
        "pass (history only)",
        "pass (history only)",
    ]

    # Adding a final tolerance column on main star case fails loudly.
    tight_star_final = dataclasses.replace(
        spec_star,
        final_tolerances={**spec_star.final_tolerances, "unused_col": 1.0e-4},
    )
    with pytest.raises(
        ValueError,
        match=(
            r"star/demo_slim.*final_tolerances=\['unused_col'\].*"
            r"regenerate benchmarks/history_harness/baseline_run_26_4_1\.json"
        ),
    ):
        report_inventory.records_from_stored_rows(
            dataclasses.replace(manifest, cases=(tight_star_final, spec_bin)),
            {},
            stored,
            base_dir=tmp_path,
        )

    # Adding a track tolerance column on main star case fails loudly.
    tight_star_track = dataclasses.replace(
        spec_star,
        track_tolerances={
            **spec_star.track_tolerances,
            "rel_unused_col": 1.0e-4,
        },
    )
    with pytest.raises(
        ValueError,
        match=(
            r"star/demo_slim.*track_tolerances=\['rel_unused_col'\].*"
            r"regenerate benchmarks/history_harness/baseline_run_26_4_1\.json"
        ),
    ):
        report_inventory.records_from_stored_rows(
            dataclasses.replace(manifest, cases=(tight_star_track, spec_bin)),
            {},
            stored,
            base_dir=tmp_path,
        )

    # Adding a zero-span track tolerance column also raises ValueError loudly.
    zero_span_comp = dataclasses.replace(
        history_types.comparison_from_dict(
            stored[("star", "demo_slim")]["comparison"]
        ),
        ref_span=0.0,
        overlap_min=0.0,
        overlap_max=0.0,
    )
    with pytest.raises(
        ValueError,
        match=(
            r"star/demo_slim.*track_tolerances=\['unused_col'\].*"
            r"regenerate benchmarks/history_harness/baseline_run_26_4_1\.json"
        ),
    ):
        history_compare.re_evaluate_comparison(
            zero_span_comp,
            dataclasses.replace(
                spec_star, track_tolerances={"unused_col": 1.0e-4}
            ),
        )

    # Adding a binary component tolerance fails loudly with the component tag.
    tight_bin = dataclasses.replace(
        spec_bin,
        component_track_tolerances={
            **spec_bin.component_track_tolerances,
            "unused_col": 1.0e-4,
        },
    )
    with pytest.raises(
        ValueError,
        match=(
            r"star/demo_bin_slim/LOGS1 \(component 'LOGS1'\).*"
            r"track_tolerances=\['unused_col'\].*"
            r"regenerate benchmarks/history_harness/baseline_run_26_4_1\.json"
        ),
    ):
        report_inventory.records_from_stored_rows(
            dataclasses.replace(manifest, cases=(spec_star, tight_bin)),
            {},
            stored,
            base_dir=tmp_path,
        )


def test_harness_merge_save_baseline_emits_slim_without_reinflating(
    tmp_path: pathlib.Path,
) -> None:
    """`harness merge --save-baseline` writes slim rows without re-inflating."""
    spec, comp, full = _make_slim_test_fixtures()
    rec = _make_record_from_parts(spec, comp, full)
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=(spec,),
    )
    manifest_path = tmp_path / "case_manifest.toml"
    manifest_path.write_text(
        "[metadata]\n"
        'mesa_release = "26.4.1"\n'
        'zenodo_record = "19722306"\n\n'
        "[[cases]]\n"
        f'suite = "{spec.suite}"\n'
        f'case = "{spec.case}"\n'
        f'reference_status = "{spec.reference_status}"\n'
        f'reference_path = "{spec.reference_path}"\n'
        f'required_termination = "{spec.required_termination}"\n'
        f'independent_var = "{spec.independent_var}"\n'
        "final_tolerances = { rel_star_age = 1.0e-3, log_L = 1.0e-3 }\n"
        "track_tolerances = { log_L = 1.0e-3 }\n",
        encoding="utf-8",
    )
    gaps_path = tmp_path / "known_gaps.toml"
    gaps_path.write_text("gaps = []\n", encoding="utf-8")

    # Shard report carries un-slimmed diagnostics (slim_bit_identical=False).
    shard_payload = report_json.build_report_payload(
        manifest, [rec], {}, slim_bit_identical=False
    )
    shard_payload["run"] = {
        "numerics_mode": "strict",
        "max_steps": None,
        "allow_unsupported_controls": False,
        "timeout_sec": 600.0,
        "short_budget_sec": None,
        "max_rss_gb": 5.5,
        "compare_artifacts": False,
        "shard": [1, 1],
        "short_budget_cases": [],
        "selected_cases": [f"{spec.suite}/{spec.case}"],
    }
    shard_file = tmp_path / "shard_1.json"
    shard_file.write_text(
        json.dumps(shard_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    saved_baseline = tmp_path / "baseline_candidate.json"
    rc = cli.main(
        [
            "harness",
            "merge",
            str(shard_file),
            "--manifest",
            str(manifest_path),
            "--known-gaps",
            str(gaps_path),
            "--json-out",
            str(tmp_path / "case_table.json"),
            "--markdown-out",
            str(tmp_path / "case_table.md"),
            "--save-baseline",
            str(saved_baseline),
        ]
    )
    assert rc == 0

    saved_text = saved_baseline.read_text(encoding="utf-8")
    saved = json.loads(saved_text)
    row = saved["cases"][0]
    assert row["comparison"]["slimmed"] is True
    assert "unused_col" not in row["comparison"]["final_diffs"]
    assert "max_abs_diff_per_col" not in row["full_history_comparison"]
    assert "ref_columns" not in row["full_history_comparison"]["parts"][0]
    assert row["full_history_comparison"]["parts"][0]["total_ref_cols"] == 4

    # Reloading and rebuilding must be idempotent without re-inflating.
    _, _, reloaded = report_inventory.build_manifest_inventory_records(
        manifest_path, gaps_path, saved_baseline
    )
    rebuilt = report_json.build_deterministic_baseline_payload(
        manifest, reloaded, {}, numerics_mode="strict"
    )
    assert json.dumps(rebuilt, indent=2, allow_nan=False) + "\n" == saved_text
