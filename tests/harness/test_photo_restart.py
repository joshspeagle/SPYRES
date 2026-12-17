# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of upstream's photo-restart check and SPYRES's status for it."""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import logging
import os
import pathlib
import struct

import pytest

from spyres.data import fetch
from spyres.testing.harness import (
    _case_verdict,
    _reference_paths,
    _verdict_types,
    baseline_regression,
    gap_markers,
    report_json,
    report_sections,
)
from spyres.testing.harness import case_manifest as cm
from spyres.testing.harness import photo_restart as pr
from spyres.testing.harness.cli import common as cli_common
from spyres.testing.harness.cli import harness as cli_harness

_DO1 = """\
# Slow cases
do_one ppisn "Successful test: evolved 100 days" "final.mod" x150
do_one 1M_pre_ms_to_wd "stop because log_L <= limit" "final.mod" auto
do_one 1.4M_ms_op_mono "successfully used OP_mono opacities" skip skip
#do_one commented_out "x" "final.mod" auto
do_one no_photo "test string"
"""


def test_do1_lines_give_each_case_its_final_model_and_restart_photo() -> None:
    got = pr.parse_do1_test_source(_DO1)
    assert set(got) == {
        "ppisn",
        "1M_pre_ms_to_wd",
        "1.4M_ms_op_mono",
        "no_photo",
    }
    assert got["ppisn"] == pr.RestartDirective("ppisn", "final.mod", "x150")
    assert got["1M_pre_ms_to_wd"].photo == "auto"
    assert got["1M_pre_ms_to_wd"].restarts
    assert not got["1.4M_ms_op_mono"].restarts
    assert got["no_photo"].photo == ""
    assert not got["no_photo"].restarts


def _write_photos(d: pathlib.Path, names: list[str]) -> None:
    """Write ``names`` oldest first, one second apart in modification time."""
    d.mkdir()
    for idx, name in enumerate(names):
        p = d / name
        p.write_bytes(b"photo")
        os.utime(p, ns=(10**9 * (100 + idx),) * 2)


def test_auto_photo_is_the_third_newest_by_modification_time(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(tmp_path / "photos", ["x100", "x050", "x150", "x200"])
    assert pr.antepenultimate_photo(tmp_path / "photos") == "x050"


def test_auto_photo_with_fewer_than_three_files_is_the_oldest(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(tmp_path / "photos", ["x100", "x200"])
    assert pr.antepenultimate_photo(tmp_path / "photos") == "x100"
    assert pr.antepenultimate_photo(tmp_path / "missing") is None


def test_binary_auto_photo_reads_b_files_and_drops_the_prefix(
    tmp_path: pathlib.Path,
) -> None:
    _write_photos(
        tmp_path / "photos",
        ["b_x100", "1_x100", "b_x150", "b_x200", "b_x250", "1_x250"],
    )
    assert pr.antepenultimate_photo(tmp_path / "photos", binary=True) == "x150"


def _history(path: pathlib.Path, models: list[int], tag: str = "") -> None:
    header = [
        "  1  2",
        "  version_number  compile",
        '  "r26.4.1"  "x"',
        "",
        "  1  2",
        "  model_number  star_age",
    ]
    rows = [f"  {m}  {m * 1.5}{tag if m == models[-1] else ''}" for m in models]
    path.write_text("\n".join(header + rows) + "\n", encoding="utf-8")


def _runs(tmp_path: pathlib.Path) -> tuple[pathlib.Path, ...]:
    full_mod, re_mod = tmp_path / "full.mod", tmp_path / "re.mod"
    full_mod.write_bytes(b"model")
    re_mod.write_bytes(b"model")
    full_h, re_h = tmp_path / "full.data", tmp_path / "re.data"
    _history(full_h, [1, 2, 3, 4, 5])
    _history(re_h, [4, 5])
    return full_mod, re_mod, full_h, re_h


def test_restart_matching_model_and_rows_after_the_photo_passes(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    assert pr.compare_restart(full_mod, re_mod, full_h, re_h, 3).status == (
        "pass"
    )


def test_restart_with_a_different_final_model_byte_fails(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    re_mod.write_bytes(b"modeL")
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "final model" in got.reason


def test_restart_with_a_different_history_row_fails(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    _history(re_h, [4, 5], tag="1")
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "row 2" in got.reason


def test_restart_that_stops_early_fails_on_row_count(
    tmp_path: pathlib.Path,
) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    _history(re_h, [4])
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert got.status == "fail"
    assert "1 history rows" in got.reason


def test_restart_without_a_final_model_fails(tmp_path: pathlib.Path) -> None:
    full_mod, re_mod, full_h, re_h = _runs(tmp_path)
    re_mod.unlink()
    got = pr.compare_restart(full_mod, re_mod, full_h, re_h, 3)
    assert (got.status, got.reason) == (
        "fail",
        "restart wrote no final model",
    )


def test_case_upstream_restarts_is_unsupported_and_skip_is_not_restarted() -> (
    None
):
    d = pr.parse_do1_test_source(_DO1)
    got = pr.check_status(d["ppisn"])
    assert (got.status, got.photo) == ("unsupported", "x150")
    assert got.reason == pr.UNSUPPORTED_REASON
    assert pr.check_status(d["1.4M_ms_op_mono"]).status == (
        "not restarted upstream"
    )


def test_case_missing_from_do1_test_source_is_unknown_not_skipped() -> None:
    got = pr.check_status(None)
    assert got.status == "unknown"
    assert got.reason == "case not in do1_test_source"


def test_missing_do1_test_source_raises_instead_of_reporting_no_restart(
    tmp_path: pathlib.Path,
) -> None:
    (tmp_path / "star" / "test_suite").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="do1_test_source"):
        pr.load_restart_directives(tmp_path, "star")
    rec = _executed("ppisn")
    with pytest.raises(FileNotFoundError):
        cli_harness._with_photo_restart([rec], str(tmp_path))


def test_harness_flag_attaches_each_executed_case_its_restart_status(
    tmp_path: pathlib.Path,
) -> None:
    for suite in ("star", "binary", "astero"):
        (tmp_path / suite / "test_suite").mkdir(parents=True)
    (tmp_path / "star" / "test_suite" / "do1_test_source").write_text(
        _DO1, encoding="utf-8"
    )
    rec_ppisn = _executed("ppisn")
    rec_skip = _executed("1.4M_ms_op_mono")
    got = cli_harness._with_photo_restart([rec_ppisn, rec_skip], str(tmp_path))
    assert got[0].photo_restart == pr.check_status(
        pr.RestartDirective("ppisn", "final.mod", "x150")
    )
    assert got[1].photo_restart is not None
    assert got[1].photo_restart.status == "not restarted upstream"


def _executed(case: str) -> _verdict_types.CaseHarnessRecord:
    manifest = cm.load_case_manifest()
    entry = next(e for e in manifest.cases if e.key == ("star", case))
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case=case,
        status="error",
        termination_code="",
        steps=0,
        retries=0,
        wall_time_sec=0.0,
        peak_rss_gb=0.0,
        history_path=None,
        numerics_mode="strict",
    )
    return _case_verdict.evaluate_case_record(
        entry, cm.load_known_gaps(), outcome
    )


def _pack_rec(body: bytes) -> bytes:
    sz = struct.pack("<i", len(body))
    return sz + body + sz


def _write_star_photo(
    path: pathlib.Path,
    mnum: int,
    age_yr: float,
    *,
    mtime_ns: int = 1_776_902_400_000_000_000,
    rec3_len: int = 508,
) -> None:
    rec3 = bytearray(rec3_len)
    struct.pack_into("<i", rec3, 80, mnum)
    struct.pack_into("<d", rec3, 140, age_yr * 3.15576e7)
    raw = (
        _pack_rec(struct.pack("<i", 17))
        + _pack_rec(struct.pack("<i", 1))
        + _pack_rec(bytes(rec3))
    )
    path.write_bytes(raw)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def _write_binary_photo(
    path: pathlib.Path,
    mnum: int,
    age_yr: float,
    *,
    mtime_ns: int = 1_776_902_400_000_000_000,
    rec2_len: int = 1544,
) -> None:
    rec2 = bytearray(rec2_len)
    struct.pack_into("<2d2i", rec2, 0, age_yr, age_yr, mnum, mnum)
    raw = _pack_rec(struct.pack("<i", 17)) + _pack_rec(bytes(rec2))
    path.write_bytes(raw)
    os.utime(path, ns=(mtime_ns, mtime_ns))


def test_resolve_restart_photo_handles_tied_mtimes_with_stage_bounds(
    tmp_path: pathlib.Path,
) -> None:
    star_photos = tmp_path / "star_photos"
    star_photos.mkdir()
    # Earlier stage photos (older ages, larger model numbers) and final stage
    # photos (newer ages, smaller model numbers), all with identical mtimes.
    _write_star_photo(star_photos / "x100", 100, 1.0e5)
    _write_star_photo(star_photos / "x200", 200, 2.0e5)
    _write_star_photo(star_photos / "x020", 20, 1.0e8)
    _write_star_photo(star_photos / "x040", 40, 2.0e8)
    _write_star_photo(star_photos / "x060", 60, 3.0e8)
    _write_star_photo(star_photos / "x080", 80, 4.0e8)
    _write_star_photo(star_photos / "x090", 90, 4.5e8)
    hist = tmp_path / "history.data"
    hist.write_text(
        "\n" * 5 + "model_number star_age\n" + "1 9.0e7\n" + "95 5.0e8\n",
        encoding="utf-8",
    )
    d_auto = pr.RestartDirective("1M_pre_ms_to_wd", "final.mod", "auto")
    assert pr.resolve_restart_photo(
        d_auto, star_photos, binary=False, full_history_path=hist
    ) == ("x060", 60)

    bin_photos = tmp_path / "bin_photos"
    bin_photos.mkdir()
    for mnum, age in [(50, 1.0e6), (100, 2.0e6), (150, 3.0e6), (200, 4.0e6)]:
        _write_binary_photo(bin_photos / f"b_x{mnum:03d}", mnum, age)
    bhist = tmp_path / "binary_history.data"
    bhist.write_text(
        "\n" * 5 + "model_number age\n1 0.0\n220 5.0e6\n", encoding="utf-8"
    )
    assert pr.resolve_restart_photo(
        pr.RestartDirective("jdot_ls_check", "final.mod", "auto"),
        bin_photos,
        binary=True,
        full_history_path=bhist,
    ) == ("x100", 100)


def test_restart_check_serialization_and_markdown_table() -> None:
    chk = pr.RestartCheck(
        "pass",
        photo="x050",
        photo_source="manifest:upstream_restart_photo",
        elapsed_sec=1.23456,
        photo_model_number=50,
        remaining_rows=17,
    )
    assert chk.to_dict() == {
        "status": "pass",
        "photo": "x050",
        "photo_source": "manifest:upstream_restart_photo",
        "elapsed_sec": 1.2346,
        "photo_model_number": 50,
        "remaining_rows": 17,
    }
    rec = dataclasses.replace(_executed("1.3M_ms_high_Z"), photo_restart=chk)
    md = "\n".join(report_sections._render_photo_restart_section([rec]))
    assert (
        "| `star` | `1.3M_ms_high_Z` | `x050` | "
        "`manifest:upstream_restart_photo` | no | 50 | 17 | pass | 1.23 | - |"
        in md
    )
    assert pr.INTERIM_V1_NOTE in md


def test_photo_restart_only_skips_baseline_regression_gate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = cm.load_case_manifest()
    rec = dataclasses.replace(
        _executed("1.3M_ms_high_Z"),
        verdict="pass",
        is_undeclared_failure=False,
        is_stale_known_gap=False,
    )
    called = False

    def _fake_regressions(
        _ns: object,
        _records: object,
        _short_budget: object = frozenset(),
    ) -> list[baseline_regression.BaselineRegression]:
        nonlocal called
        called = True
        return [
            baseline_regression.BaselineRegression(
                "star", "1.3M_ms_high_Z", "left tolerance", "none vs 0"
            )
        ]

    monkeypatch.setattr(cli_common, "_baseline_regressions", _fake_regressions)
    json_out = tmp_path / "report.json"
    ns = argparse.Namespace(
        numerics_mode="strict",
        max_steps=None,
        allow_unsupported_controls=False,
        manifest=None,
        known_gaps=None,
        baseline_json=None,
        markdown_out=None,
        json_out=str(json_out),
        update_baseline=None,
        save_baseline=None,
        gate=True,
        budgeted_keys=frozenset(),
        photo_restart_only=True,
    )
    rc_only = cli_common._report_and_gate(
        ns,
        manifest,
        {},
        [rec],
        {"photo_restart_only": True, "timeout_sec": 600.0},
    )
    assert rc_only == 0
    assert not called
    payload_only = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload_only["summary"]["regressions_vs_baseline"] == []

    ns.photo_restart_only = False
    rc_full = cli_common._report_and_gate(
        ns,
        manifest,
        {},
        [rec],
        {"photo_restart_only": False, "timeout_sec": 600.0},
    )
    assert rc_full == 1
    assert called
    payload_full = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload_full["summary"]["regressions_vs_baseline"] == [
        "star/1.3M_ms_high_Z: left tolerance (none vs 0)"
    ]


def test_photo_restart_only_refuses_baseline_flags(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    manifest = cm.load_case_manifest()
    rec = _executed("1.3M_ms_high_Z")
    baseline = tmp_path / "baseline.json"
    baseline.write_text("sentinel", encoding="utf-8")

    for flag in ("update_baseline", "save_baseline"):
        ns = argparse.Namespace(
            numerics_mode="strict",
            max_steps=None,
            allow_unsupported_controls=False,
            manifest=None,
            known_gaps=None,
            baseline_json=None,
            markdown_out=None,
            json_out=None,
            update_baseline=str(baseline)
            if flag == "update_baseline"
            else None,
            save_baseline=str(baseline) if flag == "save_baseline" else None,
            gate=False,
            budgeted_keys=frozenset(),
            photo_restart_only=True,
        )
        with pytest.raises(ValueError, match="photo-restart-only"):
            cli_common._report_and_gate(
                ns, manifest, {}, [rec], {"photo_restart_only": True}
            )
    assert baseline.read_text(encoding="utf-8") == "sentinel"

    for cli_arg in ("--update-baseline", "--save-baseline"):
        rc = cli_harness.harness_main(
            ["run", "--photo-restart-only", cli_arg, str(baseline)]
        )
        assert rc == 1
        assert "photo-restart-only" in capsys.readouterr().err
    assert baseline.read_text(encoding="utf-8") == "sentinel"


def test_photo_restart_only_isolates_verdicts_stale_gaps_and_markdown(
    tmp_path: pathlib.Path,
) -> None:
    manifest = cm.load_case_manifest()
    gaps = {
        ("star", "twin_studies"): cm.KnownGapSpec(
            suite="star",
            case="twin_studies",
            issue="#1024",
            reason="synthetic gap for photo-restart-only isolation check",
            gap_kind="artifact",
        )
    }
    entries = {e.key: e for e in manifest.cases}
    # Use a synthetic declared known gap (twin_studies) plus passing/failing
    # restart records to verify stale-gap & main-verdict isolation.
    rec_pass = cli_harness._photo_restart_only_record(
        entries[("star", "1.3M_ms_high_Z")],
        gaps,
        pr.RestartCheck("pass", photo="x100", remaining_rows=10),
        None,
        base_dir=tmp_path,
        numerics_mode="strict",
    )
    rec_fail = cli_harness._photo_restart_only_record(
        entries[("star", "twin_studies")],
        gaps,
        pr.RestartCheck("fail", photo="x050", reason="boom"),
        None,
        base_dir=tmp_path,
        numerics_mode="strict",
    )
    rec_gap_pass = cli_harness._photo_restart_only_record(
        entries[("star", "twin_studies")],
        gaps,
        pr.RestartCheck("pass", photo="x050", remaining_rows=5),
        None,
        base_dir=tmp_path,
        numerics_mode="strict",
    )
    for rec in (rec_pass, rec_fail, rec_gap_pass):
        assert rec.executed is False
        assert rec.verdict == "not run"
        assert rec.is_undeclared_failure is False
        assert rec.is_stale_known_gap is False

    json_out = tmp_path / "pr_only.json"
    md_out = tmp_path / "pr_only.md"
    ns = argparse.Namespace(
        numerics_mode="strict",
        max_steps=None,
        allow_unsupported_controls=False,
        manifest=None,
        known_gaps=None,
        baseline_json=None,
        markdown_out=str(md_out),
        json_out=str(json_out),
        update_baseline=None,
        save_baseline=None,
        gate=True,
        budgeted_keys=frozenset(),
        photo_restart_only=True,
    )
    rc = cli_common._report_and_gate(
        ns,
        manifest,
        gaps,
        [rec_pass, rec_fail],
        {"photo_restart_only": True},
    )
    assert rc == 1
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    summary = payload["summary"]
    assert summary["executed_cases"] == 0
    assert summary["passing_mesa_26_4_1"] == 0
    assert summary["undeclared_failures"] == []
    assert summary["stale_known_gaps"] == []
    assert summary["photo_restart_summary"] == {
        "total": 2,
        "checked": 2,
        "passed": 1,
        "failed": 1,
        "diagnostic": 0,
        "no_reference_yet": 0,
        "not_restarted_upstream": 0,
        "unknown": 0,
        "unsupported": 0,
        "interim_v1_heuristic": 0,
        "fallback_failures": 0,
        "by_selection_rule": {"<unspecified>": 2},
        "selection_policy_note": pr.INTERIM_V1_NOTE,
        "failures": ["star/twin_studies"],
    }
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Upstream MESA Photo-Restart Check" in md_text
    assert "## Photo-Restart Summary" in md_text
    assert pr.INTERIM_V1_NOTE in md_text
    assert "## Per-Case Status and Reference Availability" not in md_text


def _make_artifacts_bundle_case(
    ref_root: pathlib.Path,
    suite: str,
    case: str,
    *,
    photos: list[tuple[str, int, float, int]],
    final_mod_name: str = "final.mod",
    binary: bool = False,
    manifest_extra: dict[str, object] | None = None,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    case_ref = ref_root / "runs" / suite / case
    photo_dir = case_ref / "photos"
    photo_dir.mkdir(parents=True, exist_ok=True)
    for name, mnum, age, mtime_sec in photos:
        ns = 10**9 * mtime_sec
        if binary:
            _write_binary_photo(photo_dir / f"b_{name}", mnum, age, mtime_ns=ns)
            _write_star_photo(photo_dir / f"1_{name}", mnum, age, mtime_ns=ns)
        else:
            _write_star_photo(photo_dir / name, mnum, age, mtime_ns=ns)
    full_mod = case_ref / final_mod_name
    full_mod.write_bytes(b"final-model-bytes")
    mf: dict[str, object] = {"suite": suite, "case": case, "status": "ok"}
    if manifest_extra is not None:
        mf.update(manifest_extra)
    (case_ref / "artifacts_manifest.json").write_text(
        json.dumps(mf), encoding="utf-8"
    )
    full_hist = case_ref / (
        "binary_history.data" if binary else "LOGS/history.data"
    )
    full_hist.parent.mkdir(parents=True, exist_ok=True)
    _history(full_hist, [10, 20, 30, 40])
    return case_ref, full_mod, full_hist


def test_load_manifest_restart_photo_v2_vs_v1_fallback(
    tmp_path: pathlib.Path,
) -> None:
    ref_v2 = tmp_path / "v2"
    _make_artifacts_bundle_case(
        ref_v2,
        "star",
        "c_auto",
        photos=[("x010", 10, 1.0, 100), ("x020", 20, 2.0, 101)],
        manifest_extra={"upstream_restart_photo": "x020"},
    )
    has_v2, name_v2 = pr.load_manifest_restart_photo("star", "c_auto", [ref_v2])
    assert (has_v2, name_v2) == (True, "x020")
    d_auto = pr.RestartDirective("c_auto", "final.mod", "auto")
    assert pr.resolve_restart_photo(
        d_auto,
        ref_v2 / "runs" / "star" / "c_auto" / "photos",
        manifest_photo=name_v2,
        has_manifest_photo=has_v2,
    ) == ("x020", 20)

    # v2 null manifest entry must not silently guess another photo.
    ref_null = tmp_path / "v2_null"
    _make_artifacts_bundle_case(
        ref_null,
        "star",
        "c_null",
        photos=[("x010", 10, 1.0, 100)],
        manifest_extra={"upstream_restart_photo": None},
    )
    has_null, name_null = pr.load_manifest_restart_photo(
        "star", "c_null", [ref_null]
    )
    assert (has_null, name_null) == (True, None)
    assert pr.resolve_restart_photo(
        d_auto,
        ref_null / "runs" / "star" / "c_null" / "photos",
        manifest_photo=name_null,
        has_manifest_photo=has_null,
    ) == (None, None)

    # v1 bundle omits upstream_restart_photo and uses the explicit interim v1
    # heuristic verified against full_history_path (#1756).
    ref_v1 = tmp_path / "v1"
    _, _, hist_v1 = _make_artifacts_bundle_case(
        ref_v1,
        "star",
        "c_v1",
        photos=[
            ("x010", 10, 15.0, 100),
            ("x020", 20, 30.0, 101),
            ("x030", 30, 45.0, 102),
        ],
    )
    has_v1, name_v1 = pr.load_manifest_restart_photo("star", "c_v1", [ref_v1])
    assert (has_v1, name_v1) == (False, None)
    assert pr.resolve_restart_photo(
        d_auto,
        ref_v1 / "runs" / "star" / "c_v1" / "photos",
        full_history_path=hist_v1,
        manifest_photo=name_v1,
        has_manifest_photo=has_v1,
    ) == ("x010", 10)
    # Without full_history_path, v1 auto selection refuses unbounded_mtime.
    assert pr.resolve_restart_photo_with_source(
        d_auto,
        ref_v1 / "runs" / "star" / "c_v1" / "photos",
        manifest_photo=name_v1,
        has_manifest_photo=has_v1,
    ) == (None, None, "fallback:unbounded_mtime")


def test_verify_restart_photo_artifact_checks_identity() -> None:
    from spyres.testing.compare import declared_artifacts as da

    assert "unverified" in pr.verify_restart_photo_artifact(
        ["photos/x010"], None
    )
    ok_file = da.FileArtifactComparison(
        relpath="photos/x010",
        kind="photo",
        status="identical",
        diff_category="identical",
        byte_identical=True,
    )
    ok_comp = da.CaseArtifactsComparison(
        suite="star",
        case="demo",
        status="ok",
        byte_identical=True,
        total_ref_files=1,
        total_run_files=1,
        identical_files=1,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("photo",),
        files=(ok_file,),
        counts_by_kind={
            "photo": {
                "ref_files": 1,
                "identical": 1,
                "differs": 0,
                "missing_run_file": 0,
            }
        },
    )
    assert pr.verify_restart_photo_artifact(["photos/x010"], ok_comp) == ""
    assert "not in compared artifacts" in pr.verify_restart_photo_artifact(
        ["photos/x999"], ok_comp
    )
    bad_comp = dataclasses.replace(
        ok_comp,
        status="differs",
        byte_identical=False,
        files=(
            dataclasses.replace(
                ok_file,
                status="differs",
                diff_category="data_differs",
                byte_identical=False,
            ),
        ),
    )
    assert "artifact comparison failed" in pr.verify_restart_photo_artifact(
        ["photos/x010"], bad_comp
    )


def test_run_photo_restart_case_no_ref_diagnostic_step_term_and_binary_logs(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.testing.compare import declared_artifacts as da
    from spyres.testing.harness import harness_runner as hr

    ref_root = tmp_path / "artifacts"
    # 1. Missing reference (twin_studies absent) -> "no reference yet"
    _make_artifacts_bundle_case(
        ref_root,
        "star",
        "1.3M_ms_high_Z",
        photos=[("x020", 20, 2.0, 100)],
        manifest_extra={"upstream_restart_photo": "x020"},
    )
    (ref_root / "PROVENANCE.json").write_text("{}", encoding="utf-8")
    twin_dir = tmp_path / "twin_studies"
    twin_dir.mkdir()
    chk_no_ref = hr.run_photo_restart_case(
        "star",
        twin_dir,
        tmp_path / "out_twin",
        directive=pr.RestartDirective("twin_studies", "skip", "skip"),
        ref_roots=[ref_root],
        full_history_path=None,
    )
    assert chk_no_ref.status == "no reference yet"

    # 2. Diagnostic rerun, step/termination, artifacts, and binary LOGS1/2
    bin_ref = ref_root / "runs" / "binary" / "evolve_both_stars"
    _, full_mod, full_bhist = _make_artifacts_bundle_case(
        ref_root,
        "binary",
        "evolve_both_stars",
        photos=[("x020", 20, 2.0, 100)],
        binary=True,
        manifest_extra={"upstream_restart_photo": "x020"},
    )
    for comp_name in ("LOGS1", "LOGS2"):
        (bin_ref / comp_name).mkdir(parents=True, exist_ok=True)
        _history(bin_ref / comp_name / "history.data", [10, 20, 30, 40])

    case_dir = tmp_path / "evolve_both_stars"
    case_dir.mkdir()
    out_dir = tmp_path / "out_bin"
    out_dir.mkdir()
    re_mod = out_dir / "final.mod"
    re_mod.write_bytes(full_mod.read_bytes())
    re_bhist = out_dir / "binary_history.data"
    re_l1 = out_dir / "LOGS1" / "history.data"
    re_l2 = out_dir / "LOGS2" / "history.data"
    re_l1.parent.mkdir(parents=True, exist_ok=True)
    re_l2.parent.mkdir(parents=True, exist_ok=True)
    _history(re_bhist, [30, 40])
    _history(re_l1, [30, 40])
    _history(re_l2, [30, 40])

    ok_art = da.CaseArtifactsComparison(
        suite="binary",
        case="evolve_both_stars",
        status="ok",
        byte_identical=True,
        total_ref_files=3,
        total_run_files=3,
        identical_files=3,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "photo"),
        files=(
            da.FileArtifactComparison(
                "photos/b_x020", "photo", "identical", "identical", True
            ),
            da.FileArtifactComparison(
                "photos/1_x020", "photo", "identical", "identical", True
            ),
        ),
        counts_by_kind={
            "photo": {
                "ref_files": 2,
                "identical": 2,
                "differs": 0,
                "missing_run_file": 0,
            }
        },
    )

    calls: list[bool] = []

    def _fake_worker(
        _suite: str,
        _case_dir: pathlib.Path,
        _photo_path: pathlib.Path,
        _out_dir: pathlib.Path,
        *,
        allow_unsupported_controls: bool,
        **_kwargs: object,
    ) -> tuple[dict[str, object], float, str, str]:
        calls.append(allow_unsupported_controls)
        if not allow_unsupported_controls:
            return (
                {
                    "passed": False,
                    "error": "unsupported control(s) (2 total: foo, bar)",
                },
                0.1,
                "",
                "",
            )
        return (
            {
                "passed": True,
                "termination_code": "max_age",
                "total_steps": 20,
                "photo_model_number": 20,
                "star1_photo_model_number": 20,
                "star2_photo_model_number": 20,
                "saved_model_path": str(re_mod),
                "history_path": str(re_bhist),
                "star1_history_path": str(re_l1),
                "star2_history_path": str(re_l2),
            },
            0.2,
            "",
            "",
        )

    monkeypatch.setattr(hr, "_invoke_photo_restart_worker", _fake_worker)
    chk_diag = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert calls == [False, True]
    assert chk_diag.status == "diagnostic (2 controls ignored)"
    assert chk_diag.controls_ignored is True
    assert chk_diag.n_controls_ignored == 2
    assert chk_diag.component_rows == {"LOGS1": 2, "LOGS2": 2}

    # Strict run passing all checks -> "pass"; LOGS2 mismatch -> "fail"
    def _fake_strict_ok(
        _suite: str,
        _case_dir: pathlib.Path,
        _photo_path: pathlib.Path,
        _out_dir: pathlib.Path,
        **_kwargs: object,
    ) -> tuple[dict[str, object], float, str, str]:
        return (
            {
                "passed": True,
                "termination_code": "max_age",
                "total_steps": 20,
                "photo_model_number": 20,
                "star1_photo_model_number": 20,
                "star2_photo_model_number": 20,
                "saved_model_path": str(re_mod),
                "history_path": str(re_bhist),
                "star1_history_path": str(re_l1),
                "star2_history_path": str(re_l2),
            },
            0.2,
            "",
            "",
        )

    monkeypatch.setattr(hr, "_invoke_photo_restart_worker", _fake_strict_ok)
    chk_pass = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_pass.status == "pass"
    assert chk_pass.artifact_verified is True
    assert chk_pass.component_rows == {"LOGS1": 2, "LOGS2": 2}

    # Unverified artifact comparison must never return pass.
    chk_unverified = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=None,
        base_dir=ref_root,
    )
    assert chk_unverified.status == "fail"
    assert chk_unverified.artifact_verified is False

    # Wrong termination or wrong step count fails.
    chk_term = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="xa_central_lower_limit",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_term.status == "fail"
    assert chk_term.termination_matches is False

    chk_steps = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=99,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_steps.status == "fail"
    assert "expected 79" in chk_steps.reason

    # Differing LOGS2 row fails even when binary_history and final.mod match.
    _history(re_l2, [30, 40], tag="1")
    chk_l2 = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective("evolve_both_stars", "final.mod", "auto"),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_l2.status == "fail"
    assert "LOGS2" in chk_l2.reason
    assert chk_pass.photo_source == "manifest:upstream_restart_photo"


def test_resolve_restart_photo_with_source_variants(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Manifest upstream_restart_photo
    ref_v2 = tmp_path / "v2"
    _make_artifacts_bundle_case(
        ref_v2,
        "star",
        "c_mf",
        photos=[("x010", 10, 1.0, 100), ("x020", 20, 2.0, 101)],
        manifest_extra={"upstream_restart_photo": "x020"},
    )
    has_v2, mf_name = pr.load_manifest_restart_photo("star", "c_mf", [ref_v2])
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_mf", "final.mod", "auto"),
        ref_v2 / "runs" / "star" / "c_mf" / "photos",
        manifest_photo=mf_name,
        has_manifest_photo=has_v2,
    ) == ("x020", 20, "manifest:upstream_restart_photo")

    # 2. Explicit do1_test_source photo
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_mf", "final.mod", "x010"),
        ref_v2 / "runs" / "star" / "c_mf" / "photos",
    ) == ("x010", 10, "explicit:x010")

    # 3. Interim v1 heuristic by mtime verified against final-stage history
    ref_mtime = tmp_path / "mtime"
    _, _, hist_mtime = _make_artifacts_bundle_case(
        ref_mtime,
        "star",
        "c_mtime",
        photos=[
            ("x010", 10, 15.0, 100),
            ("x020", 20, 30.0, 101),
            ("x030", 30, 45.0, 102),
        ],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_mtime", "final.mod", "auto"),
        ref_mtime / "runs" / "star" / "c_mtime" / "photos",
        full_history_path=hist_mtime,
    ) == ("x010", 10, "v1_interim:mtime")
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_mtime", "final.mod", "auto"),
        ref_mtime / "runs" / "star" / "c_mtime" / "photos",
    ) == (None, None, "fallback:unbounded_mtime")

    # 4. Interim v1 heuristic by header exact/bracket match when mtimes tie
    ref_hdr = tmp_path / "hdr" / "photos"
    ref_hdr.mkdir(parents=True)
    _write_star_photo(ref_hdr / "x010", 10, 1.0e6)
    _write_star_photo(ref_hdr / "x020", 20, 2.0e6)
    _write_star_photo(ref_hdr / "x030", 30, 3.0e6)
    hdr_exact = _write_age_history(
        tmp_path / "hdr_exact.data",
        [(10, 1.0e6), (20, 2.0e6), (30, 3.0e6)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_hdr", "final.mod", "auto"),
        ref_hdr,
        full_history_path=hdr_exact,
    ) == ("x010", 10, "v1_interim:stage_history_exact")
    hdr_bracket = _write_age_history(
        tmp_path / "hdr_bracket.data",
        [(5, 5.0e5), (20, 2.0e6), (30, 3.0e6)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_hdr", "final.mod", "auto"),
        ref_hdr,
        full_history_path=hdr_bracket,
    ) == ("x010", 10, "v1_interim:stage_history_bracket")

    # 5. Unreadable photo headers must fail loudly rather than guess by name.
    ref_name = tmp_path / "name" / "photos"
    ref_name.mkdir(parents=True)
    for nm in ("x010", "x020", "x030"):
        p = ref_name / nm
        p.write_bytes(b"opaque")
        os.utime(p, ns=(1_776_902_400_000_000_000, 1_776_902_400_000_000_000))
    sel_bad = pr.select_restart_photo(
        pr.RestartDirective("c_name", "final.mod", "auto"),
        ref_name,
        full_history_path=hdr_exact,
    )
    assert sel_bad.is_fallback is True
    assert sel_bad.photo is None
    assert sel_bad.selection_rule == "fallback:unparsed_name"
    assert sel_bad.fallback_candidate == "x010"


def test_photo_restart_only_refuses_committed_table_paths(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = cm.repo_root()
    committed_targets = (
        (
            "--json-out",
            root
            / "benchmarks"
            / "history_harness"
            / "baseline_run_26_4_1.json",
        ),
        ("--json-out", root / "notes" / "audit" / "case_table.json"),
        (
            "--json-out",
            root / "benchmarks" / "history_harness" / "case_table.json",
        ),
        ("--markdown-out", root / "notes" / "audit" / "case_table.md"),
    )
    for flag, target in committed_targets:
        rc = cli_harness.harness_main(
            ["run", "--photo-restart-only", flag, str(target)]
        )
        assert rc == 1
        assert "committed" in capsys.readouterr().err


def test_binary_restart_missing_component_logs_fails_loudly(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from spyres.data import fetch
    from spyres.testing.compare import declared_artifacts as da
    from spyres.testing.harness import harness_runner as hr

    ref_root = tmp_path / "artifacts"
    _, full_mod, full_bhist = _make_artifacts_bundle_case(
        ref_root,
        "binary",
        "synthetic_binary_missing_logs",
        photos=[("x020", 20, 2.0, 100)],
        binary=True,
        manifest_extra={"upstream_restart_photo": "x020"},
    )
    empty_hist_cache = tmp_path / "empty_mesa_histories"
    empty_hist_cache.mkdir()
    monkeypatch.setattr(
        fetch,
        "resolve_mesa_histories_dir",
        lambda: empty_hist_cache,
    )

    case_dir = tmp_path / "synthetic_binary_missing_logs"
    case_dir.mkdir()
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    re_mod = out_dir / "final.mod"
    re_mod.write_bytes(full_mod.read_bytes())
    re_bhist = out_dir / "binary_history.data"
    re_l1 = out_dir / "LOGS1" / "history.data"
    re_l2 = out_dir / "LOGS2" / "history.data"
    re_l1.parent.mkdir(parents=True, exist_ok=True)
    re_l2.parent.mkdir(parents=True, exist_ok=True)
    _history(re_bhist, [30, 40])
    _history(re_l1, [30, 40])
    _history(re_l2, [30, 40])

    ok_art = da.CaseArtifactsComparison(
        suite="binary",
        case="synthetic_binary_missing_logs",
        status="ok",
        byte_identical=True,
        total_ref_files=2,
        total_run_files=2,
        identical_files=2,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "photo"),
        files=(
            da.FileArtifactComparison(
                "photos/b_x020", "photo", "identical", "identical", True
            ),
            da.FileArtifactComparison(
                "photos/1_x020", "photo", "identical", "identical", True
            ),
        ),
        counts_by_kind={
            "photo": {
                "ref_files": 2,
                "identical": 2,
                "differs": 0,
                "missing_run_file": 0,
            }
        },
    )

    def _fake_worker(
        *_args: object, **_kwargs: object
    ) -> tuple[dict[str, object], float, str, str]:
        return (
            {
                "passed": True,
                "termination_code": "max_age",
                "total_steps": 20,
                "photo_model_number": 20,
                "star1_photo_model_number": 20,
                "star2_photo_model_number": 20,
                "saved_model_path": str(re_mod),
                "history_path": str(re_bhist),
                "star1_history_path": str(re_l1),
                "star2_history_path": str(re_l2),
            },
            0.1,
            "",
            "",
        )

    monkeypatch.setattr(hr, "_invoke_photo_restart_worker", _fake_worker)
    chk_none = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective(
            "synthetic_binary_missing_logs", "final.mod", "auto"
        ),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_none.status == "fail"
    assert "LOGS1/LOGS2" in chk_none.reason

    # Missing LOGS2 reference when star2_history_path exists -> fail loudly.
    l1_ref = (
        ref_root / "runs" / "binary" / "synthetic_binary_missing_logs" / "LOGS1"
    )
    l1_ref.mkdir(parents=True, exist_ok=True)
    _history(l1_ref / "history.data", [10, 20, 30, 40])
    chk_no_l2 = hr.run_photo_restart_case(
        "binary",
        case_dir,
        out_dir,
        directive=pr.RestartDirective(
            "synthetic_binary_missing_logs", "final.mod", "auto"
        ),
        ref_roots=[ref_root],
        full_history_path=full_bhist,
        reference_status="mesa_26_4_1",
        required_termination="max_age",
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        base_dir=ref_root,
    )
    assert chk_no_l2.status == "fail"
    assert "missing binary component LOGS2" in chk_no_l2.reason


def _write_age_history(
    path: pathlib.Path,
    rows: list[tuple[int, float]],
    *,
    age_col: str = "star_age",
) -> pathlib.Path:
    """Write a minimal MESA history table with ``(model_number, star_age)``."""
    lines = ["\n" * 4, f"model_number {age_col}"]
    lines.extend(f"{mnum} {age:.16e}" for mnum, age in rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_photo_header_full_star_540b_binary_1564b_and_fixtures(
    tmp_path: pathlib.Path,
) -> None:
    """Verify full-length star (>=540B) and binary (>=1564B) photo headers."""
    star_dir = tmp_path / "star_photos"
    star_dir.mkdir()
    for name, mnum, age in [("x010", 10, 1.0e6), ("x020", 20, 2.0e6)]:
        _write_star_photo(star_dir / name, mnum, age, rec3_len=508)
    _write_star_photo(star_dir / "x030", 30, 3.0e6, rec3_len=508)
    assert (star_dir / "x010").stat().st_size == 540
    assert pr._read_photo_model_and_time(star_dir / "x010") == (10, 1.0e6)
    star_hist = _write_age_history(
        tmp_path / "star_full_hist.data",
        [(10, 1.0e6), (20, 2.0e6), (30, 3.0e6)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("star_full", "final.mod", "auto"),
        star_dir,
        full_history_path=star_hist,
    ) == ("x010", 10, "v1_interim:stage_history_exact")

    bin_dir = tmp_path / "bin_photos"
    bin_dir.mkdir()
    for mnum, age in [(50, 1.0e6), (100, 2.0e6), (150, 3.0e6)]:
        _write_binary_photo(
            bin_dir / f"b_x{mnum:03d}", mnum, age, rec2_len=1544
        )
    assert (bin_dir / "b_x050").stat().st_size == 1564
    assert pr._read_photo_model_and_time(bin_dir / "b_x050", binary=True) == (
        50,
        1.0e6,
    )
    bin_hist = _write_age_history(
        tmp_path / "bin_full_hist.data",
        [(50, 1.0e6), (100, 2.0e6), (150, 3.0e6)],
        age_col="age",
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("bin_full", "final.mod", "auto"),
        bin_dir,
        binary=True,
        full_history_path=bin_hist,
    ) == ("x050", 50, "v1_interim:stage_history_exact")

    root = cm.repo_root()
    star_fix = (
        root / "crates/spyres-star/tests/data/mesa_26_4_1_photos/"
        "irradiated_planet_x084"
    )
    rsp_fix = (
        root / "crates/spyres-star/tests/data/mesa_26_4_1_photos/rsp_BEP_x255"
    )
    bin_fix = (
        root / "crates/spyres-binary/tests/data/mesa_26_4_1_photos/"
        "jdot_gr_check_b_x050"
    )
    got_irr = pr._read_photo_model_and_time(star_fix)
    assert got_irr is not None and got_irr[0] == 84
    assert got_irr[1] == pytest.approx(290398.46585318085, rel=1.0e-12)
    got_rsp = pr._read_photo_model_and_time(rsp_fix)
    assert got_rsp is not None and got_rsp[0] == 7255
    got_bin = pr._read_photo_model_and_time(bin_fix, binary=True)
    assert got_bin is not None and got_bin[0] == 50
    assert got_bin[1] == pytest.approx(776458703.5817194, rel=1.0e-12)


def test_resolve_restart_photo_rejects_make_he_wd_and_magnetic_braking(
    tmp_path: pathlib.Path,
) -> None:
    """Reject earlier-stage photos whose bounds overlap the final stage."""
    # make_he_wd: Stage 2 x078 (m=78, age=1e8) lies inside Stage 3's global
    # [1..136, 9.71e6..1e10] box, yet conflicts with rows (70, 2.47e9)..(80,
    # 3.21e9). With only 2 final-stage photos, auto must fail (<3); once a 3rd
    # final-stage photo exists, it picks x100 via stage_history_exact.
    he_dir = tmp_path / "make_he_wd" / "photos"
    he_dir.mkdir(parents=True)
    _write_star_photo(he_dir / "x078", 78, 1.0e8)
    _write_star_photo(he_dir / "x100", 100, 5.08e9)
    _write_star_photo(he_dir / "x136", 136, 1.0e10)
    he_hist = _write_age_history(
        tmp_path / "make_he_wd_hist.data",
        [(1, 9.71e6), (70, 2.47e9), (80, 3.21e9), (100, 5.08e9), (136, 1.0e10)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("make_he_wd", "final.mod", "auto"),
        he_dir,
        full_history_path=he_hist,
    ) == (None, None, "fallback:final_stage_lt3_photos")
    _write_star_photo(he_dir / "x120", 120, 7.50e9)
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("make_he_wd", "final.mod", "auto"),
        he_dir,
        full_history_path=he_hist,
    ) == ("x100", 100, "v1_interim:stage_history_exact")

    # magnetic_braking: Stage 1 leaves x050 (m=50, age=1.0e4 inside Stage 2's
    # global range) and x300/x400/x572 (m > 219), while Stage 2 writes x100,
    # x150, x200, x219.
    mb_dir = tmp_path / "magnetic_braking" / "photos"
    mb_dir.mkdir(parents=True)
    _write_star_photo(mb_dir / "x050", 50, 1.0e4)
    _write_star_photo(mb_dir / "x100", 100, 2.75e6)
    _write_star_photo(mb_dir / "x150", 150, 6.20e6)
    _write_star_photo(mb_dir / "x200", 200, 1.19e7)
    _write_star_photo(mb_dir / "x219", 219, 1.30e7)
    _write_star_photo(mb_dir / "x300", 300, 3.00e4)
    _write_star_photo(mb_dir / "x572", 572, 6.20e4)
    mb_hist = _write_age_history(
        tmp_path / "mb_hist.data",
        [
            (1, 2.07e3),
            (50, 1.26e6),
            (100, 2.75e6),
            (200, 1.19e7),
            (219, 1.30e7),
        ],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("magnetic_braking", "final.mod", "auto"),
        mb_dir,
        full_history_path=mb_hist,
    ) == ("x150", 150, "v1_interim:stage_history_bracket")


def test_resolve_restart_photo_rejects_wd_irradiated_and_make_planets(
    tmp_path: pathlib.Path,
) -> None:
    """Reject prior-stage photos for WD, irradiated, and planet cases."""
    # 1M_pre_ms_to_wd: Stage 6 runs m=12130..12558 with 3-digit photo names.
    wd_dir = tmp_path / "1M_wd" / "photos"
    wd_dir.mkdir(parents=True)
    for name, mnum, age in [
        ("x850", 9850, 1.229e10),
        ("x950", 9950, 1.230e10),
        ("x450", 12450, 1.2391e10),
        ("x500", 12500, 1.23913e10),
        ("x550", 12550, 1.24006e10),
        ("x558", 12558, 1.24093e10),
    ]:
        _write_star_photo(wd_dir / name, mnum, age)
    wd_hist = _write_age_history(
        tmp_path / "wd_hist.data",
        [(12130, 1.23907e10), (12550, 1.24006e10), (12558, 1.24093e10)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("1M_pre_ms_to_wd", "final.mod", "auto"),
        wd_dir,
        full_history_path=wd_hist,
    ) == ("x500", 12500, "v1_interim:stage_history_bracket")

    # irradiated_planet: Stage 1 x084 (m=84, age=290398.47) sits below Stage 2
    # row 1 (m=1, age=291398.47).
    irr_dir = tmp_path / "irradiated_planet" / "photos"
    irr_dir.mkdir(parents=True)
    _write_star_photo(irr_dir / "x050", 50, 5.0e8)
    _write_star_photo(irr_dir / "x084", 84, 290398.46585318085)
    _write_star_photo(irr_dir / "x100", 100, 1.121e9)
    _write_star_photo(irr_dir / "x127", 127, 1.500e10)
    irr_hist = _write_age_history(
        tmp_path / "irr_hist.data",
        [(1, 291398.46585318085), (100, 1.121e9), (127, 1.500e10)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("irradiated_planet", "final.mod", "auto"),
        irr_dir,
        full_history_path=irr_hist,
    ) == ("x050", 50, "v1_interim:stage_history_bracket")

    # make_planets: Stage 1 x076 (age=50) and Stage 2 x022 (m=22 < first_mnum)
    # are rejected against Stage 3 [23..112, 2203.7..1e10].
    mp_dir = tmp_path / "make_planets" / "photos"
    mp_dir.mkdir(parents=True)
    _write_star_photo(mp_dir / "x022", 22, 2000.0)
    _write_star_photo(mp_dir / "x050", 50, 2.66e5)
    _write_star_photo(mp_dir / "x076", 76, 50.0)
    _write_star_photo(mp_dir / "x100", 100, 1.80e9)
    _write_star_photo(mp_dir / "x112", 112, 1.00e10)
    mp_hist = _write_age_history(
        tmp_path / "mp_hist.data",
        [(23, 2203.73), (50, 2.66e5), (100, 1.80e9), (112, 1.00e10)],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective(
            "make_planets", "planet_evolve_1.0_MJ_10.0_ME_2.0_RJ.mod", "auto"
        ),
        mp_dir,
        full_history_path=mp_hist,
    ) == ("x050", 50, "v1_interim:stage_history_exact")


def test_resolve_restart_photo_tiny_age_and_empty_stage_fallbacks(
    tmp_path: pathlib.Path,
) -> None:
    """Verify sub-nanoyear tolerance separation and explicit non-fallback."""
    # ns_h-scale: Stage 1 (m=1, 3.17e-16 yr) must not match Stage 2 (m=1,
    # 3.17e-12 yr).
    tiny_rows = [(1, 3.1688e-12), (20, 5.9158e-10), (40, 2.3271e-8)]
    assert not pr._photo_matches_history_rows(1, 3.1688e-16, tiny_rows)
    assert pr._photo_matches_history_rows(1, 3.1688e-12, tiny_rows)

    # Disallowed fallback 1: mnum_bounded when stage_bounded is empty.
    fb_dir = tmp_path / "fallback" / "photos"
    fb_dir.mkdir(parents=True)
    _write_star_photo(fb_dir / "x015", 15, 10.0)
    _write_star_photo(fb_dir / "x025", 25, 20.0)
    _write_star_photo(fb_dir / "x035", 35, 30.0)
    _write_star_photo(fb_dir / "x099", 99, 99.0)
    hist_mid = _write_age_history(
        tmp_path / "fb_mid.data", [(10, 1.0e5), (40, 2.0e5)]
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("fb1", "final.mod", "auto"),
        fb_dir,
        full_history_path=hist_mid,
    ) == (None, None, "fallback:mnum_bounded")

    # Disallowed fallback 2: upper_bounded when all photos have mnum < first.
    hist_hi = _write_age_history(
        tmp_path / "fb_hi.data", [(50, 1.0e5), (80, 2.0e5)]
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("fb2", "final.mod", "auto"),
        fb_dir,
        full_history_path=hist_hi,
    ) == (None, None, "fallback:upper_bounded")

    # Disallowed fallback 3: unbounded when all photos exceed max_mnum.
    hist_lo = _write_age_history(tmp_path / "fb_lo.data", [(1, 1.0), (5, 2.0)])
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("fb3", "final.mod", "auto"),
        fb_dir,
        full_history_path=hist_lo,
    ) == (None, None, "fallback:unbounded")

    # Disallowed fallback 4: mod_header_bounded without full_history_path.
    fake_mod = tmp_path / "final.mod"
    fake_mod.write_text("model_number 40\nstar_age 2.0D5\n", encoding="utf-8")
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("fb4", "final.mod", "auto"),
        fb_dir,
        full_history_path=None,
        full_model_path=fake_mod,
    ) == (None, None, "fallback:mod_header_bounded")

    # Disallowed fallback 5: < 3 total photos in photo_dir.
    lt3_dir = tmp_path / "lt3" / "photos"
    lt3_dir.mkdir(parents=True)
    _write_star_photo(lt3_dir / "x010", 10, 15.0)
    _write_star_photo(lt3_dir / "x020", 20, 30.0)
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("fb_lt3", "final.mod", "auto"),
        lt3_dir,
        full_history_path=_write_age_history(
            tmp_path / "lt3_hist.data", [(10, 15.0), (20, 30.0)]
        ),
    ) == (None, None, "fallback:final_stage_lt3_photos")


def test_bracketing_accepts_cached_star_histories_and_rejects_prior() -> None:
    """Confirm no valid row is dropped and no prior-stage row matches cache."""
    try:
        hist_root = fetch.resolve_mesa_histories_dir()
    except FileNotFoundError:
        hist_root = pathlib.Path("missing_mesa_histories")
    sentinel = (
        hist_root / "runs" / "star" / "make_he_wd" / "LOGS" / "history.data"
    )
    if not gap_markers.require_upstream_file(
        sentinel, label="mesa-histories star/make_he_wd"
    ):
        return
    mesa_root = gap_markers.require_mesa_test_inputs_dir()
    if mesa_root is None:
        return

    directives = pr.load_restart_directives(mesa_root, "star")
    checked = 0
    for case, directive in sorted(directives.items()):
        if not directive.restarts:
            continue
        hist_path = _reference_paths.resolve_full_reference_history_path(
            "star", case, root_dir=hist_root
        )
        assert hist_path is not None
        rows = pr._history_model_and_age_rows(hist_path)
        assert rows is not None
        checked += 1
        for m_i, a_i in rows:
            assert pr._photo_matches_history_rows(m_i, a_i, rows)
        for (m_lo, a_lo), (m_hi, a_hi) in itertools.pairwise(rows):
            if m_hi - m_lo > 1:
                assert pr._photo_matches_history_rows(
                    (m_lo + m_hi) // 2, 0.5 * (a_lo + a_hi), rows
                )
        case_dir = hist_root / "runs" / "star" / case
        stage_dir = case_dir / "stage_logs"
        if stage_dir.is_dir():
            for sp in sorted(stage_dir.rglob("history.data"))[:-1]:
                prior = pr._history_model_and_age_rows(sp) or []
                for em, ea in prior:
                    assert not pr._photo_matches_history_rows(em, ea, rows)
    assert checked == 59


def test_dynamic_fortran_record_reading_over_2048b_and_corrupt_markers(
    tmp_path: pathlib.Path,
) -> None:
    """Read Fortran photo records dynamically >2048B and reject corruption."""
    big_star = tmp_path / "star_big"
    _write_star_photo(big_star, 77, 1.25e7, rec3_len=3000)
    assert big_star.stat().st_size > 2048
    assert pr._read_photo_model_and_time(big_star) == (77, 1.25e7)

    big_bin = tmp_path / "b_big"
    _write_binary_photo(big_bin, 88, 2.5e7, rec2_len=2500)
    assert big_bin.stat().st_size > 2048
    assert pr._read_photo_model_and_time(big_bin, binary=True) == (88, 2.5e7)

    # Corrupt trailing marker mismatch
    bad_tail = tmp_path / "bad_tail"
    raw = bytearray(big_star.read_bytes())
    raw[-1] ^= 0xFF
    bad_tail.write_bytes(bytes(raw))
    assert pr._read_photo_model_and_time(bad_tail) is None

    # Negative record size and oversized marker exceeding sanity bound
    neg_rec = tmp_path / "neg_rec"
    neg_rec.write_bytes(struct.pack("<i", -4) + b"\x00" * 16)
    assert pr._read_photo_model_and_time(neg_rec) is None

    huge_rec = tmp_path / "huge_rec"
    huge_rec.write_bytes(
        struct.pack("<i", pr._MAX_HEADER_RECORD_BYTES + 1) + b"\x00" * 16
    )
    assert pr._read_photo_model_and_time(huge_rec) is None

    # Truncated record
    trunc_rec = tmp_path / "trunc_rec"
    trunc_rec.write_bytes(big_star.read_bytes()[:-5])
    assert pr._read_photo_model_and_time(trunc_rec) is None


def test_cold_nets_dir_gate_and_no_mesa_leak(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensure MESA nets/ never leaks and cold_nets_dir must match MESA."""
    from spyres.testing.compare import declared_artifacts as da
    from spyres.testing.harness import harness_runner as hr

    ref_root = tmp_path / "artifacts"
    case_ref, full_mod, full_hist = _make_artifacts_bundle_case(
        ref_root,
        "star",
        "adjust_net",
        photos=[
            ("x010", 10, 15.0, 100),
            ("x020", 20, 30.0, 101),
            ("x030", 30, 45.0, 102),
        ],
    )
    mesa_nets = case_ref / "nets"
    mesa_nets.mkdir()
    (mesa_nets / "00003_59.net").write_bytes(b"! mesa reference net 00003\n")
    (ref_root / "PROVENANCE.json").write_text("{}", encoding="utf-8")

    case_dir = tmp_path / "adjust_net"
    case_dir.mkdir()
    out_dir = tmp_path / "out_restart"
    (out_dir / "LOGS").mkdir(parents=True, exist_ok=True)
    (out_dir / "final.mod").write_bytes(full_mod.read_bytes())
    _history(out_dir / "LOGS" / "history.data", [20, 30, 40])

    worker_calls: list[pathlib.Path | None] = []

    def _fake_worker(
        _suite: str,
        _case_dir: pathlib.Path,
        _photo_path: pathlib.Path,
        _out_dir: pathlib.Path,
        *,
        cold_nets_dir: pathlib.Path | None = None,
        **_kwargs: object,
    ) -> tuple[dict[str, object], float, str, str]:
        worker_calls.append(cold_nets_dir)
        return (
            {
                "passed": True,
                "termination_code": "max_model_number",
                "total_steps": 30,
                "photo_model_number": 10,
                "saved_model_path": str(out_dir / "final.mod"),
                "history_path": str(out_dir / "LOGS" / "history.data"),
            },
            0.05,
            "",
            "",
        )

    monkeypatch.setattr(hr, "_invoke_photo_restart_worker", _fake_worker)
    directive = pr.RestartDirective("adjust_net", "final.mod", "auto")

    # 1. Missing cold_nets_dir must fail loudly BEFORE running worker.
    chk_missing = hr.run_photo_restart_case(
        "star",
        case_dir,
        out_dir,
        directive=directive,
        ref_roots=[ref_root],
        full_history_path=full_hist,
        cold_nets_dir=None,
    )
    assert chk_missing.status == "fail"
    assert chk_missing.artifact_verified is False
    assert "cold-run nets/ missing" in chk_missing.reason
    assert worker_calls == []

    # 2. Diverging cold_nets_dir (1 byte off) must fail loudly.
    bad_nets = tmp_path / "bad_cold_nets"
    bad_nets.mkdir()
    (bad_nets / "00003_59.net").write_bytes(b"! spyres drifted net 00003\n")
    chk_diff = hr.run_photo_restart_case(
        "star",
        case_dir,
        out_dir,
        directive=directive,
        ref_roots=[ref_root],
        full_history_path=full_hist,
        cold_nets_dir=bad_nets,
    )
    assert chk_diff.status == "fail"
    assert chk_diff.artifact_verified is False
    assert "not byte-identical" in chk_diff.reason
    assert worker_calls == []

    # 3. Byte-identical cold_nets_dir + verified artifacts passes and stages
    # SPYRES's cold_nets_dir cleanly.
    good_nets = tmp_path / "good_cold_nets"
    good_nets.mkdir()
    (good_nets / "00003_59.net").write_bytes(b"! mesa reference net 00003\n")
    ok_art = da.CaseArtifactsComparison(
        suite="star",
        case="adjust_net",
        status="ok",
        byte_identical=True,
        total_ref_files=5,
        total_run_files=5,
        identical_files=5,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "photo", "extras_output"),
        files=(),
        counts_by_kind={
            "photo": {
                "ref_files": 3,
                "identical": 3,
                "differs": 0,
                "missing_run_file": 0,
            },
            "extras_output": {
                "ref_files": 1,
                "identical": 1,
                "differs": 0,
                "missing_run_file": 0,
            },
        },
    )
    chk_pass = hr.run_photo_restart_case(
        "star",
        case_dir,
        out_dir,
        directive=directive,
        ref_roots=[ref_root],
        full_history_path=full_hist,
        expected_stage_final_model=40,
        artifacts_comparison=ok_art,
        cold_nets_dir=good_nets,
    )
    assert chk_pass.status == "pass"
    assert chk_pass.photo == "x010"
    assert chk_pass.photo_source == "v1_interim:mtime"
    assert chk_pass.artifact_verified is True
    assert worker_calls == [good_nets]

    # Direct verify_cold_run_nets checks missing/extra/differing extras_output.
    ref_map = da.discover_reference_artifacts("star", "adjust_net", [ref_root])
    diff_art = dataclasses.replace(
        ok_art,
        counts_by_kind={
            **ok_art.counts_by_kind,
            "extras_output": {
                "ref_files": 1,
                "identical": 0,
                "differs": 1,
                "missing_run_file": 0,
            },
        },
    )
    assert "differing extras_output" in pr.verify_cold_run_nets(
        ref_map, good_nets, has_ref_manifest=True, artifacts_comparison=diff_art
    )


def test_photo_restart_selection_logging_reports_and_inventory_roundtrip(
    tmp_path: pathlib.Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Log & expose selection rule + interim v1 note across reports/merge."""
    from spyres.testing.compare import declared_artifacts as da
    from spyres.testing.harness import harness_runner as hr
    from spyres.testing.harness import report_inventory, report_json

    ref_root = tmp_path / "artifacts"
    _case_ref, full_mod, full_hist = _make_artifacts_bundle_case(
        ref_root,
        "star",
        "c_bracket",
        photos=[
            ("x010", 10, 15.0, 100),
            ("x025", 25, 37.5, 100),
            ("x030", 30, 45.0, 100),
            ("x040", 40, 60.0, 100),
        ],
    )
    (ref_root / "PROVENANCE.json").write_text("{}", encoding="utf-8")
    case_dir = tmp_path / "c_bracket"
    case_dir.mkdir()
    out_dir = tmp_path / "out_bracket"
    (out_dir / "LOGS").mkdir(parents=True, exist_ok=True)
    (out_dir / "final.mod").write_bytes(full_mod.read_bytes())
    _history(out_dir / "LOGS" / "history.data", [30, 40])
    ok_art = da.CaseArtifactsComparison(
        suite="star",
        case="c_bracket",
        status="ok",
        byte_identical=True,
        total_ref_files=5,
        total_run_files=5,
        identical_files=5,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "photo"),
        files=(),
        counts_by_kind={
            "photo": {
                "ref_files": 4,
                "identical": 4,
                "differs": 0,
                "missing_run_file": 0,
            }
        },
    )
    monkeypatch.setattr(
        hr,
        "_invoke_photo_restart_worker",
        lambda *_a, **_k: (
            {
                "passed": True,
                "termination_code": "max_model_number",
                "total_steps": 15,
                "photo_model_number": 25,
                "saved_model_path": str(out_dir / "final.mod"),
                "history_path": str(out_dir / "LOGS" / "history.data"),
            },
            0.1,
            "",
            "",
        ),
    )

    with caplog.at_level(logging.INFO):
        chk_pass = hr.run_photo_restart_case(
            "star",
            case_dir,
            out_dir,
            directive=pr.RestartDirective("c_bracket", "final.mod", "auto"),
            ref_roots=[ref_root],
            full_history_path=full_hist,
            expected_stage_final_model=40,
            artifacts_comparison=ok_art,
        )
    assert chk_pass.status == "pass"
    assert chk_pass.photo == "x025"
    assert chk_pass.photo_source == "v1_interim:stage_history_bracket"
    assert chk_pass.photo_selection_meta is not None
    assert chk_pass.photo_selection_meta["interim_v1_heuristic"] is True
    assert "#1756" in chk_pass.photo_selection_meta["interim_note"]
    assert "x025" in caplog.text
    assert "v1_interim:stage_history_bracket" in caplog.text

    # Disallowed fallback (<3 final-stage photos) fails loudly in runner.
    lt3_root = tmp_path / "lt3_art"
    _, _, lt3_hist = _make_artifacts_bundle_case(
        lt3_root,
        "star",
        "c_lt3",
        photos=[("x010", 10, 15.0, 100), ("x020", 20, 30.0, 101)],
    )
    (lt3_root / "PROVENANCE.json").write_text("{}", encoding="utf-8")
    lt3_case = tmp_path / "c_lt3"
    lt3_case.mkdir()
    worker_called_on_fallback = False

    def _fail_if_called(
        *_a: object, **_k: object
    ) -> tuple[dict[str, object], float, str, str]:
        nonlocal worker_called_on_fallback
        worker_called_on_fallback = True
        return ({}, 0.0, "", "")

    monkeypatch.setattr(hr, "_invoke_photo_restart_worker", _fail_if_called)
    chk_lt3 = hr.run_photo_restart_case(
        "star",
        lt3_case,
        tmp_path / "out_lt3",
        directive=pr.RestartDirective("c_lt3", "final.mod", "auto"),
        ref_roots=[lt3_root],
        full_history_path=lt3_hist,
    )
    assert chk_lt3.status == "fail"
    assert chk_lt3.photo == ""
    assert chk_lt3.photo_source == "fallback:final_stage_lt3_photos"
    assert chk_lt3.photo_selection_meta is not None
    assert chk_lt3.photo_selection_meta["is_fallback"] is True
    assert worker_called_on_fallback is False

    # Rehydration in report_inventory preserves selection rule + metadata.
    base_manifest = cm.load_case_manifest()
    entry = dataclasses.replace(
        next(
            e
            for e in base_manifest.cases
            if e.suite == "star" and e.case == "1.3M_ms_high_Z"
        ),
        case="c_bracket",
        reference_path="",
    )
    manifest = cm.HarnessManifest("26.4.1", "18780994", (entry,))
    rec = cli_harness._photo_restart_only_record(
        entry, {}, chk_pass, None, base_dir=tmp_path, numerics_mode="strict"
    )
    stored_row = report_json.record_to_dict(rec)
    rehydrated = report_inventory.records_from_stored_rows(
        manifest, {}, {entry.key: stored_row}, tmp_path
    )
    assert rehydrated[0].photo_restart is not None
    assert (
        rehydrated[0].photo_restart.photo_source
        == "v1_interim:stage_history_bracket"
    )
    assert rehydrated[0].photo_restart.photo_selection_meta == (
        chk_pass.photo_selection_meta
    )

    # Markdown section renders selection rule + interim v1 note.
    md = "\n".join(report_sections._render_photo_restart_section(rehydrated))
    assert "`v1_interim:stage_history_bracket`" in md
    assert "`x025`" in md
    assert pr.INTERIM_V1_NOTE in md


def test_stage_logs_runner_preserves_cold_nets_without_keep_artifacts(
    tmp_path: pathlib.Path,
) -> None:
    """Ensure copy_generated_nets and stale cleaner cover nets/ & .temp_net."""
    from spyres.testing.harness import _stage_logs_runner as slr
    from spyres.testing.harness import runner_paths

    staged_dir = tmp_path / "staged"
    out_target = tmp_path / "out"
    (staged_dir / "nets").mkdir(parents=True)
    (staged_dir / "nets" / "00001_55.net").write_bytes(b"static_or_prev")
    pre_nets = slr.snapshot_nets_hashes(staged_dir)
    (staged_dir / "nets" / "00003_59.net").write_bytes(b"cold_generated")
    copied = slr.copy_generated_nets(staged_dir, pre_nets, out_target)
    assert copied == ["nets/00003_59.net"]
    assert (
        out_target / "nets" / "00003_59.net"
    ).read_bytes() == b"cold_generated"
    assert not (out_target / "nets" / "00001_55.net").exists()

    (out_target / ".temp_net").write_text("tmp", encoding="utf-8")
    runner_paths.clear_stale_artifact_outputs(out_target)
    assert not (out_target / "nets").exists()
    assert not (out_target / ".temp_net").exists()


def test_build_deterministic_baseline_payload_sanitizes_photo_restart(
    tmp_path: pathlib.Path,
) -> None:
    """Clear volatile photo_restart timings and paths in deterministic JSON."""
    base_manifest = cm.load_case_manifest()
    entry = dataclasses.replace(
        next(
            e
            for e in base_manifest.cases
            if e.suite == "star" and e.case == "1.3M_ms_high_Z"
        ),
        reference_path="",
    )
    single_manifest = cm.HarnessManifest(
        base_manifest.mesa_release, base_manifest.zenodo_record, (entry,)
    )
    work_dir = tmp_path / "runner" / "path"
    repo_dir = str(cm.repo_root())
    chk = pr.RestartCheck(
        status="fail",
        photo="x050",
        photo_source="v1_interim:stage_history_bracket",
        photo_selection_meta={
            "failure_reason": f"differs at {work_dir}/LOGS/h.data",
            "candidate_count": 3,
        },
        reason=f"failed at {repo_dir}/work/restart_final.mod",
        strict_rejection="inlist override at /Users/runner/work/inlist_extra",
        elapsed_sec=42.1234,
    )
    rec = cli_harness._photo_restart_only_record(
        entry, {}, chk, None, numerics_mode="strict"
    )
    payload = report_json.build_deterministic_baseline_payload(
        single_manifest, [rec]
    )
    stored_pr = payload["cases"][0]["photo_restart"]
    assert "elapsed_sec" not in stored_pr
    assert str(work_dir) not in stored_pr["photo_selection"]["failure_reason"]
    assert repo_dir not in stored_pr["reason"]
    assert "/Users/runner/work" not in stored_pr["strict_rejection"]
    assert stored_pr["photo_selection"]["candidate_count"] == 3
