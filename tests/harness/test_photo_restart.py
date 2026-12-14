# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of upstream's photo-restart check and SPYRES's status for it."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import struct

import pytest

from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    baseline_regression,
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
) -> None:
    rec3 = bytearray(148)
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
) -> None:
    rec2 = struct.pack("<2d2i", age_yr, age_yr, mnum, mnum)
    raw = _pack_rec(struct.pack("<i", 17)) + _pack_rec(rec2)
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
        "`manifest:upstream_restart_photo` | 50 | 17 | pass | 1.23 | - |" in md
    )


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
    gaps = cm.load_known_gaps()
    entries = {e.key: e for e in manifest.cases}
    # Use a case that has a declared known gap (twin_studies) plus passing/
    # failing restart records to verify stale-gap & main-verdict isolation.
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
        "failures": ["star/twin_studies"],
    }
    md_text = md_out.read_text(encoding="utf-8")
    assert "# Upstream MESA Photo-Restart Check" in md_text
    assert "## Photo-Restart Summary" in md_text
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

    # v1 bundle omits upstream_restart_photo and uses the explicit v1 fallback.
    ref_v1 = tmp_path / "v1"
    _make_artifacts_bundle_case(
        ref_v1,
        "star",
        "c_v1",
        photos=[
            ("x010", 10, 1.0, 100),
            ("x020", 20, 2.0, 101),
            ("x030", 30, 3.0, 102),
        ],
    )
    has_v1, name_v1 = pr.load_manifest_restart_photo("star", "c_v1", [ref_v1])
    assert (has_v1, name_v1) == (False, None)
    assert pr.resolve_restart_photo(
        d_auto,
        ref_v1 / "runs" / "star" / "c_v1" / "photos",
        manifest_photo=name_v1,
        has_manifest_photo=has_v1,
    ) == ("x010", 10)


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
    ) == ("x010", 10, "directive:explicit")

    # 3. Fallback by mtime when mtimes differ
    ref_mtime = tmp_path / "mtime"
    _make_artifacts_bundle_case(
        ref_mtime,
        "star",
        "c_mtime",
        photos=[
            ("x010", 10, 1.0, 100),
            ("x020", 20, 2.0, 101),
            ("x030", 30, 3.0, 102),
        ],
    )
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_mtime", "final.mod", "auto"),
        ref_mtime / "runs" / "star" / "c_mtime" / "photos",
    ) == ("x010", 10, "fallback:mtime")

    # 4. Fallback by header (star_age, model_number) when mtimes tie
    ref_hdr = tmp_path / "hdr" / "photos"
    ref_hdr.mkdir(parents=True)
    _write_star_photo(ref_hdr / "x010", 10, 1.0e6)
    _write_star_photo(ref_hdr / "x020", 20, 2.0e6)
    _write_star_photo(ref_hdr / "x030", 30, 3.0e6)
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_hdr", "final.mod", "auto"),
        ref_hdr,
    ) == ("x010", 10, "fallback:header_age_model")

    # 5. Fallback by filename order when mtimes tie and headers unreadable
    ref_name = tmp_path / "name" / "photos"
    ref_name.mkdir(parents=True)
    for nm in ("x010", "x020", "x030"):
        p = ref_name / nm
        p.write_bytes(b"opaque")
        os.utime(p, ns=(1_776_902_400_000_000_000, 1_776_902_400_000_000_000))
    assert pr.resolve_restart_photo_with_source(
        pr.RestartDirective("c_name", "final.mod", "auto"),
        ref_name,
    ) == ("x010", None, "fallback:name")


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
