# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for `scripts/ci/merge_baseline_candidate.py` (`#257`)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
from types import ModuleType

import pytest

from spyres.testing.compare import declared_artifacts, history_types
from spyres.testing.compare.history import types as fhc_types
from spyres.testing.harness import (
    _step_gate,
    _verdict_types,
    case_manifest,
    report_json,
)

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "ci"
    / "merge_baseline_candidate.py"
)


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("merge_baseline", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(case: str, status: str, term: str, steps: int) -> dict[str, object]:
    return {
        "suite": "star",
        "case": case,
        "run_status": status,
        "observed_termination": term,
        "steps": steps,
    }


def test_merge_keeps_a_finished_row_over_a_budget_timeout() -> None:
    """A finished committed row survives a candidate that ran out of time."""
    mod = _load()
    baseline = {
        "summary": {},
        "cases": [
            _row("finished", "ok", "max_age", 100),
            _row("errored", "error", "", 0),
            _row("slow", "timeout", "timeout", 50),
            _row("same", "ok", "max_age", 7),
        ],
    }
    candidate = {
        "summary": {},
        "cases": [
            _row("finished", "timeout", "timeout", 60),
            _row("errored", "timeout", "timeout", 12),
            _row("slow", "timeout", "timeout", 40),
            _row("same", "ok", "max_age", 7),
        ],
    }
    merged, kept, replaced = mod.merge(candidate, baseline)
    steps = {row["case"]: row["steps"] for row in merged["cases"]}
    assert steps == {"finished": 100, "errored": 12, "slow": 40, "same": 7}
    assert kept == ["star/finished"]
    assert replaced == ["star/errored", "star/slow"]


def test_merge_rejects_files_with_different_cases() -> None:
    """The two files must list the same cases."""
    mod = _load()
    baseline = {"summary": {}, "cases": [_row("a", "ok", "max_age", 1)]}
    candidate = {"summary": {}, "cases": [_row("b", "ok", "max_age", 1)]}
    with pytest.raises(ValueError, match="different cases"):
        mod.merge(candidate, baseline)


def test_merge_baseline_candidate_main_mixes_slim_and_full_rows(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Candidate merge emits slim qualifying rows and un-slimmed failures."""
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {
            ("star", "cand_replaces"): (5,),
            ("star", "kept_slim"): (5,),
            ("star", "non_identical"): (5,),
        },
    )
    mod = _load()
    hh_dir = tmp_path / "hh"
    hh_dir.mkdir()
    (hh_dir / "known_gaps.toml").write_text("gaps = []\n", encoding="utf-8")
    (hh_dir / "case_manifest.toml").write_text(
        "[metadata]\n"
        'mesa_release = "26.4.1"\n'
        'zenodo_record = "19722306"\n\n'
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "cand_replaces"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "a.tsv"\n'
        'required_termination = "max_age"\n'
        'independent_var = "star_age"\n'
        "final_tolerances = { rel_star_age = 1.0e-3 }\n"
        "track_tolerances = { log_L = 1.0e-3 }\n\n"
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "kept_slim"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "b.tsv"\n'
        'required_termination = "max_age"\n'
        'independent_var = "star_age"\n'
        "final_tolerances = { rel_star_age = 1.0e-3 }\n"
        "track_tolerances = { log_L = 1.0e-3 }\n\n"
        "[[cases]]\n"
        'suite = "star"\n'
        'case = "non_identical"\n'
        'reference_status = "mesa_26_4_1"\n'
        'reference_path = "c.tsv"\n'
        'required_termination = "max_age"\n'
        'independent_var = "star_age"\n'
        "final_tolerances = { rel_star_age = 1.0e-3 }\n"
        "track_tolerances = { log_L = 1.0e-3 }\n",
        encoding="utf-8",
    )
    manifest = case_manifest.load_case_manifest(hh_dir / "case_manifest.toml")

    def _comp(*, diff_unused: float = 0.0) -> history_types.HistoryComparison:
        devs = (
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
                column="unused_extra",
                max_abs_diff=diff_unused,
                median_abs_diff=diff_unused,
                x_at_max=0.0,
                tolerance=None,
                within_tolerance=True,
                max_rel_diff=diff_unused,
            ),
        )
        return history_types.HistoryComparison(
            independent_var="star_age",
            ref_rows=5,
            run_rows=5,
            overlap_min=0.0,
            overlap_max=10.0,
            final_diffs={
                "star_age": 0.0,
                "rel_star_age": 0.0,
                "unused_extra": diff_unused,
            },
            within_final_tolerances=True,
            failed_final_columns=(),
            track_deviations=devs,
            within_track_tolerances=True,
            failed_track_columns=(),
            first_diverging_step=None,
            first_diverging_x=None,
            ref_span=10.0,
        )

    def _full(
        case_name: str, *, bit_identical: bool
    ) -> fhc_types.FullHistoryComparison:
        cols = ("model_number", "star_age", "log_L", "unused_extra")
        diff_cols = () if bit_identical else ("unused_extra",)
        part = fhc_types.PartComparison(
            part="LOGS/history.data",
            ref_path="LOGS/history.data",
            run_path="LOGS/history.data",
            reference_kind="full",
            status="bit_identical" if bit_identical else "diverged",
            bit_identical=bit_identical,
            byte_identical=bit_identical,
            ref_rows=5,
            run_rows=5,
            compared_rows=5,
            identical_rows=5 if bit_identical else 4,
            ref_columns=cols,
            run_columns=cols,
            columns_only_in_ref=(),
            columns_only_in_run=(),
            shared_cols=len(cols),
            identical_cols=len(cols) if bit_identical else len(cols) - 1,
            first_diff=None,
            max_abs_diff_per_col={
                c: (0.0 if bit_identical or c != "unused_extra" else 1.0e-4)
                for c in cols
            },
            max_rel_diff_per_col={
                c: (0.0 if bit_identical or c != "unused_extra" else 1.0e-4)
                for c in cols
            },
            max_ulp_diff_per_col={
                c: (0 if bit_identical or c != "unused_extra" else 9)
                for c in cols
            },
            differing_columns=diff_cols,
        )
        return fhc_types.FullHistoryComparison(
            suite="star",
            case=case_name,
            status=part.status,
            bit_identical=bit_identical,
            byte_identical=bit_identical,
            judged_part=part.part,
            identical_rows=part.identical_rows,
            total_ref_rows=5,
            total_run_rows=5,
            compared_rows=5,
            identical_cols=part.identical_cols,
            total_ref_cols=len(cols),
            total_run_cols=len(cols),
            columns_only_in_ref=(),
            columns_only_in_run=(),
            first_diff=None,
            max_abs_diff_per_col=dict(part.max_abs_diff_per_col),
            max_rel_diff_per_col=dict(part.max_rel_diff_per_col),
            max_ulp_diff_per_col=dict(part.max_ulp_diff_per_col),
            differing_columns=diff_cols,
            parts=(part,),
        )

    def _rec(
        case_name: str,
        *,
        bit_identical: bool,
        run_status: str = "ok",
        term: str = "max_age",
    ) -> _verdict_types.CaseHarnessRecord:
        verdict = (
            "pass"
            if bit_identical and run_status == "ok"
            else "fail (not bit-identical)"
        )
        return _verdict_types.CaseHarnessRecord(
            suite="star",
            case=case_name,
            reference_status="mesa_26_4_1",
            reference_path=f"{case_name}.tsv",
            required_termination="max_age",
            verdict=verdict,
            numerics_mode="strict",
            executed=True,
            run_status=run_status,
            observed_termination=term,
            termination_matches=term == "max_age",
            steps=5,
            retries=0,
            iters=5,
            mean_iters=1.0,
            mesa_steps=5,
            mesa_retries=0,
            mesa_iters=5,
            mesa_mean_iters=1.0,
            mesa_iters_rows=5,
            stage_steps=(5,),
            mesa_stage_steps=(5,),
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            known_gap_issue="",
            known_gap_reason="",
            comparison=_comp(diff_unused=0.0 if bit_identical else 1.0e-4),
            full_comparison=_full(case_name, bit_identical=bit_identical),
            artifacts_comparison=declared_artifacts.CaseArtifactsComparison(
                suite="star",
                case=case_name,
                status="ok",
                byte_identical=True,
                total_ref_files=1,
                total_run_files=1,
                identical_files=1,
                differing_files=0,
                missing_run_files=0,
                extra_run_files=0,
                covered_kinds=("profile",),
                files=(),
            ),
        )

    base_payload = report_json.build_deterministic_baseline_payload(
        manifest,
        [
            _rec("cand_replaces", bit_identical=True),
            _rec("kept_slim", bit_identical=True),
            _rec("non_identical", bit_identical=False),
        ],
        {},
    )
    base_path = hh_dir / "baseline_run_26_4_1.json"
    base_path.write_text(
        json.dumps(base_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    cand_recs = [
        _rec("cand_replaces", bit_identical=True),
        _rec(
            "kept_slim",
            bit_identical=False,
            run_status="timeout",
            term="timeout",
        ),
        _rec("non_identical", bit_identical=False),
    ]
    cand_payload = report_json.build_report_payload(
        manifest, cand_recs, {}, slim_bit_identical=False
    )
    cand_path = tmp_path / "baseline_candidate.json"
    cand_path.write_text(
        json.dumps(cand_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    assert (
        mod.main(
            ["merge_baseline_candidate.py", str(cand_path), str(base_path)]
        )
        == 0
    )
    out = json.loads(base_path.read_text(encoding="utf-8"))
    by_case = {r["case"]: r for r in out["cases"]}

    for name in ("cand_replaces", "kept_slim"):
        row = by_case[name]
        assert row["verdict"] == "pass"
        assert row["comparison"]["slimmed"] is True
        assert "unused_extra" not in row["comparison"]["final_diffs"]
        assert all(
            d["column"] != "unused_extra"
            for d in row["comparison"]["track_deviations"]
        )
        assert "max_abs_diff_per_col" not in row["full_history_comparison"]
        assert "ref_columns" not in row["full_history_comparison"]["parts"][0]
        assert row["full_history_comparison"]["parts"][0]["total_ref_cols"] == 4

    bad = by_case["non_identical"]
    assert "slimmed" not in bad["comparison"]
    assert "unused_extra" in bad["comparison"]["final_diffs"]
    assert "max_abs_diff_per_col" in bad["full_history_comparison"]
    assert "ref_columns" in bad["full_history_comparison"]["parts"][0]


def test_merge_baseline_slims_identical_artifact_files_losslessly(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``merge_baseline_candidate`` drops identical files and keeps diffs."""
    mod = _load()
    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "c_pass"): (5,), ("star", "c_diff"): (5,)},
    )
    hh_dir = tmp_path / "benchmarks" / "history_harness"
    hh_dir.mkdir(parents=True)
    specs = tuple(
        case_manifest.CaseManifestEntry(
            suite="star",
            case=name,
            reference_status="mesa_26_4_1",
            reference_path=f"{name}.tsv",
            required_termination="max_age",
            independent_var="star_age",
            final_tolerances={},
            track_tolerances={},
        )
        for name in ("c_pass", "c_diff")
    )
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1",
        zenodo_record="19722306",
        cases=specs,
    )
    (hh_dir / "case_manifest.toml").write_text(
        "[metadata]\n"
        'mesa_release = "26.4.1"\n'
        'zenodo_record = "19722306"\n\n'
        + "".join(
            f'[[cases]]\nsuite = "star"\ncase = "{name}"\n'
            'reference_status = "mesa_26_4_1"\n'
            f'reference_path = "{name}.tsv"\n'
            'required_termination = "max_age"\n'
            'independent_var = "star_age"\n'
            for name in ("c_pass", "c_diff")
        ),
        encoding="utf-8",
    )
    (hh_dir / "known_gaps.toml").write_text("gaps = []\n", encoding="utf-8")

    ident_file = declared_artifacts.FileArtifactComparison(
        relpath="final.mod",
        kind="mod",
        status="identical",
        diff_category="identical_with_skips",
        byte_identical=False,
        skipped=("provenance:date",),
    )
    diff_file = declared_artifacts.FileArtifactComparison(
        relpath="photos/x005",
        kind="photo",
        status="differs",
        diff_category="data_differs",
        byte_identical=False,
        first_diff_byte=8,
    )

    def _rec_art(
        name: str, identical: bool
    ) -> _verdict_types.CaseHarnessRecord:
        part = fhc_types.PartComparison(
            part="LOGS/history.data",
            ref_path="LOGS/history.data",
            run_path="LOGS/history.data",
            reference_kind="full",
            status="bit_identical",
            bit_identical=True,
            byte_identical=True,
            ref_rows=5,
            run_rows=5,
            compared_rows=5,
            identical_rows=5,
            ref_columns=("model_number",),
            run_columns=("model_number",),
            columns_only_in_ref=(),
            columns_only_in_run=(),
            shared_cols=1,
            identical_cols=1,
            first_diff=None,
            max_abs_diff_per_col={"model_number": 0.0},
            max_rel_diff_per_col={"model_number": 0.0},
            max_ulp_diff_per_col={"model_number": 0},
            differing_columns=(),
        )
        arts = declared_artifacts.CaseArtifactsComparison(
            suite="star",
            case=name,
            status="ok" if identical else "differs",
            byte_identical=identical,
            total_ref_files=1 if identical else 2,
            total_run_files=1 if identical else 2,
            identical_files=1,
            differing_files=0 if identical else 1,
            missing_run_files=0,
            extra_run_files=0,
            covered_kinds=("mod",) if identical else ("mod", "photo"),
            files=(ident_file,) if identical else (ident_file, diff_file),
            counts_by_kind={
                "mod": {
                    "ref_files": 1,
                    "identical": 1,
                    "differs": 0,
                    "missing_run_file": 0,
                    "extra_run_file": 0,
                    "unreferenced_run_file": 0,
                }
            },
        )
        return _verdict_types.CaseHarnessRecord(
            suite="star",
            case=name,
            reference_status="mesa_26_4_1",
            reference_path=f"{name}.tsv",
            required_termination="max_age",
            verdict="pass" if identical else "fail (artifact)",
            numerics_mode="strict",
            executed=True,
            run_status="ok",
            observed_termination="max_age",
            termination_matches=True,
            steps=5,
            retries=0,
            iters=5,
            mean_iters=1.0,
            mesa_steps=5,
            mesa_retries=0,
            mesa_iters=5,
            mesa_mean_iters=1.0,
            mesa_iters_rows=5,
            stage_steps=(5,),
            mesa_stage_steps=(5,),
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            known_gap_issue="",
            known_gap_reason="",
            comparison=history_types.HistoryComparison(
                independent_var="star_age",
                ref_rows=5,
                run_rows=5,
                overlap_min=0.0,
                overlap_max=1.0,
                final_diffs={"star_age": 0.0},
                within_final_tolerances=True,
                failed_final_columns=(),
                track_deviations=(),
                within_track_tolerances=True,
                failed_track_columns=(),
                first_diverging_step=None,
                first_diverging_x=None,
                ref_span=1.0,
            ),
            full_comparison=fhc_types.FullHistoryComparison(
                suite="star",
                case=name,
                status="bit_identical",
                bit_identical=True,
                byte_identical=True,
                judged_part="LOGS/history.data",
                identical_rows=5,
                total_ref_rows=5,
                total_run_rows=5,
                compared_rows=5,
                identical_cols=1,
                total_ref_cols=1,
                total_run_cols=1,
                columns_only_in_ref=(),
                columns_only_in_run=(),
                first_diff=None,
                max_abs_diff_per_col=dict(part.max_abs_diff_per_col),
                max_rel_diff_per_col=dict(part.max_rel_diff_per_col),
                max_ulp_diff_per_col=dict(part.max_ulp_diff_per_col),
                differing_columns=(),
                parts=(part,),
            ),
            artifacts_comparison=arts,
        )

    base_path = hh_dir / "baseline_run_26_4_1.json"
    base_payload = report_json.build_deterministic_baseline_payload(
        manifest,
        [_rec_art("c_pass", True), _rec_art("c_diff", False)],
        {},
    )
    base_path.write_text(
        json.dumps(base_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    cand_path = tmp_path / "cand.json"
    cand_payload = report_json.build_report_payload(
        manifest,
        [_rec_art("c_pass", True), _rec_art("c_diff", False)],
        {},
        slim_bit_identical=False,
    )
    cand_path.write_text(
        json.dumps(cand_payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    assert (
        mod.main(
            ["merge_baseline_candidate.py", str(cand_path), str(base_path)]
        )
        == 0
    )
    out = json.loads(base_path.read_text(encoding="utf-8"))
    by_case = {r["case"]: r for r in out["cases"]}
    p_ac = by_case["c_pass"]["artifacts_comparison"]
    assert by_case["c_pass"]["verdict"] == "pass"
    assert p_ac["slimmed"] is True
    assert p_ac["files"] == []
    assert p_ac["skipped_file_count"] == 1
    assert p_ac["applied_skips"] == ["provenance:date"]

    d_ac = by_case["c_diff"]["artifacts_comparison"]
    assert d_ac["slimmed"] is True
    assert [f["relpath"] for f in d_ac["files"]] == ["photos/x005"]
    assert d_ac["skipped_file_count"] == 1
    assert d_ac["applied_skips"] == ["provenance:date"]
