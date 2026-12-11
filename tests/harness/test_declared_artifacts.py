# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``#1024`` declared non-history artifact preservation."""

from __future__ import annotations

import pathlib

import pytest

from spyres import _stage_logs_runner
from spyres.testing.compare import declared_artifacts
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    case_manifest,
    report_json,
    report_markdown,
)

pytestmark = pytest.mark.invariant


def _spec_for_case(
    suite: case_manifest.SuiteName = "star",
    case: str = "1.3M_ms_high_Z",
) -> case_manifest.CaseManifestEntry:
    return case_manifest.CaseManifestEntry(
        suite=suite,
        case=case,
        reference_status="mesa_26_4_1",
        reference_path=f"runs/{suite}/{case}/LOGS/history.data",
        required_termination="max_model_number",
        independent_var="star_age",
        final_tolerances={},
        track_tolerances={},
    )


def _outcome_ok(history_path: pathlib.Path) -> _verdict_types.TraceRunOutcome:
    return _verdict_types.TraceRunOutcome(
        suite="star",
        case="1.3M_ms_high_Z",
        status="ok",
        termination_code="max_model_number",
        steps=10,
        retries=0,
        wall_time_sec=0.5,
        peak_rss_gb=0.2,
        history_path=history_path,
        numerics_mode="strict",
    )


def test_classify_artifact_kind_covers_all_declared_categories() -> None:
    """Verify non-history classification and metadata/history exclusions."""
    assert declared_artifacts.classify_artifact_kind("final.mod") == "mod"
    assert (
        declared_artifacts.classify_artifact_kind("outputs/sample_0001.mod")
        == "mod"
    )
    assert (
        declared_artifacts.classify_artifact_kind("LOGS/profile1.data")
        == "profile"
    )
    assert (
        declared_artifacts.classify_artifact_kind("LOGS/profiles.index")
        == "profile"
    )
    assert (
        declared_artifacts.classify_artifact_kind(
            "stage_logs/part_01_inlist/profile2.data"
        )
        == "profile"
    )
    assert declared_artifacts.classify_artifact_kind("photos/x100") == "photo"
    assert declared_artifacts.classify_artifact_kind("photos1/x050") == "photo"
    assert declared_artifacts.classify_artifact_kind("sdb.photo") == "photo"
    assert (
        declared_artifacts.classify_artifact_kind("LOGS/map.data") == "rsp_map"
    )
    assert (
        declared_artifacts.classify_artifact_kind("outputs/sample_0001.data")
        == "astero_output"
    )
    assert (
        declared_artifacts.classify_artifact_kind("7B_2nd_crossing.data")
        == "extras_output"
    )
    assert (
        declared_artifacts.classify_artifact_kind("freqs.dat")
        == "extras_output"
    )

    for ignored in (
        "inlists/inlist",
        "LOGS/history.data",
        "LOGS/map_history.data",
        "binary_history.data",
        "stage_logs/stages.tsv",
        "stage_logs/part_01_inlist/history.data",
        "tracks/track_0001.data",
        "pulse_tap/modes.tsv",
        "LOGS/pgstar.dat",
        "pgstar_out/grid1000219.ps",
        "out.txt",
        "case_result.json",
    ):
        assert declared_artifacts.classify_artifact_kind(ignored) is None


_PROFILE_LAYOUT_REF = (
    "                  1                   2                   3\n"
    "       model_number                date            compiler\n"
    '                 10          "20261115"          "gfortran"\n'
    "\n"
    "                  1                   2\n"
    "               zone                mass\n"
    "                  1     1.0000000000D+00\n"
)


def test_extras_profile_layout_with_only_provenance_diffs_is_metadata_only(
    tmp_path: pathlib.Path,
) -> None:
    """An extras artifact such as final_profile.data gets the profile check."""
    ref_case = tmp_path / "ref" / "runs" / "star" / "carbon_kh"
    run_case = tmp_path / "run"
    run_text = _PROFILE_LAYOUT_REF.replace('"20261115"', '"20261210"').replace(
        '"gfortran"', '   "rustc"'
    )
    for root, text in ((ref_case, _PROFILE_LAYOUT_REF), (run_case, run_text)):
        root.mkdir(parents=True)
        (root / "final_profile.data").write_text(text, encoding="utf-8")

    comp = declared_artifacts.compare_case_artifacts(
        "star", "carbon_kh", [tmp_path / "ref"], run_case
    )

    (fcomp,) = comp.files
    assert fcomp.kind == "extras_output"
    assert fcomp.diff_category == "metadata_header_only"
    assert not comp.ok


def test_extras_file_in_profile_layout_with_a_changed_value_is_data_differs(
    tmp_path: pathlib.Path,
) -> None:
    ref_case = tmp_path / "ref" / "runs" / "star" / "carbon_kh"
    run_case = tmp_path / "run"
    run_text = _PROFILE_LAYOUT_REF.replace(
        "1.0000000000D+00", "1.0000000001D+00"
    )
    for root, text in ((ref_case, _PROFILE_LAYOUT_REF), (run_case, run_text)):
        root.mkdir(parents=True)
        (root / "final_profile.data").write_text(text, encoding="utf-8")

    comp = declared_artifacts.compare_case_artifacts(
        "star", "carbon_kh", [tmp_path / "ref"], run_case
    )

    (fcomp,) = comp.files
    assert fcomp.diff_category == "data_differs"


def test_artifact_provenance_keys_are_the_history_comparator_keys() -> None:
    from spyres.testing.compare.history import types as history_types

    assert (
        declared_artifacts._VOLATILE_PROFILE_HEADER_KEYS
        is history_types.DEFAULT_IGNORED_HEADER_KEYS
    )


def test_compare_case_artifacts_exact_and_byte_diffs(
    tmp_path: pathlib.Path,
) -> None:
    """Catch exact matches, 1-byte diffs, metadata headers, and format diffs."""
    ref_root = tmp_path / "ref"
    ref_case = ref_root / "runs" / "star" / "1.3M_ms_high_Z"
    run_case = tmp_path / "run"

    prof_body = (
        "                  1                   2\n"
        "       model_number            compiler\n"
        '                 10           "gfortran"\n'
        "\n"
        "                  1                   2\n"
        "               zone                mass\n"
        "                  1     1.0000000000D+00\n"
    )
    prof_meta_run = (
        "                  1                   2\n"
        "       model_number            compiler\n"
        '                 10              "rustc"\n'
        "\n"
        "                  1                   2\n"
        "               zone                mass\n"
        "                  1     1.0000000000D+00\n"
    )
    mod_ref = (
        "36 -- model for mesa/star, cgs units.\n"
        "! note\n"
        "        model_number = 10\n"
        "             n_shells = 1\n"
        "  zone       lnd\n"
        "     1  1.0000000000000000D+00\n"
    )
    mod_meta = (
        "36 -- model for mesa/star, cgs units.\n"
        "! spyres math_backend: strict\n"
        "        model_number = 10\n"
        "             n_shells = 1\n"
        "  zone       lnd\n"
        "     1  1.0000000000000000D+00\n"
    )

    for rel, payload in (
        ("final.mod", mod_ref.encode("utf-8")),
        ("LOGS/profile1.data", prof_body.encode("utf-8")),
        ("photos/x010", b"\x00\x00\x00\x04MESA"),
        ("map.data", b"map-ok\n"),
    ):
        p = ref_case / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)

    # Identical pass first
    for rel, payload in (
        ("final.mod", mod_ref.encode("utf-8")),
        ("LOGS/profile1.data", prof_body.encode("utf-8")),
        ("photos/x010", b"\x00\x00\x00\x04MESA"),
        ("map.data", b"map-ok\n"),
    ):
        p = run_case / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(payload)

    ok_comp = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case
    )
    assert ok_comp.ok
    assert ok_comp.byte_identical
    assert ok_comp.status == "ok"
    assert ok_comp.identical_files == 4

    # Introduce strict mismatches in each category
    (run_case / "final.mod").write_bytes(mod_meta.encode("utf-8"))
    (run_case / "LOGS/profile1.data").write_bytes(prof_meta_run.encode("utf-8"))
    (run_case / "photos/x010").write_bytes(b"FMPHOTO2\x00\x01")
    (run_case / "map.data").write_bytes(b"map-no\n")

    diff_comp = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case
    )
    assert not diff_comp.ok
    assert not diff_comp.byte_identical
    assert diff_comp.differing_files == 4

    by_rel = {f.relpath: f for f in diff_comp.files}
    assert by_rel["final.mod"].diff_category == "metadata_header_only"
    assert by_rel["LOGS/profile1.data"].diff_category == "metadata_header_only"
    assert by_rel["photos/x010"].diff_category == "format_mismatch"
    assert by_rel["map.data"].diff_category == "data_differs"
    assert by_rel["map.data"].first_diff_byte == 4
    assert by_rel["map.data"].first_diff_line == 1

    # Missing run file check & strict mod body ULP diff
    (run_case / "map.data").unlink()
    (run_case / "final.mod").write_bytes(
        mod_ref.replace("D+00", "D+01").encode("utf-8")
    )
    comp2 = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case
    )
    by_rel2 = {f.relpath: f for f in comp2.files}
    assert by_rel2["map.data"].status == "missing_run_file"
    assert by_rel2["final.mod"].diff_category == "data_differs"


def test_unreferenced_run_outputs_do_not_falsely_count_as_extra(
    tmp_path: pathlib.Path,
) -> None:
    """Keep unreferenced profile/photo outputs separate when ref lacks them."""
    ref_root = tmp_path / "ref"
    ref_case = ref_root / "runs" / "star" / "1.3M_ms_high_Z"
    ref_case.mkdir(parents=True)
    (ref_case / "final.mod").write_bytes(b"model-a\n")

    run_case = tmp_path / "run"
    (run_case / "LOGS").mkdir(parents=True)
    (run_case / "photos").mkdir(parents=True)
    (run_case / "final.mod").write_bytes(b"model-a\n")
    (run_case / "LOGS/profile1.data").write_bytes(b"profile\n")
    (run_case / "photos/x010").write_bytes(b"photo\n")

    comp = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case
    )
    assert comp.ok
    assert comp.extra_run_files == 0
    assert len(comp.unreferenced_run_files) == 2

    # Covered kind ("mod") writing an extra file DOES count as extra_run_file.
    (run_case / "zams.mod").write_bytes(b"extra-mod\n")
    comp2 = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case
    )
    assert not comp2.ok
    assert comp2.extra_run_files == 1


def test_enforce_artifacts_fails_passing_record_when_bytes_differ(
    tmp_path: pathlib.Path,
) -> None:
    """Enforcing declared artifacts turns an otherwise pass into fail."""
    spec = _spec_for_case()
    hist = tmp_path / "LOGS" / "history.data"
    hist.parent.mkdir(parents=True)
    hist.write_text("placeholder", encoding="utf-8")

    diff_comp = declared_artifacts.CaseArtifactsComparison(
        suite="star",
        case="1.3M_ms_high_Z",
        status="differs",
        byte_identical=False,
        total_ref_files=1,
        total_run_files=1,
        identical_files=0,
        differing_files=1,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod",),
        files=(
            declared_artifacts.FileArtifactComparison(
                relpath="final.mod",
                kind="mod",
                status="differs",
                diff_category="data_differs",
                byte_identical=False,
                first_diff_byte=12,
                detail="zone1:lnd(ulp=1)",
            ),
        ),
    )

    rec = _case_verdict.evaluate_case_record(
        spec,
        {},
        _outcome_ok(hist),
        artifacts_comparison=diff_comp,
        enforce_artifacts=True,
        preserve_legacy_verdict=None,
    )
    # Without matching full_comp this falls to fail (not bit-identical),
    # while error_message still records the artifact discrepancy.
    expected_msg = "artifact: final.mod [mod]: data_differs @ byte 12"
    assert expected_msg in rec.error_message

    # Direct verdict promotion check via round-trip + JSON/Markdown rendering
    pass_like = _verdict_types.CaseHarnessRecord(
        suite=spec.suite,
        case=spec.case,
        reference_status=spec.reference_status,
        reference_path=spec.reference_path,
        required_termination=spec.required_termination,
        verdict="pass",
        executed=True,
        run_status="ok",
        observed_termination="max_model_number",
        termination_matches=True,
        steps=10,
        retries=0,
        wall_time_sec=0.5,
        peak_rss_gb=0.2,
        known_gap_issue="",
        known_gap_reason="",
        comparison=None,
        artifacts_comparison=diff_comp,
    )
    payload = report_json.build_report_payload(
        case_manifest.HarnessManifest("26.4.1", "19722306", (spec,)),
        [pass_like],
    )
    assert "artifacts_summary" in payload["summary"]
    assert payload["cases"][0]["artifacts_comparison"]["differing_files"] == 1
    md = report_markdown.render_case_table_markdown(
        case_manifest.HarnessManifest("26.4.1", "19722306", (spec,)),
        [pass_like],
        summary=payload["summary"],
    )
    assert "## Declared Artifact Byte Comparisons" in md
    assert "`mod`" in md


def test_inlist_disables_profiles_and_artifact_copy(
    tmp_path: pathlib.Path,
) -> None:
    """Respect write_profiles_flag=.false. and harvest generated files."""
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "inlist").write_text(
        "&controls\n  extra_controls_inlist1_name = 'inlist_sub'\n/\n",
        encoding="utf-8",
    )
    (case_dir / "inlist_sub").write_text(
        "&controls\n  write_profiles_flag = .false.\n/\n",
        encoding="utf-8",
    )
    (case_dir / "rn").write_text("#!/bin/sh\n", encoding="utf-8")
    assert _stage_logs_runner.inlist_disables_profiles(case_dir, "inlist")

    (case_dir / "inlist_enabled").write_text(
        "&controls\n  profile_interval = 50\n/\n", encoding="utf-8"
    )
    assert not _stage_logs_runner.inlist_disables_profiles(
        case_dir, "inlist_enabled"
    )

    pre = _stage_logs_runner.snapshot_dir_hashes(case_dir)
    (case_dir / "final.mod").write_bytes(b"saved-mod")
    (case_dir / "photos").mkdir()
    (case_dir / "photos" / "x050").write_bytes(b"photo-bytes")
    out_dir = tmp_path / "out"
    copied = _stage_logs_runner.copy_generated_artifacts(case_dir, pre, out_dir)
    assert sorted(copied) == ["final.mod", "photos/x050"]
    assert (out_dir / "final.mod").read_bytes() == b"saved-mod"
    assert (out_dir / "photos" / "x050").read_bytes() == b"photo-bytes"


def test_staged_case_resolves_a_relative_mesa_dir_to_the_mesa_root(
    tmp_path: pathlib.Path,
) -> None:
    """A staged case's ``mesa_dir = '../../..'`` reaches the root ``data/``."""
    mesa_root = tmp_path / "mesa"
    case_dir = mesa_root / "star" / "test_suite" / "case_a"
    case_dir.mkdir(parents=True)
    (case_dir / "inlist").write_text(
        "&star_job\n  mesa_dir = '../../..'\n/\n", encoding="utf-8"
    )
    (mesa_root / "star" / "test_suite" / "case_b").mkdir()
    (mesa_root / "data").mkdir()
    (mesa_root / "data" / "version_number").write_text(
        "26.4.1\n", encoding="utf-8"
    )
    stage_root = tmp_path / "stage"
    stage_root.mkdir()

    staged = _stage_logs_runner._stage_case_tree(case_dir, stage_root)

    assert staged == stage_root / "star" / "test_suite" / "case_a"
    assert (staged / "../../.." / "data" / "version_number").read_text(
        encoding="utf-8"
    ) == "26.4.1\n"
    assert (staged.parent / "case_b").is_dir()
    assert not (mesa_root / "star" / "test_suite" / "case_a" / "LOGS").exists()
