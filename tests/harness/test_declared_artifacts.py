# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for ``#1024`` declared non-history artifact preservation."""

from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import struct
import types
from typing import cast

import pytest

from spyres import _stage_logs_runner
from spyres.testing.compare import artifact_masks, declared_artifacts
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    case_manifest,
    known_gaps_gate,
    report_json,
    report_markdown,
    report_sections,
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


def test_profile_layout_differing_only_in_date_and_compiler_is_identical(
    tmp_path: pathlib.Path,
) -> None:
    """Provenance values are skipped field by field, also in extras files.

    An extras artifact such as final_profile.data gets the same check as a
    profile. With ``ignored_header_keys=()`` (``--strict-headers``) the
    same file differs.
    """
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
    assert fcomp.status == "identical"
    assert fcomp.diff_category == "identical_with_skips"
    assert not fcomp.byte_identical
    assert fcomp.skipped == ("provenance:compiler", "provenance:date")
    assert comp.ok and comp.byte_identical
    assert comp.skipped_files == (fcomp,)

    strict = declared_artifacts.compare_case_artifacts(
        "star",
        "carbon_kh",
        [tmp_path / "ref"],
        run_case,
        ignored_header_keys=(),
    )
    (sfile,) = strict.files
    assert sfile.diff_category == "metadata_header_only"
    assert not strict.ok


def _write_pair(
    tmp_path: pathlib.Path, rel: str, ref: bytes, run: bytes
) -> tuple[pathlib.Path, pathlib.Path]:
    ref_case = tmp_path / "ref" / "runs" / "star" / "case"
    run_case = tmp_path / "run"
    for root, payload in ((ref_case, ref), (run_case, run)):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
    return tmp_path / "ref", run_case


@pytest.mark.parametrize(
    "run_text",
    [
        # A header field outside the provenance set.
        _PROFILE_LAYOUT_REF.replace(
            "                 10", "                 11"
        ),
        # A provenance value of a different width changes the layout.
        _PROFILE_LAYOUT_REF.replace('"gfortran"', '"rustc"'),
    ],
)
def test_profile_differing_outside_provenance_values_is_not_identical(
    tmp_path: pathlib.Path, run_text: str
) -> None:
    ref_root, run_case = _write_pair(
        tmp_path,
        "LOGS/profile1.data",
        _PROFILE_LAYOUT_REF.encode(),
        run_text.encode(),
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"
    assert not fcomp.skipped
    assert not comp.ok


def test_profile_differing_in_version_number_is_not_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref = (
        "                  1                   2                   3\n"
        "     version_number                date            compiler\n"
        '          "r26.4.1"          "20261115"          "gfortran"\n'
        "\n"
        "                  1\n"
        "               zone\n"
        "                  1\n"
    )
    run = ref.replace('"r26.4.1"', ' "spyres"').replace(
        '"20261115"', '"20261210"'
    )
    ref_root, run_case = _write_pair(
        tmp_path, "LOGS/profile1.data", ref.encode(), run.encode()
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"
    assert fcomp.diff_category == "data_differs"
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

    # With every header value compared (--strict-headers), the profile's
    # compiler value is a difference too.
    diff_comp = declared_artifacts.compare_case_artifacts(
        "star", "1.3M_ms_high_Z", [ref_root], run_case, ignored_header_keys=()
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


def _ssm_bytes(records: list[list[float]]) -> bytes:
    """gfortran unformatted records of float64 words (4-byte markers)."""
    out = b""
    for words in records:
        payload = struct.pack(f"<{len(words)}d", *words)
        marker = struct.pack("<i", len(payload))
        out += marker + payload + marker
    return out


_SSM_REF = [
    [-1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.9e-310],  # ssmmod, word 7 a stack value
    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 1.2e-314],  # ssummm
    [1.0, 1.5, 2.5, 3.5, 4.5, 5.5, 7.7e-310],
]


def _repo_masks() -> tuple[artifact_masks.ArtifactMask, ...]:
    return artifact_masks.load_artifact_masks(
        artifact_masks.default_masks_path(case_manifest.repo_root())
    )


def test_declared_mask_list_covers_word_7_of_adipls_ssm_records() -> None:
    by_file = {f: m for m in _repo_masks() for f in m.file}
    for name in ("ttt.adipls.ssm", "fort.15"):
        mask = by_file[name]
        assert (mask.layout, mask.record_words, mask.word) == (
            "fortran_unformatted",
            7,
            7,
        )
        assert mask.issue == "#1654"


@pytest.mark.parametrize("rel", ["ttt.adipls.ssm", "fort.15"])
def test_ssm_differing_only_in_masked_word_7_is_identical(
    tmp_path: pathlib.Path, rel: str
) -> None:
    run = [list(r) for r in _SSM_REF]
    for rec in run:
        rec[6] = 0.0  # SPYRES writes 0 in the unset word
    ref_root, run_case = _write_pair(
        tmp_path, rel, _ssm_bytes(_SSM_REF), _ssm_bytes(run)
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "identical"
    assert fcomp.diff_category == "identical_with_skips"
    assert not fcomp.byte_identical
    assert len(fcomp.skipped) == 1 and fcomp.skipped[0].startswith("mask:")
    assert "(3 words)" in fcomp.detail
    assert comp.ok

    # Without the declared masks the same file differs.
    bare = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case
    )
    assert not bare.ok


def test_ssm_differing_one_word_before_the_mask_is_not_identical(
    tmp_path: pathlib.Path,
) -> None:
    run = [list(r) for r in _SSM_REF]
    run[1][6] = 0.0
    run[1][5] = 5.000000000000001  # word 6 is compared
    ref_root, run_case = _write_pair(
        tmp_path, "ttt.adipls.ssm", _ssm_bytes(_SSM_REF), _ssm_bytes(run)
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"
    assert not fcomp.skipped
    assert not comp.ok


def test_ssm_with_a_different_record_structure_is_not_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref_root, run_case = _write_pair(
        tmp_path,
        "ttt.adipls.ssm",
        _ssm_bytes(_SSM_REF),
        _ssm_bytes(_SSM_REF[:2]),
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    assert comp.files[0].status == "differs"


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        (
            'id = "a"\nfile = "x"\nlayout = "fortran_unformatted"\n'
            'record_words = 7\nword = 8\nreason = "r"\nissue = "#1"\n',
            "outside",
        ),
        (
            'id = "a"\nfile = "x"\nlayout = "text"\n'
            'record_words = 7\nword = 7\nreason = "r"\nissue = "#1"\n',
            "layout",
        ),
        (
            'id = "a"\nfile = "x"\nlayout = "fortran_unformatted"\n'
            'record_words = 7\nword = 7\nreason = "r"\nissue = "TBD"\n',
            "issue",
        ),
        (
            'id = "a"\nfile = "x"\nlayout = "fortran_unformatted"\n'
            'record_words = 7\nword = 7\nissue = "#1"\n',
            "missing key",
        ),
    ],
)
def test_mask_list_rejects_malformed_entries(
    tmp_path: pathlib.Path, entry: str, match: str
) -> None:
    path = tmp_path / "artifact_masks.toml"
    path.write_text("[[masks]]\n" + entry, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        artifact_masks.load_artifact_masks(path)


def test_case_table_lists_files_matched_with_declared_skips(
    tmp_path: pathlib.Path,
) -> None:
    run = [list(r) for r in _SSM_REF]
    for rec in run:
        rec[6] = 0.0
    ref_root, run_case = _write_pair(
        tmp_path, "ttt.adipls.ssm", _ssm_bytes(_SSM_REF), _ssm_bytes(run)
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    record = cast(
        "_verdict_types.CaseHarnessRecord",
        types.SimpleNamespace(artifacts_comparison=comp),
    )
    text = "\n".join(
        report_sections._render_declared_artifacts_section([record])
    )
    assert "identical only with declared skips" in text
    assert "mask:adipls_ssm_word7" in text


def test_indexed_extra_controls_inlist_disables_profiles(
    tmp_path: pathlib.Path,
) -> None:
    """Follow ``extra_controls_inlist_name(1)`` to ``write_profiles_flag``."""
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    (case_dir / "inlist_header").write_text(
        "&controls\n"
        "  read_extra_controls_inlist(1) = .true.\n"
        "  extra_controls_inlist_name(1) = 'inlist_body'\n"
        "/\n",
        encoding="utf-8",
    )
    (case_dir / "inlist_body").write_text(
        "&controls\n  write_profiles_flag = .false.\n/\n", encoding="utf-8"
    )
    assert _stage_logs_runner.inlist_disables_profiles(
        case_dir, "inlist_header"
    )


# A MESA 26.4.1 star photo (irradiated_planet, model 84; rotation off,
# nz = 441, species = 8, nvar_hydro = 4) and the part-2 layout of
# `output_star_photo` (`star/private/photo_out.f90:76-80`).
_PHOTO_FIXTURE = (
    case_manifest.repo_root()
    / "crates/spyres-star/tests/data/mesa_26_4_1_photos/irradiated_planet_x084"
)
_PHOTO_NZ = 441
_PHOTO_TAIL0 = _PHOTO_NZ * (1 + 8 + 4)  # dq, xa, xh words before omega


def _photo_part2_offset(data: bytes) -> int:
    pos = 0
    for _ in range(5):
        (n,) = struct.unpack_from("<i", data, pos)
        pos += n + 8
    return pos + 4


def _set_photo_words(data: bytes, array_index: int, value: float) -> bytes:
    """Set every word of tail array `array_index` (omega = 0) to `value`."""
    out = bytearray(data)
    base = _photo_part2_offset(data)
    lo = base + (_PHOTO_TAIL0 + array_index * _PHOTO_NZ) * 8
    struct.pack_into(f"<{_PHOTO_NZ}d", out, lo, *([value] * _PHOTO_NZ))
    return bytes(out)


def _zero_unset_rotation_words(data: bytes) -> bytes:
    for idx in (1, 4, 5):  # j_rot, D_ST_start, nu_ST_start
        data = _set_photo_words(data, idx, 0.0)
    return data


def test_star_photo_differing_only_in_unset_rotation_words_is_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref = _PHOTO_FIXTURE.read_bytes()
    run = _zero_unset_rotation_words(ref)
    assert run != ref
    ref_root, run_case = _write_pair(tmp_path, "photos/x084", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "identical"
    assert fcomp.skipped == ("mask:star_photo_unset_rotation_arrays",)
    assert comp.ok


@pytest.mark.parametrize(
    "relpath", ["photos/1000", "photos/1_x084", "sdb.photo"]
)
def test_star_photo_mask_covers_every_photo_name(
    tmp_path: pathlib.Path, relpath: str
) -> None:
    # A model number that is a multiple of 10**photo_digits names the photo
    # by the bare number (`star/private/star_utils.f90:343-347`), a
    # binary's star photos carry the star's prefix, and star_job's
    # save_photo_filename names the photo saved at termination.
    ref = _PHOTO_FIXTURE.read_bytes()
    run = _zero_unset_rotation_words(ref)
    ref_root, run_case = _write_pair(tmp_path, relpath, ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "identical"
    assert fcomp.skipped == ("mask:star_photo_unset_rotation_arrays",)


def test_star_photo_differing_in_mlt_vc_is_not_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref = _PHOTO_FIXTURE.read_bytes()
    run = _set_photo_words(_zero_unset_rotation_words(ref), 2, 1.0)  # mlt_vc
    ref_root, run_case = _write_pair(tmp_path, "photos/x084", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"
    assert not comp.ok


def test_star_photo_with_rotation_on_is_compared_unmasked(
    tmp_path: pathlib.Path,
) -> None:
    ref = bytearray(_PHOTO_FIXTURE.read_bytes())
    # rotation_flag is logical 3 of part 1 (byte 36 of record 3's payload).
    (n0,) = struct.unpack_from("<i", ref, 0)
    (n1,) = struct.unpack_from("<i", ref, n0 + 8)
    body = n0 + 8 + n1 + 8 + 4
    struct.pack_into("<i", ref, body + 36, 1)
    run = _zero_unset_rotation_words(bytes(ref))
    ref_root, run_case = _write_pair(tmp_path, "photos/x084", bytes(ref), run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"


_RSP_PHOTO_FIXTURE = (
    case_manifest.repo_root()
    / "crates/spyres-star/tests/data/mesa_26_4_1_photos/rsp_BEP_x255"
)


def _records_of(data: bytes) -> list[tuple[int, int]]:
    out, pos = [], 0
    while pos < len(data):
        (n,) = struct.unpack_from("<i", data, pos)
        out.append((pos + 4, n))
        pos += n + 8
    return out


def _rsp_cell_offsets(data: bytes, cell_from_end: int) -> list[int]:
    """File offsets of one cell of each of the 33 per-zone RSP arrays.

    `cell_from_end` 0 is cell NZN+1, 1 is cell NZN. The RSP record follows
    the record holding NZN (`star/private/rsp_def.f90:365-394`): xa, 184
    bytes of scalars, 24 arrays of NZN+1 words, 316 bytes, 9 more arrays.
    """
    recs = _records_of(data)
    (species,) = struct.unpack_from("<i", data, recs[2][0] + 72)
    for (prev, plen), (start, length) in itertools.pairwise(recs):
        if plen != 4:
            continue
        (nzn,) = struct.unpack_from("<i", data, prev)
        n = nzn + 1
        head = species * 8 + 184
        if length != head + 33 * n * 8 + 316:
            continue
        starts = [head + j * n * 8 for j in range(24)]
        work0 = head + 24 * n * 8 + 316
        starts += [work0 + j * n * 8 for j in range(9)]
        cell = (n - 1 - cell_from_end) * 8
        return [start + s + cell for s in starts]
    raise AssertionError("no RSP record in the fixture")


def _rsp_photo_with(data: bytes, offsets: list[int], value: float) -> bytes:
    out = bytearray(data)
    for off in offsets:
        struct.pack_into("<d", out, off, value)
    return bytes(out)


def _part2_tail_words(data: bytes) -> tuple[int, int]:
    """Offset of omega in part 2 and nz, from the photo's own part 1."""
    recs = _records_of(data)
    body = recs[2][0]
    nz, nvar_hydro = struct.unpack_from("<2i", data, body + 12)
    (species,) = struct.unpack_from("<i", data, body + 72)
    return recs[5][0] + nz * (1 + species + nvar_hydro) * 8, nz


def _zero_unset_rotation_words_nz(run: bytes, ref: bytes) -> bytes:
    """Zero j_rot, D_ST_start and nu_ST_start (tail arrays 1, 4, 5)."""
    out = bytearray(run)
    tail0, nz = _part2_tail_words(ref)
    for idx in (1, 4, 5):
        struct.pack_into(f"<{nz}d", out, tail0 + idx * nz * 8, *([0.0] * nz))
    return bytes(out)


def _set_photo_words_nz(run: bytes, ref: bytes) -> bytes:
    """Zero mlt_vc (tail array 2), which an RSP run never sets."""
    out = bytearray(run)
    tail0, nz = _part2_tail_words(ref)
    struct.pack_into(f"<{nz}d", out, tail0 + 2 * nz * 8, *([0.0] * nz))
    return bytes(out)


def test_rsp_photo_differing_only_in_ghost_cells_and_mlt_vc_is_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref = _RSP_PHOTO_FIXTURE.read_bytes()
    run = _rsp_photo_with(ref, _rsp_cell_offsets(ref, 0), 1.25)
    run = _set_photo_words_nz(_zero_unset_rotation_words_nz(run, ref), ref)
    assert run != ref
    ref_root, run_case = _write_pair(tmp_path, "photos/x255", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "identical"
    assert "mask:rsp_photo_ghost_cells" in fcomp.skipped
    assert "mask:star_photo_rsp_unset_mlt_vc" in fcomp.skipped
    assert comp.ok


def test_rsp_photo_differing_in_last_real_cell_is_not_identical(
    tmp_path: pathlib.Path,
) -> None:
    ref = _RSP_PHOTO_FIXTURE.read_bytes()
    run = _rsp_photo_with(ref, _rsp_cell_offsets(ref, 1)[8:9], 1.25)  # T
    ref_root, run_case = _write_pair(tmp_path, "photos/x255", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "differs"
    assert not comp.ok


def _rsp_scalar_offset(data: bytes, scalar_index: int) -> int:
    """File offset of middle-block RSP scalar ``scalar_index`` (``RSTA``=23,
    ``RMIN``=24, ``PERIODLIN``=26; ``star/private/rsp_def.f90:384-388``).
    """
    recs = _records_of(data)
    species = int(struct.unpack_from("<i", data, recs[2][0] + 72)[0])
    for (prev, plen), (start, length) in itertools.pairwise(recs):
        if plen != 4:
            continue
        nzn = int(struct.unpack_from("<i", data, prev)[0])
        n = nzn + 1
        head = species * 8 + 184
        if length != head + 33 * n * 8 + 316:
            continue
        mid0 = head + 24 * n * 8
        return start + mid0 + scalar_index * 8
    raise AssertionError("no RSP record in the fixture")


def _with_u64_at(data: bytes, offset: int, bits: int) -> bytes:
    out = bytearray(data)
    struct.pack_into("<Q", out, offset, bits)
    return bytes(out)


def _with_rsp_flag(data: bytes, rsp_flag: int) -> bytes:
    out = bytearray(data)
    recs = _records_of(data)
    struct.pack_into("<i", out, recs[2][0] + 44, rsp_flag)
    return bytes(out)


_SNAN_U64 = 0x7FF4_0000_0000_0000


def test_rsp_photo_unset_rsta_masked_only_when_rsp_on_and_periodlin_snan(
    tmp_path: pathlib.Path,
) -> None:
    """``rsp_photo_unset_rsta`` masks RSTA on loaded RSP models (#1739)."""
    base = _RSP_PHOTO_FIXTURE.read_bytes()
    rsta_off = _rsp_scalar_offset(base, 23)
    plin_off = _rsp_scalar_offset(base, 26)

    # Loaded-model RSP photo: RSP_flag != 0 and PERIODLIN == sNaN.
    ref_loaded = _with_u64_at(base, plin_off, _SNAN_U64)
    run_loaded = _with_u64_at(ref_loaded, rsta_off, 0x4281_8C63_9CC1_5B33)
    ref_root, run_case = _write_pair(
        tmp_path / "loaded", "photos/x216", ref_loaded, run_loaded
    )
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    (fcomp,) = comp.files
    assert fcomp.status == "identical"
    assert fcomp.skipped == ("mask:rsp_photo_unset_rsta",)
    assert comp.ok

    # Same RSTA + sNaN bytes with RSP_flag == 0 must not be masked.
    ref_non_rsp = _with_rsp_flag(ref_loaded, 0)
    run_non_rsp = _with_rsp_flag(run_loaded, 0)
    ref_root2, run_case2 = _write_pair(
        tmp_path / "non_rsp", "photos/x216", ref_non_rsp, run_non_rsp
    )
    comp2 = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root2], run_case2, masks=_repo_masks()
    )
    assert comp2.files[0].status == "differs"
    assert not comp2.ok


def test_rsp_photo_rsta_diff_fails_when_periodlin_is_finite(
    tmp_path: pathlib.Path,
) -> None:
    """``create_RSP_model`` photos (finite PERIODLIN) still compare RSTA."""
    ref = _RSP_PHOTO_FIXTURE.read_bytes()
    rsta_off = _rsp_scalar_offset(ref, 23)
    plin_off = _rsp_scalar_offset(ref, 26)
    (plin_bits,) = struct.unpack_from("<Q", ref, plin_off)
    assert plin_bits != _SNAN_U64
    run = _with_u64_at(ref, rsta_off, 0)
    assert run != ref
    ref_root, run_case = _write_pair(tmp_path, "photos/x255", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    assert comp.files[0].status == "differs"
    assert not comp.ok


@pytest.mark.parametrize(
    ("scalar_index", "new_bits"),
    [
        (24, 0x4230_0000_0000_0000),  # RMIN (adjacent to RSTA)
        (26, 0x0000_0000_0000_0000),  # PERIODLIN (sNaN in ref vs 0.0 in run)
    ],
)
def test_rsp_photo_adjacent_scalar_diff_fails_even_when_periodlin_snan(
    tmp_path: pathlib.Path, scalar_index: int, new_bits: int
) -> None:
    """Neighboring scalars RMIN and PERIODLIN remain strictly compared."""
    base = _RSP_PHOTO_FIXTURE.read_bytes()
    rsta_off = _rsp_scalar_offset(base, 23)
    plin_off = _rsp_scalar_offset(base, 26)
    adj_off = _rsp_scalar_offset(base, scalar_index)
    ref = _with_u64_at(base, plin_off, _SNAN_U64)
    run = _with_u64_at(
        _with_u64_at(ref, rsta_off, 0x4281_8C63_9CC1_5B33), adj_off, new_bits
    )
    ref_root, run_case = _write_pair(tmp_path, "photos/x216", ref, run)
    comp = declared_artifacts.compare_case_artifacts(
        "star", "case", [ref_root], run_case, masks=_repo_masks()
    )
    assert comp.files[0].status == "differs"
    assert not comp.ok


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_scalars = []\nrsp_when = "loaded_model"\n'
            'reason = "r"\nissue = "#1739"\n',
            "rsp_scalars",
        ),
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_scalars = ["NO_SUCH"]\nrsp_when = "loaded_model"\n'
            'reason = "r"\nissue = "#1739"\n',
            "rsp_scalars",
        ),
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_scalars = "RSTA"\nrsp_when = "loaded_model"\n'
            'reason = "r"\nissue = "#1739"\n',
            "rsp_scalars",
        ),
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_scalars = ["RSTA"]\nrsp_when = "always"\n'
            'reason = "r"\nissue = "#1739"\n',
            "rsp_when",
        ),
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_scalars = ["RSTA"]\nreason = "r"\nissue = "#1739"\n',
            "missing key",
        ),
        (
            'id = "a"\nfile = "photos/*"\nlayout = "mesa_rsp_photo_scalars"\n'
            'rsp_when = "loaded_model"\nreason = "r"\nissue = "#1739"\n',
            "missing key",
        ),
    ],
)
def test_mask_list_rejects_malformed_rsp_scalar_entries(
    tmp_path: pathlib.Path, entry: str, match: str
) -> None:
    path = tmp_path / "artifact_masks.toml"
    path.write_text("[[masks]]\n" + entry, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        artifact_masks.load_artifact_masks(path)


def test_artifact_gap_kind_verdicts_and_missing_reference_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """``gap_kind = "artifact"`` covers artifact failures, never history."""
    import dataclasses

    from spyres.testing.compare import history_types
    from spyres.testing.compare.history import types as fhc_types
    from spyres.testing.harness import _step_gate

    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", "1.3M_ms_high_Z"): (10,)},
    )

    gaps_toml = tmp_path / "known_gaps.toml"
    gaps_toml.write_text(
        '[[gaps]]\nsuite = "star"\ncase = "1.3M_ms_high_Z"\n'
        'issue = "#1024"\ngap_kind = "artifact"\n'
        'reason = "Pending artifact capture."\n',
        encoding="utf-8",
    )
    loaded = case_manifest.load_known_gaps(gaps_toml)
    assert loaded[("star", "1.3M_ms_high_Z")].gap_kind == "artifact"

    spec = _spec_for_case()
    hist = tmp_path / "LOGS" / "history.data"
    hist.parent.mkdir(parents=True)
    hist.write_text("placeholder", encoding="utf-8")
    outcome = dataclasses.replace(_outcome_ok(hist), stage_steps=(10,))

    ok_hist = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=1.0,
        final_diffs={},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=1.0,
    )
    full_pass = fhc_types.FullHistoryComparison(
        suite="star",
        case="1.3M_ms_high_Z",
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="LOGS/history.data",
        identical_rows=10,
        total_ref_rows=10,
        total_run_rows=10,
        compared_rows=10,
        identical_cols=2,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=(),
        parts=(),
    )
    full_diff = fhc_types.FullHistoryComparison(
        suite="star",
        case="1.3M_ms_high_Z",
        status="diverged",
        bit_identical=False,
        byte_identical=False,
        judged_part="LOGS/history.data",
        identical_rows=9,
        total_ref_rows=10,
        total_run_rows=10,
        compared_rows=10,
        identical_cols=1,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=("log_L",),
        parts=(),
    )
    ok_arts = declared_artifacts.CaseArtifactsComparison(
        suite="star",
        case="1.3M_ms_high_Z",
        status="ok",
        byte_identical=True,
        total_ref_files=1,
        total_run_files=1,
        identical_files=1,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod",),
        files=(),
    )
    diff_arts = declared_artifacts.CaseArtifactsComparison(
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
                first_diff_byte=4,
            ),
        ),
    )
    noref_arts = declared_artifacts.CaseArtifactsComparison(
        suite="star",
        case="1.3M_ms_high_Z",
        status="no_reference",
        byte_identical=False,
        total_ref_files=0,
        total_run_files=3,
        identical_files=0,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=(),
        files=(),
    )

    # History-only run: emits 'pass (history only)', not stale, no excuse.
    rec_hist_pass = _case_verdict.evaluate_case_record(
        spec,
        loaded,
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_pass,
        enforce_artifacts=False,
    )
    assert rec_hist_pass.verdict == "pass (history only)"
    assert not rec_hist_pass.is_stale_known_gap

    rec_hist_fail = _case_verdict.evaluate_case_record(
        spec,
        loaded,
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_diff,
        enforce_artifacts=False,
    )
    assert rec_hist_fail.verdict == "fail (not bit-identical)"
    assert rec_hist_fail.is_undeclared_failure

    # Enforced artifacts: diff / missing-ref with no gap -> fail (artifact).
    rec_undec = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_pass,
        artifacts_comparison=diff_arts,
        enforce_artifacts=True,
    )
    assert rec_undec.verdict == "fail (artifact)"
    assert rec_undec.is_undeclared_failure

    rec_noref_undec = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_pass,
        artifacts_comparison=noref_arts,
        enforce_artifacts=True,
    )
    assert rec_noref_undec.verdict == "fail (artifact)"
    assert rec_noref_undec.is_undeclared_failure
    assert (
        "no reference artifacts (3 run files)" in rec_noref_undec.error_message
    )

    # Enforced artifacts: artifact gap covers diff and missing-ref.
    rec_decl = _case_verdict.evaluate_case_record(
        spec,
        loaded,
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_pass,
        artifacts_comparison=noref_arts,
        enforce_artifacts=True,
    )
    assert rec_decl.verdict == "declared gap (#1024)"
    assert not rec_decl.is_undeclared_failure
    assert not rec_decl.is_stale_known_gap

    # Enforced artifacts: passing artifact gap IS flagged stale.
    rec_stale = _case_verdict.evaluate_case_record(
        spec,
        loaded,
        outcome,
        precomputed_comparison=ok_hist,
        precomputed_full_comparison=full_pass,
        artifacts_comparison=ok_arts,
        enforce_artifacts=True,
    )
    assert rec_stale.verdict == "pass"
    assert rec_stale.is_stale_known_gap


def test_harness_artifact_ref_root_precedence_and_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    """Artifact bundle precedes histories and missing refs fail closed."""
    from spyres.testing.harness.cli import harness as cli_harness

    data_dir = tmp_path / "cache" / "data"
    art_dir = tmp_path / "cache" / "mesa_artifacts"
    hist_dir = tmp_path / "cache" / "mesa_histories"
    monkeypatch.setenv("SPYRES_DATA_DIR", str(data_dir))
    monkeypatch.delenv("SPYRES_ARTIFACTS_DIR", raising=False)
    monkeypatch.delenv("SPYRES_HISTORIES_DIR", raising=False)

    roots = cli_harness._resolve_artifact_ref_roots(None, None)
    resolved = [r.resolve() for r in roots]
    assert art_dir.resolve() in resolved
    assert hist_dir.resolve() in resolved
    assert resolved.index(art_dir.resolve()) < resolved.index(
        hist_dir.resolve()
    )

    # Without mesa_artifacts or explicit dir, validation fails closed.
    err = cli_harness._validate_artifact_ref_roots(None, None)
    assert "no artifact reference bundle" in err

    # Missing explicit --artifacts-ref-dir fails closed.
    err_exp = cli_harness._validate_artifact_ref_roots(
        None, str(tmp_path / "missing_refs")
    )
    assert "does not exist" in err_exp

    # Populating PROVENANCE.json under mesa_artifacts passes validation.
    art_dir.mkdir(parents=True)
    (art_dir / "PROVENANCE.json").write_text("{}\n", encoding="utf-8")
    assert cli_harness._validate_artifact_ref_roots(None, None) == ""


def _producer_manifest_and_hist(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str = "demo_case",
    *,
    declared_gap: bool = False,
) -> tuple[
    pathlib.Path,
    case_manifest.CaseManifestEntry,
    case_manifest.HarnessManifest,
    dict[tuple[str, str], case_manifest.KnownGapSpec],
    _verdict_types.TraceRunOutcome,
    object,
    object,
]:
    from spyres.testing.compare import history_types
    from spyres.testing.compare.history import types as fhc_types
    from spyres.testing.harness import _step_gate

    monkeypatch.setattr(
        _step_gate,
        "_mesa_stage_table",
        lambda: {("star", case): (10,)},
    )

    repo = tmp_path / "repo"
    (repo / "src" / "spyres").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "benchmarks" / "dashboard").mkdir(parents=True)
    (repo / "benchmarks" / "dashboard" / "github_snapshot.json").write_text(
        json.dumps({"known_gaps_issues": [{"number": 161, "state": "open"}]}),
        encoding="utf-8",
    )
    (repo / "benchmarks" / "history_harness").mkdir(parents=True)
    gap_toml = (
        f'[[gaps]]\nsuite = "star"\ncase = "{case}"\n'
        'issue = "#161"\ngap_kind = "artifact"\nreason = "Expected."\n'
        if declared_gap
        else "gaps = []\n"
    )
    gaps_path = repo / "benchmarks" / "history_harness" / "known_gaps.toml"
    gaps_path.write_text(gap_toml, encoding="utf-8")
    gaps = case_manifest.load_known_gaps(gaps_path) if declared_gap else {}

    spec = _spec_for_case("star", case)
    manifest = case_manifest.HarnessManifest(
        mesa_release="26.4.1", zenodo_record="19722306", cases=(spec,)
    )
    hist_path = tmp_path / "run_case" / "LOGS" / "history.data"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    hist_path.write_text("placeholder\n", encoding="utf-8")
    outcome = dataclasses.replace(
        _outcome_ok(hist_path), case=case, stage_steps=(10,)
    )
    ok_hist = history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=10,
        run_rows=10,
        overlap_min=0.0,
        overlap_max=1.0,
        final_diffs={},
        within_final_tolerances=True,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=True,
        failed_track_columns=(),
        first_diverging_step=None,
        first_diverging_x=None,
        ref_span=1.0,
    )
    full_pass = fhc_types.FullHistoryComparison(
        suite="star",
        case=case,
        status="bit_identical",
        bit_identical=True,
        byte_identical=True,
        judged_part="LOGS/history.data",
        identical_rows=10,
        total_ref_rows=10,
        total_run_rows=10,
        compared_rows=10,
        identical_cols=5,
        total_ref_cols=5,
        total_run_cols=5,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=None,
        max_abs_diff_per_col={},
        max_rel_diff_per_col={},
        max_ulp_diff_per_col={},
        differing_columns=(),
        parts=(),
    )
    return repo, spec, manifest, gaps, outcome, ok_hist, full_pass


def test_producer_chain_unreferenced_kind_with_manifest_fails_gate(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When artifacts_manifest.json exists, any extra kind fails the gate."""
    from spyres.testing.compare import history_types
    from spyres.testing.compare.history import types as fhc_types

    repo, spec, manifest, _, outcome, ok_hist, full_pass = (
        _producer_manifest_and_hist(tmp_path, monkeypatch)
    )
    ref_root = tmp_path / "ref"
    ref_case = ref_root / "runs" / "star" / spec.case
    ref_case.mkdir(parents=True)
    (ref_case / "artifacts_manifest.json").write_text("{}\n", encoding="utf-8")
    (ref_case / "final.mod").write_bytes(b"mod-ref\n")

    run_case = tmp_path / "run_case"
    (run_case / "final.mod").write_bytes(b"mod-ref\n")
    (run_case / "photos").mkdir(parents=True)
    (run_case / "photos" / "x010").write_bytes(b"unexpected-photo\n")

    art_comp = declared_artifacts.compare_case_artifacts(
        "star", spec.case, [ref_root], run_case
    )
    assert not art_comp.ok
    assert art_comp.status == "differs"
    assert art_comp.extra_run_files == 1
    assert art_comp.unreferenced_run_files == ()

    rec = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=cast(history_types.HistoryComparison, ok_hist),
        precomputed_full_comparison=cast(
            fhc_types.FullHistoryComparison, full_pass
        ),
        artifacts_comparison=art_comp,
        enforce_artifacts=True,
    )
    assert rec.verdict == "fail (artifact)"
    assert rec.is_undeclared_failure

    payload = report_json.build_report_payload(manifest, [rec], {})
    payload["run"] = {"compare_artifacts": True}
    rep_path = tmp_path / "report.json"
    rep_path.write_text(json.dumps(payload), encoding="utf-8")
    gate_res = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[rep_path],
        require_bit_identical_evidence=True,
    )
    assert not gate_res.ok
    assert any(
        "star/demo_case" in msg
        for msg in gate_res.undeclared_non_identical_cases
    )


def test_producer_chain_no_reference_zero_run_files_and_missing_comp_fail(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-file no_reference and missing artifacts_comparison fail closed."""
    from spyres.testing.compare import history_types
    from spyres.testing.compare.history import types as fhc_types

    repo, spec, manifest, _, outcome, ok_hist, full_pass = (
        _producer_manifest_and_hist(tmp_path, monkeypatch)
    )
    ref_root = tmp_path / "empty_ref"
    ref_root.mkdir()
    run_case = tmp_path / "run_case"

    art_comp = declared_artifacts.compare_case_artifacts(
        "star", spec.case, [ref_root], run_case
    )
    assert art_comp.status == "no_reference"
    assert art_comp.total_run_files == 0
    assert not art_comp.ok

    rec_noref = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=cast(history_types.HistoryComparison, ok_hist),
        precomputed_full_comparison=cast(
            fhc_types.FullHistoryComparison, full_pass
        ),
        artifacts_comparison=art_comp,
        enforce_artifacts=True,
    )
    assert rec_noref.verdict == "fail (artifact)"
    assert rec_noref.is_undeclared_failure
    assert "no reference artifacts (0 run files)" in rec_noref.error_message

    payload = report_json.build_report_payload(manifest, [rec_noref], {})
    payload["run"] = {"compare_artifacts": True}
    rep_path = tmp_path / "report_noref.json"
    rep_path.write_text(json.dumps(payload), encoding="utf-8")
    gate_res = known_gaps_gate.verify_known_gaps_gate(
        repo,
        harness_report_paths=[rep_path],
        require_bit_identical_evidence=True,
    )
    assert not gate_res.ok
    assert gate_res.undeclared_non_identical_cases

    # Missing artifacts_comparison when enforce_artifacts=True fails closed.
    rec_missing = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=cast(history_types.HistoryComparison, ok_hist),
        precomputed_full_comparison=cast(
            fhc_types.FullHistoryComparison, full_pass
        ),
        artifacts_comparison=None,
        enforce_artifacts=True,
    )
    assert rec_missing.verdict == "fail (artifact)"
    assert "missing artifacts_comparison" in rec_missing.error_message


def test_slim_comparison_drops_identical_entries_and_preserves_aggregates(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Baseline slimming drops identical entries losslessly and idempotently."""
    from spyres.testing.compare import history_types
    from spyres.testing.compare.history import types as fhc_types

    _, spec, _, _, outcome, ok_hist, full_pass = _producer_manifest_and_hist(
        tmp_path, monkeypatch, case="demo"
    )
    ident = declared_artifacts.FileArtifactComparison(
        relpath="final.mod",
        kind="mod",
        status="identical",
        diff_category="identical",
        byte_identical=True,
        ref_bytes=100,
        run_bytes=100,
    )
    skipped = declared_artifacts.FileArtifactComparison(
        relpath="LOGS/profile1.data",
        kind="profile",
        status="identical",
        diff_category="identical_with_skips",
        byte_identical=False,
        ref_bytes=200,
        run_bytes=200,
        skipped=("provenance:date",),
    )
    diff = declared_artifacts.FileArtifactComparison(
        relpath="photos/x010",
        kind="photo",
        status="differs",
        diff_category="data_differs",
        byte_identical=False,
        ref_bytes=300,
        run_bytes=300,
        first_diff_byte=16,
    )
    unref = declared_artifacts.FileArtifactComparison(
        relpath="astero_best.txt",
        kind="astero_output",
        status="extra_run_file",
        diff_category="extra_run_file",
        byte_identical=False,
        run_bytes=42,
    )
    full = declared_artifacts.CaseArtifactsComparison(
        suite="star",
        case="demo",
        status="differs",
        byte_identical=False,
        total_ref_files=3,
        total_run_files=4,
        identical_files=2,
        differing_files=1,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "photo", "profile"),
        files=(ident, skipped, diff),
        unreferenced_run_files=(unref,),
        counts_by_kind={
            "mod": {
                "ref_files": 1,
                "identical": 1,
                "differs": 0,
                "missing_run_file": 0,
                "extra_run_file": 0,
                "unreferenced_run_file": 0,
            },
            "profile": {
                "ref_files": 1,
                "identical": 1,
                "differs": 0,
                "missing_run_file": 0,
                "extra_run_file": 0,
                "unreferenced_run_file": 0,
            },
            "photo": {
                "ref_files": 1,
                "identical": 0,
                "differs": 1,
                "missing_run_file": 0,
                "extra_run_file": 0,
                "unreferenced_run_file": 0,
            },
            "astero_output": {
                "ref_files": 0,
                "identical": 0,
                "differs": 0,
                "missing_run_file": 0,
                "extra_run_file": 0,
                "unreferenced_run_file": 1,
            },
        },
        error="photos/x010: data_differs",
    )

    slim = declared_artifacts.slim_comparison(full)
    assert slim.slimmed is True
    assert slim.files == (diff,)
    assert slim.unreferenced_run_files == (unref,)
    assert slim.skipped_file_count == 1
    assert slim.applied_skips == ("provenance:date",)
    assert slim.identical_with_skips_count == 1
    assert slim.effective_applied_skips == ("provenance:date",)

    roundtrip = declared_artifacts.comparison_from_dict(slim.to_dict())
    assert roundtrip == slim
    assert declared_artifacts.slim_comparison(roundtrip) == slim

    agg_full = declared_artifacts.aggregate_artifact_counts([full])
    agg_slim = declared_artifacts.aggregate_artifact_counts([roundtrip])
    assert agg_slim == agg_full

    rec_full = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=cast(history_types.HistoryComparison, ok_hist),
        precomputed_full_comparison=cast(
            fhc_types.FullHistoryComparison, full_pass
        ),
        artifacts_comparison=full,
        enforce_artifacts=True,
    )
    rec_slim = _case_verdict.evaluate_case_record(
        spec,
        {},
        outcome,
        precomputed_comparison=cast(history_types.HistoryComparison, ok_hist),
        precomputed_full_comparison=cast(
            fhc_types.FullHistoryComparison, full_pass
        ),
        artifacts_comparison=roundtrip,
        enforce_artifacts=True,
    )
    assert report_sections._render_declared_artifacts_section(
        [rec_slim]
    ) == report_sections._render_declared_artifacts_section([rec_full])


def _fixed_profile_table(
    rows: list[tuple[int, str, str, str, str]],
    *,
    date_val: str = '"20261115"',
) -> bytes:
    """Build a fixed-width MESA-layout text table for mask tests."""
    h1 = f"{1:>40d} {2:>40d} {3:>40d} "
    h2 = f"{'model_number':>40} {'num_zones':>40} {'date':>40} "
    h3 = f"{300:>40d} {len(rows):>40d} {date_val:>40} "
    b1 = "".join(f"{i:>40d} " for i in range(1, 6))
    names = ("zone", "mass", "dudt_RTI", "flux_limit_lambda", "flux_limit_R")
    b2 = "".join(f"{n:>40} " for n in names)
    lines = [h1, h2, h3, "", b1, b2]
    for z, mass, dudt, lam, rad in rows:
        lines.append(f"{z:>40d} {mass:>40} {dudt:>40} {lam:>40} {rad:>40} ")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _write_text_mask_toml(
    tmp_path: pathlib.Path,
    *,
    evidence: str = "ev.json",
    create_evidence: bool = True,
) -> pathlib.Path:
    if create_evidence:
        (tmp_path / evidence).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / evidence).write_text('{"ok": true}\n', encoding="utf-8")
    toml = tmp_path / "artifact_masks.toml"
    toml.write_text(
        f"""
[[masks]]
id = "ccsn_dudt_z1"
case = "star/ccsn_IIp"
file = "LOGS_part1/profile*.data"
layout = "mesa_text_table"
column = "dudt_RTI"
zones = [1, 1]
reason = "unset dudt_RTI at zone 1"
issue = "#1770"
evidence = "{evidence}"

[[masks]]
id = "ppisn_flux"
case = "star/ppisn"
file = "LOGS/prehydro_prof001.data"
layout = "mesa_text_table"
column = ["flux_limit_R", "flux_limit_lambda"]
zones = [2, "nz"]
reason = "unset flux limiter in zones 2..nz"
issue = "#1771"
evidence = "{evidence}"
""",
        encoding="utf-8",
    )
    return toml


def test_mesa_text_table_mask_matches_and_composes_with_date_provenance(
    tmp_path: pathlib.Path,
) -> None:
    """Masked MESA text cells compose with ``date`` skips and case scoping."""
    toml = _write_text_mask_toml(tmp_path)
    masks = artifact_masks.load_artifact_masks(toml, repo_root=tmp_path)
    ref_rows = [
        (
            1,
            "1.0000000000000000E+000",
            "0.0000000000000000E+000",
            "1.0000000000000000E+000",
            "0.0000000000000000E+000",
        ),
        (
            2,
            "9.0000000000000000E-001",
            "1.2500000000000000E+002",
            "6.9000000000000000E-310",
            "7.4000000000000000E-315",
        ),
        (
            3,
            "8.0000000000000000E-001",
            "-3.5000000000000000E+001",
            "0.0000000000000000E+000",
            "0.0000000000000000E+000",
        ),
    ]
    run_rows = [
        (
            1,
            "1.0000000000000000E+000",
            "-2.4983353906949635E-127",
            "1.0000000000000000E+000",
            "0.0000000000000000E+000",
        ),
        ref_rows[1],
        ref_rows[2],
    ]
    ref_bytes = _fixed_profile_table(ref_rows, date_val='"20261115"')
    run_bytes = _fixed_profile_table(run_rows, date_val='"20261213"')

    ref_root = tmp_path / "ref"
    ref_case = ref_root / "runs" / "star" / "ccsn_IIp"
    run_case = tmp_path / "run_ccsn"
    for base, payload in ((ref_case, ref_bytes), (run_case, run_bytes)):
        target = base / "LOGS_part1" / "profile1.data"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)

    comp = declared_artifacts.compare_case_artifacts(
        "star", "ccsn_IIp", [ref_root], run_case, masks=masks
    )
    (fcomp,) = comp.files
    assert comp.ok
    assert fcomp.status == "identical"
    assert fcomp.diff_category == "identical_with_skips"
    assert set(fcomp.skipped) == {"mask:ccsn_dudt_z1", "provenance:date"}
    assert "mask:ccsn_dudt_z1 (1 cells)" in fcomp.detail

    strict = declared_artifacts.compare_case_artifacts(
        "star",
        "ccsn_IIp",
        [ref_root],
        run_case,
        ignored_header_keys=(),
        masks=masks,
    )
    (scomp,) = strict.files
    assert not strict.ok
    assert scomp.diff_category == "metadata_header_only"

    # Mask scoped to star/ccsn_IIp does not apply to another case.
    other_ref = tmp_path / "ref_other"
    other_ref_p = (
        other_ref
        / "runs"
        / "star"
        / "other_case"
        / "LOGS_part1"
        / "profile1.data"
    )
    other_ref_p.parent.mkdir(parents=True, exist_ok=True)
    other_ref_p.write_bytes(ref_bytes)
    wrong_case = declared_artifacts.compare_case_artifacts(
        "star", "other_case", [other_ref], run_case, masks=masks
    )
    assert not wrong_case.ok
    assert wrong_case.files[0].status == "differs"

    # Range [2, "nz"] covers zones 2..3 while keeping zone 1 unmasked.
    ppisn_run_rows = [
        ref_rows[0],
        (
            2,
            "9.0000000000000000E-001",
            "1.2500000000000000E+002",
            "-2.4983353906949635E-127",
            "1.7805232856479893E+103",
        ),
        (
            3,
            "8.0000000000000000E-001",
            "-3.5000000000000000E+001",
            "1.7805232856479893E+103",
            "-2.4983353906949635E-127",
        ),
    ]
    hidden = artifact_masks.equal_under_masks(
        "LOGS/prehydro_prof001.data",
        ref_bytes,
        _fixed_profile_table(ppisn_run_rows, date_val='"20261115"'),
        masks,
        case="star/ppisn",
    )
    assert hidden == {"ppisn_flux": 4}


def test_mesa_text_table_unmasked_zone_or_neighbor_column_diff_fails(
    tmp_path: pathlib.Path,
) -> None:
    """Unmasked zones and neighboring cells on masked rows fail comparison."""
    toml = _write_text_mask_toml(tmp_path)
    masks = artifact_masks.load_artifact_masks(toml, repo_root=tmp_path)
    ref_rows = [
        (
            1,
            "1.0000000000000000E+000",
            "0.0000000000000000E+000",
            "1.0000000000000000E+000",
            "0.0000000000000000E+000",
        ),
        (
            2,
            "9.0000000000000000E-001",
            "1.2500000000000000E+002",
            "0.0000000000000000E+000",
            "0.0000000000000000E+000",
        ),
    ]
    ref_bytes = _fixed_profile_table(ref_rows, date_val='"20261115"')

    # 1. Diff in unmasked zone 2 on the masked column fails.
    unmasked_zone_run = _fixed_profile_table(
        [
            (
                1,
                "1.0000000000000000E+000",
                "-2.4983353906949635E-127",
                "1.0000000000000000E+000",
                "0.0000000000000000E+000",
            ),
            (
                2,
                "9.0000000000000000E-001",
                "9.9900000000000000E+002",
                "0.0000000000000000E+000",
                "0.0000000000000000E+000",
            ),
        ],
        date_val='"20261213"',
    )
    # 2. Neighbor column diff on the masked zone 1 row fails.
    neighbor_diff_run = _fixed_profile_table(
        [
            (
                1,
                "1.0000000000000001E+000",
                "-2.4983353906949635E-127",
                "1.0000000000000000E+000",
                "0.0000000000000000E+000",
            ),
            ref_rows[1],
        ],
        date_val='"20261213"',
    )
    for idx, bad_bytes in enumerate((unmasked_zone_run, neighbor_diff_run)):
        sub = tmp_path / f"case_{idx}"
        ref_root = sub / "ref"
        ref_case = ref_root / "runs" / "star" / "ccsn_IIp"
        run_case = sub / "run"
        for base, payload in ((ref_case, ref_bytes), (run_case, bad_bytes)):
            p = base / "LOGS_part1" / "profile1.data"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(payload)
        comp = declared_artifacts.compare_case_artifacts(
            "star", "ccsn_IIp", [ref_root], run_case, masks=masks
        )
        assert not comp.ok
        (fcomp,) = comp.files
        assert fcomp.status == "differs"
        assert fcomp.diff_category == "data_differs"
        assert not fcomp.skipped


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        (
            'column = "dudt_RTI"\nzones = [1, 1]\n',
            "missing key 'evidence'",
        ),
        (
            'column = "dudt_RTI"\nzones = [1, 1]\nevidence = ""\n',
            "non-empty",
        ),
        (
            'column = "dudt_RTI"\nzones = [1, 1]\nevidence = "missing.json"\n',
            "evidence",
        ),
        (
            'column = "dudt_RTI"\nzones = [1, 1]\nevidence = "../ev.json"\n',
            "relative",
        ),
        (
            'column = "dudt_RTI"\nzones = []\nevidence = "ev.json"\n',
            "non-empty list",
        ),
        (
            'column = "dudt_RTI"\nzones = [0, 1]\nevidence = "ev.json"\n',
            "integer >= 1",
        ),
        (
            'column = "dudt_RTI"\nzones = [3, 2]\nevidence = "ev.json"\n',
            "upper bound",
        ),
        (
            'column = "dudt_RTI"\nzones = ["nz"]\nevidence = "ev.json"\n',
            "integers >= 1",
        ),
        (
            'column = "bad col"\nzones = [1]\nevidence = "ev.json"\n',
            "non-empty tokens",
        ),
    ],
)
def test_mesa_text_table_rejects_missing_evidence_or_invalid_fields(
    tmp_path: pathlib.Path, extra: str, match: str
) -> None:
    """Text-table masks require valid columns, zones, and existing evidence."""
    (tmp_path / "ev.json").write_text("{}\n", encoding="utf-8")
    path = tmp_path / "artifact_masks.toml"
    path.write_text(
        '[[masks]]\nid = "t"\nfile = "LOGS/profile1.data"\n'
        'layout = "mesa_text_table"\nreason = "r"\nissue = "#1770"\n' + extra,
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=match):
        artifact_masks.load_artifact_masks(path, repo_root=tmp_path)


def test_repo_artifact_masks_loads_with_text_table_entries() -> None:
    """Repository ``artifact_masks.toml`` loads text-table masks cleanly."""
    repo = case_manifest.repo_root()
    masks = _repo_masks()
    by_id = {m.mask_id: m for m in masks}
    for mid in (
        "ccsn_iip_dudt_rti_zone1",
        "ppisn_prehydro_flux_limit_r",
        "ppisn_prehydro_flux_limit_lambda",
    ):
        assert mid in by_id
        m = by_id[mid]
        assert m.layout == "mesa_text_table"
        assert (repo / m.evidence).is_file()
