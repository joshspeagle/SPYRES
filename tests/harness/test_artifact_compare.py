# SPDX-License-Identifier: GPL-3.0-or-later
"""Artifact comparison for zero-step cases (`#606`).

The reference is a real `MESA` `26.4.1` file committed under
`benchmarks/history_harness/reference_artifacts/`; the "runs" below are that
file with one edit each, so every expected outcome follows from the edit.
"""

from __future__ import annotations

import dataclasses
import pathlib
import subprocess
import sys

import pytest

from spyres.testing.compare import artifact_compare
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    case_manifest,
    harness_runner,
    report_inventory,
    report_json,
)
from spyres.testing.harness.cli import harness as cli_harness

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
KEY = ("star", "rsp_check_2nd_crossing")


@pytest.fixture(scope="module")
def spec() -> artifact_compare.ArtifactSpec:
    """Return the manifest's artifact declaration for the case."""
    entry = case_manifest.load_case_manifest().by_key()[KEY]
    assert entry.artifact is not None
    return entry.artifact


@pytest.fixture(scope="module")
def ref_text(spec: artifact_compare.ArtifactSpec) -> str:
    """Return the committed `MESA` file."""
    return (REPO_ROOT / spec.reference).read_text(encoding="utf-8")


def test_identical_artifact_is_within_tolerance_in_every_field(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """The reference compared with itself agrees in all fields."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    assert cmp.ok and cmp.n_out == 0
    # header values, model rows x 6, 2 edges, 11 table rows x 3
    scan = artifact_compare.parse_instability_strip(ref_text)
    assert cmp.n_fields == (
        len(scan.header) + 6 * len(scan.models) + 2 + 3 * len(scan.table)
    )
    assert scan.edges["Teff_red_edge"] == pytest.approx(5046.6949595302)
    assert scan.table[-1][0] == 951


def test_tolerance_is_one_unit_in_the_last_printed_digit(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """Tolerance is one unit of the last digit; 5 units fail, half passes."""
    run = ref_text.replace("-6.3966920632D-02", "-6.3966920637D-02", 1)
    assert run != ref_text
    strict = artifact_compare.compare_artifact(spec, ref_text, run)
    assert strict.first_failure is not None
    assert strict.first_failure.excess == pytest.approx(5.0, rel=1e-6)
    tols = dict(spec.tolerances, model_growth={"sig_digits": 10.0})
    loose = dataclasses.replace(spec, tolerances=tols)
    assert artifact_compare.compare_artifact(loose, ref_text, run).ok


def test_one_growth_rate_out_of_tolerance_names_that_field_first(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A change in the ninth digit of one growth rate is the first failure."""
    run = ref_text.replace("-6.3966920632D-02", "-6.3966921632D-02", 1)
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    assert cmp.status == "differs" and cmp.n_out == 1
    assert cmp.first_failure is not None
    assert cmp.first_failure.label == "model_growth[0]"
    assert cmp.largest is not None and cmp.largest.label == "model_growth[0]"
    assert "model_growth[0]" in cmp.message


def test_edge_beyond_print_precision_fails_with_edge_label(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A red edge off by 1e-9 K (tolerance 1e-10 K) is reported."""
    run = ref_text.replace("5046.6949595302", "5046.6949595312", 1)
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    assert cmp.first_failure is not None
    assert cmp.first_failure.label == "edge[Teff_red_edge]"


def test_missing_artifact_is_reported_as_missing(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A run that wrote no file does not agree."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, None)
    assert cmp.status == "missing" and not cmp.ok


def test_truncated_artifact_counts_missing_rows_as_out_of_tolerance(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A file cut off after the model rows lacks the edges and the table."""
    run = ref_text.split("\n       Teff_red_edge")[0] + "\n"
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    assert cmp.status == "differs"
    assert cmp.first_failure is not None
    assert cmp.first_failure.label == "edge[Teff_red_edge]"
    assert "table rows 0 vs 11" in cmp.message


def test_unparsable_artifact_is_reported(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A line the format does not allow is an explicit failure."""
    cmp = artifact_compare.compare_artifact(
        spec, ref_text, ref_text + "x y z w\n"
    )
    assert cmp.status == "unparsable"


def test_stdout_blocks_compare_at_five_significant_digits(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """Per-model terminal lines agree at their print precision only."""
    stdout = (REPO_ROOT / spec.stdout_reference).read_text(encoding="utf-8")
    assert len(artifact_compare.parse_stdout_models(stdout)) == 16
    ok = artifact_compare.compare_artifact(
        spec, ref_text, ref_text, reference_stdout=stdout, run_stdout=stdout
    )
    assert ok.ok and ok.stdout_checked
    bad = artifact_compare.compare_artifact(
        spec,
        ref_text,
        ref_text,
        reference_stdout=stdout,
        run_stdout=stdout.replace("0.24733E+02", "0.24735E+02", 1),
    )
    assert bad.first_failure is not None
    assert bad.first_failure.label == "stdout_period[0]"


def test_manifest_rejects_incomplete_tolerance_table() -> None:
    """A tolerance group the parser needs but the table omits is an error."""
    raw = {
        "file": "a.data",
        "reference": "r.data",
        "parser": "rsp_instability_strip",
        "tolerances": {"header": {"abs": 0.0}},
    }
    with pytest.raises(ValueError, match="absent"):
        artifact_compare.parse_spec(raw, "star/x")


def test_comparison_round_trips_through_json_dict(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """Stored rows rebuild the same comparison (shard merge re-evaluates)."""
    run = ref_text.replace("5046.6949595302", "5046.6949595312", 1)
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    back = artifact_compare.comparison_from_dict(
        artifact_compare.comparison_to_dict(cmp)
    )
    assert back == cmp


def _outcome(
    *, status: str = "ok", term: str = "other_rsp_build_model", steps: int = 0
) -> _verdict_types.TraceRunOutcome:
    return _verdict_types.TraceRunOutcome(
        suite="star",
        case="rsp_check_2nd_crossing",
        status=status,
        termination_code=term,
        steps=steps,
        retries=0,
        wall_time_sec=1.0,
        peak_rss_gb=0.1,
        history_path=None,
        numerics_mode="strict",
    )


def _judged_entry() -> case_manifest.CaseManifestEntry:
    entry = case_manifest.load_case_manifest().by_key()[KEY]
    assert entry.artifact is not None
    return dataclasses.replace(
        entry,
        reference_status="mesa_26_4_1_artifact",
        reference_path=entry.artifact.reference,
    )


def test_verdict_is_no_reference_yet_while_status_is_unchanged(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """Declaring the table does not judge a `no_reference_yet` entry."""
    entry = dataclasses.replace(
        case_manifest.load_case_manifest().by_key()[KEY],
        reference_status="no_reference_yet",
        reference_path="",
    )
    cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    rec = _case_verdict.evaluate_case_record(
        entry, {}, _outcome(), artifact_comparison=cmp
    )
    assert rec.verdict == "no reference yet"
    assert rec.artifact_comparison == cmp


def test_live_manifest_uses_mesa_26_4_1_artifact_with_declared_gap(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """Live manifest judges `rsp_check_2nd_crossing` cleanly and tracks gaps."""
    manifest = case_manifest.load_case_manifest()
    gaps = case_manifest.load_known_gaps()
    entry = manifest.by_key()[KEY]
    assert entry.reference_status == "mesa_26_4_1_artifact"
    assert entry.artifact is not None
    assert entry.reference_path == entry.artifact.reference
    assert KEY not in gaps

    synth_gaps = {
        KEY: case_manifest.KnownGapSpec(
            suite="star",
            case="rsp_check_2nd_crossing",
            issue="#162",
            reason="synthetic #162 gap for artifact verdict coverage",
        )
    }

    miss_cmp = artifact_compare.compare_artifact(spec, ref_text, None)
    miss_rec = _case_verdict.evaluate_case_record(
        entry, synth_gaps, _outcome(), artifact_comparison=miss_cmp
    )
    assert miss_rec.verdict == "declared gap (#162)"
    assert not miss_rec.is_undeclared_failure
    assert not miss_rec.is_stale_known_gap

    pass_cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    pass_rec = _case_verdict.evaluate_case_record(
        entry, synth_gaps, _outcome(), artifact_comparison=pass_cmp
    )
    assert pass_rec.verdict == "pass (history only)"
    assert pass_rec.is_stale_known_gap

    _, _, records = report_inventory.build_manifest_inventory_records()
    summary = report_json.summarize_records(manifest, records, gaps)
    assert not summary["undeclared_failures"]
    assert not summary["stale_known_gaps"]
    row_rec = next(r for r in records if (r.suite, r.case) == KEY)
    assert row_rec.verdict == "pass"
    assert row_rec.bit_identical is True


def test_verdict_passes_when_artifact_steps_and_termination_agree(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """Agreement in every field, 0 steps and the hook exit give `pass`."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(), {}, _outcome(), artifact_comparison=cmp
    )
    assert rec.verdict == "pass (history only)"
    assert not rec.is_undeclared_failure


def test_verdict_fails_with_first_field_when_one_field_is_out(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """One field out of tolerance is an undeclared failure naming it."""
    run = ref_text.replace("5046.6949595302", "5046.6949595312", 1)
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(), {}, _outcome(), artifact_comparison=cmp
    )
    assert rec.verdict == "fail (undeclared)" and rec.is_undeclared_failure
    assert "edge[Teff_red_edge]" in rec.error_message


def test_verdict_fails_when_artifact_is_missing(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """No file written means no pass."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, None)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(), {}, _outcome(), artifact_comparison=cmp
    )
    assert rec.verdict == "fail (undeclared)"
    assert "not written" in rec.error_message


def test_verdict_fails_on_wrong_termination_even_with_matching_file(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """The run must end as the manifest requires."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(),
        {},
        _outcome(term="max_model_number"),
        artifact_comparison=cmp,
    )
    assert rec.verdict == "fail (undeclared)"
    assert not rec.termination_matches


def test_verdict_fails_when_the_run_takes_steps_and_says_so(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """Both sides take 0 steps; a run with steps is reported explicitly."""
    cmp = artifact_compare.compare_artifact(spec, ref_text, ref_text)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(), {}, _outcome(steps=3), artifact_comparison=cmp
    )
    assert rec.verdict == "fail (undeclared)"
    assert "run took 3 steps, MESA 0" in rec.error_message


def test_artifact_comparison_survives_the_stored_row_round_trip(
    ref_text: str, spec: artifact_compare.ArtifactSpec
) -> None:
    """`record_to_dict` keeps the comparison that shard merge re-judges."""
    run = ref_text.replace("5046.6949595302", "5046.6949595312", 1)
    cmp = artifact_compare.compare_artifact(spec, ref_text, run)
    rec = _case_verdict.evaluate_case_record(
        _judged_entry(), {}, _outcome(), artifact_comparison=cmp
    )
    row = report_json.record_to_dict(rec)
    assert row["artifact_comparison"]["first_failure"]["label"] == (
        "edge[Teff_red_edge]"
    )


def test_committed_reference_matches_its_provenance_checksums() -> None:
    """The committed copy of MESA's file is the one the bundle lists."""
    import hashlib
    import tomllib

    ref_dir = (
        REPO_ROOT
        / "benchmarks/history_harness/reference_artifacts/star"
        / "rsp_check_2nd_crossing"
    )
    with (ref_dir / "PROVENANCE.toml").open("rb") as fh:
        prov = tomllib.load(fh)
    for name in ("7B_2nd_crossing.data", "models_stdout.txt"):
        digest = hashlib.sha256((ref_dir / name).read_bytes()).hexdigest()
        assert digest == prov["files"][name]
    assert prov["source"]["mesa_release"] == "26.4.1"


def test_declared_stdout_reference_without_run_stdout_is_missing(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A declared stdout reference the run did not capture is not skipped.

    Comparing only the data file would let the case pass on half of its
    declared reference (``#925``).
    """
    stdout = (REPO_ROOT / spec.stdout_reference).read_text(encoding="utf-8")
    cmp = artifact_compare.compare_artifact(
        spec, ref_text, ref_text, reference_stdout=stdout, run_stdout=None
    )
    assert cmp.status == "missing"
    assert not cmp.ok
    assert "terminal output was not captured" in cmp.message


def test_harness_artifact_comparison_uses_the_runs_captured_stdout(
    spec: artifact_compare.ArtifactSpec, ref_text: str, tmp_path: pathlib.Path
) -> None:
    """The harness passes the worker's stdout to the artifact comparison.

    Without captured output the case is ``missing``; with the reference's
    own lines it is compared in full, stdout groups included (``#925``).
    """
    entry = case_manifest.load_case_manifest().by_key()[KEY]
    (tmp_path / spec.file).write_text(ref_text, encoding="utf-8")
    stdout = (REPO_ROOT / spec.stdout_reference).read_text(encoding="utf-8")

    def outcome(text: str | None) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case=KEY[1],
            status="ok",
            termination_code="",
            steps=0,
            retries=0,
            wall_time_sec=0.0,
            peak_rss_gb=0.0,
            history_path=None,
            stdout_text=text,
            numerics_mode="strict",
        )

    none = cli_harness._compare_run_artifact(
        entry, outcome(None), [tmp_path], None
    )
    assert none is not None and none.status == "missing"
    full = cli_harness._compare_run_artifact(
        entry, outcome("noise before\n" + stdout), [tmp_path], None
    )
    assert full is not None and full.ok and full.stdout_checked
    empty = cli_harness._compare_run_artifact(
        entry, outcome(""), [tmp_path], None
    )
    assert empty is not None and not empty.ok and empty.stdout_checked


def test_failed_lina_block_is_skipped_and_counts_as_a_difference(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """A failed linear analysis in the run is a difference, not unparsable."""
    stdout = (REPO_ROOT / spec.stdout_reference).read_text(encoding="utf-8")
    lines = stdout.splitlines(keepends=True)
    failed = lines[0] + " failed in star_do1_rsp_build\n" + "".join(lines[3:])
    assert len(artifact_compare.parse_stdout_models(failed)) == 15
    cmp = artifact_compare.compare_artifact(
        spec, ref_text, ref_text, reference_stdout=stdout, run_stdout=failed
    )
    assert cmp.status == "differs"
    assert "stdout models 15 vs 16" in cmp.message


def test_worker_stdout_is_captured_on_the_outcome(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The worker's standard output reaches ``TraceRunOutcome.stdout_text``.

    The worker command is replaced by one that only prints, so the run
    itself errors (no result file); the captured text must still come back
    on the outcome (``#925``).
    """
    real_popen = subprocess.Popen

    def fake_popen(cmd: list[str], **kwargs: object) -> object:
        script = "print(' call star_do1_rsp_build model Teff L 1 2 3')"
        return real_popen(  # type: ignore[call-overload]
            [sys.executable, "-c", script], **kwargs
        )

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    case_dir = tmp_path / "case"
    case_dir.mkdir()
    out = harness_runner.run_traced_case(
        "star",
        case_dir,
        tmp_path / "LOGS",
        timeout_sec=60.0,
        extras_factory="",
    )
    assert out.status == "error"
    assert out.stdout_text is not None
    assert "call star_do1_rsp_build model Teff L 1 2 3" in out.stdout_text


def test_artifact_byte_equality_separates_pass_from_tolerance_pass(
    spec: artifact_compare.ArtifactSpec, ref_text: str
) -> None:
    """Print-precision artifacts within tol are tolerance pass, not pass."""
    stdout = (REPO_ROOT / spec.stdout_reference).read_text(encoding="utf-8")
    exact = artifact_compare.compare_artifact(
        spec,
        ref_text,
        ref_text,
        reference_stdout=stdout,
        run_stdout=stdout,
        reference_bytes=ref_text.encode("utf-8"),
        run_bytes=ref_text.encode("utf-8"),
    )
    assert exact.ok and exact.byte_identical
    assert (
        artifact_compare.comparison_from_dict(
            artifact_compare.comparison_to_dict(exact)
        ).byte_identical
        is True
    )

    # Trailing space preserves parsed numeric identity but breaks byte-equality.
    padded_text = ref_text + " \n"
    non_byte = artifact_compare.compare_artifact(
        spec,
        ref_text,
        padded_text,
        reference_stdout=stdout,
        run_stdout=stdout,
        reference_bytes=ref_text.encode("utf-8"),
        run_bytes=padded_text.encode("utf-8"),
    )
    assert non_byte.ok and not non_byte.byte_identical

    # Trailing whitespace in extracted stdout blocks breaks byte-equality too.
    ws_stdout = stdout.replace("\n", " \n", 1)
    non_stdout_byte = artifact_compare.compare_artifact(
        spec,
        ref_text,
        ref_text,
        reference_stdout=stdout,
        run_stdout=ws_stdout,
        reference_bytes=ref_text.encode("utf-8"),
        run_bytes=ref_text.encode("utf-8"),
    )
    assert non_stdout_byte.ok and not non_stdout_byte.byte_identical

    entry = next(
        e
        for e in case_manifest.load_case_manifest().cases
        if e.case == "rsp_check_2nd_crossing"
    )
    assert KEY not in case_manifest.load_known_gaps()
    synth_gaps = {
        KEY: case_manifest.KnownGapSpec(
            suite="star",
            case="rsp_check_2nd_crossing",
            issue="#162",
            reason="synthetic #162 gap for tolerance pass coverage",
        )
    }
    outcome = _verdict_types.TraceRunOutcome(
        suite="star",
        case="rsp_check_2nd_crossing",
        status="ok",
        termination_code="other_rsp_build_model",
        steps=0,
        retries=0,
        wall_time_sec=0.1,
        peak_rss_gb=0.1,
        history_path=None,
        numerics_mode="strict",
    )
    tol_rec = _case_verdict.evaluate_case_record(
        entry, synth_gaps, outcome, artifact_comparison=non_byte
    )
    assert tol_rec.verdict == "tolerance pass (#162)"
    assert tol_rec.bit_identical is False
    assert tol_rec.is_tolerance_pass is True
    assert tol_rec.is_stale_known_gap is False
    assert tol_rec.is_undeclared_failure is False

    fail_rec = _case_verdict.evaluate_case_record(
        entry, {}, outcome, artifact_comparison=non_byte
    )
    assert fail_rec.verdict == "fail (not bit-identical)"
    assert fail_rec.is_undeclared_failure is True
    assert fail_rec.bit_identical is False

    pass_rec = _case_verdict.evaluate_case_record(
        entry, synth_gaps, outcome, artifact_comparison=exact
    )
    assert pass_rec.verdict == "pass (history only)"
    assert pass_rec.bit_identical is True
    assert pass_rec.is_stale_known_gap is True
