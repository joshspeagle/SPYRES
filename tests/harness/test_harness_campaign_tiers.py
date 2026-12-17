# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the short-budget campaign tier and sharded harness campaigns."""

from __future__ import annotations

import copy
import dataclasses
import json
import pathlib
import re
from typing import Any

import pytest

from spyres.testing.compare import history_types
from spyres.testing.compare.history import types as fhc_types
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    baseline_regression,
    case_budgets,
    case_manifest,
    harness_budgets,
    harness_shards,
    photo_restart,
    report_inventory,
    report_json,
)
from spyres.testing.harness.cli import (
    common as cli_common,
)
from spyres.testing.harness.cli import (
    harness as cli_harness,
)

Record = _verdict_types.CaseHarnessRecord


def _comparison(
    first_step: int | None, first_x: float | None = None
) -> history_types.HistoryComparison:
    return history_types.HistoryComparison(
        independent_var="star_age",
        ref_rows=300,
        run_rows=75,
        overlap_min=1.0,
        overlap_max=2.0,
        final_diffs={},
        within_final_tolerances=False,
        failed_final_columns=(),
        track_deviations=(),
        within_track_tolerances=False,
        failed_track_columns=(),
        first_diverging_step=first_step,
        first_diverging_x=first_x,
        ref_span=10.0,
    )


@pytest.fixture(scope="module")
def baseline_records() -> list[Record]:
    """Records rebuilt from the committed baseline run."""
    _, _, records = report_inventory.build_manifest_inventory_records()
    return records


def _timeout_base(
    baseline_records: list[Record],
) -> tuple[Record, list[Record]]:
    """Return a synthetic baseline row cut off by its budget, and the list.

    The row replaces the first executed baseline record, so the test does
    not depend on which committed rows currently end on the budget.
    """
    idx = next(i for i, r in enumerate(baseline_records) if r.executed)
    base = dataclasses.replace(
        baseline_records[idx],
        run_status="timeout",
        observed_termination="",
        termination_matches=False,
        steps=75,
        comparison=_comparison(2616, 1.5),
    )
    records = list(baseline_records)
    records[idx] = base
    return base, records


def test_short_budget_run_that_reproduces_a_prefix_is_not_a_regression(
    baseline_records: list[Record],
) -> None:
    """A shorter run of an unchanged trajectory passes the gate."""
    base, records = _timeout_base(baseline_records)
    short = frozenset({(base.suite, base.case)})
    find = baseline_regression.find_baseline_regressions

    prefix = dataclasses.replace(base, steps=20, comparison=_comparison(None))
    assert find([prefix], records, short_budget=short) == []
    same_divergence = dataclasses.replace(base, steps=80)
    assert find([same_divergence], records, short_budget=short) == []
    # Reaching upstream's termination early is an improvement.
    finished = dataclasses.replace(
        base, run_status="ok", termination_matches=True, steps=10
    )
    assert find([finished], records, short_budget=short) == []
    # Running out of memory says nothing about the trajectory.
    oom = dataclasses.replace(base, run_status="oom_killed", steps=0)
    assert find([oom], records, short_budget=short) == []


def test_short_budget_run_that_takes_no_steps_is_a_regression(
    baseline_records: list[Record],
) -> None:
    """A short-budget run with zero steps against a row with steps fails."""
    base, records = _timeout_base(baseline_records)
    short = frozenset({(base.suite, base.case)})
    stalled = dataclasses.replace(base, steps=0, comparison=None)
    (reg,) = baseline_regression.find_baseline_regressions(
        [stalled], records, short_budget=short
    )
    assert reg.kind == "stopped taking steps"
    # Without the short-budget tier a run cut off by its budget is
    # inconclusive, as before.
    assert (
        baseline_regression.find_baseline_regressions([stalled], records) == []
    )


def test_short_budget_run_ending_before_baseline_steps_is_a_regression(
    baseline_records: list[Record],
) -> None:
    """An error before the step count the baseline passed is a regression."""
    base, records = _timeout_base(baseline_records)
    short = frozenset({(base.suite, base.case)})
    find = baseline_regression.find_baseline_regressions

    crashed = dataclasses.replace(base, run_status="error", steps=40)
    (reg,) = find([crashed], records, short_budget=short)
    assert reg.kind == "ended before the baseline's step count"
    assert "75" in reg.detail and "40" in reg.detail
    early_stop = dataclasses.replace(
        base,
        run_status="ok",
        observed_termination="min_timestep_limit",
        steps=40,
    )
    (reg,) = find([early_stop], records, short_budget=short)
    assert reg.kind == "ended before the baseline's step count"
    # Beyond the baseline's step count the baseline says nothing.
    later = dataclasses.replace(base, run_status="error", steps=90)
    assert find([later], records, short_budget=short) == []


def test_short_budget_run_diverging_from_mesa_earlier_is_a_regression(
    baseline_records: list[Record],
) -> None:
    """Leaving a track tolerance at an earlier model is a regression."""
    base, records = _timeout_base(baseline_records)
    short = frozenset({(base.suite, base.case)})
    find = baseline_regression.find_baseline_regressions

    earlier = dataclasses.replace(base, steps=30, comparison=_comparison(2600))
    (reg,) = find([earlier], records, short_budget=short)
    assert reg.kind == "diverges from MESA earlier"

    # A baseline that never left tolerance within its coordinate range.
    clean_base = dataclasses.replace(base, comparison=_comparison(None))
    clean_records = [clean_base if r is base else r for r in records]
    inside = dataclasses.replace(base, comparison=_comparison(2601, 1.9))
    (reg,) = find([inside], clean_records, short_budget=short)
    assert reg.kind == "diverges from MESA earlier"
    beyond = dataclasses.replace(base, comparison=_comparison(2700, 2.5))
    assert find([beyond], clean_records, short_budget=short) == []


def test_short_budget_case_with_terminating_baseline_uses_default_rules(
    baseline_records: list[Record],
) -> None:
    """The prefix rules apply only to rows that ended on the time budget."""
    ok = next(
        r
        for r in baseline_records
        if r.executed and r.termination_matches and r.steps > 0
    )
    short = frozenset({(ok.suite, ok.case)})
    lost = dataclasses.replace(
        ok, termination_matches=False, observed_termination="max_age"
    )
    (reg,) = baseline_regression.find_baseline_regressions(
        [lost], baseline_records, short_budget=short
    )
    assert reg.kind == "lost upstream termination"


def _sample_full_comparison(
    suite: str,
    case: str,
    *,
    bit_identical: bool,
    column: str = "envelope_fraction_left",
) -> fhc_types.FullHistoryComparison:
    """Build a valid ``FullHistoryComparison`` for regression tests."""
    first_diff = (
        None
        if bit_identical
        else fhc_types.FirstDiff(
            part="LOGS/history.data",
            kind="value",
            model_number=1,
            row_index=0,
            run_row_index=0,
            column=column,
            ref_value=1.0,
            run_value=1.0001,
            abs_diff=1.0e-4,
            rel_diff=1.0e-4,
            ulp_diff=1000,
        )
    )
    part = fhc_types.PartComparison(
        part="LOGS/history.data",
        ref_path=None,
        run_path=None,
        reference_kind="full",
        status="bit_identical" if bit_identical else "diverged",
        bit_identical=bit_identical,
        byte_identical=bit_identical,
        ref_rows=10,
        run_rows=10,
        compared_rows=10,
        identical_rows=10 if bit_identical else 0,
        ref_columns=("model_number", column),
        run_columns=("model_number", column),
        columns_only_in_ref=(),
        columns_only_in_run=(),
        shared_cols=2,
        identical_cols=2 if bit_identical else 1,
        first_diff=first_diff,
        max_abs_diff_per_col={column: 0.0 if bit_identical else 1.0e-4},
        max_rel_diff_per_col={column: 0.0 if bit_identical else 1.0e-4},
        max_ulp_diff_per_col={column: 0 if bit_identical else 1000},
        differing_columns=() if bit_identical else (column,),
    )
    return fhc_types.FullHistoryComparison(
        suite=suite,
        case=case,
        status=part.status,
        bit_identical=bit_identical,
        byte_identical=bit_identical,
        judged_part="LOGS/history.data",
        identical_rows=part.identical_rows,
        total_ref_rows=10,
        total_run_rows=10,
        compared_rows=10,
        identical_cols=part.identical_cols,
        total_ref_cols=2,
        total_run_cols=2,
        columns_only_in_ref=(),
        columns_only_in_run=(),
        first_diff=first_diff,
        max_abs_diff_per_col=part.max_abs_diff_per_col,
        max_rel_diff_per_col=part.max_rel_diff_per_col,
        max_ulp_diff_per_col=part.max_ulp_diff_per_col,
        differing_columns=part.differing_columns,
        parts=(part,),
    )


def test_find_baseline_regressions_detects_lost_bit_identity(
    baseline_records: list[Record],
) -> None:
    """Fail bit-identical baselines when a rerun degrades to tolerance pass."""
    find = baseline_regression.find_baseline_regressions
    base_raw = next(
        r
        for r in baseline_records
        if r.executed and r.is_within_tolerances and r.steps > 0
    )

    # Pre-#979 unmeasured baseline rows (bit_identical is None) do not report
    # lost bit-identity when a rerun evaluates as tolerance pass (#NNN).
    unmeasured_base = dataclasses.replace(
        base_raw,
        verdict="unmeasured (pre-strict)",
        full_comparison=None,
        artifact_comparison=None,
    )
    tol_run = dataclasses.replace(
        base_raw,
        verdict="tolerance pass (#966)",
        full_comparison=None,
        artifact_comparison=None,
    )
    assert find([tol_run], [unmeasured_base]) == []

    # When CaseHarnessRecord exposes bit_identical (#979), degrading to
    # tolerance pass (#NNN) must fail as "lost bit-identity" with details.
    fc_pass = _sample_full_comparison(
        base_raw.suite, base_raw.case, bit_identical=True
    )
    fc_diff = _sample_full_comparison(
        base_raw.suite, base_raw.case, bit_identical=False
    )
    bit_base = dataclasses.replace(
        base_raw,
        verdict="pass",
        full_comparison=fc_pass,
        artifact_comparison=None,
    )
    assert bit_base.bit_identical is True

    regressed = dataclasses.replace(
        base_raw,
        verdict="tolerance pass (#966)",
        full_comparison=fc_diff,
        artifact_comparison=None,
    )
    (reg,) = find([regressed], [bit_base])
    assert reg.kind == "lost bit-identity"
    assert "model 1" in reg.detail
    assert "envelope_fraction_left" in reg.detail

    # Verdict-only tolerance pass (#NNN) fallback also detects regression.
    tol_verdict_only = dataclasses.replace(
        base_raw,
        verdict="tolerance pass (#966)",
        full_comparison=None,
        artifact_comparison=None,
    )
    (reg_verdict,) = find([tol_verdict_only], [bit_base])
    assert reg_verdict.kind == "lost bit-identity"

    # Bit-identical baseline matched by bit-identical pass stays clean.
    still_ok = dataclasses.replace(
        base_raw,
        verdict="pass",
        full_comparison=fc_pass,
        artifact_comparison=None,
    )
    assert find([still_ok], [bit_base]) == []


def test_select_canary_keys_fails_when_empty(
    baseline_records: list[Record],
) -> None:
    """T1 canary selection must fail loudly if zero baseline passes qualify."""
    manifest = case_manifest.load_case_manifest()
    projected = case_budgets.load_projected_times(case_budgets.default_path())
    non_passing = [
        dataclasses.replace(r, verdict="declared gap (#162)")
        for r in baseline_records
    ]
    pattern = r"zero baseline 'pass' or 'unmeasured \(pre-strict\)' cases"
    with pytest.raises(ValueError, match=pattern):
        harness_budgets.select_canary_keys(
            list(manifest.cases), non_passing, projected, max_sec=600.0
        )

    with pytest.raises(ValueError, match=pattern):
        harness_budgets.select_canary_keys(
            list(manifest.cases),
            baseline_records,
            projected,
            max_sec=0.0,
        )


def test_select_canary_keys_accepts_pre_strict_baseline_rows(
    baseline_records: list[Record],
) -> None:
    """T1 canary selection accepts strict pass and pre-strict baseline rows.

    Committed strict baseline rows already carry ``pass``; replacing those rows
    with ``unmeasured (pre-strict)`` leaves ``passing_keys()`` empty while
    canary selection still includes those fast candidates and continues to
    exclude declared gaps and failures.
    """
    manifest = case_manifest.load_case_manifest()
    projected = case_budgets.load_projected_times(case_budgets.default_path())
    expected_candidates = {
        (r.suite, r.case)
        for r in baseline_records
        if r.executed and r.verdict == "pass"
    }
    assert expected_candidates
    assert harness_budgets.passing_keys(baseline_records) == expected_candidates
    assert (
        harness_budgets.canary_candidate_keys(baseline_records)
        == expected_candidates
    )

    pre_strict_records = [
        dataclasses.replace(r, verdict="unmeasured (pre-strict)")
        if (r.suite, r.case) in expected_candidates
        else r
        for r in baseline_records
    ]
    assert harness_budgets.passing_keys(pre_strict_records) == frozenset()

    candidates = harness_budgets.canary_candidate_keys(pre_strict_records)
    assert candidates == expected_candidates

    selected = harness_budgets.select_canary_keys(
        list(manifest.cases), pre_strict_records, projected, max_sec=600.0
    )
    expected_selected = {
        e.key
        for e in manifest.cases
        if e.key in candidates and projected.get(e.key, float("inf")) <= 600.0
    }
    assert selected
    assert selected == expected_selected
    assert all(projected[k] <= 600.0 for k in selected)

    # Mixed verdicts: only strict pass and pre-strict unmeasured qualify.
    base_map = {(r.suite, r.case): r for r in baseline_records if r.executed}
    keys = sorted(base_map)
    mixed = [
        dataclasses.replace(base_map[keys[0]], verdict="pass"),
        dataclasses.replace(
            base_map[keys[1]], verdict="unmeasured (pre-strict)"
        ),
        dataclasses.replace(base_map[keys[2]], verdict="declared gap (#162)"),
        dataclasses.replace(
            base_map[keys[3]], verdict="fail (not bit-identical)"
        ),
    ]
    assert harness_budgets.canary_candidate_keys(mixed) == frozenset(
        {keys[0], keys[1]}
    )
    assert harness_budgets.passing_keys(mixed) == frozenset({keys[0]})

    # End-to-end CLI canary selection on the committed pre-strict baseline.
    rc = cli_harness.harness_main(
        [
            "run",
            "--preset",
            "canary",
            "--canary-max-sec",
            "600",
            "--shard",
            "1/8",
            "--list-bundles",
        ]
    )
    assert rc == 0


def test_ci_tiers_enforce_bit_identity_and_non_empty_canary() -> None:
    """T0/T1/T2 workflows enforce gates, bundles, and non-empty 600s T1."""
    workflows = case_manifest.repo_root() / ".github" / "workflows"
    ci_text = (workflows / "ci.yml").read_text(encoding="utf-8")
    campaign_text = (workflows / "campaign.yml").read_text(encoding="utf-8")

    # T0 history-harness and T2 campaign enforce --harness-json and
    # --require-bit-identical-evidence gate checks (#143).
    t0_match = re.search(
        r"\n  history-harness:\n(.*?)(?=\n  strict-determinism:\n)",
        ci_text,
        re.DOTALL,
    )
    assert t0_match is not None
    assert "--harness-json" in t0_match.group(1)
    assert "--fail-on-imperative-skips" in t0_match.group(1)
    assert "--require-bit-identical-evidence" in t0_match.group(1)
    assert "--require-bit-identical-evidence" in campaign_text
    assert "--harness-json" in campaign_text

    # T1 canary-shard aligns 600s cap, checks non-empty, fetches bundles/RSS.
    shard_match = re.search(
        r"\n  train-canary-shard:\n(.*?)(?=\n  train-canary:\n)",
        ci_text,
        re.DOTALL,
    )
    assert shard_match is not None
    shard_text = shard_match.group(1)
    assert "--canary-max-sec 600" in shard_text
    assert "max_sec=600.0" in shard_text
    assert "Verify canary selection is non-empty" in shard_text
    assert "select_canary_keys" in shard_text
    assert "./.github/actions/fetch-case-bundles" in shard_text
    assert "--case-rss-ceilings" in shard_text

    # T1 train-canary merge passes --harness-json, strict evidence, and
    # the non-empty selection guard.
    merge_match = re.search(
        r"\n  train-canary:\n(.*?)\Z",
        ci_text,
        re.DOTALL,
    )
    assert merge_match is not None
    merge_text = merge_match.group(1)
    assert "--harness-json" in merge_text
    assert "--require-bit-identical-evidence" in merge_text
    assert "--require-non-empty-harness" in merge_text


def _completed_base(
    baseline_records: list[Record],
) -> tuple[Record, list[Record]]:
    """Return a synthetic baseline row that reached upstream's termination."""
    idx = next(i for i, r in enumerate(baseline_records) if r.executed)
    base = dataclasses.replace(
        baseline_records[idx],
        run_status="ok",
        observed_termination="max_age",
        termination_matches=True,
        steps=889,
        comparison=_comparison(None),
    )
    records = list(baseline_records)
    records[idx] = base
    return base, records


def test_budget_cut_run_of_a_completed_baseline_is_checked_as_a_prefix(
    baseline_records: list[Record],
) -> None:
    """A slower machine's timeout is inconclusive unless its prefix regresses.

    The baseline row completed; the run hit the time budget first (as on a
    slower runner). It is not reported unless the part that ran stopped
    taking steps or left a track tolerance inside the baseline's range.
    """
    base, records = _completed_base(baseline_records)
    find = baseline_regression.find_baseline_regressions
    cut = dataclasses.replace(
        base,
        run_status="timeout",
        observed_termination="",
        termination_matches=False,
        steps=636,
        comparison=_comparison(None),
    )
    assert find([cut], records) == []
    stalled = dataclasses.replace(cut, steps=0, comparison=None)
    (reg,) = find([stalled], records)
    assert reg.kind == "stopped taking steps"
    diverged = dataclasses.replace(cut, comparison=_comparison(400, 1.5))
    (reg,) = find([diverged], records)
    assert reg.kind == "diverges from MESA earlier"


def test_budget_cut_run_without_a_declared_gap_is_inconclusive(
    tmp_path: pathlib.Path,
) -> None:
    """A timeout of an undeclared case is labelled inconclusive, not failed.

    A crash of the same case stays an undeclared failure.
    """
    ref = tmp_path / "ref.tsv"
    ref.write_text(
        "# test\nmodel_number\tstar_age\tlog_L\n1\t1.0e6\t0.0\n2\t2.0e6\t0.1\n",
        encoding="utf-8",
    )
    run = tmp_path / "run.tsv"
    run.write_text(
        "# test\nmodel_number\tstar_age\tlog_L\n1\t1.0e6\t0.0\n",
        encoding="utf-8",
    )
    spec = case_manifest.CaseManifestEntry(
        suite="star",
        case="demo",
        required_termination="max_age",
        independent_var="star_age",
        final_tolerances={"log_L": 0.02},
        track_tolerances={"log_L": 0.10},
        reference_status="mesa_26_4_1",
        reference_path="ref.tsv",
    )

    def outcome(status: str) -> _verdict_types.TraceRunOutcome:
        return _verdict_types.TraceRunOutcome(
            suite="star",
            case="demo",
            status=status,
            termination_code="",
            steps=1,
            retries=0,
            wall_time_sec=600.0,
            peak_rss_gb=0.2,
            history_path=run,
            error_message=status,
            numerics_mode="strict",
        )

    for status in ("timeout", "oom_killed"):
        rec = _case_verdict.evaluate_case_record(
            spec, {}, outcome(status), root_dir=tmp_path
        )
        assert rec.verdict == f"inconclusive ({status})"
        assert rec.is_undeclared_failure is False
    crashed = _case_verdict.evaluate_case_record(
        spec, {}, outcome("error"), root_dir=tmp_path
    )
    assert crashed.verdict == "fail (undeclared)"
    assert crashed.is_undeclared_failure is True


def test_update_baseline_keeps_committed_row_of_short_budget_timeouts(
    baseline_records: list[Record],
) -> None:
    """A short-budget run cut off by its budget never replaces its row."""
    base, records = _timeout_base(baseline_records)
    short = frozenset({(base.suite, base.case)})
    merge = baseline_regression.merge_records_into_baseline
    idx = records.index(base)

    cut_off = dataclasses.replace(base, steps=20)
    assert merge([cut_off], records, short_budget=short)[idx] is base
    # Without the tier (a full-budget run) the row is replaced as before.
    assert merge([cut_off], records)[idx] is cut_off
    finished = dataclasses.replace(
        base, run_status="ok", termination_matches=True, steps=10
    )
    assert merge([finished], records, short_budget=short)[idx] is finished
    crashed = dataclasses.replace(base, run_status="error", steps=5)
    assert merge([crashed], records, short_budget=short)[idx] is crashed


def test_short_budget_cases_are_the_baseline_timeouts(
    baseline_records: list[Record],
) -> None:
    """``--short-budget-sec`` applies to exactly the baseline timeout rows."""
    ns = cli_harness._build_harness_parser().parse_args(
        ["run", "--preset", "all", "--short-budget-sec", "120"]
    )
    manifest = case_manifest.load_case_manifest()
    keys = cli_common._short_budget_keys(ns, list(manifest.cases))
    expected = {
        (r.suite, r.case)
        for r in baseline_records
        if r.executed and r.run_status == "timeout"
    }
    assert keys == expected
    ns.short_budget_keys = keys
    for entry in manifest.cases:
        want = 120.0 if entry.key in expected else 600.0
        assert cli_common._case_timeout(ns, entry) == want

    default_ns = cli_harness._build_harness_parser().parse_args(["run"])
    assert default_ns.short_budget_sec is None
    assert cli_common._short_budget_keys(default_ns, list(manifest.cases)) == (
        frozenset()
    )


@pytest.mark.parametrize(
    "extra",
    [
        ["--short-budget-sec", "600"],
        ["--short-budget-sec", "120", "--save-baseline", "unused.json"],
    ],
)
def test_short_budget_rejects_long_budgets_and_baseline_candidates(
    extra: list[str],
) -> None:
    """A short budget must be shorter and cannot write a baseline candidate."""
    argv = ["run", "--timeout-sec", "600", *extra]
    assert cli_harness.harness_main(argv) == 1


@pytest.mark.parametrize("raw", ["0/4", "5/4", "1", "a/b", "1/2/3", "-1/2"])
def test_parse_shard_rejects_malformed_specifications(raw: str) -> None:
    """Shard specifications must be ``I/N`` with ``1 <= I <= N``."""
    with pytest.raises(ValueError, match="shard"):
        harness_shards.parse_shard(raw)


def test_parse_shard_accepts_valid_specifications() -> None:
    """``I/N`` parses to a 1-based index and a count."""
    assert harness_shards.parse_shard("3/8") == (3, 8)
    assert harness_shards.parse_shard("1/1") == (1, 1)


@pytest.mark.parametrize("count", [1, 2, 3, 8, 9, 106, 120])
def test_shards_partition_cases_and_spread_costly_ones(count: int) -> None:
    """Every case runs in exactly one shard; costly cases are spread."""
    entries = list(case_manifest.load_case_manifest().cases)
    costly = frozenset(e.key for e in entries[5:19])
    shards = [
        harness_shards.shard_entries(entries, i, count, costly)
        for i in range(1, count + 1)
    ]
    keys = [e.key for shard in shards for e in shard]
    assert sorted(keys) == sorted(e.key for e in entries)
    assert len(keys) == len(set(keys))
    order = {e.key: i for i, e in enumerate(entries)}
    for shard in shards:
        assert [order[e.key] for e in shard] == sorted(
            order[e.key] for e in shard
        )
    sizes = [len(s) for s in shards]
    assert max(sizes) - min(sizes) <= 1
    n_costly = [sum(e.key in costly for e in s) for s in shards]
    assert max(n_costly) - min(n_costly) <= 1
    # The assignment depends only on its inputs.
    again = harness_shards.shard_entries(entries, 1, count, costly)
    assert again == shards[0]


def _baseline_payload() -> dict[str, Any]:
    path = report_json.default_baseline_json_path()
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


def _shard_payloads(
    payload: dict[str, Any], count: int, **settings: Any
) -> list[dict[str, Any]]:
    """Split a full report into ``count`` shard reports with run blocks."""
    rows = [r for r in payload["cases"] if r.get("executed")]
    run = {
        "numerics_mode": "strict",
        "max_steps": None,
        "allow_unsupported_controls": False,
        "timeout_sec": 600.0,
        "short_budget_sec": None,
        "max_rss_gb": 5.5,
        "compare_artifacts": False,
    }
    run.update(settings)
    out: list[dict[str, Any]] = []
    for i in range(count):
        mine = rows[i::count]
        out.append(
            {
                "summary": {},
                "cases": copy.deepcopy(mine),
                "run": dict(
                    run,
                    shard=[i + 1, count],
                    short_budget_cases=[],
                    selected_cases=[f"{r['suite']}/{r['case']}" for r in mine],
                ),
            }
        )
    return out


def test_merge_shard_payloads_combines_complete_campaign() -> None:
    """Complete shards merge into every row with no problems."""
    payload = _baseline_payload()
    merged = harness_shards.merge_shard_payloads(_shard_payloads(payload, 3))
    executed = [r for r in payload["cases"] if r.get("executed")]
    assert merged.problems == ()
    assert len(merged.rows) == len(executed)
    assert merged.settings["timeout_sec"] == 600.0


def test_merge_shard_payloads_reports_missing_and_repeated_work() -> None:
    """Cases run twice, and a missing shard of unknown cases, are problems.

    Without a shard plan the cases of a missing shard are unknown, so the
    campaign is incomplete; a selected case a shard did not run is untested
    (#640, tested with shard plans in test_campaign_step_cap.py).
    """
    shards = _shard_payloads(_baseline_payload(), 3)
    missing = harness_shards.merge_shard_payloads(shards[:2])
    assert any("missing shards [3]" in p for p in missing.problems)

    twice = copy.deepcopy(shards)
    twice[1]["cases"].append(copy.deepcopy(twice[0]["cases"][0]))
    repeated = harness_shards.merge_shard_payloads(twice)
    assert any("in two shards" in p for p in repeated.problems)

    dropped = copy.deepcopy(shards)
    dropped[2]["cases"].pop()
    lost = harness_shards.merge_shard_payloads(dropped)
    gone = shards[2]["cases"][-1]
    assert lost.problems == ()
    assert lost.untested == {(gone["suite"], gone["case"])}


def test_merge_shard_payloads_rejects_mixed_settings() -> None:
    """Shards run with different settings are not one campaign."""
    payload = _baseline_payload()
    shards = _shard_payloads(payload, 2)
    shards[1]["run"]["timeout_sec"] = 300.0
    with pytest.raises(ValueError, match="timeout_sec"):
        harness_shards.merge_shard_payloads(shards)
    other = _shard_payloads(payload, 2)
    other[1]["run"]["shard"] = [2, 3]
    with pytest.raises(ValueError, match="shard count"):
        harness_shards.merge_shard_payloads(other)
    with pytest.raises(ValueError, match="no shard reports"):
        harness_shards.merge_shard_payloads([])


def test_harness_merge_of_baseline_shards_reproduces_the_baseline(
    tmp_path: pathlib.Path,
) -> None:
    """Merging baseline shards is idempotent and preserves verdicts."""
    base_path = report_json.default_baseline_json_path()
    reports = []
    for i, shard in enumerate(
        _shard_payloads(
            _baseline_payload(),
            4,
            enforce_step_counts=True,
            compare_artifacts=True,
        )
    ):
        p = tmp_path / f"shard_{i}.json"
        p.write_text(json.dumps(shard), encoding="utf-8")
        reports.append(str(p))
    candidate = tmp_path / "candidate.json"
    table = tmp_path / "case_table.json"
    rc = cli_harness.harness_main(
        [
            "merge",
            *reports,
            "--baseline-json",
            str(base_path),
            "--json-out",
            str(table),
            "--markdown-out",
            str(tmp_path / "case_table.md"),
            "--save-baseline",
            str(candidate),
            "--gate",
        ]
    )
    assert rc == 0
    manifest, gaps, records = (
        report_inventory.build_manifest_inventory_records()
    )
    expected = report_json.build_deterministic_baseline_payload(
        manifest, records, gaps
    )
    got = json.loads(candidate.read_text(encoding="utf-8"))
    assert got == expected
    raw_base = json.loads(base_path.read_text(encoding="utf-8"))
    assert [c["verdict"] for c in got["cases"]] == [
        c["verdict"] for c in raw_base["cases"]
    ]
    out = json.loads(table.read_text(encoding="utf-8"))
    assert out["summary"]["regressions_vs_baseline"] == []
    assert out["run"]["merged_shards"] == 4

    # An incomplete campaign fails the gate.
    assert (
        cli_harness.harness_main(
            ["merge", *reports[:3], "--baseline-json", str(base_path), "--gate"]
        )
        == 1
    )


def test_canary_preset_is_the_passing_cases_within_the_projected_limit() -> (
    None
):
    """'canary' selects only strict ``pass`` cases projected <= the limit.

    #682 (T1): a train PR re-runs strict passing cases uncapped, while
    unmeasured pre-strict baseline rows are excluded.
    """
    manifest = case_manifest.load_case_manifest()
    _, _, base = report_inventory.build_manifest_inventory_records()
    assert harness_budgets.passing_keys(base) == {
        (r.suite, r.case) for r in base if r.verdict == "pass"
    }
    projected = case_budgets.load_projected_times(case_budgets.default_path())
    fast_keys = {k for k, secs in projected.items() if secs <= 300.0}
    slow_keys = {k for k, secs in projected.items() if secs > 600.0}
    synthetic_pass = fast_keys | slow_keys
    strict_base = [
        dataclasses.replace(r, verdict="pass")
        if (r.suite, r.case) in synthetic_pass
        else dataclasses.replace(r, verdict="unmeasured (pre-strict)")
        for r in base
    ]
    passing = harness_budgets.passing_keys(strict_base)
    assert passing == synthetic_pass
    for limit in (300.0, 600.0):
        selected = cli_common._select_entries(
            manifest, "canary", None, passing, projected, limit
        )
        keys = {e.key for e in selected}
        expected = {k for k in passing if projected.get(k, 1e300) <= limit}
        assert keys == expected
        assert keys, "the canary must not be empty"
        assert not (keys & slow_keys)


def test_prefix_steps_scales_the_mesa_steps_to_the_prefix_time() -> None:
    """The prefix cap is floor(SEC x S / P), kept below MESA's last step."""
    assert cli_common.prefix_steps(1000, 2000.0, 400.0) == 200
    # A case slower than the prefix still runs one step.
    assert cli_common.prefix_steps(9, 760.0, 1.0) == 1
    # A prefix as long as the case stops one step short of MESA's end.
    assert cli_common.prefix_steps(100, 50.0, 400.0) == 99
    with pytest.raises(ValueError):
        cli_common.prefix_steps(1, 10.0, 5.0)


def test_canary_prefix_preset_is_the_long_single_stage_passing_cases() -> None:
    """'canary-prefix' complements 'canary' over single-stage cases."""
    manifest = case_manifest.load_case_manifest()
    _, _, base = report_inventory.build_manifest_inventory_records()
    passing = harness_budgets.canary_candidate_keys(base)
    projected = case_budgets.load_projected_times(case_budgets.default_path())
    selected = cli_common._select_entries(
        manifest, "canary-prefix", None, passing, projected, 600.0
    )
    keys = {e.key for e in selected}
    assert keys, "the prefix canary must not be empty"
    stages = cli_common._mesa_stage_steps()
    for key in keys:
        assert key in passing
        assert projected[key] > 600.0
        assert len(stages[key]) == 1
    steps = {(r.suite, r.case): r.steps for r in base}
    caps = cli_common.prefix_caps(selected, projected, 400.0, steps)
    assert set(caps) == keys
    assert all(1 <= cap < steps[key] for key, cap in caps.items())


def test_prefix_caps_refuse_a_multi_stage_case() -> None:
    """A per-stage cap would start the next stage from another model."""
    manifest = case_manifest.load_case_manifest()
    stages = cli_common._mesa_stage_steps()
    multi = [e for e in manifest.cases if len(stages.get(e.key, ())) > 1]
    assert multi
    projected = {multi[0].key: 1000.0}
    with pytest.raises(ValueError, match="single-stage"):
        cli_common.prefix_caps(multi[:1], projected, 400.0, {multi[0].key: 9})


def test_prefix_failures_require_the_cap_and_bit_identical_rows(
    baseline_records: list[Record],
) -> None:
    """A prefix passes only at its cap, ok, and bit-identical to MESA."""
    rec = next(r for r in baseline_records if r.full_comparison is not None)
    fc = rec.full_comparison
    assert fc is not None
    key = (rec.suite, rec.case)
    good = dataclasses.replace(
        rec,
        run_status="ok",
        steps=50,
        # A matching prefix: status prefix_identical, bit_identical false.
        full_comparison=dataclasses.replace(
            fc, status="prefix_identical", bit_identical=False
        ),
    )
    assert cli_common.prefix_failures([good], {key: 50}) == []
    short = dataclasses.replace(good, run_status="error", steps=12)
    differs = dataclasses.replace(
        good,
        full_comparison=dataclasses.replace(
            fc,
            status="diverged",
            bit_identical=False,
            first_diff=fhc_types.FirstDiff(
                part="LOGS/history.data",
                kind="value",
                model_number=31,
                row_index=30,
                run_row_index=30,
                column="mass_conv_core",
                ref_value="1.0",
                run_value="2.0",
                abs_diff=1.0,
                rel_diff=1.0,
                ulp_diff=None,
            ),
        ),
    )
    missing = dataclasses.replace(good, full_comparison=None)
    msgs = cli_common.prefix_failures([short, differs, missing], {key: 50})
    assert len(msgs) == 3
    assert "after 12 of 50 steps" in msgs[0]
    assert "diverged" in msgs[1]
    assert "model 31" in msgs[1] and "mass_conv_core" in msgs[1]
    assert "no history comparison" in msgs[2]
    # A run that ended the whole case before its cap passes when its full
    # history is bit-identical, and fails otherwise.
    whole = dataclasses.replace(
        good,
        steps=40,
        termination_matches=True,
        full_comparison=dataclasses.replace(
            fc,
            status="prefix_identical",
            bit_identical=False,
            identical_rows=40,
            total_ref_rows=40,
            total_run_rows=40,
        ),
    )
    assert cli_common.prefix_failures([whole], {key: 50}) == []
    early = dataclasses.replace(whole, full_comparison=differs.full_comparison)
    assert len(cli_common.prefix_failures([early], {key: 50})) == 1
    wrong_end = dataclasses.replace(whole, termination_matches=False)
    assert len(cli_common.prefix_failures([wrong_end], {key: 50})) == 1
    # Rows of cases without a cap are not judged.
    assert cli_common.prefix_failures([differs], {}) == []


def test_shard_merge_and_baseline_regression_enforce_artifacts(
    baseline_records: list[Record],
    tmp_path: pathlib.Path,
) -> None:
    """Shards enforce compare_artifacts/strict_headers and artifact regress."""
    from spyres.testing.compare import declared_artifacts

    assert "compare_artifacts" in harness_shards.RUN_SETTING_KEYS
    assert "strict_headers" in harness_shards.RUN_SETTING_KEYS

    payload = _baseline_payload()
    shards = _shard_payloads(
        payload, 2, compare_artifacts=True, strict_headers=False
    )
    shards[1]["run"]["compare_artifacts"] = False
    with pytest.raises(ValueError, match="compare_artifacts"):
        harness_shards.merge_shard_payloads(shards)

    shards_hdr = _shard_payloads(
        payload, 2, compare_artifacts=True, strict_headers=False
    )
    shards_hdr[1]["run"]["strict_headers"] = True
    with pytest.raises(ValueError, match="strict_headers"):
        harness_shards.merge_shard_payloads(shards_hdr)

    # Rehydration via records_from_stored_rows preserves artifacts_comparison.
    manifest = case_manifest.load_case_manifest()
    base_raw = next(
        r
        for r in baseline_records
        if r.executed and r.verdict == "pass" and r.full_comparison is not None
    )
    ok_arts = declared_artifacts.CaseArtifactsComparison(
        suite=base_raw.suite,
        case=base_raw.case,
        status="ok",
        byte_identical=True,
        total_ref_files=2,
        total_run_files=2,
        identical_files=2,
        differing_files=0,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "profile"),
        files=(),
    )
    diff_arts = declared_artifacts.CaseArtifactsComparison(
        suite=base_raw.suite,
        case=base_raw.case,
        status="differs",
        byte_identical=False,
        total_ref_files=2,
        total_run_files=2,
        identical_files=1,
        differing_files=1,
        missing_run_files=0,
        extra_run_files=0,
        covered_kinds=("mod", "profile"),
        files=(
            declared_artifacts.FileArtifactComparison(
                relpath="final.mod",
                kind="mod",
                status="differs",
                diff_category="data_differs",
                byte_identical=False,
                first_diff_byte=16,
            ),
        ),
    )

    row_dict = report_json.record_to_dict(
        dataclasses.replace(base_raw, artifacts_comparison=diff_arts)
    )
    rebuilt = report_inventory.records_from_stored_rows(
        manifest,
        {},
        {(base_raw.suite, base_raw.case): row_dict},
        enforce_step_counts=True,
        enforce_artifacts=True,
        default_numerics_mode="strict",
    )
    by_key = {(r.suite, r.case): r for r in rebuilt}
    rebuilt_rec = by_key[(base_raw.suite, base_raw.case)]
    assert rebuilt_rec.artifacts_comparison is not None
    assert rebuilt_rec.verdict == "fail (artifact)"
    assert rebuilt_rec.is_undeclared_failure

    # Baseline regression checks for declared artifacts.
    find = baseline_regression.find_baseline_regressions
    pre_art_base = dataclasses.replace(base_raw, artifacts_comparison=None)
    art_pass_base = dataclasses.replace(base_raw, artifacts_comparison=ok_arts)
    art_diff_run = dataclasses.replace(base_raw, artifacts_comparison=diff_arts)

    # Pre-artifact baseline stays non-regressing on history pass.
    assert find([art_diff_run], [pre_art_base]) == []
    # History-only run against artifact-passing baseline stays non-regressing.
    assert find([pre_art_base], [art_pass_base]) == []
    # Losing artifact byte-identity reports "lost artifact byte-identity".
    (reg,) = find([art_diff_run], [art_pass_base])
    assert reg.kind == "lost artifact byte-identity"
    assert "final.mod" in reg.detail

    # Workflow wiring assertions for #1735.
    workflows = case_manifest.repo_root() / ".github" / "workflows"
    shard_yml = (workflows / "campaign-shard.yml").read_text(encoding="utf-8")
    campaign_yml = (workflows / "campaign.yml").read_text(encoding="utf-8")
    case_run_yml = (workflows / "case-run.yml").read_text(encoding="utf-8")
    assert 'include-artifacts: "true"' in shard_yml
    assert "--compare-artifacts" in shard_yml
    assert "classify_artifact_kind" in shard_yml
    assert "artifacts_summary" in campaign_yml
    assert "include-artifacts:" in case_run_yml
    assert "mesa_artifacts" in (
        case_manifest.repo_root()
        / ".github"
        / "actions"
        / "fetch-case-bundles"
        / "action.yml"
    ).read_text(encoding="utf-8")


def test_photo_restart_baseline_regression_and_workflow_wiring(
    baseline_records: list[Record],
) -> None:
    """Detect photo-restart regressions and verify Stage 1 workflow wiring."""
    assert "photo_restart_check" in harness_shards.RUN_SETTING_KEYS
    assert "photo_restart_only" in harness_shards.RUN_SETTING_KEYS

    base_raw = next(
        r
        for r in baseline_records
        if r.executed and r.verdict == "pass" and r.full_comparison is not None
    )
    pr_pass = photo_restart.RestartCheck(
        status="pass",
        photo="x050",
        artifact_verified=True,
        termination_matches=True,
    )
    pr_fail = photo_restart.RestartCheck(
        status="fail",
        photo="x050",
        reason="final model bytes differ",
    )
    pr_skip = photo_restart.RestartCheck(status="skipped", photo="x050")
    pr_diag = photo_restart.RestartCheck(
        status="diagnostic (1 controls ignored)",
        photo="x050",
        controls_ignored=True,
    )

    pre_pr_base = dataclasses.replace(base_raw, photo_restart=None)
    pr_pass_base = dataclasses.replace(base_raw, photo_restart=pr_pass)
    pr_pass_run = dataclasses.replace(base_raw, photo_restart=pr_pass)
    pr_fail_run = dataclasses.replace(base_raw, photo_restart=pr_fail)
    pr_skip_run = dataclasses.replace(base_raw, photo_restart=pr_skip)
    pr_diag_run = dataclasses.replace(base_raw, photo_restart=pr_diag)
    pr_non_rst_run = dataclasses.replace(
        base_raw,
        photo_restart=photo_restart.RestartCheck(
            status="not restarted upstream"
        ),
    )

    find = baseline_regression.find_baseline_regressions
    # Pre-rebaseline baseline or non-restarted run stays non-regressing.
    assert find([pr_fail_run], [pre_pr_base]) == []
    assert find([pre_pr_base], [pr_pass_base]) == []
    assert find([pr_non_rst_run], [pr_pass_base]) == []
    assert find([pr_pass_run], [pr_pass_base]) == []

    # Regressing from pass to fail / skipped / diagnostic triggers detection.
    (reg_fail,) = find([pr_fail_run], [pr_pass_base])
    assert reg_fail.kind == "lost photo-restart byte-identity"
    assert "final model bytes differ" in reg_fail.detail
    (reg_skip,) = find([pr_skip_run], [pr_pass_base])
    assert reg_skip.kind == "lost photo-restart byte-identity"
    (reg_diag,) = find([pr_diag_run], [pr_pass_base])
    assert reg_diag.kind == "lost photo-restart byte-identity"

    # Short-budget timeout keeps baseline record (including photo_restart).
    timeout_run = dataclasses.replace(
        pr_fail_run, run_status="timeout", steps=50
    )
    merged = baseline_regression.merge_records_into_baseline(
        [timeout_run],
        [pr_pass_base],
        short_budget=frozenset({(base_raw.suite, base_raw.case)}),
    )
    assert merged == [pr_pass_base]

    # Shard merge enforces matching photo_restart_check while staying optional.
    legacy_a: dict[str, Any] = {
        "cases": [],
        "run": {
            "shard": [1, 2],
            "numerics_mode": "strict",
            "compare_artifacts": True,
            "selected_cases": [],
        },
    }
    legacy_b: dict[str, Any] = {
        "cases": [],
        "run": {
            "shard": [2, 2],
            "numerics_mode": "strict",
            "compare_artifacts": True,
            "selected_cases": [],
        },
    }
    assert (
        harness_shards.merge_shard_payloads([legacy_a, legacy_b]).problems == ()
    )
    mismatch_b = copy.deepcopy(legacy_b)
    mismatch_b["run"]["photo_restart_check"] = True
    with pytest.raises(ValueError, match="photo_restart_check"):
        harness_shards.merge_shard_payloads([legacy_a, mismatch_b])

    # Workflow wiring assertions for R5 #1868 Stage 1.
    workflows = case_manifest.repo_root() / ".github" / "workflows"
    shard_yml = (workflows / "campaign-shard.yml").read_text(encoding="utf-8")
    campaign_yml = (workflows / "campaign.yml").read_text(encoding="utf-8")
    assert "--photo-restart-check" in shard_yml
    assert "failed_photo_restart" in shard_yml
    assert "timeout-minutes: 330" in shard_yml
    assert "--require-photo-restart" in campaign_yml
    assert "photo_restart_summary" in campaign_yml
