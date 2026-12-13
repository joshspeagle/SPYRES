# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the campaign's step cap, shard packing and untested cases.

``#640``: a case stops once its model number passes 1.5 x MESA's
step count and fails outright; shards are packed by MESA's wall time with a
case over one hour on a shard of its own; the cases of a shard that sent no
report are untested and keep their baseline rows.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib.util
import json
import pathlib
import time
from types import ModuleType
from typing import Any

import pytest

from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    baseline_regression,
    case_manifest,
    case_timings,
    harness_runner,
    harness_shards,
    report_inventory,
    report_json,
    runner_paths,
    stage_steps,
)
from spyres.testing.harness.cli import (
    common as cli_common,
)
from spyres.testing.harness.cli import (
    harness as cli_harness,
)

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load_script(name: str, rel: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest() -> case_manifest.HarnessManifest:
    return case_manifest.load_case_manifest()


def _entry(
    manifest: case_manifest.HarnessManifest, label: str
) -> case_manifest.CaseManifestEntry:
    suite, _, case = label.partition("/")
    return manifest.by_key()[(suite, case)]


# --- step cap -------------------------------------------------------------


def test_step_cap_is_factor_times_mesa_steps_over_the_case() -> None:
    assert stage_steps.step_cap(3651, 1.5) == 5477  # ceil(5476.5)
    assert stage_steps.step_cap(465, 1.5) == 698  # ceil(697.5)


def test_step_cap_is_absent_without_a_mesa_step_count() -> None:
    assert stage_steps.step_cap(None, 1.5) is None
    assert stage_steps.step_cap(0, 1.5) is None


@pytest.mark.parametrize("factor", [1.0, 0.5])
def test_step_cap_rejects_a_factor_not_above_one(factor: float) -> None:
    with pytest.raises(ValueError, match="must exceed 1"):
        stage_steps.step_cap(10, factor)


def _block(inlist: str, steps: int, complete: bool = True) -> dict[str, Any]:
    return {"inlist": inlist, "complete": complete, "steps": steps}


def test_mesa_case_steps_sums_inlists_and_takes_the_largest_repeat() -> None:
    """Steps are summed over inlists, not read from model numbers.

    The loaded stage of 1M_pre_ms_to_wd ends at model 11578 after 1989
    steps; a repeated block (astero tracks, multi-star copy) counts once,
    at its largest value.
    """
    row = {
        "inlists": [
            _block("a", 388),
            _block("b", 1989),
            _block("c", 627),
            _block("c", 1254),
        ]
    }
    assert stage_steps.mesa_case_steps(row, (1, 11578, 508, 508)) == 3631


def test_mesa_case_steps_falls_back_to_a_single_stage_model_number() -> None:
    row = {"inlists": [_block("a", 0, complete=False)]}
    assert stage_steps.mesa_case_steps(row, (683,)) == 683
    assert stage_steps.mesa_case_steps(row, ()) is None
    assert stage_steps.mesa_case_steps(None, (5, 9)) is None


def test_committed_case_steps_count_steps_not_model_numbers() -> None:
    steps = stage_steps.load_mesa_case_steps()
    assert steps[("star", "1M_pre_ms_to_wd")] == 388 + 294 + 1989 + 551 + 429
    # Part 6 from the regenerated model: 413 steps, ending at model 3920
    # (MESA 26.4.1 testhub.yml, #866).
    assert steps[("star", "make_pre_ccsn_13bvn")] == 413


def _history(path: pathlib.Path, rows: list[str], tail: str = "") -> None:
    header = [
        "1 2 3",
        "version_number date",
        "r26.4.1 x",
        "",
        "1 2 3",
        "model_number star_age log_L",
    ]
    path.write_text("\n".join(header + rows) + "\n" + tail, encoding="utf-8")


def test_history_steps_count_from_the_first_row_of_a_loaded_stage(
    tmp_path: pathlib.Path,
) -> None:
    hist = tmp_path / "history.data"
    rows = ["3824 1.0 0.1", "3825 2.0 0.2", "3840 3.0 0.3"]
    _history(hist, rows, tail="3841 4.")
    assert runner_paths.history_model_span(hist) == (3824, 3840)
    assert runner_paths.history_steps(hist) == 17


def test_history_steps_is_none_without_rows_or_column(
    tmp_path: pathlib.Path,
) -> None:
    hist = tmp_path / "history.data"
    _history(hist, [])
    assert runner_paths.history_steps(hist) is None
    other = tmp_path / "other.data"
    other.write_text("a\nb\nc\nd\ne\nage log_L\n1.0 2.0\n", encoding="utf-8")
    assert runner_paths.history_steps(other) is None
    assert runner_paths.history_steps(tmp_path / "absent") is None


def _outcome(label: str, status: str) -> _verdict_types.TraceRunOutcome:
    suite, _, case = label.partition("/")
    return _verdict_types.TraceRunOutcome(
        suite=suite,
        case=case,
        status=status,
        termination_code=status,
        steps=900,
        retries=0,
        wall_time_sec=10.0,
        peak_rss_gb=0.1,
        history_path=None,
        error_message="step overrun: model 900 passed the step cap 698",
        numerics_mode="strict",
    )


def _ungapped_reference_case(manifest: case_manifest.HarnessManifest) -> str:
    gaps = case_manifest.load_known_gaps()
    entry = next(
        e
        for e in manifest.cases
        if e.reference_status == "mesa_26_4_1" and e.key not in gaps
    )
    return f"{entry.suite}/{entry.case}"


def test_step_overrun_is_a_definitive_undeclared_failure(
    manifest: case_manifest.HarnessManifest,
) -> None:
    label = _ungapped_reference_case(manifest)
    rec = _case_verdict.evaluate_case_record(
        _entry(manifest, label), {}, _outcome(label, "step_overrun")
    )
    assert rec.verdict == "fail (step overrun)"
    assert rec.is_undeclared_failure


def test_step_overrun_of_a_declared_gap_stays_a_declared_gap(
    manifest: case_manifest.HarnessManifest,
) -> None:
    existing = case_manifest.load_known_gaps()
    entry = next(
        e
        for e in manifest.cases
        if e.reference_status == "mesa_26_4_1" and e.key not in existing
    )
    label = f"{entry.suite}/{entry.case}"
    gaps = {
        entry.key: case_manifest.KnownGapSpec(
            suite=entry.suite,
            case=entry.case,
            issue="#161",
            reason="synthetic declared gap",
        )
    }
    rec = _case_verdict.evaluate_case_record(
        entry, gaps, _outcome(label, "step_overrun")
    )
    assert rec.verdict == "declared gap (#161)"
    assert not rec.is_undeclared_failure


def _overrun(
    base_row: _verdict_types.CaseHarnessRecord, steps: int
) -> _verdict_types.CaseHarnessRecord:
    return dataclasses.replace(
        base_row,
        run_status="step_overrun",
        observed_termination="step_overrun",
        termination_matches=False,
        steps=steps,
        error_message=f"step overrun: {steps} steps in the running history",
    )


def _diverged_copy(
    base_row: _verdict_types.CaseHarnessRecord, *, first: int
) -> _verdict_types.CaseHarnessRecord:
    """Return an explicit out-of-tolerance copy of ``base_row``."""
    assert base_row.comparison is not None
    bad_comp = dataclasses.replace(
        base_row.comparison,
        within_final_tolerances=False,
        within_track_tolerances=False,
        first_diverging_step=first,
    )
    return dataclasses.replace(base_row, comparison=bad_comp)


def test_step_overrun_of_a_terminated_out_of_tolerance_row_is_a_prefix() -> (
    None
):
    """The make_pre_ccsn_13bvn shape: no regression at the cap.

    Nightly campaign 47058970351 runs make_pre_ccsn_13bvn to upstream's 413
    steps within manifest tolerances; construct an explicit out-of-tolerance
    baseline copy so the cap-overrun prefix rule (#640) stays
    isolated after baseline tolerances pass.
    """
    _, _, base = report_inventory.build_manifest_inventory_records()
    row = next(b for b in base if b.case == "make_pre_ccsn_13bvn")
    assert row.termination_matches and row.steps == 413
    assert row.is_within_tolerances
    diverged_base = _diverged_copy(row, first=100)
    assert not diverged_base.is_within_tolerances
    cap = stage_steps.step_cap(
        stage_steps.load_mesa_case_steps()[(row.suite, row.case)], 1.5
    )
    assert cap == 620
    rec = _overrun(diverged_base, cap)
    assert (
        baseline_regression.find_baseline_regressions([rec], [diverged_base])
        == []
    )


def test_step_overrun_of_a_row_within_tolerance_is_a_regression() -> None:
    _, _, base = report_inventory.build_manifest_inventory_records()
    passing = next(b for b in base if b.executed and b.is_within_tolerances)
    rec = _overrun(passing, passing.steps + 10)
    found = baseline_regression.find_baseline_regressions([rec], base)
    assert [r.kind for r in found] == ["left tolerance"]


def test_step_overrun_that_takes_no_steps_is_a_regression() -> None:
    _, _, base = report_inventory.build_manifest_inventory_records()
    passing = next(
        b
        for b in base
        if b.executed and b.steps > 0 and b.comparison is not None
    )
    row = _diverged_copy(passing, first=10)
    rec = _overrun(row, 0)
    found = baseline_regression.find_baseline_regressions([rec], [row])
    assert [r.kind for r in found] == ["stopped taking steps"]


def test_diagnostic_rerun_gets_only_the_time_left_before_the_deadline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    calls: list[float | None] = []

    def fake_run(*args: Any, **kwargs: Any) -> _verdict_types.TraceRunOutcome:
        calls.append(kwargs["timeout_sec"])
        out = _outcome("star/x", "error")
        return dataclasses.replace(
            out, error_message="unsupported controls", n_controls_ignored=2
        )

    monkeypatch.setattr(harness_runner, "run_traced_case", fake_run)
    late = harness_runner.run_case_with_diagnostic(
        "star",
        tmp_path,
        tmp_path,
        timeout_sec=3000.0,
        deadline=time.monotonic() - 1.0,
    )
    assert late.status == "timeout" and calls == [3000.0]
    calls.clear()
    harness_runner.run_case_with_diagnostic(
        "star",
        tmp_path,
        tmp_path,
        timeout_sec=3000.0,
        deadline=time.monotonic() + 60.0,
    )
    assert calls[0] == 3000.0
    assert calls[1] is not None and 0.0 < calls[1] <= 60.0


# --- per-case limits and the deadline -------------------------------------


def _run_ns(**over: Any) -> argparse.Namespace:
    ns = cli_harness._build_harness_parser().parse_args(["run"])
    ns.short_budget_keys = frozenset()
    for k, v in over.items():
        setattr(ns, k, v)
    return ns


def test_capped_case_has_no_wall_limit_and_uncounted_case_keeps_fallback(
    manifest: case_manifest.HarnessManifest,
) -> None:
    ns = _run_ns(step_cap_factor=1.5, timeout_sec=3000.0)
    capped = _entry(manifest, "star/1M_pre_ms_to_wd")
    assert cli_common._step_cap(ns, capped) == 5477
    assert cli_common._case_timeout(ns, capped) is None
    # A zero-step artifact case has no MESA step count and runs normally.
    artifact = _entry(manifest, "star/rsp_check_2nd_crossing")
    assert cli_common._step_cap(ns, artifact) is None
    assert cli_common._case_timeout(ns, artifact) == 3000.0


def test_case_without_reference_runs_as_a_short_smoke(
    manifest: case_manifest.HarnessManifest,
) -> None:
    # Every manifest case has a reference since mesa-histories-v3, so the
    # entry is a real case with its reference status set to none yet.
    ns = _run_ns(step_cap_factor=1.5, timeout_sec=3000.0)
    entry = dataclasses.replace(
        _entry(manifest, "star/radiative_levitation"),
        reference_status="no_reference_yet",
        reference_path="",
    )
    assert cli_common._step_cap(ns, entry) is None
    assert cli_common._case_timeout(ns, entry) == 1800.0


def test_case_started_after_the_deadline_is_untested_without_running(
    manifest: case_manifest.HarnessManifest, tmp_path: pathlib.Path
) -> None:
    entry = _entry(manifest, "star/1M_pre_ms_to_wd")
    rec = cli_harness._execute_one_entry(
        entry,
        {},
        tmp_path,
        None,
        None,
        "strict",
        False,
        None,
        None,
        5.5,
        None,
        deadline=time.monotonic() - 1.0,
    )
    assert (rec.verdict, rec.run_status, rec.executed) == (
        "untested",
        "untested",
        False,
    )
    assert not (tmp_path / "star").exists()


@pytest.mark.parametrize(
    "extra",
    [
        ["--case-budgets", "x.toml"],
        ["--short-budget-sec", "60"],
        ["--budget-from-baseline"],
        ["--mesa-step-factor", "2"],
    ],
)
def test_step_cap_refuses_the_wall_time_budget_options(
    extra: list[str],
) -> None:
    argv = ["run", "--step-cap-factor", "1.5", *extra]
    assert cli_harness.harness_main(argv) == 1


def test_step_cap_factor_must_exceed_one() -> None:
    assert cli_harness.harness_main(["run", "--step-cap-factor", "1.0"]) == 1


# --- shard packing --------------------------------------------------------


def _fake_entries(n: int) -> list[case_manifest.CaseManifestEntry]:
    base = case_manifest.load_case_manifest().cases[0]
    return [dataclasses.replace(base, case=f"c{i:02d}") for i in range(n)]


def test_heavy_cases_get_their_own_shards_and_the_rest_are_packed() -> None:
    entries = _fake_entries(6)
    w = {
        e.key: float(v)
        for e, v in zip(entries, [5000, 10, 20, 7200, 30, 40], strict=True)
    }
    plan = harness_shards.plan_shards(entries, 4, weights=w, solo_sec=3600.0)
    names = [[e.case for e in part] for part in plan]
    assert names[0] == ["c03"] and names[1] == ["c00"]
    assert sorted(names[2] + names[3]) == ["c01", "c02", "c04", "c05"]
    # Longest first onto the lighter shard: 40 | 30, then 20 -> 30, 10 -> 40.
    assert names[2] == ["c01", "c05"] and names[3] == ["c02", "c04"]


def test_unlisted_case_never_gets_a_solo_shard() -> None:
    entries = _fake_entries(4)
    w = {entries[0].key: 7200.0, entries[1].key: 100.0, entries[2].key: 50.0}
    plan = harness_shards.plan_shards(entries, 3, weights=w, solo_sec=3600.0)
    assert [e.case for e in plan[0]] == ["c00"]
    assert sum(len(p) for p in plan[1:]) == 3


def test_solo_cases_that_leave_no_shard_for_the_rest_are_refused() -> None:
    entries = _fake_entries(3)
    w = {entries[0].key: 7200.0, entries[1].key: 5000.0, entries[2].key: 1.0}
    with pytest.raises(ValueError, match="only 2 shards"):
        harness_shards.plan_shards(entries, 2, weights=w, solo_sec=3600.0)


def test_campaign_plan_isolates_slow_reference_cases_only(
    manifest: case_manifest.HarnessManifest,
) -> None:
    """A case over an hour gets a shard unless it is only a smoke run."""
    ns = _run_ns(step_cap_factor=1.5, shard=(1, 16))
    ns.case_budget_table = {}
    plan = cli_common._shard_plan(ns, list(manifest.cases))
    wall = case_timings.load_mesa_wall_times()
    by_key = manifest.by_key()
    slow = sorted(
        f"{k[0]}/{k[1]}"
        for k, v in wall.items()
        if v > 3600.0 and by_key[k].reference_status != "no_reference_yet"
    )
    assert "star/make_pre_ccsn_13bvn" not in slow
    solo = sorted(f"{p[0].suite}/{p[0].case}" for p in plan[: len(slow)])
    assert solo == slow
    assert all(len(p) == 1 for p in plan[: len(slow)])
    keys = [e.key for part in plan for e in part]
    assert sorted(keys) == sorted(e.key for e in manifest.cases)


# --- merging with missing shards ------------------------------------------


def _baseline_payload() -> dict[str, Any]:
    path = report_json.default_baseline_json_path()
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


def _planned_shards(count: int) -> list[dict[str, Any]]:
    rows = [r for r in _baseline_payload()["cases"] if r.get("executed")]
    parts = [rows[i::count] for i in range(count)]
    plan = [[f"{r['suite']}/{r['case']}" for r in part] for part in parts]
    run = {
        "numerics_mode": "strict",
        "max_steps": None,
        "allow_unsupported_controls": False,
        "timeout_sec": 3000.0,
        "short_budget_sec": None,
        "max_rss_gb": 5.5,
        "enforce_step_counts": True,
        "compare_artifacts": False,
        "step_cap_factor": 1.5,
        "shard_plan": plan,
    }
    return [
        {
            "summary": {},
            "cases": copy.deepcopy(part),
            "run": dict(
                run,
                shard=[i + 1, count],
                short_budget_cases=[],
                selected_cases=plan[i],
                # Each runner computes its own deadline from its setup time.
                deadline_sec=17100.0 - 37.0 * i,
            ),
        }
        for i, part in enumerate(parts)
    ]


def test_missing_shard_cases_are_untested_not_a_problem() -> None:
    shards = _planned_shards(3)
    merged = harness_shards.merge_shard_payloads(shards[:2])
    assert merged.problems == ()
    assert merged.missing_shards == (3,)
    expected = {
        tuple(c.split("/", 1)) for c in shards[2]["run"]["selected_cases"]
    }
    assert merged.untested == expected


def test_case_a_shard_did_not_start_is_untested() -> None:
    shards = _planned_shards(3)
    dropped = shards[2]["cases"].pop()
    merged = harness_shards.merge_shard_payloads(shards)
    assert merged.problems == ()
    assert merged.untested == {(dropped["suite"], dropped["case"])}


def test_harness_merge_with_a_missing_shard_gates_the_rest(
    tmp_path: pathlib.Path,
) -> None:
    base_path = report_json.default_baseline_json_path()
    shards = _planned_shards(4)
    reports = []
    for i, shard in enumerate(shards[:3]):
        p = tmp_path / f"shard_{i}.json"
        p.write_text(json.dumps(shard), encoding="utf-8")
        reports.append(str(p))
    # Shard 3 is a setup retry (attempt 2) that started later and so has a
    # shorter deadline of its own; the shards must still merge.
    shards[2]["run"]["deadline_sec"] = 12345.0
    pathlib.Path(reports[2]).write_text(json.dumps(shards[2]), encoding="utf-8")
    candidate = tmp_path / "candidate.json"
    table = tmp_path / "case_table.json"
    md = tmp_path / "case_table.md"
    rc = cli_harness.harness_main(
        [
            "merge",
            *reports,
            "--baseline-json",
            str(base_path),
            "--json-out",
            str(table),
            "--markdown-out",
            str(md),
            "--save-baseline",
            str(candidate),
            "--gate",
        ]
    )
    assert rc == 0
    out = json.loads(table.read_text(encoding="utf-8"))
    missing = sorted(shards[3]["run"]["selected_cases"])
    assert out["run"]["missing_shards"] == [4]
    assert out["run"]["deadline_sec"] is None
    assert out["run"]["shard_deadline_sec"] == {
        "1": 17100.0,
        "2": 17063.0,
        "3": 12345.0,
    }
    assert out["run"]["untested_cases"] == missing
    assert set(out["summary"]["untested_cases"]) == set(missing)
    assert "> Untested: " in md.read_text(encoding="utf-8")

    cand = json.loads(candidate.read_text(encoding="utf-8"))
    untested_rows = [c for c in cand["cases"] if c["verdict"] == "untested"]
    assert sorted(f"{c['suite']}/{c['case']}" for c in untested_rows) == missing
    assert not any(c["executed"] for c in untested_rows)

    mbc = _load_script(
        "merge_baseline", "scripts/ci/merge_baseline_candidate.py"
    )
    base = json.loads(base_path.read_text(encoding="utf-8"))
    merged, kept, replaced = mbc.merge(cand, base)
    manifest, gaps, records = (
        report_inventory.build_manifest_inventory_records()
    )
    expected = report_json.build_deterministic_baseline_payload(
        manifest, records, gaps
    )
    missing_set = set(missing)
    assert [
        c for c in merged["cases"] if f"{c['suite']}/{c['case']}" in missing_set
    ] == [
        c for c in base["cases"] if f"{c['suite']}/{c['case']}" in missing_set
    ]
    assert [
        c
        for c in merged["cases"]
        if f"{c['suite']}/{c['case']}" not in missing_set
    ] == [
        c
        for c in expected["cases"]
        if f"{c['suite']}/{c['case']}" not in missing_set
    ]
    assert set(missing) <= set(kept)
    assert not (missing_set & set(replaced))


def test_merge_baseline_keeps_the_committed_row_of_an_untested_case() -> None:
    mbc = _load_script(
        "merge_baseline", "scripts/ci/merge_baseline_candidate.py"
    )
    old = {"run_status": "ok", "observed_termination": "max_age"}
    assert mbc.keeps_committed_row(old, {"executed": False})
    assert not mbc.keeps_committed_row(
        old, {"executed": True, "run_status": "step_overrun"}
    )


# --- runtime tracker -------------------------------------------------------


def test_case_timings_table_is_current() -> None:
    mod = _load_script("case_timings_script", "scripts/audit/case_timings.py")
    assert mod.main(["--check"]) == 0


def test_rank_departures_follow_the_slow_head_rule() -> None:
    mod = _load_script("case_timings_script", "scripts/audit/case_timings.py")
    rows: list[dict[str, Any]] = []
    for i in range(30):
        rows.append(
            {
                "suite": "star",
                "case": f"c{i:02d}",
                "do1_position": i + 1,
                # Slowest first, except c02 (in the head) is the fastest and
                # c20 (outside it) is the slowest.
                "mesa_wall_sec": float(1000 - i),
                "mesa_status": "ok",
                "flex_wall_sec": 0.0,
                "flex_completed": False,
            }
        )
    rows[2]["mesa_wall_sec"] = 1.0
    rows[20]["mesa_wall_sec"] = 5000.0
    flags = {(d["case"], d["kind"]) for d in mod.departures(rows)}
    assert flags == {
        ("c02", "slow_upstream_fast_here"),
        ("c20", "fast_upstream_slow_here"),
    }
    # A lower-bound time never shows that a head case is fast.
    rows[2]["mesa_status"] = "timeout"
    flags = {(d["case"], d["kind"]) for d in mod.departures(rows)}
    assert flags == {("c20", "fast_upstream_slow_here")}
