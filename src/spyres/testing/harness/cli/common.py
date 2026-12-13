# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared CLI validators, case selection, budgets, reporting, and gating."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import os
import pathlib
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from spyres import _dispatch
from spyres.testing.harness import (
    _case_verdict,
    _step_gate,
    _verdict_types,
    baseline_regression,
    case_manifest,
    case_timings,
    early_stop,
    harness_budgets,
    harness_runner,
    harness_shards,
    report_inventory,
    report_json,
    report_markdown,
    runner_paths,
    stage_steps,
    testhub_counters,
)
from spyres.testing.harness.cli import harness as _cli_harness


def _positive_int(raw: str) -> int:
    val = int(raw)
    if val < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    val = int(raw)
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _positive_float(raw: str) -> float:
    val = float(raw)
    if not val > 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {raw}")
    return val


def _shard_arg(raw: str) -> tuple[int, int]:
    try:
        return harness_shards.parse_shard(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _run_worker(argv: list[str]) -> int:
    """Internal subprocess entry point used by ``run_traced_case`` guards."""
    parser = argparse.ArgumentParser(prog="spyres-trace-worker")
    parser.add_argument("suite", choices=case_manifest.VALID_SUITES)
    parser.add_argument("case_dir")
    parser.add_argument("out_target")
    parser.add_argument("meta_json")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--is-logs-dir", action="store_true")
    mode.add_argument("--explicit-file", action="store_true")
    parser.add_argument("--max-steps", type=_non_negative_int, default=None)
    parser.add_argument("--full-stages", action="store_true")
    parser.add_argument("--respect-intervals", action="store_true")
    parser.add_argument("--write-profiles", action="store_true")
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument(
        "--numerics-mode",
        choices=_dispatch.VALID_NUMERICS_MODES,
        default="strict",
    )
    parser.add_argument("--allow-unsupported-controls", action="store_true")
    parser.add_argument("--extras-factory", default=None)
    ns = parser.parse_args(argv)

    rep = harness_runner.run_trace_inprocess(
        ns.suite,
        pathlib.Path(ns.case_dir),
        pathlib.Path(ns.out_target),
        max_steps=ns.max_steps,
        skip_optional=not ns.full_stages,
        respect_intervals=ns.respect_intervals,
        write_profiles=ns.write_profiles,
        keep_artifacts=ns.keep_artifacts,
        is_logs_dir=bool(ns.is_logs_dir),
        numerics_mode=ns.numerics_mode,
        allow_unsupported_controls=bool(ns.allow_unsupported_controls),
        extras_factory=ns.extras_factory,
    )
    payload = {
        "termination_code": rep.get("termination_code", ""),
        "total_steps": int(rep.get("total_steps", 0)),
        "stage_steps": list(runner_paths.stage_model_numbers(rep)),
        "stage_counters": testhub_counters.counters_to_report(
            testhub_counters.counters_from_report(rep)
        ),
        "total_retries": int(
            rep.get("total_retries", rep.get("binary_retries", 0))
        ),
        "rss_gb": runner_paths.proc_rss_gb(os.getpid()),
    }
    for key in ("star1_final_model_number", "star1_retries"):
        if rep.get(key) is not None:
            payload[key] = int(rep[key])
    pathlib.Path(ns.meta_json).write_text(
        json.dumps(payload, allow_nan=False), encoding="utf-8"
    )
    return 0


def _select_entries(
    manifest: case_manifest.HarnessManifest,
    preset: str,
    cases_filter: list[str] | None,
    passing: frozenset[tuple[str, str]] = frozenset(),
    projected: Mapping[tuple[str, str], float] | None = None,
    canary_max_sec: float = 600.0,
) -> list[case_manifest.CaseManifestEntry]:
    projected = projected or {}
    if cases_filter:
        wanted = set(cases_filter)
        selected = [
            e
            for e in manifest.cases
            if e.case in wanted or f"{e.suite}/{e.case}" in wanted
        ]
        if not selected:
            raise ValueError(f"no manifest entries matched {cases_filter!r}")
        return selected
    if preset == "pr-ci":
        return [e for e in manifest.cases if e.pr_ci]
    if preset == "passes":
        return [e for e in manifest.cases if e.key in passing]
    if preset == "canary":
        # #682 (T1): the passing cases expected to finish within
        # the canary limit, so a train PR re-runs them uncapped in minutes.
        return [
            e
            for e in manifest.cases
            if e.key in passing
            and projected.get(e.key, float("inf")) <= canary_max_sec
        ]
    if preset == "canary-prefix":
        # The passing single-stage cases past the canary limit: a train PR
        # runs a prefix of each (--prefix-sec) and requires it to be
        # bit-identical to the same rows of MESA's history.
        stages = _mesa_stage_steps()
        return [
            e
            for e in manifest.cases
            if e.key in passing
            and projected.get(e.key, float("inf")) > canary_max_sec
            and len(stages.get(e.key, ())) == 1
        ]
    if preset == "has-reference":
        return [
            e
            for e in manifest.cases
            if e.reference_status != "no_reference_yet"
        ]
    return list(manifest.cases)


def _baseline_regressions(
    ns: argparse.Namespace,
    records: list[_verdict_types.CaseHarnessRecord],
    short_budget: frozenset[tuple[str, str]] = frozenset(),
) -> list[baseline_regression.BaselineRegression]:
    """Compare a run with the baseline run (``#143``).

    Step-capped runs, runs in fast mode and runs that skip the strict
    attempt are not comparable with the baseline and return no regressions.
    Cases in ``short_budget`` are compared as prefixes of their baseline row.
    """
    if (
        ns.max_steps is not None
        or (ns.numerics_mode or "strict") != "strict"
        or ns.allow_unsupported_controls
    ):
        return []
    try:
        _, _, base_records = report_inventory.build_manifest_inventory_records(
            ns.manifest, ns.known_gaps, ns.baseline_json
        )
    except FileNotFoundError:
        if ns.baseline_json is not None:
            raise
        return []
    return baseline_regression.find_baseline_regressions(
        records, base_records, short_budget=short_budget
    )


def _short_budget_keys(
    ns: argparse.Namespace,
    selected: list[case_manifest.CaseManifestEntry],
) -> frozenset[tuple[str, str]]:
    """Return the selected cases that run with ``--short-budget-sec``.

    Raises:
        FileNotFoundError: If no baseline run is available to choose from.
    """
    if ns.short_budget_sec is None:
        return frozenset()
    _, _, base_records = report_inventory.build_manifest_inventory_records(
        ns.manifest, ns.known_gaps, ns.baseline_json
    )
    if not any(b.executed for b in base_records):
        raise FileNotFoundError(
            "--short-budget-sec needs a baseline run (--baseline-json)"
        )
    limited = baseline_regression.budget_limited_keys(base_records)
    return frozenset(e.key for e in selected if e.key in limited)


def _costly_keys(ns: argparse.Namespace) -> frozenset[tuple[str, str]]:
    """Return the cases whose baseline run ended on a time or memory budget.

    Returns an empty set when no baseline run is available, in which case
    shards are dealt round-robin in manifest order.
    """
    try:
        _, _, base_records = report_inventory.build_manifest_inventory_records(
            ns.manifest, ns.known_gaps, ns.baseline_json
        )
    except FileNotFoundError:
        if ns.baseline_json is not None:
            raise
        return frozenset()
    return frozenset(
        (b.suite, b.case)
        for b in base_records
        if b.executed
        and b.run_status in baseline_regression.RESOURCE_LIMITED_STATUSES
    )


def _shard_plan(
    ns: argparse.Namespace,
    selected: list[case_manifest.CaseManifestEntry],
) -> list[list[case_manifest.CaseManifestEntry]]:
    """Return the cases of every shard of ``--shard I/N``.

    With ``--case-budgets`` the cases are packed by budget. Otherwise they
    are packed by MESA 26.4.1's wall time from ``case_timings.toml``, a case
    over :data:`harness_shards.SOLO_SHARD_SEC` on a shard of its own
    (``#640``). Without that table the cases whose baseline row
    ended on a budget are dealt round-robin first, as before.

    Raises:
        ValueError: If the timing table is malformed or the solo cases leave
            no shard for the others.
    """
    count = ns.shard[1]
    if ns.case_budget_table:
        return harness_shards.plan_shards(
            selected, count, weights=ns.case_budget_table
        )
    timings = case_timings.default_path()
    if timings.is_file():
        weights = case_timings.load_mesa_wall_times(timings)
        for e in selected:
            # A smoke-only case runs for its smoke limit at most, so it is
            # packed by that limit and never takes a shard of its own.
            if _smoke_only(ns, e):
                weights[e.key] = min(
                    weights.get(e.key, ns.no_reference_timeout_sec),
                    float(ns.no_reference_timeout_sec),
                )
        return harness_shards.plan_shards(
            selected,
            count,
            weights=weights,
            solo_sec=harness_shards.SOLO_SHARD_SEC,
        )
    return harness_shards.plan_shards(selected, count, _costly_keys(ns))


def _case_timeout(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> float | None:
    """Return the wall-clock budget of one case (``--short-budget-sec``).

    Under ``--step-cap-factor`` a case with a step cap has none, and a case
    without a MESA reference gets ``--no-reference-timeout-sec``
    (``#640``).
    """
    if _smoke_only(ns, entry):
        return float(ns.no_reference_timeout_sec)
    if _step_cap(ns, entry) is not None:
        return None
    if entry.key in ns.short_budget_keys:
        return float(ns.short_budget_sec)
    table = ns.case_budget_table.get(entry.key)
    if table is not None:
        return float(table)
    budget = ns.budgets.get(entry.key)
    if budget is not None:
        return float(budget.timeout_sec)
    return float(ns.timeout_sec)


@functools.cache
def _mesa_stage_steps() -> dict[tuple[str, str], tuple[int, ...]]:
    return stage_steps.load_mesa_stage_steps()


@functools.cache
def _mesa_case_steps() -> dict[tuple[str, str], int]:
    return stage_steps.load_mesa_case_steps()


def _smoke_only(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> bool:
    """Return whether a step-capped run gives this case only a smoke run.

    A case without a MESA reference cannot pass, so under the step cap it
    runs for at most ``--no-reference-timeout-sec`` and is reported as
    ``no reference yet`` (``#640``).
    """
    return (
        getattr(ns, "step_cap_factor", None) is not None
        and entry.reference_status == "no_reference_yet"
    )


def _step_cap(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> int | None:
    """Return the step cap of one case, or ``None`` (``#640``)."""
    factor = getattr(ns, "step_cap_factor", None)
    if factor is None or _smoke_only(ns, entry):
        return None
    return stage_steps.step_cap(_mesa_case_steps().get(entry.key), factor)


def prefix_steps(
    total_steps: int, projected_sec: float, prefix_sec: float
) -> int:
    """Return the step cap that runs about ``prefix_sec`` of a case.

    Args:
        total_steps: Steps over the whole (single-stage) case, counted as
            the harness counts them (the baseline record's ``steps``).
        projected_sec: Projected wall time (s) of the whole case.
        prefix_sec: Wall time (s) the prefix should take.

    Returns:
        ``floor(prefix_sec * total_steps / projected_sec)``, kept in
        ``1..total_steps - 1`` so the run stops before MESA's last step.

    Raises:
        ValueError: If ``total_steps < 2`` or a time is not positive.
    """
    if total_steps < 2 or projected_sec <= 0.0 or prefix_sec <= 0.0:
        raise ValueError(
            f"bad prefix inputs: steps={total_steps}, "
            f"projected={projected_sec}, prefix={prefix_sec}"
        )
    cap = int(prefix_sec * total_steps / projected_sec)
    return max(1, min(total_steps - 1, cap))


def prefix_caps(
    entries: Sequence[case_manifest.CaseManifestEntry],
    projected: Mapping[tuple[str, str], float],
    prefix_sec: float,
    totals: Mapping[tuple[str, str], int],
) -> dict[tuple[str, str], int]:
    """Return the ``--prefix-sec`` step cap of every selected case.

    Args:
        entries: Selected cases.
        projected: Projected wall time (s) of each whole case.
        prefix_sec: Wall time (s) each prefix should take.
        totals: Steps of each whole case in the unit ``--max-steps`` caps
            (the baseline records' ``steps``; the MESA stage and testhub
            tables count binary models and relax steps differently).

    Raises:
        ValueError: If a case has more than one MESA stage (a per-stage cap
            would start the next stage from a different model than MESA),
            or lacks a step count or a projected time.
    """
    stages = _mesa_stage_steps()
    caps: dict[tuple[str, str], int] = {}
    for e in entries:
        label = _label(e.key)
        if len(stages.get(e.key, ())) != 1:
            raise ValueError(f"{label}: --prefix-sec needs a single-stage case")
        total = totals.get(e.key)
        proj = projected.get(e.key)
        if total is None or proj is None:
            raise ValueError(
                f"{label}: --prefix-sec needs a baseline step count and a "
                "projected time in case_budgets.toml"
            )
        caps[e.key] = prefix_steps(total, proj, prefix_sec)
    return caps


def prefix_failures(
    records: Sequence[_verdict_types.CaseHarnessRecord],
    caps: Mapping[tuple[str, str], int],
) -> list[str]:
    """Return one message per prefix run that is not bit-identical to MESA.

    A prefix run passes when it ran to its cap with status ``ok`` and
    every history row it wrote is bit-identical to the same row of MESA's
    history: the ``prefix_only`` full comparison reports
    ``prefix_identical`` (its ``bit_identical`` stays false, since the run
    covers only part of MESA's history). A run that finished the whole case
    before its cap passes when it reached upstream's termination and every
    row of MESA's history matched.
    """
    out: list[str] = []
    for rec in records:
        cap = caps.get((rec.suite, rec.case))
        if cap is None:
            continue
        label = _label((rec.suite, rec.case))
        fc = rec.full_comparison
        if (
            rec.run_status == "ok"
            and rec.steps < cap
            and rec.termination_matches
            and fc is not None
            and fc.status in ("prefix_identical", "bit_identical")
            and fc.identical_rows == fc.total_ref_rows == fc.total_run_rows
        ):
            # The whole case ran (a prefix_only comparison still reports
            # prefix_identical) and every MESA row matched.
            continue
        if rec.run_status != "ok" or rec.steps != cap:
            out.append(
                f"{label}: run {rec.run_status} after {rec.steps} of "
                f"{cap} steps {rec.error_message}".rstrip()
            )
        elif fc is None:
            out.append(f"{label}: no history comparison")
        elif fc.status != "prefix_identical":
            d = fc.first_diff
            where = (
                f" (part {d.part}, model {d.model_number}, {d.kind}"
                f"{', ' + d.column if d.column else ''})"
                if d is not None
                else ""
            )
            out.append(
                f"{label}: first {cap} steps {fc.status}, not bit-identical"
                f"{where}"
            )
    return out


def _untested_record(
    entry: case_manifest.CaseManifestEntry,
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    base_dir: pathlib.Path | None,
) -> _verdict_types.CaseHarnessRecord:
    """Return the record of a case that was selected but never run."""
    rec = _case_verdict.evaluate_case_record(
        entry, gaps, None, root_dir=base_dir
    )
    return dataclasses.replace(
        rec, verdict=UNTESTED, run_status=UNTESTED, executed=False
    )


#: Verdict and run status of a selected case that no run measured: its
#: shard sent no report or it was not started before the deadline
#: (``#640``). It is neither a pass nor a failure.
UNTESTED = "untested"


def _monitor_factory(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> Callable[[pathlib.Path], early_stop.RunMonitor | None] | None:
    """Return the builder of the polling hook of one case, if any applies."""
    budget = ns.budgets.get(entry.key)
    step_factor = budget.step_factor if budget is not None else None
    mesa_steps = budget.mesa_steps if budget is not None else None
    if (
        not ns.early_stop_on_divergence
        and not ns.stop_on_excess_steps
        and step_factor is None
    ):
        return None
    mesa_stage = _mesa_stage_steps().get(entry.key, ())
    base_dir = pathlib.Path(ns.manifest).parent if ns.manifest else None

    def build(case_dir: pathlib.Path) -> early_stop.RunMonitor | None:
        return early_stop.build_monitor(
            entry,
            case_dir,
            early_stop=bool(ns.early_stop_on_divergence),
            mesa_steps=mesa_steps,
            step_factor=step_factor,
            root_dir=base_dir,
            stop_on_excess_steps=bool(ns.stop_on_excess_steps),
            mesa_stage_steps=mesa_stage,
            margin_abs=int(ns.step_margin_abs),
            margin_frac=float(ns.step_margin_frac),
        )

    return build


def _early_stop_refusal(ns: argparse.Namespace) -> str:
    """Return why ``--early-stop-on-divergence`` cannot be used, or ``""``.

    An early-stopped case has a truncated history, so it must never become a
    baseline row, and a step-capped smoke run has no tolerance verdict.
    """
    if not (ns.early_stop_on_divergence or ns.stop_on_excess_steps):
        return ""
    flag = (
        "--early-stop-on-divergence"
        if ns.early_stop_on_divergence
        else "--stop-on-excess-steps"
    )
    if ns.update_baseline or ns.save_baseline:
        return (
            f"{flag} cannot be combined with "
            "--update-baseline or --save-baseline: an early-stopped case "
            "has a truncated history (#554)"
        )
    if ns.max_steps is not None:
        return f"{flag} cannot be combined with --max-steps"
    return ""


def _baseline_records(
    ns: argparse.Namespace,
) -> list[_verdict_types.CaseHarnessRecord]:
    """Return the baseline records, or ``[]`` when no baseline is present.

    Raises:
        FileNotFoundError: If ``--baseline-json`` names a missing file.
    """
    try:
        _, _, records = report_inventory.build_manifest_inventory_records(
            ns.manifest, ns.known_gaps, ns.baseline_json
        )
    except FileNotFoundError:
        if ns.baseline_json is not None:
            raise
        return []
    return records


def _case_budgets(
    ns: argparse.Namespace,
    selected: list[case_manifest.CaseManifestEntry],
    base_records: list[_verdict_types.CaseHarnessRecord],
) -> dict[tuple[str, str], harness_budgets.CaseBudget]:
    """Return the per-case budgets of this run (empty when none apply).

    Raises:
        ValueError: If ``--budget-from-baseline`` has no recorded wall times
            to work from.
    """
    if not ns.budget_from_baseline and ns.mesa_step_factor is None:
        return {}
    wall_times: dict[tuple[str, str], float] = {}
    if ns.budget_from_baseline:
        if ns.wall_times_json is not None:
            wall_times = harness_budgets.load_wall_times(ns.wall_times_json)
        else:
            wall_times = {
                (b.suite, b.case): b.wall_time_sec
                for b in base_records
                if b.executed
                and b.wall_time_sec > 0.0
                and b.run_status
                not in baseline_regression.RESOURCE_LIMITED_STATUSES
            }
        if not wall_times:
            raise ValueError(
                "the baseline stores wall times as zero (#390); "
                "give --wall-times-json with a previous harness --json-out "
                "report"
            )
    budgets = harness_budgets.derive_budgets(
        selected,
        base_records,
        wall_times,
        timeout_sec=float(ns.timeout_sec),
        factor=float(ns.budget_factor),
        floor_sec=float(ns.budget_floor_sec),
        step_factor=ns.mesa_step_factor,
    )
    if not ns.budget_from_baseline:
        # Only the step bound applies; the time budget stays --timeout-sec.
        budgets = {
            k: dataclasses.replace(b, timeout_sec=float(ns.timeout_sec))
            for k, b in budgets.items()
        }
    n_timed = sum(1 for b in budgets.values() if b.from_baseline)
    print(
        f"[harness] per-case budgets: {n_timed} of {len(budgets)} cases have "
        f"a wall-time budget below {ns.timeout_sec:g} s"
        + (
            f"; step bound {ns.mesa_step_factor:g} x MESA steps"
            if ns.mesa_step_factor is not None
            else ""
        ),
        flush=True,
    )
    return budgets


def _write_json_file(path_str: str, payload: dict[str, object]) -> None:
    out_p = pathlib.Path(path_str)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _report_raised_ceiling(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> float | None:
    """Return :func:`_case_rss_cap`, saying on stderr when it is raised."""
    cap = _cli_harness._case_rss_cap(ns, entry)
    if cap is not None and cap != ns.max_rss_gb:
        print(
            f"[harness] {entry.suite}/{entry.case}: memory ceiling raised to "
            f"{cap:g} GB by its manifest max_rss_gb (--case-rss-ceilings)",
            file=sys.stderr,
            flush=True,
        )
    return cap


def _render_harness_figures(
    manifest: case_manifest.HarnessManifest,
    records: list[_verdict_types.CaseHarnessRecord],
    work_root: pathlib.Path,
    figures_dir: str,
    *,
    manifest_path: str | None,
    markdown_out: str | None,
    numerics_mode: str,
    max_steps: int | None,
) -> dict[tuple[str, str], str]:
    import matplotlib.pyplot as plt

    from spyres.plotting import compare as plot_compare

    entry_by_key = manifest.by_key()
    fig_root = pathlib.Path(figures_dir)
    md_parent = (
        pathlib.Path(markdown_out).resolve().parent if markdown_out else None
    )
    fig_links: dict[tuple[str, str], str] = {}
    for rec in records:
        entry = entry_by_key[rec.suite, rec.case]
        if not rec.executed or not _step_gate.has_history_reference(entry):
            continue
        hist_p = runner_paths.locate_written_history(
            rec.suite, work_root / rec.suite / rec.case, True
        )
        if hist_p is None:
            continue
        fig_out = fig_root / rec.suite / f"{rec.case}.png"
        try:
            fig, _ = plot_compare.plot_case_comparison(
                rec.case,
                suite=rec.suite,
                spyres_history=hist_p,
                manifest_path=manifest_path,
                save_path=fig_out,
                termination_code=rec.observed_termination,
                numerics_mode=numerics_mode,
                controls_ignored=rec.controls_ignored,
                n_controls_ignored=rec.n_controls_ignored,
                max_steps=max_steps,
                case_entry=entry,
                comparison=rec.comparison,
            )
        except (OSError, ValueError, KeyError) as exc:
            print(
                f"[harness] skipping figure for {rec.suite}/{rec.case}: {exc}",
                file=sys.stderr,
            )
            continue
        plt.close(fig)
        if md_parent is not None:
            fig_links[(rec.suite, rec.case)] = (
                fig_out.resolve()
                .relative_to(md_parent, walk_up=True)
                .as_posix()
            )
        else:
            fig_links[(rec.suite, rec.case)] = fig_out.as_posix()
    return fig_links


def _label(key: tuple[str, str]) -> str:
    return f"{key[0]}/{key[1]}"


def _short_budget_note(
    short_keys: frozenset[tuple[str, str]], run_info: dict[str, Any]
) -> str:
    """Return the Markdown note naming the short-budget cases of a run."""
    labels = ", ".join(f"`{_label(k)}`" for k in sorted(short_keys))
    return (
        f"\n> Short-budget tier: {len(short_keys)} cases whose baseline run "
        "ended on the time budget ran with a "
        f"{float(run_info['short_budget_sec']):g} s budget instead of "
        f"{float(run_info['timeout_sec']):g} s, so their step counts and "
        f"final values are those of a shorter run: {labels}.\n"
    )


def _untested_note(run_info: Mapping[str, Any]) -> str:
    """Return the Markdown note naming the untested cases, or ``""``."""
    untested = list(run_info.get("untested_cases") or ())
    if not untested:
        return ""
    missing = list(run_info.get("missing_shards") or ())
    where = f" (shards {missing} sent no report)" if missing else ""
    labels = ", ".join(f"`{c}`" for c in untested)
    return (
        f"\n> Untested: {len(untested)} selected cases were not measured"
        f"{where}; they are neither passes nor failures and keep their "
        f"baseline rows (#640): {labels}.\n"
    )


def _committed_case_table_targets() -> tuple[pathlib.Path, ...]:
    root = case_manifest.repo_root()
    return (
        report_json.default_baseline_json_path().resolve(),
        (root / "notes" / "audit" / "case_table.json").resolve(),
        (root / "notes" / "audit" / "case_table.md").resolve(),
        (root / "benchmarks" / "history_harness" / "case_table.json").resolve(),
    )


def _photo_restart_only_refusal(ns: argparse.Namespace) -> str | None:
    if not getattr(ns, "photo_restart_only", False):
        return None
    if getattr(ns, "update_baseline", None) or getattr(
        ns, "save_baseline", None
    ):
        return (
            "--photo-restart-only runs only the restart instrument and "
            "cannot be combined with --update-baseline or --save-baseline"
        )
    committed = _committed_case_table_targets()
    for flag, raw in (
        ("--json-out", getattr(ns, "json_out", None)),
        ("--markdown-out", getattr(ns, "markdown_out", None)),
    ):
        if raw and pathlib.Path(str(raw)).resolve() in committed:
            return (
                f"--photo-restart-only cannot overwrite committed {flag} "
                f"target {raw}"
            )
    return None


def _report_and_gate(
    ns: argparse.Namespace,
    manifest: case_manifest.HarnessManifest,
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    records: list[_verdict_types.CaseHarnessRecord],
    run_info: dict[str, Any],
    *,
    short_keys: frozenset[tuple[str, str]] = frozenset(),
    fig_links: dict[tuple[str, str], str] | None = None,
    problems: tuple[str, ...] = (),
) -> int:
    """Write the reports of a run or merged campaign and apply the gate.

    Args:
        ns: Parsed ``harness run`` or ``harness merge`` arguments, with the
            run settings (``numerics_mode``, ``max_steps``,
            ``allow_unsupported_controls``) filled in.
        manifest: Loaded case manifest.
        gaps: Loaded known gaps.
        records: Records of the executed cases.
        run_info: Run settings written as the report's ``run`` block.
        short_keys: Cases run with the short budget.
        fig_links: Optional comparison figure links for the Markdown table.
        problems: Reasons the merged reports are not one complete campaign.

    Returns:
        Exit status (``1`` when ``--gate`` fails, else ``0``).
    """
    pr_refusal = _photo_restart_only_refusal(ns)
    if pr_refusal:
        raise ValueError(pr_refusal)
    photo_restart_only = bool(getattr(ns, "photo_restart_only", False))
    payload = report_json.build_report_payload(
        manifest,
        records,
        gaps,
        numerics_mode=ns.numerics_mode,
    )
    payload["run"] = run_info
    if ns.markdown_out:
        if photo_restart_only:
            md_text = report_markdown.render_photo_restart_markdown(
                manifest,
                records,
                summary=payload["summary"],
            )
        else:
            md_text = report_markdown.render_case_table_markdown(
                manifest,
                records,
                summary=payload["summary"],
                known_gaps=gaps,
                figure_links=fig_links,
            )
            if short_keys:
                md_text += _short_budget_note(short_keys, run_info)
            md_text += _untested_note(run_info)
        mpath = pathlib.Path(ns.markdown_out)
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(md_text, encoding="utf-8")
    regressions = (
        []
        if photo_restart_only
        else _baseline_regressions(ns, records, short_keys)
    )
    payload["summary"]["regressions_vs_baseline"] = [
        r.label for r in regressions
    ]
    payload["summary"]["untested_cases"] = [
        _label((r.suite, r.case)) for r in records if r.verdict == UNTESTED
    ]
    if ns.json_out:
        _write_json_file(ns.json_out, payload)
    if ns.update_baseline:
        _, _, base_records = report_inventory.build_manifest_inventory_records(
            ns.manifest, ns.known_gaps, ns.update_baseline
        )
        merged = baseline_regression.merge_records_into_baseline(
            records,
            base_records,
            short_budget=short_keys | ns.budgeted_keys,
        )
        _write_json_file(
            ns.update_baseline,
            report_json.build_deterministic_baseline_payload(
                manifest, merged, gaps, numerics_mode=ns.numerics_mode
            ),
        )
    if ns.save_baseline:
        b_payload = report_json.build_deterministic_baseline_payload(
            manifest,
            records,
            gaps,
            numerics_mode=ns.numerics_mode,
        )
        _write_json_file(ns.save_baseline, b_payload)

    summary = payload["summary"]
    if photo_restart_only:
        pr_sum = summary.get("photo_restart_summary") or {}
        pr_fails = list(pr_sum.get("failures") or ())
        if problems:
            print(
                "shard reports are not one complete campaign: "
                + "; ".join(problems),
                file=sys.stderr,
            )
        if ns.gate and (pr_fails or problems):
            if pr_fails:
                print(
                    "photo-restart failures: " + ", ".join(pr_fails),
                    file=sys.stderr,
                )
            return 1
        return 0
    if regressions:
        print(
            "regressed against the baseline run: "
            + "; ".join(r.label for r in regressions),
            file=sys.stderr,
        )
    if problems:
        print(
            "shard reports are not one complete campaign: "
            + "; ".join(problems),
            file=sys.stderr,
        )
    status = gate_status(
        summary,
        has_regressions=bool(regressions),
        has_problems=bool(problems),
        stale_gap_status=int(getattr(ns, "stale_gap_status", 1)),
    )
    if ns.gate and status != 0:
        if summary["undeclared_failures"]:
            print(
                "undeclared failures: "
                + ", ".join(summary["undeclared_failures"]),
                file=sys.stderr,
            )
        if summary["stale_known_gaps"]:
            print(
                "declared gaps now passing: "
                + ", ".join(summary["stale_known_gaps"]),
                file=sys.stderr,
            )
        return status
    return 0


def gate_status(
    summary: Mapping[str, Any],
    *,
    has_regressions: bool,
    has_problems: bool,
    stale_gap_status: int = 1,
) -> int:
    """Return the gate's exit status for one run or merged campaign.

    The nightly campaign reports a run whose only finding is improvement
    (declared gaps that now pass) with its own status, so it asks for a
    rebaseline instead of raising the regression alert (#682).
    Undeclared failures, regressions against the baseline and incomplete
    shard sets are always status 1.

    Args:
        summary: The report payload's ``summary`` block.
        has_regressions: Whether any case regressed against the baseline.
        has_problems: Whether the shard reports are not one campaign.
        stale_gap_status: Status for a stale-gaps-only result.

    Returns:
        ``0`` (clean), ``stale_gap_status`` or ``1``.
    """
    if summary["undeclared_failures"] or has_regressions or has_problems:
        return 1
    if summary["stale_known_gaps"]:
        return stale_gap_status
    return 0
