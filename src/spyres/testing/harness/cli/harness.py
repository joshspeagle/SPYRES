# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI parser, execution coordinator, and entry point for ``spyres harness``."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import dataclasses
import json
import os
import pathlib
import sys
import tempfile
import time
from collections.abc import Callable
from typing import Any

from spyres import _dispatch
from spyres.data import fetch
from spyres.testing.compare import (
    artifact_compare,
    artifact_masks,
    declared_artifacts,
)
from spyres.testing.compare.history.types import DEFAULT_IGNORED_HEADER_KEYS
from spyres.testing.harness import (
    _case_verdict,
    _reference_paths,
    _verdict_types,
    case_budgets,
    case_manifest,
    early_stop,
    harness_budgets,
    harness_runner,
    photo_restart,
    report_inventory,
    report_json,
    runner_paths,
)
from spyres.testing.harness.cli import common as _cli_common
from spyres.testing.harness.cli import merge as _cli_merge


def _build_harness_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spyres harness",
        description=(
            "Generate the MESA 26.4.1 reference-availability table or execute "
            "guarded trajectory comparisons."
        ),
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_tbl = sub.add_parser(
        "table",
        help="Generate or verify the baseline 106-case availability table.",
    )
    p_tbl.add_argument("--manifest", default=None)
    p_tbl.add_argument("--known-gaps", default=None)
    p_tbl.add_argument("--baseline-json", default=None)
    p_tbl.add_argument(
        "--markdown-out",
        default=str(
            case_manifest.repo_root() / "notes" / "audit" / "case_table.md"
        ),
    )
    p_tbl.add_argument("--json-out", default=None)
    p_tbl.add_argument(
        "--check",
        action="store_true",
        help="Verify that --markdown-out matches the generated table.",
    )

    p_run = sub.add_parser(
        "run",
        help="Execute selected manifest cases and compare stored histories.",
    )
    p_run.add_argument("--manifest", default=None)
    p_run.add_argument("--known-gaps", default=None)
    p_run.add_argument("--mesa-dir", default=None)
    p_run.add_argument(
        "--preset",
        choices=(
            "pr-ci",
            "has-reference",
            "passes",
            "canary",
            "canary-prefix",
            "all",
        ),
        default="pr-ci",
        help=(
            "Cases to run: 'pr-ci', 'has-reference', 'passes' (the cases "
            "whose committed baseline verdict is pass), 'canary' (the "
            "passing cases projected to finish within --canary-max-sec, "
            "#682), 'canary-prefix' (the passing single-stage cases "
            "projected past --canary-max-sec, run with --prefix-sec), or "
            "'all'. --cases overrides it."
        ),
    )
    p_run.add_argument(
        "--canary-max-sec",
        type=float,
        default=600.0,
        help=(
            "Projected wall-time limit (s) of the 'canary' preset, read from "
            "benchmarks/history_harness/case_budgets.toml (default 600)."
        ),
    )
    p_run.add_argument(
        "--prefix-sec",
        type=_cli_common._positive_float,
        default=None,
        metavar="SEC",
        help=(
            "Run each selected single-stage case for about SEC seconds: "
            "its step cap is floor(SEC x S / P), with S MESA's steps and P "
            "its projected time (case_budgets.toml). Exit 1 unless every "
            "run reaches its cap and the history rows it wrote are "
            "bit-identical to the same rows of MESA's history (the T1 "
            "prefix canary). Not combined with --max-steps, "
            "--step-cap-factor or baseline updates."
        ),
    )
    p_run.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Explicit case names or '<suite>/<case>' identifiers to execute.",
    )
    p_run.add_argument("--work-dir", default=None)
    p_run.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="Number of concurrent case workers to launch.",
    )
    p_run.add_argument(
        "--max-steps", type=_cli_common._non_negative_int, default=None
    )
    p_run.add_argument(
        "--numerics-mode",
        choices=_dispatch.VALID_NUMERICS_MODES,
        default=None,
        help="Arithmetic mode ('strict' default, or 'fast'; #165).",
    )
    p_run.add_argument(
        "--allow-unsupported-controls",
        action="store_true",
        help=(
            "Skip the strict run and report every case from a diagnostic "
            "run that ignores unsupported upstream controls (#147). By "
            "default each case is run strictly first and rerun this way "
            "only if strict validation rejects it. A diagnostic run never "
            "counts as a pass."
        ),
    )
    p_run.add_argument(
        "--via-config",
        action="store_true",
        help=(
            "Convert each case directory to spyres-config/1 in temporary "
            "staging and execute it through trace_{star,binary,astero}_config "
            "without mutating source inputs (#1843)."
        ),
    )
    p_run.add_argument(
        "--extras-factory",
        default=None,
        help=(
            "Override the manifest 'module:callable' test-side extras factory."
        ),
    )
    p_run.add_argument(
        "--rust-extras",
        action="store_true",
        help=(
            "Run cases through a compiled static-dispatch Rust extras binary "
            "instead of Python extras hooks (fail closed on unported custom "
            "cases)."
        ),
    )
    p_run.add_argument(
        "--rust-extras-bin",
        default=None,
        metavar="PATH",
        help=(
            "Path to the compiled spyres-examples-extras binary used with "
            "--rust-extras (defaults to SPYRES_RUST_EXTRAS_BIN or "
            "examples/extras/target/{release,ci}/spyres-examples-extras)."
        ),
    )
    p_run.add_argument("--timeout-sec", type=float, default=600.0)
    p_run.add_argument(
        "--short-budget-sec",
        type=_cli_common._positive_float,
        default=None,
        help=(
            "Run the cases whose baseline row ended on the time budget with "
            "this shorter wall-clock budget (seconds) and every other case "
            "with --timeout-sec. The gate compares those cases as a prefix "
            "of their baseline row, and --update-baseline keeps their "
            "baseline row when they end on the short budget."
        ),
    )
    p_run.add_argument(
        "--budget-from-baseline",
        action="store_true",
        help=(
            "Give each case a wall-time budget of max(K x its recorded wall "
            "time, floor) capped at --timeout-sec (K=--budget-factor, "
            "floor=--budget-floor-sec). The committed baseline stores wall "
            "times as zero, so the recorded times come from a previous "
            "--json-out report given with --wall-times-json; a case without "
            "one keeps --timeout-sec. A case stopped by its budget is "
            "inconclusive and is compared as a prefix of its baseline row "
            "(#447, #554)."
        ),
    )
    p_run.add_argument(
        "--wall-times-json",
        default=None,
        help=(
            "Harness --json-out report whose wall_time_sec values feed "
            "--budget-from-baseline."
        ),
    )
    p_run.add_argument(
        "--budget-factor",
        type=_cli_common._positive_float,
        default=2.0,
        help="Multiple K of the recorded wall time (default 2).",
    )
    p_run.add_argument(
        "--budget-floor-sec",
        type=_cli_common._positive_float,
        default=120.0,
        help="Smallest derived wall-time budget in seconds (default 120).",
    )
    p_run.add_argument(
        "--mesa-step-factor",
        type=_cli_common._positive_float,
        default=None,
        metavar="M",
        help=(
            "Stop a case once its history reaches M x the step count of its "
            "MESA reference run (off by default). Reported like a budget "
            "cut-off: inconclusive, compared as a prefix of the baseline."
        ),
    )
    p_run.add_argument(
        "--early-stop-on-divergence",
        action="store_true",
        help=(
            "While a star case runs, check its partial history against the "
            "MESA reference with the along-track tolerance test of the final "
            "comparison, and stop it with 'fail (early stop)' as soon as a "
            "tracked column is out of tolerance. It never stops a case the "
            "final comparison would pass. Refused with --update-baseline, "
            "--save-baseline and --max-steps (#554)."
        ),
    )
    p_run.add_argument(
        "--stop-on-excess-steps",
        action="store_true",
        help=(
            "Stop a single-stage star case that runs past MESA's step count "
            "(model number at the end of the stage) plus a margin, and "
            "report it as 'fail (early stop)': 'diverged: exceeded MESA's "
            "step count at stage S (N vs M)'. The margin is "
            "max(--step-margin-abs, --step-margin-frac x MESA steps). "
            "Refused with --update-baseline, --save-baseline and "
            "--max-steps (#554)."
        ),
    )
    p_run.add_argument(
        "--enforce-step-counts",
        action="store_true",
        help=(
            "Apply #546: a case that is otherwise a pass but ends "
            "any stage at another model number than MESA 26.4.1 is "
            "'fail (step count)'. Off by default, when the differences are "
            "only reported (stage_step_deltas, step_count_differs). It "
            "relabels passes, so a gate against a baseline recorded without "
            "it reports them as regressions."
        ),
    )
    p_run.add_argument(
        "--step-margin-abs",
        type=_cli_common._non_negative_int,
        default=5,
        help="Smallest margin of --stop-on-excess-steps (default 5 steps).",
    )
    p_run.add_argument(
        "--step-margin-frac",
        type=_cli_common._positive_float,
        default=0.02,
        help="Relative margin of --stop-on-excess-steps (default 0.02).",
    )
    p_run.add_argument(
        "--early-stop-interval-sec",
        type=_cli_common._positive_float,
        default=runner_paths.MONITOR_INTERVAL_SEC,
        help="Seconds between early-stop and step-bound checks (default 10).",
    )
    p_run.add_argument(
        "--case-budgets",
        default=None,
        metavar="TOML",
        help=(
            "Give each case the wall-clock budget listed for it in this "
            "generated table (benchmarks/history_harness/case_budgets.toml) "
            "instead of --timeout-sec; a case without a row keeps "
            "--timeout-sec. With --shard the cases are packed onto shards by "
            "budget. A case that ends on its budget is inconclusive, as "
            "with any time budget (#447)."
        ),
    )
    p_run.add_argument(
        "--photo-restart-check",
        action="store_true",
        help=(
            "After each executed case, restart its final stage from the "
            "upstream MESA photo named by do1_test_source and require exact "
            "byte-for-byte final-model and remaining-history parity "
            "(spyres.testing.harness.photo_restart)."
        ),
    )
    p_run.add_argument(
        "--photo-restart-only",
        action="store_true",
        help=(
            "Skip cold step-0 case runs and restart only the final stage of "
            "each selected case directly from the MESA photo in "
            "--artifacts-ref-dir / SPYRES_ARTIFACTS_DIR."
        ),
    )
    p_run.add_argument(
        "--compare-artifacts",
        action="store_true",
        help=(
            "Preserve non-history case artifacts (.mod, profiles, photos, "
            "RSP map.data, astero/extras outputs) and require byte-for-byte "
            "equality against MESA 26.4.1 reference artifacts (#1024)."
        ),
    )
    p_run.add_argument(
        "--artifacts-ref-dir",
        default=None,
        metavar="DIR",
        help=(
            "Optional MESA 26.4.1 artifact reference directory to search "
            "ahead of the fetched mesa_histories bundle (#1024). Can also "
            "be set via SPYRES_ARTIFACTS_DIR."
        ),
    )
    p_run.add_argument(
        "--strict-headers",
        action="store_true",
        help=(
            "With --compare-artifacts: also compare the provenance header "
            "values (date, compiler, build, MESA_SDK_version, math_backend) "
            "that the artifact comparison otherwise skips field by field, "
            "as for histories (#1024)."
        ),
    )
    p_run.add_argument(
        "--step-cap-factor",
        type=_cli_common._positive_float,
        default=None,
        metavar="F",
        help=(
            "Stop a case once the history it is writing records more than "
            "ceil(F x S) steps (last minus first model number, plus one), "
            "with S MESA's steps over the whole case from its testhub.yml, "
            "and report it as 'fail (step overrun)', a definitive failure "
            "(#640; the campaign uses F=1.5). A case with a cap has "
            "no wall-clock limit of its own; a case without a MESA reference "
            "gets --no-reference-timeout-sec, and any other case without a "
            "MESA step count keeps --timeout-sec. Not combined with the "
            "other budget options."
        ),
    )
    p_run.add_argument(
        "--no-reference-timeout-sec",
        type=_cli_common._positive_float,
        default=1800.0,
        help=(
            "With --step-cap-factor, the wall-clock limit of a case without "
            "a MESA reference (reference_status no_reference_yet): it cannot "
            "pass, so it runs as a smoke run and is packed by this limit "
            "(default 1800; #640)."
        ),
    )
    p_run.add_argument(
        "--deadline-sec",
        type=_cli_common._positive_float,
        default=None,
        help=(
            "Wall-clock limit of the whole run in seconds, counted from "
            "when its cases start. A case still running at the deadline is "
            "stopped as 'inconclusive (timeout)', and a case not yet started "
            "is reported 'untested', so the report is written before an "
            "outer job limit ends the process (#640)."
        ),
    )
    p_run.add_argument(
        "--shard",
        type=_cli_common._shard_arg,
        default=None,
        metavar="I/N",
        help=(
            "Run only shard I of N of the selected cases (1-based). With "
            "--case-budgets the cases are packed by budget; otherwise a "
            "case whose MESA wall time (case_timings.toml) exceeds one hour "
            "gets a shard of its own and the rest are packed longest first "
            "by MESA wall time (#640). Merge the shard reports "
            "with 'spyres harness merge'."
        ),
    )
    p_run.set_defaults(
        budgets={}, budgeted_keys=frozenset(), case_budget_table={}
    )
    p_run.add_argument(
        "--max-rss-gb",
        type=float,
        default=6.0,
        help="Resident-memory ceiling (GB) of each case.",
    )
    p_run.add_argument(
        "--case-rss-ceilings",
        action="store_true",
        help=(
            "Run a case whose manifest max_rss_gb is above --max-rss-gb "
            "with that ceiling and with no other case at the same time. "
            "Off by default, so a local memory budget holds."
        ),
    )
    p_run.add_argument(
        "--full-stages",
        action="store_true",
        help=(
            "Execute optional early ./rn stages instead of skipping them, "
            "and compare against a case's manifest full_chain_bundle when "
            "declared (#2210)."
        ),
    )
    p_run.add_argument(
        "--list-bundles",
        action="store_true",
        help=(
            "Print the on-demand data bundles (manifest data_bundles) of "
            "the cases this run would execute, after --preset, --cases and "
            "--shard, one name per line, and exit without running them."
        ),
    )
    p_run.add_argument("--markdown-out", default=None)
    p_run.add_argument("--json-out", default=None)
    p_run.add_argument(
        "--figures-dir",
        default=None,
        help=(
            "Optional directory for rendered MESA comparison PNGs linked from "
            "--markdown-out (#173)."
        ),
    )
    p_run.add_argument(
        "--save-baseline",
        default=None,
        help="Write timing-normalized baseline JSON for 'harness table'.",
    )
    p_run.add_argument(
        "--update-baseline",
        default=None,
        help=(
            "Rewrite this baseline JSON with the executed cases replaced by "
            "this run and every other case kept, so a subset run can update "
            "the committed baseline."
        ),
    )
    p_run.add_argument(
        "--baseline-json",
        default=None,
        help=(
            "Baseline run to compare against for regressions (default: the "
            "committed baseline when the default manifest is used)."
        ),
    )
    p_run.add_argument(
        "--gate",
        action="store_true",
        help=(
            "Return exit code 1 on undeclared failures, declared gaps that "
            "pass, or cases that regressed against the baseline run."
        ),
    )

    p_merge = sub.add_parser(
        "merge",
        help=(
            "Merge the --json-out reports of 'harness run --shard' into one "
            "case table, baseline and gate verdict."
        ),
    )
    p_merge.add_argument("reports", nargs="+", help="Shard --json-out files.")
    p_merge.add_argument("--manifest", default=None)
    p_merge.add_argument("--known-gaps", default=None)
    p_merge.add_argument("--baseline-json", default=None)
    p_merge.add_argument("--markdown-out", default=None)
    p_merge.add_argument("--json-out", default=None)
    p_merge.add_argument("--save-baseline", default=None)
    p_merge.add_argument("--update-baseline", default=None)
    p_merge.add_argument(
        "--gate",
        action="store_true",
        help=(
            "As for 'harness run', and also fail when the reports repeat a "
            "shard or a case. The cases of a shard that sent no report are "
            "reported 'untested' and the gate judges the rest "
            "(#640)."
        ),
    )
    p_merge.add_argument(
        "--stale-gap-status",
        type=int,
        default=1,
        help=(
            "Exit status when the gate's only finding is declared gaps that "
            "now pass (default 1). The nightly campaign uses 3 to ask for a "
            "rebaseline instead of raising the regression alert "
            "(#682)."
        ),
    )
    return parser


def _resolve_artifact_ref_roots(
    base_dir: pathlib.Path | None,
    artifacts_ref_dir: str | None,
) -> list[pathlib.Path]:
    candidates: list[pathlib.Path] = []
    explicit = artifacts_ref_dir or os.environ.get("SPYRES_ARTIFACTS_DIR", "")
    if explicit.strip():
        candidates.append(pathlib.Path(explicit.strip()).expanduser())
    if base_dir is not None:
        candidates.append(base_dir)
    candidates.append(case_manifest.repo_root())
    try:
        candidates.append(fetch.resolve_mesa_artifacts_dir())
    except FileNotFoundError:
        pass
    try:
        candidates.append(fetch.resolve_mesa_histories_dir())
    except FileNotFoundError:
        pass
    candidates.append(
        case_manifest.repo_root()
        / "benchmarks"
        / "history_harness"
        / "reference_artifacts"
    )
    roots: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for cand in candidates:
        resolved = cand.resolve()
        if resolved not in seen:
            seen.add(resolved)
            roots.append(cand)
    return roots


def _dir_has_artifact_references(root: pathlib.Path) -> bool:
    if not root.is_dir():
        return False
    if (root / "PROVENANCE.json").is_file():
        return True
    if (root / "runs").is_dir():
        return True
    return any((root / suite).is_dir() for suite in case_manifest.VALID_SUITES)


def _validate_artifact_ref_roots(
    base_dir: pathlib.Path | None,
    artifacts_ref_dir: str | None,
    *,
    flag: str = "--compare-artifacts",
) -> str:
    """Return an error string if artifact checks have no valid root."""
    explicit = (
        artifacts_ref_dir or os.environ.get("SPYRES_ARTIFACTS_DIR", "")
    ).strip()
    if explicit:
        explicit_path = pathlib.Path(explicit).expanduser()
        if not _dir_has_artifact_references(explicit_path):
            return (
                f"{flag}: artifact reference directory "
                f"{explicit_path} does not exist or contains no "
                "PROVENANCE.json or reference suite directories"
            )
        return ""
    if base_dir is not None and _dir_has_artifact_references(base_dir):
        return ""
    try:
        artifacts_dir = fetch.resolve_mesa_artifacts_dir()
    except FileNotFoundError:
        artifacts_dir = pathlib.Path(
            "~/.cache/spyres/mesa_artifacts"
        ).expanduser()
    if _dir_has_artifact_references(artifacts_dir):
        return ""
    return (
        f"{flag}: no artifact reference bundle found at "
        f"{artifacts_dir} (set --artifacts-ref-dir / SPYRES_ARTIFACTS_DIR "
        "or run 'spyres data fetch --bundle mesa_artifacts')"
    )


def _execute_one_entry(
    entry: case_manifest.CaseManifestEntry,
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    work_root: pathlib.Path,
    mesa_dir: str | None,
    max_steps: int | None,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    base_dir: pathlib.Path | None,
    monitor_factory: (
        Callable[[pathlib.Path], early_stop.RunMonitor | None] | None
    ) = None,
    monitor_interval_sec: float = runner_paths.MONITOR_INTERVAL_SEC,
    enforce_step_counts: bool = False,
    step_cap: int | None = None,
    deadline: float | None = None,
    compare_artifacts: bool = False,
    artifacts_ref_dir: str | None = None,
    strict_headers: bool = False,
    via_config: bool = False,
    rust_extras: bool = False,
    rust_extras_bin: str | None = None,
    full_stages: bool = False,
) -> _verdict_types.CaseHarnessRecord:
    if deadline is not None:
        # The deadline (monotonic seconds) bounds the whole run: a case that
        # starts after it is untested, one that starts before it gets the
        # time that is left as its wall-clock limit (#640).
        left = deadline - time.monotonic()
        if left <= 0.0:
            return _cli_common._untested_record(entry, gaps, base_dir)
        timeout_sec = left if timeout_sec is None else min(timeout_sec, left)
    case_dir = runner_paths.resolve_case_dir(
        entry.suite, entry.case, mesa_dir=mesa_dir
    )
    out_dir = work_root / entry.suite / entry.case
    eff_extras_factory = extras_factory or entry.extras_factory or None
    if entry.artifact is not None:
        # A file left by an earlier run must not stand in for this run's.
        (case_dir / entry.artifact.file).unlink(missing_ok=True)
        (out_dir / entry.artifact.file).unlink(missing_ok=True)
    outcome = harness_runner.run_case_with_diagnostic(
        entry.suite,
        case_dir,
        out_dir,
        max_steps=max_steps,
        skip_optional=not full_stages,
        respect_intervals=True,
        keep_artifacts=compare_artifacts,
        numerics_mode=numerics_mode,
        allow_unsupported_controls=allow_unsupported_controls,
        extras_factory=eff_extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        monitor=monitor_factory(case_dir) if monitor_factory else None,
        monitor_interval_sec=monitor_interval_sec,
        step_cap=step_cap,
        deadline=deadline,
        rates_cache=entry.reference_rates_cache,
        via_config=via_config,
        mesa_dir=mesa_dir,
        rust_extras=rust_extras,
        rust_extras_bin=rust_extras_bin,
    )
    arts_comp = (
        declared_artifacts.compare_case_artifacts(
            entry.suite,
            entry.case,
            _resolve_artifact_ref_roots(base_dir, artifacts_ref_dir),
            out_dir,
            ignored_header_keys=(
                () if strict_headers else DEFAULT_IGNORED_HEADER_KEYS
            ),
            masks=artifact_masks.load_artifact_masks(
                artifact_masks.default_masks_path(case_manifest.repo_root())
            ),
        )
        if compare_artifacts
        else None
    )
    return _case_verdict.evaluate_case_record(
        entry,
        gaps,
        outcome,
        max_steps=max_steps,
        root_dir=base_dir,
        enforce_step_counts=enforce_step_counts,
        artifact_comparison=_compare_run_artifact(
            entry, outcome, [case_dir, out_dir], base_dir
        ),
        artifacts_comparison=arts_comp,
        enforce_artifacts=compare_artifacts,
        respect_intervals=True,
        full_stages=full_stages,
    )


def _compare_run_artifact(
    entry: case_manifest.CaseManifestEntry,
    outcome: _verdict_types.TraceRunOutcome,
    run_dirs: list[pathlib.Path],
    base_dir: pathlib.Path | None,
) -> artifact_compare.ArtifactComparison | None:
    """Compare the run's artifact with its `MESA` reference (``#606``).

    Returns ``None`` when the case declares no artifact. A run that did not
    finish (status other than ``ok``) is compared too, so a partial file is
    reported as differing rather than ignored.
    """
    if entry.artifact is None:
        return None
    roots = [case_manifest.repo_root()]
    if base_dir is not None:
        roots.insert(0, base_dir)
    root = next(
        (r for r in roots if (r / entry.artifact.reference).is_file()),
        roots[-1],
    )
    return artifact_compare.compare_files(
        entry.artifact, root, run_dirs, run_stdout=outcome.stdout_text
    )


def _run_entry_photo_restart(
    entry: case_manifest.CaseManifestEntry,
    directive: photo_restart.RestartDirective | None,
    work_root: pathlib.Path,
    mesa_dir: str | None,
    *,
    max_steps: int | None,
    numerics_mode: str,
    allow_unsupported_controls: bool,
    extras_factory: str | None,
    timeout_sec: float | None,
    max_rss_gb: float | None,
    base_dir: pathlib.Path | None,
    ref_roots: list[pathlib.Path],
    artifacts_comparison: Any = None,
    expected_stage_final_model: int | None = None,
    via_config: bool = False,
) -> photo_restart.RestartCheck:
    case_dir = runner_paths.resolve_case_dir(
        entry.suite, entry.case, mesa_dir=mesa_dir
    )
    out_dir = work_root / entry.suite / entry.case / "photo_restart"
    case_cold_nets = work_root / entry.suite / entry.case / "nets"
    cold_nets_dir = case_cold_nets if case_cold_nets.is_dir() else None
    eff_extras_factory = extras_factory or entry.extras_factory or None
    full_history = (
        _reference_paths.resolve_reference_history_path(
            entry.reference_path, root_dir=base_dir
        )
        if entry.reference_path
        else None
    )
    return harness_runner.run_photo_restart_case(
        entry.suite,
        case_dir,
        out_dir,
        directive=directive,
        ref_roots=ref_roots,
        full_history_path=full_history,
        max_steps=max_steps,
        respect_intervals=True,
        numerics_mode=numerics_mode,
        allow_unsupported_controls=allow_unsupported_controls,
        extras_factory=eff_extras_factory,
        timeout_sec=timeout_sec,
        max_rss_gb=max_rss_gb,
        reference_status=entry.reference_status,
        required_termination=entry.required_termination,
        expected_stage_final_model=expected_stage_final_model,
        artifacts_comparison=artifacts_comparison,
        base_dir=base_dir,
        cold_nets_dir=cold_nets_dir,
        via_config=via_config,
        mesa_dir=mesa_dir,
    )


def _with_photo_restart(
    records: list[_verdict_types.CaseHarnessRecord],
    mesa_dir: str | None,
    *,
    work_root: pathlib.Path | None = None,
    manifest_by_key: dict[tuple[str, str], case_manifest.CaseManifestEntry]
    | None = None,
    base_dir: pathlib.Path | None = None,
    artifacts_ref_dir: str | None = None,
    max_steps: int | None = None,
    numerics_mode: str = "strict",
    allow_unsupported_controls: bool = False,
    extras_factory: str | None = None,
    via_config: bool = False,
    ns: argparse.Namespace | None = None,
) -> list[_verdict_types.CaseHarnessRecord]:
    """Attach each executed case's photo-restart check result."""
    root = runner_paths.resolve_mesa_test_root(mesa_dir)
    by_suite = {
        suite: photo_restart.load_restart_directives(root, suite)
        for suite in {r.suite for r in records}
    }
    if work_root is None:
        return [
            dataclasses.replace(
                r,
                photo_restart=photo_restart.check_status(
                    by_suite[r.suite].get(r.case)
                ),
            )
            if r.executed
            else r
            for r in records
        ]

    ref_roots = _resolve_artifact_ref_roots(base_dir, artifacts_ref_dir)
    stage_table = _cli_common._mesa_stage_steps()
    out: list[_verdict_types.CaseHarnessRecord] = []
    for r in records:
        if not r.executed:
            out.append(r)
            continue
        directive = by_suite[r.suite].get(r.case)
        entry = (
            manifest_by_key.get((r.suite, r.case)) if manifest_by_key else None
        )
        if entry is None:
            out.append(
                dataclasses.replace(
                    r, photo_restart=photo_restart.check_status(directive)
                )
            )
            continue
        timeout_sec = _cli_common._case_timeout(ns, entry) if ns else None
        max_rss = _cli_common._report_raised_ceiling(ns, entry) if ns else None
        mesa_stages = stage_table.get(entry.key, ())
        expected_final = mesa_stages[-1] if mesa_stages else None
        chk = _run_entry_photo_restart(
            entry,
            directive,
            work_root,
            mesa_dir,
            max_steps=max_steps,
            numerics_mode=numerics_mode,
            allow_unsupported_controls=allow_unsupported_controls,
            extras_factory=extras_factory,
            timeout_sec=timeout_sec,
            max_rss_gb=max_rss,
            base_dir=base_dir,
            ref_roots=ref_roots,
            artifacts_comparison=r.artifacts_comparison,
            expected_stage_final_model=expected_final,
            via_config=via_config,
        )
        out.append(dataclasses.replace(r, photo_restart=chk))
    return out


def _append_progress(
    work_root: pathlib.Path, rec: _verdict_types.CaseHarnessRecord
) -> None:
    """Append one finished case to ``<work_root>/progress.jsonl``.

    The case table is written only when every case has finished. This file
    keeps each result as it arrives, so a run that is cancelled part way
    (for example by a CI time limit) still leaves what it measured.
    """
    line = json.dumps(report_json.record_to_dict(rec), allow_nan=False)
    with (work_root / "progress.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _case_rss_cap(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> float | None:
    """Return the resident-memory ceiling (``GB``) of one case.

    Under ``--case-rss-ceilings`` a case whose manifest ``max_rss_gb`` is
    above the run's ``--max-rss-gb`` gets its own ceiling. Every other case,
    and every case without the flag, keeps the run's. A run without a
    ceiling stays without one.
    """
    run_cap: float | None = ns.max_rss_gb
    if (
        run_cap is None
        or entry.max_rss_gb is None
        or not getattr(ns, "case_rss_ceilings", False)
    ):
        return run_cap
    return max(run_cap, entry.max_rss_gb)


def _runs_alone(
    ns: argparse.Namespace, entry: case_manifest.CaseManifestEntry
) -> bool:
    """Return whether a case runs with no other case at the same time.

    That is, under ``--case-rss-ceilings``, a case whose manifest
    ``max_rss_gb`` is above the run's ``--max-rss-gb`` (or that declares one
    when the run has none): two such cases, or one beside the others, could
    exhaust the host's memory.
    """
    if entry.max_rss_gb is None or not getattr(ns, "case_rss_ceilings", False):
        return False
    return ns.max_rss_gb is None or entry.max_rss_gb > ns.max_rss_gb


def _run_with_worker_pool(
    selected: list[case_manifest.CaseManifestEntry],
    work_root: pathlib.Path,
    ns: argparse.Namespace,
    worker: Callable[
        [case_manifest.CaseManifestEntry], _verdict_types.CaseHarnessRecord
    ],
) -> list[_verdict_types.CaseHarnessRecord]:
    jobs = max(1, int(ns.jobs))
    done: dict[int, _verdict_types.CaseHarnessRecord] = {}

    def finish(idx: int, rec: _verdict_types.CaseHarnessRecord) -> None:
        done[idx] = rec
        if rec.executed:
            _append_progress(work_root, rec)
        print(
            report_inventory.format_harness_progress_line(
                len(done), len(selected), rec
            ),
            flush=True,
        )

    alone = [
        idx
        for idx, entry in enumerate(selected)
        if jobs == 1 or _runs_alone(ns, entry)
    ]
    for idx in alone:
        finish(idx, worker(selected[idx]))
    shared = [idx for idx in range(len(selected)) if idx not in done]
    if shared:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
            fut_to_idx = {pool.submit(worker, selected[i]): i for i in shared}
            for fut in concurrent.futures.as_completed(fut_to_idx):
                finish(fut_to_idx[fut], fut.result())
    return [done[i] for i in range(len(selected))]


def _photo_restart_only_record(
    entry: case_manifest.CaseManifestEntry,
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    chk: photo_restart.RestartCheck,
    max_rss: float | None,
    *,
    base_dir: pathlib.Path | None = None,
    numerics_mode: str = "strict",
) -> _verdict_types.CaseHarnessRecord:
    """Attach ``chk`` to an unexecuted inventory record without mutating
    main verdicts, stale-gap flags, or baseline metrics.
    """
    base_rec = _case_verdict.evaluate_case_record(
        entry, gaps, None, root_dir=base_dir, respect_intervals=True
    )
    return dataclasses.replace(
        base_rec,
        photo_restart=chk,
        max_rss_gb=max_rss,
        numerics_mode=numerics_mode,
    )


def _run_photo_restart_only_entries(
    selected: list[case_manifest.CaseManifestEntry],
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    work_root: pathlib.Path,
    ns: argparse.Namespace,
    base_dir: pathlib.Path | None,
    *,
    base_artifacts_by_key: dict[tuple[str, str], Any] | None = None,
) -> list[_verdict_types.CaseHarnessRecord]:
    root = runner_paths.resolve_mesa_test_root(ns.mesa_dir)
    by_suite = {
        suite: photo_restart.load_restart_directives(root, suite)
        for suite in {e.suite for e in selected}
    }
    ref_roots = _resolve_artifact_ref_roots(
        base_dir, getattr(ns, "artifacts_ref_dir", None)
    )
    stage_table = _cli_common._mesa_stage_steps()

    def run_one(
        entry: case_manifest.CaseManifestEntry,
    ) -> _verdict_types.CaseHarnessRecord:
        cap = _cli_common._report_raised_ceiling(ns, entry)
        mesa_stages = stage_table.get(entry.key, ())
        expected_final = mesa_stages[-1] if mesa_stages else None
        base_arts = (
            base_artifacts_by_key.get(entry.key)
            if base_artifacts_by_key is not None
            else None
        )
        chk = _run_entry_photo_restart(
            entry,
            by_suite[entry.suite].get(entry.case),
            work_root,
            ns.mesa_dir,
            max_steps=getattr(ns, "prefix_caps", {}).get(
                entry.key, ns.max_steps
            ),
            numerics_mode=ns.numerics_mode,
            allow_unsupported_controls=bool(ns.allow_unsupported_controls),
            extras_factory=ns.extras_factory,
            timeout_sec=_cli_common._case_timeout(ns, entry),
            max_rss_gb=cap,
            base_dir=base_dir,
            ref_roots=ref_roots,
            artifacts_comparison=base_arts,
            expected_stage_final_model=expected_final,
            via_config=bool(getattr(ns, "via_config", False)),
        )
        return _photo_restart_only_record(
            entry,
            gaps,
            chk,
            cap,
            base_dir=base_dir,
            numerics_mode=ns.numerics_mode,
        )

    return _run_with_worker_pool(selected, work_root, ns, run_one)


def _run_selected_entries(
    selected: list[case_manifest.CaseManifestEntry],
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    work_root: pathlib.Path,
    ns: argparse.Namespace,
    base_dir: pathlib.Path | None,
) -> list[_verdict_types.CaseHarnessRecord]:
    """Run the selected cases and return their records in selection order.

    With ``--jobs 1`` the cases run one after another in selection order.
    Otherwise the cases that must run alone (:func:`_runs_alone`) run first,
    one after another, and the rest then share ``--jobs`` workers.
    """
    deadline = (
        time.monotonic() + float(ns.deadline_sec)
        if getattr(ns, "deadline_sec", None) is not None
        else None
    )

    def run(
        entry: case_manifest.CaseManifestEntry,
    ) -> _verdict_types.CaseHarnessRecord:
        cap = _cli_common._report_raised_ceiling(ns, entry)
        rec = _execute_one_entry(
            entry,
            gaps,
            work_root,
            ns.mesa_dir,
            getattr(ns, "prefix_caps", {}).get(entry.key, ns.max_steps),
            ns.numerics_mode,
            bool(ns.allow_unsupported_controls),
            ns.extras_factory,
            _cli_common._case_timeout(ns, entry),
            cap,
            base_dir,
            _cli_common._monitor_factory(ns, entry),
            ns.early_stop_interval_sec,
            bool(ns.enforce_step_counts),
            _cli_common._step_cap(ns, entry),
            deadline,
            bool(getattr(ns, "compare_artifacts", False)),
            getattr(ns, "artifacts_ref_dir", None),
            bool(getattr(ns, "strict_headers", False)),
            bool(getattr(ns, "via_config", False)),
            bool(getattr(ns, "rust_extras", False)),
            getattr(ns, "rust_extras_bin", None),
            bool(getattr(ns, "full_stages", False)),
        )
        return dataclasses.replace(rec, max_rss_gb=cap)

    return _run_with_worker_pool(selected, work_root, ns, run)


def harness_main(argv: list[str] | None = None) -> int:
    """Execute ``spyres harness table|run|merge``.

    Args:
        argv: CLI arguments following ``spyres harness``.

    Returns:
        Exit status (``0`` on success, ``1`` on check mismatch or gate failure).
    """
    cli_args = list(sys.argv[1:] if argv is None else argv)
    ns = _build_harness_parser().parse_args(cli_args)
    if ns.subcommand == "table":
        return _cli_merge._handle_table_subcommand(ns)
    if ns.subcommand == "merge":
        return _cli_merge._handle_merge_subcommand(ns)
    eff_mode = runner_paths.resolve_effective_numerics_mode(ns.numerics_mode)
    ns.numerics_mode = eff_mode
    pr_refusal = _cli_common._photo_restart_only_refusal(ns)
    if pr_refusal:
        print(pr_refusal, file=sys.stderr)
        return 1
    if ns.rust_extras_bin and not ns.rust_extras:
        print(
            "--rust-extras-bin requires --rust-extras",
            file=sys.stderr,
        )
        return 1
    if ns.rust_extras and ns.via_config:
        print(
            "--via-config cannot be combined with --rust-extras",
            file=sys.stderr,
        )
        return 1
    if ns.rust_extras and (ns.photo_restart_check or ns.photo_restart_only):
        print(
            "--rust-extras cannot be combined with --photo-restart-check "
            "or --photo-restart-only",
            file=sys.stderr,
        )
        return 1
    if ns.gate and eff_mode != "strict":
        print(
            "--gate requires strict numerics mode "
            "(#165: only strict mode is judged against MESA)",
            file=sys.stderr,
        )
        return 1
    if ns.short_budget_sec is not None:
        if ns.short_budget_sec >= ns.timeout_sec:
            print(
                "--short-budget-sec must be shorter than --timeout-sec",
                file=sys.stderr,
            )
            return 1
        if ns.save_baseline:
            print(
                "--save-baseline records full-budget runs; it cannot be "
                "combined with --short-budget-sec",
                file=sys.stderr,
            )
            return 1

    refusal = _cli_common._early_stop_refusal(ns)
    if refusal:
        print(refusal, file=sys.stderr)
        return 1
    if ns.case_budgets is not None and (
        ns.budget_from_baseline or ns.short_budget_sec is not None
    ):
        print(
            "--case-budgets cannot be combined with --budget-from-baseline "
            "or --short-budget-sec",
            file=sys.stderr,
        )
        return 1
    if ns.budget_from_baseline and ns.short_budget_sec is not None:
        print(
            "--budget-from-baseline replaces --short-budget-sec; give one",
            file=sys.stderr,
        )
        return 1
    if ns.budget_from_baseline and ns.save_baseline:
        print(
            "--save-baseline records full-budget runs; it cannot be "
            "combined with --budget-from-baseline",
            file=sys.stderr,
        )
        return 1
    if ns.step_cap_factor is not None:
        if ns.step_cap_factor <= 1.0:
            print("--step-cap-factor must exceed 1", file=sys.stderr)
            return 1
        if (
            ns.case_budgets is not None
            or ns.budget_from_baseline
            or ns.short_budget_sec is not None
            or ns.mesa_step_factor is not None
        ):
            print(
                "--step-cap-factor replaces the per-case wall-time budgets "
                "(#640); it cannot be combined with --case-budgets, "
                "--budget-from-baseline, --short-budget-sec or "
                "--mesa-step-factor",
                file=sys.stderr,
            )
            return 1

    if not ns.list_bundles:
        print(
            f"[harness] upstream reference: "
            f"{fetch.load_upstream_reference().summary_line()}",
            flush=True,
        )
    manifest = case_manifest.load_case_manifest(ns.manifest)
    gaps = case_manifest.load_known_gaps(ns.known_gaps)
    base_records = _cli_common._baseline_records(ns)
    projected: dict[tuple[str, str], float] = {}
    if ns.prefix_sec is not None and (
        ns.max_steps is not None
        or ns.step_cap_factor is not None
        or ns.update_baseline
        or ns.save_baseline
    ):
        print(
            "--prefix-sec cannot be combined with --max-steps, "
            "--step-cap-factor, --update-baseline or --save-baseline",
            file=sys.stderr,
        )
        return 1
    if ns.preset == "canary-prefix" and ns.prefix_sec is None:
        print("--preset canary-prefix needs --prefix-sec", file=sys.stderr)
        return 1
    if ns.preset in ("canary", "canary-prefix") or ns.prefix_sec is not None:
        projected = case_budgets.load_projected_times(
            case_budgets.default_path()
            if ns.case_budgets is None
            else ns.case_budgets
        )
    eligible_keys = (
        harness_budgets.canary_candidate_keys(base_records)
        if ns.preset in ("canary", "canary-prefix")
        else harness_budgets.passing_keys(base_records)
    )
    selected = _cli_common._select_entries(
        manifest,
        ns.preset,
        ns.cases,
        eligible_keys,
        projected,
        float(ns.canary_max_sec),
    )
    if ns.case_budgets is not None:
        try:
            ns.case_budget_table = case_budgets.load_case_budgets(
                ns.case_budgets
            )
        except (ValueError, OSError) as exc:
            print(f"cannot read --case-budgets: {exc}", file=sys.stderr)
            return 1
    shard_plan: list[list[str]] | None = None
    if ns.shard is not None:
        try:
            plan = _cli_common._shard_plan(ns, selected)
        except (ValueError, OSError) as exc:
            print(f"cannot plan shards: {exc}", file=sys.stderr)
            return 1
        shard_plan = [
            [_cli_common._label(e.key) for e in part] for part in plan
        ]
        selected = plan[ns.shard[0] - 1]
        if not ns.list_bundles:
            print(
                f"[harness] shard {ns.shard[0]}/{ns.shard[1]}: "
                f"{len(selected)} cases",
                flush=True,
            )
    ns.prefix_caps = {}
    if ns.prefix_sec is not None:
        try:
            ns.prefix_caps = _cli_common.prefix_caps(
                selected,
                projected,
                float(ns.prefix_sec),
                {(r.suite, r.case): r.steps for r in base_records},
            )
        except ValueError as exc:
            print(f"cannot plan prefix runs: {exc}", file=sys.stderr)
            return 1
    if ns.list_bundles:
        bundle_names = {n for e in selected for n in e.data_bundles}
        if getattr(ns, "full_stages", False):
            bundle_names.update(
                e.full_chain_bundle for e in selected if e.full_chain_bundle
            )
        for name in sorted(bundle_names):
            print(name)
        return 0
    ns.short_budget_keys = _cli_common._short_budget_keys(ns, selected)
    try:
        ns.budgets = _cli_common._case_budgets(ns, selected, base_records)
    except (ValueError, OSError) as exc:
        print(f"cannot derive per-case budgets: {exc}", file=sys.stderr)
        return 1
    ns.budgeted_keys = frozenset(
        k for k, b in ns.budgets.items() if b.from_baseline
    )
    if ns.short_budget_keys:
        print(
            f"[harness] {len(ns.short_budget_keys)} cases whose baseline run "
            f"ended on the time budget get {ns.short_budget_sec:g} s: "
            + ", ".join(
                _cli_common._label(k) for k in sorted(ns.short_budget_keys)
            ),
            flush=True,
        )
    if ns.rust_extras and not ns.list_bundles:
        from spyres.testing.harness import rust_extras_runner

        try:
            rx_bin = rust_extras_runner.resolve_rust_extras_binary(
                ns.rust_extras_bin
            )
            rust_extras_runner.query_linked_handlers(rx_bin)
        except rust_extras_runner.RustExtrasDispatchError as exc:
            print(str(exc), file=sys.stderr)
            return 1
    base_dir = pathlib.Path(ns.manifest).parent if ns.manifest else None
    if ns.compare_artifacts or ns.photo_restart_check or ns.photo_restart_only:
        flag = (
            "--photo-restart-only"
            if ns.photo_restart_only
            else (
                "--photo-restart-check"
                if ns.photo_restart_check and not ns.compare_artifacts
                else "--compare-artifacts"
            )
        )
        art_err = _validate_artifact_ref_roots(
            base_dir, ns.artifacts_ref_dir, flag=flag
        )
        if art_err:
            print(art_err, file=sys.stderr)
            return 1

    fig_links: dict[tuple[str, str], str] | None = None
    with contextlib.ExitStack() as stack:
        if ns.work_dir is None:
            tmp_dir = stack.enter_context(
                tempfile.TemporaryDirectory(prefix="spyres_harness_")
            )
            work_root = pathlib.Path(tmp_dir)
        else:
            work_root = pathlib.Path(ns.work_dir)
            work_root.mkdir(parents=True, exist_ok=True)
        if ns.photo_restart_only:
            base_artifacts_by_key = {
                (b.suite, b.case): b.artifacts_comparison
                for b in base_records
                if b.artifacts_comparison is not None
            }
            records = _run_photo_restart_only_entries(
                selected,
                gaps,
                work_root,
                ns,
                base_dir,
                base_artifacts_by_key=base_artifacts_by_key,
            )
        else:
            records = _run_selected_entries(
                selected, gaps, work_root, ns, base_dir
            )
            if ns.photo_restart_check:
                manifest_by_key = {e.key: e for e in selected}
                records = _with_photo_restart(
                    records,
                    ns.mesa_dir,
                    work_root=work_root,
                    manifest_by_key=manifest_by_key,
                    base_dir=base_dir,
                    artifacts_ref_dir=getattr(ns, "artifacts_ref_dir", None),
                    max_steps=ns.max_steps,
                    numerics_mode=ns.numerics_mode,
                    allow_unsupported_controls=bool(
                        ns.allow_unsupported_controls
                    ),
                    extras_factory=ns.extras_factory,
                    via_config=bool(getattr(ns, "via_config", False)),
                    ns=ns,
                )

        if ns.figures_dir is not None and not ns.photo_restart_only:
            fig_links = _cli_common._render_harness_figures(
                manifest,
                records,
                work_root,
                ns.figures_dir,
                manifest_path=ns.manifest,
                markdown_out=ns.markdown_out,
                numerics_mode=ns.numerics_mode,
                max_steps=ns.max_steps,
            )

    run_info: dict[str, Any] = {
        "numerics_mode": ns.numerics_mode,
        "max_steps": ns.max_steps,
        "prefix_sec": ns.prefix_sec,
        "prefix_caps": {
            _cli_common._label(k): v for k, v in sorted(ns.prefix_caps.items())
        },
        "allow_unsupported_controls": bool(ns.allow_unsupported_controls),
        "via_config": bool(getattr(ns, "via_config", False)),
        "timeout_sec": ns.timeout_sec,
        "short_budget_sec": ns.short_budget_sec,
        "max_rss_gb": ns.max_rss_gb,
        "shard": list(ns.shard) if ns.shard is not None else None,
        "short_budget_cases": [
            _cli_common._label(k) for k in sorted(ns.short_budget_keys)
        ],
        "selected_cases": [_cli_common._label(e.key) for e in selected],
        "budget_from_baseline": (
            {
                "factor": ns.budget_factor,
                "floor_sec": ns.budget_floor_sec,
                "wall_times_json": ns.wall_times_json is not None,
            }
            if ns.budget_from_baseline
            else None
        ),
        "case_budgets": (
            pathlib.Path(ns.case_budgets).name
            if ns.case_budgets is not None
            else None
        ),
        "mesa_step_factor": ns.mesa_step_factor,
        "early_stop_on_divergence": bool(ns.early_stop_on_divergence),
        "enforce_step_counts": bool(ns.enforce_step_counts),
        "compare_artifacts": bool(getattr(ns, "compare_artifacts", False)),
        "photo_restart_check": bool(getattr(ns, "photo_restart_check", False)),
        "photo_restart_only": bool(getattr(ns, "photo_restart_only", False)),
        "strict_headers": bool(getattr(ns, "strict_headers", False)),
        "stop_on_excess_steps": (
            [ns.step_margin_abs, ns.step_margin_frac]
            if ns.stop_on_excess_steps
            else None
        ),
        "budgeted_cases": [
            _cli_common._label(k) for k in sorted(ns.budgeted_keys)
        ],
        "step_cap_factor": ns.step_cap_factor,
        "no_reference_timeout_sec": (
            ns.no_reference_timeout_sec
            if ns.step_cap_factor is not None
            else None
        ),
        "rust_extras": bool(getattr(ns, "rust_extras", False)),
        "full_stages": bool(getattr(ns, "full_stages", False)),
        "deadline_sec": ns.deadline_sec,
        "shard_plan": shard_plan,
        "untested_cases": [
            _cli_common._label((r.suite, r.case))
            for r in records
            if r.verdict == _cli_common.UNTESTED
        ],
    }
    status = _cli_common._report_and_gate(
        ns,
        manifest,
        gaps,
        records,
        run_info,
        short_keys=ns.short_budget_keys,
        fig_links=fig_links,
    )
    if ns.prefix_caps:
        failures = _cli_common.prefix_failures(records, ns.prefix_caps)
        print(
            f"[harness] prefix canary: {len(ns.prefix_caps) - len(failures)} "
            f"of {len(ns.prefix_caps)} prefixes bit-identical to MESA",
            flush=True,
        )
        for msg in failures:
            print(f"[harness] prefix canary FAIL {msg}", flush=True)
        if failures:
            return 1
    if ns.photo_restart_check or ns.photo_restart_only:
        pr_rows = [r for r in records if r.photo_restart is not None]
        pr_checked = [
            r
            for r in pr_rows
            if r.photo_restart is not None
            and (
                r.photo_restart.status in ("pass", "fail")
                or r.photo_restart.status.startswith("diagnostic")
            )
        ]
        pr_pass = [
            r
            for r in pr_checked
            if r.photo_restart is not None and r.photo_restart.status == "pass"
        ]
        pr_diag = [
            r
            for r in pr_checked
            if r.photo_restart is not None
            and r.photo_restart.status.startswith("diagnostic")
        ]
        pr_fail = [
            r
            for r in pr_checked
            if r.photo_restart is not None and r.photo_restart.status == "fail"
        ]
        print(
            f"[harness] photo-restart: {len(pr_pass)}/{len(pr_checked)} "
            f"restarted cases passed "
            f"({len(pr_diag)} diagnostic, {len(pr_fail)} failed)",
            flush=True,
        )
        for r in pr_checked:
            assert r.photo_restart is not None
            line = photo_restart.format_photo_restart_log_line(
                r.suite, r.case, r.photo_restart
            )
            print(f"[harness] photo-restart {line}", flush=True)
        for r in pr_fail:
            assert r.photo_restart is not None
            print(
                f"[harness] photo-restart FAIL {r.suite}/{r.case}: "
                f"{r.photo_restart.reason}",
                flush=True,
            )
        if pr_fail and (ns.photo_restart_only or ns.gate):
            return 1
    return status


if __name__ == "__main__":
    raise SystemExit(harness_main())
