# SPDX-License-Identifier: GPL-3.0-or-later
"""Known-gaps gate evaluation, harness report checks, and CLI entrypoint."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.harness import case_manifest, gap_markers


def parse_cargo_test_outcomes(log_text: str) -> dict[str, str]:
    """Parse ``test <name> ... ok|FAILED|ignored`` lines from Cargo logs.

    Returns:
        Mapping from short test function name (stripping module path prefix) to
        its reported outcome (``ok``, ``FAILED``, or ``ignored``).
    """
    outcomes: dict[str, str] = {}
    for raw_line in log_text.splitlines():
        match = gap_markers._CARGO_OUTCOME_RE.match(raw_line.strip())
        if match is not None:
            short_name = match.group(1).rsplit("::", maxsplit=1)[-1]
            outcomes[short_name] = match.group(2)
    return outcomes


def _collect_marker_mismatches(
    declared: Sequence[gap_markers.DeclaredTestGap],
    discovered: Sequence[gap_markers.DiscoveredMarker],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Compute undeclared, stale, unlinked, and issue-mismatch diagnostics."""
    declared_by_key = {gap.key: gap for gap in declared}
    discovered_by_key = {m.key: m for m in discovered}
    undeclared = sorted(
        f"{m.kind}:{m.file}:{m.line}:{m.test_name}"
        for m in discovered
        if m.key not in declared_by_key
    )
    stale = sorted(
        f"{g.kind}:{g.file}::{g.test_name} ({g.issue})"
        for g in declared
        if g.key not in discovered_by_key
    )
    unlinked = sorted(
        f"{m.kind}:{m.file}:{m.line}:{m.test_name}"
        for m in discovered
        if not m.issues
    )
    issue_mismatches = sorted(
        f"{gap.file}::{gap.test_name}: declared {gap.issue} not in "
        f"source marker issues {marker.issues}"
        for key, gap in declared_by_key.items()
        if (marker := discovered_by_key.get(key)) is not None
        and gap.issue not in marker.issues
    )
    return undeclared, stale, unlinked, issue_mismatches


def _check_issue_states(
    root: pathlib.Path,
    declared: Sequence[gap_markers.DeclaredTestGap],
    history_gaps_path: pathlib.Path,
    *,
    fetch_github_api: bool,
) -> tuple[list[str], list[str], list[str]]:
    """Verify every cited test-gap and history-gap issue is open."""
    history_gaps: dict[tuple[str, str], case_manifest.KnownGapSpec] = {}
    referenced_nums: list[int] = [int(g.issue[1:]) for g in declared]
    if history_gaps_path.is_file():
        history_gaps = case_manifest.load_known_gaps(history_gaps_path)
        for hg in history_gaps.values():
            referenced_nums.append(int(hg.issue[1:]))
            if hg.cluster_issue:
                referenced_nums.append(int(hg.cluster_issue[1:]))

    issue_states = gap_markers.load_issue_states(
        root,
        extra_issue_numbers=referenced_nums,
        fetch_github_api=fetch_github_api,
    )
    closed: list[str] = []
    unknown: list[str] = []
    for gap in declared:
        state = issue_states.get(int(gap.issue[1:]))
        loc = f"{gap.file}::{gap.test_name} ({gap.issue})"
        if state is None:
            unknown.append(loc)
        elif state != "open":
            closed.append(f"{loc} is {state}")

    history_violations: list[str] = []
    for (suite, case), hg in sorted(history_gaps.items()):
        for role, tag in (("issue", hg.issue), ("cluster", hg.cluster_issue)):
            if not tag:
                continue
            state = issue_states.get(int(tag[1:]))
            prefix = f"{suite}/{case} ({tag})"
            suffix = "" if role == "issue" else f" [{role}]"
            if state is None:
                history_violations.append(
                    f"{prefix}: issue missing from snapshot{suffix}"
                )
            elif state != "open":
                history_violations.append(f"{prefix}: issue is {state}{suffix}")
    return sorted(closed), sorted(unknown), sorted(history_violations)


def _evaluate_cargo_ignored_logs(
    declared: Sequence[gap_markers.DeclaredTestGap],
    cargo_ignored_logs: Sequence[pathlib.Path],
    *,
    require_all_executed: bool,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Validate ``cargo test -- --ignored`` logs against declared gaps."""
    if not cargo_ignored_logs and not require_all_executed:
        return [], [], [], []
    merged_outcomes: dict[str, str] = {}
    for log_path in cargo_ignored_logs:
        merged_outcomes.update(
            parse_cargo_test_outcomes(log_path.read_text(encoding="utf-8"))
        )
    rust_by_name = {g.test_name: g for g in declared if g.kind == "rust_ignore"}
    unexpected_passes: list[str] = []
    unexpected_failures: list[str] = []
    undeclared_runs: list[str] = []
    for test_name, status in sorted(merged_outcomes.items()):
        if status == "ignored":
            continue
        gap_opt = rust_by_name.get(test_name)
        if gap_opt is None:
            undeclared_runs.append(f"{test_name} ({status})")
        elif gap_opt.expect_fail_when_run and status == "ok":
            unexpected_passes.append(
                f"{gap_opt.file}::{test_name} ({gap_opt.issue}) "
                "passed under --ignored [stale_known_gap]"
            )
        elif not gap_opt.expect_fail_when_run and status != "ok":
            unexpected_failures.append(
                f"{gap_opt.file}::{test_name} ({gap_opt.issue}) "
                f"returned {status} under --ignored [unexpected_failure]"
            )

    missing_runs: list[str] = []
    if require_all_executed:
        for test_name, gap in sorted(rust_by_name.items()):
            exec_status = merged_outcomes.get(test_name)
            if exec_status is None or exec_status == "ignored":
                missing_runs.append(
                    f"{gap.file}::{test_name} ({gap.issue}) not executed"
                )
    return (
        sorted(unexpected_passes),
        sorted(unexpected_failures),
        sorted(undeclared_runs),
        sorted(missing_runs),
    )


def _is_exact_zero(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val == 0


def _artifacts_comparison_ok(arts_cmp: Any) -> bool:
    """Return True iff ``artifacts_comparison`` proves byte-identical pass."""
    if not isinstance(arts_cmp, Mapping):
        return False
    return (
        arts_cmp.get("status") == "ok"
        and arts_cmp.get("byte_identical") is True
        and _is_exact_zero(arts_cmp.get("differing_files"))
        and _is_exact_zero(arts_cmp.get("missing_run_files"))
        and _is_exact_zero(arts_cmp.get("extra_run_files"))
    )


def _photo_restart_passed(pr: Any) -> bool:
    """Return True iff ``photo_restart`` proves a clean strict restart."""
    if not isinstance(pr, Mapping):
        return False
    return (
        pr.get("status") == "pass"
        and not pr.get("controls_ignored")
        and pr.get("artifact_verified") is not False
        and pr.get("termination_matches") is not False
    )


def _is_inconclusive_photo_restart_status(status: str) -> bool:
    """Return True for infrastructure/inconclusive photo-restart statuses."""
    low = status.strip().lower()
    return low in ("skipped", "error") or low.startswith(
        ("inconclusive", "skipped (", "error (")
    )


def _photo_restart_ok_for_verdict(
    pr: Mapping[str, Any], *, verdict: str
) -> bool:
    """Return True iff a row's ``photo_restart`` dict satisfies the gate."""
    if _photo_restart_passed(pr):
        return True
    pr_status = str(pr.get("status", "")).strip()
    if pr_status == "not restarted upstream":
        return True
    return pr_status == "no reference yet" and _is_non_acceptance_verdict(
        verdict
    )


def _row_bit_identical(row: Mapping[str, Any]) -> bool | None:
    """Resolve tri-state bit-identity from a harness JSON case row."""
    raw = row.get("bit_identical")
    full_cmp = row.get("full_history_comparison")
    art_cmp = row.get("artifact_comparison")
    if isinstance(raw, bool):
        hist_ok: bool | None = raw
    elif (
        isinstance(full_cmp, Mapping)
        and full_cmp.get("status") != "no_history"
        and isinstance(full_cmp.get("bit_identical"), bool)
    ):
        hist_ok = bool(full_cmp["bit_identical"])
    else:
        hist_ok = None

    if isinstance(art_cmp, Mapping) and isinstance(
        art_cmp.get("byte_identical"), bool
    ):
        art_ok = bool(art_cmp["byte_identical"])
        hist_ok = art_ok if hist_ok is None else (hist_ok and art_ok)

    arts_cmp = row.get("artifacts_comparison")
    if arts_cmp is not None:
        arts_ok = _artifacts_comparison_ok(arts_cmp)
        return arts_ok if hist_ok is None else (hist_ok and arts_ok)
    return hist_ok


def _is_non_acceptance_verdict(verdict: str) -> bool:
    return (
        verdict.startswith("smoke:")
        or verdict.startswith("scaffolding (")
        or verdict
        in (
            "no reference yet",
            "untested",
            "interim reference (within tol)",
        )
    )


def _extract_verdict_issue(verdict: str) -> str | None:
    """Return trailing ``#<issue>`` from a verdict such as ``... (#1)``."""
    match = gap_markers._VERDICT_ISSUE_RE.search(verdict)
    return match.group(1) if match is not None else None


@dataclasses.dataclass
class _HarnessReportBuckets:
    passes: dict[tuple[str, str], str] = dataclasses.field(default_factory=dict)
    history_only_passes: dict[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )
    tol_passes: dict[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )
    declared_gaps: dict[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )
    inconclusive: dict[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )
    undeclared: dict[tuple[str, str], str] = dataclasses.field(
        default_factory=dict
    )
    stale: dict[tuple[str, str], str] = dataclasses.field(default_factory=dict)


def _check_row_photo_restart(
    buckets: _HarnessReportBuckets,
    *,
    key: tuple[str, str],
    label: str,
    verdict: str,
    row: Mapping[str, Any],
    gap: case_manifest.KnownGapSpec | None,
    is_undec_flag: bool,
    require_photo_restart: bool,
    run_pr_check: bool | None,
) -> bool:
    """Validate optional/required ``photo_restart`` on an executed case row.

    Returns ``True`` when this helper already classified the row into a
    failing or declared-gap bucket (skipping downstream pass/stale handling).
    """
    pr_raw = row.get("photo_restart")
    pr = pr_raw if isinstance(pr_raw, Mapping) else None
    pr_status = str(pr.get("status", "")).strip() if pr is not None else ""
    must_have_pr = require_photo_restart or run_pr_check is True

    if pr is None:
        if must_have_pr:
            buckets.undeclared[key] = (
                f"{label} ({verdict} missing photo_restart "
                "[missing_photo_restart])"
            )
            return True
        return False

    if _photo_restart_ok_for_verdict(pr, verdict=verdict):
        return False

    if _is_inconclusive_photo_restart_status(pr_status):
        buckets.inconclusive[key] = (
            f"{label} (photo_restart={pr_status} [inconclusive_photo_restart])"
        )
        return True

    can_excuse_pr = (
        gap is not None
        and gap.gap_kind in ("", "photo_restart")
        and not is_undec_flag
    )
    if can_excuse_pr:
        assert gap is not None
        buckets.declared_gaps[key] = (
            f"{label} (photo_restart={pr_status}, {gap.issue})"
        )
        return True

    buckets.undeclared[key] = (
        f"{label} ({verdict} with photo_restart={pr_status} "
        "[undeclared_photo_restart_failure])"
    )
    return True


def _evaluate_harness_reports(
    history_gaps_path: pathlib.Path,
    harness_report_paths: Sequence[pathlib.Path],
    *,
    require_bit_identical_evidence: bool = False,
    require_non_empty_harness: bool = False,
    require_photo_restart: bool = False,
    min_photo_restarts: int | None = None,
) -> _HarnessReportBuckets:
    """Enforce zero undeclared non-identical cases on harness JSON reports.

    Separates bit-identical ``pass`` rows from ``tolerance pass`` /
    ``tolerance pass (#N)`` rows, keeps ``untested`` rows out of gap
    declarations (``#640``), fails unverified ``inconclusive`` rows,
    and rejects ``unmeasured (pre-strict)`` rows.
    """
    buckets = _HarnessReportBuckets()
    if not harness_report_paths:
        if require_photo_restart:
            buckets.undeclared[("", "__no_harness_reports__")] = (
                "require_photo_restart set without --harness-json "
                "[missing_photo_restart]"
            )
        return buckets
    history_gaps = (
        case_manifest.load_known_gaps(history_gaps_path)
        if history_gaps_path.is_file()
        else {}
    )
    executed_count = 0
    passing_photo_restarts = 0

    for report_path in harness_report_paths:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        raw_summary = payload.get("summary")
        has_pr_summary = isinstance(raw_summary, Mapping) and isinstance(
            raw_summary.get("photo_restart_summary"), Mapping
        )
        if require_photo_restart and not has_pr_summary:
            buckets.undeclared[("", f"__summary__{report_path.name}")] = (
                f"{report_path.name} missing summary.photo_restart_summary "
                "[missing_photo_restart_summary]"
            )
        raw_run = payload.get("run")
        run_has_block = isinstance(raw_run, Mapping)
        run_compare_artifacts: bool | None = None
        run_pr_check: bool | None = None
        if run_has_block:
            assert isinstance(raw_run, Mapping)
            raw_cmp_flag = raw_run.get("compare_artifacts")
            run_compare_artifacts = (
                raw_cmp_flag if isinstance(raw_cmp_flag, bool) else None
            )
            raw_pr_flag = raw_run.get("photo_restart_check")
            run_pr_check = (
                raw_pr_flag if isinstance(raw_pr_flag, bool) else None
            )
        rows = payload.get("cases", ())
        if not isinstance(rows, list):
            raise ValueError(
                f"Harness report has no 'cases' list: {report_path}"
            )
        for row in rows:
            if not isinstance(row, Mapping) or not row.get("executed"):
                continue
            executed_count += 1
            suite = str(row.get("suite", "")).strip()
            case = str(row.get("case", "")).strip()
            verdict = str(row.get("verdict", "")).strip()
            key = (suite, case)
            label = f"{suite}/{case}"
            gap = history_gaps.get(key)
            is_artifact_gap = gap is not None and gap.gap_kind == "artifact"
            is_pr_gap = gap is not None and gap.gap_kind == "photo_restart"
            history_gap = None if (is_artifact_gap or is_pr_gap) else gap
            arts_cmp = row.get("artifacts_comparison")
            has_artifacts = isinstance(arts_cmp, Mapping)
            pr_raw = row.get("photo_restart")
            pr = pr_raw if isinstance(pr_raw, Mapping) else None
            has_pr = pr is not None
            pr_status = (
                str(pr.get("status", "")).strip() if pr is not None else ""
            )
            if pr_status == "pass":
                passing_photo_restarts += 1
            is_undec_flag = bool(row.get("is_undeclared_failure"))
            if _is_non_acceptance_verdict(verdict) and not is_undec_flag:
                if require_photo_restart:
                    _check_row_photo_restart(
                        buckets,
                        key=key,
                        label=label,
                        verdict=verdict,
                        row=row,
                        gap=gap,
                        is_undec_flag=is_undec_flag,
                        require_photo_restart=require_photo_restart,
                        run_pr_check=run_pr_check,
                    )
                continue

            if verdict.startswith("inconclusive"):
                if (
                    require_photo_restart or run_pr_check is True
                ) and not has_pr:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} missing photo_restart "
                        "[missing_photo_restart])"
                    )
                elif (
                    has_pr
                    and _is_inconclusive_photo_restart_status(pr_status)
                    and (
                        require_photo_restart
                        or history_gap is None
                        or is_undec_flag
                    )
                ):
                    buckets.inconclusive[key] = (
                        f"{label} ({verdict}; photo_restart={pr_status} "
                        "[inconclusive_photo_restart])"
                    )
                elif history_gap is not None and not is_undec_flag:
                    buckets.declared_gaps[key] = f"{label} ({verdict})"
                else:
                    buckets.inconclusive[key] = (
                        f"{label} ({verdict} [inconclusive_unverified])"
                    )
                continue

            bit_id = _row_bit_identical(row)
            if verdict == "pass":
                if is_undec_flag or bit_id is False:
                    buckets.undeclared[key] = (
                        f"{label} (verdict=pass with bit_identical=false "
                        "[invalid_non_identical_pass])"
                    )
                elif run_has_block and (
                    not has_artifacts or not _artifacts_comparison_ok(arts_cmp)
                ):
                    buckets.undeclared[key] = (
                        f"{label} (verdict=pass without valid "
                        "artifacts_comparison [missing_artifacts_comparison])"
                    )
                elif require_bit_identical_evidence and bit_id is not True:
                    buckets.undeclared[key] = (
                        f"{label} (verdict=pass missing bit_identical "
                        "evidence [unverified_pass])"
                    )
                elif _check_row_photo_restart(
                    buckets,
                    key=key,
                    label=label,
                    verdict=verdict,
                    row=row,
                    gap=gap,
                    is_undec_flag=is_undec_flag,
                    require_photo_restart=require_photo_restart,
                    run_pr_check=run_pr_check,
                ):
                    pass
                else:
                    buckets.passes[key] = label
                    if history_gap is not None:
                        buckets.stale[key] = (
                            f"{label} ({history_gap.issue}) passes "
                            "bit-identically [stale_known_gap]"
                        )
                    elif is_artifact_gap and has_artifacts:
                        assert gap is not None
                        buckets.stale[key] = (
                            f"{label} ({gap.issue}) passes declared "
                            "artifacts bit-identically [stale_known_gap]"
                        )
                    elif is_pr_gap and has_pr:
                        assert gap is not None
                        buckets.stale[key] = (
                            f"{label} ({gap.issue}) passes photo restart "
                            "cleanly [stale_known_gap]"
                        )
            elif verdict == "pass (history only)":
                if run_compare_artifacts is True or (
                    run_has_block and run_compare_artifacts is None
                ):
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} [history_only_in_artifact_run])"
                    )
                elif is_undec_flag or bit_id is False:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} with bit_identical=false "
                        "[invalid_non_identical_pass])"
                    )
                elif require_bit_identical_evidence and bit_id is not True:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} missing bit_identical "
                        "evidence [unverified_pass])"
                    )
                elif _check_row_photo_restart(
                    buckets,
                    key=key,
                    label=label,
                    verdict=verdict,
                    row=row,
                    gap=gap,
                    is_undec_flag=is_undec_flag,
                    require_photo_restart=require_photo_restart,
                    run_pr_check=run_pr_check,
                ):
                    pass
                else:
                    buckets.history_only_passes[key] = label
                    if history_gap is not None:
                        buckets.stale[key] = (
                            f"{label} ({history_gap.issue}) passes "
                            "history bit-identically [stale_known_gap]"
                        )
                    elif is_pr_gap and has_pr:
                        assert gap is not None
                        buckets.stale[key] = (
                            f"{label} ({gap.issue}) passes photo restart "
                            "cleanly [stale_known_gap]"
                        )
            elif verdict == "unmeasured (pre-strict)":
                buckets.undeclared[key] = (
                    f"{label} (verdict=unmeasured (pre-strict) missing strict "
                    "comparison [unmeasured_pre_strict])"
                )
            elif verdict == "tolerance pass" or verdict.startswith(
                "tolerance pass ("
            ):
                verdict_issue = _extract_verdict_issue(verdict)
                if history_gap is None or is_undec_flag:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} without known_gaps.toml "
                        "entry [undeclared_non_identical])"
                    )
                elif (
                    verdict_issue is not None
                    and verdict_issue != history_gap.issue
                ):
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} != known_gaps.toml "
                        f"{history_gap.issue} [issue_mismatch])"
                    )
                elif bit_id is True:
                    buckets.undeclared[key] = (
                        f"{label} (verdict={verdict} with bit_identical=true "
                        "[inconsistent_tolerance_pass])"
                    )
                elif require_bit_identical_evidence and bit_id is None:
                    buckets.undeclared[key] = (
                        f"{label} (verdict={verdict} missing bit_identical "
                        "evidence [unverified_tolerance_pass])"
                    )
                elif (
                    require_photo_restart or run_pr_check is True
                ) and not has_pr:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} missing photo_restart "
                        "[missing_photo_restart])"
                    )
                elif has_pr and _is_inconclusive_photo_restart_status(
                    pr_status
                ):
                    buckets.inconclusive[key] = (
                        f"{label} ({verdict}; photo_restart={pr_status} "
                        "[inconclusive_photo_restart])"
                    )
                elif (
                    pr is not None
                    and not _photo_restart_ok_for_verdict(pr, verdict=verdict)
                    and history_gap.gap_kind not in ("", "diverged")
                ):
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} with photo_restart={pr_status} "
                        "[undeclared_photo_restart_failure])"
                    )
                else:
                    buckets.tol_passes[key] = f"{label} ({history_gap.issue})"
            elif verdict.startswith("declared gap ("):
                verdict_issue = _extract_verdict_issue(verdict)
                full_cmp = row.get("full_history_comparison")
                hist_failed = row.get("bit_identical") is False or (
                    isinstance(full_cmp, Mapping)
                    and full_cmp.get("bit_identical") is False
                )
                effective_gap = (
                    gap
                    if (is_artifact_gap and has_artifacts and not hist_failed)
                    else history_gap
                )
                if is_artifact_gap and not hist_failed and not has_artifacts:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} missing artifacts_comparison "
                        "[missing_artifacts_comparison])"
                    )
                elif (
                    effective_gap is not None
                    and effective_gap is gap
                    and is_artifact_gap
                    and _artifacts_comparison_ok(arts_cmp)
                ):
                    assert gap is not None
                    buckets.stale[key] = (
                        f"{label} ({gap.issue}) passes declared "
                        "artifacts bit-identically [stale_known_gap]"
                    )
                elif effective_gap is None or is_undec_flag:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} [undeclared_non_identical])"
                    )
                elif (
                    verdict_issue is not None
                    and verdict_issue != effective_gap.issue
                ):
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} != known_gaps.toml "
                        f"{effective_gap.issue} [issue_mismatch])"
                    )
                elif (
                    require_photo_restart or run_pr_check is True
                ) and not has_pr:
                    buckets.undeclared[key] = (
                        f"{label} ({verdict} missing photo_restart "
                        "[missing_photo_restart])"
                    )
                elif has_pr and _is_inconclusive_photo_restart_status(
                    pr_status
                ):
                    buckets.inconclusive[key] = (
                        f"{label} ({verdict}; photo_restart={pr_status} "
                        "[inconclusive_photo_restart])"
                    )
                else:
                    buckets.declared_gaps[key] = f"{label} ({verdict})"
            elif (
                verdict == "fail (artifact)"
                or history_gap is None
                or is_undec_flag
            ):
                buckets.undeclared[key] = (
                    f"{label} ({verdict} [undeclared_non_identical])"
                )
            elif (require_photo_restart or run_pr_check is True) and not has_pr:
                buckets.undeclared[key] = (
                    f"{label} ({verdict} missing photo_restart "
                    "[missing_photo_restart])"
                )
            elif has_pr and _is_inconclusive_photo_restart_status(pr_status):
                buckets.inconclusive[key] = (
                    f"{label} ({verdict}; photo_restart={pr_status} "
                    "[inconclusive_photo_restart])"
                )
            else:
                buckets.declared_gaps[key] = f"{label} ({verdict})"

    if require_non_empty_harness and executed_count == 0:
        buckets.undeclared[("", "__empty__")] = (
            "harness executed zero cases [empty_harness_selection]"
        )
    if (
        require_photo_restart
        and min_photo_restarts is not None
        and passing_photo_restarts < min_photo_restarts
    ):
        buckets.undeclared[("", "__min_photo_restarts__")] = (
            f"photo restarts passed ({passing_photo_restarts}) < required "
            f"minimum ({min_photo_restarts}) [insufficient_photo_restarts]"
        )
    return buckets


def verify_known_gaps_gate(
    root: pathlib.Path,
    *,
    test_gaps_path: pathlib.Path | None = None,
    history_gaps_path: pathlib.Path | None = None,
    cargo_ignored_logs: Sequence[pathlib.Path] = (),
    harness_report_paths: Sequence[pathlib.Path] = (),
    require_all_rust_ignores_executed: bool = False,
    fail_on_imperative_skips: bool = False,
    fetch_github_api: bool = False,
    require_bit_identical_evidence: bool = False,
    require_non_empty_harness: bool = False,
    require_photo_restart: bool = False,
    min_photo_restarts: int | None = None,
) -> gap_markers.KnownGapsAuditResult:
    """Run bijective, issue-status, ignored-run, and harness verification gates.

    Args:
        root: Repository root directory.
        test_gaps_path: Override TOML path for ``[[test_gaps]]``.
        history_gaps_path: Override path to ``known_gaps.toml``.
        cargo_ignored_logs: Optional Cargo ``--ignored`` output files to enforce
            ``unexpected_passes``, ``unexpected_failures``, and undeclared runs.
        harness_report_paths: Optional harness JSON reports to enforce zero
            undeclared non-identical cases while keeping ``tolerance pass``
            separate from ``pass``.
        require_all_rust_ignores_executed: Require every ``rust_ignore``
            entry to appear with a non-ignored outcome in the Cargo logs.
        fail_on_imperative_skips: Include runtime ``pytest.skip()`` sites in
            the pass/fail evaluation of :attr:`KnownGapsAuditResult.ok`.
        fetch_github_api: Whether to query GitHub's REST API for live open/
            closed verification of every cited issue.
        require_bit_identical_evidence: Require explicit ``bit_identical=true``
            evidence on every ``verdict == "pass"`` row in
            ``harness_report_paths``.
        require_non_empty_harness: Fail if checked ``--harness-json`` reports
            executed zero cases (used by T1 canary).
        require_photo_restart: Require ``summary.photo_restart_summary`` and
            non-inconclusive ``photo_restart`` results on every executed row in
            ``harness_report_paths`` (used by Stage 2 nightly campaign).
        min_photo_restarts: Optional minimum count of executed rows with
            ``photo_restart.status == "pass"`` enforced when
            ``require_photo_restart`` is enabled.

    Returns:
        Structured :class:`KnownGapsAuditResult`.
    """
    t_path = test_gaps_path or (root / gap_markers.DEFAULT_TEST_GAPS_REL)
    h_path = history_gaps_path or (root / gap_markers.DEFAULT_HISTORY_GAPS_REL)
    declared, duplicates = gap_markers.load_declared_test_gaps(t_path)
    discovered, imp_skips = gap_markers._discover_repo_test_state(root)
    undeclared, stale, unlinked, issue_mismatches = _collect_marker_mismatches(
        declared, discovered
    )
    closed, unknown, history_violations = _check_issue_states(
        root, declared, h_path, fetch_github_api=fetch_github_api
    )
    unexp_pass, unexp_fail, und_runs, miss_runs = _evaluate_cargo_ignored_logs(
        declared,
        cargo_ignored_logs,
        require_all_executed=require_all_rust_ignores_executed,
    )
    hb = _evaluate_harness_reports(
        h_path,
        harness_report_paths,
        require_bit_identical_evidence=require_bit_identical_evidence,
        require_non_empty_harness=require_non_empty_harness,
        require_photo_restart=require_photo_restart,
        min_photo_restarts=min_photo_restarts,
    )
    return gap_markers.KnownGapsAuditResult(
        declared_count=len(declared),
        discovered_count=len(discovered),
        undeclared_markers=tuple(undeclared),
        stale_declarations=tuple(stale),
        duplicate_declarations=tuple(sorted(duplicates)),
        unlinked_markers=tuple(unlinked),
        issue_mismatches=tuple(issue_mismatches),
        closed_issue_violations=tuple(closed),
        unknown_issue_violations=tuple(unknown),
        unexpected_passes=tuple(unexp_pass),
        unexpected_failures=tuple(unexp_fail),
        undeclared_ignored_runs=tuple(und_runs),
        missing_ignored_runs=tuple(miss_runs),
        history_gap_issue_violations=tuple(history_violations),
        imperative_python_skips=tuple(imp_skips),
        fail_on_imperative_skips=fail_on_imperative_skips,
        harness_reports_checked=len(harness_report_paths),
        history_passes=tuple(hb.passes[k] for k in sorted(hb.passes)),
        history_only_passes=tuple(
            hb.history_only_passes[k] for k in sorted(hb.history_only_passes)
        ),
        history_tolerance_passes=tuple(
            hb.tol_passes[k] for k in sorted(hb.tol_passes)
        ),
        history_declared_gaps=tuple(
            hb.declared_gaps[k] for k in sorted(hb.declared_gaps)
        ),
        inconclusive_harness_cases=tuple(
            hb.inconclusive[k] for k in sorted(hb.inconclusive)
        ),
        undeclared_non_identical_cases=tuple(
            hb.undeclared[k] for k in sorted(hb.undeclared)
        ),
        stale_history_gaps=tuple(hb.stale[k] for k in sorted(hb.stale)),
        require_bit_identical_evidence=require_bit_identical_evidence,
        require_non_empty_harness=require_non_empty_harness,
        require_photo_restart=require_photo_restart,
        min_photo_restarts=min_photo_restarts,
    )


def render_markdown_summary(result: gap_markers.KnownGapsAuditResult) -> str:
    """Format a Markdown summary of the known-gaps bijective audit."""
    status = "PASS" if result.ok else "FAIL"
    closed_total = len(result.closed_issue_violations) + len(
        result.unknown_issue_violations
    )
    lines = [
        f"## Known-Gaps Gate: {status}",
        "",
        f"- **Declared test gaps**: `{result.declared_count}`",
        f"- **Discovered source markers**: `{result.discovered_count}`",
        f"- **Undeclared markers**: `{len(result.undeclared_markers)}`",
        f"- **Stale declarations**: `{len(result.stale_declarations)}`",
        f"- **Closed/unknown issue citations**: `{closed_total}`",
        f"- **Unexpected `--ignored` passes**: "
        f"`{len(result.unexpected_passes)}`",
        f"- **Unexpected `--ignored` failures**: "
        f"`{len(result.unexpected_failures)}`",
        f"- **Missing `--ignored` runs**: `{len(result.missing_ignored_runs)}`",
        f"- **History-gap issue violations**: "
        f"`{len(result.history_gap_issue_violations)}`",
    ]
    if result.harness_reports_checked > 0:
        lines.extend(
            [
                f"- **Harness reports checked**: "
                f"`{result.harness_reports_checked}`",
                f"- **Bit-identical passes (`pass`)**: "
                f"`{len(result.history_passes)}`",
                f"- **History-only passes (`pass (history only)`)**: "
                f"`{len(result.history_only_passes)}`",
                "- **Tolerance passes (declared non-identical)**: "
                f"`{len(result.history_tolerance_passes)}`",
                "- **Declared failing/interim gaps**: "
                f"`{len(result.history_declared_gaps)}`",
                "- **Inconclusive harness cases**: "
                f"`{len(result.inconclusive_harness_cases)}`",
                "- **Undeclared non-identical harness cases**: "
                f"`{len(result.undeclared_non_identical_cases)}`",
                "- **Stale history gaps (now bit-identical)**: "
                f"`{len(result.stale_history_gaps)}`",
            ]
        )
    if result.require_photo_restart:
        lines.append(
            "- **Require photo-restart evidence**: "
            f"`{result.require_photo_restart}`"
        )
    if result.min_photo_restarts is not None:
        lines.append(
            "- **Minimum passing photo restarts**: "
            f"`{result.min_photo_restarts}`"
        )
    if result.imperative_python_skips:
        lines.append(
            "- **Imperative `pytest.skip` call sites**: "
            f"`{len(result.imperative_python_skips)}`"
        )
    sections = [
        ("Undeclared source markers", result.undeclared_markers),
        ("Stale manifest declarations", result.stale_declarations),
        ("Duplicate manifest declarations", result.duplicate_declarations),
        ("Unlinked source markers", result.unlinked_markers),
        ("Declared vs source issue mismatches", result.issue_mismatches),
        ("Closed issue violations", result.closed_issue_violations),
        ("Unknown issue violations", result.unknown_issue_violations),
        ("Unexpected passes (stale_known_gap)", result.unexpected_passes),
        ("Unexpected failures", result.unexpected_failures),
        ("Undeclared --ignored executions", result.undeclared_ignored_runs),
        ("Missing --ignored executions", result.missing_ignored_runs),
        ("History gap issue violations", result.history_gap_issue_violations),
        ("Inconclusive harness cases", result.inconclusive_harness_cases),
        (
            "Undeclared non-identical harness cases",
            result.undeclared_non_identical_cases,
        ),
        ("Stale history gaps (now bit-identical)", result.stale_history_gaps),
    ]
    if result.fail_on_imperative_skips:
        sections.append(
            ("Imperative pytest.skip() calls", result.imperative_python_skips)
        )
    for title, items in sections:
        if items:
            lines.extend(["", f"### {title}", ""])
            lines.extend(f"- `{item}`" for item in items)
    return "\n".join(lines) + "\n"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spyres.testing.harness.known_gaps_gate",
        description="Verify bijective test-gap declarations and open issues.",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Repository root (defaults to workspace containing this module).",
    )
    parser.add_argument(
        "--test-gaps",
        default=None,
        help="Override path to TOML containing [[test_gaps]].",
    )
    parser.add_argument(
        "--history-gaps",
        default=None,
        help="Override path to known_gaps.toml.",
    )
    parser.add_argument(
        "--cargo-ignored-log",
        action="append",
        default=[],
        help="Path to 'cargo test -- --ignored' output log (repeatable).",
    )
    parser.add_argument(
        "--harness-json",
        action="append",
        default=[],
        help=(
            "Path to harness JSON report to enforce zero undeclared "
            "non-identical cases (repeatable)."
        ),
    )
    parser.add_argument(
        "--require-bit-identical-evidence",
        action="store_true",
        help=(
            "Require explicit bit_identical evidence on 'pass' and "
            "'tolerance pass' rows in --harness-json reports."
        ),
    )
    parser.add_argument(
        "--require-non-empty-harness",
        action="store_true",
        help=(
            "Fail if checked --harness-json reports executed zero cases "
            "(used by T1 canary)."
        ),
    )
    parser.add_argument(
        "--require-photo-restart",
        action="store_true",
        help=(
            "Require summary.photo_restart_summary and non-inconclusive "
            "photo_restart entries on executed rows in --harness-json reports."
        ),
    )
    parser.add_argument(
        "--min-photo-restarts",
        type=int,
        default=None,
        help=(
            "Minimum number of executed rows with photo_restart.status == "
            "'pass' required when --require-photo-restart is set."
        ),
    )
    parser.add_argument(
        "--require-all-rust-ignores-executed",
        action="store_true",
        help="Require every declared rust_ignore test to execute in logs.",
    )
    parser.add_argument(
        "--live-github",
        action="store_true",
        help="Verify issue open/closed state against live GitHub REST API.",
    )
    parser.add_argument(
        "--fail-on-imperative-skips",
        action="store_true",
        help="Also exit non-zero if any imperative pytest.skip() remains.",
    )
    parser.add_argument(
        "--stale-gap-status",
        type=int,
        default=1,
        help=(
            "Exit status when the only finding is --ignored tests that now "
            "pass (default 1; the nightly campaign uses 3, #682)."
        ),
    )
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on clean gate pass, ``1`` on failure."""
    ns = _build_arg_parser().parse_args(argv)
    if ns.min_photo_restarts is not None and ns.min_photo_restarts < 0:
        print("--min-photo-restarts must be non-negative", file=sys.stderr)
        return 1
    if ns.min_photo_restarts is not None and not ns.require_photo_restart:
        print(
            "--min-photo-restarts requires --require-photo-restart",
            file=sys.stderr,
        )
        return 1
    root = (
        pathlib.Path(ns.repo_root).resolve()
        if ns.repo_root
        else case_manifest.repo_root()
    )
    result = verify_known_gaps_gate(
        root,
        test_gaps_path=(
            pathlib.Path(ns.test_gaps).resolve() if ns.test_gaps else None
        ),
        history_gaps_path=(
            pathlib.Path(ns.history_gaps).resolve() if ns.history_gaps else None
        ),
        cargo_ignored_logs=[
            pathlib.Path(p).resolve() for p in ns.cargo_ignored_log
        ],
        harness_report_paths=[
            pathlib.Path(p).resolve() for p in ns.harness_json
        ],
        require_all_rust_ignores_executed=bool(
            ns.require_all_rust_ignores_executed
        ),
        fail_on_imperative_skips=bool(ns.fail_on_imperative_skips),
        fetch_github_api=bool(ns.live_github),
        require_bit_identical_evidence=bool(ns.require_bit_identical_evidence),
        require_non_empty_harness=bool(ns.require_non_empty_harness),
        require_photo_restart=bool(ns.require_photo_restart),
        min_photo_restarts=ns.min_photo_restarts,
    )
    md = render_markdown_summary(result)
    print(md, end="")
    if ns.markdown_out:
        out_md = pathlib.Path(ns.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if ns.json_out:
        out_json = pathlib.Path(ns.json_out)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(
            json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
    if result.ok:
        return 0
    return int(ns.stale_gap_status) if result.only_unexpected_passes else 1


if __name__ == "__main__":
    sys.exit(main())
