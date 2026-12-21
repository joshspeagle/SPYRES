#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate deterministic Class 1-3 conflict triage across 106 MESA cases."""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

from spyres.migrate import resolver, store


def _resolve_mesa_dir(cli_path: pathlib.Path | None) -> pathlib.Path:
    """Resolve the MESA 26.4.1 root directory from CLI flag or $MESA_DIR."""
    if cli_path is not None:
        return cli_path.resolve()
    env_val = os.environ.get("MESA_DIR", "").strip()
    if env_val:
        return pathlib.Path(env_val).resolve()
    raise ValueError(
        "MESA directory required: pass --mesa-dir or set $MESA_DIR."
    )


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    return {key: counter[key] for key in sorted(counter)}


def build_triage_report(
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run conflict resolution on all manifest cases and summarize counts.

    Args:
        repo_root: Repository root containing the case manifest.
        mesa_dir: MESA ``26.4.1`` root or test-inputs directory.

    Returns:
        Deterministically ordered dictionary containing summary totals and
        one record per case sorted by ``suite/case_name``.
    """
    cases = sorted(
        resolver.iter_case_manifest_dirs(repo_root, mesa_dir),
        key=lambda item: f"{item[0]}/{item[1]}",
    )

    by_class: collections.Counter[str] = collections.Counter()
    by_rule: collections.Counter[str] = collections.Counter()
    by_severity: collections.Counter[str] = collections.Counter()
    by_rule_severity: collections.Counter[str] = collections.Counter()
    non_004_total = 0
    total_warnings = 0
    total_errors = 0
    case_rows: list[dict[str, Any]] = []

    for suite, case_name, case_dir in cases:
        case_id = f"{suite}/{case_name}"
        res = resolver.resolve_case(case_dir, mesa_dir=mesa_dir)

        c_rule: collections.Counter[str] = collections.Counter()
        c_sev: collections.Counter[str] = collections.Counter()
        c_rule_sev: collections.Counter[str] = collections.Counter()
        c_class: collections.Counter[str] = collections.Counter()
        hazards: list[dict[str, Any]] = []

        for w in sorted(
            res.warnings,
            key=lambda item: (
                item.stage_id,
                item.rule,
                item.severity,
                item.subject,
            ),
        ):
            total_warnings += 1
            by_class[w.warning_class] += 1
            by_rule[w.rule] += 1
            by_severity[w.severity] += 1
            rs_key = f"{w.rule}:{w.severity}"
            by_rule_severity[rs_key] += 1

            c_class[w.warning_class] += 1
            c_rule[w.rule] += 1
            c_sev[w.severity] += 1
            c_rule_sev[rs_key] += 1

            if w.rule != "CFG-INERT-004":
                non_004_total += 1
            if w.rule in (
                "CFG-INC-002",
                "CFG-INCON-001",
                "CFG-INCON-002",
                "CFG-INCON-003",
                "CFG-INCON-004",
                "CFG-INCON-005",
            ) or (
                w.rule == "CFG-INERT-001"
                and w.subject == "controls.relax_use_gold_tolerances"
            ):
                hazards.append(
                    {
                        "stage_id": w.stage_id,
                        "warning_id": w.warning_id,
                        "severity": w.severity,
                        "upstream_ref": str(w.details.get("upstream_ref", "")),
                    }
                )

        total_errors += len(res.errors)
        case_rows.append(
            {
                "case": case_id,
                "stages": len(res.stages),
                "errors": len(res.errors),
                "warnings_total": len(res.warnings),
                "non_inert_004": sum(
                    cnt for r, cnt in c_rule.items() if r != "CFG-INERT-004"
                ),
                "by_class": _sorted_counts(c_class),
                "by_rule": _sorted_counts(c_rule),
                "by_severity": _sorted_counts(c_sev),
                "by_rule_severity": _sorted_counts(c_rule_sev),
                "hazards": hazards,
            }
        )

    hazard_count = sum(
        cnt
        for rule, cnt in by_rule.items()
        if rule
        in (
            "CFG-INC-002",
            "CFG-INCON-001",
            "CFG-INCON-002",
            "CFG-INCON-003",
            "CFG-INCON-004",
            "CFG-INCON-005",
        )
    )

    return {
        "schema": "spyres-settings-conflict-triage/1",
        "case_count": len(case_rows),
        "total_errors": total_errors,
        "total_warnings": total_warnings,
        "non_inert_004_total": non_004_total,
        "hazard_count": hazard_count,
        "by_class": _sorted_counts(by_class),
        "by_rule": _sorted_counts(by_rule),
        "by_severity": _sorted_counts(by_severity),
        "by_rule_severity": _sorted_counts(by_rule_severity),
        "cases": case_rows,
    }


def render_markdown(report: dict[str, Any]) -> str:
    """Render a deterministic Markdown triage report from report data."""
    lines: list[str] = [
        "# Settings Conflict Triage Report",
        "",
        f"- Cases evaluated: `{report['case_count']}`",
        f"- Resolution errors: `{report['total_errors']}`",
        f"- Total findings: `{report['total_warnings']}`",
        f"- Non-`CFG-INERT-004` findings: `{report['non_inert_004_total']}`",
        f"- Hazard findings (`CFG-INC-002`, `CFG-INCON-*`): "
        f"`{report['hazard_count']}`",
        "",
        "## Counts by Class",
        "",
        "| Class | Count |",
        "| :--- | ---: |",
    ]
    for cls_name, count in report["by_class"].items():
        lines.append(f"| `{cls_name}` | {count} |")

    lines.extend(
        [
            "",
            "## Counts by Rule and Severity",
            "",
            "| Rule:Severity | Count |",
            "| :--- | ---: |",
        ]
    )
    for rs_key, count in report["by_rule_severity"].items():
        lines.append(f"| `{rs_key}` | {count} |")

    lines.extend(
        [
            "",
            "## Per-Case Summary",
            "",
            "| Case | Stages | Total | Non-004 | Warn | Note | Error | "
            "Key Findings |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    for row in report["cases"]:
        sev = row["by_severity"]
        key_items = [
            f"`{h['warning_id']}` ({h['severity']})" for h in row["hazards"]
        ]
        key_text = "; ".join(key_items) if key_items else "-"
        lines.append(
            f"| `{row['case']}` | {row['stages']} | {row['warnings_total']} | "
            f"{row['non_inert_004']} | {sev.get('warn', 0)} | "
            f"{sev.get('note', 0)} | {sev.get('error', 0)} | {key_text} |"
        )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Generate deterministic Class 1-3 conflict triage counts and "
            "per-case summaries across the MESA 26.4.1 test-suite manifest."
        )
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Path to MESA 26.4.1 root or test-inputs directory (or $MESA_DIR)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Optional SPYRES repository root override.",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional file path to write output instead of stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit status."""
    args = build_parser().parse_args(argv)
    try:
        mesa_dir = _resolve_mesa_dir(args.mesa_dir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else store.default_repo_root()
    )
    report = build_triage_report(repo_root, mesa_dir)
    if args.format == "json":
        text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    else:
        text = render_markdown(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
