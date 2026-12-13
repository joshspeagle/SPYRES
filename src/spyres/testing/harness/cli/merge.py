# SPDX-License-Identifier: GPL-3.0-or-later
"""Subcommands for ``spyres harness table`` and ``spyres harness merge``."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import sys

from spyres.testing.harness import (
    case_manifest,
    harness_shards,
    report_inventory,
    report_json,
    report_markdown,
)
from spyres.testing.harness.cli import common as _cli_common


def _handle_table_subcommand(ns: argparse.Namespace) -> int:
    manifest, gaps, records = report_inventory.build_manifest_inventory_records(
        ns.manifest, ns.known_gaps, ns.baseline_json
    )
    payload = report_json.build_report_payload(manifest, records, gaps)
    md_text = report_markdown.render_case_table_markdown(
        manifest, records, summary=payload["summary"], known_gaps=gaps
    )
    md_path = pathlib.Path(ns.markdown_out)
    if ns.check:
        if not md_path.is_file():
            print(f"missing {md_path}", file=sys.stderr)
            return 1
        if md_path.read_text(encoding="utf-8") != md_text:
            print(
                f"{md_path} is out of date; regenerate with "
                "'spyres harness table'",
                file=sys.stderr,
            )
            return 1
        return 0

    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md_text, encoding="utf-8")
    if ns.json_out:
        _cli_common._write_json_file(ns.json_out, payload)
    return 0


def _handle_merge_subcommand(ns: argparse.Namespace) -> int:
    """Merge shard reports into one campaign report (``harness merge``)."""
    payloads = [
        json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        for p in ns.reports
    ]
    try:
        merged = harness_shards.merge_shard_payloads(payloads)
    except ValueError as exc:
        print(f"cannot merge shard reports: {exc}", file=sys.stderr)
        return 1
    settings = merged.settings
    if ns.save_baseline and settings["short_budget_sec"] is not None:
        print(
            "--save-baseline records full-budget runs; the shards used "
            "--short-budget-sec",
            file=sys.stderr,
        )
        return 1
    if (
        settings["early_stop_on_divergence"] or settings["stop_on_excess_steps"]
    ) and (ns.save_baseline or ns.update_baseline):
        print(
            "the shards used --early-stop-on-divergence; their truncated "
            "histories cannot become baseline rows (#554)",
            file=sys.stderr,
        )
        return 1
    if settings["budget_from_baseline"] and ns.save_baseline:
        print(
            "--save-baseline records full-budget runs; the shards used "
            "--budget-from-baseline",
            file=sys.stderr,
        )
        return 1
    ns.budgeted_keys = merged.budgeted_cases
    ns.numerics_mode = str(settings["numerics_mode"])
    ns.max_steps = settings["max_steps"]
    ns.allow_unsupported_controls = bool(settings["allow_unsupported_controls"])
    if ns.gate and ns.numerics_mode != "strict":
        print(
            "--gate requires strict numerics mode "
            "(#165: only strict mode is judged against MESA)",
            file=sys.stderr,
        )
        return 1
    cmp_art = settings.get("compare_artifacts")
    if not isinstance(cmp_art, bool):
        print(
            "shard reports missing boolean 'run.compare_artifacts'",
            file=sys.stderr,
        )
        return 1
    manifest = case_manifest.load_case_manifest(ns.manifest)
    gaps = case_manifest.load_known_gaps(ns.known_gaps)
    base_dir = pathlib.Path(ns.manifest).parent if ns.manifest else None
    all_records = report_inventory.records_from_stored_rows(
        manifest,
        gaps,
        merged.rows,
        base_dir,
        max_steps=ns.max_steps,
        enforce_step_counts=bool(settings["enforce_step_counts"]),
        enforce_artifacts=cmp_art,
        default_numerics_mode=ns.numerics_mode,
    )
    records = [
        r
        if (r.suite, r.case) in merged.rows
        else dataclasses.replace(
            r, verdict=_cli_common.UNTESTED, run_status=_cli_common.UNTESTED
        )
        for r in all_records
        if (r.suite, r.case) in merged.rows
        or (r.suite, r.case) in merged.untested
    ]
    run_info = dict(settings)
    run_info["shard"] = None
    run_info["merged_shards"] = len(payloads)
    run_info["missing_shards"] = list(merged.missing_shards)
    for key, by_shard in merged.per_shard.items():
        run_info[key] = None
        run_info[f"shard_{key}"] = {
            str(i): v for i, v in sorted(by_shard.items())
        }
    run_info["untested_cases"] = [
        _cli_common._label(k) for k in sorted(merged.untested)
    ]
    run_info["short_budget_cases"] = [
        _cli_common._label(k) for k in sorted(merged.short_budget_cases)
    ]
    run_info["budgeted_cases"] = [
        _cli_common._label(k) for k in sorted(merged.budgeted_cases)
    ]
    run_info["selected_cases"] = [
        _cli_common._label((r.suite, r.case)) for r in records
    ]
    if merged.untested:
        print(
            f"[harness] {len(merged.untested)} cases untested"
            + (
                f" (shards {list(merged.missing_shards)} sent no report)"
                if merged.missing_shards
                else ""
            ),
            file=sys.stderr,
        )
    return _cli_common._report_and_gate(
        ns,
        manifest,
        gaps,
        records,
        run_info,
        short_keys=merged.short_budget_cases,
        problems=merged.problems,
    )
