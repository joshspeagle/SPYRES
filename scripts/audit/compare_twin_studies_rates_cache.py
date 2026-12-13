#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare cold vs warm rate-table cache runs of ``star/twin_studies`` (#1656).

Runs ``star/twin_studies`` twice in strict numerics mode inside isolated
run-scoped ``SPYRES_RATES_CACHE`` directories:

1. ``warm`` (all case nets pre-warmed cleanly into a scoped directory) compared
   against the warm-cache MESA ``26.4.1`` reference history
   (``runs/star/twin_studies/LOGS/history.data``).
2. ``cold`` (an initially empty scoped directory) compared against the committed
   cold-cache MESA ``26.4.1`` oracle history
   (``benchmarks/fortran_mesa/rates_cache_oracles/twin_studies_cold/history.data``).

Both histories are checked against MESA ``26.4.1`` using the full-history
IEEE-754 ``float64`` comparator, and cross-checked against each other to report
the exact first step/column divergence induced by the cold ``approx21`` rewrite.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
from typing import Any

from spyres.data import fetch
from spyres.testing.compare.history import case_diff as _hist_case_diff
from spyres.testing.compare.history import report as _hist_report
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import (
    _verdict_types,
    case_manifest,
    harness_runner,
    runner_paths,
)

_WARM_REL = pathlib.Path("runs/star/twin_studies/LOGS/history.data")
_COLD_DIR_REL = pathlib.Path(
    "benchmarks/fortran_mesa/rates_cache_oracles/twin_studies_cold"
)


def _default_warm_ref() -> pathlib.Path:
    """Return the fetched MESA 26.4.1 warm reference history path."""
    return fetch.resolve_mesa_histories_dir() / _WARM_REL


def _default_cold_dir() -> pathlib.Path:
    """Return the committed MESA 26.4.1 cold oracle directory."""
    return case_manifest.repo_root() / _COLD_DIR_REL


def _summarize_run(
    label: str,
    outcome: _verdict_types.TraceRunOutcome,
    comp: _hist_types.PartComparison,
    *,
    expected_termination: str | None = None,
) -> dict[str, Any]:
    """Build a serializable summary record for one cache-mode run."""
    term_ok = (
        True
        if expected_termination is None
        else outcome.termination_code == expected_termination
    )
    first_diff = (
        None
        if comp.first_diff is None
        else {
            "row_index": comp.first_diff.row_index,
            "model_number": comp.first_diff.model_number,
            "column": comp.first_diff.column,
            "ref_value": comp.first_diff.ref_value,
            "run_value": comp.first_diff.run_value,
            "abs_diff": comp.first_diff.abs_diff,
            "ulp_diff": comp.first_diff.ulp_diff,
        }
    )
    return {
        "mode": label,
        "status": outcome.status,
        "termination_code": outcome.termination_code,
        "expected_termination": expected_termination,
        "termination_matches": term_ok,
        "steps": outcome.steps,
        "retries": outcome.retries,
        "rates_cache_state": outcome.rates_cache_state,
        "wall_time_sec": outcome.wall_time_sec,
        "bit_identical": comp.bit_identical,
        "byte_identical": comp.byte_identical,
        "comparison_status": comp.status,
        "ref_rows": comp.ref_rows,
        "run_rows": comp.run_rows,
        "shared_cols": comp.shared_cols,
        "identical_cols": comp.identical_cols,
        "first_diff": first_diff,
        "report": _hist_report.format_report(
            _hist_case_diff._aggregate_case_comparison(
                "star",
                "twin_studies",
                (comp,),
                comp.part,
            )
        ),
    }


def _format_markdown(payload: dict[str, Any]) -> str:
    """Format cold/warm comparison results as a concise Markdown summary."""
    lines = [
        "# `star/twin_studies` Cold vs Warm Rates Cache Comparison",
        "",
        (
            f"- Cold oracle `created_tables.txt`: "
            f"`{payload['cold_created_tables']}`"
        ),
        (
            f"- Cross-mode SPYRES warm vs cold: "
            f"`bit_identical={payload['cross_mode']['bit_identical']}` "
            f"(`{payload['cross_mode']['status']}`, "
            f"first diff={payload['cross_mode']['first_diff']})"
        ),
        "",
        "| Mode | Cache State | Steps | Retries | Termination "
        "| Rows (ref/run) | Bit-Identical |",
        "| :--- | :--- | ---: | ---: | :--- | ---: | :--- |",
    ]
    for mode_key in ("warm", "cold"):
        rec = payload[mode_key]
        lines.append(
            f"| `{mode_key}` | `{rec['rates_cache_state']}` | "
            f"{rec['steps']} | {rec['retries']} | "
            f"`{rec['termination_code']}` | "
            f"{rec['ref_rows']}/{rec['run_rows']} | "
            f"`{rec['bit_identical']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _run_comparison(ns: argparse.Namespace) -> dict[str, Any]:
    """Run both warm and cold traced cases and compare against MESA refs."""
    case_dir = runner_paths.resolve_case_dir(
        "star", "twin_studies", mesa_dir=ns.mesa_dir
    )
    warm_ref = (
        pathlib.Path(ns.warm_ref)
        if ns.warm_ref is not None
        else _default_warm_ref()
    )
    cold_dir = (
        pathlib.Path(ns.cold_ref).parent
        if ns.cold_ref is not None
        else _default_cold_dir()
    )
    cold_ref = (
        pathlib.Path(ns.cold_ref)
        if ns.cold_ref is not None
        else cold_dir / "history.data"
    )
    created_file = cold_dir / "created_tables.txt"
    cold_created = (
        created_file.read_text(encoding="utf-8").strip()
        if created_file.is_file()
        else "unknown"
    )

    if not warm_ref.is_file():
        raise FileNotFoundError(
            f"missing warm MESA reference history: {warm_ref}"
        )
    if not cold_ref.is_file():
        raise FileNotFoundError(f"missing cold MESA oracle history: {cold_ref}")

    entry = case_manifest.load_case_manifest().by_key()[
        ("star", "twin_studies")
    ]
    extras_factory = entry.extras_factory or None

    with tempfile.TemporaryDirectory(prefix="spyres_twin_cache_") as tmp:
        work_root = (
            pathlib.Path(ns.work_dir)
            if ns.work_dir is not None
            else pathlib.Path(tmp)
        )
        warm_out = work_root / "warm"
        cold_out = work_root / "cold"
        warm_out.mkdir(parents=True, exist_ok=True)
        cold_out.mkdir(parents=True, exist_ok=True)

        warm_outcome = harness_runner.run_case_with_diagnostic(
            "star",
            case_dir,
            warm_out,
            respect_intervals=True,
            numerics_mode="strict",
            extras_factory=extras_factory,
            timeout_sec=ns.timeout_sec,
            rates_cache="warm",
        )
        cold_outcome = harness_runner.run_case_with_diagnostic(
            "star",
            case_dir,
            cold_out,
            respect_intervals=True,
            numerics_mode="strict",
            extras_factory=extras_factory,
            timeout_sec=ns.timeout_sec,
            rates_cache="cold",
        )

        warm_hist = warm_outcome.history_path or (
            warm_out / "LOGS" / "history.data"
        )
        cold_hist = cold_outcome.history_path or (
            cold_out / "LOGS" / "history.data"
        )
        warm_comp = _hist_case_diff.compare_history_files(
            warm_ref, warm_hist, part="LOGS/history.data"
        )
        cold_comp = _hist_case_diff.compare_history_files(
            cold_ref, cold_hist, part="LOGS/history.data"
        )
        cross_comp = _hist_case_diff.compare_history_files(
            warm_hist,
            cold_hist,
            part="LOGS/history.data",
            exact_row_match=False,
        )

    warm_rec = _summarize_run(
        "warm",
        warm_outcome,
        warm_comp,
        expected_termination=entry.required_termination,
    )
    cold_rec = _summarize_run("cold", cold_outcome, cold_comp)
    cross_diff = (
        None
        if cross_comp.first_diff is None
        else {
            "row_index": cross_comp.first_diff.row_index,
            "model_number": cross_comp.first_diff.model_number,
            "column": cross_comp.first_diff.column,
            "abs_diff": cross_comp.first_diff.abs_diff,
            "ulp_diff": cross_comp.first_diff.ulp_diff,
        }
    )
    return {
        "case": "star/twin_studies",
        "cold_created_tables": cold_created,
        "warm": warm_rec,
        "cold": cold_rec,
        "cross_mode": {
            "status": cross_comp.status,
            "bit_identical": cross_comp.bit_identical,
            "ref_rows": cross_comp.ref_rows,
            "run_rows": cross_comp.run_rows,
            "first_diff": cross_diff,
        },
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-dir", default=None, help="Override MESA_DIR.")
    parser.add_argument(
        "--warm-ref", default=None, help="Warm MESA reference history path."
    )
    parser.add_argument(
        "--cold-ref", default=None, help="Cold MESA oracle history path."
    )
    parser.add_argument(
        "--work-dir", default=None, help="Optional output directory to retain."
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=2400.0,
        help="Per-run wall-clock timeout in seconds.",
    )
    parser.add_argument(
        "--json-out", default=None, help="Optional JSON output path."
    )
    parser.add_argument(
        "--markdown-out", default=None, help="Optional Markdown output path."
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 iff warm and cold match MESA bit-for-bit."""
    args = _build_parser().parse_args(argv)
    payload = _run_comparison(args)
    md = _format_markdown(payload)
    sys.stdout.write(md)
    sys.stdout.write("\n--- Warm Comparison ---\n")
    sys.stdout.write(payload["warm"]["report"])
    sys.stdout.write("\n--- Cold Comparison ---\n")
    sys.stdout.write(payload["cold"]["report"])

    if args.json_out is not None:
        p = pathlib.Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        p = pathlib.Path(args.markdown_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")

    ok = (
        payload["warm"]["bit_identical"]
        and payload["warm"]["termination_matches"]
        and payload["cold"]["bit_identical"]
        and not payload["cross_mode"]["bit_identical"]
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
