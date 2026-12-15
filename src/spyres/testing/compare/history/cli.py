# SPDX-License-Identifier: GPL-3.0-or-later
"""CLI entry point for full-history bit-identity comparison."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections.abc import Collection
from typing import Any, NoReturn

from spyres.testing.compare.history import case_diff as _hist_case_diff
from spyres.testing.compare.history import diff as _hist_diff
from spyres.testing.compare.history import report as _hist_report
from spyres.testing.compare.history import types as _hist_types

_VALID_SUITES: tuple[str, ...] = ("star", "binary", "astero")


class _CliParser(argparse.ArgumentParser):
    """ArgumentParser subclass exiting with code 1 on usage errors."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _build_cli_parser(
    prog: str = "python -m spyres.testing.compare.history",
) -> argparse.ArgumentParser:
    parser = _CliParser(
        prog=prog,
        description=(
            "Compare SPYRES history logs bit-for-bit against MESA 26.4.1 "
            "or user reference histories."
        ),
    )
    parser.add_argument(
        "--suite",
        choices=_VALID_SUITES,
        default="",
        help="Suite name ('star', 'binary', or 'astero').",
    )
    parser.add_argument(
        "--case",
        default="",
        help="Case name (or '<suite>/<case>' when --suite is omitted).",
    )
    parser.add_argument(
        "--ref",
        default=None,
        help=(
            "Optional explicit reference directory or file. Defaults to "
            "<mesa_histories>/runs/<suite>/<case>."
        ),
    )
    parser.add_argument(
        "--run",
        default=None,
        help="SPYRES run directory or history file.",
    )
    parser.add_argument(
        "--batch-dir",
        default=None,
        help=(
            "Batch mode: work root containing <suite>/<case>/ subdirectories "
            "to compare."
        ),
    )
    parser.add_argument(
        "--cases",
        nargs="*",
        default=None,
        help="Optional '<suite>/<case>' filter list for --batch-dir.",
    )
    parser.add_argument(
        "--astero-tracks-dir",
        default=None,
        help="Optional override directory for astero track_NNNN.data files.",
    )
    parser.add_argument(
        "--no-astero-tracks",
        action="store_true",
        help=(
            "Skip astero per-track checks and emit 'subset_identical' (exit 3)."
        ),
    )
    parser.add_argument(
        "--prefix-only",
        action="store_true",
        help="Compare only covered models and parts (emits exit 3 on match).",
    )
    parser.add_argument(
        "--exact-row-match",
        dest="exact_row_match",
        action="store_true",
        default=True,
        help="Require identical row counts and model ordering (default).",
    )
    parser.add_argument(
        "--no-exact-row-match",
        dest="exact_row_match",
        action="store_false",
        help=(
            "Diagnostic mode: check reference rows only and emit "
            "'subset_identical' (exit 3) instead of 'bit_identical'."
        ),
    )
    parser.add_argument(
        "--strict-headers",
        action="store_true",
        help=(
            "Also compare build/run provenance header keys (date, compiler, "
            "build, MESA_SDK_version, math_backend)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON to stdout.",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Write machine-readable JSON output to this path.",
    )
    return parser


def _parse_suite_case(suite: str, case: str) -> tuple[str, str]:
    if not suite and "/" in case:
        s_part, _, c_part = case.partition("/")
        return s_part, c_part
    return suite, case


def _exit_code_for_status(status: _hist_types.StatusType) -> int:
    if status == "bit_identical":
        return 0
    if status in ("prefix_identical", "subset_identical"):
        return _hist_types.EXIT_PARTIAL_IDENTICAL
    if status in ("diverged", "no_history"):
        return 2
    return 1


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "python -m spyres.testing.compare.history",
) -> int:
    """CLI entry point for ``spyres.testing.compare.history``.

    Args:
        argv: Optional CLI argument list.
        prog: Program name printed in usage and error messages.

    Returns:
        Exit code: ``0`` only when full ``bit_identical``; ``3``
        (``EXIT_PARTIAL_IDENTICAL``) when ``prefix_identical`` or
        ``subset_identical``; ``2`` on divergence or ``no_history``; ``1`` on
        error or invalid CLI usage.
    """
    ns = _build_cli_parser(prog=prog).parse_args(argv)
    ignored_keys: Collection[str] = (
        () if ns.strict_headers else _hist_types.DEFAULT_IGNORED_HEADER_KEYS
    )
    if ns.batch_dir is not None:
        try:
            from spyres.testing.harness import case_manifest

            manifest = case_manifest.load_case_manifest()
        except (ImportError, FileNotFoundError) as exc:
            print(
                f"error: --batch-dir requires the [dev] checkout manifest: "
                f"{exc}",
                file=sys.stderr,
            )
            return 1
        batch_root = pathlib.Path(ns.batch_dir)
        wanted = set(ns.cases or ())
        results: list[_hist_types.FullHistoryComparison] = []
        for entry in manifest.cases:
            label = f"{entry.suite}/{entry.case}"
            if wanted and label not in wanted and entry.case not in wanted:
                continue
            rdir = batch_root / entry.suite / entry.case
            if not rdir.is_dir():
                miss_part = _hist_diff._error_part(
                    "LOGS/history.data",
                    None,
                    str(rdir),
                    "full",
                    "missing_run_dir",
                    f"missing run directory: {rdir}",
                    status="error",
                )
                results.append(
                    _hist_case_diff._aggregate_case_comparison(
                        entry.suite,
                        entry.case,
                        (miss_part,),
                        None,
                        prefix_only=bool(ns.prefix_only),
                        exact_row_match=bool(ns.exact_row_match),
                        ignored_header_keys=ignored_keys,
                        include_astero_tracks=not ns.no_astero_tracks,
                    )
                )
                continue
            results.append(
                _hist_case_diff.compare_case_runs(
                    ns.ref,
                    rdir,
                    suite=entry.suite,
                    case=entry.case,
                    astero_tracks_dir=ns.astero_tracks_dir,
                    include_astero_tracks=not ns.no_astero_tracks,
                    prefix_only=bool(ns.prefix_only),
                    exact_row_match=bool(ns.exact_row_match),
                    ignored_header_keys=ignored_keys,
                )
            )
        payload: dict[str, Any] = {
            "summary": {
                "total": len(results),
                "bit_identical": sum(
                    1 for r in results if r.status == "bit_identical"
                ),
                "prefix_identical": sum(
                    1 for r in results if r.status == "prefix_identical"
                ),
                "subset_identical": sum(
                    1 for r in results if r.status == "subset_identical"
                ),
                "diverged": sum(1 for r in results if r.status == "diverged"),
                "error": sum(1 for r in results if r.status == "error"),
                "no_history": sum(
                    1 for r in results if r.status == "no_history"
                ),
            },
            "cases": [_hist_types.comparison_to_dict(r) for r in results],
        }
        txt = json.dumps(payload, indent=2, allow_nan=False) + "\n"
        if ns.json_out:
            out_p = pathlib.Path(ns.json_out)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(txt, encoding="utf-8")
        if ns.json:
            sys.stdout.write(txt)
        else:
            for comp in results:
                sys.stdout.write(_hist_report.format_report(comp))
        if any(r.status == "error" for r in results):
            return 1
        if any(r.status in ("diverged", "no_history") for r in results):
            return 2
        if any(
            r.status in ("prefix_identical", "subset_identical")
            for r in results
        ):
            return _hist_types.EXIT_PARTIAL_IDENTICAL
        return 0 if results else 1

    if ns.run is None:
        print(
            "error: --run is required unless --batch-dir is given",
            file=sys.stderr,
        )
        return 1
    suite, case = _parse_suite_case(ns.suite, ns.case)
    if ns.ref is None and (not suite or not case):
        print(
            "error: pass --suite and --case (or --ref) to locate reference",
            file=sys.stderr,
        )
        return 1

    comp = _hist_case_diff.compare_case_runs(
        ns.ref,
        ns.run,
        suite=suite,
        case=case,
        astero_tracks_dir=ns.astero_tracks_dir,
        include_astero_tracks=not ns.no_astero_tracks,
        prefix_only=bool(ns.prefix_only),
        exact_row_match=bool(ns.exact_row_match),
        ignored_header_keys=ignored_keys,
    )
    txt = (
        json.dumps(
            _hist_types.comparison_to_dict(comp), indent=2, allow_nan=False
        )
        + "\n"
    )
    if ns.json_out:
        out_p = pathlib.Path(ns.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(txt, encoding="utf-8")
    if ns.json:
        sys.stdout.write(txt)
    else:
        sys.stdout.write(_hist_report.format_report(comp))
    return _exit_code_for_status(comp.status)


if __name__ == "__main__":
    raise SystemExit(main())
