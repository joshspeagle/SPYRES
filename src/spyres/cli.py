# SPDX-License-Identifier: GPL-3.0-or-later
"""Top-level ``spyres`` command-line interface."""

from __future__ import annotations

import argparse
import sys
from typing import NoReturn


class _DiffArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping usage errors on ``spyres diff`` to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _diff_main(argv: list[str]) -> int:
    """Dispatch ``spyres diff`` bitwise comparison subcommands."""
    if argv and argv[0] == "mod":
        from spyres.testing.compare.mod import cli as mod_cli

        return mod_cli.main(argv[1:], prog="spyres diff mod")
    if argv and argv[0] == "history":
        from spyres.testing.compare.history import cli as history_cli

        return history_cli.main(argv[1:], prog="spyres diff history")
    if argv and argv[0] == "artifacts":
        from spyres.testing.compare import _artifacts_cli

        return _artifacts_cli.main(argv[1:], prog="spyres diff artifacts")
    if argv and argv[0] == "restart":
        from spyres.testing.harness import _restart_cli

        return _restart_cli.main(argv[1:], prog="spyres diff restart")

    parser = _DiffArgParser(
        prog="spyres diff",
        description="Compare MESA and SPYRES outputs byte- or bit-for-bit.",
    )
    sub = parser.add_subparsers(dest="diff_command")
    sub.add_parser(
        "mod",
        help="Compare two ASCII .mod files at byte and binary64 precision.",
    )
    sub.add_parser(
        "history",
        help="Compare history logs bit-for-bit between reference and run.",
    )
    sub.add_parser(
        "artifacts",
        help="Compare non-history outputs (.mod, profiles, photos) in dirs.",
    )
    sub.add_parser(
        "restart",
        help=(
            "Compare a photo-restarted final .mod and history against full run."
        ),
    )
    parser.parse_args(argv)
    parser.print_help(sys.stderr)
    return 1


def _dev_extra_unavailable(command: str, exc: ImportError) -> int:
    print(
        f"error: 'spyres {command}' requires the [dev] extra and a SPYRES "
        f"checkout (pip install -e '.[dev]'): {exc}\n"
        "For user MESA directories, use 'spyres trace' and "
        "'spyres diff {mod,history,artifacts,restart}'.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    """Dispatch top-level ``spyres`` CLI subcommands.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit status (``0`` on success).
    """
    args_list = list(sys.argv[1:] if argv is None else argv)
    if args_list and args_list[0] == "data":
        from spyres.data import cli as data_cli

        return data_cli.main(args_list[1:])
    if args_list and args_list[0] == "trace":
        from spyres.testing.harness.cli import trace as cli_trace

        return cli_trace.trace_main(args_list[1:])
    if args_list and args_list[0] == "harness":
        try:
            from spyres.testing.harness.cli import harness as cli_harness
        except ImportError as exc:
            return _dev_extra_unavailable("harness", exc)

        try:
            return cli_harness.harness_main(args_list[1:])
        except FileNotFoundError as exc:
            print(
                f"error: 'spyres harness' requires a SPYRES checkout manifest: "
                f"{exc}\n"
                "For user MESA directories, use 'spyres trace' and "
                "'spyres diff {mod,history,artifacts,restart}'.",
                file=sys.stderr,
            )
            return 1
    if args_list and args_list[0] == "diff":
        return _diff_main(args_list[1:])
    if args_list and args_list[0] == "dashboard":
        try:
            from spyres.testing.dashboard import dashboard
        except ImportError as exc:
            return _dev_extra_unavailable("dashboard", exc)

        try:
            return dashboard.dashboard_main(args_list[1:])
        except FileNotFoundError as exc:
            print(
                f"error: 'spyres dashboard' requires a SPYRES checkout: {exc}",
                file=sys.stderr,
            )
            return 1
    if args_list and args_list[0] == "plot":
        from spyres.plotting import cli as plot_cli

        return plot_cli.main(args_list[1:])
    if args_list and args_list[0] == "map":
        from spyres.migrate import cli as migrate_cli

        return migrate_cli.main(args_list[1:])
    if args_list and args_list[0] == "convert":
        from spyres.migrate import convert as convert_cli

        return convert_cli.main(args_list[1:])
    if args_list and args_list[0] == "extras":
        from spyres.migrate import extras_skeleton

        return extras_skeleton.main(args_list[1:])
    if args_list and args_list[0] == "run":
        from spyres import run as run_cli

        return run_cli.main(args_list[1:])

    parser = argparse.ArgumentParser(
        prog="spyres",
        description="SPYRES command-line utilities.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the installed SPYRES version and exit.",
    )
    sub = parser.add_subparsers(dest="command")
    sub.add_parser(
        "data",
        help="Download, verify, or inspect SPYRES physics & test bundles.",
    )
    sub.add_parser(
        "trace",
        help="Run a star, binary, or astero case and stream MESA history logs.",
    )
    sub.add_parser(
        "harness",
        help="Generate the 106-case reference table or run trajectory gates.",
    )
    sub.add_parser(
        "diff",
        help="Compare MESA and SPYRES outputs bit- or cell-for-cell.",
    )
    sub.add_parser(
        "dashboard",
        help="Generate or validate the MESA 26.4.1 progress dashboard.",
    )
    sub.add_parser(
        "plot",
        help="Render MESA 26.4.1 comparison and radial profile figures.",
    )
    sub.add_parser(
        "map",
        help="Validate and inspect MESA-to-SPYRES migration maps.",
    )
    sub.add_parser(
        "convert",
        help=(
            "Convert a MESA 26.4.1 work directory into spyres-config/1 TOML."
        ),
    )
    sub.add_parser(
        "extras",
        help="Generate Rust and Python skeletons from MESA extras files.",
    )
    sub.add_parser(
        "run",
        help=(
            "Run a spyres-config/1 TOML file or MESA work directory natively."
        ),
    )
    parsed = parser.parse_args(args_list)
    if parsed.version:
        import spyres
        from spyres.data import fetch

        ref = fetch.load_upstream_reference()
        print(f"{spyres.__version__} (upstream: {ref.summary_line()})")
        return 0
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
