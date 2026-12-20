# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line interface for ``spyres map`` migration-map checks."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import NoReturn

from spyres.migrate import check, store


class _MapArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping usage errors on ``spyres map`` to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def build_parser(prog: str = "spyres map") -> argparse.ArgumentParser:
    """Construct the ``argparse.ArgumentParser`` for ``spyres map``.

    Args:
        prog: Program name displayed in usage and help text.

    Returns:
        Configured argument parser with the ``check`` subcommand.
    """
    parser = _MapArgParser(
        prog=prog,
        description="Validate and inspect MESA-to-SPYRES migration maps.",
    )
    sub = parser.add_subparsers(dest="map_command")

    p_check = sub.add_parser(
        "check",
        help="Validate TOML fragments, schema invariants, and Rust targets.",
    )
    p_check.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Migration map fragment directory "
            "(defaults to <repo-root>/benchmarks/migration_map)."
        ),
    )
    p_check.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root used to resolve rust_target paths.",
    )
    p_check.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional MESA 26.4.1 root to verify mesa_source files and lines."
        ),
    )
    p_check.add_argument(
        "--github-snapshot",
        type=pathlib.Path,
        default=None,
        help=(
            "Offline GitHub snapshot JSON path "
            "(defaults to <repo-root>/benchmarks/dashboard/"
            "github_snapshot.json)."
        ),
    )
    p_check.add_argument(
        "--no-routines",
        action="store_true",
        help=(
            "Skip automatic routine_table wiring and validate TOML fragments "
            "only."
        ),
    )
    p_check.add_argument(
        "--evidence-allowlist",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional transitional allowlist TOML file for source-path "
            "evidence warnings (defaults to sibling "
            "migration_map_evidence_allowlist.toml if present)."
        ),
    )
    output_group = p_check.add_mutually_exclusive_group()
    output_group.add_argument(
        "--json",
        action="store_true",
        help="Emit validation report JSON on stdout.",
    )
    output_group.add_argument(
        "--warning-counts",
        action="store_true",
        help=(
            "Emit deterministic per-fragment allowlisted warning counts as "
            "TOML [fragment_max_warnings] on stdout."
        ),
    )
    p_check.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output when validation passes.",
    )
    return parser


def _run_check(args: argparse.Namespace) -> int:
    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else store.default_repo_root()
    )
    map_dir = (
        args.map_dir.resolve()
        if args.map_dir is not None
        else store.default_map_dir(repo_root)
    )
    mesa_dir = args.mesa_dir.resolve() if args.mesa_dir is not None else None
    github_snapshot = (
        args.github_snapshot.resolve()
        if args.github_snapshot is not None
        else None
    )
    allowlist_path = (
        args.evidence_allowlist.resolve()
        if args.evidence_allowlist is not None
        else None
    )
    report = check.check_migration_map(
        map_dir,
        repo_root,
        mesa_dir=mesa_dir,
        include_routines=not args.no_routines,
        github_snapshot=github_snapshot,
        evidence_allowlist=allowlist_path,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    elif args.warning_counts:
        print("[fragment_max_warnings]")
        for frag, count in sorted(report.warnings_by_fragment.items()):
            print(f"{json.dumps(frag)} = {count}")

    if report.warnings:
        total_warnings = len(report.warnings)
        if args.warning_counts:
            if not args.quiet:
                print(
                    f"Migration map check: {total_warnings} allowlisted "
                    f"evidence warning(s) across "
                    f"{len(report.warnings_by_fragment)} fragment(s) pending "
                    "V2-M7 (#2004).",
                    file=sys.stderr,
                )
        else:
            for idx, warn in enumerate(report.warnings, start=1):
                print(
                    f"WARNING [{idx}/{total_warnings}]: {warn}",
                    file=sys.stderr,
                )
            print(
                f"Migration map check: {total_warnings} allowlisted "
                "evidence warning(s) pending V2-M7 (#2004).",
                file=sys.stderr,
            )

    if not report.ok:
        for err in report.errors:
            print(f"ERROR: {err}", file=sys.stderr)
        print(
            f"Migration map check failed with {len(report.errors)} error(s).",
            file=sys.stderr,
        )
        return 1

    if not args.json and not args.warning_counts and not args.quiet:
        warn_suffix = (
            f" ({len(report.warnings)} warning(s))" if report.warnings else ""
        )
        print(
            f"Migration map OK: {len(report.files_checked)} fragment(s), "
            f"{report.entry_count} row(s) "
            f"({report.routine_table_count} from routine_table, "
            f"{report.routine_override_count} override(s), "
            f"{report.deferred_issue_count} deferred issue(s)), "
            f"{report.internal_write_count} internal write(s){warn_suffix}."
        )
    return 0


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "spyres map",
) -> int:
    """Run the ``spyres map`` CLI entrypoint.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
        prog: Program name passed to the argument parser.

    Returns:
        Exit code ``0`` when checks pass, ``1`` on validation or usage errors.
    """
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if args.map_command == "check":
        return _run_check(args)
    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
