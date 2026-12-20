# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line interface for ``spyres map`` validation and lookup."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import NoReturn

from spyres.migrate import check, lookup, schema, store


class _MapArgParser(argparse.ArgumentParser):
    """ArgumentParser mapping usage errors on ``spyres map`` to exit 1."""

    def error(self, message: str) -> NoReturn:
        self.print_usage(sys.stderr)
        self.exit(1, f"{self.prog}: error: {message}\n")


def _add_common_map_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Migration map fragment directory "
            "(defaults to <repo-root>/benchmarks/migration_map)."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root used to resolve rust_target paths.",
    )
    parser.add_argument(
        "--github-snapshot",
        type=pathlib.Path,
        default=None,
        help=(
            "Offline GitHub snapshot JSON path "
            "(defaults to <repo-root>/benchmarks/dashboard/"
            "github_snapshot.json)."
        ),
    )
    parser.add_argument(
        "--no-routines",
        action="store_true",
        help=(
            "Skip automatic routine_table wiring and read TOML fragments only."
        ),
    )


def build_parser(prog: str = "spyres map") -> argparse.ArgumentParser:
    """Construct the ``argparse.ArgumentParser`` for ``spyres map``.

    Args:
        prog: Program name displayed in usage and help text.

    Returns:
        Configured argument parser with ``check`` and ``lookup`` subcommands.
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
    _add_common_map_args(p_check)
    p_check.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional MESA 26.4.1 root to verify mesa_source files and lines."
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

    p_lookup = sub.add_parser(
        "lookup",
        help="Search MESA controls, columns, hooks, fields, and routines.",
    )
    p_lookup.add_argument(
        "query",
        help=(
            "Identifier or substring to search across MESA, Rust, Python, "
            "and routine keys."
        ),
    )
    p_lookup.add_argument(
        "--kind",
        choices=[k.value for k in schema.EntryKind],
        default=None,
        help="Filter results to one migration-map entry kind.",
    )
    p_lookup.add_argument(
        "--status",
        choices=[s.value for s in schema.MigrationStatus],
        default=None,
        help="Filter results to one migration status.",
    )
    p_lookup.add_argument(
        "--exact",
        action="store_true",
        help="Match full identifiers/keys rather than substrings.",
    )
    p_lookup.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of matches to return.",
    )
    _add_common_map_args(p_lookup)
    p_lookup.add_argument(
        "--json",
        action="store_true",
        help="Emit lookup results as JSON on stdout.",
    )
    return parser


def _resolve_common_paths(
    args: argparse.Namespace,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path | None]:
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
    github_snapshot = (
        args.github_snapshot.resolve()
        if args.github_snapshot is not None
        else None
    )
    return (repo_root, map_dir, github_snapshot)


def _run_check(args: argparse.Namespace) -> int:
    repo_root, map_dir, github_snapshot = _resolve_common_paths(args)
    mesa_dir = args.mesa_dir.resolve() if args.mesa_dir is not None else None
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


def _run_lookup(
    args: argparse.Namespace, parser: argparse.ArgumentParser
) -> int:
    if not str(args.query).strip():
        parser.error("query must not be empty")
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must be non-negative")

    repo_root, map_dir, github_snapshot = _resolve_common_paths(args)
    if not repo_root.is_dir():
        print(
            f"ERROR: repository root is not a directory: {repo_root}",
            file=sys.stderr,
        )
        return 1

    try:
        loaded = store.load_migration_map(
            map_dir,
            repo_root=repo_root,
            include_routines=not args.no_routines,
            github_snapshot=github_snapshot,
        )
    except store.MigrationLoadError as exc:
        for err_line in str(exc).splitlines():
            print(f"ERROR: {err_line}", file=sys.stderr)
        return 1

    report = lookup.build_lookup_report(
        loaded.entries,
        loaded.entry_origins,
        args.query,
        kind=args.kind,
        status=args.status,
        exact=args.exact,
        limit=args.limit,
        map_dir=str(map_dir),
        repo_root=str(repo_root),
    )
    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        print(lookup.format_lookup_text(report))
    return 0 if report.matches else 1


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "spyres map",
) -> int:
    """Run the ``spyres map`` CLI entrypoint.

    Subcommands:
        * ``check``: Exit ``0`` when checks pass, ``1`` on validation/usage
          errors.
        * ``lookup``: Exit ``0`` when at least one entry matches, and ``1`` on
          zero matches, invalid arguments, or map load failures.

    Args:
        argv: Optional CLI argument list (defaults to ``sys.argv[1:]``).
        prog: Program name passed to the argument parser.

    Returns:
        Exit code ``0`` on success, ``1`` on validation, load, or usage errors.
    """
    parser = build_parser(prog=prog)
    args = parser.parse_args(argv)
    if args.map_command == "check":
        return _run_check(args)
    if args.map_command == "lookup":
        return _run_lookup(args, parser)
    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
