# SPDX-License-Identifier: GPL-3.0-or-later
"""Command-line interface for ``spyres map`` validation and lookup."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import NoReturn

from spyres.migrate import (
    check,
    extras_analyzer,
    lookup,
    regenerate,
    resolver,
    schema,
    store,
)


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
        "--unevidenced-ratchet",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional unevidenced ratchet TOML file (defaults to sibling "
            "migration_map_unevidenced_ratchet.toml if present)."
        ),
    )
    p_check.add_argument(
        "--ledger",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional spyres-exp-ledger/1 JSONL file to validate and "
            "cross-check against departure ledger_id entries."
        ),
    )
    p_check.add_argument(
        "--release-check",
        action="store_true",
        help=(
            "Fail on any departure with a live experiment flag or "
            "approval_status == 'proposed' (release tag gate, #2209)."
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
            "Emit deterministic unevidenced row counts as TOML "
            "[max_unevidenced] on stdout."
        ),
    )
    p_check.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output when validation passes.",
    )

    p_lookup = sub.add_parser(
        "lookup",
        help=(
            "Search MESA controls, columns, hooks, fields, routines, and "
            "internal writes."
        ),
    )
    p_lookup.add_argument(
        "query",
        help=(
            "Identifier or substring to search across MESA, Rust, Python, "
            "routine, and internal-write keys."
        ),
    )
    p_lookup.add_argument(
        "--kind",
        choices=list(lookup.LOOKUP_KINDS),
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

    p_resolve = sub.add_parser(
        "resolve",
        help=(
            "Resolve MESA inlist or rn case with provenance and conflict logs."
        ),
    )
    p_resolve.add_argument(
        "target",
        type=pathlib.Path,
        help="Entry inlist file or MESA case directory containing rn/inlist.",
    )
    p_resolve.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 root for .defaults baselines.",
    )
    p_resolve.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="SPEC",
        help="Explicit override namelist.key=val (triggers CFG-OVR-004).",
    )
    p_resolve.add_argument(
        "--acknowledge",
        action="append",
        default=[],
        metavar="WARNING_ID",
        help="Acknowledge warning ID in run_record policy metadata.",
    )
    p_resolve.add_argument(
        "--skip-optional",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Follow MESA_SKIP_OPTIONAL branches in rn scripts.",
    )
    p_resolve.add_argument(
        "--full-provenance",
        action="store_true",
        help="Include untouched .defaults entries in run_record provenance.",
    )
    p_resolve.add_argument(
        "--strict-config",
        action="store_true",
        help="Exit non-zero if any unacknowledged warn or error occurs.",
    )
    p_resolve.add_argument(
        "--strict-notes",
        action="store_true",
        help="Exit non-zero if any unacknowledged note-severity item occurs.",
    )
    p_resolve.add_argument(
        "--config",
        type=pathlib.Path,
        default=None,
        metavar="SPYRES_TOML",
        help="Explicit spyres-config/1 TOML file supplying [policy] settings.",
    )
    p_resolve.add_argument(
        "--run-record",
        type=pathlib.Path,
        default=None,
        metavar="PATH",
        help="Write spyres-run-record/1 JSON to PATH.",
    )
    p_resolve.add_argument(
        "--strict-unknown",
        action="store_true",
        help="Fail on controls missing from the V2-M1 migration map.",
    )
    p_resolve.add_argument(
        "--strict-missing",
        action="store_true",
        help="Fail when an active read_extra_*_inlist file is missing.",
    )
    p_resolve.add_argument(
        "--json",
        action="store_true",
        help="Emit full resolution and spyres-run-record/1 JSON on stdout.",
    )
    p_resolve.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress non-error terminal summaries.",
    )

    p_extras = sub.add_parser(
        "analyze-extras",
        help=(
            "Analyze run_star_extras.f90 / run_binary_extras.f90 custom "
            "routines, hooks, and s%%/b%% fields."
        ),
    )
    p_extras.add_argument(
        "path",
        type=pathlib.Path,
        help="MESA case/work directory or explicit Fortran extras file.",
    )
    p_extras.add_argument(
        "--suite",
        choices=("star", "binary", "astero"),
        default=None,
        help="MESA suite context (auto-detected when omitted).",
    )
    p_extras.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA 26.4.1 root for template/skeleton comparison.",
    )
    p_extras.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Migration map fragment directory "
            "(defaults to <repo-root>/benchmarks/migration_map)."
        ),
    )
    p_extras.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=None,
        help="Repository root used for default migration map lookup.",
    )
    p_extras.add_argument(
        "--allow-missing-template",
        action="store_true",
        help=(
            "Still extract hooks and fields when no MESA template root is "
            "available."
        ),
    )
    p_extras.add_argument(
        "--json",
        action="store_true",
        help="Emit extras analysis report JSON on stdout.",
    )

    p_regen = sub.add_parser(
        "regenerate",
        help=(
            "Regenerate repo-derived (and optional --mesa-dir) migration-map "
            "columns while preserving hand-edited fields."
        ),
    )
    _add_common_map_args(p_regen)
    p_regen.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Optional MESA 26.4.1 root to also check/refresh mesa_source "
            "references and internal_writes.toml."
        ),
    )
    p_regen.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if regenerating would change any fragment.",
    )
    p_regen.add_argument(
        "--json",
        action="store_true",
        help="Emit regeneration report JSON on stdout.",
    )
    p_regen.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress summary output when regeneration succeeds cleanly.",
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
    ratchet_path = (
        args.unevidenced_ratchet.resolve()
        if args.unevidenced_ratchet is not None
        else None
    )
    ledger_path = args.ledger.resolve() if args.ledger is not None else None
    report = check.check_migration_map(
        map_dir,
        repo_root,
        mesa_dir=mesa_dir,
        include_routines=not args.no_routines,
        github_snapshot=github_snapshot,
        unevidenced_ratchet=ratchet_path,
        ledger_path=ledger_path,
        release_mode=bool(args.release_check),
    )

    if ledger_path is None:
        print("no ledger given: 0 entries checked", file=sys.stderr)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    elif args.warning_counts:
        print("[max_unevidenced]")
        for bucket, count in sorted(report.unevidenced_by_kind_status.items()):
            print(f"{json.dumps(bucket)} = {count}")

    total_unevidenced = sum(report.unevidenced_by_kind_status.values())
    if total_unevidenced and (args.warning_counts or not args.quiet):
        if not args.json and not (args.quiet and not args.warning_counts):
            print(
                f"Migration map check: {total_unevidenced} unevidenced row(s) "
                f"tracked under {check.DEFAULT_UNEVIDENCED_ISSUE} across "
                f"{len(report.unevidenced_by_kind_status)} bucket(s).",
                file=sys.stderr,
            )

    if report.warnings:
        total_warnings = len(report.warnings)
        if not args.warning_counts:
            for idx, warn in enumerate(report.warnings, start=1):
                print(
                    f"WARNING [{idx}/{total_warnings}]: {warn}",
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
        ue_suffix = (
            f" ({total_unevidenced} unevidenced tracked under "
            f"{check.DEFAULT_UNEVIDENCED_ISSUE})"
            if total_unevidenced
            else ""
        )
        print(
            f"Migration map OK: {len(report.files_checked)} fragment(s), "
            f"{report.entry_count} row(s) "
            f"({report.routine_table_count} from routine_table, "
            f"{report.routine_override_count} override(s), "
            f"{report.deferred_issue_count} deferred issue(s)), "
            f"{report.internal_write_count} internal write(s){ue_suffix}."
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
        internal_writes=loaded.internal_writes,
        internal_write_origins=loaded.internal_write_origins,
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


def _run_resolve(args: argparse.Namespace) -> int:
    from spyres.migrate import conflict_rules, policy

    target = args.target.resolve()
    mesa_dir = args.mesa_dir.resolve() if args.mesa_dir is not None else None
    config_path = args.config.resolve() if args.config is not None else None
    run_record_path = (
        args.run_record.resolve() if args.run_record is not None else None
    )
    try:
        cli_acks = conflict_rules.validate_acknowledgements(args.acknowledge)
        if config_path is not None:
            policy.load_policy_config(config_path)
        result = resolver.resolve_target(
            target,
            mesa_dir=mesa_dir,
            overrides=args.override,
            skip_optional=args.skip_optional,
            strict_unknown_controls=args.strict_unknown,
            strict_missing_includes=args.strict_missing,
        )
        workspace_dir = target if target.is_dir() else target.parent
        cfg, evaluation = policy.resolve_effective_policy(
            result,
            workspace_dir=workspace_dir,
            config_path=config_path,
            cli_strict_config=args.strict_config,
            cli_strict_notes=args.strict_notes,
            cli_acknowledge=cli_acks,
        )
        include_defaults = (
            args.full_provenance or cfg.provenance_include_defaults
        )
        record = policy.build_run_record(
            result,
            evaluation,
            include_defaults=include_defaults,
        )
    except (
        conflict_rules.AcknowledgementValidationError,
        policy.PolicyConfigError,
    ) as exc:
        if args.json:
            payload = {
                "errors": [
                    {
                        "id": "CFG-POLICY-002",
                        "severity": "error",
                        "message": str(exc),
                        "details": {},
                    }
                ]
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"ERROR [CFG-POLICY-002]: {exc}", file=sys.stderr)
        return 1
    except resolver.InlistResolutionError as exc:
        if args.json:
            payload = {
                "errors": [
                    {
                        "id": exc.code,
                        "severity": "error",
                        "message": str(exc),
                        "details": exc.details,
                    }
                ]
            }
            print(json.dumps(payload, indent=2, sort_keys=True))
        print(f"ERROR [{exc.code}]: {exc}", file=sys.stderr)
        return 1

    if run_record_path is not None:
        policy.write_run_record(record, run_record_path)

    if args.json:
        out_payload = result.to_dict(include_defaults=include_defaults)
        out_payload["run_record"] = record
        print(json.dumps(out_payload, indent=2, sort_keys=True))

    unacked = evaluation.warnings_emitted
    has_err = bool(result.errors) or bool(evaluation.error_warnings)
    if has_err:
        for err in result.errors:
            print(f"ERROR [{err['id']}]: {err['message']}", file=sys.stderr)
        for ew in evaluation.error_warnings:
            print(f"ERROR [{ew['id']}]: {ew['message']}", file=sys.stderr)

    suppress_non_err = args.json or args.quiet or cfg.quiet_warnings
    if not suppress_non_err:
        for warn in unacked:
            sev = warn.get("severity", "warn")
            if sev == "error":
                continue
            label = "NOTE" if sev == "note" else "WARN"
            print(
                f"{label} [{warn['id']}]: {warn['message']}",
                file=sys.stderr,
            )
        if not unacked and not has_err:
            print(
                f"Resolved {len(result.stages)} stage(s), "
                f"{len(result.resolved)} control(s), digest "
                f"{result.config_digest_sha256[:12]}."
            )

    return evaluation.exit_code


def _infer_suite_for_dir(case_dir: pathlib.Path) -> str:
    src_dir = case_dir / "src"
    if (src_dir / "run_binary_extras.f90").is_file():
        return "binary"
    if "astero" in case_dir.parts:
        return "astero"
    star_path = src_dir / "run_star_extras.f90"
    if star_path.is_file():
        text = star_path.read_text(encoding="utf-8", errors="replace")
        if "set_star_astero_procs.inc" in text:
            return "astero"
    return "star"


def _print_extras_summary(
    report: extras_analyzer.ExtrasCaseReport | extras_analyzer.ExtrasFileReport,
) -> None:
    if isinstance(report, extras_analyzer.ExtrasCaseReport):
        print(
            f"Extras analysis ({report.suite}): {report.case_dir} "
            f"[template_checked={report.template_checked}]"
        )
        for fname, routines in sorted(report.custom_routines_by_file.items()):
            joined = ", ".join(routines) if routines else "(none)"
            print(f"  custom_routines[{fname}]: {joined}")
    else:
        print(
            f"Extras analysis ({report.suite}): {report.file_name} "
            f"[template_checked={report.template_checked}]"
        )
        joined = (
            ", ".join(report.custom_routines)
            if report.custom_routines
            else "(none)"
        )
        print(f"  custom_routines: {joined}")
    print(f"  other_hooks ({len(report.other_hooks)}):")
    for hook in report.other_hooks:
        print(
            f"    {hook.mesa_key} => {hook.target_routine} "
            f"[{hook.status}] ({hook.source_file}:{hook.line})"
        )
    print(f"  lifecycle_overrides ({len(report.lifecycle_overrides)}):")
    for ovr in report.lifecycle_overrides:
        print(f"    {ovr.mesa_key} -> {ovr.target_routine} [{ovr.status}]")
    written = report.written_fields
    read_only = report.read_only_fields
    print(f"  written_fields ({len(written)}):")
    for fld in written:
        print(
            f"    {fld.mesa_key} ({fld.access.value}: "
            f"w={fld.write_count}, r={fld.read_count}) [{fld.status}]"
        )
    print(f"  read_only_fields ({len(read_only)}):")
    for fld in read_only:
        print(f"    {fld.mesa_key} (r={fld.read_count}) [{fld.status}]")


def _run_analyze_extras(args: argparse.Namespace) -> int:
    repo_root = (
        args.repo_root.resolve()
        if args.repo_root is not None
        else store.default_repo_root()
    )
    map_dir = args.map_dir.resolve() if args.map_dir is not None else None
    mesa_dir = args.mesa_dir.resolve() if args.mesa_dir is not None else None
    target = args.path.resolve()

    try:
        report: (
            extras_analyzer.ExtrasCaseReport | extras_analyzer.ExtrasFileReport
        )
        if target.is_file():
            report = extras_analyzer.analyze_extras_file(
                target,
                suite=args.suite,
                mesa_dir=mesa_dir,
                map_dir=map_dir,
                repo_root=repo_root,
            )
        elif target.is_dir():
            suite = args.suite or _infer_suite_for_dir(target)
            report = extras_analyzer.analyze_case(
                suite,
                target,
                mesa_dir=mesa_dir,
                map_dir=map_dir,
                repo_root=repo_root,
                require_template=not args.allow_missing_template,
            )
        else:
            print(f"ERROR: target not found: {args.path}", file=sys.stderr)
            return 1
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        _print_extras_summary(report)
    return 0


def _run_regenerate(args: argparse.Namespace) -> int:
    repo_root, map_dir, github_snapshot = _resolve_common_paths(args)
    mesa_dir = args.mesa_dir.resolve() if args.mesa_dir is not None else None
    report = regenerate.regenerate_migration_map(
        map_dir,
        repo_root,
        mesa_dir=mesa_dir,
        check_only=args.check,
        include_routines=not args.no_routines,
        github_snapshot=github_snapshot,
    )

    if args.json:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))

    for err in report.errors:
        print(f"ERROR: {err}", file=sys.stderr)

    if not args.json and not args.quiet:
        for chg in report.changes:
            verb = "WOULD UPDATE" if args.check else "UPDATED"
            print(
                f"{verb} {chg.fragment} ({chg.entry_id}).{chg.field}: "
                f"{chg.old_value!r} -> {chg.new_value!r}"
            )
        if report.ok:
            action = "up to date" if args.check else "updated"
            print(
                f"Migration map regenerate OK ({action}): "
                f"{len(report.fragments_checked)} fragment(s), "
                f"{len(report.changes)} field change(s), "
                f"{report.routine_table_checked} routine_table row(s), "
                f"{report.internal_writes_checked} internal write(s)."
            )
        elif args.check and report.fragments_changed:
            joined = ", ".join(report.fragments_changed)
            print(
                f"Migration map regenerate --check failed: "
                f"{len(report.changes)} change(s) pending in {joined}. "
                "Run `spyres map regenerate`.",
                file=sys.stderr,
            )

    return 0 if report.ok else 1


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
        * ``regenerate``: Exit ``0`` when up to date or regenerated cleanly,
          and ``1`` on errors or when ``--check`` detects pending edits.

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
    if args.map_command == "resolve":
        return _run_resolve(args)
    if args.map_command == "analyze-extras":
        return _run_analyze_extras(args)
    if args.map_command == "regenerate":
        return _run_regenerate(args)
    parser.print_help(sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
