#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check extras-analyzer agreement against ``extras_routines.toml``.

Runs ``spyres.migrate.extras_analyzer.analyze_case`` across every manifest case
listed in ``benchmarks/history_harness/extras_routines.toml`` against a MESA
26.4.1 tree and checks:

1. Custom routines per extras file match ``extras_routines.toml`` via the
   shared rule in ``spyres.migrate.extras_analyzer.custom_routines`` (also
   called by ``tests/case_extras/routine_diff.py``).
2. Every observed ``other_*`` hook binding resolves in the migration map.
3. Summary counts for lifecycle overrides (unmapped
   ``simplex_solar_calibration`` callbacks tracked in ``#2015``) and
   ``s%``/``b%`` member accesses cross-referenced against the migration map.

Usage:
    python scripts/audit/check_extras_analyzer_agreement.py --mesa-dir PATH
    python scripts/audit/check_extras_analyzer_agreement.py --check --json
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import pathlib
import sys
import tomllib
from collections.abc import Sequence
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from spyres.data import fetch  # noqa: E402
from spyres.migrate import extras_analyzer, store  # noqa: E402

DEFAULT_MANIFEST_REL = "benchmarks/history_harness/extras_routines.toml"
UNMAPPED_LIFECYCLE_ISSUE = "#2015"


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    """Return a deterministically sorted plain dict from a string counter."""
    return {key: counter[key] for key in sorted(counter)}


def _resolve_mesa_dir(explicit: pathlib.Path | None) -> pathlib.Path:
    """Resolve the MESA root directory or raise ``FileNotFoundError``."""
    if explicit is not None:
        candidate = explicit.expanduser().resolve()
    else:
        env_raw = os.environ.get("MESA_DIR", "").strip()
        if env_raw:
            candidate = pathlib.Path(env_raw).expanduser().resolve()
        else:
            candidate = fetch.resolve_mesa_test_inputs_dir().resolve()
    marker = candidate / "star" / "work" / "src" / "run_star_extras.f90"
    if not marker.is_file():
        raise FileNotFoundError(
            f"MESA directory {candidate} lacks star/work/src/"
            "run_star_extras.f90"
        )
    return candidate


def check_agreement(
    *,
    mesa_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    map_dir: pathlib.Path,
) -> dict[str, Any]:
    """Run ``extras_analyzer`` across all manifest cases and summarize results.

    Args:
        mesa_dir: Root directory containing ``<suite>/work/src`` and
            ``<suite>/test_suite``.
        manifest_path: Path to ``extras_routines.toml``.
        map_dir: Path to migration-map TOML fragments directory.

    Returns:
        Deterministic dictionary summarizing agreement and map resolution.

    Raises:
        FileNotFoundError: If ``manifest_path`` or ``map_dir`` does not exist.
        ValueError: If manifest structure or suite names are invalid.
    """
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not map_dir.is_dir():
        raise FileNotFoundError(f"Migration map directory not found: {map_dir}")

    raw_manifest = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    cases = raw_manifest.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{manifest_path.name}: 'cases' must be non-empty")

    mmap = store.load_migration_map(map_dir)

    suite_counts: collections.Counter[str] = collections.Counter()
    missing_case_dirs: list[str] = []
    mismatches: list[str] = []
    unmapped_other_hooks: list[str] = []
    unmapped_lifecycle_overrides: list[str] = []

    custom_routines_total = 0
    cases_matched = 0
    other_hook_bindings_total = 0
    other_hook_binding_status: collections.Counter[str] = collections.Counter()
    unique_other_hook_status: dict[str, str] = {}
    lifecycle_override_count = 0
    field_access_rows_total = 0
    unique_field_meta: dict[str, tuple[str, str, bool]] = {}

    for entry in cases:
        if not isinstance(entry, dict):
            raise ValueError(
                f"{manifest_path.name}: each case entry must be a table"
            )
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        if suite not in extras_analyzer.EXTRAS_FILES:
            raise ValueError(f"Unknown suite {suite!r} in {case_name}")
        suite_counts[suite] += 1
        label = f"{suite}/{case_name}"
        case_dir = mesa_dir / suite / "test_suite" / case_name
        if not case_dir.is_dir():
            missing_case_dirs.append(label)
            continue

        report = extras_analyzer.analyze_case(
            suite,
            case_dir,
            mesa_dir=mesa_dir,
            migration_map=mmap,
        )

        expected_by_file: dict[str, list[str]] = {
            fname: [] for fname in report.custom_routines_by_file
        }
        raw_routines = entry.get("routines", [])
        if not isinstance(raw_routines, list):
            raise ValueError(f"{label}: 'routines' must be a list")
        for r_entry in raw_routines:
            if not isinstance(r_entry, dict):
                raise ValueError(f"{label}: routine entries must be tables")
            expected_by_file.setdefault(str(r_entry["file"]), []).append(
                str(r_entry["name"])
            )
        expected_norm = {
            fname: tuple(sorted(names))
            for fname, names in expected_by_file.items()
        }
        custom_routines_total += sum(len(v) for v in expected_norm.values())

        if report.custom_routines_by_file == expected_norm:
            cases_matched += 1
        else:
            mismatches.append(
                f"{label}: got {report.custom_routines_by_file!r} "
                f"!= expected {expected_norm!r}"
            )

        for hook in report.other_hooks:
            other_hook_bindings_total += 1
            other_hook_binding_status[hook.status] += 1
            unique_other_hook_status[hook.mesa_key] = hook.status
            if not hook.mapped:
                unmapped_other_hooks.append(f"{label}: {hook.mesa_key}")

        for ovr in report.lifecycle_overrides:
            lifecycle_override_count += 1
            if not ovr.mapped:
                unmapped_lifecycle_overrides.append(f"{label}: {ovr.mesa_key}")

        for fld in report.field_accesses:
            field_access_rows_total += 1
            unique_field_meta[fld.mesa_key] = (
                fld.map_kind,
                fld.status,
                fld.mapped,
            )

    unique_other_status_counts = collections.Counter(
        unique_other_hook_status.values()
    )
    field_map_kind_counts = collections.Counter(
        meta[0] for meta in unique_field_meta.values()
    )
    field_status_counts = collections.Counter(
        meta[1] for meta in unique_field_meta.values()
    )
    mapped_field_keys = sum(1 for meta in unique_field_meta.values() if meta[2])
    unmapped_field_keys = len(unique_field_meta) - mapped_field_keys
    cases_total = len(cases)
    ok = not missing_case_dirs and not mismatches and not unmapped_other_hooks

    return {
        "ok": ok,
        "cases_total": cases_total,
        "cases_matched": cases_matched,
        "cases_mismatched": len(mismatches),
        "missing_case_dirs": sorted(missing_case_dirs),
        "suite_counts": _sorted_counts(suite_counts),
        "custom_routines_total": custom_routines_total,
        "mismatches": sorted(mismatches),
        "other_hook_bindings_total": other_hook_bindings_total,
        "unique_other_hooks": len(unique_other_hook_status),
        "other_hook_binding_status": _sorted_counts(other_hook_binding_status),
        "unique_other_hook_status": _sorted_counts(unique_other_status_counts),
        "unmapped_other_hooks": sorted(unmapped_other_hooks),
        "lifecycle_override_count": lifecycle_override_count,
        "unmapped_lifecycle_overrides": sorted(unmapped_lifecycle_overrides),
        "field_access_rows_total": field_access_rows_total,
        "unique_field_keys": len(unique_field_meta),
        "mapped_field_keys": mapped_field_keys,
        "unmapped_field_keys": unmapped_field_keys,
        "field_map_kind_counts": _sorted_counts(field_map_kind_counts),
        "field_status_counts": _sorted_counts(field_status_counts),
    }


def _format_text(summary: dict[str, Any]) -> str:
    """Format an agreement summary into concise deterministic text lines."""
    lines = [
        (
            f"cases: {summary['cases_matched']}/{summary['cases_total']} "
            f"matched (suites={summary['suite_counts']}, "
            f"missing={len(summary['missing_case_dirs'])}, "
            f"mismatches={summary['cases_mismatched']})"
        ),
        f"custom_routines_compared: {summary['custom_routines_total']}",
        (
            f"other_hooks: bindings={summary['other_hook_bindings_total']}, "
            f"unique={summary['unique_other_hooks']}, "
            f"unmapped={len(summary['unmapped_other_hooks'])}"
        ),
        f"  other_hook_binding_status: {summary['other_hook_binding_status']}",
        f"  unique_other_hook_status: {summary['unique_other_hook_status']}",
        (
            "lifecycle_overrides: "
            f"total={summary['lifecycle_override_count']}, "
            f"unmapped={len(summary['unmapped_lifecycle_overrides'])}"
            + (
                f" (tracked in {UNMAPPED_LIFECYCLE_ISSUE})"
                if summary["unmapped_lifecycle_overrides"]
                else ""
            )
        ),
        (
            f"field_accesses: rows={summary['field_access_rows_total']}, "
            f"unique_keys={summary['unique_field_keys']}, "
            f"mapped={summary['mapped_field_keys']}, "
            f"unmapped={summary['unmapped_field_keys']}"
        ),
        f"  field_map_kind_counts: {summary['field_map_kind_counts']}",
        f"  field_status_counts: {summary['field_status_counts']}",
    ]
    if summary["ok"]:
        lines.append(
            f"OK: {summary['cases_matched']}/{summary['cases_total']} cases "
            "agree with extras_routines.toml and all observed other_* hooks "
            "resolve in the migration map."
        )
    else:
        lines.append(
            f"FAILED: mismatches={summary['cases_mismatched']}, "
            f"missing_case_dirs={len(summary['missing_case_dirs'])}, "
            f"unmapped_other_hooks={len(summary['unmapped_other_hooks'])}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Check spyres.migrate.extras_analyzer agreement against "
            "benchmarks/history_harness/extras_routines.toml."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root containing manifest and migration map.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="MESA 26.4.1 root directory (defaults to MESA_DIR or cache).",
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=None,
        help=(
            f"Manifest TOML path (defaults to <repo-root>/"
            f"{DEFAULT_MANIFEST_REL})."
        ),
    )
    parser.add_argument(
        "--map-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Migration map directory "
            "(defaults to <repo-root>/benchmarks/migration_map)."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Check agreement and exit non-zero on any mismatch or unmapped "
            "other_* hook."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON summary on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the extras-analyzer agreement check CLI.

    Args:
        argv: Optional command-line arguments (defaults to ``sys.argv[1:]``).

    Returns:
        ``0`` when all manifest cases match and all observed ``other_*`` hooks
        resolve in the migration map, ``1`` otherwise.
    """
    args = build_parser().parse_args(argv)
    repo_root = args.repo_root.resolve()
    manifest_path = (
        args.manifest.resolve()
        if args.manifest is not None
        else repo_root / DEFAULT_MANIFEST_REL
    )
    map_dir = (
        args.map_dir.resolve()
        if args.map_dir is not None
        else store.default_map_dir(repo_root)
    )
    try:
        mesa_dir = _resolve_mesa_dir(args.mesa_dir)
        summary = check_agreement(
            mesa_dir=mesa_dir,
            manifest_path=manifest_path,
            map_dir=map_dir,
        )
    except (
        FileNotFoundError,
        ValueError,
        tomllib.TOMLDecodeError,
        store.MigrationLoadError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(_format_text(summary))
        for item in summary["missing_case_dirs"]:
            print(f"MISSING: {item}", file=sys.stderr)
        for item in summary["mismatches"]:
            print(f"MISMATCH: {item}", file=sys.stderr)
        for item in summary["unmapped_other_hooks"]:
            print(f"UNMAPPED_OTHER_HOOK: {item}", file=sys.stderr)

    if args.check or not summary["ok"]:
        return 0 if summary["ok"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
