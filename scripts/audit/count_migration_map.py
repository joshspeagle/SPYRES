#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Count migration-map rows and internal writes from TOML fragments."""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import tomllib
from collections.abc import Sequence
from typing import Any

from spyres.migrate import check, schema, store


def _sorted_counts(counter: collections.Counter[str]) -> dict[str, int]:
    """Return a deterministically sorted plain dict from a string counter."""
    return {key: counter[key] for key in sorted(counter)}


def _resolve_fragment_paths(raw_paths: Sequence[str]) -> list[pathlib.Path]:
    """Expand fragment file or directory arguments to sorted TOML paths."""
    if not raw_paths:
        default_dir = store.default_map_dir(store.default_repo_root())
        return sorted(default_dir.glob("*.toml"))

    resolved: list[pathlib.Path] = []
    seen: set[pathlib.Path] = set()
    for raw in raw_paths:
        target = pathlib.Path(raw)
        if not target.exists():
            raise FileNotFoundError(f"Path does not exist: {target}")
        if target.is_dir():
            candidates = sorted(target.glob("*.toml"))
            if not candidates:
                raise ValueError(f"No .toml fragment files found in {target}")
        elif target.suffix == ".toml" and target.is_file():
            candidates = [target]
        else:
            raise ValueError(f"Expected a .toml file or directory: {target}")
        for cand in candidates:
            canon = cand.resolve()
            if canon not in seen:
                seen.add(canon)
                resolved.append(cand)
    return resolved


def count_fragment(path: pathlib.Path) -> dict[str, Any]:
    """Count rows, statuses, prefixes, and internal writes in one fragment.

    Args:
        path: Path to a migration-map TOML fragment.

    Returns:
        Dictionary of deterministic counts for the fragment.

    Raises:
        ValueError: If any row or internal write fails schema parsing or an
            internal sum consistency check fails.
    """
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    has_rows = "rows" in raw
    has_writes = "internal_writes" in raw
    if not has_rows and not has_writes:
        raise ValueError(
            f"{path.name}: fragment must declare 'rows' or 'internal_writes'"
        )

    raw_rows = raw.get("rows", [])
    if not isinstance(raw_rows, list):
        raise ValueError(f"{path.name}: 'rows' must be a list of tables")

    raw_writes = raw.get("internal_writes", [])
    if not isinstance(raw_writes, list):
        raise ValueError(
            f"{path.name}: 'internal_writes' must be a list of tables"
        )
    if not raw_rows and not raw_writes:
        raise ValueError(
            f"{path.name}: fragment contains zero rows and zero internal_writes"
        )

    is_columns_fragment = path.name == "columns.toml"
    by_kind: collections.Counter[str] = collections.Counter()
    by_status: collections.Counter[str] = collections.Counter()
    non_seed_by_status: collections.Counter[str] = collections.Counter()
    prefix_totals: collections.Counter[str] = collections.Counter()
    prefix_status: dict[str, collections.Counter[str]] = (
        collections.defaultdict(collections.Counter)
    )
    prefix_exercised: collections.Counter[str] = collections.Counter()
    prefix_format_only: collections.Counter[str] = collections.Counter()
    prefix_not_exercised: collections.Counter[str] = collections.Counter()
    prefix_ported_not_exercised: collections.Counter[str] = (
        collections.Counter()
    )
    m0_seed_rows = 0

    for idx, item in enumerate(raw_rows):
        if not isinstance(item, dict):
            raise ValueError(f"{path.name}: rows[{idx}] must be a table")
        entry, errs = schema.parse_row_mapping(
            item, origin=f"{path.name}:rows[{idx}]"
        )
        if errs or entry is None:
            joined = "; ".join(errs)
            raise ValueError(f"{path.name}: rows[{idx}] invalid: {joined}")

        kind_val = entry.kind.value
        status_val = entry.status.value
        by_kind[kind_val] += 1
        by_status[status_val] += 1

        if entry.identity_key in check.M0_SEED_IDENTITY_KEYS:
            m0_seed_rows += 1
            continue

        non_seed_by_status[status_val] += 1
        prefix = (
            entry.mesa_name.split(":", 1)[0]
            if ":" in entry.mesa_name
            else "<unscoped>"
        )
        prefix_totals[prefix] += 1
        prefix_status[prefix][status_val] += 1
        if is_columns_fragment:
            ev_lower = entry.evidence.lower()
            is_fmt = "format only; value masked (provenance skip)" in ev_lower
            is_not = "not exercised" in ev_lower or not ev_lower.strip()
            is_ex = (
                "exercised bit-identically" in ev_lower
                or "exercised via" in ev_lower
                or (
                    bool(ev_lower.strip())
                    and not is_fmt
                    and not is_not
                    and schema.find_source_path_evidence(entry.evidence) is None
                )
            )
            if int(is_fmt) + int(is_not) + int(is_ex) != 1:
                raise ValueError(
                    f"{path.name}: rows[{idx}] ({entry.mesa_name}) has "
                    f"ambiguous or unclassified column evidence: "
                    f"{entry.evidence!r}"
                )
            if is_fmt:
                prefix_format_only[prefix] += 1
            elif is_not:
                prefix_not_exercised[prefix] += 1
                if status_val == "ported":
                    prefix_ported_not_exercised[prefix] += 1
            else:
                prefix_exercised[prefix] += 1

    total_rows = len(raw_rows)
    non_seed_rows = total_rows - m0_seed_rows
    by_prefix: dict[str, dict[str, Any]] = {}
    for prefix in sorted(prefix_totals):
        info: dict[str, Any] = {
            "total": prefix_totals[prefix],
            "by_status": _sorted_counts(prefix_status[prefix]),
        }
        if is_columns_fragment:
            info["exercised"] = prefix_exercised[prefix]
            info["format_only"] = prefix_format_only[prefix]
            info["not_exercised"] = prefix_not_exercised[prefix]
            info["ported_not_exercised"] = prefix_ported_not_exercised[prefix]
        by_prefix[prefix] = info

    if sum(by_status.values()) != total_rows:
        raise ValueError(f"{path.name}: status counts do not sum to total_rows")
    if sum(non_seed_by_status.values()) != non_seed_rows:
        raise ValueError(
            f"{path.name}: non-seed status counts do not sum to non_seed_rows"
        )
    if sum(info["total"] for info in by_prefix.values()) != non_seed_rows:
        raise ValueError(
            f"{path.name}: prefix totals do not sum to non_seed_rows"
        )

    column_evidence_summary: dict[str, int] | None = None
    if is_columns_fragment:
        column_evidence_summary = {
            "exercised": sum(prefix_exercised.values()),
            "format_only": sum(prefix_format_only.values()),
            "not_exercised": sum(prefix_not_exercised.values()),
            "ported_not_exercised": sum(prefix_ported_not_exercised.values()),
        }
        classified_total = (
            column_evidence_summary["exercised"]
            + column_evidence_summary["format_only"]
            + column_evidence_summary["not_exercised"]
        )
        if classified_total != non_seed_rows:
            raise ValueError(
                f"{path.name}: column evidence counts do not sum to "
                "non_seed_rows"
            )

    iw_by_status: collections.Counter[str] = collections.Counter()
    iw_unique_keys: set[tuple[str, str]] = set()
    for idx, item in enumerate(raw_writes):
        if not isinstance(item, dict):
            raise ValueError(
                f"{path.name}: internal_writes[{idx}] must be a table"
            )
        status_raw = item.get("status")
        namelist_raw = item.get("namelist")
        mesa_name_raw = item.get("mesa_name")
        if not isinstance(status_raw, str) or not status_raw:
            raise ValueError(
                f"{path.name}: internal_writes[{idx}] missing string status"
            )
        if not isinstance(namelist_raw, str) or not isinstance(
            mesa_name_raw, str
        ):
            raise ValueError(
                f"{path.name}: internal_writes[{idx}] missing namelist/"
                "mesa_name"
            )
        iw_by_status[status_raw] += 1
        iw_unique_keys.add((namelist_raw.lower(), mesa_name_raw.lower()))

    result: dict[str, Any] = {
        "fragment": path.name,
        "total_rows": total_rows,
        "m0_seed_rows": m0_seed_rows,
        "non_seed_rows": non_seed_rows,
        "by_kind": _sorted_counts(by_kind),
        "by_status": _sorted_counts(by_status),
        "non_seed_by_status": _sorted_counts(non_seed_by_status),
        "by_prefix": by_prefix,
        "internal_writes_total": len(raw_writes),
        "internal_writes_by_status": _sorted_counts(iw_by_status),
        "internal_writes_unique_keys": len(iw_unique_keys),
    }
    if column_evidence_summary is not None:
        result["column_evidence_summary"] = column_evidence_summary
    return result


def count_fragments(paths: Sequence[pathlib.Path]) -> dict[str, Any]:
    """Count all provided migration-map fragment files and aggregate totals.

    Args:
        paths: Ordered list of TOML fragment paths.

    Returns:
        Report dictionary with ``fragments`` list and ``totals`` mapping.
    """
    reports = [count_fragment(path) for path in paths]

    total_rows = 0
    m0_seed_rows = 0
    non_seed_rows = 0
    iw_total = 0
    by_kind: collections.Counter[str] = collections.Counter()
    by_status: collections.Counter[str] = collections.Counter()
    non_seed_by_status: collections.Counter[str] = collections.Counter()
    iw_by_status: collections.Counter[str] = collections.Counter()

    for rep in reports:
        total_rows += rep["total_rows"]
        m0_seed_rows += rep["m0_seed_rows"]
        non_seed_rows += rep["non_seed_rows"]
        iw_total += rep["internal_writes_total"]
        by_kind.update(rep["by_kind"])
        by_status.update(rep["by_status"])
        non_seed_by_status.update(rep["non_seed_by_status"])
        iw_by_status.update(rep["internal_writes_by_status"])

    if sum(by_status.values()) != total_rows:
        raise ValueError("totals: by_status does not sum to total_rows")
    if sum(non_seed_by_status.values()) != non_seed_rows:
        raise ValueError(
            "totals: non_seed_by_status does not sum to non_seed_rows"
        )

    return {
        "fragments": reports,
        "totals": {
            "fragments": len(reports),
            "total_rows": total_rows,
            "m0_seed_rows": m0_seed_rows,
            "non_seed_rows": non_seed_rows,
            "by_kind": _sorted_counts(by_kind),
            "by_status": _sorted_counts(by_status),
            "non_seed_by_status": _sorted_counts(non_seed_by_status),
            "internal_writes_total": iw_total,
            "internal_writes_by_status": _sorted_counts(iw_by_status),
        },
    }


def _format_text(report: dict[str, Any]) -> str:
    """Format a count report as concise deterministic text lines."""
    lines: list[str] = []
    for rep in report["fragments"]:
        lines.append(
            f"{rep['fragment']}: total_rows={rep['total_rows']} "
            f"(m0_seed={rep['m0_seed_rows']}, "
            f"non_seed={rep['non_seed_rows']})"
        )
        lines.append(f"  by_status: {rep['by_status']}")
        lines.append(f"  non_seed_by_status: {rep['non_seed_by_status']}")
        for prefix, info in rep["by_prefix"].items():
            line = (
                f"  prefix {prefix}: total={info['total']} "
                f"by_status={info['by_status']}"
            )
            if "exercised" in info:
                line += (
                    f" exercised={info['exercised']}"
                    f" format_only={info['format_only']}"
                    f" not_exercised={info['not_exercised']}"
                    f" ported_not_exercised={info['ported_not_exercised']}"
                )
            lines.append(line)
        if "column_evidence_summary" in rep:
            lines.append(
                f"  column_evidence_summary: {rep['column_evidence_summary']}"
            )
        if rep["internal_writes_total"]:
            lines.append(
                f"  internal_writes: total={rep['internal_writes_total']} "
                f"unique_keys={rep['internal_writes_unique_keys']} "
                f"by_status={rep['internal_writes_by_status']}"
            )
    totals = report["totals"]
    lines.append(
        f"TOTAL ({totals['fragments']} fragment(s)): "
        f"total_rows={totals['total_rows']} "
        f"(m0_seed={totals['m0_seed_rows']}, "
        f"non_seed={totals['non_seed_rows']}), "
        f"internal_writes={totals['internal_writes_total']}"
    )
    lines.append(f"  by_status: {totals['by_status']}")
    lines.append(f"  non_seed_by_status: {totals['non_seed_by_status']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``count_migration_map.py``."""
    parser = argparse.ArgumentParser(
        description=(
            "Count migration-map rows and internal writes from TOML fragments."
        )
    )
    parser.add_argument(
        "paths",
        nargs="*",
        help=(
            "Fragment TOML files or directories "
            "(defaults to benchmarks/migration_map)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit deterministic JSON counts on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the migration-map fragment counter CLI."""
    args = build_parser().parse_args(argv)
    try:
        paths = _resolve_fragment_paths(args.paths)
        report = count_fragments(paths)
    except (FileNotFoundError, ValueError, tomllib.TOMLDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(_format_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
