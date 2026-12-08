# SPDX-License-Identifier: GPL-3.0-or-later
"""Derived routine-level port table from the routine inventory (`#611`).

Combines ``routine_inventory.json`` (what upstream contains) with the
``routine_map`` entries of ``port_manifest.toml`` (what the port claims) to
give routines and upstream lines per file, per module, and for the core engine
modules together. Every routine is at exactly one of four levels:

* ``full``: the file's ``routine_map`` names it, the mapped target passes the
  ``routine_map`` gate (the key is an inventory routine and every symbol is a
  function item), and it is not listed in ``routine_map_partial``;
* ``partial``: mapped as above and listed in the file's
  ``routine_map_partial`` (the Rust counterpart implements only part of it);
* ``na``: declared not applicable to a Rust port in ``port_status_na.toml``
  (see ``routine_na``). It is never counted as mapped and stays in every
  denominator; fractions are given both with and without those lines;
* ``unmapped``: none of the above.

Lines are credited to a routine for its own lines only: its span minus the
spans of the procedures contained in it. A contained procedure is credited
only when it is itself mapped (by bare name where that is unambiguous, or as
``parent::name``). The own lines of all routines of a file plus its lines
outside any routine therefore equal the file's line count.

The oracle levels count a fully mapped routine only through a verified
``[[tests.oracles]]`` entry of a test classified ``oracle`` in
``test_taxonomy.toml``, whose expected values trace to a committed MESA
``26.4.1`` artifact (``_oracle_provenance``, `#563`):
``oracle_exact`` when some verified entry compares at 0 ULP, otherwise
``oracle_print`` when a verified entry compares within a stated tolerance
against printed MESA values. An exact entry credits ``oracle_exact`` only
when its routine also passes the reach gate (`#1520`, ``_oracle_reach``):
a routine with no reach entry, a stale one, or case-taken lines no oracle
source reaches is reported as ``oracle_exact_unreached`` instead. The
``exercised`` level needs the coverage job
and is not computed. No status in the manifest is read as evidence of a
routine.

Each file also gets a derived status ceiling (see ``status_ceiling``) from
full mappings only, and the table reports where the hand-set status exceeds it
or sits below it. The ceiling is reported only; nothing gates on it and no
status is changed. The backlog of unmapped routines carries failing-case
attribution from ``routine_backlog``.

Renders are verified in memory and asserted untracked in git by
``scripts/dashboard/build_routine_table.py --check``, published on the
documentation site (``benchmarks/routine-table.{md,json}`` and
``benchmarks/oracle-provenance.{md,json}`` via
``scripts/docs/mkdocs_hooks.py``), and uploaded on CI runs as the
``audit-renders`` artifact (``--output-dir`` writes staged or local copies).
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

from spyres.testing.inventory import (
    _oracle_provenance,
    _oracle_reach,
    _routine_call_gate,
    port_manifest,
    routine_backlog,
    routine_gate,
    routine_inventory,
    routine_na,
    taxonomy_types,
)

MD_RELPATH = "notes/audit/routine_table.md"
JSON_RELPATH = "notes/audit/routine_table.json"
GENERATOR = "scripts/dashboard/build_routine_table.py"
BACKLOG_MARKDOWN_ROWS = 40
ATTRIBUTED_MARKDOWN_ROWS = 40
CEILING_MARKDOWN_ROWS = 10
LEVELS = (
    "full",
    "partial",
    "deferred_scope",
    "na",
    "unmapped",
    "oracle_exact",
    "oracle_exact_unreached",
    "oracle_print",
)


def _union_lines(spans: list[tuple[int, int]]) -> int:
    """Return the number of lines in the union of ``(first, last)`` spans."""
    total = 0
    reach = 0
    for first, last in sorted(spans):
        lo = max(first, reach + 1)
        if last >= lo:
            total += last - lo + 1
        reach = max(reach, last)
    return total


def own_lines(routines: list[list[Any]]) -> list[int]:
    """Return each routine's own line count (span minus contained spans).

    Args:
        routines: Inventory rows ``[name, kind, parent, first, last]`` sorted
            by span, as the inventory stores them.

    Returns:
        One count per row: its span length less the union of the spans of the
        rows contained in it. Rows with an identical span are nested in
        inventory order.
    """
    out: list[int] = []
    for i, r in enumerate(routines):
        inner = [
            (c[3], c[4])
            for c in routines[i + 1 :]
            if c[3] <= r[4] and c[4] <= r[4]
        ]
        out.append(r[4] - r[3] + 1 - _union_lines(inner))
    return out


def _pct(num: int, den: int) -> float:
    """Return ``100 * num / den`` rounded to one decimal (0 if ``den`` is 0)."""
    return round(100.0 * num / den, 1) if den else 0.0


def status_ceiling(
    routines: int, mapped: int, oracle: int, partial: int = 0
) -> port_manifest.PortStatus | None:
    """Return the highest status the routine evidence supports, or ``None``.

    The rule, applied to the applicable routines of one inventory file (those
    not declared not applicable) with ``mapped`` counting full mappings only:

    * no routines, or none mapped in full or in part: ``None``;
    * any routine partial or unmapped: ``partial``;
    * all routines mapped in full: ``ported_unchecked``;
    * all routines mapped in full and each also has exact (0-ULP) oracle
      evidence: ``kernel_reference_vectors``. Print-precision oracles do not
      count toward this ceiling.

    ``case_level_evidence`` is never a ceiling because the ``exercised`` level
    is not derived. Contained procedures count as routines, so a file is
    eligible only when they are mapped too.

    Args:
        routines: Number of applicable inventory routines in the file.
        mapped: How many of them are mapped in full.
        oracle: How many of them have exact (0-ULP) oracle evidence.
        partial: How many of them are mapped in part.

    Returns:
        The ceiling status, or ``None`` when the evidence makes no claim.
    """
    if routines == 0 or mapped + partial == 0:
        return None
    if mapped < routines:
        return port_manifest.PortStatus.PARTIAL
    if oracle == routines:
        return port_manifest.PortStatus.KERNEL_REFERENCE_VECTORS
    return port_manifest.PortStatus.PORTED_UNCHECKED


def _credited(keys: list[str], routines: list[list[Any]]) -> set[int]:
    """Return ``id()`` of the routine rows that unambiguous keys name.

    A bare key credits the one routine of that name; a ``parent::name`` key
    credits only the contained procedure it names. A key that matches no
    routine or several credits nothing (the gate reports it).
    """
    out: set[int] = set()
    for key in keys:
        hits = routine_gate.match_routines(key, routines)
        if len(hits) == 1:
            out.add(id(hits[0]))
    return out


def oracle_claims(
    repo_root: pathlib.Path, manifest: port_manifest.PortManifest
) -> list[_oracle_provenance.ClaimResult]:
    """Evaluate every ``[[tests.oracles]]`` claim of the test taxonomy."""
    tax = taxonomy_types.load_test_taxonomy(
        repo_root / taxonomy_types.DEFAULT_TAXONOMY_REL
    )
    targets: dict[str, set[str]] = {}
    for entry in manifest.entries:
        for key, target in entry.routine_map:
            targets[f"{entry.upstream_path}::{key}"] = (
                _routine_call_gate.parse_target_symbols(target)
            )
    records = [(e.path, e.oracles) for e in tax.entries if e.kind == "oracle"]
    return _oracle_provenance.evaluate(repo_root, records, targets)


def oracle_routine_ids(
    repo_root: pathlib.Path, manifest: port_manifest.PortManifest
) -> tuple[set[str], set[str]]:
    """Return ``(exact ids, print-only ids)`` of verified oracle routines."""
    return _oracle_provenance.verified_ids(oracle_claims(repo_root, manifest))


def exact_references(
    repo_root: pathlib.Path,
) -> dict[str, set[str]]:
    """Return, per routine id, the exact-oracle references listing it."""
    tax = taxonomy_types.load_test_taxonomy(
        repo_root / taxonomy_types.DEFAULT_TAXONOMY_REL
    )
    out: dict[str, set[str]] = {}
    for e in tax.entries:
        if e.kind != "oracle":
            continue
        for o in e.oracles:
            if o.precision == "exact":
                for r in o.routines:
                    out.setdefault(r, set()).add(o.reference)
    return out


def build_table(
    manifest: port_manifest.PortManifest,
    inventory: dict[str, Any],
    repo_root: pathlib.Path,
    *,
    oracle_ids: tuple[set[str], set[str]] | None = None,
    gaps: list[tuple[str, str]] | None = None,
    na_entries: list[routine_na.NotApplicable] | None = None,
    reach_demoted: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Derive the per-file, per-module, and engine routine table.

    Args:
        manifest: Loaded port manifest.
        inventory: Loaded routine inventory.
        repo_root: Repository root (to resolve mapped Rust and Python files).
        oracle_ids: ``(exact, print-only)`` sets of verified
            ``<upstream path>::<routine>`` ids; evaluated from
            ``test_taxonomy.toml`` when ``None``.
        gaps: ``(case id, reason)`` pairs for backlog attribution; read from
            ``known_gaps.toml`` when ``None``.
        na_entries: Routines declared not applicable; read from
            ``port_status_na.toml`` (none when absent) when ``None``.
        reach_demoted: ``{routine id: reason}`` of exact ids that fail the
            reach gate (`#1520`); evaluated from the committed reach reports
            when ``None``. Pass ``{}`` to disable the gate.

    Returns:
        JSON-serializable table with ``files``, ``modules``, ``engine`` and
        ``backlog`` sections.
    """
    bad = {
        (v.upstream_path, v.routine)
        for v in routine_gate.collect_violations(manifest, inventory, repo_root)
    }
    if oracle_ids is None:
        oracle_ids = oracle_routine_ids(repo_root, manifest)
    exact_ids, print_ids = oracle_ids
    if reach_demoted is None:
        reach_demoted = _oracle_reach.demotions(
            repo_root, exact_ids, lambda: exact_references(repo_root)
        )
    demoted = reach_demoted
    if gaps is None:
        gaps = routine_backlog.load_gap_cases(repo_root)
    if na_entries is None:
        na_entries = routine_na.load_na(repo_root / routine_na.NA_RELPATH)
    files: list[dict[str, Any]] = []
    backlog: list[dict[str, Any]] = []
    for entry in manifest.entries:
        rec = inventory["files"].get(entry.upstream_path)
        if rec is None:
            continue
        usable = [
            k
            for k, _ in entry.routine_map
            if (entry.upstream_path, k) not in bad
        ]
        routines = rec["routines"]
        own = dict(zip(map(id, routines), own_lines(routines), strict=True))
        na_ids = routine_na.na_row_ids(
            na_entries, entry.upstream_path, routines
        )
        mapped_ids = _credited(usable, routines) - na_ids
        partial_ids = _credited(list(entry.routine_map_partial), routines)
        partial_ids &= mapped_ids
        full_ids = mapped_ids - partial_ids
        exact_keys = [
            k for k in usable if f"{entry.upstream_path}::{k}" in exact_ids
        ]
        exact_here = _credited(
            [
                k
                for k in exact_keys
                if f"{entry.upstream_path}::{k}" not in demoted
            ],
            routines,
        )
        exact_here &= full_ids
        unreached_here = _credited(
            [k for k in exact_keys if f"{entry.upstream_path}::{k}" in demoted],
            routines,
        )
        unreached_here &= full_ids
        print_here = _credited(
            [k for k in usable if f"{entry.upstream_path}::{k}" in print_ids],
            routines,
        )
        print_here &= full_ids
        print_here -= exact_here
        is_deferred = entry.module in port_manifest.DEFERRED_SCOPE_MODULES
        unaccounted = {id(r) for r in routines} - mapped_ids - na_ids
        deferred_ids = unaccounted if is_deferred else set()
        unmapped_ids = set() if is_deferred else unaccounted
        levels = {
            "full": full_ids,
            "partial": partial_ids,
            "deferred_scope": deferred_ids,
            "na": na_ids,
            "oracle_exact": exact_here,
            "oracle_exact_unreached": unreached_here,
            "oracle_print": print_here,
            "unmapped": unmapped_ids,
        }
        count = {k: len(v) for k, v in levels.items()}
        lines = {k: sum(own[i] for i in v) for k, v in levels.items()}
        n_applicable = len(routines) - count["na"]
        ceiling = status_ceiling(
            n_applicable,
            count["full"],
            count["oracle_exact"],
            count["partial"],
        )
        row: dict[str, Any] = {
            "upstream_path": entry.upstream_path,
            "module": entry.module,
            "status": entry.status.value,
            "upstream_lines": rec["lines"],
            "routines": len(routines),
            "lines_in_routines": sum(own.values()),
            "lines_outside_routines": rec["outside"],
            "whole_file_ported": entry.status.is_ported,
            "ceiling": ceiling.value if ceiling else None,
        }
        for level in LEVELS:
            row[f"routines_{level}"] = count[level]
            row[f"lines_{level}"] = lines[level]
        files.append(row)
        if (
            entry.module in port_manifest.CORE_ENGINE_MODULES
            and entry.status.value in routine_backlog.BACKLOG_STATUSES
        ):
            backlog.extend(
                {
                    "upstream_path": entry.upstream_path,
                    "routine": r[0],
                    "kind": r[1],
                    "parent": r[2],
                    "first": r[3],
                    "last": r[4],
                    "lines": own[id(r)],
                }
                for r in routines
                if id(r) in unmapped_ids
            )
    routine_backlog.attribute(backlog, gaps)
    backlog.sort(
        key=lambda b: (
            -len(b["cases"]),
            -b["lines"],
            b["upstream_path"],
            b["first"],
            b["routine"],
        )
    )
    modules = {
        mod: _aggregate([f for f in files if f["module"] == mod])
        for mod in port_manifest.MODULE_ORDER
        if any(f["module"] == mod for f in files)
    }
    engine = _aggregate(
        [f for f in files if f["module"] in port_manifest.CORE_ENGINE_MODULES]
    )
    engine["modules"] = sorted(port_manifest.CORE_ENGINE_MODULES)
    reach_have = {
        c["module"].split("__")[0]
        for c in _oracle_reach.census_summary(repo_root)
    }
    census = _oracle_reach.load_census(repo_root)
    zero_taken = _oracle_reach.zero_taken_ids(repo_root)
    by_id: dict[str, dict[str, int]] = {}
    for rid in sorted(exact_ids):
        rec = by_id.setdefault(
            rid.split("/", 1)[0],
            dict.fromkeys(
                (*_oracle_reach.REASONS, "credited", "zero_taken"), 0
            ),
        )
        reason = demoted.get(rid)
        if reason:
            rec[reason] += 1
        else:
            rec["credited"] += 1
        if reason in (None, "census_incomplete"):
            rec["zero_taken"] += rid in zero_taken
    return {
        "header": {
            "generator": GENERATOR,
            "mesa_version": manifest.upstream_version,
            "upstream_commit": manifest.upstream_commit,
            "evidence_levels": list(LEVELS),
            "reach_census": _oracle_reach.census_summary(repo_root),
            "reach_target_cases": len(census["target"]),
            "reach_measured_cases": len(census["measured"]),
            "reach_missing_cases": census["missing"],
            "reach_census_provenance": census.get("provenance", []),
            "reach_modules": {
                m: {
                    "report": m in reach_have,
                    "exact": v["routines_oracle_exact"],
                    "unreached": v["routines_oracle_exact_unreached"],
                    "ids": by_id.get(m, {}),
                }
                for m, v in sorted(modules.items())
                if v["routines_oracle_exact"]
                or v["routines_oracle_exact_unreached"]
            },
            "reach_demoted": len(demoted),
            "reach_demoted_by_reason": {
                r: sum(1 for v in demoted.values() if v == r)
                for r in sorted(set(demoted.values()))
            },
            "deferred_scope_modules": sorted(
                port_manifest.DEFERRED_SCOPE_MODULES
            ),
            "deferred_scope_issues": dict(port_manifest.DEFERRED_SCOPE_ISSUES),
            "na_declared": len(na_entries),
            "gap_cases": len(gaps),
            "inventory": routine_inventory.INVENTORY_RELPATH,
            "files_in_table": len(files),
            "files_not_in_inventory": sum(
                1
                for e in manifest.entries
                if e.upstream_path not in inventory["files"]
            ),
        },
        "engine": engine,
        "modules": modules,
        "ceiling": _ceiling_report(files),
        "files": files,
        "backlog": backlog,
    }


def _ceiling_report(files: list[dict[str, Any]]) -> dict[str, Any]:
    """List files whose status exceeds, or could be raised to, the ceiling."""
    rank = {s.value: s.rank for s in port_manifest.PortStatus}
    exceed: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    no_claim_ported = 0
    for f in files:
        if f["ceiling"] is None:
            no_claim_ported += f["whole_file_ported"]
            continue
        if rank[f["status"]] > rank[f["ceiling"]]:
            exceed.append(f)
        elif (
            f["status"] == "partial"
            and rank[f["ceiling"]] >= rank["ported_unchecked"]
        ):
            candidates.append(f)
    order = lambda f: (-f["upstream_lines"], f["upstream_path"])  # noqa: E731
    return {
        "files_exceeding_ceiling": sorted(exceed, key=order),
        "raise_candidates": sorted(candidates, key=order),
        "ported_files_without_ceiling_claim": no_claim_ported,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum file rows into one module or group row."""
    total = sum(f["upstream_lines"] for f in rows)
    out: dict[str, Any] = {
        "files": len(rows),
        "routines": sum(f["routines"] for f in rows),
        "upstream_lines": total,
        "lines_in_routines": sum(f["lines_in_routines"] for f in rows),
        "lines_outside_routines": sum(
            f["lines_outside_routines"] for f in rows
        ),
    }
    for level in LEVELS:
        out[f"routines_{level}"] = sum(f[f"routines_{level}"] for f in rows)
        out[f"lines_{level}"] = sum(f[f"lines_{level}"] for f in rows)
    whole = sum(f["upstream_lines"] for f in rows if f["whole_file_ported"])
    applicable = total - out["lines_na"]
    out["lines_in_whole_file_ported"] = whole
    out["pct_lines_full"] = _pct(out["lines_full"], total)
    out["pct_lines_partial"] = _pct(out["lines_partial"], total)
    out["pct_lines_deferred_scope"] = _pct(out["lines_deferred_scope"], total)
    out["pct_lines_na"] = _pct(out["lines_na"], total)
    out["pct_lines_full_excl_na"] = _pct(out["lines_full"], applicable)
    out["pct_lines_partial_excl_na"] = _pct(out["lines_partial"], applicable)
    out["pct_lines_oracle_exact"] = _pct(out["lines_oracle_exact"], total)
    out["pct_lines_oracle_print"] = _pct(out["lines_oracle_print"], total)
    out["pct_lines_oracle_exact_unreached"] = _pct(
        out["lines_oracle_exact_unreached"], total
    )
    out["pct_whole_file_ported"] = _pct(whole, total)
    return out


def render_json(table: dict[str, Any]) -> str:
    """Render the table as deterministic JSON, one file row per line."""
    parts = {k: table[k] for k in ("header", "engine", "modules", "ceiling")}
    out = ["{"]
    for key, val in parts.items():
        out.append(f"{json.dumps(key)}: {json.dumps(val)},")
    for key in ("files", "backlog"):
        out.append(f"{json.dumps(key)}: [")
        rows = [json.dumps(r) for r in table[key]]
        out.extend(f"{r}," for r in rows[:-1])
        out.extend(rows[-1:])
        out.append("]" + ("," if key == "files" else ""))
    out.extend(["}", ""])
    return "\n".join(out)


def _mod_row(label: str, m: dict[str, Any]) -> str:
    return (
        f"| {label} | {m['files']:,} | {m['routines']:,} | "
        f"{m['routines_full']:,} | {m['routines_partial']:,} | "
        f"{m['routines_deferred_scope']:,} | "
        f"{m['routines_na']:,} | {m['routines_unmapped']:,} | "
        f"{m['routines_oracle_exact']:,} / {m['routines_oracle_print']:,}"
        + (
            f" (+{m['routines_oracle_exact_unreached']:,} unreached)"
            if m["routines_oracle_exact_unreached"]
            else ""
        )
        + f" | {m['upstream_lines']:,} | "
        f"{m['lines_full']:,} | {m['lines_partial']:,} | "
        f"{m['lines_deferred_scope']:,} | "
        f"{m['lines_na']:,} | {m['lines_unmapped']:,} | "
        f"{m['lines_outside_routines']:,} | {m['pct_lines_full']:.1f}% | "
        f"{m['pct_lines_partial']:.1f}% | "
        f"{m['pct_lines_deferred_scope']:.1f}% | "
        f"{m['pct_lines_full_excl_na']:.1f}% | "
        f"{m['pct_lines_oracle_exact']:.1f}% / "
        f"{m['pct_lines_oracle_print']:.1f}% | "
        f"{m['pct_whole_file_ported']:.1f}% |"
    )


def _ceiling_rows(rows: list[dict[str, Any]]) -> list[str]:
    out = [
        "| File | Status | Ceiling | Lines | Routines | Full | Partial | "
        "N/A | Oracle (exact / print) |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    out.extend(
        f"| `{f['upstream_path']}` | {f['status']} | "
        f"{f['ceiling']} | {f['upstream_lines']:,} | {f['routines']:,} | "
        f"{f['routines_full']:,} | {f['routines_partial']:,} | "
        f"{f['routines_na']:,} | "
        f"{f['routines_oracle_exact']:,} / {f['routines_oracle_print']:,} |"
        for f in rows[:CEILING_MARKDOWN_ROWS]
    )
    return out


def _backlog_row(i: int, b: dict[str, Any]) -> str:
    cases = ", ".join(f"`{c}`" for c in b["cases"][:3])
    if len(b["cases"]) > 3:
        cases += f" and {len(b['cases']) - 3} more"
    return (
        f"| {i} | `{b['upstream_path']}` | `{b['routine']}` | "
        f"{len(b['cases'])} | {b['lines']:,} | {b['basis'] or '-'} | "
        f"{cases or '-'} |"
    )


_BACKLOG_HEAD = [
    "| # | Upstream file | Routine | Cases | Lines | Basis | Cases named |",
    "| ---: | :--- | :--- | ---: | ---: | :--- | :--- |",
]


def _reach_rows(head: dict[str, Any]) -> list[str]:
    cases: dict[str, int] = {}
    for c in head["reach_census"]:
        mod = c["module"].split("__")[0]
        cases[mod] = max(cases.get(mod, 0), c["cases"])
    rows = []
    for m, v in head["reach_modules"].items():
        ids = v["ids"] or dict.fromkeys(
            ("missing", "stale", "unmeasured", "unreached"), 0
        )
        rows.append(
            f"| {m} | {'yes' if v['report'] else 'no'} | "
            f"{cases.get(m, 0) or '-'} | {v['exact']:,} | "
            f"{v['unreached']:,} | {ids.get('missing', 0):,} | "
            f"{ids.get('stale', 0):,} | {ids.get('unmeasured', 0):,} | "
            f"{ids.get('unreached', 0):,} | "
            f"{ids.get('census_incomplete', 0):,} | "
            f"{ids.get('zero_taken', 0):,} |"
        )
    return rows


def render_markdown(table: dict[str, Any]) -> str:
    """Render the routine-level port table as Markdown."""
    head = table["header"]
    eng = table["engine"]
    ceil = table["ceiling"]
    lines = [
        "# Routine-level port table (generated)",
        "",
        "<!-- GENERATED VIA scripts/dashboard/build_routine_table.py (#611). "
        "Do not edit by hand. -->",
        "",
        f"Derived from `{head['inventory']}` (MESA {head['mesa_version']}, "
        f"commit `{head['upstream_commit'][:7]}`), the `routine_map` entries "
        "of `benchmarks/dashboard/port_manifest/`, the verified oracle "
        "entries of `benchmarks/dashboard/test_taxonomy/` (checked by "
        "`spyres.testing.inventory._oracle_provenance`), and the declared "
        "gaps of `benchmarks/history_harness/known_gaps.toml`.",
        "",
        "## Evidence levels",
        "",
        "Every routine is at one level. Lines are credited to a routine for "
        "its own lines only (its span minus the spans of the procedures "
        "contained in it), so a mapped parent does not credit its unmapped "
        "children, and the own lines of all routines plus the lines outside "
        "any routine equal the file's line count.",
        "",
        "* `full`: the `routine_map` names the routine, the target passes "
        "the `routine_map` gate, and the routine is not listed in "
        "`routine_map_partial`.",
        "* `partial`: mapped as above and listed in the file's "
        "`routine_map_partial`, because the Rust counterpart implements only "
        "part of the upstream routine.",
        "* `deferred_scope`: deferred post-`v0.1.0` target module scope "
        "(`stella`, `#172`); counted separately as in-scope deferred work, "
        "never `N/A` and never `unmapped`.",
        "* `N/A`: declared not applicable to a Rust port in "
        f"`benchmarks/dashboard/port_status_na/` ({head['na_declared']:,} "
        "declared). Never counted as mapped and never removed from a "
        "denominator; both fractions are shown.",
        "* `unmapped`: none of the above.",
        "* `oracle exact` / `oracle print`: the routine is mapped in full "
        "and a verified `[[tests.oracles]]` entry of an `oracle` test "
        "compares it with a committed MESA 26.4.1 artifact, at 0 ULP "
        "(`exact`) or within a stated tolerance of printed MESA values "
        "(`print`). A routine with both is counted as exact. Entries are "
        "verified by `spyres.testing.inventory._oracle_provenance` "
        "(#563); claims that fail a check are reported by "
        "`python scripts/dashboard/build_routine_table.py` and do not count.",
        "* `oracle exact unreached` (#1520): the routine has a verified "
        "exact oracle entry, but no reach report shows that its rows execute "
        "every line the 106-case gcov census says the cases execute in it. "
        "That is, it is credited by an oracle whose reach is unmeasured "
        "(its module has no report, or the source has no Fortran driver) or "
        "incomplete (some case-taken lines are unreached), or the report is "
        "stale. It is not counted as `oracle exact`.",
        "* `exercised` (reached by a strict-pass history case) is not derived.",
        "",
        f"{head['files_not_in_inventory']} manifest files are not in the "
        "inventory (C sources and STELLA `.trf` files) and are excluded from "
        "every figure; none of them is in the core engine modules. Contained "
        "procedures are separate routines, counted once each.",
        "",
        "## Core engine (`star`, `star_data`, `binary`, `astero`)",
        "",
        "| Measure | Value |",
        "| :--- | ---: |",
        f"| Upstream lines | {eng['upstream_lines']:,} |",
        f"| Lines in routines mapped in full | {eng['lines_full']:,} |",
        f"| Lines in routines mapped in part | {eng['lines_partial']:,} |",
        "| Lines in deferred-scope routines | "
        f"{eng['lines_deferred_scope']:,} |",
        f"| Lines in not-applicable routines | {eng['lines_na']:,} |",
        f"| Lines in unmapped routines | {eng['lines_unmapped']:,} |",
        f"| Lines outside routines | {eng['lines_outside_routines']:,} |",
        f"| Lines in routines with exact oracle evidence | "
        f"{eng['lines_oracle_exact']:,} |",
        f"| Lines in routines with exact oracle rows that miss case-taken "
        f"lines (#1520) | {eng['lines_oracle_exact_unreached']:,} |",
        f"| Lines in routines with print-precision oracle evidence only | "
        f"{eng['lines_oracle_print']:,} |",
        f"| Line-weighted full-mapping fraction (all lines) | "
        f"{eng['pct_lines_full']:.1f}% |",
        f"| Line-weighted partial-mapping fraction (all lines) | "
        f"{eng['pct_lines_partial']:.1f}% |",
        f"| Full-mapping fraction excluding not-applicable lines | "
        f"{eng['pct_lines_full_excl_na']:.1f}% |",
        f"| Partial-mapping fraction excluding not-applicable lines | "
        f"{eng['pct_lines_partial_excl_na']:.1f}% |",
        f"| Not-applicable fraction of all lines | "
        f"{eng['pct_lines_na']:.1f}% |",
        f"| Line-weighted oracle fraction (exact / print) | "
        f"{eng['pct_lines_oracle_exact']:.1f}% / "
        f"{eng['pct_lines_oracle_print']:.1f}% |",
        f"| Whole-file ported fraction (existing headline) | "
        f"{eng['pct_whole_file_ported']:.1f}% |",
        f"| Routines (full / partial / deferred / N/A / unmapped / total) | "
        f"{eng['routines_full']:,} / {eng['routines_partial']:,} / "
        f"{eng['routines_deferred_scope']:,} / "
        f"{eng['routines_na']:,} / {eng['routines_unmapped']:,} / "
        f"{eng['routines']:,} |",
        f"| Routines with oracle evidence (exact / print) | "
        f"{eng['routines_oracle_exact']:,} / "
        f"{eng['routines_oracle_print']:,} |",
        f"| Routines with exact oracle rows demoted by the reach gate "
        f"(#1520) | {eng['routines_oracle_exact_unreached']:,} |",
        "",
        "The fractions answer different questions. The whole-file figure "
        "counts every line of a file whose hand-set status is ported; the "
        "line-weighted figures count only the own lines of routines that "
        "carry the named evidence. Neither is a statement about agreement "
        "with MESA.",
        "",
        "## Oracle reach gate (#1520)",
        "",
        "Modules with exact oracle entries. `Report` says whether "
        "`benchmarks/dashboard/reach/<module>.toml` exists. The gate "
        "demotes an exact routine id (counted by id, so the right-hand "
        "columns need not sum to the table counts) as `missing` (no "
        "report entry), `stale`, `unmeasured` (no oracle source with "
        "measured reach), `unreached` (case-taken lines no source reaches), "
        "or `census incomplete` (provisional: judged against fewer than "
        "all target cases). A routine with no case-taken lines keeps "
        "credit if a measured source exists; the last column counts those "
        "(credited or provisional). "
        "Reach is lines executed, not lines whose output a row compares.",
        "",
        f"Census: {head['reach_measured_cases']} of "
        f"{head['reach_target_cases']} target cases finished "
        "(`benchmarks/dashboard/reach/census.toml`).",
        *(
            [
                "",
                "Census provenance: "
                + ", ".join(
                    f"{p['cases']} {p['environment']}/{p['cache']} "
                    f"(`{p['build_summary_sha256'][:12]}`)"
                    for p in head["reach_census_provenance"]
                )
                + "; warm-cache runs may undercount cache-building routines.",
            ]
            if head.get("reach_census_provenance")
            else []
        ),
        "",
        "| Module | Report | Report census cases | Oracle exact (rows) | "
        "Demoted (rows) | Missing | Stale | Unmeasured | Unreached | "
        "Census incomplete (provisional) | Credited, no case-taken lines |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: "
        "| ---: | ---: |",
        *_reach_rows(head),
        "",
        "## Per module",
        "",
        "| Module | Files | Routines | Full | Partial | Deferred (#172) | "
        "N/A | Unmapped | Oracle (exact / print) | Upstream lines | "
        "Lines full | Lines partial | Lines deferred | Lines N/A | "
        "Lines unmapped | Outside routines | Full | Partial | Deferred | "
        "Full excl. N/A | Oracle (exact / print) | Whole-file ported |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: |",
    ]
    lines.extend(_mod_row(f"`{m}`", row) for m, row in table["modules"].items())
    lines += [
        "",
        "## Derived status ceiling",
        "",
        "The ceiling is the highest status that the routine evidence of a "
        "file supports. The rule counts full mappings only, over the file's "
        "applicable routines (those not declared not applicable):",
        "",
        "* none mapped in full or in part, or no applicable routines: no "
        "ceiling claim;",
        "* any applicable routine partial or unmapped: `partial`, and the "
        "file is not eligible for a raise;",
        "* all applicable routines mapped in full: `ported_unchecked`;",
        "* all mapped in full and each has exact (0-ULP) oracle evidence: "
        "`kernel_reference_vectors` (print-precision evidence does not "
        "count).",
        "",
        "`case_level_evidence` is never a ceiling because the `exercised` "
        "level is not derived. Contained procedures count as routines. A "
        "ceiling over the hand-set status is a candidate for review, not a "
        "raise: the table reads no status as evidence and changes none, and "
        "nothing gates on this section.",
        "",
        f"### Hand-set status above the ceiling "
        f"({len(ceil['files_exceeding_ceiling']):,} files)",
        "",
        "Files whose status needs more than the routine evidence gives. Files "
        "with no ceiling claim are not listed; "
        f"{ceil['ported_files_without_ceiling_claim']:,} files with a ported "
        "status have no ceiling claim. Largest ten:",
        "",
        *_ceiling_rows(ceil["files_exceeding_ceiling"]),
        "",
        f"### `partial` files with every applicable routine mapped in full "
        f"({len(ceil['raise_candidates']):,} files)",
        "",
        "Candidates for a reviewed raise to `ported_unchecked`. Largest ten:",
        "",
        *_ceiling_rows(ceil["raise_candidates"]),
        "",
        "## Per file (files with a non-absent status or a mapped routine)",
        "",
        "| File | Module | Status | Ceiling | Lines | Routines | Full | "
        "Partial | N/A | Oracle (exact / print) | Lines full | "
        "Lines partial | Lines N/A | "
        "Lines unmapped | Outside |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in table["files"]:
        if f["status"] == "absent" and not (
            f["routines_full"] or f["routines_partial"] or f["routines_na"]
        ):
            continue
        lines.append(
            f"| `{f['upstream_path']}` | `{f['module']}` | {f['status']} | "
            f"{f['ceiling'] or '-'} | "
            f"{f['upstream_lines']:,} | {f['routines']:,} | "
            f"{f['routines_full']:,} | {f['routines_partial']:,} | "
            f"{f['routines_na']:,} | "
            f"{f['routines_oracle_exact']:,} / "
            f"{f['routines_oracle_print']:,} | "
            f"{f['lines_full']:,} | {f['lines_partial']:,} | "
            f"{f['lines_na']:,} | {f['lines_unmapped']:,} | "
            f"{f['lines_outside_routines']:,} |"
        )
    backlog = table["backlog"]
    attributed = [b for b in backlog if b["cases"]]
    lines += [
        "",
        "## Backlog of unmapped core-engine routines",
        "",
        f"{len(backlog):,} routines in core-engine files with status `stub`, "
        "`partial`, or `absent` have no gate-checked `routine_map` entry "
        f"({sum(b['lines'] for b in backlog):,} own lines). Partial and "
        "not-applicable routines are not in the backlog. Some may already "
        "be implemented without a map entry; the table cannot tell.",
        "",
        "### How cases are attributed, and its limits",
        "",
        f"The {head['gap_cases']} declared gaps in `known_gaps.toml` are the "
        "non-passing cases. A routine is attributed to a case only when that "
        "case's gap `reason` names the routine (an identifier equal to its "
        "Fortran name, at least eight characters or containing an "
        "underscore), basis `routine`, or names its upstream file, basis "
        "`file`, which attributes every unmapped routine of that file. A "
        "name found in several backlog files counts only when the reason "
        "also names one of the files. No other signal is used: the "
        "unsupported-controls report and `extras_status.toml` name controls "
        "and cases but no routines, so a missing control or an unported "
        "extras hook cannot be tied to a routine mechanically. Most gap "
        "reasons name neither a routine nor a file, so most routines are "
        "unattributed. Unattributed does not mean unneeded, and the case "
        "counts are lower bounds. Rows are sorted by number of cases named, "
        "then lines.",
        "",
        f"{len(attributed):,} backlog routines are attributed to at least "
        "one case.",
        "",
        "### Attributed routines",
        "",
        *_BACKLOG_HEAD,
    ]
    lines.extend(
        _backlog_row(i, b)
        for i, b in enumerate(attributed[:ATTRIBUTED_MARKDOWN_ROWS], start=1)
    )
    if not attributed:
        lines.append("| - | none | - | 0 | 0 | - | - |")
    lines += [
        "",
        "### Largest unattributed routines",
        "",
        f"The {BACKLOG_MARKDOWN_ROWS} largest backlog routines with no case "
        "named. The full list is in the JSON file.",
        "",
        *_BACKLOG_HEAD,
    ]
    unattributed = [b for b in backlog if not b["cases"]]
    unattributed.sort(
        key=lambda b: (-b["lines"], b["upstream_path"], b["first"])
    )
    lines.extend(
        _backlog_row(i, b)
        for i, b in enumerate(unattributed[:BACKLOG_MARKDOWN_ROWS], start=1)
    )
    lines.append("")
    return "\n".join(lines)


def render_outputs(repo_root: pathlib.Path) -> dict[pathlib.Path, str]:
    """Return the expected content of the table files for ``repo_root``."""
    manifest = port_manifest.load_port_manifest_from_repo(repo_root)
    inventory = routine_inventory.load_inventory(
        repo_root / routine_inventory.INVENTORY_RELPATH
    )
    claims = oracle_claims(repo_root, manifest)
    table = build_table(
        manifest,
        inventory,
        repo_root,
        oracle_ids=_oracle_provenance.verified_ids(claims),
    )
    return {
        repo_root / MD_RELPATH: render_markdown(table),
        repo_root / JSON_RELPATH: render_json(table),
        repo_root / _oracle_provenance.REPORT_MD_RELPATH: (
            _oracle_provenance.render_report_markdown(claims)
        ),
        repo_root / _oracle_provenance.REPORT_JSON_RELPATH: (
            _oracle_provenance.render_report_json(claims)
        ),
    }
