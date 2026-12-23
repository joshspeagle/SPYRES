# SPDX-License-Identifier: GPL-3.0-or-later
"""Derived routine-level port table from the routine inventory (`#611`).

Combines ``routine_inventory.json`` (what upstream contains) with the
``routine_map`` entries of ``port_manifest.toml`` (what the port claims) to
give routines and upstream lines per file, per module, and for the core engine
modules together. Every routine is at exactly one of four levels:

* ``full``: the file's ``routine_map`` names it, the mapped target passes the
  ``routine_map`` gate (the key is an inventory routine and every symbol is a
  function item), and it is neither listed in ``routine_map_partial`` nor
  demoted by the unported-branch ledger
  (``unported_branches_declarations.toml``,
  ``manifest_policy = "must_mark_partial"`` via ``manifest_routines``,
  ``#1736``);
* ``partial``: mapped as above and either listed in the file's
  ``routine_map_partial`` (the Rust counterpart implements only part of it) or
  demoted via ``manifest_routines`` in ``unported_branches_declarations.toml``
  (``#1736``);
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
source reaches is reported as ``oracle_exact_unreached`` instead.

The ``case_reached`` level (MESA census, ``_case_reached``) counts a fully
mapped routine that MESA ``26.4.1`` executed in at least one case SPYRES
reproduces bit for bit (a strict ``pass`` in the committed baseline).
Executed means a census hit on one of its body statements: gcov also puts
counts on header, ``end``, ``use`` and declaration lines of routines that
never ran, so those lines are dropped from both this level and the
case-taken sets of the reach gate.
``case_reached_not_full`` counts the applicable routines such a case
executed that are not mapped in full (partial, unmapped or deferred), and
``case_reached_na`` those declared not applicable. This is
MESA-side evidence: it does not show that the Rust counterpart ran
(Rust coverage is the planned cross-check, `#1666`). No status in the
manifest is read as evidence of a routine.

Each file gets a status derived from its routines alone (see
``derived_status``); the hand-set ``status`` of the port manifest is not
read. The backlog of unmapped core-engine routines carries failing-case
attribution from ``routine_backlog``.

Renders are verified in memory and asserted untracked in git by
``scripts/dashboard/build_routine_table.py --check``, published on the
documentation site (``benchmarks/routine-table.{md,json}`` and
``benchmarks/oracle-provenance.{md,json}`` via
``scripts/docs/mkdocs_hooks.py``), and uploaded on CI runs as the
``audit-renders`` artifact (``--output-dir`` writes staged or local copies).
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.inventory import (
    _case_reached,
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
UNPORTED_BRANCHES_RELPATH = "benchmarks/dashboard/unported_branches.toml"
UNPORTED_DECLARATIONS_RELPATH = (
    "benchmarks/dashboard/unported_branches_declarations.toml"
)
_UNPORTED_DEMOTE_CLASSIFICATIONS = frozenset(
    {"unported_branch", "declared_unsupported", "deferred_scope"}
)
GENERATOR = "scripts/dashboard/build_routine_table.py"
BACKLOG_MARKDOWN_ROWS = 40
ATTRIBUTED_MARKDOWN_ROWS = 40
LEVELS = (
    "full",
    "partial",
    "deferred_scope",
    "na",
    "unmapped",
    "oracle_exact",
    "oracle_exact_unreached",
    "oracle_print",
    "case_reached",
    "case_reached_not_full",
    "case_reached_na",
)
# Derived file statuses, in display order (see `derived_status`).
FILE_STATUSES = (
    "full",
    "partial",
    "absent",
    "na",
    "no_routines",
    "deferred_scope",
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


def derived_status(
    routines: int, applicable: int, full: int, partial: int, deferred: bool
) -> str:
    """Return a file's status derived from its routines (`#174`).

    The rule, over the file's inventory routines:

    * a file of a deferred-scope module (`#172`): ``deferred_scope``;
    * no routines in the inventory: ``no_routines`` (declarations, include
      files and data tables; routine evidence says nothing about them);
    * every routine declared not applicable: ``na``;
    * every applicable routine mapped in full: ``full``;
    * no applicable routine mapped in full or in part: ``absent``;
    * otherwise: ``partial``.

    Args:
        routines: Number of inventory routines in the file.
        applicable: How many of them are not declared not applicable.
        full: How many applicable routines are mapped in full.
        partial: How many applicable routines are mapped in part.
        deferred: Whether the file belongs to a deferred-scope module.

    Returns:
        One of `FILE_STATUSES`.
    """
    if deferred:
        return "deferred_scope"
    if routines == 0:
        return "no_routines"
    if applicable == 0:
        return "na"
    if full == applicable:
        return "full"
    if full + partial == 0:
        return "absent"
    return "partial"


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


@dataclasses.dataclass(frozen=True, slots=True)
class RoutineRecord:
    """Per-routine classification derived from manifest, inventory, and N/A.

    Attributes:
        upstream_path: Relative POSIX path inside MESA ``26.4.1``.
        module: Canonical dashboard module name.
        routine: Upstream Fortran procedure name (empty for unnamed blocks).
        kind: Procedure kind (``subroutine``, ``function``, ``program``, or
            ``blockdata``).
        parent: Enclosing routine name, or empty string for top-level units.
        first: 1-based starting line in ``upstream_path``.
        last: 1-based inclusive ending line in ``upstream_path``.
        own_lines: Count of lines belonging directly to this routine.
        canonical_id: Unambiguous ``routine_map`` key within ``upstream_path``.
        level: Derived routine-table level (``full``, ``partial``,
            ``deferred_scope``, ``na``, or ``unmapped``).
        routine_key: Matched ``routine_map`` key when mapped, else
            ``canonical_id``.
        rust_target: Mapped Rust target string from ``port_manifest``, or empty.
        na_category: N/A category from ``port_status_na``, or empty.
        na_reason: N/A justification from ``port_status_na``, or empty.
        unported_issues: Issue references from ``unported_branches.toml``
            demoting this routine to ``partial``.
        unported_reasons: Human-readable reasons joined from
            ``unported_branches_declarations.toml`` /
            ``unported_branches.toml`` for demoted ``partial`` routines.
        deferred_scope_issue: Owning deferred-scope tracker issue when
            ``level == "deferred_scope"``.
    """

    upstream_path: str
    module: str
    routine: str
    kind: str
    parent: str
    first: int
    last: int
    own_lines: int
    canonical_id: str
    level: str
    routine_key: str
    rust_target: str
    na_category: str = ""
    na_reason: str = ""
    unported_issues: tuple[str, ...] = ()
    unported_reasons: tuple[str, ...] = ()
    deferred_scope_issue: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class _FileRoutinePartition:
    """Per-file routine classification shared by table and map builders."""

    usable: list[str]
    own: dict[int, int]
    na_ids: set[int]
    na_by_id: dict[int, routine_na.NotApplicable]
    mapped_by_id: dict[int, tuple[str, str]]
    mapped_ids: set[int]
    partial_ids: set[int]
    full_ids: set[int]
    deferred_ids: set[int]
    unmapped_ids: set[int]
    is_deferred: bool


def _classify_file_routines(
    entry: port_manifest.PortManifestEntry,
    routines: list[list[Any]],
    bad: set[tuple[str, str]],
    file_na_entries: list[routine_na.NotApplicable],
    unported_routines: set[tuple[str, str]],
) -> _FileRoutinePartition:
    usable = [
        k for k, _ in entry.routine_map if (entry.upstream_path, k) not in bad
    ]
    rmap = entry.routine_dict()
    own = dict(zip(map(id, routines), own_lines(routines), strict=True))
    na_by_id: dict[int, routine_na.NotApplicable] = {}
    for na in file_na_entries:
        rows = routine_gate.na_rows(na, routines)
        if len(rows) == 1:
            na_by_id[id(rows[0])] = na
    na_ids = set(na_by_id)
    mapped_by_id: dict[int, tuple[str, str]] = {}
    for key in usable:
        hits = routine_gate.match_routines(key, routines)
        if len(hits) == 1:
            mapped_by_id[id(hits[0])] = (key, rmap[key])
    mapped_ids = set(mapped_by_id) - na_ids
    unported_keys = [
        k for k in usable if (entry.upstream_path, k) in unported_routines
    ]
    partial_ids = _credited(
        list(entry.routine_map_partial) + unported_keys, routines
    )
    partial_ids &= mapped_ids
    full_ids = mapped_ids - partial_ids
    is_deferred = entry.module in port_manifest.DEFERRED_SCOPE_MODULES
    unaccounted = {id(r) for r in routines} - mapped_ids - na_ids
    deferred_ids = unaccounted if is_deferred else set()
    unmapped_ids = set() if is_deferred else unaccounted
    return _FileRoutinePartition(
        usable=usable,
        own=own,
        na_ids=na_ids,
        na_by_id=na_by_id,
        mapped_by_id=mapped_by_id,
        mapped_ids=mapped_ids,
        partial_ids=partial_ids,
        full_ids=full_ids,
        deferred_ids=deferred_ids,
        unmapped_ids=unmapped_ids,
        is_deferred=is_deferred,
    )


def load_unported_branch_routine_issues(
    repo_root: pathlib.Path,
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Load demoting ``(upstream_path, routine_key)`` pairs and issue tags.

    Reads ``benchmarks/dashboard/unported_branches.toml`` directly via
    ``tomllib`` (avoiding circular imports with ``unported_branches``) and
    returns every routine attached to an issue-required refusing-branch entry
    together with its deduplicated GitHub issue references.

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.

    Returns:
        Mapping from ``(upstream_path, routine_key)`` to ordered unique issue
        tags (e.g. ``("#286",)``).
    """
    path = repo_root / UNPORTED_BRANCHES_RELPATH
    if not path.is_file():
        return {}
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    branches = raw.get("branches", [])
    if not isinstance(branches, list):
        return {}
    issues_by_routine: dict[tuple[str, str], list[str]] = {}
    for branch in branches:
        if not isinstance(branch, dict):
            continue
        classification = str(branch.get("classification", "")).strip()
        if classification not in _UNPORTED_DEMOTE_CLASSIFICATIONS:
            continue
        issue = str(branch.get("issue", "")).strip()
        raw_routines = branch.get("manifest_routines", [])
        if not isinstance(raw_routines, list):
            continue
        for item in raw_routines:
            up, sep, rk = str(item).strip().partition("::")
            up_clean = up.strip()
            rk_clean = rk.strip()
            if sep and up_clean and rk_clean:
                bucket = issues_by_routine.setdefault((up_clean, rk_clean), [])
                if issue and issue not in bucket:
                    bucket.append(issue)
    return {k: tuple(v) for k, v in issues_by_routine.items()}


def load_unported_branch_routines(
    repo_root: pathlib.Path,
) -> set[tuple[str, str]]:
    """Load ``(upstream_path, routine_key)`` pairs from unported branches.

    Reads ``benchmarks/dashboard/unported_branches.toml`` directly via
    ``tomllib`` (avoiding circular imports with ``unported_branches``) and
    returns every routine attached to an issue-required refusing-branch entry.
    Returns an empty set when the ledger file does not exist.

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.

    Returns:
        Set of ``(upstream_path, routine_key)`` pairs to demote to partial.
    """
    return set(load_unported_branch_routine_issues(repo_root))


def load_unported_branch_routine_reasons(
    repo_root: pathlib.Path,
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Load demotion reasons per ``(upstream_path, routine_key)``.

    Joins demoting branches in ``benchmarks/dashboard/unported_branches.toml``
    against ``notes`` in ``unported_branches_declarations.toml`` (falling back
    to ``id: snippet`` or ``id`` if no declaration note exists).

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.

    Returns:
        Mapping from ``(upstream_path, routine_key)`` to ordered unique reason
        strings.
    """
    path = repo_root / UNPORTED_BRANCHES_RELPATH
    if not path.is_file():
        return {}
    decl_notes: dict[str, str] = {}
    decl_path = repo_root / UNPORTED_DECLARATIONS_RELPATH
    if decl_path.is_file():
        decl_raw = tomllib.loads(decl_path.read_text(encoding="utf-8"))
        for item in decl_raw.get("entries", ()):
            if not isinstance(item, dict):
                continue
            eid = str(item.get("id", "")).strip()
            note = " ".join(str(item.get("notes", "")).split())
            if eid and note:
                decl_notes[eid] = note
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    branches = raw.get("branches", [])
    if not isinstance(branches, list):
        return {}
    reasons_by_routine: dict[tuple[str, str], list[str]] = {}
    for branch in branches:
        if not isinstance(branch, dict):
            continue
        classification = str(branch.get("classification", "")).strip()
        if classification not in _UNPORTED_DEMOTE_CLASSIFICATIONS:
            continue
        bid = str(branch.get("id", "")).strip()
        snippet = " ".join(str(branch.get("snippet", "")).split())
        reason = decl_notes.get(bid) or (
            f"{bid}: {snippet}" if bid and snippet else bid
        )
        if not reason:
            continue
        raw_routines = branch.get("manifest_routines", [])
        if not isinstance(raw_routines, list):
            continue
        for item in raw_routines:
            up, sep, rk = str(item).strip().partition("::")
            up_clean = up.strip()
            rk_clean = rk.strip()
            if sep and up_clean and rk_clean:
                bucket = reasons_by_routine.setdefault((up_clean, rk_clean), [])
                if reason not in bucket:
                    bucket.append(reason)
    return {k: tuple(v) for k, v in reasons_by_routine.items()}


def collect_routine_records(
    repo_root: pathlib.Path,
    *,
    manifest: port_manifest.PortManifest | None = None,
    inventory: Mapping[str, Any] | None = None,
    na_entries: list[routine_na.NotApplicable] | None = None,
    unported_issues: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
    unported_reasons: Mapping[tuple[str, str], tuple[str, ...]] | None = None,
) -> list[RoutineRecord]:
    """Collect per-routine classifications across all inventory files.

    Args:
        repo_root: Repository root containing ``benchmarks/dashboard/``.
        manifest: Optional loaded port manifest.
        inventory: Optional loaded routine inventory mapping.
        na_entries: Optional loaded N/A declarations.
        unported_issues: Optional mapping from ``(upstream_path, routine_key)``
            to demoting issue references.
        unported_reasons: Optional mapping from ``(upstream_path, routine_key)``
            to demoting reason strings.

    Returns:
        Deterministic list of :class:`RoutineRecord` objects ordered by
        manifest entry and inventory order.
    """
    loaded_manifest = (
        port_manifest.load_port_manifest_from_repo(repo_root)
        if manifest is None
        else manifest
    )
    loaded_inventory: Mapping[str, Any] = (
        routine_inventory.load_inventory(
            repo_root / routine_inventory.INVENTORY_RELPATH
        )
        if inventory is None
        else inventory
    )
    loaded_na = (
        routine_na.load_na(repo_root / routine_na.NA_RELPATH)
        if na_entries is None
        else na_entries
    )
    loaded_unported = (
        load_unported_branch_routine_issues(repo_root)
        if unported_issues is None
        else unported_issues
    )
    loaded_reasons = (
        load_unported_branch_routine_reasons(repo_root)
        if unported_reasons is None
        else unported_reasons
    )
    inv_dict = dict(loaded_inventory)
    bad = {
        (v.upstream_path, v.routine)
        for v in routine_gate.collect_violations(
            loaded_manifest, inv_dict, repo_root
        )
    }
    na_by_path: dict[str, list[routine_na.NotApplicable]] = {}
    for na in loaded_na:
        na_by_path.setdefault(na.upstream_path, []).append(na)
    unported_keys = set(loaded_unported)
    inv_files = loaded_inventory.get("files", {})

    records: list[RoutineRecord] = []
    for entry in loaded_manifest.entries:
        rec = inv_files.get(entry.upstream_path)
        if rec is None:
            continue
        routines = rec["routines"]
        part = _classify_file_routines(
            entry,
            routines,
            bad,
            na_by_path.get(entry.upstream_path, []),
            unported_keys,
        )
        for r in routines:
            rid = id(r)
            cid = routine_gate.canonical_routine_id(r, routines)
            mapped = part.mapped_by_id.get(rid)
            if rid in part.na_ids:
                level = "na"
                na_item = part.na_by_id[rid]
                na_cat = na_item.category
                na_rsn = na_item.reason
                rkey = cid
                rust_tgt = ""
                u_issues: tuple[str, ...] = ()
                u_reasons: tuple[str, ...] = ()
                def_issue = ""
            elif rid in part.partial_ids:
                level = "partial"
                na_cat = ""
                na_rsn = ""
                rkey, rust_tgt = mapped if mapped is not None else (cid, "")
                u_issues = loaded_unported.get((entry.upstream_path, rkey), ())
                u_reasons = loaded_reasons.get((entry.upstream_path, rkey), ())
                def_issue = ""
            elif rid in part.full_ids:
                level = "full"
                na_cat = ""
                na_rsn = ""
                rkey, rust_tgt = mapped if mapped is not None else (cid, "")
                u_issues = ()
                u_reasons = ()
                def_issue = ""
            elif rid in part.deferred_ids:
                level = "deferred_scope"
                na_cat = ""
                na_rsn = ""
                rkey = cid
                rust_tgt = ""
                u_issues = ()
                u_reasons = ()
                def_issue = port_manifest.DEFERRED_SCOPE_ISSUES.get(
                    entry.module, ""
                )
            else:
                level = "unmapped"
                na_cat = ""
                na_rsn = ""
                rkey = cid
                rust_tgt = ""
                u_issues = ()
                u_reasons = ()
                def_issue = ""

            records.append(
                RoutineRecord(
                    upstream_path=entry.upstream_path,
                    module=entry.module,
                    routine=str(r[0]),
                    kind=str(r[1]),
                    parent=str(r[2]),
                    first=int(r[3]),
                    last=int(r[4]),
                    own_lines=part.own[rid],
                    canonical_id=cid,
                    level=level,
                    routine_key=rkey,
                    rust_target=rust_tgt,
                    na_category=na_cat,
                    na_reason=na_rsn,
                    unported_issues=u_issues,
                    unported_reasons=u_reasons,
                    deferred_scope_issue=def_issue,
                )
            )
    return records


def build_table(
    manifest: port_manifest.PortManifest,
    inventory: dict[str, Any],
    repo_root: pathlib.Path,
    *,
    oracle_ids: tuple[set[str], set[str]] | None = None,
    gaps: list[tuple[str, str]] | None = None,
    na_entries: list[routine_na.NotApplicable] | None = None,
    reach_demoted: dict[str, str] | None = None,
    case_reached: tuple[str, dict[str, int], int] | None = None,
    unported_routines: set[tuple[str, str]] | None = None,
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
        case_reached: ``(state, {census key: strict-pass cases that ran
            it}, strict-pass census cases)`` of ``_case_reached``; read
            from the committed map and baseline when ``None``.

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
    if case_reached is None:
        case_reached = _case_reached.reached_keys(repo_root)
    reached_state, reached, reached_pass_cases = case_reached
    if gaps is None:
        gaps = routine_backlog.load_gap_cases(repo_root)
    if na_entries is None:
        na_entries = routine_na.load_na(repo_root / routine_na.NA_RELPATH)
    if unported_routines is None:
        unported_routines = load_unported_branch_routines(repo_root)
    na_by_path: dict[str, list[routine_na.NotApplicable]] = {}
    for na in na_entries:
        na_by_path.setdefault(na.upstream_path, []).append(na)
    files: list[dict[str, Any]] = []
    backlog: list[dict[str, Any]] = []
    for entry in manifest.entries:
        rec = inventory["files"].get(entry.upstream_path)
        if rec is None:
            continue
        routines = rec["routines"]
        part = _classify_file_routines(
            entry,
            routines,
            bad,
            na_by_path.get(entry.upstream_path, []),
            unported_routines,
        )
        usable = part.usable
        own = part.own
        na_ids = part.na_ids
        partial_ids = part.partial_ids
        full_ids = part.full_ids
        is_deferred = part.is_deferred
        deferred_ids = part.deferred_ids
        unmapped_ids = part.unmapped_ids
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
        run_ids = {
            id(r)
            for r in routines
            if f"{entry.upstream_path}:"
            f"{routine_gate.canonical_routine_id(r, routines)}" in reached
        }
        levels = {
            "full": full_ids,
            "partial": partial_ids,
            "deferred_scope": deferred_ids,
            "na": na_ids,
            "oracle_exact": exact_here,
            "oracle_exact_unreached": unreached_here,
            "oracle_print": print_here,
            "unmapped": unmapped_ids,
            "case_reached": run_ids & full_ids,
            "case_reached_not_full": run_ids - full_ids - na_ids,
            "case_reached_na": run_ids & na_ids,
        }
        count = {k: len(v) for k, v in levels.items()}
        lines = {k: sum(own[i] for i in v) for k, v in levels.items()}
        status = derived_status(
            len(routines),
            len(routines) - count["na"],
            count["full"],
            count["partial"],
            is_deferred,
        )
        row: dict[str, Any] = {
            "upstream_path": entry.upstream_path,
            "module": entry.module,
            "status": status,
            "upstream_lines": rec["lines"],
            "routines": len(routines),
            "lines_in_routines": sum(own.values()),
            "lines_outside_routines": rec["outside"],
        }
        for level in LEVELS:
            row[f"routines_{level}"] = count[level]
            row[f"lines_{level}"] = lines[level]
        files.append(row)
        if entry.module in port_manifest.CORE_ENGINE_MODULES:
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
            "case_reached_state": reached_state,
            "case_reached_pass_cases": reached_pass_cases,
            "case_reached_census_cases": len(census["measured"]),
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
        "files": files,
        "backlog": backlog,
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
    for status in FILE_STATUSES:
        out[f"files_{status}"] = sum(1 for f in rows if f["status"] == status)
    applicable = total - out["lines_na"]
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
    out["pct_lines_case_reached"] = _pct(out["lines_case_reached"], total)
    return out


def render_json(table: dict[str, Any]) -> str:
    """Render the table as deterministic JSON, one file row per line."""
    parts = {k: table[k] for k in ("header", "engine", "modules")}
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
        f"{m['files_full']:,} / {m['files_partial']:,} / "
        f"{m['files_absent']:,} | "
        f"{m['routines_case_reached']:,} / "
        f"{m['routines_case_reached_not_full']:,} / "
        f"{m['routines_case_reached_na']:,} |"
    )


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
        "the `routine_map` gate, and the routine is neither listed in "
        "`routine_map_partial` nor demoted by the unported-branch ledger "
        "(`unported_branches_declarations.toml` `manifest_routines`, `#1736`).",
        "* `partial`: mapped as above and either listed in the file's "
        "`routine_map_partial` or demoted via `manifest_routines` in "
        "`benchmarks/dashboard/unported_branches_declarations.toml` (`#1736`), "
        "because the Rust counterpart implements only part of the upstream "
        "routine.",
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
        "* `case-reached (MESA census)`: the routine is mapped in full and "
        "MESA 26.4.1 executed at least one of its body statements (gcov "
        "census, #1520; counts on header, `end`, `use` and declaration "
        "lines are dropped, here and in the reach gate's case-taken lines, "
        "because gcov puts them on routines that never ran) in a case "
        "SPYRES reproduces bit for bit (a strict `pass` in "
        "the committed baseline). `case-reached, not mapped in full` counts "
        "the partial, unmapped and deferred routines such a case executed, "
        "and `case-reached, N/A` the routines declared not applicable that "
        "it executed. This is MESA-side "
        "evidence only: it shows that MESA ran the routine in a case whose "
        "full history SPYRES reproduces exactly, not that the Rust "
        "counterpart ran. Rust line coverage of the strict nightly is the "
        "planned cross-check (#1666).",
        "",
        f"Case-reached map: `{_case_reached.CASE_REACHED_RELPATH}`, state "
        f"`{head['case_reached_state']}`, "
        f"{head['case_reached_pass_cases']} of "
        f"{head['case_reached_census_cases']} census cases are strict "
        "passes. Any state but `current` credits no routine.",
        "",
        f"{head['files_not_in_inventory']} manifest files are not in the "
        "inventory (C sources and STELLA `.trf` files whose `.f` siblings "
        "the build compiles) and are excluded from "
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
        f"| Lines in case-reached routines (MESA census) | "
        f"{eng['lines_case_reached']:,} |",
        f"| Lines in case-reached routines not mapped in full | "
        f"{eng['lines_case_reached_not_full']:,} |",
        f"| Lines in case-reached routines declared N/A | "
        f"{eng['lines_case_reached_na']:,} |",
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
        f"| Files by derived status (full / partial / absent / N/A / "
        f"no routines) | {eng['files_full']:,} / {eng['files_partial']:,} / "
        f"{eng['files_absent']:,} / {eng['files_na']:,} / "
        f"{eng['files_no_routines']:,} |",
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
        f"| Case-reached routines, MESA census (mapped in full / not / "
        f"N/A) | {eng['routines_case_reached']:,} / "
        f"{eng['routines_case_reached_not_full']:,} / "
        f"{eng['routines_case_reached_na']:,} |",
        "",
        "The line-weighted figures count only the own lines of routines "
        "that carry the named evidence; the mapping levels are not a "
        "statement about agreement with MESA, which only the oracle levels "
        "measure.",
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
        "Full excl. N/A | Oracle (exact / print) | "
        "Files full / partial / absent | Case-reached (full / not / N/A) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: |",
    ]
    lines.extend(_mod_row(f"`{m}`", row) for m, row in table["modules"].items())
    lines += [
        "",
        "## Derived file status",
        "",
        "Each file's status is derived from its routines; the hand-set "
        "`status` of the port manifest is not read (`#174`):",
        "",
        "* `full`: every applicable routine (not declared N/A) is mapped in "
        "full;",
        "* `partial`: some applicable routine is mapped in full or in part, "
        "and some applicable routine is unmapped or marked `partial` (either "
        "via `routine_map_partial` or ledger demotion under `#1736`);",
        "* `absent`: no applicable routine is mapped;",
        "* `na`: every routine is declared not applicable;",
        "* `no_routines`: the inventory finds no routine in the file "
        "(declarations, include files, data tables), so routine evidence "
        "says nothing about it;",
        "* `deferred_scope`: a file of the deferred `stella` module (`#172`).",
        "",
        "## Per file (files with routines, outside deferred scope)",
        "",
        "| File | Module | Status | Lines | Routines | Full | "
        "Partial | N/A | Oracle (exact / print) | Lines full | "
        "Lines partial | Lines N/A | "
        "Lines unmapped | Outside |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in table["files"]:
        if f["status"] in ("no_routines", "deferred_scope"):
            continue
        lines.append(
            f"| `{f['upstream_path']}` | `{f['module']}` | {f['status']} | "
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
        f"{len(backlog):,} routines in core-engine files have no "
        "gate-checked `routine_map` entry and are not declared N/A "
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


def stale_reach_summary(table: Mapping[str, Any]) -> list[str]:
    """Return descriptions of any stale reach counts or states in ``table``."""
    head = table.get("header")
    if not isinstance(head, Mapping):
        return []
    problems: list[str] = []
    reach_modules = head.get("reach_modules")
    if isinstance(reach_modules, Mapping):
        for mod, entry in sorted(reach_modules.items()):
            if not isinstance(entry, Mapping):
                continue
            ids = entry.get("ids")
            if isinstance(ids, Mapping):
                stale_cnt = int(ids.get("stale", 0) or 0)
                if stale_cnt > 0:
                    problems.append(f"reach_modules[{mod}]: stale={stale_cnt}")
    reach_census = head.get("reach_census")
    if isinstance(reach_census, Sequence) and not isinstance(
        reach_census, (str, bytes)
    ):
        for item in reach_census:
            if isinstance(item, Mapping) and item.get("state") == "stale":
                mod_name = item.get("module", "?")
                problems.append(f"reach_census[{mod_name}]: state=stale")
    if head.get("case_reached_state") == "stale":
        problems.append("case_reached_state: stale")
    return problems


def build_outputs_and_table(
    repo_root: pathlib.Path,
) -> tuple[dict[pathlib.Path, str], dict[str, Any]]:
    """Build expected table outputs alongside the structured table mapping."""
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
    outputs = {
        repo_root / MD_RELPATH: render_markdown(table),
        repo_root / JSON_RELPATH: render_json(table),
        repo_root / _oracle_provenance.REPORT_MD_RELPATH: (
            _oracle_provenance.render_report_markdown(claims)
        ),
        repo_root / _oracle_provenance.REPORT_JSON_RELPATH: (
            _oracle_provenance.render_report_json(claims)
        ),
    }
    return outputs, table


def render_outputs(repo_root: pathlib.Path) -> dict[pathlib.Path, str]:
    """Return the expected content of the table files for ``repo_root``."""
    outputs, _table = build_outputs_and_table(repo_root)
    return outputs
