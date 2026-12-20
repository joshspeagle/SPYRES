# SPDX-License-Identifier: GPL-3.0-or-later
"""Search, ranking, and formatting helpers for MESA-to-SPYRES lookups."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from spyres.migrate import schema

_KIND_ORDER: dict[schema.EntryKind, int] = {
    schema.EntryKind.CONTROL: 0,
    schema.EntryKind.COLUMN: 1,
    schema.EntryKind.HOOK: 2,
    schema.EntryKind.FIELD: 3,
    schema.EntryKind.ROUTINE: 4,
}


@dataclasses.dataclass(frozen=True, slots=True)
class EntrySearchKeys:
    """Normalized lookup keys extracted from a :class:`schema.MigrationEntry`.

    Attributes:
        primary: Lowercase keys derived from MESA identifiers, namelist
            qualifiers, and routine canonical/leaf names.
        secondary: Lowercase keys derived from ``python_name`` and
            ``rust_target`` file paths and symbol names.
    """

    primary: tuple[str, ...]
    secondary: tuple[str, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class LookupReport:
    """Structured result from querying a :class:`store.MigrationMap`.

    Attributes:
        query: Raw user query string.
        exact: Whether exact identifier matching was requested.
        kind: Optional :class:`schema.EntryKind` filter value.
        status: Optional :class:`schema.MigrationStatus` filter value.
        map_dir: Optional resolved migration-map fragment directory.
        repo_root: Optional resolved repository root directory.
        matches: Matched :class:`schema.MigrationEntry` records in rank order.
        origins: Mapping from matched ``entry.identity_key`` to origin label.
    """

    query: str
    exact: bool
    kind: str | None
    status: str | None
    map_dir: str
    repo_root: str
    matches: tuple[schema.MigrationEntry, ...]
    origins: Mapping[tuple[str, ...], str]

    def to_dict(self) -> dict[str, object]:
        """Serialize this lookup report to a JSON-compatible dictionary."""
        return {
            "schema_version": schema.SCHEMA_VERSION,
            "query": self.query,
            "exact": self.exact,
            "filters": {
                "kind": self.kind,
                "status": self.status,
            },
            "map_dir": self.map_dir,
            "repo_root": self.repo_root,
            "count": len(self.matches),
            "matches": [
                {
                    "kind": entry.kind.value,
                    "namelist": entry.namelist,
                    "mesa_name": entry.mesa_name,
                    "mesa_source": entry.mesa_source,
                    "rust_target": entry.rust_target,
                    "python_name": entry.python_name,
                    "status": entry.status.value,
                    "transform": entry.transform,
                    "evidence": entry.evidence,
                    "issues": list(entry.issues),
                    "read_when": entry.read_when,
                    "notes": entry.notes,
                    "origin": self.origins.get(entry.identity_key, ""),
                }
                for entry in self.matches
            ],
        }


def _append_unique(bucket: list[str], seen: set[str], value: str) -> None:
    norm = value.strip().lower()
    if norm and norm not in seen:
        seen.add(norm)
        bucket.append(norm)


def entry_search_keys(entry: schema.MigrationEntry) -> EntrySearchKeys:
    """Extract normalized primary and secondary search keys for ``entry``.

    Primary keys cover ``mesa_name``, namelist-qualified control keys
    (``<namelist>::<mesa_name>`` and ``<namelist>.<mesa_name>``), and routine
    canonical or leaf procedure names. Secondary keys cover ``python_name``
    (full and leaf) and ``rust_target`` (full target, file path, symbol paths,
    and leaf symbol names).

    Args:
        entry: Validated migration-map entry.

    Returns:
        :class:`EntrySearchKeys` containing deduplicated lowercase keys.
    """
    primary: list[str] = []
    seen_p: set[str] = set()
    secondary: list[str] = []
    seen_s: set[str] = set()

    _append_unique(primary, seen_p, entry.mesa_name)
    if entry.kind == schema.EntryKind.CONTROL and entry.namelist:
        _append_unique(primary, seen_p, f"{entry.namelist}::{entry.mesa_name}")
        _append_unique(primary, seen_p, f"{entry.namelist}.{entry.mesa_name}")

    if (
        entry.kind
        in (
            schema.EntryKind.COLUMN,
            schema.EntryKind.FIELD,
            schema.EntryKind.HOOK,
        )
        and ":" in entry.mesa_name
        and "::" not in entry.mesa_name
    ):
        _, _, bare_name = entry.mesa_name.partition(":")
        _append_unique(primary, seen_p, bare_name)

    if entry.kind == schema.EntryKind.ROUTINE and "::" in entry.mesa_name:
        _, _, canonical_id = entry.mesa_name.partition("::")
        _append_unique(primary, seen_p, canonical_id)
        if "::" in canonical_id:
            _append_unique(primary, seen_p, canonical_id.rsplit("::", 1)[-1])
        if "@" in canonical_id and not canonical_id.startswith("@"):
            bare = canonical_id.split("@", 1)[0]
            _append_unique(primary, seen_p, bare)
            if "::" in bare:
                _append_unique(primary, seen_p, bare.rsplit("::", 1)[-1])

    if entry.python_name:
        _append_unique(secondary, seen_s, entry.python_name)
        if "." in entry.python_name:
            _append_unique(
                secondary, seen_s, entry.python_name.rsplit(".", 1)[-1]
            )

    if entry.rust_target:
        _append_unique(secondary, seen_s, entry.rust_target)
        head, sep, sym_part = entry.rust_target.partition("::")
        path_only = head.partition(":")[0]
        _append_unique(secondary, seen_s, path_only)
        if sep and sym_part:
            for sym in sym_part.split("+"):
                _append_unique(secondary, seen_s, sym)
                if "::" in sym:
                    _append_unique(secondary, seen_s, sym.rsplit("::", 1)[-1])

    return EntrySearchKeys(
        primary=tuple(primary),
        secondary=tuple(secondary),
    )


def _match_tier(
    entry: schema.MigrationEntry, query_norm: str, *, exact: bool
) -> int | None:
    keys = entry_search_keys(entry)
    if query_norm in keys.primary:
        return 0
    if query_norm in keys.secondary:
        return 1
    if exact:
        return None
    if any(k.startswith(query_norm) for k in keys.primary):
        return 2
    if any(query_norm in k for k in keys.primary):
        return 3
    if any(k.startswith(query_norm) for k in keys.secondary):
        return 4
    if any(query_norm in k for k in keys.secondary):
        return 5
    return None


def lookup_entries(
    entries: Sequence[schema.MigrationEntry],
    query: str,
    *,
    kind: schema.EntryKind | str | None = None,
    status: schema.MigrationStatus | str | None = None,
    exact: bool = False,
    limit: int | None = None,
) -> tuple[schema.MigrationEntry, ...]:
    """Search migration entries across MESA, Python, Rust, and routine keys.

    Matching is case-insensitive and returns results ordered deterministically
    by match quality tier (exact MESA/key match, exact Python/Rust match,
    MESA/key prefix, MESA/key substring, Python/Rust prefix, Python/Rust
    substring) and then ``(kind, namelist, mesa_name)``.

    Args:
        entries: Sequence of migration-map rows to search.
        query: Non-empty identifier or substring to search for. Empty or
            whitespace-only queries return an empty tuple.
        kind: Optional :class:`schema.EntryKind` filter.
        status: Optional :class:`schema.MigrationStatus` filter.
        exact: When ``True``, restrict to exact key matches across primary and
            secondary keys.
        limit: Optional maximum number of matches to return (``>= 0``).

    Returns:
        Tuple of matching :class:`schema.MigrationEntry` objects.

    Raises:
        ValueError: If ``kind``, ``status``, or ``limit`` is invalid.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    target_kind = schema.EntryKind(kind) if kind is not None else None
    target_status = (
        schema.MigrationStatus(status) if status is not None else None
    )

    q_norm = query.strip().lower()
    if not q_norm or limit == 0:
        return ()

    scored: list[tuple[int, int, str, str, schema.MigrationEntry]] = []
    for entry in entries:
        if target_kind is not None and entry.kind != target_kind:
            continue
        if target_status is not None and entry.status != target_status:
            continue
        tier = _match_tier(entry, q_norm, exact=exact)
        if tier is None:
            continue
        scored.append(
            (
                tier,
                _KIND_ORDER.get(entry.kind, 99),
                entry.namelist.lower(),
                entry.mesa_name.lower(),
                entry,
            )
        )

    scored.sort(key=lambda item: item[:4])
    matched = tuple(item[4] for item in scored)
    if limit is not None:
        return matched[:limit]
    return matched


def build_lookup_report(
    entries: Sequence[schema.MigrationEntry],
    origins: Mapping[tuple[str, ...], str],
    query: str,
    *,
    kind: schema.EntryKind | str | None = None,
    status: schema.MigrationStatus | str | None = None,
    exact: bool = False,
    limit: int | None = None,
    map_dir: str = "",
    repo_root: str = "",
) -> LookupReport:
    """Execute a lookup and wrap matches with origin and filter metadata.

    Args:
        entries: Sequence of migration-map rows to search.
        origins: Origin mapping keyed by ``entry.identity_key``.
        query: Search query string.
        kind: Optional entry kind filter.
        status: Optional migration status filter.
        exact: Whether to restrict to exact identifier matches.
        limit: Optional maximum number of matches to return.
        map_dir: Optional fragment directory path for reporting.
        repo_root: Optional repository root path for reporting.

    Returns:
        Populated :class:`LookupReport`.
    """
    norm_kind = schema.EntryKind(kind).value if kind is not None else None
    norm_status = (
        schema.MigrationStatus(status).value if status is not None else None
    )
    matches = lookup_entries(
        entries,
        query,
        kind=norm_kind,
        status=norm_status,
        exact=exact,
        limit=limit,
    )
    matched_origins = {
        entry.identity_key: origins[entry.identity_key]
        for entry in matches
        if entry.identity_key in origins
    }
    return LookupReport(
        query=query,
        exact=exact,
        kind=norm_kind,
        status=norm_status,
        map_dir=map_dir,
        repo_root=repo_root,
        matches=matches,
        origins=matched_origins,
    )


def format_lookup_text(report: LookupReport) -> str:
    """Render a :class:`LookupReport` as human-readable terminal text.

    Args:
        report: Lookup report returned by :func:`build_lookup_report`.

    Returns:
        Formatted multiline summary showing MESA source, status, Rust target,
        Python name, transform, evidence, and linked issues for each match.
    """
    filters: list[str] = []
    if report.kind is not None:
        filters.append(f"kind={report.kind}")
    if report.status is not None:
        filters.append(f"status={report.status}")
    if report.exact:
        filters.append("exact=true")
    filter_note = f" ({', '.join(filters)})" if filters else ""

    if not report.matches:
        return (
            f"No migration map entries matched {report.query!r}{filter_note}."
        )

    if len(report.matches) > 1:
        header = (
            f"Ambiguous query {report.query!r}{filter_note}: "
            f"found {len(report.matches)} entries:"
        )
    else:
        header = f"Found 1 entry for {report.query!r}{filter_note}:"
    lines: list[str] = [header]
    for idx, entry in enumerate(report.matches, start=1):
        label = (
            f"{entry.namelist}::{entry.mesa_name}"
            if entry.namelist
            else entry.mesa_name
        )
        issues_str = ", ".join(entry.issues) if entry.issues else "(none)"
        lines.extend(
            [
                "",
                f"[{idx}] {entry.kind.value}  {label}  [{entry.status.value}]",
                f"    MESA source:  {entry.mesa_source}",
                f"    Rust target:  {entry.rust_target or '(none)'}",
                f"    Python name:  {entry.python_name or '(none)'}",
                f"    Transform:    {entry.transform or '(none)'}",
                f"    Evidence:     {entry.evidence or '(none)'}",
                f"    Issues:       {issues_str}",
            ]
        )
        if entry.read_when:
            lines.append(f"    Read when:    {entry.read_when}")
        if entry.notes:
            lines.append(f"    Notes:        {entry.notes}")
        origin = report.origins.get(entry.identity_key, "")
        if origin:
            lines.append(f"    Origin:       {origin}")
    return "\n".join(lines)
