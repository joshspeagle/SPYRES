# SPDX-License-Identifier: GPL-3.0-or-later
"""Search, ranking, and formatting helpers for MESA-to-SPYRES lookups."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence

from spyres.migrate import schema

INTERNAL_WRITE_KIND: str = "internal_write"
LOOKUP_KINDS: tuple[str, ...] = (
    *(k.value for k in schema.EntryKind),
    INTERNAL_WRITE_KIND,
)
LookupItem = schema.MigrationEntry | schema.InternalWriteEntry

_KIND_ORDER: dict[str, int] = {
    schema.EntryKind.CONTROL.value: 0,
    schema.EntryKind.COLUMN.value: 1,
    schema.EntryKind.HOOK.value: 2,
    schema.EntryKind.FIELD.value: 3,
    schema.EntryKind.ROUTINE.value: 4,
    INTERNAL_WRITE_KIND: 5,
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
        kind: Optional entry kind filter value (including
            ``"internal_write"``).
        status: Optional :class:`schema.MigrationStatus` filter value.
        map_dir: Optional resolved migration-map fragment directory.
        repo_root: Optional resolved repository root directory.
        matches: Matched :class:`schema.MigrationEntry` or
            :class:`schema.InternalWriteEntry` records in rank order.
        origins: Mapping from matched origin key to origin label.
    """

    query: str
    exact: bool
    kind: str | None
    status: str | None
    map_dir: str
    repo_root: str
    matches: tuple[LookupItem, ...]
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
                _match_to_dict(entry, self.origins) for entry in self.matches
            ],
        }


def _item_kind_value(entry: LookupItem) -> str:
    if isinstance(entry, schema.InternalWriteEntry):
        return INTERNAL_WRITE_KIND
    return entry.kind.value


def _item_origin_key(entry: LookupItem) -> tuple[str, ...]:
    if isinstance(entry, schema.InternalWriteEntry):
        return (INTERNAL_WRITE_KIND, entry.identity_key)
    return entry.identity_key


def _item_tie_key(entry: LookupItem) -> str:
    if isinstance(entry, schema.InternalWriteEntry):
        return entry.site_id.lower()
    return ""


def _match_to_dict(
    entry: LookupItem, origins: Mapping[tuple[str, ...], str]
) -> dict[str, object]:
    origin = origins.get(_item_origin_key(entry), "")
    if isinstance(entry, schema.InternalWriteEntry):
        return {
            "kind": INTERNAL_WRITE_KIND,
            "site_id": entry.site_id,
            "namelist": entry.namelist,
            "mesa_name": entry.mesa_name,
            "mesa_source": entry.mesa_source,
            "rust_target": entry.rust_target,
            "python_name": "",
            "status": entry.status.value,
            "transform": "",
            "trigger": entry.trigger,
            "evidence": entry.evidence,
            "issues": list(entry.issues),
            "read_when": entry.trigger,
            "notes": entry.notes,
            "origin": origin,
        }
    return {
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
        "origin": origin,
    }


def _normalize_lookup_kind(
    kind: schema.EntryKind | str | None,
) -> str | None:
    if kind is None:
        return None
    if isinstance(kind, schema.EntryKind):
        return kind.value
    if kind in LOOKUP_KINDS:
        return kind
    raise ValueError(
        f"{kind!r} is not a valid lookup kind; expected one of "
        f"{list(LOOKUP_KINDS)}"
    )


def _append_unique(bucket: list[str], seen: set[str], value: str) -> None:
    norm = value.strip().lower()
    if norm and norm not in seen:
        seen.add(norm)
        bucket.append(norm)


def _append_rust_target_keys(
    secondary: list[str], seen_s: set[str], rust_target: str
) -> None:
    if not rust_target:
        return
    _append_unique(secondary, seen_s, rust_target)
    head, sep, sym_part = rust_target.partition("::")
    path_only = head.partition(":")[0]
    _append_unique(secondary, seen_s, path_only)
    if sep and sym_part:
        for sym in sym_part.split("+"):
            _append_unique(secondary, seen_s, sym)
            if "::" in sym:
                _append_unique(secondary, seen_s, sym.rsplit("::", 1)[-1])


def entry_search_keys(entry: LookupItem) -> EntrySearchKeys:
    """Extract normalized primary and secondary search keys for ``entry``.

    For standard :class:`schema.MigrationEntry` rows, primary keys cover
    ``mesa_name``, namelist-qualified control keys
    (``<namelist>::<mesa_name>`` and ``<namelist>.<mesa_name>``), and routine
    canonical or leaf procedure names; secondary keys cover ``python_name``
    (full and leaf) and ``rust_target`` (full target, file path, symbol paths,
    and leaf symbol names).

    For :class:`schema.InternalWriteEntry` rows, primary keys cover
    ``site_id``, ``mesa_name``, ``<namelist>::<mesa_name>``, and
    ``<namelist>.<mesa_name>``; secondary keys cover ``namelist``,
    ``mesa_source`` (full citation and path), ``rust_target`` keys,
    ``trigger``, ``issues``, and ``notes``.

    Args:
        entry: Validated migration-map or internal-write entry.

    Returns:
        :class:`EntrySearchKeys` containing deduplicated lowercase keys.
    """
    primary: list[str] = []
    seen_p: set[str] = set()
    secondary: list[str] = []
    seen_s: set[str] = set()

    if isinstance(entry, schema.InternalWriteEntry):
        _append_unique(primary, seen_p, entry.site_id)
        _append_unique(primary, seen_p, entry.mesa_name)
        if entry.namelist:
            _append_unique(
                primary, seen_p, f"{entry.namelist}::{entry.mesa_name}"
            )
            _append_unique(
                primary, seen_p, f"{entry.namelist}.{entry.mesa_name}"
            )
            _append_unique(secondary, seen_s, entry.namelist)
        if entry.mesa_source:
            _append_unique(secondary, seen_s, entry.mesa_source)
            _append_unique(
                secondary, seen_s, entry.mesa_source.partition(":")[0]
            )
        _append_rust_target_keys(secondary, seen_s, entry.rust_target)
        if entry.trigger:
            _append_unique(secondary, seen_s, entry.trigger)
        for issue in entry.issues:
            _append_unique(secondary, seen_s, issue)
        if entry.notes:
            _append_unique(secondary, seen_s, entry.notes)
        return EntrySearchKeys(
            primary=tuple(primary),
            secondary=tuple(secondary),
        )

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

    _append_rust_target_keys(secondary, seen_s, entry.rust_target)

    return EntrySearchKeys(
        primary=tuple(primary),
        secondary=tuple(secondary),
    )


def _match_tier(
    entry: LookupItem, query_norm: str, *, exact: bool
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
                _KIND_ORDER.get(entry.kind.value, 99),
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


def lookup_internal_writes(
    internal_writes: Sequence[schema.InternalWriteEntry],
    query: str,
    *,
    status: schema.MigrationStatus | str | None = None,
    exact: bool = False,
    limit: int | None = None,
) -> tuple[schema.InternalWriteEntry, ...]:
    """Search ``internal_writes.toml`` rows across site, MESA, and Rust keys.

    Args:
        internal_writes: Sequence of internal-write catalogue entries.
        query: Non-empty identifier or substring to search for. Empty or
            whitespace-only queries return an empty tuple.
        status: Optional :class:`schema.MigrationStatus` filter.
        exact: When ``True``, restrict to exact key matches.
        limit: Optional maximum number of matches to return (``>= 0``).

    Returns:
        Tuple of matching :class:`schema.InternalWriteEntry` objects ordered by
        match quality tier and ``(namelist, mesa_name, site_id)``.

    Raises:
        ValueError: If ``status`` or ``limit`` is invalid.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    target_status = (
        schema.MigrationStatus(status) if status is not None else None
    )

    q_norm = query.strip().lower()
    if not q_norm or limit == 0:
        return ()

    scored: list[tuple[int, str, str, str, schema.InternalWriteEntry]] = []
    for entry in internal_writes:
        if target_status is not None and entry.status != target_status:
            continue
        tier = _match_tier(entry, q_norm, exact=exact)
        if tier is None:
            continue
        scored.append(
            (
                tier,
                entry.namelist.lower(),
                entry.mesa_name.lower(),
                entry.site_id.lower(),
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
    internal_writes: Sequence[schema.InternalWriteEntry] = (),
    internal_write_origins: Mapping[str, str] | None = None,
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
        internal_writes: Optional sequence of ``internal_writes.toml`` entries.
        internal_write_origins: Optional origin mapping keyed by
            ``internal_write.identity_key``.
        kind: Optional entry kind filter (including ``"internal_write"``).
        status: Optional migration status filter.
        exact: Whether to restrict to exact identifier matches.
        limit: Optional maximum number of matches to return.
        map_dir: Optional fragment directory path for reporting.
        repo_root: Optional repository root path for reporting.

    Returns:
        Populated :class:`LookupReport`.

    Raises:
        ValueError: If ``kind``, ``status``, or ``limit`` is invalid.
    """
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")
    norm_kind = _normalize_lookup_kind(kind)
    norm_status = (
        schema.MigrationStatus(status).value if status is not None else None
    )

    q_norm = query.strip().lower()
    scored: list[tuple[int, int, str, str, str, LookupItem]] = []
    if q_norm and limit != 0:
        if norm_kind != INTERNAL_WRITE_KIND:
            std_matches = lookup_entries(
                entries,
                query,
                kind=norm_kind,
                status=norm_status,
                exact=exact,
            )
            for item in std_matches:
                tier = _match_tier(item, q_norm, exact=exact)
                if tier is None:
                    continue
                scored.append(
                    (
                        tier,
                        _KIND_ORDER.get(item.kind.value, 99),
                        item.namelist.lower(),
                        item.mesa_name.lower(),
                        "",
                        item,
                    )
                )
        if internal_writes and norm_kind in (None, INTERNAL_WRITE_KIND):
            iw_matches = lookup_internal_writes(
                internal_writes,
                query,
                status=norm_status,
                exact=exact,
            )
            for iw in iw_matches:
                tier = _match_tier(iw, q_norm, exact=exact)
                if tier is None:
                    continue
                scored.append(
                    (
                        tier,
                        _KIND_ORDER[INTERNAL_WRITE_KIND],
                        iw.namelist.lower(),
                        iw.mesa_name.lower(),
                        iw.site_id.lower(),
                        iw,
                    )
                )

    scored.sort(key=lambda item: item[:5])
    matches = tuple(item[5] for item in scored)
    if limit is not None:
        matches = matches[:limit]

    iw_origins = internal_write_origins or {}
    matched_origins: dict[tuple[str, ...], str] = {}
    for entry in matches:
        if isinstance(entry, schema.InternalWriteEntry):
            origin = iw_origins.get(entry.identity_key, "")
            if origin:
                matched_origins[_item_origin_key(entry)] = origin
        elif entry.identity_key in origins:
            matched_origins[entry.identity_key] = origins[entry.identity_key]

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
        issues_str = ", ".join(entry.issues) if entry.issues else "(none)"
        if isinstance(entry, schema.InternalWriteEntry):
            label = f"{entry.site_id} ({entry.namelist}::{entry.mesa_name})"
            lines.extend(
                [
                    "",
                    f"[{idx}] {INTERNAL_WRITE_KIND}  {label}  "
                    f"[{entry.status.value}]",
                    f"    MESA source:  {entry.mesa_source}",
                    f"    Rust target:  {entry.rust_target or '(none)'}",
                    f"    Trigger:      {entry.trigger or '(none)'}",
                    f"    Evidence:     {entry.evidence or '(none)'}",
                    f"    Issues:       {issues_str}",
                ]
            )
        else:
            label = (
                f"{entry.namelist}::{entry.mesa_name}"
                if entry.namelist
                else entry.mesa_name
            )
            lines.extend(
                [
                    "",
                    f"[{idx}] {entry.kind.value}  {label}  "
                    f"[{entry.status.value}]",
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
        origin = report.origins.get(_item_origin_key(entry), "")
        if origin:
            lines.append(f"    Origin:       {origin}")
    return "\n".join(lines)
