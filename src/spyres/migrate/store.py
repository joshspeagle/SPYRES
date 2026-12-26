# SPDX-License-Identifier: GPL-3.0-or-later
"""TOML fragment store, lookup index, and serializer for migration maps."""

from __future__ import annotations

import collections
import dataclasses
import json
import pathlib
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.migrate import lookup, routines, schema


class MigrationLoadError(ValueError):
    """Structural or schema violation while loading migration-map fragments."""


@dataclasses.dataclass(frozen=True, slots=True)
class MigrationMap:
    """Validated in-memory migration map assembled from TOML fragments.

    Attributes:
        schema_version: Schema version integer (currently ``1``).
        entries: Ordered tuple of validated :class:`schema.MigrationEntry` rows.
        internal_writes: Ordered tuple of validated
            :class:`schema.InternalWriteEntry` rows.
        files: Sorted tuple of fragment filenames relative to ``map_dir``.
        entry_origins: Mapping from ``entry.identity_key`` to fragment or
            ``routine_table`` origin.
        internal_write_origins: Mapping from ``iw.identity_key`` to fragment
            origin.
        routine_table_count: Number of routine entries loaded from
            ``routine_table``.
        routine_override_count: Number of ``routine_table`` entries overridden
            by explicit TOML fragment rows.
        deferred_issue_count: Count of distinct open deferred-register issues
            attached from the offline GitHub snapshot.
        github_snapshot: Resolved offline GitHub snapshot path, if loaded.
    """

    schema_version: int
    entries: tuple[schema.MigrationEntry, ...]
    internal_writes: tuple[schema.InternalWriteEntry, ...]
    files: tuple[str, ...]
    entry_origins: Mapping[tuple[str, ...], str]
    internal_write_origins: Mapping[str, str]
    entry_origin_list: tuple[str, ...] = ()
    internal_write_origin_list: tuple[str, ...] = ()
    departures: tuple[schema.DepartureEntry, ...] = ()
    departure_origins: Mapping[str, str] = dataclasses.field(
        default_factory=dict
    )
    departure_origin_list: tuple[str, ...] = ()
    routine_table_count: int = 0
    routine_override_count: int = 0
    deferred_issue_count: int = 0
    github_snapshot: str = ""
    _by_key: dict[tuple[str, ...], schema.MigrationEntry] = dataclasses.field(
        init=False, repr=False, compare=False
    )
    _iw_by_key: dict[str, schema.InternalWriteEntry] = dataclasses.field(
        init=False, repr=False, compare=False
    )
    _dep_by_key: dict[str, schema.DepartureEntry] = dataclasses.field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_by_key",
            {entry.identity_key: entry for entry in self.entries},
        )
        object.__setattr__(
            self,
            "_iw_by_key",
            {iw.identity_key: iw for iw in self.internal_writes},
        )
        object.__setattr__(
            self,
            "_dep_by_key",
            {dep.identity_key: dep for dep in self.departures},
        )

    def by_kind(
        self, kind: schema.EntryKind | str
    ) -> tuple[schema.MigrationEntry, ...]:
        """Return all entries matching ``kind`` in fragment order."""
        target = schema.EntryKind(kind)
        return tuple(e for e in self.entries if e.kind == target)

    def get_control(
        self, namelist: str, mesa_name: str
    ) -> schema.MigrationEntry | None:
        """Look up a ``control`` entry by ``(namelist, mesa_name)``."""
        key = (
            schema.EntryKind.CONTROL.value,
            namelist.strip().lower(),
            mesa_name.strip().lower(),
        )
        return self._by_key.get(key)

    def get(
        self,
        kind: schema.EntryKind | str,
        mesa_name: str,
        *,
        namelist: str = "",
    ) -> schema.MigrationEntry | None:
        """Look up any entry by ``(kind, [namelist], mesa_name)``."""
        target = schema.EntryKind(kind)
        if target == schema.EntryKind.CONTROL:
            return self.get_control(namelist, mesa_name)
        return self._by_key.get((target.value, mesa_name.strip().lower()))

    def get_routine(
        self, upstream_path: str, routine_name: str
    ) -> schema.MigrationEntry | None:
        """Look up a ``routine`` entry by ``(upstream_path, routine_name)``."""
        qualified = f"{upstream_path.strip()}::{routine_name.strip()}"
        return self._by_key.get(
            (schema.EntryKind.ROUTINE.value, qualified.lower())
        )

    def get_internal_write(
        self, site_id: str
    ) -> schema.InternalWriteEntry | None:
        """Look up a ``V2-S4`` internal-write entry by ``site_id``."""
        return self._iw_by_key.get(site_id.strip().lower())

    def get_departure(self, departure_id: str) -> schema.DepartureEntry | None:
        """Look up a ``v0.3.0`` departure entry by ``id``."""
        return self._dep_by_key.get(departure_id.strip().lower())

    def kind_counts(self) -> dict[str, int]:
        """Return counts per canonical :class:`schema.EntryKind`."""
        counts = collections.Counter(e.kind.value for e in self.entries)
        return {k.value: counts.get(k.value, 0) for k in schema.EntryKind}

    def status_counts(self) -> dict[str, int]:
        """Return counts per :class:`schema.MigrationStatus` across rows."""
        counts = collections.Counter(e.status.value for e in self.entries)
        return {s.value: counts.get(s.value, 0) for s in schema.MigrationStatus}

    def lookup(
        self,
        query: str,
        *,
        kind: schema.EntryKind | str | None = None,
        status: schema.MigrationStatus | str | None = None,
        exact: bool = False,
        limit: int | None = None,
    ) -> tuple[schema.MigrationEntry, ...]:
        """Search entries across MESA, Python, Rust, and routine/key names.

        Args:
            query: Identifier or substring to match (case-insensitive).
            kind: Optional :class:`schema.EntryKind` filter.
            status: Optional :class:`schema.MigrationStatus` filter.
            exact: When ``True``, restrict to exact key matches.
            limit: Optional maximum number of matches to return.

        Returns:
            Tuple of matching :class:`schema.MigrationEntry` rows ordered by
            match quality tier and canonical identity.
        """
        return lookup.lookup_entries(
            self.entries,
            query,
            kind=kind,
            status=status,
            exact=exact,
            limit=limit,
        )


def default_repo_root() -> pathlib.Path:
    """Resolve the SPYRES repository root from checkout or current dir."""
    checkout_root = pathlib.Path(__file__).resolve().parents[3]
    if (checkout_root / "crates").is_dir():
        return checkout_root
    return pathlib.Path.cwd().resolve()


def default_map_dir(repo_root: pathlib.Path | None = None) -> pathlib.Path:
    """Return the default ``benchmarks/migration_map`` path."""
    root = default_repo_root() if repo_root is None else repo_root
    return root / "benchmarks" / "migration_map"


def collect_fragment_files(
    map_dir: pathlib.Path,
) -> tuple[list[pathlib.Path], list[str]]:
    """Collect sorted ``*.toml`` fragments and reject unexpected files."""
    if not map_dir.exists():
        return ([], [f"migration map directory does not exist: {map_dir}"])
    if not map_dir.is_dir():
        return ([], [f"migration map path is not a directory: {map_dir}"])

    toml_files: list[pathlib.Path] = []
    errors: list[str] = []
    for child in sorted(map_dir.iterdir()):
        if child.is_dir():
            errors.append(
                f"{child.name}: unexpected subdirectory in migration map "
                "directory"
            )
            continue
        if child.name == "README.md":
            if not child.is_file():
                errors.append(f"{child.name}: README.md is not a regular file")
            continue
        if child.suffix != ".toml":
            errors.append(
                f"{child.name}: unexpected non-TOML entry in migration map "
                "directory"
            )
            continue
        if not child.is_file():
            errors.append(f"{child.name}: TOML fragment is not a regular file")
            continue
        toml_files.append(child)

    if not toml_files and not errors:
        errors.append(f"{map_dir}: no *.toml fragment files found")
    return (toml_files, errors)


def _validate_top_level(
    raw: dict[str, Any],
    *,
    relname: str,
    stem_kind: schema.EntryKind | str | None,
) -> list[str]:
    errors: list[str] = []
    extra = sorted(set(raw) - schema.ALLOWED_TOP_LEVEL_KEYS)
    if extra:
        errors.append(f"{relname}: unknown top-level key(s): {extra}")

    ver = raw.get("schema_version")
    if "schema_version" not in raw:
        errors.append(f"{relname}: missing required 'schema_version'")
    elif type(ver) is not int or ver != schema.SCHEMA_VERSION:
        errors.append(
            f"{relname}: 'schema_version' must equal {schema.SCHEMA_VERSION}, "
            f"got {ver!r}"
        )

    if (
        "rows" not in raw
        and "internal_writes" not in raw
        and "departures" not in raw
    ):
        errors.append(
            f"{relname}: fragment must define 'rows', 'internal_writes', or "
            "'departures'"
        )

    if "rows" in raw:
        rows_raw = raw["rows"]
        if not isinstance(rows_raw, list):
            errors.append(f"{relname}: 'rows' must be an array of tables")
        elif stem_kind in ("internal_writes", "departures") and rows_raw:
            errors.append(
                f"{relname}: {stem_kind!r} fragment cannot contain 'rows'"
            )

    if "internal_writes" in raw:
        iw_raw = raw["internal_writes"]
        if not isinstance(iw_raw, list):
            errors.append(
                f"{relname}: 'internal_writes' must be an array of tables"
            )
        elif (
            isinstance(stem_kind, schema.EntryKind) or stem_kind == "departures"
        ) and iw_raw:
            label = (
                stem_kind.value
                if isinstance(stem_kind, schema.EntryKind)
                else stem_kind
            )
            errors.append(
                f"{relname}: standard fragment for {label!r} "
                "cannot contain 'internal_writes'"
            )

    if "departures" in raw:
        dep_raw = raw["departures"]
        if not isinstance(dep_raw, list):
            errors.append(f"{relname}: 'departures' must be an array of tables")
        elif (
            isinstance(stem_kind, schema.EntryKind)
            or stem_kind == "internal_writes"
        ) and dep_raw:
            label = (
                stem_kind.value
                if isinstance(stem_kind, schema.EntryKind)
                else stem_kind
            )
            errors.append(
                f"{relname}: standard fragment for {label!r} "
                "cannot contain 'departures'"
            )
    return errors


def _load_single_fragment(
    frag_path: pathlib.Path,
    *,
    entries: list[schema.MigrationEntry],
    internal_writes: list[schema.InternalWriteEntry],
    departures: list[schema.DepartureEntry],
    seen_rows: dict[tuple[str, ...], str],
    seen_iws: dict[str, str],
    seen_departures: dict[str, str],
    entry_origin_list: list[str],
    iw_origin_list: list[str],
    departure_origin_list: list[str],
    require_plot_support: bool = True,
    errors: list[str],
) -> None:
    relname = frag_path.name
    try:
        text = frag_path.read_text(encoding="utf-8")
        raw = tomllib.loads(text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        errors.append(f"{relname}: failed to read/parse TOML: {exc}")
        return

    stem_kind = schema.expected_stem_kind(frag_path.stem)
    errors.extend(
        _validate_top_level(raw, relname=relname, stem_kind=stem_kind)
    )

    row_kind = stem_kind if isinstance(stem_kind, schema.EntryKind) else None
    rows_raw = raw.get("rows")
    if isinstance(rows_raw, list):
        for idx, item in enumerate(rows_raw):
            origin = f"{relname}#rows[{idx}]"
            if not isinstance(item, Mapping):
                errors.append(f"{origin}: entry must be a TOML table")
                continue
            ident = schema.extract_row_identity_key(item)
            if ident is not None:
                if ident in seen_rows:
                    errors.append(
                        f"{origin}: duplicate identity key {ident!r} "
                        f"(already declared at {seen_rows[ident]})"
                    )
                else:
                    seen_rows[ident] = origin
            entry, row_errs = schema.parse_row_mapping(
                item,
                origin=origin,
                expected_kind=row_kind,
                require_plot_support=require_plot_support,
            )
            errors.extend(row_errs)
            if entry is not None:
                entries.append(entry)
                entry_origin_list.append(origin)

    iw_raw = raw.get("internal_writes")
    if isinstance(iw_raw, list):
        for idx, item in enumerate(iw_raw):
            origin = f"{relname}#internal_writes[{idx}]"
            if not isinstance(item, Mapping):
                errors.append(f"{origin}: entry must be a TOML table")
                continue
            site_val = item.get("site_id")
            if isinstance(site_val, str) and site_val.strip():
                site_key = site_val.strip().lower()
                if site_key in seen_iws:
                    errors.append(
                        f"{origin}: duplicate internal_write site_id "
                        f"{site_val!r} (already declared at "
                        f"{seen_iws[site_key]})"
                    )
                else:
                    seen_iws[site_key] = origin
            iw_entry, iw_errs = schema.parse_internal_write_mapping(
                item, origin=origin
            )
            errors.extend(iw_errs)
            if iw_entry is not None:
                internal_writes.append(iw_entry)
                iw_origin_list.append(origin)

    dep_raw = raw.get("departures")
    if isinstance(dep_raw, list):
        for idx, item in enumerate(dep_raw):
            origin = f"{relname}#departures[{idx}]"
            if not isinstance(item, Mapping):
                errors.append(f"{origin}: entry must be a TOML table")
                continue
            dep_val = item.get("id")
            if isinstance(dep_val, str) and dep_val.strip():
                dep_key = dep_val.strip().lower()
                if dep_key in seen_departures:
                    errors.append(
                        f"{origin}: duplicate departure id {dep_val!r} "
                        f"(already declared at {seen_departures[dep_key]})"
                    )
                else:
                    seen_departures[dep_key] = origin
            dep_entry, dep_errs = schema.parse_departure_mapping(
                item, origin=origin
            )
            errors.extend(dep_errs)
            if dep_entry is not None:
                departures.append(dep_entry)
                departure_origin_list.append(origin)


def _infer_repo_root(map_dir: pathlib.Path) -> pathlib.Path | None:
    resolved = map_dir.resolve()
    if (
        resolved.name == "migration_map"
        and resolved.parent.name == "benchmarks"
    ):
        return resolved.parent.parent
    return None


def collect_map_state(
    map_dir: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
    require_plot_support: bool = True,
) -> tuple[MigrationMap, list[str]]:
    """Parse fragments in ``map_dir`` and wire ``routine_table`` entries.

    Args:
        map_dir: Directory containing ``schema_version = 1`` TOML fragments.
        repo_root: Optional repository root holding ``benchmarks/dashboard/``.
            When omitted, inferred from ``<repo>/benchmarks/migration_map``.
        include_routines: When ``True`` (default), synthesize MESA ``26.4.1``
            routine rows from ``routine_table`` while preserving explicit
            fragment overrides.
        github_snapshot: Optional path to an offline GitHub snapshot JSON file
            (defaults to ``benchmarks/dashboard/github_snapshot.json``).

    Returns:
        Tuple ``(migration_map, errors)``. Valid rows are retained in
        ``migration_map`` even when other rows fail validation so downstream
        checkers can report all errors in a single pass.
    """
    frag_files, errors = collect_fragment_files(map_dir)
    entries: list[schema.MigrationEntry] = []
    internal_writes: list[schema.InternalWriteEntry] = []
    departures: list[schema.DepartureEntry] = []
    seen_rows: dict[tuple[str, ...], str] = {}
    seen_iws: dict[str, str] = {}
    seen_departures: dict[str, str] = {}
    entry_origin_list: list[str] = []
    iw_origin_list: list[str] = []
    departure_origin_list: list[str] = []

    for frag_path in frag_files:
        _load_single_fragment(
            frag_path,
            entries=entries,
            internal_writes=internal_writes,
            departures=departures,
            seen_rows=seen_rows,
            seen_iws=seen_iws,
            seen_departures=seen_departures,
            entry_origin_list=entry_origin_list,
            iw_origin_list=iw_origin_list,
            departure_origin_list=departure_origin_list,
            require_plot_support=require_plot_support,
            errors=errors,
        )

    routine_table_count = 0
    routine_override_count = 0
    deferred_issue_count = 0
    snapshot_used = ""

    if github_snapshot is not None and not github_snapshot.is_file():
        errors.append(
            f"offline GitHub snapshot does not exist: {github_snapshot}"
        )
        snapshot_used = str(github_snapshot)
    elif include_routines:
        effective_root = (
            repo_root if repo_root is not None else _infer_repo_root(map_dir)
        )
        if effective_root is not None:
            routine_res = routines.load_routine_entries(
                effective_root,
                github_snapshot=github_snapshot,
                override_keys=frozenset(seen_rows),
            )
            errors.extend(routine_res.errors)
            snapshot_used = routine_res.snapshot_path
            routine_table_count = len(routine_res.entries)
            kept_deferred_tags: set[str] = set()
            for r_entry in routine_res.entries:
                ident = r_entry.identity_key
                if ident in seen_rows:
                    routine_override_count += 1
                    continue
                seen_rows[ident] = routine_res.origins[ident]
                entries.append(r_entry)
                entry_origin_list.append(routine_res.origins[ident])
                kept_deferred_tags.update(
                    routine_res.deferred_tags_by_key.get(ident, ())
                )
            deferred_issue_count = len(kept_deferred_tags)
        else:
            errors.append(
                "cannot infer repository root for routine_table wiring from "
                f"{map_dir}; pass repo_root or include_routines=False"
            )
            if github_snapshot is not None:
                snapshot_used = str(github_snapshot)
                try:
                    routines.load_open_deferred_issues(github_snapshot)
                except ValueError as exc:
                    errors.append(str(exc))

    partial = MigrationMap(
        schema_version=schema.SCHEMA_VERSION,
        entries=tuple(entries),
        internal_writes=tuple(internal_writes),
        files=tuple(p.name for p in frag_files),
        entry_origins=seen_rows,
        internal_write_origins=seen_iws,
        entry_origin_list=tuple(entry_origin_list),
        internal_write_origin_list=tuple(iw_origin_list),
        departures=tuple(departures),
        departure_origins=seen_departures,
        departure_origin_list=tuple(departure_origin_list),
        routine_table_count=routine_table_count,
        routine_override_count=routine_override_count,
        deferred_issue_count=deferred_issue_count,
        github_snapshot=snapshot_used,
    )
    return (partial, errors)


def load_migration_map_with_errors(
    map_dir: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
    require_plot_support: bool = True,
) -> tuple[MigrationMap | None, list[str]]:
    """Load fragments and ``routine_table`` rows, collecting structural errors.

    Args:
        map_dir: Directory containing ``schema_version = 1`` TOML fragments.
        repo_root: Optional repository root for ``routine_table`` lookup.
        include_routines: Whether to synthesize ``routine_table`` entries.
        github_snapshot: Optional explicit offline GitHub snapshot path.

    Returns:
        Tuple ``(migration_map, errors)``. ``migration_map`` is ``None`` if any
        structural, schema, or duplicate-key errors were encountered.
    """
    loaded, errors = collect_map_state(
        map_dir,
        repo_root=repo_root,
        include_routines=include_routines,
        github_snapshot=github_snapshot,
        require_plot_support=require_plot_support,
    )
    if errors:
        return (None, errors)
    return (loaded, [])


def load_migration_map(
    map_dir: pathlib.Path,
    *,
    repo_root: pathlib.Path | None = None,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
    require_plot_support: bool = True,
) -> MigrationMap:
    """Load and structurally validate a migration map from ``map_dir``.

    Args:
        map_dir: Directory containing migration-map TOML fragments.
        repo_root: Optional repository root for ``routine_table`` lookup.
        include_routines: Whether to synthesize ``routine_table`` entries.
        github_snapshot: Optional explicit offline GitHub snapshot path.

    Returns:
        Validated :class:`MigrationMap`.

    Raises:
        MigrationLoadError: If any fragment fails structural or schema checks.
    """
    loaded, errors = load_migration_map_with_errors(
        map_dir,
        repo_root=repo_root,
        include_routines=include_routines,
        github_snapshot=github_snapshot,
        require_plot_support=require_plot_support,
    )
    if loaded is None or errors:
        raise MigrationLoadError("\n".join(errors))
    return loaded


def _toml_str(val: str) -> str:
    return json.dumps(val, ensure_ascii=False)


def _toml_str_list(vals: Sequence[str]) -> str:
    inner = ", ".join(_toml_str(v) for v in vals)
    return f"[{inner}]"


def _append_row_lines(lines: list[str], entry: schema.MigrationEntry) -> None:
    lines.append("[[rows]]")
    lines.append(f"kind = {_toml_str(entry.kind.value)}")
    if entry.kind == schema.EntryKind.CONTROL or entry.namelist:
        lines.append(f"namelist = {_toml_str(entry.namelist)}")
    lines.extend(
        [
            f"mesa_name = {_toml_str(entry.mesa_name)}",
            f"mesa_source = {_toml_str(entry.mesa_source)}",
        ]
    )
    if entry.fortran_type:
        lines.append(f"fortran_type = {_toml_str(entry.fortran_type)}")
    lines.extend(
        [
            f"rust_target = {_toml_str(entry.rust_target)}",
            f"python_name = {_toml_str(entry.python_name)}",
            f"status = {_toml_str(entry.status.value)}",
            f"transform = {_toml_str(entry.transform)}",
        ]
    )
    if entry.read_when:
        lines.append(f"read_when = {_toml_str(entry.read_when)}")
    if entry.plot_support:
        lines.append(f"plot_support = {_toml_str(entry.plot_support)}")
    if entry.plot_option:
        lines.append(f"plot_option = {_toml_str(entry.plot_option)}")
    lines.append(f"evidence = {_toml_str(entry.evidence)}")
    lines.append(f"issues = {_toml_str_list(entry.issues)}")
    if entry.notes:
        lines.append(f"notes = {_toml_str(entry.notes)}")
    lines.append("")


def _append_internal_write_lines(
    lines: list[str], iw: schema.InternalWriteEntry
) -> None:
    lines.extend(
        [
            "[[internal_writes]]",
            f"site_id = {_toml_str(iw.site_id)}",
            f"namelist = {_toml_str(iw.namelist)}",
            f"mesa_name = {_toml_str(iw.mesa_name)}",
            f"mesa_source = {_toml_str(iw.mesa_source)}",
            f"rust_target = {_toml_str(iw.rust_target)}",
            f"status = {_toml_str(iw.status.value)}",
            f"trigger = {_toml_str(iw.trigger)}",
            f"evidence = {_toml_str(iw.evidence)}",
            f"issues = {_toml_str_list(iw.issues)}",
        ]
    )
    if iw.notes:
        lines.append(f"notes = {_toml_str(iw.notes)}")
    lines.append("")


def dump_fragment_toml(
    entries: Sequence[schema.MigrationEntry],
    *,
    internal_writes: Sequence[schema.InternalWriteEntry] = (),
    header_lines: Sequence[str] = (),
) -> str:
    """Serialize migration-map entries deterministically to TOML text.

    Args:
        entries: Sequence of :class:`schema.MigrationEntry` rows to emit.
        internal_writes: Optional sequence of
            :class:`schema.InternalWriteEntry` rows to emit.
        header_lines: Optional leading comment lines (without trailing newline).

    Returns:
        Canonical UTF-8 TOML fragment string.
    """
    lines: list[str] = list(header_lines)
    if lines and lines[-1]:
        lines.append("")
    lines.append(f"schema_version = {schema.SCHEMA_VERSION}")
    lines.append("")

    if not entries and not internal_writes:
        lines.append("rows = []")
        lines.append("")
        return "\n".join(lines)

    for entry in sorted(entries, key=lambda e: e.identity_key):
        _append_row_lines(lines, entry)

    for iw in sorted(internal_writes, key=lambda w: w.identity_key):
        _append_internal_write_lines(lines, iw)

    return "\n".join(lines)
