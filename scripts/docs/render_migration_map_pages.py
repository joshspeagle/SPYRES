# SPDX-License-Identifier: GPL-3.0-or-later
"""Render dynamic MkDocs pages and JSON payloads for MESA to SPYRES maps.

Generates ``mesa-to-spyres/{index,controls,columns,hooks,fields,routines,
internal-writes}.md`` and ``mesa-to-spyres/{summary,controls,columns,hooks,
fields,routines,internal-writes}.json`` in memory at site build time via
``scripts/docs/mkdocs_hooks.py`` (``#1823``, ``#2072``). Nothing rendered here
is committed to git.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import pathlib
import sys
from collections.abc import Sequence

from spyres.migrate import check, schema, store

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

SITE_PREFIX = "mesa-to-spyres"
INDEX_URI = f"{SITE_PREFIX}/index.md"
SUMMARY_JSON_URI = f"{SITE_PREFIX}/summary.json"
INTERNAL_WRITES_KIND = "internal_write"
INTERNAL_WRITES_SLUG = "internal-writes"
INTERNAL_WRITES_NAV_TITLE = "Internal Writes"
INTERNAL_WRITES_PAGE_URI = f"{SITE_PREFIX}/{INTERNAL_WRITES_SLUG}.md"
INTERNAL_WRITES_JSON_URI = f"{SITE_PREFIX}/{INTERNAL_WRITES_SLUG}.json"
ISSUE_BASE_URL = f"{_common.REPO_URL}/issues"

GENERATED_COMMENT = _common.generated_comment(
    "scripts/docs/render_migration_map_pages.py", "#1823"
)

STATUS_ORDER: tuple[schema.MigrationStatus, ...] = (
    schema.MigrationStatus.PORTED,
    schema.MigrationStatus.PARTIAL,
    schema.MigrationStatus.INERT_UNLESS_ENABLED,
    schema.MigrationStatus.HEADLESS_PLOTTING,
    schema.MigrationStatus.UNUSED,
    schema.MigrationStatus.UNIMPLEMENTED,
    schema.MigrationStatus.DEFERRED,
    schema.MigrationStatus.NOT_APPLICABLE,
)

STATUS_DESCRIPTIONS: dict[schema.MigrationStatus, str] = {
    schema.MigrationStatus.PORTED: (
        "ported; measured only where evidence names a case, oracle or test"
    ),
    schema.MigrationStatus.PARTIAL: (
        "Implemented with missing upstream MESA runtime behavior, modes, "
        "subscripts, types, or wiring (never merely an unfrozen API)."
    ),
    schema.MigrationStatus.INERT_UNLESS_ENABLED: (
        "Implemented in SPYRES, inert unless a parent gate holds."
    ),
    schema.MigrationStatus.HEADLESS_PLOTTING: (
        "Interactive PGPLOT/GUI plotting item omitted in headless runs."
    ),
    schema.MigrationStatus.UNUSED: (
        "Declared upstream or in inventory without runtime effect."
    ),
    schema.MigrationStatus.UNIMPLEMENTED: "Not yet implemented in SPYRES.",
    schema.MigrationStatus.DEFERRED: (
        "Intentionally deferred (`v0.3.0+` unpin or out-of-scope tracking)."
    ),
    schema.MigrationStatus.NOT_APPLICABLE: (
        "Upstream-only artifact outside SPYRES runtime scope."
    ),
}

UNMEASURED_MARKER: str = "not measured (#2058)"
PENDING_EVIDENCE_ISSUE_URL: str = f"{ISSUE_BASE_URL}/2058"


@dataclasses.dataclass(frozen=True, slots=True)
class KindPageSpec:
    """Metadata describing one per-kind MESA-to-SPYRES docs page.

    Attributes:
        kind: Canonical :class:`schema.EntryKind`.
        slug: Output filename stem (e.g. ``controls``).
        nav_title: Navigation label shown under the ``MESA to SPYRES`` tab.
        page_title: H1 heading rendered on the page.
        description: Short domain description rendered below the heading.
    """

    kind: schema.EntryKind
    slug: str
    nav_title: str
    page_title: str
    description: str


KIND_SPECS: tuple[KindPageSpec, ...] = (
    KindPageSpec(
        kind=schema.EntryKind.CONTROL,
        slug="controls",
        nav_title="Controls",
        page_title="MESA to SPYRES: Controls",
        description=(
            "Namelist parameters across `&controls`, `&star_job`, `&eos`, "
            "`&kap`, `&colors`, `&binary_job`, `&binary_controls`, "
            "`&astero_search_controls`, `&pgstar`, and `&pgbinary`."
        ),
    ),
    KindPageSpec(
        kind=schema.EntryKind.COLUMN,
        slug="columns",
        nav_title="Columns",
        page_title="MESA to SPYRES: Columns",
        description=(
            "History and profile output columns from "
            "`history_columns.list`, `profile_columns.list`, and "
            "`binary_history_columns.list`."
        ),
    ),
    KindPageSpec(
        kind=schema.EntryKind.HOOK,
        slug="hooks",
        nav_title="Hooks",
        page_title="MESA to SPYRES: Hooks",
        description=(
            "User-overridable callbacks and `other_*` physics hooks from "
            "`run_star_extras` and `run_binary_extras`."
        ),
    ),
    KindPageSpec(
        kind=schema.EntryKind.FIELD,
        slug="fields",
        nav_title="State Fields",
        page_title="MESA to SPYRES: State Fields",
        description=(
            "Runtime derived-type fields on `Star_Info` and `Binary_Info`."
        ),
    ),
    KindPageSpec(
        kind=schema.EntryKind.ROUTINE,
        slug="routines",
        nav_title="Routines",
        page_title="MESA to SPYRES: Routines",
        description=(
            "Upstream MESA `26.4.1` Fortran procedures mapped to Safe Rust "
            "targets, with open deferred-register issues attached from the "
            "offline GitHub snapshot."
        ),
    ),
)

_SPEC_BY_KIND: dict[schema.EntryKind, KindPageSpec] = {
    spec.kind: spec for spec in KIND_SPECS
}


def kind_page_uri(kind: schema.EntryKind | str) -> str:
    """Return site-relative Markdown URI for ``kind``."""
    spec = _SPEC_BY_KIND[schema.EntryKind(kind)]
    return f"{SITE_PREFIX}/{spec.slug}.md"


def kind_json_uri(kind: schema.EntryKind | str) -> str:
    """Return site-relative JSON URI for ``kind``."""
    spec = _SPEC_BY_KIND[schema.EntryKind(kind)]
    return f"{SITE_PREFIX}/{spec.slug}.json"


def _sorted_entries(
    entries: Sequence[schema.MigrationEntry],
) -> list[schema.MigrationEntry]:
    return sorted(
        entries,
        key=lambda e: (e.namelist.lower(), e.mesa_name.lower()),
    )


def is_evidence_measured(
    entry: schema.MigrationEntry | schema.InternalWriteEntry,
    *,
    valid_cases: frozenset[str] | None = None,
) -> bool:
    """Return ``True`` when ``entry.evidence`` conforms to ``#1817`` IDs.

    Reuses :func:`spyres.migrate.schema.find_source_path_evidence` so the site
    renderer and ``spyres map check`` apply identical rules: ``evidence`` must
    be non-empty and every whitespace-delimited token must match a valid
    ``case:`` / manifested case id, ``oracle:`` id, ``test:`` Rust test id, or
    pytest node id under ``tests/``.

    Args:
        entry: Migration-map entry to classify.
        valid_cases: Optional set of ``<suite>/<case>`` IDs loaded from
            ``benchmarks/history_harness/case_manifest.toml``.

    Returns:
        ``True`` when ``entry.evidence`` is valid canonical measurement
        evidence, ``False`` otherwise.
    """
    if not entry.evidence.strip():
        return False
    return (
        schema.find_source_path_evidence(
            entry.evidence,
            valid_cases=valid_cases,
        )
        is None
    )


def _status_counts(
    entries: Sequence[schema.MigrationEntry | schema.InternalWriteEntry],
) -> dict[str, int]:
    counts = collections.Counter(e.status.value for e in entries)
    return {
        status.value: counts.get(status.value, 0) for status in STATUS_ORDER
    }


def _status_evidence_split(
    entries: Sequence[schema.MigrationEntry | schema.InternalWriteEntry],
    *,
    valid_cases: frozenset[str] | None = None,
) -> tuple[dict[str, int], dict[str, int]]:
    measured: collections.Counter[str] = collections.Counter()
    not_measured: collections.Counter[str] = collections.Counter()
    for entry in entries:
        if is_evidence_measured(entry, valid_cases=valid_cases):
            measured[entry.status.value] += 1
        else:
            not_measured[entry.status.value] += 1
    return (
        {s.value: measured.get(s.value, 0) for s in STATUS_ORDER},
        {s.value: not_measured.get(s.value, 0) for s in STATUS_ORDER},
    )


def render_kind_json(
    kind: schema.EntryKind,
    entries: Sequence[schema.MigrationEntry],
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render deterministic compact JSON for one entry kind.

    Args:
        kind: Canonical entry kind for the payload.
        entries: Entries belonging to ``kind``.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Compact UTF-8 JSON string ending with a newline.
    """
    ordered = _sorted_entries(entries)
    namelists = sorted({e.namelist for e in ordered if e.namelist})
    packages = sorted(
        {
            e.mesa_source.split("/", 1)[0]
            for e in ordered
            if "/" in e.mesa_source
        }
    )
    meas_by_status, unmeas_by_status = _status_evidence_split(
        ordered, valid_cases=valid_cases
    )
    meas_total = sum(meas_by_status.values())
    unmeas_total = sum(unmeas_by_status.values())
    payload = {
        "schema_version": schema.SCHEMA_VERSION,
        "kind": kind.value,
        "total": len(ordered),
        "measured_count": meas_total,
        "not_measured_count": unmeas_total,
        "status_counts": _status_counts(ordered),
        "measured_by_status": meas_by_status,
        "not_measured_by_status": unmeas_by_status,
        "namelists": namelists,
        "packages": packages,
        "rows": [
            {
                "kind": e.kind.value,
                "namelist": e.namelist,
                "mesa_name": e.mesa_name,
                "mesa_source": e.mesa_source,
                "rust_target": e.rust_target,
                "python_name": e.python_name,
                "status": e.status.value,
                "transform": e.transform,
                "evidence": e.evidence,
                "evidence_measured": (
                    measured_flag := is_evidence_measured(
                        e, valid_cases=valid_cases
                    )
                ),
                "evidence_marker": "" if measured_flag else UNMEASURED_MARKER,
                "issues": list(e.issues),
                "read_when": e.read_when,
                "notes": e.notes,
            }
            for e in ordered
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def _sorted_internal_writes(
    internal_writes: Sequence[schema.InternalWriteEntry],
) -> list[schema.InternalWriteEntry]:
    return sorted(
        internal_writes,
        key=lambda iw: (
            iw.namelist.lower(),
            iw.mesa_name.lower(),
            iw.site_id.lower(),
        ),
    )


def render_internal_writes_json(
    internal_writes: Sequence[schema.InternalWriteEntry],
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render deterministic compact JSON for ``internal_writes.toml``.

    Args:
        internal_writes: Runtime internal-write catalogue entries.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Compact UTF-8 JSON string ending with a newline.
    """
    ordered = _sorted_internal_writes(internal_writes)
    namelists = sorted({iw.namelist for iw in ordered if iw.namelist})
    packages = sorted(
        {
            iw.mesa_source.split("/", 1)[0]
            for iw in ordered
            if "/" in iw.mesa_source
        }
    )
    meas_by_status, unmeas_by_status = _status_evidence_split(
        ordered, valid_cases=valid_cases
    )
    meas_total = sum(meas_by_status.values())
    unmeas_total = sum(unmeas_by_status.values())
    payload = {
        "schema_version": schema.SCHEMA_VERSION,
        "kind": INTERNAL_WRITES_KIND,
        "total": len(ordered),
        "measured_count": meas_total,
        "not_measured_count": unmeas_total,
        "status_counts": _status_counts(ordered),
        "measured_by_status": meas_by_status,
        "not_measured_by_status": unmeas_by_status,
        "namelists": namelists,
        "packages": packages,
        "rows": [
            {
                "kind": INTERNAL_WRITES_KIND,
                "site_id": iw.site_id,
                "namelist": iw.namelist,
                "mesa_name": iw.mesa_name,
                "mesa_source": iw.mesa_source,
                "rust_target": iw.rust_target,
                "python_name": "",
                "status": iw.status.value,
                "transform": iw.site_id,
                "trigger": iw.trigger,
                "read_when": iw.trigger,
                "evidence": iw.evidence,
                "evidence_measured": (
                    measured_flag := is_evidence_measured(
                        iw, valid_cases=valid_cases
                    )
                ),
                "evidence_marker": "" if measured_flag else UNMEASURED_MARKER,
                "issues": list(iw.issues),
                "notes": iw.notes,
            }
            for iw in ordered
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def render_summary_json(
    migration_map: store.MigrationMap,
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render aggregate counts JSON across all migration-map categories.

    Args:
        migration_map: Loaded :class:`store.MigrationMap`.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Indented UTF-8 JSON summary string ending with a newline.
    """
    by_kind = {
        spec.kind.value: _status_counts(migration_map.by_kind(spec.kind))
        for spec in KIND_SPECS
    }
    meas_by_kind_status: dict[str, dict[str, int]] = {}
    unmeas_by_kind_status: dict[str, dict[str, int]] = {}
    meas_by_kind: dict[str, int] = {}
    unmeas_by_kind: dict[str, int] = {}
    for spec in KIND_SPECS:
        m_st, u_st = _status_evidence_split(
            migration_map.by_kind(spec.kind),
            valid_cases=valid_cases,
        )
        meas_by_kind_status[spec.kind.value] = m_st
        unmeas_by_kind_status[spec.kind.value] = u_st
        meas_by_kind[spec.kind.value] = sum(m_st.values())
        unmeas_by_kind[spec.kind.value] = sum(u_st.values())
    meas_all, unmeas_all = _status_evidence_split(
        migration_map.entries,
        valid_cases=valid_cases,
    )
    iw_meas, iw_unmeas = _status_evidence_split(
        migration_map.internal_writes,
        valid_cases=valid_cases,
    )
    payload = {
        "schema_version": migration_map.schema_version,
        "total_entries": len(migration_map.entries),
        "measured_count": sum(meas_all.values()),
        "not_measured_count": sum(unmeas_all.values()),
        "internal_write_count": len(migration_map.internal_writes),
        "internal_writes_measured_count": sum(iw_meas.values()),
        "internal_writes_not_measured_count": sum(iw_unmeas.values()),
        "internal_writes_status_counts": _status_counts(
            migration_map.internal_writes
        ),
        "internal_writes_measured_by_status": iw_meas,
        "internal_writes_not_measured_by_status": iw_unmeas,
        "routine_table_count": migration_map.routine_table_count,
        "routine_override_count": migration_map.routine_override_count,
        "deferred_issue_count": migration_map.deferred_issue_count,
        "kind_counts": migration_map.kind_counts(),
        "status_counts": migration_map.status_counts(),
        "measured_by_status": meas_all,
        "not_measured_by_status": unmeas_all,
        "measured_by_kind": meas_by_kind,
        "not_measured_by_kind": unmeas_by_kind,
        "by_kind": by_kind,
        "measured_by_kind_status": meas_by_kind_status,
        "not_measured_by_kind_status": unmeas_by_kind_status,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def _section_nav_links(active_slug: str) -> str:
    links = ["[Overview](index.md)"]
    for other in KIND_SPECS:
        if other.slug == active_slug:
            links.append(f"**{other.nav_title}**")
        else:
            links.append(f"[{other.nav_title}]({other.slug}.md)")
    if active_slug == INTERNAL_WRITES_SLUG:
        links.append(f"**{INTERNAL_WRITES_NAV_TITLE}**")
    else:
        links.append(
            f"[{INTERNAL_WRITES_NAV_TITLE}]({INTERNAL_WRITES_SLUG}.md)"
        )
    return " | ".join(links)


def _render_category_markdown(
    *,
    kind_value: str,
    slug: str,
    page_title: str,
    description: str,
    entries: Sequence[schema.MigrationEntry | schema.InternalWriteEntry],
    valid_cases: frozenset[str] | None = None,
) -> str:
    total = len(entries)
    counts = _status_counts(entries)
    meas_by_status, unmeas_by_status = _status_evidence_split(
        entries, valid_cases=valid_cases
    )
    meas_total = sum(meas_by_status.values())
    unmeas_total = sum(unmeas_by_status.values())
    json_filename = f"{slug}.json"
    nav_links = _section_nav_links(slug)

    lines: list[str] = [
        GENERATED_COMMENT,
        f"# {page_title}",
        "",
        description,
        "",
        f"Sections: {nav_links}",
        "",
        (
            f'!!! warning "Evidence disclosure ({UNMEASURED_MARKER})"\n'
            "    A row counts as **measured** only when its `evidence` field "
            "conforms to canonical `case:`, `oracle:`, or `test:` IDs (checked "
            "via `spyres.migrate.schema.find_source_path_evidence`). Rows "
            "without canonical measurement IDs are labeled "
            f"`{UNMEASURED_MARKER}` and tracked in "
            "`benchmarks/migration_map_unevidenced_ratchet.toml` under "
            f"[#2058]({PENDING_EVIDENCE_ISSUE_URL})."
        ),
        "",
        "## Interactive Search & Filter",
        "",
        (
            f'<div class="spyres-map-explorer" data-map-kind="{kind_value}" '
            f'data-map-json="{json_filename}" '
            f'data-issue-base="{ISSUE_BASE_URL}" markdown="1">'
        ),
        (
            '<p class="spyres-map-json-source" markdown="1">'
            f"Data payload: [{json_filename}]({json_filename}) "
            f"(<span data-map-total>{total:,}</span> entries; "
            f"{meas_total:,} measured, {unmeas_total:,} {UNMEASURED_MARKER}). "
            f"Terminal lookup: <code>spyres map lookup &lt;query&gt; "
            f"--kind {kind_value}</code></p>"
        ),
        '<div class="spyres-map-mount" data-map-mount>',
        (
            '<p class="spyres-map-loading">Loading interactive migration '
            "table. Enable JavaScript to search and filter entries, or "
            "download the JSON payload above.</p>"
        ),
        "</div>",
        "</div>",
        "",
        "## Status Breakdown",
        "",
        "| Status | Entries | Measured | Not Measured | Share | Meaning |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for status in STATUS_ORDER:
        cnt = counts[status.value]
        m_cnt = meas_by_status[status.value]
        u_cnt = unmeas_by_status[status.value]
        pct = (100.0 * cnt / total) if total else 0.0
        desc = STATUS_DESCRIPTIONS[status]
        lines.append(
            f"| `{status.value}` | {cnt:,} | {m_cnt:,} | {u_cnt:,} | "
            f"{pct:.1f}% | {desc} |"
        )
    lines.append(
        f"| **Total** | **{total:,}** | **{meas_total:,}** | "
        f"**{unmeas_total:,}** | **100.0%** | |"
    )
    lines.append("")
    return "\n".join(lines)


def render_kind_markdown(
    kind: schema.EntryKind,
    entries: Sequence[schema.MigrationEntry],
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render the searchable Markdown page for one migration-map kind.

    Args:
        kind: Canonical entry kind to render.
        entries: Entries belonging to ``kind``.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Deterministic Markdown document ending with a newline.
    """
    spec = _SPEC_BY_KIND[kind]
    return _render_category_markdown(
        kind_value=kind.value,
        slug=spec.slug,
        page_title=spec.page_title,
        description=spec.description,
        entries=entries,
        valid_cases=valid_cases,
    )


def render_internal_writes_markdown(
    internal_writes: Sequence[schema.InternalWriteEntry],
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render the searchable Markdown page for ``internal_writes.toml``.

    Args:
        internal_writes: Runtime internal-write catalogue entries.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Deterministic Markdown document ending with a newline.
    """
    return _render_category_markdown(
        kind_value=INTERNAL_WRITES_KIND,
        slug=INTERNAL_WRITES_SLUG,
        page_title="MESA to SPYRES: Internal Writes",
        description=(
            "Runtime control write sites catalogued in "
            "`benchmarks/migration_map/internal_writes.toml` where MESA "
            "`26.4.1` mutates namelist parameters after load (`#1814`, "
            "`#1815`, `#2072`). Each row records `site_id`, owning namelist, "
            "trigger condition, Rust target, evidence, and linked issues."
        ),
        entries=internal_writes,
        valid_cases=valid_cases,
    )


def render_index_markdown(
    migration_map: store.MigrationMap,
    *,
    valid_cases: frozenset[str] | None = None,
) -> str:
    """Render the landing page ``mesa-to-spyres/index.md``.

    Args:
        migration_map: Loaded :class:`store.MigrationMap`.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Deterministic Markdown document ending with a newline.
    """
    total = len(migration_map.entries)
    iw_count = len(migration_map.internal_writes)
    iw_meas_by_status, iw_unmeas_by_status = _status_evidence_split(
        migration_map.internal_writes, valid_cases=valid_cases
    )
    iw_meas = sum(iw_meas_by_status.values())
    iw_unmeas = sum(iw_unmeas_by_status.values())
    lines: list[str] = [
        GENERATED_COMMENT,
        "# MESA `26.4.1` to SPYRES Migration Map",
        "",
        "Searchable mapping from upstream MESA `26.4.1` controls, history "
        "and profile columns, user hooks, state fields, and Fortran routines "
        "to Safe Rust (`crates/`) and Python (`src/spyres/`) targets. "
        "Fragments live in `benchmarks/migration_map/`, routine entries are "
        "synthesized from `routine_table`, and open deferred-register issues "
        "are attached offline from `github_snapshot.json`.",
        "",
        (
            f'!!! warning "Evidence coverage tracked under '
            f'[#2058]({PENDING_EVIDENCE_ISSUE_URL})"\n'
            "    Status `ported` means Rust code is mapped to the item; it is "
            "**measured** only where `evidence` conforms to the canonical "
            "`#1817` `case:`, `oracle:`, or `test:` ID grammar (checked via "
            "`spyres.migrate.schema.find_source_path_evidence` against "
            "`benchmarks/history_harness/case_manifest.toml`). Rows whose "
            "status requires evidence but lack a mechanically derivable ID "
            "carry empty `evidence` and are labeled "
            f"`{UNMEASURED_MARKER}` under "
            "`benchmarks/migration_map_unevidenced_ratchet.toml`."
        ),
        "",
        "## Coverage by Category",
        "",
        "| Category | Entries | Measured | Not Measured | Ported | Partial | "
        "Inert Unless Enabled | Headless / Unused / N/A | "
        "Unimplemented / Deferred |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    tot_meas = 0
    tot_unmeas = 0
    tot_ported = 0
    tot_partial = 0
    tot_inert = 0
    tot_non_exec = 0
    tot_gap = 0

    for spec in KIND_SPECS:
        kind_entries = migration_map.by_kind(spec.kind)
        sc = _status_counts(kind_entries)
        m_st, u_st = _status_evidence_split(
            kind_entries, valid_cases=valid_cases
        )
        m_cnt = sum(m_st.values())
        u_cnt = sum(u_st.values())
        ported = sc[schema.MigrationStatus.PORTED.value]
        partial = sc[schema.MigrationStatus.PARTIAL.value]
        inert = sc[schema.MigrationStatus.INERT_UNLESS_ENABLED.value]
        non_exec = (
            sc[schema.MigrationStatus.HEADLESS_PLOTTING.value]
            + sc[schema.MigrationStatus.UNUSED.value]
            + sc[schema.MigrationStatus.NOT_APPLICABLE.value]
        )
        gap = (
            sc[schema.MigrationStatus.UNIMPLEMENTED.value]
            + sc[schema.MigrationStatus.DEFERRED.value]
        )
        tot_meas += m_cnt
        tot_unmeas += u_cnt
        tot_ported += ported
        tot_partial += partial
        tot_inert += inert
        tot_non_exec += non_exec
        tot_gap += gap
        lines.append(
            f"| [{spec.nav_title}]({spec.slug}.md) | "
            f"{len(kind_entries):,} | {m_cnt:,} | {u_cnt:,} | "
            f"{ported:,} | {partial:,} | {inert:,} | {non_exec:,} | {gap:,} |"
        )

    lines.extend(
        [
            (
                f"| **Total** | **{total:,}** | **{tot_meas:,}** | "
                f"**{tot_unmeas:,}** | **{tot_ported:,}** | "
                f"**{tot_partial:,}** | **{tot_inert:,}** | "
                f"**{tot_non_exec:,}** | **{tot_gap:,}** |"
            ),
            "",
            "- **Summary JSON**: [summary.json](summary.json)",
            (
                f"- **Routine table integration**: "
                f"`{migration_map.routine_table_count:,}` routines wired "
                f"(`{migration_map.routine_override_count:,}` explicit override"
                f"{'' if migration_map.routine_override_count == 1 else 's'} "
                f"in `routines.toml`; `{migration_map.deferred_issue_count:,}` "
                "open deferred-register issues attached)."
            ),
            (
                f"- **Runtime internal writes**: [`{iw_count:,}` catalogued "
                f"sites]({INTERNAL_WRITES_SLUG}.md) in "
                "`benchmarks/migration_map/internal_writes.toml` "
                f"({iw_meas:,} measured, {iw_unmeas:,} {UNMEASURED_MARKER}; "
                "indexed in `spyres map lookup --kind internal_write` and "
                f"[{INTERNAL_WRITES_SLUG}.json]({INTERNAL_WRITES_SLUG}.json), "
                "`#2072`)."
            ),
            "",
            "## Status Definitions",
            "",
            "| Status | Meaning |",
            "| :--- | :--- |",
            *(
                f"| `{status.value}` | {STATUS_DESCRIPTIONS[status]} |"
                for status in STATUS_ORDER
            ),
            "",
            "## CLI and Python Usage",
            "",
            "The canonical machine-readable TOML fragments live under "
            "`benchmarks/migration_map/` in the repository. Validate fragments "
            "and unevidenced `#2058` ratchet counts locally with "
            "`spyres map check`, or search entries with `spyres map lookup` "
            "(which exits `1` on zero matches or errors and prints an "
            "`Ambiguous query` header when multiple rows match):",
            "",
            "```bash",
            "spyres map check",
            "spyres map check --warning-counts",
            "spyres map lookup initial_mass",
            "spyres map lookup log_L --kind column --exact",
            "spyres map lookup Zbase --kind control --exact",
            "spyres map lookup do_evolve_step_part1 --kind routine --json",
            "spyres map lookup save_mode_filename --kind internal_write",
            "spyres map lookup StarControls::initial_mass --status ported",
            "```",
            "",
            "Query the validated map directly in Python via "
            "`spyres.migrate.MigrationMap.lookup`:",
            "",
            "```python",
            "from spyres import migrate",
            "",
            "migration_map = migrate.load_migration_map("
            "migrate.default_map_dir())",
            'matches = migration_map.lookup("initial_mass", kind="control")',
            "assert matches",
            "print(",
            '    f"{matches[0].namelist}::{matches[0].mesa_name} -> "',
            '    f"{matches[0].rust_target} ({matches[0].status.value})"',
            ")",
            "```",
            "",
            "For active setup and configuration rules, see "
            "[Settings & Conflict Contract](../design/settings-contract.md) "
            "and the [Guides](../guides/index.md), plus "
            "[I/O, Schemas & Plotting API]"
            "(../reference/api/io-plotting.md).",
            "",
        ]
    )
    return "\n".join(lines)


def render_migration_map_files(
    migration_map: store.MigrationMap,
    *,
    valid_cases: frozenset[str] | None = None,
) -> dict[str, str]:
    """Render all site files for an already-loaded :class:`store.MigrationMap`.

    Args:
        migration_map: Loaded migration map instance.
        valid_cases: Optional manifested case IDs from ``case_manifest.toml``.

    Returns:
        Mapping from site source path (relative to ``docs/``) to file content.
    """
    files: dict[str, str] = {
        INDEX_URI: render_index_markdown(
            migration_map, valid_cases=valid_cases
        ),
        SUMMARY_JSON_URI: render_summary_json(
            migration_map, valid_cases=valid_cases
        ),
    }
    for spec in KIND_SPECS:
        kind_entries = migration_map.by_kind(spec.kind)
        files[kind_page_uri(spec.kind)] = render_kind_markdown(
            spec.kind, kind_entries, valid_cases=valid_cases
        )
        files[kind_json_uri(spec.kind)] = render_kind_json(
            spec.kind, kind_entries, valid_cases=valid_cases
        )
    files[INTERNAL_WRITES_PAGE_URI] = render_internal_writes_markdown(
        migration_map.internal_writes, valid_cases=valid_cases
    )
    files[INTERNAL_WRITES_JSON_URI] = render_internal_writes_json(
        migration_map.internal_writes, valid_cases=valid_cases
    )
    return files


def render_migration_map_site_files(
    repo_root: pathlib.Path,
    *,
    map_dir: pathlib.Path | None = None,
    include_routines: bool = True,
    github_snapshot: pathlib.Path | None = None,
) -> dict[str, str]:
    """Load the migration map under ``repo_root`` and render MkDocs files.

    Args:
        repo_root: SPYRES repository root directory.
        map_dir: Optional override for ``benchmarks/migration_map``.
        include_routines: Whether to wire ``routine_table`` routine entries.
        github_snapshot: Optional explicit offline GitHub snapshot JSON path.

    Returns:
        Mapping from site source path (relative to ``docs/``) to rendered
        Markdown and JSON content.

    Raises:
        ValueError: If ``benchmarks/history_harness/case_manifest.toml`` fails
            to load.
    """
    valid_cases, manifest_errs = check.load_case_manifest_ids(repo_root)
    if manifest_errs:
        raise ValueError("; ".join(manifest_errs))
    effective_map_dir = (
        store.default_map_dir(repo_root) if map_dir is None else map_dir
    )
    loaded = store.load_migration_map(
        effective_map_dir,
        repo_root=repo_root,
        include_routines=include_routines,
        github_snapshot=github_snapshot,
    )
    return render_migration_map_files(loaded, valid_cases=valid_cases)
