# SPDX-License-Identifier: GPL-3.0-or-later
"""Render dynamic MkDocs pages and JSON payloads for MESA to SPYRES maps.

Generates ``mesa-to-spyres/{index,controls,columns,hooks,fields,routines}.md``
and ``mesa-to-spyres/{summary,controls,columns,hooks,fields,routines}.json``
in memory at site build time via ``scripts/docs/mkdocs_hooks.py`` (``#1823``).
Nothing rendered here is committed to git.
"""

from __future__ import annotations

import collections
import dataclasses
import json
import pathlib
import sys
from collections.abc import Sequence

from spyres.migrate import schema, store

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

SITE_PREFIX = "mesa-to-spyres"
INDEX_URI = f"{SITE_PREFIX}/index.md"
SUMMARY_JSON_URI = f"{SITE_PREFIX}/summary.json"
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
        "Rust engine behavior matches upstream MESA `26.4.1` (for every row "
        "kind, even when Python bindings or trait signatures are not yet "
        "frozen; Python exposure is tracked only by `python_name`)."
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


def _status_counts(
    entries: Sequence[schema.MigrationEntry],
) -> dict[str, int]:
    counts = collections.Counter(e.status.value for e in entries)
    return {
        status.value: counts.get(status.value, 0) for status in STATUS_ORDER
    }


def render_kind_json(
    kind: schema.EntryKind,
    entries: Sequence[schema.MigrationEntry],
) -> str:
    """Render deterministic compact JSON for one entry kind.

    Args:
        kind: Canonical entry kind for the payload.
        entries: Entries belonging to ``kind``.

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
    payload = {
        "schema_version": schema.SCHEMA_VERSION,
        "kind": kind.value,
        "total": len(ordered),
        "status_counts": _status_counts(ordered),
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
                "issues": list(e.issues),
                "read_when": e.read_when,
                "notes": e.notes,
            }
            for e in ordered
        ],
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"


def render_summary_json(migration_map: store.MigrationMap) -> str:
    """Render aggregate counts JSON across all migration-map categories.

    Args:
        migration_map: Loaded :class:`store.MigrationMap`.

    Returns:
        Indented UTF-8 JSON summary string ending with a newline.
    """
    by_kind = {
        spec.kind.value: _status_counts(migration_map.by_kind(spec.kind))
        for spec in KIND_SPECS
    }
    payload = {
        "schema_version": migration_map.schema_version,
        "total_entries": len(migration_map.entries),
        "internal_write_count": len(migration_map.internal_writes),
        "routine_table_count": migration_map.routine_table_count,
        "routine_override_count": migration_map.routine_override_count,
        "deferred_issue_count": migration_map.deferred_issue_count,
        "kind_counts": migration_map.kind_counts(),
        "status_counts": migration_map.status_counts(),
        "by_kind": by_kind,
    }
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def render_kind_markdown(
    kind: schema.EntryKind,
    entries: Sequence[schema.MigrationEntry],
) -> str:
    """Render the searchable Markdown page for one migration-map kind.

    Args:
        kind: Canonical entry kind to render.
        entries: Entries belonging to ``kind``.

    Returns:
        Deterministic Markdown document ending with a newline.
    """
    spec = _SPEC_BY_KIND[kind]
    total = len(entries)
    counts = _status_counts(entries)
    json_filename = f"{spec.slug}.json"
    nav_links = " | ".join(
        [
            "[Overview](index.md)",
            *(
                f"**{other.nav_title}**"
                if other.kind == kind
                else f"[{other.nav_title}]({other.slug}.md)"
                for other in KIND_SPECS
            ),
        ]
    )

    lines: list[str] = [
        GENERATED_COMMENT,
        f"# {spec.page_title}",
        "",
        spec.description,
        "",
        f"Sections: {nav_links}",
        "",
        "## Interactive Search & Filter",
        "",
        (
            f'<div class="spyres-map-explorer" data-map-kind="{kind.value}" '
            f'data-map-json="{json_filename}" '
            f'data-issue-base="{ISSUE_BASE_URL}" markdown="1">'
        ),
        (
            '<p class="spyres-map-json-source" markdown="1">'
            f"Data payload: [{json_filename}]({json_filename}) "
            f"(<span data-map-total>{total:,}</span> entries). "
            f"Terminal lookup: <code>spyres map lookup &lt;query&gt; "
            f"--kind {kind.value}</code></p>"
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
        "| Status | Entries | Share | Meaning |",
        "| :--- | ---: | ---: | :--- |",
    ]
    for status in STATUS_ORDER:
        cnt = counts[status.value]
        pct = (100.0 * cnt / total) if total else 0.0
        desc = STATUS_DESCRIPTIONS[status]
        lines.append(f"| `{status.value}` | {cnt:,} | {pct:.1f}% | {desc} |")
    lines.append(f"| **Total** | **{total:,}** | **100.0%** | |")
    lines.append("")
    return "\n".join(lines)


def render_index_markdown(migration_map: store.MigrationMap) -> str:
    """Render the landing page ``mesa-to-spyres/index.md``.

    Args:
        migration_map: Loaded :class:`store.MigrationMap`.

    Returns:
        Deterministic Markdown document ending with a newline.
    """
    total = len(migration_map.entries)
    iw_count = len(migration_map.internal_writes)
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
        "## Coverage by Category",
        "",
        "| Category | Entries | Ported | Partial | Inert Unless Enabled | "
        "Headless / Unused / N/A | Unimplemented / Deferred |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    tot_ported = 0
    tot_partial = 0
    tot_inert = 0
    tot_non_exec = 0
    tot_gap = 0

    for spec in KIND_SPECS:
        kind_entries = migration_map.by_kind(spec.kind)
        sc = _status_counts(kind_entries)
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
        tot_ported += ported
        tot_partial += partial
        tot_inert += inert
        tot_non_exec += non_exec
        tot_gap += gap
        lines.append(
            f"| [{spec.nav_title}]({spec.slug}.md) | "
            f"{len(kind_entries):,} | {ported:,} | {partial:,} | "
            f"{inert:,} | {non_exec:,} | {gap:,} |"
        )

    lines.extend(
        [
            (
                f"| **Total** | **{total:,}** | **{tot_ported:,}** | "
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
                f"- **Runtime internal writes**: `{iw_count:,}` catalogued "
                "sites across `benchmarks/migration_map/`."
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
            "## Lookup from CLI and Python",
            "",
            "Use `spyres map lookup <query>` to query controls, columns, "
            "hooks, fields, and routines from the terminal:",
            "",
            "```bash",
            "spyres map lookup initial_mass",
            "spyres map lookup Zbase --kind control --exact",
            "spyres map lookup do_evolve_step_part1 --kind routine --json",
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
            "See [I/O, Schemas & Plotting API]"
            "(../reference/api/io-plotting.md) and the "
            "[Settings & Conflict Contract](../design/settings-contract.md) "
            "for schema and provenance details.",
            "",
        ]
    )
    return "\n".join(lines)


def render_migration_map_files(
    migration_map: store.MigrationMap,
) -> dict[str, str]:
    """Render all site files for an already-loaded :class:`store.MigrationMap`.

    Args:
        migration_map: Loaded migration map instance.

    Returns:
        Mapping from site source path (relative to ``docs/``) to file content.
    """
    files: dict[str, str] = {
        INDEX_URI: render_index_markdown(migration_map),
        SUMMARY_JSON_URI: render_summary_json(migration_map),
    }
    for spec in KIND_SPECS:
        kind_entries = migration_map.by_kind(spec.kind)
        files[kind_page_uri(spec.kind)] = render_kind_markdown(
            spec.kind, kind_entries
        )
        files[kind_json_uri(spec.kind)] = render_kind_json(
            spec.kind, kind_entries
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
    """
    effective_map_dir = (
        store.default_map_dir(repo_root) if map_dir is None else map_dir
    )
    loaded = store.load_migration_map(
        effective_map_dir,
        repo_root=repo_root,
        include_routines=include_routines,
        github_snapshot=github_snapshot,
    )
    return render_migration_map_files(loaded)
