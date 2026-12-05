# SPDX-License-Identifier: GPL-3.0-or-later
"""Phase B per-module verification scorecard collector and Markdown renderer.

Builds deterministic per-module routine, line-weighted, oracle-provenance, and
known-gaps summaries from ``notes/audit/routine_table.json``,
``notes/audit/oracle_provenance.json``,
``benchmarks/history_harness/known_gaps.toml``, and
``benchmarks/history_harness/baseline_run_26_4_1.json`` (``#1104``).
"""

from __future__ import annotations

import collections
import dataclasses
import json
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.testing.dashboard import _render
from spyres.testing.harness import case_manifest, gap_markers
from spyres.testing.inventory import port_manifest

ROUTINE_TABLE_JSON_REL = pathlib.Path("notes") / "audit" / "routine_table.json"
ORACLE_PROVENANCE_JSON_REL = (
    pathlib.Path("notes") / "audit" / "oracle_provenance.json"
)
KNOWN_GAPS_TOML_REL = (
    pathlib.Path("benchmarks") / "history_harness" / "known_gaps.toml"
)
BASELINE_JSON_REL = (
    pathlib.Path("benchmarks") / "history_harness" / "baseline_run_26_4_1.json"
)
SCORECARD_DOC_REL = pathlib.Path("docs") / "benchmarks" / "module-scorecard.md"
RENDER_SCRIPT_REL = "scripts/docs/render_module_scorecard.py"
DEFERRED_SCOPE_ISSUE = "#172"


@dataclasses.dataclass(frozen=True)
class ModuleScorecardRow:
    """Routine, line, deferred-scope, N/A, and oracle counts for one row."""

    module: str
    files: int
    routines: int
    routines_full: int
    routines_partial: int
    routines_deferred_scope: int
    routines_na: int
    routines_unmapped: int
    routines_oracle_exact: int
    routines_oracle_print: int
    upstream_lines: int
    lines_full: int
    lines_partial: int
    lines_deferred_scope: int
    lines_na: int
    lines_unmapped: int
    lines_outside_routines: int
    lines_oracle_exact: int
    lines_oracle_print: int
    deferred_scope_issue: str | None = None

    @property
    def applicable_routines(self) -> int:
        """Routines excluding out-of-scope N/A and deferred-scope entries."""
        return max(
            0,
            self.routines - self.routines_na - self.routines_deferred_scope,
        )

    @property
    def applicable_lines(self) -> int:
        """Upstream lines excluding N/A and deferred-scope entries."""
        return max(
            0,
            self.upstream_lines - self.lines_na - self.lines_deferred_scope,
        )

    @property
    def pct_routines_full_excl_na_deferred(self) -> float:
        """Percentage of applicable routines mapped in full."""
        return _pct(self.routines_full, self.applicable_routines)

    @property
    def pct_lines_full(self) -> float:
        """Percentage of all upstream lines covered by full routines."""
        return _pct(self.lines_full, self.upstream_lines)

    @property
    def pct_lines_full_excl_na_deferred(self) -> float:
        """Percentage of applicable upstream lines covered by full routines."""
        return _pct(self.lines_full, self.applicable_lines)


@dataclasses.dataclass(frozen=True)
class ScorecardSnapshot:
    """Complete deterministic snapshot for the Phase B module scorecard."""

    mesa_version: str
    upstream_commit: str
    files_in_table: int
    files_not_in_inventory: int
    na_declared: int
    deferred_scope_declared: int
    modules: tuple[ModuleScorecardRow, ...]
    core_engine: ModuleScorecardRow
    all_modules: ModuleScorecardRow
    oracle_claims: int
    oracle_claims_verified: int
    oracle_routines_claimed: int
    oracle_routines_exact: int
    oracle_routines_print: int
    oracle_routines_not_counted: int
    oracle_not_counted_only_scope_or_precision: tuple[str, ...]
    baseline_passing: int
    baseline_total: int
    baseline_bit_identical: int
    baseline_case_gaps: int
    known_case_gaps: int
    known_test_gaps: int
    test_gaps_by_role: tuple[tuple[str, int], ...]


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 1) if den else 0.0


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or value is None:
        return 0
    return int(value)


def _normalize_issue(raw: Any) -> str | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    return text if text.startswith("#") else f"#{text}"


def _parse_deferred_scope(
    raw: Mapping[str, Any],
) -> tuple[int, int, str | None]:
    """Read optional ``deferred_scope`` routine/line counts and issue tag.

    Supports both flat ``routines_deferred_scope`` / ``lines_deferred_scope``
    keys matching ``routine_table.py`` and nested or scalar ``deferred_scope``
    representations before or after ``B0-fast-scope`` updates.
    """
    issue = _normalize_issue(raw.get("deferred_scope_issue"))
    nested = raw.get("deferred_scope")
    if isinstance(nested, Mapping):
        routines = _as_int(nested.get("routines"))
        lines = _as_int(nested.get("lines", nested.get("upstream_lines")))
        issue = issue or _normalize_issue(nested.get("issue"))
    else:
        routines = _as_int(raw.get("routines_deferred_scope"))
        lines = _as_int(raw.get("lines_deferred_scope"))
        if routines == 0 and isinstance(nested, (int, float)):
            routines = _as_int(nested)
            if lines == 0:
                lines = _as_int(raw.get("deferred_scope_lines"))
        if routines == 0 and "routines_deferred" in raw:
            routines = _as_int(raw.get("routines_deferred"))
        if lines == 0 and "lines_deferred" in raw:
            lines = _as_int(raw.get("lines_deferred"))

    if (routines > 0 or lines > 0) and issue is None:
        issue = DEFERRED_SCOPE_ISSUE
    return routines, lines, issue


def _row_from_mapping(
    module: str, raw: Mapping[str, Any]
) -> ModuleScorecardRow:
    def_routines, def_lines, def_issue = _parse_deferred_scope(raw)
    return ModuleScorecardRow(
        module=module,
        files=_as_int(raw.get("files")),
        routines=_as_int(raw.get("routines")),
        routines_full=_as_int(raw.get("routines_full")),
        routines_partial=_as_int(raw.get("routines_partial")),
        routines_deferred_scope=def_routines,
        routines_na=_as_int(raw.get("routines_na")),
        routines_unmapped=_as_int(raw.get("routines_unmapped")),
        routines_oracle_exact=_as_int(raw.get("routines_oracle_exact")),
        routines_oracle_print=_as_int(raw.get("routines_oracle_print")),
        upstream_lines=_as_int(raw.get("upstream_lines")),
        lines_full=_as_int(raw.get("lines_full")),
        lines_partial=_as_int(raw.get("lines_partial")),
        lines_deferred_scope=def_lines,
        lines_na=_as_int(raw.get("lines_na")),
        lines_unmapped=_as_int(raw.get("lines_unmapped")),
        lines_outside_routines=_as_int(raw.get("lines_outside_routines")),
        lines_oracle_exact=_as_int(raw.get("lines_oracle_exact")),
        lines_oracle_print=_as_int(raw.get("lines_oracle_print")),
        deferred_scope_issue=def_issue,
    )


def _sum_scorecard_rows(
    label: str, rows: Sequence[ModuleScorecardRow]
) -> ModuleScorecardRow:
    issues = [
        r.deferred_scope_issue
        for r in rows
        if r.deferred_scope_issue
        and (r.routines_deferred_scope > 0 or r.lines_deferred_scope > 0)
    ]
    def_routines = sum(r.routines_deferred_scope for r in rows)
    def_lines = sum(r.lines_deferred_scope for r in rows)
    resolved_issue = (
        issues[0]
        if issues
        else (DEFERRED_SCOPE_ISSUE if (def_routines or def_lines) else None)
    )
    return ModuleScorecardRow(
        module=label,
        files=sum(r.files for r in rows),
        routines=sum(r.routines for r in rows),
        routines_full=sum(r.routines_full for r in rows),
        routines_partial=sum(r.routines_partial for r in rows),
        routines_deferred_scope=def_routines,
        routines_na=sum(r.routines_na for r in rows),
        routines_unmapped=sum(r.routines_unmapped for r in rows),
        routines_oracle_exact=sum(r.routines_oracle_exact for r in rows),
        routines_oracle_print=sum(r.routines_oracle_print for r in rows),
        upstream_lines=sum(r.upstream_lines for r in rows),
        lines_full=sum(r.lines_full for r in rows),
        lines_partial=sum(r.lines_partial for r in rows),
        lines_deferred_scope=def_lines,
        lines_na=sum(r.lines_na for r in rows),
        lines_unmapped=sum(r.lines_unmapped for r in rows),
        lines_outside_routines=sum(r.lines_outside_routines for r in rows),
        lines_oracle_exact=sum(r.lines_oracle_exact for r in rows),
        lines_oracle_print=sum(r.lines_oracle_print for r in rows),
        deferred_scope_issue=resolved_issue,
    )


def _load_json_if_present(path: pathlib.Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return loaded


def collect_scorecard_snapshot(
    repo_root: pathlib.Path,
) -> ScorecardSnapshot:
    """Load Phase B scorecard inputs from ``repo_root`` without hardcoding.

    Args:
        repo_root: Repository checkout root.

    Returns:
        Populated ``ScorecardSnapshot``.

    Raises:
        FileNotFoundError: If ``notes/audit/routine_table.json`` is missing.
        ValueError: If input files have invalid schemas.
    """
    rt_path = repo_root / ROUTINE_TABLE_JSON_REL
    if not rt_path.is_file():
        raise FileNotFoundError(f"Routine table JSON not found: {rt_path}")
    table = _load_json_if_present(rt_path)
    header = table.get("header", {})
    raw_modules = table.get("modules", {})
    if not isinstance(raw_modules, Mapping):
        raise ValueError(f"'modules' must be a mapping in {rt_path}")

    ordered_names = [
        m for m in port_manifest.MODULE_ORDER if m in raw_modules
    ] + sorted(m for m in raw_modules if m not in port_manifest.MODULE_ORDER)
    module_rows = tuple(
        _row_from_mapping(name, raw_modules[name]) for name in ordered_names
    )

    eng_raw = table.get("engine")
    if isinstance(eng_raw, Mapping):
        core_row = _row_from_mapping("Core Engine Subtotal", eng_raw)
    else:
        core_row = _sum_scorecard_rows(
            "Core Engine Subtotal",
            [
                r
                for r in module_rows
                if r.module in port_manifest.CORE_ENGINE_MODULES
            ],
        )

    all_label = f"All {len(module_rows)} Modules Total"
    all_row = _sum_scorecard_rows(all_label, module_rows)

    header_def = _as_int(
        header.get(
            "deferred_scope_declared",
            header.get("deferred_scope", all_row.routines_deferred_scope),
        )
    )

    op = _load_json_if_present(repo_root / ORACLE_PROVENANCE_JSON_REL)
    exact_list = list(op.get("routines_exact", []))
    print_list = list(op.get("routines_print", []))
    not_counted_map = op.get("routines_not_counted", {})
    scope_only = tuple(
        str(x) for x in op.get("not_counted_only_on_scope_or_precision", [])
    )

    bl = _load_json_if_present(repo_root / BASELINE_JSON_REL)
    bl_summary = bl.get("summary", {}) if isinstance(bl, dict) else {}

    gaps_path = repo_root / KNOWN_GAPS_TOML_REL
    if gaps_path.is_file():
        case_gaps = case_manifest.load_known_gaps(gaps_path)
        test_gaps, _dups = gap_markers.load_declared_test_gaps(gaps_path)
        role_counts = collections.Counter(g.role for g in test_gaps)
        known_case_count = len(case_gaps)
        known_test_count = len(test_gaps)
        by_role = tuple(sorted(role_counts.items()))
    else:
        known_case_count = 0
        known_test_count = 0
        by_role = ()

    return ScorecardSnapshot(
        mesa_version=str(header.get("mesa_version", "r26.4.1")),
        upstream_commit=str(header.get("upstream_commit", "")),
        files_in_table=_as_int(header.get("files_in_table")),
        files_not_in_inventory=_as_int(header.get("files_not_in_inventory")),
        na_declared=_as_int(header.get("na_declared")),
        deferred_scope_declared=header_def,
        modules=module_rows,
        core_engine=core_row,
        all_modules=all_row,
        oracle_claims=_as_int(op.get("claims")),
        oracle_claims_verified=_as_int(op.get("claims_verified")),
        oracle_routines_claimed=_as_int(op.get("routines_claimed")),
        oracle_routines_exact=len(exact_list),
        oracle_routines_print=len(print_list),
        oracle_routines_not_counted=len(not_counted_map),
        oracle_not_counted_only_scope_or_precision=scope_only,
        baseline_passing=_as_int(bl_summary.get("passing_mesa_26_4_1")),
        baseline_total=_as_int(bl_summary.get("total_cases")),
        baseline_bit_identical=_as_int(
            bl_summary.get("bit_identical_mesa_26_4_1")
        ),
        baseline_case_gaps=_as_int(bl_summary.get("declared_known_gaps")),
        known_case_gaps=known_case_count,
        known_test_gaps=known_test_count,
        test_gaps_by_role=by_role,
    )


def _fmt_count(value: int, bold: bool = False) -> str:
    text = f"{value:,}"
    return f"**{text}**" if bold else text


def _fmt_pct(value: float, bold: bool = False) -> str:
    text = f"{value:.1f}%"
    return f"**{text}**" if bold else text


def _fmt_deferred_cell(
    count: int, issue: str | None, *, bold: bool = False
) -> str:
    if count == 0:
        return "**0**" if bold else "0"
    tag = (issue or DEFERRED_SCOPE_ISSUE).lstrip("#")
    num_text = _fmt_count(count, bold)
    return f"{num_text} ({_render._issue_link(tag)})"


def _fmt_label(label: str, *, bold: bool = False) -> str:
    return f"**{label}**" if bold else f"`{label}`"


def _format_routine_row(row: ModuleScorecardRow, *, bold: bool = False) -> str:
    oracle_pair = (
        f"{row.routines_oracle_exact:,} / {row.routines_oracle_print:,}"
    )
    if bold:
        oracle_pair = f"**{oracle_pair}**"
    def_cell = _fmt_deferred_cell(
        row.routines_deferred_scope,
        row.deferred_scope_issue,
        bold=bold,
    )
    return (
        f"| {_fmt_label(row.module, bold=bold)} "
        f"| {_fmt_count(row.files, bold)} "
        f"| {_fmt_count(row.routines, bold)} "
        f"| {_fmt_count(row.routines_full, bold)} "
        f"| {_fmt_count(row.routines_partial, bold)} "
        f"| {def_cell} "
        f"| {_fmt_count(row.routines_na, bold)} "
        f"| {_fmt_count(row.routines_unmapped, bold)} "
        f"| {oracle_pair} "
        f"| {_fmt_pct(row.pct_routines_full_excl_na_deferred, bold)} |"
    )


def _format_line_row(row: ModuleScorecardRow, *, bold: bool = False) -> str:
    def_cell = _fmt_deferred_cell(
        row.lines_deferred_scope,
        row.deferred_scope_issue,
        bold=bold,
    )
    return (
        f"| {_fmt_label(row.module, bold=bold)} "
        f"| {_fmt_count(row.upstream_lines, bold)} "
        f"| {_fmt_count(row.lines_full, bold)} "
        f"| {_fmt_count(row.lines_partial, bold)} "
        f"| {def_cell} "
        f"| {_fmt_count(row.lines_na, bold)} "
        f"| {_fmt_count(row.lines_unmapped, bold)} "
        f"| {_fmt_count(row.lines_outside_routines, bold)} "
        f"| {_fmt_pct(row.pct_lines_full_excl_na_deferred, bold)} |"
    )


def _summary_row(label: str, core_val: str, all_val: str) -> str:
    return f"| {label} | {core_val} | {all_val} |"


def render_module_scorecard_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/module-scorecard.md`.

    Args:
        repo_root: Root directory of the SPYRES repository checkout.

    Returns:
        Deterministic UTF-8 Markdown ending with a single newline.
    """
    snap = collect_scorecard_snapshot(repo_root)
    banner = (
        f"<!-- GENERATED BY `{RENDER_SCRIPT_REL}` (#1104). "
        "DO NOT EDIT BY HAND. -->"
    )
    commit_short = (
        f"`{snap.upstream_commit[:7]}`" if snap.upstream_commit else "`unknown`"
    )
    rt_json_link = _render._blob(
        "`notes/audit/routine_table.json`",
        "notes/audit/routine_table.json",
    )
    rt_md_link = _render._blob(
        "`notes/audit/routine_table.md`",
        "notes/audit/routine_table.md",
    )
    op_md_link = _render._blob(
        "`notes/audit/oracle_provenance.md`",
        "notes/audit/oracle_provenance.md",
    )

    core = snap.core_engine
    all_m = snap.all_modules
    core_def_str = _fmt_deferred_cell(
        core.routines_deferred_scope, core.deferred_scope_issue
    )
    all_def_str = _fmt_deferred_cell(
        all_m.routines_deferred_scope, all_m.deferred_scope_issue
    )
    core_def_lines_str = _fmt_deferred_cell(
        core.lines_deferred_scope, core.deferred_scope_issue
    )
    all_def_lines_str = _fmt_deferred_cell(
        all_m.lines_deferred_scope, all_m.deferred_scope_issue
    )

    role_summary = (
        ", ".join(f"{n} `{role}`" for role, n in snap.test_gaps_by_role)
        if snap.test_gaps_by_role
        else "0 markers"
    )

    summary_rows = [
        _summary_row("Inventory Files", f"{core.files:,}", f"{all_m.files:,}"),
        _summary_row(
            "Total Routines", f"{core.routines:,}", f"{all_m.routines:,}"
        ),
        _summary_row(
            "Full Routines",
            f"{core.routines_full:,}",
            f"{all_m.routines_full:,}",
        ),
        _summary_row(
            "Partial Routines",
            f"{core.routines_partial:,}",
            f"{all_m.routines_partial:,}",
        ),
        _summary_row("Deferred-Scope Routines", core_def_str, all_def_str),
        _summary_row(
            "Out-of-Scope N/A Routines",
            f"{core.routines_na:,}",
            f"{all_m.routines_na:,}",
        ),
        _summary_row(
            "Unmapped Routines",
            f"{core.routines_unmapped:,}",
            f"{all_m.routines_unmapped:,}",
        ),
        _summary_row(
            "Routines With Oracle Provenance (`exact` / `print`)",
            (
                f"{core.routines_oracle_exact:,} / "
                f"{core.routines_oracle_print:,}"
            ),
            (
                f"{all_m.routines_oracle_exact:,} / "
                f"{all_m.routines_oracle_print:,}"
            ),
        ),
        _summary_row(
            "Full Routines (% excl. N/A and Deferred)",
            f"{core.pct_routines_full_excl_na_deferred:.1f}%",
            f"{all_m.pct_routines_full_excl_na_deferred:.1f}%",
        ),
        _summary_row(
            "Upstream Lines",
            f"{core.upstream_lines:,}",
            f"{all_m.upstream_lines:,}",
        ),
        _summary_row(
            "Lines in Full Routines",
            f"{core.lines_full:,}",
            f"{all_m.lines_full:,}",
        ),
        _summary_row(
            "Lines in Partial Routines",
            f"{core.lines_partial:,}",
            f"{all_m.lines_partial:,}",
        ),
        _summary_row(
            "Lines in Deferred-Scope Routines",
            core_def_lines_str,
            all_def_lines_str,
        ),
        _summary_row(
            "Lines in Out-of-Scope N/A Routines",
            f"{core.lines_na:,}",
            f"{all_m.lines_na:,}",
        ),
        _summary_row(
            "Lines in Unmapped Routines",
            f"{core.lines_unmapped:,}",
            f"{all_m.lines_unmapped:,}",
        ),
        _summary_row(
            "Lines Full (% excl. N/A and Deferred)",
            f"{core.pct_lines_full_excl_na_deferred:.1f}%",
            f"{all_m.pct_lines_full_excl_na_deferred:.1f}%",
        ),
    ]

    lines: list[str] = [
        banner,
        "# Phase B Module Verification Scorecard",
        "",
        (
            f"Generated by `{RENDER_SCRIPT_REL}` against **MESA "
            f"`{snap.mesa_version}`** (commit {commit_short}) using "
            f"{rt_json_link}, {op_md_link}, "
            "`benchmarks/history_harness/known_gaps.toml`, and "
            "`benchmarks/history_harness/baseline_run_26_4_1.json`."
        ),
        (
            "For file-level statuses, see the "
            "[Port Coverage Map](coverage-map.md), "
            "[Live Progress Dashboard](progress-dashboard.md), and "
            f"{rt_md_link}."
        ),
        "",
        "## Summary Scorecard",
        "",
        (
            "| Metric | Core Engine (`star`+`binary`+`astero`+`star_data`) | "
            "All Modules |"
        ),
        "| :--- | ---: | ---: |",
        *summary_rows,
        "",
        "## Per-Module Routine Scorecard",
        "",
        (
            "Each module partitions every upstream routine across five "
            "disjoint buckets: `Full`, `Partial`, `Deferred Scope`, "
            "`Out-of-Scope N/A`, and `Unmapped`."
        ),
        "",
        (
            "| Module | Files | Routines | Full | Partial | Deferred Scope | "
            "Out-of-Scope N/A | Unmapped | Oracle (`exact` / `print`) | "
            "% Full (excl. N/A & Deferred) |"
        ),
        (
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
            "---: |"
        ),
    ]
    lines.extend(_format_routine_row(r) for r in snap.modules)
    lines.extend(
        [
            _format_routine_row(core, bold=True),
            _format_routine_row(all_m, bold=True),
            "",
            "## Per-Module Line-Weighted Breakdown",
            "",
            (
                "Own-line counts credit each procedure for its span minus "
                "contained subprocedures, plus lines outside routines."
            ),
            "",
            (
                "| Module | Upstream Lines | Full | Partial | "
                "Deferred Scope | Out-of-Scope N/A | Unmapped | "
                "Outside Routines | % Full (excl. N/A & Deferred) |"
            ),
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    lines.extend(_format_line_row(r) for r in snap.modules)
    lines.extend(
        [
            _format_line_row(core, bold=True),
            _format_line_row(all_m, bold=True),
            "",
            "## Oracle Provenance & Known-Gaps Snapshot",
            "",
            "| Gate | Measured Value | Details Link |",
            "| :--- | :--- | :--- |",
            (
                f"| Checked `[[tests.oracles]]` claims | "
                f"{snap.oracle_claims_verified:,} / {snap.oracle_claims:,} "
                f"({snap.oracle_routines_exact:,} exact, "
                f"{snap.oracle_routines_print:,} print, "
                f"{snap.oracle_routines_not_counted:,} uncounted) | "
                f"{op_md_link} |"
            ),
            (
                f"| Strict trajectory harness baseline | "
                f"{snap.baseline_passing:,} / {snap.baseline_total:,} passing "
                f"({snap.baseline_bit_identical:,} bit-identical, "
                f"{snap.baseline_case_gaps:,} baseline gaps) | "
                "[Per-Case Status History](case-status-history.md) |"
            ),
            (
                f"| Declared gaps (`known_gaps.toml`) | "
                f"{snap.known_case_gaps:,} case gaps, "
                f"{snap.known_test_gaps:,} test markers ({role_summary}) | "
                "[Declared Known Gaps](known-gaps.md) |"
            ),
            "",
            "## Category Definitions",
            "",
            (
                "- **Full**: The routine mapping resolves cleanly and covers "
                "every upstream branch and error path."
            ),
            (
                "- **Partial**: The routine mapping resolves, and "
                "`routine_map_partial` documents remaining omissions."
            ),
            (
                "- **Deferred Scope**: In-scope post-`v0.1.0` modules or "
                "routines tracked explicitly under open scope issues."
            ),
            (
                "- **Out-of-Scope N/A**: Fortran-only boilerplate, handle "
                "machinery, or excluded upstream subsystems declared in "
                "`port_status_na.toml`."
            ),
            (
                "- **Unmapped**: Routines in scope for `v0.1.0` that lack a "
                "mapped Rust counterpart."
            ),
            (
                "- **Oracle (`exact` / `print`)**: Full routines backed by "
                "provenance-checked MESA `26.4.1` exact (0 ULP) or "
                "print-precision comparisons."
            ),
            "",
        ]
    )
    return "\n".join(lines)
