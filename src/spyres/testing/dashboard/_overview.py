# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact, visual overview at the top of the progress dashboard (`#174`).

The overview shows badges, one headline, a status chart, a module map and two
short tables, ahead of the detailed tables of the same page
(`benchmarks/progress-dashboard.md` on the documentation site, rendered when
the site is built). The badges are also published as shields.io endpoint
JSON files so the README can show live values without a generated block.
"""

from __future__ import annotations

import itertools
from typing import Any, NamedTuple
from urllib.parse import quote

from spyres.testing.dashboard import _collect
from spyres.testing.harness import case_manifest

REPO_URL = "https://github.com/joshspeagle/SPYRES"
SITE_URL = "https://joshspeagle.github.io/SPYRES"
_DOCS_PAGE = f"{SITE_URL}/benchmarks/progress-dashboard/"
_CASE_TABLE = f"{REPO_URL}/blob/main/notes/audit/case_table.md"

# Module groups, in display order. Every module of the port manifest must
# appear exactly once; `render_overview` raises otherwise.
MODULE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Foundations",
        (
            "const",
            "utils",
            "math",
            "auto_diff",
            "mtx",
            "interp_1d",
            "interp_2d",
            "num",
        ),
    ),
    (
        "Microphysics",
        (
            "chem",
            "eos",
            "kap",
            "rates",
            "net",
            "neu",
            "atm",
            "turb",
            "ionization",
            "colors",
        ),
    ),
    ("Stellar evolution", ("star_data", "star", "binary", "astero")),
    ("Bundled codes and plotting", ("gyre", "adipls", "stella", "plotting")),
)

_BAR_WIDTH = 20


def _badge(label: str, message: str, color: str, link: str) -> str:
    def esc(text: str) -> str:
        return quote(text.replace("-", "--").replace("_", "__"), safe="")

    url = f"https://img.shields.io/badge/{esc(label)}-{esc(message)}-{color}"
    return f"[![{label}: {message}]({url})]({link})"


def _shares(row: dict[str, Any]) -> tuple[float, float, float]:
    """Return (exact oracle, full, started) as percentages.

    All three are shares of the applicable routine lines of the routine
    table (`_collect.add_shares`): `full` counts routines ported in full,
    `exact oracle` the full routines an exact MESA oracle covers, and
    `started` adds the partially ported routines.
    """
    return (
        float(row["pct_oracle_exact"]),
        float(row["pct_full"]),
        float(row["pct_started"]),
    )


def _bar(row: dict[str, Any]) -> str:
    """Twenty-cell bar: full block ported, shaded partial, light absent."""
    _, ported, started = _shares(row)
    n_ported = round(ported / 100.0 * _BAR_WIDTH)
    n_started = max(round(started / 100.0 * _BAR_WIDTH), n_ported)
    return (
        "█" * n_ported
        + "▒" * (n_started - n_ported)
        + "░" * (_BAR_WIDTH - n_started)
    )


def _css_class(row: dict[str, Any]) -> str:
    if int(row["lines_applicable"]) == 0:
        return "na"
    _, ported, started = _shares(row)
    if ported >= 50.0:
        return "ported"
    if started >= 50.0:
        return "partial"
    if started > 0.0:
        return "started"
    return "absent"


def _table_row(label: str, row: dict[str, Any]) -> str:
    exact, ported, started = _shares(row)
    applicable = int(row["routines_total"]) - int(row["routines_na"])
    if applicable == 0:
        return f"| {label} | `every routine N/A` | - | - | - | 0 / 0 / 0 | 0 |"
    return (
        f"| {label} | `{_bar(row)}` | {ported:.0f}% | {started:.0f}% | "
        f"{exact:.0f}% | {int(row['routines_full']):,} / "
        f"{int(row['routines_partial']):,} / {applicable:,} | "
        f"{int(row['lines_applicable']):,} |"
    )


def _mermaid_pie(total: dict[str, Any]) -> list[str]:
    def k(num: int) -> str:
        return f"{num / 1000.0:.1f}"

    exact = int(total["lines_oracle_exact"])
    full = int(total["lines_full"])
    other = int(total["lines_unmapped"]) + int(total["lines_deferred_scope"])
    return [
        "```mermaid",
        "%%{init: {'themeVariables': {'pie1': '#1a7f37', 'pie2': '#7fc97f', "
        "'pie3': '#f2cc60', 'pie4': '#d0d7de', "
        "'pieSectionTextColor': '#000000', 'pieStrokeColor': '#57606a'}}}%%",
        "pie showData",
        "    title Applicable routine lines in v0.1.0 scope (thousands)",
        f'    "Full, with an exact MESA oracle" : {k(exact)}',
        f'    "Full, no exact oracle yet" : {k(full - exact)}',
        f'    "Partial (some branches unported)" : '
        f"{k(int(total['lines_partial']))}",
        f'    "Not mapped" : {k(other)}',
        "```",
    ]


_MAP_ROW = 5


def _mermaid_map(by_module: dict[str, dict[str, Any]]) -> list[str]:
    """Module map laid out top to bottom so it fits a README column.

    Each group is a box whose modules sit in rows of `_MAP_ROW`; invisible
    links (`~~~`) fix the row order. Arrows run between groups only, which
    keeps the drawing narrow enough to read at GitHub's README width.
    """
    lines = ["```mermaid", "flowchart TB"]
    gids: list[str] = []
    for title, modules in MODULE_GROUPS:
        gid = title.replace(" ", "_")
        gids.append(gid)
        lines.append(f'    subgraph {gid}["{title}"]')
        lines.append("        direction TB")
        for mod in modules:
            row = by_module[mod]
            exact, ported, _ = _shares(row)
            if int(row["routines_deferred_scope"]):
                text = "deferred (#172)"
            elif int(row["lines_applicable"]):
                text = f"{ported:.0f}% full<br/>{exact:.0f}% exact oracle"
            else:
                text = "all N/A"
            lines.append(
                f'        {mod}["<b>{mod}</b><br/>{text}"]:::{_css_class(row)}'
            )
        rows = [
            modules[i : i + _MAP_ROW] for i in range(0, len(modules), _MAP_ROW)
        ]
        for upper, lower in itertools.pairwise(rows):
            lines.extend(
                f"        {a} ~~~ {b}"
                for a, b in zip(upper, lower, strict=False)
            )
        lines.append("    end")
    # The first three groups build on one another. The last group (bundled
    # codes and plotting) is only placed below, without an arrow.
    lines.extend(f"    {a} --> {b}" for a, b in itertools.pairwise(gids[:3]))
    lines.append(f"    {gids[2]} ~~~ {gids[3]}")
    lines.extend(
        [
            "    classDef ported fill:#1a7f37,color:#ffffff,stroke:#57606a",
            "    classDef partial fill:#f2cc60,color:#000000,stroke:#57606a",
            "    classDef started fill:#fff8c5,color:#000000,stroke:#57606a",
            "    classDef absent fill:#d0d7de,color:#000000,stroke:#57606a",
            "    classDef na fill:#ffffff,color:#57606a,stroke:#57606a",
            "```",
        ]
    )
    return lines


class BadgeSpec(NamedTuple):
    """One headline badge, shown inline and published as endpoint JSON.

    Attributes:
        slug: File stem of the published endpoint JSON (``badges/<slug>``).
        label: Left-hand badge text.
        message: Right-hand badge text (the measured value).
        color: Hexadecimal badge colour without ``#``.
        link: URL the inline badge links to.
    """

    slug: str
    label: str
    message: str
    color: str
    link: str


def badge_specs(data: dict[str, Any], head: dict[str, Any]) -> list[BadgeSpec]:
    """Return the headline badges in display order.

    Args:
        data: Dashboard data from `dashboard.build_dashboard_data`.
        head: Headline metrics from `_render.summarize_headline`.

    Returns:
        Badge specifications, one per headline metric.
    """
    scope = head["in_scope_tot"]
    hh = head["hh_tot"]
    cov = data["coverage"]
    rs_pct = float(cov["rust"]["overall"]["percent"])
    rs_cases = cov.get("rust_with_cases")
    py_pct = float(cov["python"]["overall"]["percent"])
    case_color = "1a7f37" if hh["passing"] == hh["total"] else "d4a72c"
    undeclared_color = "1a7f37" if hh["undeclared_failures"] == 0 else "cf222e"
    specs = [
        BadgeSpec(
            "routines-ported",
            "routines ported",
            f"{scope['pct_full']:.1f}%",
            "2da44e",
            _DOCS_PAGE,
        ),
        BadgeSpec(
            "exact-oracle",
            "exact MESA oracle",
            f"{scope['pct_oracle_exact']:.1f}%",
            "1a7f37",
            _DOCS_PAGE,
        ),
        BadgeSpec(
            "cases-passing",
            "cases passing",
            f"{hh['passing']} / {hh['total']}",
            case_color,
            _CASE_TABLE,
        ),
        BadgeSpec(
            "undeclared-failures",
            "undeclared failures",
            str(hh["undeclared_failures"]),
            undeclared_color,
            _CASE_TABLE,
        ),
        BadgeSpec(
            "rust-coverage",
            "Rust coverage",
            f"{rs_pct:.1f}%",
            "0969da",
            _DOCS_PAGE,
        ),
    ]
    if isinstance(rs_cases, dict):
        rs_cases_pct = float(rs_cases["overall"]["percent"])
        specs.append(
            BadgeSpec(
                "rust-coverage-cases",
                "Rust coverage (+ cases)",
                f"{rs_cases_pct:.1f}%",
                "0969da",
                _DOCS_PAGE,
            )
        )
    specs.extend(
        [
            BadgeSpec(
                "python-coverage",
                "Python coverage",
                f"{py_pct:.1f}%",
                "0969da",
                _DOCS_PAGE,
            ),
            BadgeSpec(
                "packages-closed",
                "packages closed",
                f"{head['closed_140']} / {head['total_140']}",
                "8250df",
                f"{REPO_URL}/issues/140",
            ),
        ]
    )
    return specs


def badge_endpoints(
    data: dict[str, Any], head: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Return shields.io endpoint payloads keyed by badge slug.

    Args:
        data: Dashboard data from `dashboard.build_dashboard_data`.
        head: Headline metrics from `_render.summarize_headline`.

    Returns:
        Mapping from slug to a ``schemaVersion`` 1 endpoint payload.
    """
    return {
        spec.slug: {
            "schemaVersion": 1,
            "label": spec.label,
            "message": spec.message,
            "color": spec.color,
        }
        for spec in badge_specs(data, head)
    }


def render_overview(data: dict[str, Any], head: dict[str, Any]) -> list[str]:
    """Render the overview section of the progress dashboard page.

    Args:
        data: Dashboard data from `dashboard.build_dashboard_data`.
        head: Headline metrics from `_render.summarize_headline`.

    Returns:
        Markdown lines.

    Raises:
        ValueError: If `MODULE_GROUPS` and the port manifest list different
            modules.
    """
    rows: list[dict[str, Any]] = data["module_coverage"]["rows"]
    by_module = {str(r["module"]): r for r in rows}
    grouped = [m for _, mods in MODULE_GROUPS for m in mods]
    if sorted(grouped) != sorted(by_module):
        raise ValueError(
            "Overview module groups do not match the port manifest: "
            f"{sorted(set(grouped) ^ set(by_module))}"
        )

    scope = head["in_scope_tot"]
    eng = head["engine_tot"]
    n_scope = head["n_in_scope_modules"]
    hh = head["hh_tot"]
    cov = data["coverage"]
    rs_pct = float(cov["rust"]["overall"]["percent"])
    rs_cases = cov.get("rust_with_cases")
    rs_cases_note = (
        f", Rust (+ cases) {float(rs_cases['overall']['percent']):.1f}%"
        if isinstance(rs_cases, dict)
        else ""
    )
    py_pct = float(cov["python"]["overall"]["percent"])
    n_applicable = int(scope["routines_total"]) - int(scope["routines_na"])
    n_prs = len(data["github"]["open_pull_requests"])

    badges = " ".join(
        _badge(spec.label, spec.message, spec.color, spec.link)
        for spec in badge_specs(data, head)
    )

    lines: list[str] = [
        badges,
        "",
        f"**{scope['pct_full']:.1f}% of applicable upstream routine lines "
        f"are ported in full** across the {n_scope} modules in `v0.1.0` "
        "scope (every module but `stella`, deferred to after `v0.1.0`, "
        f"[#172]({REPO_URL}/issues/172)): "
        f"{int(scope['routines_full']):,} of {n_applicable:,} applicable "
        f"routines full, {int(scope['routines_partial']):,} partial, and "
        f"{int(scope['routines_oracle_exact']):,} "
        f"({scope['pct_oracle_exact']:.1f}% of the lines) checked by an "
        "exact MESA `26.4.1` oracle; "
        f"{int(scope['routines_case_reached']):,} full routines "
        f"({scope['pct_case_reached']:.1f}% of the lines) are case-reached "
        "in the MESA census (MESA ran them in a case SPYRES reproduces bit "
        "for bit, which does not show the Rust counterpart ran). The "
        "stellar-evolution engine (`star`, "
        f"`star_data`, `binary`, `astero`) is at {eng['pct_full']:.1f}% "
        "full. Upstream test-suite cases "
        f"passing: **{hh['passing']} / {hh['total']}** "
        f"({hh.get('tolerance_pass', 0)} tolerance pass, "
        f"{hh.get('unmeasured_pre_strict', 0)} unmeasured pre-strict); "
        f"{hh['reached_termination']} reach upstream's stopping condition "
        f"and {hh['within_numeric_tol']} are within tolerance of the MESA "
        "history.",
        "",
        *_mermaid_pie(scope),
        "",
        "### Modules",
        "",
        *_mermaid_map(by_module),
        "",
        "Colour: green = at least half full; yellow = at least half "
        "started; pale = started; grey = not started; white = every "
        "routine N/A. An arrow runs from a group to the group built on it. "
        "Percentages are shares of applicable routine lines (own lines of "
        "routines not declared N/A) from the "
        "[routine table](routine-table.md).",
        "",
        "| Module | Progress | Full | Started | Exact oracle | "
        "Routines full / partial / applicable | Applicable lines |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for title, modules in MODULE_GROUPS:
        group_rows = [by_module[m] for m in modules]
        lines.append(_table_row(f"**{title}**", _collect.sum_rows(group_rows)))
        lines.extend(_table_row(f"`{m}`", by_module[m]) for m in modules)
    lines.extend(
        [
            "",
            "Bar: `█` full, `▒` partial (some branches unported), "
            "`░` not mapped.",
            "",
            "### Upstream test-suite cases",
            "",
            "| Suite | Cases | Run to upstream's stop | Within tolerance | "
            "Bit-identical pass | Tolerance pass | Unmeasured | "
            "Undeclared failures |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for suite in case_manifest.VALID_SUITES:
        s = data["harness"]["by_suite"][suite]
        lines.append(
            f"| `{suite}` | {s['total']} | {s['reached_termination']} | "
            f"{s['within_numeric_tol']} | {s['passing']} | "
            f"{s.get('tolerance_pass', 0)} | "
            f"{s.get('unmeasured_pre_strict', 0)} | "
            f"{s['undeclared_failures']} |"
        )
    lines.extend(
        [
            f"| **Total** | **{hh['total']}** | "
            f"**{hh['reached_termination']}** | "
            f"**{hh['within_numeric_tol']}** | **{hh['passing']}** | "
            f"**{hh.get('tolerance_pass', 0)}** | "
            f"**{hh.get('unmeasured_pre_strict', 0)}** | "
            f"**{hh['undeclared_failures']}** |",
            "",
            "A case passes only when upstream's unmodified inlists run in "
            "strict mode with MESA's step counts to upstream's stopping "
            "condition, every full-history column, row, and part is "
            "bit-identical to MESA `26.4.1`, and any declared artifact matches "
            "byte-for-byte (`tolerance pass` tracks cases within numeric "
            "tolerances that differ at the bit level).",
            "",
            "### Work in flight",
            "",
            f"- Packages under [#140]({REPO_URL}/issues/140): "
            f"**{head['closed_140']} closed**, {head['open_140']} open.",
            f"- Open pull requests: {n_prs}.",
            f"- Deferred upstream issues ([#169]({REPO_URL}/issues/169)): "
            f"{head['deferred_169_count']} open.",
            f"- Test line coverage: Rust {rs_pct:.1f}%{rs_cases_note}, "
            f"Python {py_pct:.1f}%.",
        ]
    )
    return lines
