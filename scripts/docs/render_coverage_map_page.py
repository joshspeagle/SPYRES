# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or verify the public MkDocs port coverage map (`#142`, `#174`).

Builds `docs/benchmarks/coverage-map.md` deterministically from
`benchmarks/dashboard/port_manifest/`, `notes/audit/defaults_diff_26_4_1.md`
tables, `benchmarks/fortran_mesa/math_hex_vectors/mesa_26_4_1_math_vectors.txt`,
`benchmarks/history_harness/{case_manifest,known_gaps}.toml`, and
`notes/audit/coverage-map.md` (without volatile per-merge JSON snapshots).
Rendered into the documentation site at build time (`#1279`) and not committed.
"""

from __future__ import annotations

import collections
import pathlib
import re
import sys
from typing import Any

from spyres.testing.dashboard import _collect, _render
from spyres.testing.harness import gap_markers
from spyres.testing.inventory import port_manifest

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

GENERATED_COMMENT = _common.generated_comment(
    "scripts/docs/render_coverage_map_page.py", "#142, #174"
)
DEFAULT_OUTPUT = pathlib.Path("docs") / "benchmarks" / "coverage-map.md"
_PRE_AUDIT_DEFAULT_KEYS = ("PORTED", "PARTIAL", "STUB", "ABSENT")
_TEST_GAP_ISSUE_NOTES: dict[str, str] = {
    "#295": "frozen JAX consistency tests while `#166` twins stay frozen",
    "#286": (
        "opt-in `op_mono` monochromatic opacity and radiative-levitation tests"
    ),
    "#1410": (
        "upstream `interp_2d` interior-knot unset-hint deferred bug, `#169`"
    ),
    "#1606": "`GYRE` `DGESVD` NaN sign-bit oracle records",
}


def _summarize_controls_alignment(
    controls: list[dict[str, Any]],
) -> tuple[int, int, int]:
    """Return `(matched, agree, mismatch)` totals across parsed namelists."""
    matched = sum(int(c["matched_in_spyres"]) for c in controls)
    agree = sum(int(c["defaults_agree"]) for c in controls)
    mismatch = sum(int(c["value_mismatch"]) for c in controls)
    return matched, agree, mismatch


def _format_marker_kinds(counts: collections.Counter[str]) -> str:
    """Format non-zero `[[test_gaps]]` marker counts by marker kind."""
    labels = (
        ("python_xfail", "Python `xfail`"),
        ("python_skip", "Python `skip`"),
        ("rust_ignore", "Rust `#[ignore]`"),
    )
    parts = [
        f"`{counts[kind]}` {label}"
        for kind, label in labels
        if counts.get(kind, 0) > 0
    ]
    if not parts:
        return "`0` markers"
    if len(parts) == 1:
        noun = "marker" if sum(counts.values()) == 1 else "markers"
        return f"{parts[0]} {noun}"
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]} markers"
    return f"{', '.join(parts[:-1])}, and {parts[-1]} markers"


def _build_structural_status_bullets(
    *,
    modules: list[dict[str, Any]],
    in_scope: dict[str, Any],
    hh: dict[str, Any],
    hh_tot: dict[str, int],
    controls: list[dict[str, Any]],
    test_gaps: list[gap_markers.DeclaredTestGap],
    bundled_loc: int,
    plot_counts: dict[str, int],
) -> list[str]:
    """Build live-data status and known-gaps bullets from manifest inputs."""
    bullets: list[str] = []
    if (
        hh_tot["total"] > 0
        and hh_tot["passing"] == hh_tot["total"]
        and hh_tot["declared_gaps"] == 0
        and hh_tot["tolerance_pass"] == 0
        and hh_tot["unmeasured_pre_strict"] == 0
        and hh_tot["undeclared_failures"] == 0
        and hh_tot["no_reference_yet"] == 0
    ):
        bullets.append(
            "- **End-to-End Trajectory & Artifact Harness (`#143`, `#144`)**: "
            f"`{hh_tot['passing']} / {hh_tot['total']}` `test_suite` cases "
            "pass strict full-history bit-identity and declared-artifact "
            "checks against MESA `26.4.1`, with "
            f"`{hh_tot['declared_gaps']}` declared case-level gaps, "
            f"`{hh_tot['tolerance_pass']}` tolerance passes, "
            f"`{hh_tot['unmeasured_pre_strict']}` unmeasured pre-strict rows, "
            f"`{hh_tot['no_reference_yet']}` missing references, and "
            f"`{hh_tot['undeclared_failures']}` undeclared failures in "
            "`benchmarks/history_harness/known_gaps.toml`."
        )
    else:
        gap_by_issue = dict(hh.get("gaps_by_issue", {}))
        gap_issues_str = (
            ", ".join(
                f"{_common.issue_link(str(iss))} (`{int(cnt)}`)"
                for iss, cnt in gap_by_issue.items()
            )
            if gap_by_issue
            else "none"
        )
        bullets.append(
            "- **End-to-End Trajectory & Artifact Harness (`#143`, `#144`)**: "
            f"`{hh_tot['passing']} / {hh_tot['total']}` `test_suite` cases "
            f"pass strict mode (`{hh_tot['declared_gaps']}` declared case "
            f"gaps across {gap_issues_str}; `{hh_tot['tolerance_pass']}` "
            f"tolerance pass, `{hh_tot['unmeasured_pre_strict']}` unmeasured "
            f"pre-strict, `{hh_tot['no_reference_yet']}` `no_reference_yet`, "
            f"`{hh_tot['undeclared_failures']}` undeclared failures)."
        )

    test_gap_issues: collections.Counter[str] = collections.Counter(
        tg.issue for tg in test_gaps
    )
    test_gap_kinds: collections.Counter[str] = collections.Counter(
        tg.kind for tg in test_gaps
    )
    if test_gaps:
        kind_txt = _format_marker_kinds(test_gap_kinds)
        issue_parts: list[str] = []
        for iss, cnt in sorted(
            test_gap_issues.items(),
            key=lambda kv: (-kv[1], _common.issue_sort_key(kv[0])),
        ):
            note = _TEST_GAP_ISSUE_NOTES.get(iss)
            if note is None:
                roles = sorted({tg.role for tg in test_gaps if tg.issue == iss})
                note = f"`{', '.join(roles)}` markers"
            issue_parts.append(f"{_common.issue_link(iss)} (`{cnt}`: {note})")
        bullets.append(
            "- **Declared Test-Suite Markers (`[[test_gaps]]`, "
            f"`{len(test_gaps)}` Markers, `#144`)**: {kind_txt} remain "
            "declared in [Declared Known Gaps](known-gaps.md) across "
            f"{'; '.join(issue_parts)}."
        )
    else:
        bullets.append(
            "- **Declared Test-Suite Markers (`[[test_gaps]]`, `0` Markers, "
            "`#144`)**: `0` Python `xfail`/`skip` or Rust `#[ignore]` "
            "markers declared in `benchmarks/history_harness/known_gaps.toml`."
        )

    op_mono_cnt = test_gap_issues.get("#286", 0)
    if op_mono_cnt > 0:
        bullets.append(
            "- **Opt-In Monochromatic Opacity Bundles (`#286`)**: The "
            f"`{op_mono_cnt}` `#[ignore]` `op_mono` opacity and "
            "radiative-levitation checks run on demand via "
            "`cargo test -- --ignored` when the opt-in `op_mono_op4stars` "
            "(`MESA_OP_MONO_DATA_PATH`) and `op_mono_master_grid` "
            "(`MESA_OP_MONO_MASTER_GRID`) bundles from "
            "`src/spyres/data/bundles.toml` are fetched (`on_demand = true`; "
            "omitted by default `spyres data fetch`)."
        )

    by_mod = {str(r["module"]): r for r in modules}
    incomplete_mods = [
        r
        for r in modules
        if r["module"] not in port_manifest.DEFERRED_SCOPE_MODULES
        and (int(r["lines_partial"]) > 0 or int(r["lines_unmapped"]) > 0)
    ]
    full_mod_count = sum(
        1
        for r in modules
        if r["module"] not in port_manifest.DEFERRED_SCOPE_MODULES
        and int(r["lines_partial"]) == 0
        and int(r["lines_unmapped"]) == 0
    )
    if incomplete_mods:
        notes_list = [
            f"`{r['module']}` (`{int(r['routines_partial']):,}` partial, "
            f"`{int(r['lines_partial']):,}` lines; "
            f"`{int(r['routines_unmapped']):,}` unmapped)"
            for r in incomplete_mods
        ]
        if len(notes_list) == 1:
            mod_notes = notes_list[0]
        elif len(notes_list) == 2:
            mod_notes = f"{notes_list[0]} and {notes_list[1]}"
        else:
            mod_notes = f"{', '.join(notes_list[:-1])}, and {notes_list[-1]}"
        incomplete_txt = (
            f"across {mod_notes}; all `{full_mod_count}` other non-`stella` "
            "modules have `0` partial or unmapped routines"
        )
    else:
        incomplete_txt = (
            f"across all `{full_mod_count}` non-`stella` modules "
            "(`0` partial or unmapped routines)"
        )

    ctrl_matched, ctrl_agree, ctrl_mismatch = _summarize_controls_alignment(
        controls
    )
    ctrl_txt = (
        f"all `{ctrl_agree:,}` matched namelist scalar defaults agree "
        "(`0` mismatches, `#149` closed) and unsupported keys fail loudly "
        "(`#147` closed)"
        if ctrl_mismatch == 0
        else f"`{ctrl_agree:,}` / `{ctrl_matched:,}` matched namelist scalar "
        f"defaults agree (`{ctrl_mismatch:,}` mismatches, `#149`; loud "
        "rejection in `#147`)"
    )
    bullets.append(
        "- **In-Scope Routine & Namelist Status (`#147`, `#149`, `#174`)**: "
        f"In-scope `v0.1.0` modules cover `{in_scope['lines_full']:,} / "
        f"{in_scope['lines_applicable']:,}` applicable routine lines "
        f"(`{in_scope['pct_full']:.1f}%`), with "
        f"`{in_scope['routines_unmapped']:,}` unmapped routines and "
        f"`{in_scope['routines_partial']:,}` partial routines "
        f"(`{in_scope['lines_partial']:,}` lines) {incomplete_txt}. "
        f"In namelists, {ctrl_txt}."
    )

    gyre_row = by_mod.get("gyre", {})
    adipls_row = by_mod.get("adipls", {})
    stella_row = by_mod.get("stella", {})
    bullets.append(
        "- **Bundled Codes, Deferred `STELLA` (`#172`) & Plotting "
        f"(`#170`-`#173`)**: Upstream `GYRE`, `ADIPLS`, and `STELLA` account "
        f"for `{bundled_loc:,}` combined upstream LOC. `GYRE` (`spyres-gyre`, "
        f"`#170`) covers `{int(gyre_row.get('lines_full', 0)):,} / "
        f"{int(gyre_row.get('lines_applicable', 0)):,}` applicable routine "
        f"lines (`{float(gyre_row.get('pct_full', 0.0)):.1f}%`), and `ADIPLS` "
        f"(`spyres-adipls`, `#171`) covers "
        f"`{int(adipls_row.get('lines_full', 0)):,} / "
        f"{int(adipls_row.get('lines_applicable', 0)):,}` "
        f"(`{float(adipls_row.get('pct_full', 0.0)):.1f}%`, "
        f"`{int(adipls_row.get('routines_partial', 0)):,}` partial "
        f"routine). `STELLA` (`{int(stella_row.get('upstream_lines', 0)):,}` "
        f"LOC, `{int(stella_row.get('routines_deferred_scope', 0)):,}` "
        f"routines, `{int(stella_row.get('lines_applicable', 0)):,}` "
        "applicable lines) stays deferred post-`v0.1.0` (`deferred_scope`, "
        "`#172`). `spyres.plotting` (`#173`) replaces upstream "
        "PGPLOT/`PGSTAR`/`PGBINARY` (`N/A` in `port_status_na/`) with "
        f"`{plot_counts['spyres_plot_builders']}` Matplotlib builders against "
        f"`{plot_counts['upstream_panel_modules']}` upstream panel modules."
    )
    bullets.append(
        "- **Derived JAX Engine Twins (`#166`, `#295`)**: Python/JAX kernels "
        "under `src/spyres/{star,binary,astero}` remain frozen until "
        "post-`v0.1.0` autodiff work (`v0.5.0`); canonical Safe Rust `strict` "
        "mode is the sole engine validated against MESA `26.4.1`."
    )
    return bullets


def _count_math_vectors(repo_root: pathlib.Path) -> int:
    vec_path = (
        repo_root
        / "benchmarks"
        / "fortran_mesa"
        / "math_hex_vectors"
        / "mesa_26_4_1_math_vectors.txt"
    )
    if not vec_path.is_file():
        return 0
    return sum(
        1
        for line in vec_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith(("#", "["))
    )


def _parse_pre_audit_coverage(repo_root: pathlib.Path) -> dict[str, int]:
    audit_path = repo_root / "notes" / "audit" / "coverage-map.md"
    counts = dict.fromkeys(_PRE_AUDIT_DEFAULT_KEYS, 0)
    counts["denom_non_plot"] = 0
    if not audit_path.is_file():
        return counts

    in_totals = False
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## 8. Totals"):
            in_totals = True
            continue
        if in_totals and line.startswith("## "):
            break
        if not in_totals or not line.startswith("|"):
            continue
        if "share excluding plotting" in line:
            match = re.search(r"excluding plotting\s*\((\d+)\)", line)
            if match:
                counts["denom_non_plot"] = int(match.group(1))
        cols = [c.strip() for c in line.strip("|").split("|")]
        if len(cols) == 4 and cols[0] in _PRE_AUDIT_DEFAULT_KEYS:
            if cols[1].isdigit():
                counts[cols[0]] = int(cols[1])
            if cols[0] == "ABSENT":
                raw_non_plot = cols[3].split("=")[0].strip()
                if raw_non_plot.isdigit():
                    counts["ABSENT"] = int(raw_non_plot)

    if counts["denom_non_plot"] == 0:
        counts["denom_non_plot"] = sum(
            counts[k] for k in _PRE_AUDIT_DEFAULT_KEYS
        )
    return counts


def _pct_rounded(part: int, whole: int) -> int:
    return round(100.0 * part / whole) if whole else 0


def render_coverage_map_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/coverage-map.md`.

    Args:
        repo_root: Root directory of the `SPYRES` repository checkout.

    Returns:
        Deterministic UTF-8 Markdown document ending with a newline.
    """
    manifest = port_manifest.load_port_manifest(
        repo_root / "benchmarks" / "dashboard" / "port_manifest.toml"
    )
    mod_cov = _collect.collect_module_coverage(manifest, repo_root)
    modules: list[dict[str, Any]] = mod_cov["rows"]
    totals = _render._sum_rows(modules)
    core = _render._sum_rows(
        [r for r in modules if r["module"] in port_manifest.CORE_ENGINE_MODULES]
    )
    in_scope = _render._sum_rows(
        [
            r
            for r in modules
            if r["module"] not in port_manifest.DEFERRED_SCOPE_MODULES
        ]
    )
    deferred = _render._sum_rows(
        [
            r
            for r in modules
            if r["module"] in port_manifest.DEFERRED_SCOPE_MODULES
        ]
    )

    hh = _collect.collect_harness_summary(repo_root)
    hh_tot = _render._summarize_harness(hh["by_suite"])
    numerics = _collect.collect_numerics_and_module_verification(repo_root)
    math_vector_count = _count_math_vectors(repo_root)
    other_suites_total = sum(
        1 for item in numerics["modules"] if item["module"] != "math"
    )
    other_suites_verified = sum(
        1
        for item in numerics["modules"]
        if item["module"] != "math"
        and str(item["exact_strict_compared"]) not in {"0", "not yet measured"}
    )

    controls = _collect.collect_controls_summary(repo_root, None)
    star_ctrl = next(c for c in controls if c["namelist"] == "star &controls")
    job_ctrl = next(c for c in controls if c["namelist"] == "star &star_job")
    star_pct_unimp = (
        100.0 * star_ctrl["unimplemented"] / star_ctrl["upstream_scalars"]
    )
    job_pct_unimp = (
        100.0 * job_ctrl["unimplemented"] / job_ctrl["upstream_scalars"]
    )
    ctrl_matched, ctrl_agree, ctrl_mismatch = _summarize_controls_alignment(
        controls
    )
    defaults_note = (
        f"all `{ctrl_agree:,}` matched scalar defaults agree with `0` "
        "value mismatches (`#149` closed), and unsupported namelist keys "
        "fail loudly (`#147` closed)"
        if ctrl_mismatch == 0
        else f"`{ctrl_agree:,}` / `{ctrl_matched:,}` matched scalar defaults "
        f"agree (`{ctrl_mismatch:,}` value mismatches under `#149`; loud "
        "rejection tracked in `#147`)"
    )
    test_gaps, _ = gap_markers.load_declared_test_gaps(
        repo_root / "benchmarks" / "history_harness" / "known_gaps.toml"
    )

    pre = _parse_pre_audit_coverage(repo_root)
    pre_den = pre["denom_non_plot"]
    bundled_loc = sum(
        int(r["upstream_lines"])
        for r in modules
        if r["module"] in port_manifest.BUNDLED_MODULES
    )
    plot_counts = mod_cov["plotting_panels"]

    def share(row: dict[str, Any], key: str, pct: str) -> str:
        return f"{int(row[key]):,} ({float(row[pct]):.1f}%)"

    c_app = f"{core['lines_applicable']:,}"
    c_full = share(core, "lines_full", "pct_full")
    c_ver = share(core, "lines_oracle_exact", "pct_oracle_exact")
    t_app = f"{totals['lines_applicable']:,}"
    t_full = share(totals, "lines_full", "pct_full")
    t_ver = share(totals, "lines_oracle_exact", "pct_oracle_exact")
    s_app = f"{in_scope['lines_applicable']:,}"
    s_full = share(in_scope, "lines_full", "pct_full")
    s_ver = share(in_scope, "lines_oracle_exact", "pct_oracle_exact")
    d_loc = f"{deferred['upstream_lines']:,}"
    d_routines = int(deferred.get("routines_deferred_scope", 0))
    na_routines = int(totals.get("routines_na", 0))
    na_lines = int(totals.get("lines_na", 0))
    s_unimp = (
        f"{star_ctrl['unimplemented']:,} / {star_ctrl['upstream_scalars']:,}"
    )
    j_unimp = (
        f"{job_ctrl['unimplemented']:,} / {job_ctrl['upstream_scalars']:,}"
    )

    lines: list[str] = [
        GENERATED_COMMENT,
        "# Upstream Port Coverage Map (MESA `26.4.1`)",
        "",
        "Routine- and line-level port tracking in "
        "`benchmarks/dashboard/port_manifest/` measures `SPYRES` against "
        f"**MESA release `{manifest.upstream_version}`** (commit "
        f"`{manifest.upstream_commit[:7]}`, archive MD5 "
        f"`{manifest.archive_md5}`), reconciled below with the pre-rebaseline "
        "structural audit in [`notes/audit/coverage-map.md`]"
        f"({_common.GH_BLOB}/notes/audit/coverage-map.md). Live per-commit "
        "Rust/Python line counts and test coverage appear in the "
        "[Live Progress & Verification Dashboard](progress-dashboard.md).",
        "",
        "Progress is tracked on the upstream MESA `26.4.1` routines of the "
        "[routine table](routine-table.md) "
        "(`scripts/dashboard/build_routine_table.py`), never by written Rust "
        "or Python lines and never by a hand-set file status (`#174`). "
        "Shares are of applicable routine lines: the own lines of every "
        "routine not declared N/A. A routine is ported in full when its "
        "`routine_map` counterpart passes the routine-map gate and it is "
        "not listed in `routine_map_partial`; the exact-oracle column counts "
        "full routines a verified 0-ULP oracle against a committed MESA "
        "`26.4.1` artifact covers.",
        "",
        "## Headline Coverage Reconciliation",
        "",
        "| Denominator Scope | Applicable Routine Lines | Ported in Full | "
        "Exact MESA `26.4.1` Oracle | Notes |",
        "| :--- | ---: | ---: | ---: | :--- |",
        (
            f"| Core engines (`star` + `star_data` + `binary` + `astero`) | "
            f"{c_app} | {c_full} | {c_ver} | "
            f"`{core['lines_partial']:,}` lines in partially ported "
            "routines |"
        ),
        (
            f"| All `{len(modules)}` MESA `26.4.1` modules (incl. `gyre`, "
            "`adipls`, `stella`, `plotting`) | "
            f"{t_app} | {t_full} | {t_ver} | "
            "Full upstream MESA denominator (`notes/SCOPE.md`) |"
        ),
        (
            "| In-scope `v0.1.0` modules (every module but `stella`, "
            "`#172`) | "
            f"{s_app} | {s_full} | {s_ver} | "
            f"Excludes deferred `stella` (`{d_loc}` LOC); `plotting` "
            "routines are N/A |"
        ),
        (
            "| Deferred post-`v0.1.0` scope (`stella`, `#172`) | "
            f"{d_loc} (`{d_routines:,}` routines) | 0 (0.0%) | 0 (0.0%) | "
            "In-scope post-`v0.1.0` target (`deferred_scope`); never N/A "
            "or unmapped |"
        ),
        (
            "| Out-of-scope N/A routines (`port_status_na/`) | "
            f"{na_lines:,} routine lines (`{na_routines:,}` routines) | "
            "N/A | N/A | "
            "`plotting` (`#173`), `const` init, `star_data` globals, and "
            "Fortran I/O/debug |"
        ),
        (
            "| Pre-rebaseline non-plotting `star`+`binary`+`astero` audit "
            f"(`0b2e6bb`) | {pre_den:,} | {pre['PORTED']:,} `PORTED` "
            f"({_pct_rounded(pre['PORTED'], pre_den)}%) / "
            f"{pre['PARTIAL']:,} `PARTIAL` "
            f"({_pct_rounded(pre['PARTIAL'], pre_den)}%) | "
            "not compared pre-audit | "
            f"`{_pct_rounded(pre['STUB'], pre_den)}%` `STUB` "
            f"({pre['STUB']:,} LOC), "
            f"`{_pct_rounded(pre['ABSENT'], pre_den)}%` `ABSENT` "
            f"({pre['ABSENT']:,} LOC) |"
        ),
        (
            "| `math` strict-mode scalar vectors (`#165`) | "
            f"{math_vector_count:,} vectors | "
            f"{numerics['strict_kernels_bit_identical']} | "
            "None against MESA: "
            f"{numerics['strict_cross_machine_identical']} | "
            f"{other_suites_verified} / {other_suites_total} remaining module "
            "suites with MESA reference evidence in `port_manifest/` |"
        ),
        (
            f"| End-to-end `test_suite` cases | {hh_tot['total']} cases | "
            f"{hh_tot['total']} in manifest | "
            f"**{hh_tot['passing']} / {hh_tot['total']}** passing | "
            f"{hh_tot['tolerance_pass']} tolerance pass, "
            f"{hh_tot['declared_gaps']} declared gaps, "
            f"{hh_tot['unmeasured_pre_strict']} unmeasured pre-strict, "
            f"{hh_tot['no_reference_yet']} `no_reference_yet` |"
        ),
        "",
        f"## Per-Module Port Status (`{len(modules)}` MESA `26.4.1` Modules)",
        "",
        "| Module | Upstream LOC | Applicable Routine Lines | "
        "Lines Full | Lines Partial | Lines Exact Oracle | "
        "Deferred Routines (#172) | N/A Routines | % Full | "
        "% Exact Oracle |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: |",
    ]

    def module_row(label: str, row: dict[str, Any]) -> str:
        return (
            f"| {label} | {row['upstream_lines']:,} | "
            f"{row['lines_applicable']:,} | {row['lines_full']:,} | "
            f"{row['lines_partial']:,} | {row['lines_oracle_exact']:,} | "
            f"{row['routines_deferred_scope']:,} | {row['routines_na']:,} | "
            f"{row['pct_full']:.1f}% | {row['pct_oracle_exact']:.1f}% |"
        )

    lines.extend(module_row(f"`{row['module']}`", row) for row in modules)

    lines.extend(
        [
            module_row("**Core Engine Subtotal**", core),
            module_row("**In-Scope v0.1.0 Subtotal (excl. #172)**", in_scope),
            module_row(f"**All {len(modules)} Modules Total**", totals),
            "",
            "## Namelist Controls & Defaults Alignment",
            "",
            "Compared against MESA `26.4.1` `.defaults` schemas, "
            f"**{s_unimp}** `&controls` keys (`{star_pct_unimp:.1f}%`) "
            f"and **{j_unimp}** `&star_job` keys (`{job_pct_unimp:.1f}%`) "
            "have no Rust field (details in "
            "[`notes/audit/defaults_diff_26_4_1.md`]"
            f"({_common.GH_BLOB}/notes/audit/defaults_diff_26_4_1.md); "
            f"{defaults_note}):",
            "",
            "| Namelist | Upstream Scalars | Matched in SPYRES | "
            "Defaults Agree | Value Mismatch | Disabled (`none`/limit) | "
            "Non-Scalar Rust | Unimplemented |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )

    for ctrl in controls:
        lines.append(
            f"| `{ctrl['namelist']}` | {ctrl['upstream_scalars']:,} | "
            f"{ctrl['matched_in_spyres']:,} | {ctrl['defaults_agree']:,} | "
            f"{ctrl['value_mismatch']:,} | {ctrl['disabled_limit_none']:,} | "
            f"{ctrl.get('skipped_unparseable_rust', 0):,} | "
            f"{ctrl['unimplemented']:,} |"
        )

    lines.extend(
        [
            "",
            "## Key Structural & Physics Gaps "
            f"(`{hh_tot['passing']} / {hh_tot['total']}` Strict Passes, "
            f"`{hh_tot['declared_gaps']}` Declared Gaps)",
            "",
            *_build_structural_status_bullets(
                modules=modules,
                in_scope=in_scope,
                hh=hh,
                hh_tot=hh_tot,
                controls=controls,
                test_gaps=test_gaps,
                bundled_loc=bundled_loc,
                plot_counts=plot_counts,
            ),
            "",
            "## Reading `port_manifest/` in Python",
            "",
            "```python",
            "from spyres.testing.harness import case_manifest",
            "from spyres.testing.inventory import port_manifest",
            "",
            "m = port_manifest.load_port_manifest_from_repo(",
            "    case_manifest.repo_root()",
            ")",
            'assert m.upstream_version == "r26.4.1"',
            "n_partial = sum(len(e.routine_map_partial) for e in m.entries)",
            'print("Routines listed as partially ported:", n_partial)',
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `docs/benchmarks/coverage-map.md`.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit status code (`0` when rendered or matching under `--check`).
    """
    return _common.run_render_cli(
        argv=argv,
        description="Render or check docs/benchmarks/coverage-map.md.",
        default_rel_output=DEFAULT_OUTPUT,
        render_fn=render_coverage_map_markdown,
        regen_cmd="python scripts/docs/render_coverage_map_page.py",
        check_ok_msg=(
            "OK: {out_path} matches port_manifest/, harness inputs, and "
            "audit defaults."
        ),
        allow_uncommitted=True,
    )


if __name__ == "__main__":
    raise SystemExit(main())
