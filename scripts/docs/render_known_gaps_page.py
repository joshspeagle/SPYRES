# SPDX-License-Identifier: GPL-3.0-or-later
"""Render or verify the public MkDocs declared-known-gaps page (`#142`, `#144`).

Builds `docs/benchmarks/known-gaps.md` deterministically from
`benchmarks/history_harness/case_manifest.toml`,
`benchmarks/history_harness/known_gaps.toml`, and
`benchmarks/history_harness/baseline_run_26_4_1.json`.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

from spyres.testing.dashboard import _collect, _render
from spyres.testing.harness import (
    _verdict_types,
    case_manifest,
    gap_markers,
    report_inventory,
    report_json,
)

try:
    import _common
except ModuleNotFoundError:  # pragma: no cover
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    import _common

GENERATED_COMMENT = _common.generated_comment(
    "scripts/docs/render_known_gaps_page.py", "#142, #144"
)
DEFAULT_OUTPUT = pathlib.Path("docs") / "benchmarks" / "known-gaps.md"

_ISSUE_FOCUS: dict[str, str] = {
    "#148": "Remove fabricated per-case extras from library crates",
    "#150": "Port upstream initial-model, `.mod`, and `.photo` restart I/O",
    "#151": "Port multi-step `relax.f90` model relaxation routines",
    "#152": "Align `evolve.rs`, Newton solver control, and retry loops",
    "#153": "Port upstream `mesh_adjust.f90` remeshing planner",
    "#154": "Align `timestep.rs` and `star` mass-change `do_adjust_mass`",
    "#155": "Align convective boundaries, overshooting, CPM, and pred. mix",
    "#156": "Port full Burgers element diffusion and radiative levitation",
    "#157": "Restore MLT/TDC controls and remove non-upstream fallbacks",
    "#158": "Align shellular rotation solver variables and Spruit-Tayler",
    "#159": "Align stellar wind schemes and rotational wind boosts",
    "#160": "Align coupled `BinarySystem` step ordering, tides, and RLOF",
    "#161": "Restore upstream EOS, opacity, network, and atm control paths",
    "#162": "Align `astero` search and chi-squared drivers",
    "#170": "Integrate bundled `GYRE` oscillation eigensolver",
    "#171": "Integrate bundled `ADIPLS` oscillation eigensolver",
}


def _md_cell(text: str) -> str:
    cleaned = re.sub(
        r"\brun_star_extras\.f90:(\d+(?:-\d+)?)\b",
        r"test_suite `run_star_extras.f90` (lines \1)",
        text,
    )
    return cleaned.replace("|", "\\|").replace("\n", " ").strip()


def _format_observed(rec: _verdict_types.CaseHarnessRecord) -> str:
    if not rec.executed:
        return "not executed in baseline"
    obs = rec.observed_termination or "error"
    return f"`{obs}` ({rec.steps} steps; {rec.run_mode})"


def _format_within_tol_line(
    within_tol_non_pass: list[_verdict_types.CaseHarnessRecord],
) -> str:
    if not within_tol_non_pass:
        return (
            "- **Within Numeric Tolerance While Governed as Gaps**: `0` cases."
        )
    items = ", ".join(
        f"`{r.suite}/{r.case}` ({_common.issue_link(r.known_gap_issue)})"
        if r.known_gap_issue
        else f"`{r.suite}/{r.case}`"
        for r in within_tol_non_pass
    )
    return (
        f"- **Within Numeric Tolerance While Governed as Gaps**: "
        f"`{len(within_tol_non_pass)}` cases ({items}) meet numeric "
        "tolerances while remaining declared gaps under active tracking issues."
    )


def render_known_gaps_markdown(repo_root: pathlib.Path) -> str:
    """Render deterministic Markdown for `docs/benchmarks/known-gaps.md`.

    Args:
        repo_root: Root directory of the `SPYRES` repository checkout.

    Returns:
        Deterministic UTF-8 Markdown document ending with a newline.
    """
    harness_dir = repo_root / "benchmarks" / "history_harness"
    manifest, gaps, records = report_inventory.build_manifest_inventory_records(
        manifest_path=harness_dir / "case_manifest.toml",
        known_gaps_path=harness_dir / "known_gaps.toml",
        baseline_json_path=harness_dir / "baseline_run_26_4_1.json",
    )
    summary = report_json.summarize_records(manifest, records, gaps)
    suites = summary["cases_by_suite"]
    hh = _collect.collect_harness_summary(repo_root)
    hh_by_suite = hh["by_suite"]
    hh_tot = _render._summarize_harness(hh_by_suite)

    no_ref_records = [
        r for r in records if r.reference_status == "no_reference_yet"
    ]
    within_tol_non_pass = [
        r
        for r in records
        if r.is_within_tolerances
        and r.termination_matches
        and r.verdict not in ("pass", "pass (history only)")
    ]
    gap_records = [
        r
        for r in records
        if r.verdict.startswith("declared gap")
        or (r.is_tolerance_pass and bool(r.known_gap_issue))
    ]

    issue_counts: collections.Counter[str] = collections.Counter()
    for rec in gap_records:
        if rec.known_gap_issue:
            issue_counts[rec.known_gap_issue] += 1

    lines: list[str] = [
        GENERATED_COMMENT,
        "# Declared Known Gaps & Baseline Trajectory Status",
        "",
        f"`SPYRES` tracks all **{summary['total_cases']}** end-to-end "
        f"`test_suite` cases of **MESA release `{manifest.mesa_release}`** "
        f"(`{suites['star']}` `star`, `{suites['binary']}` `binary`, "
        f"`{suites['astero']}` `astero`; Zenodo record "
        f"`{manifest.zenodo_record}`). An upstream case counts as passing only "
        "when unmodified release inlists run uncapped in Rust `strict` mode "
        "with MESA's step counts to upstream's own termination code without "
        "in-library case overrides or pulsation scaffolding, match MESA's "
        "full history bit-identically across every column, row, and part, "
        "match every declared artifact file (`.mod`, profiles, photos, "
        "`astero`, and extras) byte-for-byte (`--compare-artifacts`, "
        "`#1024`, `#1735`), and pass upstream's photo-restart check where "
        "defined (`--photo-restart-check`, wired into nightly campaign "
        "shards; `#873`, `#1868`, `notes/SCOPE.md`).",
        "",
        "Instead of capping steps or loosening checks to force passing runs, "
        "unfinished or diverging cases are declared in "
        "`benchmarks/history_harness/known_gaps.toml` with a linked tracking "
        "issue under `#140` (`#144`). CI fails on any undeclared failure and "
        "alerts if a declared gap starts passing so its entry can be "
        "promoted.",
        "",
        "## Suite Summary",
        "",
        "| Suite | Target Cases | Stored `26.4.1` Refs | `no_reference_yet` | "
        "Strict-Validated | Diagnostic Runs | Reach Upstream Term | "
        "Tolerance Pass | Declared Gaps | Acceptance Pass (`pass`) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | "
        "---: |",
    ]

    for suite in case_manifest.VALID_SUITES:
        st = hh_by_suite[suite]
        lines.append(
            f"| `{suite}` | {st['total']} | {st['mesa_26_4_1_ref']} | "
            f"{st['no_reference_yet']} | {st['strict_validated']} | "
            f"{st['diagnostic_runs']} | {st['reached_termination']} | "
            f"{st.get('tolerance_pass', 0)} | {st['declared_gaps']} | "
            f"{st['passing']} |"
        )

    lines.extend(
        [
            f"| **Total** | **{hh_tot['total']}** | "
            f"**{hh_tot['mesa_26_4_1_ref']}** | "
            f"**{hh_tot['no_reference_yet']}** | "
            f"**{hh_tot['strict_validated']}** | "
            f"**{hh_tot['diagnostic_runs']}** | "
            f"**{hh_tot['reached_termination']}** | "
            f"**{hh_tot.get('tolerance_pass', 0)}** | "
            f"**{hh_tot['declared_gaps']}** | "
            f"**{hh_tot['passing']}** |",
            "",
            "`Strict-Validated` counts cases whose unmodified inlists pass "
            "strict control validation (`#147`). `Diagnostic Runs` counts "
            "cases that strict validation rejects and that were rerun with "
            "the unsupported controls ignored; their numbers show where the "
            "engine stands and can never count as a pass. "
            "`Reach Upstream Term` counts runs of either kind.",
            "",
            f"- **Undeclared Failures**: `{hh_tot['undeclared_failures']}`",
            (
                "- **Unmeasured Pre-Strict Baseline Rows**: "
                f"`{hh_tot.get('unmeasured_pre_strict', 0)}` legacy rows "
                "await full-history bit-identity measurement and are excluded "
                "from acceptance pass counts."
            ),
            (
                "- **Full-History Reference Bundle Scope**: "
                "`mesa-histories-v4` captures per-stage `stage_logs/` for all "
                "12 multi-part `star` cases sharing `LOGS`, separate `LOGS_*` "
                "for `star/1M_pre_ms_to_wd` and `star/ccsn_IIp`, and 22 full "
                "53-column `tracks/` across the 5 `astero` search cases. "
                "Cases with `MESA_SKIP_OPTIONAL=t` (43 cases) record only "
                "executed non-optional stages, `star/twin_studies` uses one "
                "interleaved `LOGS/history.data`, and "
                "`star/rsp_check_2nd_crossing` is a zero-step artifact case; "
                "multi-part `star` harness runs snapshot matching per-stage "
                "`stage_logs/` while keeping final `LOGS/history.data`."
            ),
            _format_within_tol_line(within_tol_non_pass),
            "",
            "## Cases Without a Stored `26.4.1` Reference (`no_reference_yet`)",
            "",
            "Cases lacking a committed MESA `26.4.1` baseline report "
            "`no reference yet` and cannot be graded as passing or failing:",
            "",
            "| Suite | Case | Required Termination | Blocking Issue / Reason |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )

    entry_by_key = {c.key: c for c in manifest.cases}
    for rec in no_ref_records:
        entry = entry_by_key[(rec.suite, rec.case)]
        dep_notes = "; ".join(
            f"{d.issue}: {d.rationale}" for d in entry.departures
        )
        if not dep_notes and entry.scaffolding_issue:
            dep_notes = (
                f"{entry.scaffolding_issue}: awaits bundled pulsation/upstream "
                "support"
            )
        lines.append(
            f"| `{rec.suite}` | `{rec.case}` | "
            f"`{_md_cell(rec.required_termination)}` | "
            f"{_md_cell(dep_notes or 'Awaiting MESA 26.4.1 reference run')} |"
        )

    lines.extend(
        [
            "",
            "## Declared Gaps by Tracking Issue",
            "",
            "| Tracking Issue | Declared Case Count | Primary Focus |",
            "| :--- | ---: | :--- |",
        ]
    )
    for issue, count in sorted(
        issue_counts.items(),
        key=lambda kv: (-kv[1], _common.issue_sort_key(kv[0])),
    ):
        link = _common.issue_link(issue)
        desc = _ISSUE_FOCUS.get(issue, "Open #140 gap issue")
        lines.append(f"| {link} | {count} | {desc} |")

    lines.extend(
        [
            "",
            f"## Known-Gaps Registry ({len(gap_records)} Cases)",
            "",
            "| Suite | Case | Issue | Expected Term | Baseline Outcome | "
            "Mechanism |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )

    for rec in gap_records:
        issue_md = (
            _common.issue_link(rec.known_gap_issue)
            if rec.known_gap_issue
            else "none"
        )
        lines.append(
            f"| `{rec.suite}` | `{rec.case}` | {issue_md} | "
            f"`{_md_cell(rec.required_termination)}` | "
            f"{_format_observed(rec)} | "
            f"{_md_cell(rec.known_gap_reason)} |"
        )

    test_gaps, _ = gap_markers.load_declared_test_gaps(
        harness_dir / "known_gaps.toml"
    )
    if test_gaps:
        lines.extend(
            [
                "",
                f"## Declared Test-Suite Gaps (`[[test_gaps]]`, "
                f"{len(test_gaps)} Markers)",
                "",
                "Every Rust `#[ignore]` and Python `xfail`/`skip` marker in "
                "the repository is tracked bijectively in "
                "`benchmarks/history_harness/known_gaps.toml` (`#144`):",
                "",
                "| Kind | File | Test | Role | Issue | Reason |",
                "| :--- | :--- | :--- | :--- | :--- | :--- |",
            ]
        )
        for tg in test_gaps:
            lines.append(
                f"| `{tg.kind}` | `{tg.file}` | `{tg.test_name}` | "
                f"`{tg.role}` | {_common.issue_link(tg.issue)} | "
                f"{_md_cell(tg.reason)} |"
            )

    hex_summary_path = (
        repo_root / "benchmarks" / "module_hex" / "module_hex_summary.json"
    )
    if hex_summary_path.is_file():
        hex_summary = json.loads(hex_summary_path.read_text(encoding="utf-8"))
        pass_cnt = int(hex_summary.get("modules_passing_0_ulp", 0))
        probe_cnt = int(hex_summary.get("modules_with_executable_probes", 0))
        lines.extend(
            [
                "",
                "## Level-2 Module Hex Reference Gaps "
                "(`benchmarks/module_hex/`)",
                "",
                f"- **Checked vs MESA `26.4.1` `raw_bits_hex`**: "
                f"`{hex_summary.get('total_values_0_ulp', 0):,}` / "
                f"`{hex_summary.get('total_values_checked', 0):,}` outputs at "
                f"`0 ULP` across `{probe_cnt}` probed modules "
                f"(`{pass_cnt}` modules with every probed value at `0 ULP`; "
                f"`{hex_summary.get('total_exact_values_captured', 0):,}` "
                "total captured upstream values).",
                "",
                "| Module | Status | Checked / Expected | 0 ULP | Max ULP | "
                "Issue | Notes |",
                "| :--- | :--- | ---: | ---: | ---: | :--- | :--- |",
            ]
        )
        for mod_row in hex_summary.get("modules", []):
            issue_str = mod_row.get("issue")
            issue_cell = (
                _common.issue_link(str(issue_str)) if issue_str else "none"
            )
            checked_n = int(mod_row.get("checked_values", 0))
            exp_n = int(mod_row.get("expected_outputs", 0))
            zero_n = int(mod_row.get("zero_ulp_values", 0))
            lines.append(
                f"| `{mod_row['module']}` | `{mod_row['status']}` | "
                f"{checked_n:,} / {exp_n:,} | {zero_n:,} | "
                f"{int(mod_row.get('max_ulp', 0)):,} | {issue_cell} | "
                f"{_md_cell(str(mod_row.get('notes', '')))} |"
            )

    lines.extend(
        [
            "",
            "## Inspecting Known Gaps Programmatically",
            "",
            "```python",
            "from spyres.testing.harness import case_manifest",
            "",
            "manifest = case_manifest.load_case_manifest()",
            "gaps = case_manifest.load_known_gaps()",
            f"assert len(manifest.cases) == {summary['total_cases']}",
            f"assert len(gaps) == {summary['declared_known_gaps']}",
            "no_ref = [",
            "    c.case for c in manifest.cases",
            '    if c.reference_status == "no_reference_yet"',
            "]",
            'print(f"Manifest={len(manifest.cases)}, gaps={len(gaps)}, '
            'no_ref={len(no_ref)}")',
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for `docs/benchmarks/known-gaps.md`.

    Args:
        argv: Optional argument list overriding `sys.argv[1:]`.

    Returns:
        Exit status code (`0` when rendered or matching under `--check`).
    """
    return _common.run_render_cli(
        argv=argv,
        description="Render or check docs/benchmarks/known-gaps.md.",
        default_rel_output=DEFAULT_OUTPUT,
        render_fn=render_known_gaps_markdown,
        regen_cmd="python scripts/docs/render_known_gaps_page.py",
        check_ok_msg=(
            "OK: {out_path} matches known_gaps.toml and baseline data."
        ),
    )


if __name__ == "__main__":
    raise SystemExit(main())
