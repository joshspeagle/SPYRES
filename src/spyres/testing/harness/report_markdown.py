# SPDX-License-Identifier: GPL-3.0-or-later
"""Top-level Markdown case table renderer for the history harness."""

from __future__ import annotations

from typing import Any

from spyres.testing.harness import (
    _verdict_types,
    case_manifest,
    report_json,
    report_sections,
)


def render_case_table_markdown(
    manifest: case_manifest.HarnessManifest,
    records: list[_verdict_types.CaseHarnessRecord],
    *,
    summary: dict[str, Any] | None = None,
    known_gaps: dict[tuple[str, str], case_manifest.KnownGapSpec] | None = None,
    figure_links: dict[tuple[str, str], str] | None = None,
    title: str = "Upstream MESA Trajectory Case Table",
) -> str:
    """Render a deterministic Markdown table from ``records``.

    Args:
        manifest: ``HarnessManifest`` instance.
        records: Sequence of ``CaseHarnessRecord`` entries.
        summary: Optional precomputed summary dictionary.
        known_gaps: Optional ``known_gaps.toml`` mapping.
        figure_links: Optional mapping from ``(suite, case)`` to comparison
            figure link targets included as a trailing column when given.
        title: Top-level Markdown heading text.

    Returns:
        Formatted Markdown document ending with a newline.
    """
    head = (
        summary
        if summary is not None
        else report_json.summarize_records(manifest, records, known_gaps)
    )
    include_figures = figure_links is not None
    suites = head["cases_by_suite"]
    lines: list[str] = [
        report_json.GENERATED_HEADER,
        f"# {title}",
        "",
        "Generated mechanically by `spyres harness` from "
        "`benchmarks/history_harness/case_manifest.toml` and "
        "`benchmarks/history_harness/known_gaps.toml` (`#143`).",
        "",
        "## Headline Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        (
            f"| Target `v0.1.0` cases (MESA `{head['mesa_release']}`, "
            f"Zenodo `{head['zenodo_record']}`) | "
            f"{head['total_cases']} (`{suites['star']}` star, "
            f"`{suites['binary']}` binary, `{suites['astero']}` astero) |"
        ),
        (
            "| Stored MESA `26.4.1` references (`mesa_26_4_1`) | "
            f"{head['reference_mesa_26_4_1']} |"
        ),
        (
            "| Interim `0b2e6bb` references (`interim_0b2e6bb`, "
            "diagnostic only; never used for acceptance) | "
            f"{head['reference_interim_0b2e6bb']} |"
        ),
        (
            "| Cases awaiting `26.4.1` reference (`no reference yet`) | "
            f"{head['reference_none_yet']} |"
        ),
        f"| Cases selected in this table | {head['selected_cases']} |",
        f"| Cases executed in this run | {head['executed_cases']} |",
        (
            "| Cases accepted by strict control validation (`#147`) | "
            f"{head['strict_validated_cases']} "
            f"({head['strict_cases_taking_steps']} took at least one step) |"
        ),
        (
            "| Cases rejected by strict validation and rerun as diagnostic "
            "(unsupported controls ignored; never a pass) | "
            f"{head['diagnostic_cases']} "
            f"({head['diagnostic_cases_taking_steps']} took at least one "
            "step) |"
        ),
        (
            "| Strict runs reaching upstream termination | "
            f"{head['reaching_upstream_termination']} |"
        ),
        (
            "| Diagnostic runs reaching upstream termination | "
            f"{head['diagnostic_reaching_upstream_termination']} |"
        ),
        (
            "| Acceptance passes against MESA `26.4.1` "
            "(`pass`, bit-identical) | "
            f"{head['passing_mesa_26_4_1']} |"
        ),
        (
            "| Tolerance passes against MESA `26.4.1` (`tolerance pass (#NNN)`,"
            " not bit-identical) | "
            f"{head.get('tolerance_passing_mesa_26_4_1', 0)} |"
        ),
        (
            "| Unmeasured legacy rows awaiting full-history check "
            "(`unmeasured (pre-strict)`) | "
            f"{head.get('unmeasured_pre_strict', 0)} |"
        ),
        (
            "| Bit-identical full-history cases measured | "
            f"{head.get('bit_identical_mesa_26_4_1', 0)} |"
        ),
        (
            "| Interim `0b2e6bb` comparisons within manifest tolerance | "
            f"{head['interim_within_tolerance']} |"
        ),
        (
            "| Declared known gaps (`known_gaps.toml`) | "
            f"{head['declared_known_gaps']} |"
        ),
        f"| Undeclared failures | {len(head['undeclared_failures'])} |",
        "",
        "## Per-Case Status and Reference Availability",
        "",
        "`Run Mode` says which run the measured columns come from. `strict` "
        "is a run that passed strict control validation (`#147`) and "
        "executed its upstream extras logic. "
        "`diagnostic (N controls ignored)` means strict validation stopped "
        "the case on `N` unsupported controls in the first stage inlist "
        "that sets any, and the case was rerun with unsupported controls "
        "ignored. A diagnostic run did not do what the inlist asks, so its "
        "numbers show where the engine stands and can never give a `pass`. "
        "`diagnostic (extras unported: #NNN)` means the case's upstream "
        "`run_star_extras.f90` or `run_binary_extras.f90` has logic that "
        "SPYRES does not execute (`extras_status.toml`, `#148`), "
        "with `#NNN` the issue that owns the port; such a run is diagnostic "
        "for the same reason. The summary counts of strict and diagnostic "
        "runs above count control validation only, so a run with unported "
        "extras is counted there as strict. "
        "`Extras` records which extras runtime ran (`rust:<handler>`, "
        "`python:<handler>`, `none` for stock templates, or `-` when not "
        "reported). "
        "`Steps (MESA)` reports, for a single-stage case, SPYRES steps "
        "followed in parentheses by the steps spanned by the stored MESA "
        "`26.4.1` reference history (`#152`). For a case with more than one "
        "stage it reports the model number at the end of each stage, "
        "`[n1, n2, ...]`, for SPYRES followed in parentheses by MESA's "
        "(`#546`), because SPYRES's `steps` total covers every "
        "stage while `mesa_steps` (and `final_stage_steps`) covers only the "
        "final reference history; JSON reports also carry `steps_pair` and "
        "`stage_step_pairs` on that same matching scope. `Retries (MESA)` "
        "reports SPYRES retries summed over every stage followed in "
        "parentheses by the MESA `26.4.1` count over the same stages: the "
        "last reference-history row for a single-stage case, and for a case "
        "with more than one stage the sum of the retries MESA took in each "
        "stage in `mesa_stage_steps.json` (`#152`; a stage starts from "
        "`initial_number_retries = 0` unless it sets "
        "`set_initial_number_retries = .false.`, when only its increase over "
        "the previous stage's count is added). `Iters (MESA)` covers the last "
        "stage on both sides, the span of each side's history file, and "
        "reports mean "
        "Newton solver iterations per logged step with cumulative sum "
        "`[total]` for SPYRES (logged every step) followed in parentheses "
        "by MESA `26.4.1` mean iterations per logged row with `[total]` when "
        "every step was logged or `[sum/Nr]` when MESA logged `N` rows at "
        "`history_interval > 1`. `Peak RSS` reports the peak worker resident "
        "set size (`GB` in `10^6`-KiB units; `-` in normalized deterministic "
        "baselines or unexecuted cases). `num_zones Track Diff` reports the "
        "maximum along-track relative and absolute zone-count deviation "
        "`rel% (abs)` against MESA `26.4.1` (`#153`, `#152`). "
        "Full-history comparisons (`#143`) cover single-part `LOGS`, "
        "multi-directory `LOGS_*` (`star/1M_pre_ms_to_wd`, `star/ccsn_IIp`), "
        "binary `LOGS1`/`LOGS2`/`binary_history.data`, per-stage `stage_logs/` "
        "captured by the harness on the 12 multi-part `star` cases sharing "
        "`LOGS`, and all 22 full 53-column `tracks/` of the 5 `astero` search "
        "cases; optional setup stages skipped by `MESA_SKIP_OPTIONAL=t` (43 "
        "cases), interleaved multi-star `LOGS/history.data` "
        "(`star/twin_studies`), and the zero-step artifact case "
        "(`star/rsp_check_2nd_crossing`) are outside `stage_logs/`.",
        "",
        "| Suite | Case | Reference Status | Required Termination | "
        "Run Mode | Extras | Observed Term | Steps (MESA) | Retries (MESA) | "
        "Iters (MESA) | Peak RSS | num_zones Track Diff | Final Coord Diff | "
        "Max Track Diff | First Div Step | Bit-Identical | "
        "First Diff (Model / Col) | Full Max Diff | Declared Gap | Verdict |"
        + (" Figure |" if include_figures else ""),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | "
        "---: | ---: | ---: | ---: | :--- | ---: | :---: | :--- | :--- | "
        ":--- | :--- |" + (" :--- |" if include_figures else ""),
    ]

    for rec in records:
        obs_term = (
            f"`{rec.observed_termination}`" if rec.observed_termination else "-"
        )
        first_div = (
            str(rec.comparison.first_diverging_step)
            if rec.comparison is not None
            and rec.comparison.first_diverging_step is not None
            else "-"
        )
        gap_str = rec.known_gap_issue if rec.known_gap_issue else "-"
        fig_cell = ""
        if include_figures:
            assert figure_links is not None
            fig_target = figure_links.get((rec.suite, rec.case))
            fig_cell = f" [compare]({fig_target}) |" if fig_target else " - |"
        lines.append(
            f"| `{rec.suite}` | `{rec.case}` | `{rec.reference_status}` | "
            f"`{rec.required_termination}` | {rec.run_mode} | "
            f"{report_sections._fmt_extras(rec)} | {obs_term} | "
            f"{report_sections._fmt_steps_pair(rec)} | "
            f"{report_sections._fmt_retries_pair(rec)} | "
            f"{report_sections._fmt_iters_pair(rec)} | "
            f"{report_sections._fmt_peak_rss(rec)} | "
            f"{report_sections._fmt_num_zones_diff(rec)} | "
            f"{report_sections._fmt_final_age_diff(rec)} | "
            f"{report_sections._fmt_max_dev(rec)} | "
            f"{first_div} | {report_sections._fmt_bit_identical(rec)} | "
            f"{report_sections._fmt_first_diff(rec)} | "
            f"{report_sections._fmt_full_max_diff(rec)} | "
            f"{gap_str} | {rec.verdict} |"
            f"{fig_cell}"
        )

    lines.extend(
        report_sections._render_convective_core_section(manifest, records)
    )
    lines.extend(report_sections._render_mass_loss_section(records))
    lines.extend(report_sections._render_search_track_section(records))
    lines.extend(report_sections._render_energy_conservation_section(records))
    lines.extend(report_sections._render_stage_step_section(records))
    lines.extend(report_sections._render_stage_counter_section(records))
    lines.extend(report_sections._render_photo_restart_section(records))
    lines.extend(report_sections._render_time_budget_section(records))
    lines.extend(report_sections._render_full_history_diff_section(records))
    lines.extend(report_sections._render_declared_artifacts_section(records))
    lines.append("")
    return "\n".join(lines)


def render_photo_restart_markdown(
    manifest: case_manifest.HarnessManifest,
    records: list[_verdict_types.CaseHarnessRecord],
    *,
    summary: dict[str, Any] | None = None,
    title: str = "Upstream MESA Photo-Restart Check",
) -> str:
    """Render an isolated Markdown report for ``--photo-restart-only`` runs."""
    head = (
        summary
        if summary is not None
        else report_json.summarize_records(manifest, records)
    )
    pr_sum = head.get("photo_restart_summary") or {
        "total": 0,
        "checked": 0,
        "passed": 0,
        "failed": 0,
        "diagnostic": 0,
        "no_reference_yet": 0,
        "not_restarted_upstream": 0,
        "unknown": 0,
        "unsupported": 0,
    }
    lines: list[str] = [
        report_json.GENERATED_HEADER,
        f"# {title}",
        "",
        "Isolated `--photo-restart-only` run against MESA "
        f"`{head['mesa_release']}` reference photos. Main trajectory verdicts "
        "and baseline regressions are not evaluated or modified in this mode.",
        "",
        "## Photo-Restart Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Selected cases | {head['selected_cases']} |",
        f"| Restarted cases checked | {pr_sum['checked']} |",
        f"| Passed (`pass`) | {pr_sum['passed']} |",
        f"| Failed (`fail`) | {pr_sum['failed']} |",
        (
            "| Diagnostic (`diagnostic (N controls ignored)`) | "
            f"{pr_sum['diagnostic']} |"
        ),
        (
            "| Awaiting reference (`no reference yet`) | "
            f"{pr_sum['no_reference_yet']} |"
        ),
        f"| Not restarted upstream | {pr_sum['not_restarted_upstream']} |",
        (
            "| Unknown / unsupported | "
            f"{pr_sum['unknown'] + pr_sum['unsupported']} |"
        ),
        (
            "| Interim v1 heuristic (`#1756`) | "
            f"{pr_sum.get('interim_v1_heuristic', 0)} |"
        ),
        (
            "| Disallowed fallback failures | "
            f"{pr_sum.get('fallback_failures', 0)} |"
        ),
    ]
    by_rule = pr_sum.get("by_selection_rule") or {}
    if by_rule:
        rules_desc = ", ".join(
            f"`{k}` ({v})" for k, v in sorted(by_rule.items())
        )
        lines.extend(["", f"Selection rules: {rules_desc}."])
    section = report_sections._render_photo_restart_section(records)
    if section:
        lines.extend(section)
    lines.append("")
    return "\n".join(lines)
