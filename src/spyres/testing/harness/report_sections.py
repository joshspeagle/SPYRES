# SPDX-License-Identifier: GPL-3.0-or-later
"""Markdown section renderers and scalar formatters for case reports."""

from __future__ import annotations

import functools
import math
from typing import Any

from spyres.testing.compare import declared_artifacts, history_types
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import (
    _reference_paths,
    _verdict_types,
    case_manifest,
    photo_restart,
    stage_steps,
    testhub_counters,
)

CONVECTIVE_CORE_FOCUS_CASES: frozenset[tuple[str, str]] = frozenset(
    {
        ("star", "hb_2M"),
        ("star", "16M_predictive_mix"),
        ("star", "16M_conv_premix"),
        ("star", "conv_core_cpm"),
        ("star", "semiconvection"),
        ("star", "1M_thermohaline"),
        ("star", "extended_convective_penetration"),
    }
)


MASS_LOSS_FOCUS_CASES: frozenset[tuple[str, str]] = frozenset(
    {
        ("star", "hot_cool_wind"),
        ("star", "high_mass"),
        ("star", "wd_nova_burst"),
        ("binary", "double_bh"),
    }
)


_STAR_MDOT_CANDIDATES: tuple[str, ...] = ("star_mdot", "log_abs_mdot")


_BINARY_MDOT_CANDIDATES: tuple[str, ...] = (
    "lg_mstar_dot_1",
    "lg_wind_mdot_1",
    "lg_mtransfer_rate",
)


def _find_track_dev(
    rec: _verdict_types.CaseHarnessRecord,
    col: str,
) -> history_types.TrackDeviation | None:
    if rec.comparison is None:
        return None
    for d in rec.comparison.track_deviations:
        if d.column == col:
            return d
    return None


def _fmt_signed_sci(val: float | None) -> str:
    if val is None:
        return "-"
    if not math.isfinite(val):
        return "non-finite"
    return f"{val:+.3e}"


def _fmt_abs_sci(val: float | None) -> str:
    if val is None:
        return "-"
    if not math.isfinite(val):
        return "non-finite"
    return f"{val:.3e}"


def _fmt_stage_list(stages: tuple[int, ...]) -> str:
    return "[" + ", ".join(str(n) for n in stages) + "]"


def stage_step_pairs(
    run: tuple[int, ...],
    mesa: tuple[int, ...],
) -> list[dict[str, int | None]]:
    """Pair SPYRES and MESA per-stage end model numbers by stage index.

    Args:
        run: SPYRES's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        One mapping per stage slot with 1-based ``stage``, ``spyres``,
        ``mesa``, and ``delta`` (``spyres - mesa`` when both are present).
    """
    n = max(len(run), len(mesa))
    pairs: list[dict[str, int | None]] = []
    for idx in range(n):
        f_val = run[idx] if idx < len(run) else None
        m_val = mesa[idx] if idx < len(mesa) else None
        delta = (
            f_val - m_val if f_val is not None and m_val is not None else None
        )
        pairs.append(
            {
                "stage": idx + 1,
                "spyres": f_val,
                "mesa": m_val,
                "delta": delta,
            }
        )
    return pairs


def _fmt_steps_pair(rec: _verdict_types.CaseHarnessRecord) -> str:
    """Format the `Steps (MESA)` cell with the same quantity on both sides.

    `rec.steps` is SPYRES's step total over every stage, while
    `rec.mesa_steps` spans only the stored reference history, which is the
    last stage. They agree for a single stage. When either side has more
    than one stage, the cell instead pairs the model number at the end of
    each stage, the counts a pass must match (`#546`).
    """
    if (
        len(rec.stage_steps) > 1
        or len(rec.mesa_stage_steps) > 1
        or rec.stages_total > 1
    ):
        f_stages = (
            _fmt_stage_list(rec.stage_steps)
            if rec.executed and rec.stage_steps
            else "-"
        )
        m_stages = (
            _fmt_stage_list(rec.mesa_stage_steps)
            if rec.mesa_stage_steps
            else "-"
        )
        if f_stages == "-" and m_stages == "-":
            return "-"
        return f"{f_stages} ({m_stages})"
    f_str = str(rec.steps) if rec.executed else "-"
    m_str = str(rec.mesa_steps) if rec.mesa_steps is not None else "-"
    if f_str == "-" and m_str == "-":
        return "-"
    return f"{f_str} ({m_str})"


@functools.cache
def _mesa_stage_retries_table() -> dict[tuple[str, str], tuple[int, ...]]:
    return stage_steps.load_mesa_stage_retries()


def _fmt_retries_pair(rec: _verdict_types.CaseHarnessRecord) -> str:
    """Format the `Retries (MESA)` cell as all-stage totals on both sides.

    `rec.retries` sums the retries of every SPYRES stage, while
    `rec.mesa_retries` is `num_retries` in the last row of the reference
    history, the last stage only. For a case with more than one MESA stage
    the MESA side is instead the sum of the retries MESA took within each
    stage (`stage_steps.load_mesa_stage_retries`). A stage starts the count
    at `initial_number_retries = 0` when `set_initial_number_retries` is
    true, the default (`star/job/run_star_support.f90:2009-2012`); a stage
    that sets it false carries on the previous stage's count, so only its
    increase over that count is added.
    """
    f_str = str(rec.retries) if rec.executed else "-"
    m_str = str(rec.mesa_retries) if rec.mesa_retries is not None else "-"
    if len(rec.mesa_stage_steps) > 1:
        per_stage = _mesa_stage_retries_table().get((rec.suite, rec.case))
        m_str = str(sum(per_stage)) if per_stage is not None else "-"
    if f_str == "-" and m_str == "-":
        return "-"
    return f"{f_str} ({m_str})"


def _fmt_iters_pair(rec: _verdict_types.CaseHarnessRecord) -> str:
    f_str = (
        f"{rec.mean_iters:.1f} [{rec.iters}]"
        if rec.executed and rec.iters is not None and rec.mean_iters is not None
        else "-"
    )
    if rec.mesa_iters is not None and rec.mesa_mean_iters is not None:
        if rec.mesa_steps is not None and rec.mesa_iters_rows == rec.mesa_steps:
            m_str = f"{rec.mesa_mean_iters:.1f} [{rec.mesa_iters}]"
        else:
            m_str = (
                f"{rec.mesa_mean_iters:.1f} "
                f"[{rec.mesa_iters}/{rec.mesa_iters_rows}r]"
            )
    else:
        m_str = "-"
    if f_str == "-" and m_str == "-":
        return "-"
    return f"{f_str} ({m_str})"


def _fmt_extras(rec: _verdict_types.CaseHarnessRecord) -> str:
    if not rec.extras_language:
        return "-"
    if rec.extras_language == "none":
        return "none"
    if rec.extras_handler:
        return f"`{rec.extras_language}:{rec.extras_handler}`"
    return f"`{rec.extras_language}`"


def _fmt_peak_rss(rec: _verdict_types.CaseHarnessRecord) -> str:
    if (
        not rec.executed
        or not math.isfinite(rec.peak_rss_gb)
        or rec.peak_rss_gb <= 0.0
    ):
        return "-"
    return f"{rec.peak_rss_gb:.2f} GB"


def _fmt_num_zones_diff(rec: _verdict_types.CaseHarnessRecord) -> str:
    dev = _find_track_dev(rec, "num_zones")
    if dev is not None:
        if not math.isfinite(dev.max_abs_diff):
            return "non-finite"
        abs_i = round(dev.max_abs_diff)
        if dev.max_rel_diff is not None and math.isfinite(dev.max_rel_diff):
            return f"{100.0 * dev.max_rel_diff:.2f}% ({abs_i})"
        return str(abs_i)
    if rec.comparison is not None and "num_zones" in rec.comparison.final_diffs:
        f_abs = rec.comparison.final_diffs["num_zones"]
        if not math.isfinite(f_abs):
            return "non-finite"
        if (
            rec.comparison.ref_span == 0.0
            and "rel_num_zones" in rec.comparison.final_diffs
        ):
            f_rel = rec.comparison.final_diffs["rel_num_zones"]
            if math.isfinite(f_rel):
                return f"{100.0 * abs(f_rel):.2f}% ({round(abs(f_abs))})"
        return f"final {round(f_abs):+d}"
    return "-"


def _fmt_max_dev(rec: _verdict_types.CaseHarnessRecord) -> str:
    return _fmt_comparison_max_dev(rec.comparison)


def _fmt_comparison_max_dev(
    comp: history_types.HistoryComparison | None,
) -> str:
    if comp is None or not comp.track_deviations:
        return "-"
    non_zone = [d for d in comp.track_deviations if d.column != "num_zones"]
    base_pool = non_zone if non_zone else list(comp.track_deviations)
    constrained = [d for d in base_pool if d.tolerance is not None]
    pool = constrained if constrained else base_pool
    worst = max(
        pool,
        key=lambda d: (
            float("inf") if math.isnan(d.max_abs_diff) else d.max_abs_diff
        ),
    )
    if not math.isfinite(worst.max_abs_diff):
        return f"`{worst.column}`: non-finite"
    return f"`{worst.column}`: {worst.max_abs_diff:.3e}"


def _render_convective_core_section(
    manifest: case_manifest.HarnessManifest,
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render mechanical ``mass_conv_core`` along-track comparisons (#155)."""
    by_key = manifest.by_key()
    selected = [
        rec
        for rec in records
        if (rec.suite, rec.case) in CONVECTIVE_CORE_FOCUS_CASES
        or "mass_conv_core" in by_key[(rec.suite, rec.case)].track_tolerances
        or "mass_conv_core" in by_key[(rec.suite, rec.case)].final_tolerances
    ]
    if not selected:
        return []
    out: list[str] = [
        "",
        "## Convective-Core Track Comparisons (`mass_conv_core`, `#155`)",
        "",
        "Generated mechanically from `baseline_run_26_4_1.json` / harness "
        "comparisons against MESA `26.4.1` stored reference histories. "
        "`mass_conv_core` values are in solar masses (`Msun`).",
        "",
        "| Suite | Case | Run Mode | Observed Term | Steps (MESA) | "
        "Final Coord Diff | `mass_conv_core` Final Diff (Msun) | "
        "`mass_conv_core` Max Track Diff (Msun) | "
        "`mass_conv_core` Median Track Diff (Msun) | Declared Gap |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | "
        ":--- |",
    ]
    for rec in selected:
        obs_term = (
            f"`{rec.observed_termination}`" if rec.observed_termination else "-"
        )
        gap_str = rec.known_gap_issue if rec.known_gap_issue else "-"
        f_diff = (
            rec.comparison.final_diffs.get("mass_conv_core")
            if rec.comparison is not None
            else None
        )
        t_dev = _find_track_dev(rec, "mass_conv_core")
        out.append(
            f"| `{rec.suite}` | `{rec.case}` | {rec.run_mode} | {obs_term} | "
            f"{_fmt_steps_pair(rec)} | {_fmt_final_age_diff(rec)} | "
            f"{_fmt_signed_sci(f_diff)} | "
            f"{_fmt_abs_sci(t_dev.max_abs_diff if t_dev else None)} | "
            f"{_fmt_abs_sci(t_dev.median_abs_diff if t_dev else None)} | "
            f"{gap_str} |"
        )
    return out


def _pick_mass_loss_columns(
    rec: _verdict_types.CaseHarnessRecord,
) -> tuple[str, str]:
    mass_col = "star_1_mass" if rec.suite == "binary" else "star_mass"
    candidates = (
        _BINARY_MDOT_CANDIDATES
        if rec.suite == "binary"
        else _STAR_MDOT_CANDIDATES
    )
    if rec.comparison is not None:
        dev_cols = {d.column for d in rec.comparison.track_deviations}
        fin_cols = set(rec.comparison.final_diffs)
        for cand in candidates:
            if cand in dev_cols or cand in fin_cols:
                return mass_col, cand
    return mass_col, candidates[0]


def _has_active_mass_loss_diff(rec: _verdict_types.CaseHarnessRecord) -> bool:
    if not rec.executed or rec.comparison is None:
        return False
    mass_col, mdot_col = _pick_mass_loss_columns(rec)
    m_dev = _find_track_dev(rec, mass_col)
    if (
        m_dev is not None
        and math.isfinite(m_dev.max_abs_diff)
        and m_dev.max_abs_diff > 1.0e-12
    ):
        return True
    md_dev = _find_track_dev(rec, mdot_col)
    return bool(
        md_dev is not None
        and math.isfinite(md_dev.max_abs_diff)
        and md_dev.max_abs_diff > 1.0e-12
    )


def _render_search_track_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render per-track ``astero`` search comparisons (``#430``)."""
    selected = [
        rec
        for rec in records
        if rec.suite == "astero"
        and any(k.startswith("track_") for k in rec.component_comparisons)
    ]
    if not selected:
        return []
    out: list[str] = [
        "",
        "## Astero Search Track Comparisons (`#430`)",
        "",
        "MESA's `astero` search evolves one track per objective evaluation "
        "and keeps only the last one in `LOGS/history.data`, so each "
        "SPYRES track is compared with the MESA `26.4.1` track of the same "
        "number. `prefix` marks the last track of an unfinished run, "
        "compared with the MESA track up to the same `star_age`. A case "
        "passes only when it ran as many tracks as MESA, reached upstream's "
        "termination, and every track is within the manifest tolerances.",
        "",
        "| Suite | Case | Track | Kind | Rows (MESA) | First Div Step | "
        "Max Track Diff | Within Tol |",
        "| :--- | :--- | ---: | :--- | ---: | ---: | :--- | :--- |",
    ]
    for rec in selected:
        for key in sorted(rec.component_comparisons):
            if not key.startswith("track_"):
                continue
            comp = rec.component_comparisons[key]
            is_prefix = key.endswith(_reference_paths.TRACK_PREFIX_SUFFIX)
            track_no = int(key.split("_")[1])
            first_div = (
                str(comp.first_diverging_step)
                if comp.first_diverging_step is not None
                else "-"
            )
            within = (
                "yes"
                if comp.within_final_tolerances and comp.within_track_tolerances
                else "no"
            )
            out.append(
                f"| `{rec.suite}` | `{rec.case}` | {track_no} | "
                f"{'prefix' if is_prefix else 'full'} | "
                f"{comp.run_rows} ({comp.ref_rows}) | {first_div} | "
                f"{_fmt_comparison_max_dev(comp)} | {within} |"
            )
    return out


def _render_mass_loss_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render mechanical ``star_mass`` and ``mdot`` track comparisons (#159)."""
    selected = [
        rec
        for rec in records
        if (rec.suite, rec.case) in MASS_LOSS_FOCUS_CASES
        or _has_active_mass_loss_diff(rec)
    ]
    if not selected:
        return []
    out: list[str] = [
        "",
        "## Mass-Loss Track Comparisons (`star_mass` and `mdot`, `#159`)",
        "",
        "Generated mechanically from `baseline_run_26_4_1.json` / harness "
        "comparisons against MESA `26.4.1` reference histories (supplemented "
        "with `log_abs_mdot` / `star_mdot` from cached `mesa-histories-v1` "
        "runs when present). Mass differences are in `Msun`; `log_abs_mdot` "
        "and `lg_mstar_dot_1` differences are in `dex` of "
        "`|Mdot| / (Msun yr^-1)`.",
        "",
        "| Suite | Case | Run Mode | Observed Term | Steps (MESA) | "
        "Mass Col | Mass Final Diff (Msun) | Mass Max Track Diff (Msun) | "
        "mdot Col | mdot Final Diff | mdot Max Track Diff | "
        "mdot Median Track Diff | Declared Gap |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | :--- | "
        "---: | ---: | ---: | :--- |",
    ]
    for rec in selected:
        obs_term = (
            f"`{rec.observed_termination}`" if rec.observed_termination else "-"
        )
        gap_str = rec.known_gap_issue if rec.known_gap_issue else "-"
        mass_col, mdot_col = _pick_mass_loss_columns(rec)
        m_fin = (
            rec.comparison.final_diffs.get(mass_col)
            if rec.comparison is not None
            else None
        )
        m_dev = _find_track_dev(rec, mass_col)
        md_fin = (
            rec.comparison.final_diffs.get(mdot_col)
            if rec.comparison is not None
            else None
        )
        md_dev = _find_track_dev(rec, mdot_col)
        md_label = (
            f"`{mdot_col}`"
            if (md_fin is not None or md_dev is not None)
            else "-"
        )
        out.append(
            f"| `{rec.suite}` | `{rec.case}` | {rec.run_mode} | {obs_term} | "
            f"{_fmt_steps_pair(rec)} | `{mass_col}` | "
            f"{_fmt_signed_sci(m_fin)} | "
            f"{_fmt_abs_sci(m_dev.max_abs_diff if m_dev else None)} | "
            f"{md_label} | {_fmt_signed_sci(md_fin)} | "
            f"{_fmt_abs_sci(md_dev.max_abs_diff if md_dev else None)} | "
            f"{_fmt_abs_sci(md_dev.median_abs_diff if md_dev else None)} | "
            f"{gap_str} |"
        )
    return out


def _pick_energy_error_column(
    rec: _verdict_types.CaseHarnessRecord,
) -> tuple[history_types.HistoryComparison, str] | None:
    if rec.comparison is None:
        return None
    comp = rec.comparison
    dev_cols = {d.column for d in comp.track_deviations}
    for cand in history_types.ENERGY_ERROR_COLUMNS:
        if (
            cand in comp.final_run_values
            or cand in comp.final_ref_values
            or cand in comp.final_diffs
            or cand in dev_cols
        ):
            return comp, cand
    return None


def _fmt_energy_metric(val: float | None, *, is_log: bool) -> str:
    if is_log:
        if val is None:
            return "-"
        if not math.isfinite(val):
            return "non-finite"
        return f"{val:.3f}"
    return _fmt_signed_sci(val)


def _render_energy_conservation_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render mechanical ``log_rel_run_E_err`` comparisons (#151)."""
    selected: list[
        tuple[
            _verdict_types.CaseHarnessRecord,
            history_types.HistoryComparison,
            str,
        ]
    ] = []
    for rec in records:
        picked = _pick_energy_error_column(rec)
        if picked is not None:
            comp, col = picked
            selected.append((rec, comp, col))
    if not selected:
        return []
    out: list[str] = [
        "",
        "## Energy Conservation Track Comparisons "
        "(`log_rel_run_E_err`, `#151`)",
        "",
        "Generated mechanically from `baseline_run_26_4_1.json` / harness "
        "comparisons against MESA `26.4.1` reference histories (`#151`). "
        "`log_rel_run_E_err` values are `log10(|cumulative_energy_error / "
        "total_energy_end|)` in `dex`.",
        "",
        "| Suite | Case | Run Mode | Observed Term | Steps (MESA) | "
        "Col | SPYRES Final | MESA 26.4.1 Final | Final Diff | "
        "Max Track Diff | Median Track Diff | Declared Gap |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | ---: | ---: | ---: | "
        "---: | ---: | :--- |",
    ]
    for rec, comp, col in selected:
        obs_term = (
            f"`{rec.observed_termination}`" if rec.observed_termination else "-"
        )
        gap_str = rec.known_gap_issue if rec.known_gap_issue else "-"
        is_log = col.startswith("log_")
        run_fin = comp.final_run_values.get(col)
        ref_fin = comp.final_ref_values.get(col)
        fin_diff = comp.final_diffs.get(col)
        dev = _find_track_dev(rec, col)
        out.append(
            f"| `{rec.suite}` | `{rec.case}` | {rec.run_mode} | {obs_term} | "
            f"{_fmt_steps_pair(rec)} | `{col}` | "
            f"{_fmt_energy_metric(run_fin, is_log=is_log)} | "
            f"{_fmt_energy_metric(ref_fin, is_log=is_log)} | "
            f"{_fmt_signed_sci(fin_diff)} | "
            f"{_fmt_abs_sci(dev.max_abs_diff if dev else None)} | "
            f"{_fmt_abs_sci(dev.median_abs_diff if dev else None)} | "
            f"{gap_str} |"
        )
    return out


def _fmt_final_age_diff(rec: _verdict_types.CaseHarnessRecord) -> str:
    if rec.comparison is None:
        return "-"
    xcol = rec.comparison.independent_var
    rel_key = f"rel_{xcol}"
    if rel_key in rec.comparison.final_diffs:
        val = rec.comparison.final_diffs[rel_key]
        if not math.isfinite(val):
            return "non-finite"
        return f"{100.0 * val:+.2f}%"
    if xcol in rec.comparison.final_diffs:
        val = rec.comparison.final_diffs[xcol]
        if not math.isfinite(val):
            return "non-finite"
        return f"{val:+.3e}"
    return "-"


def _render_stage_step_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render the cases whose stage step counts differ from MESA's.

    The section appears only when a run reported per-stage step counts. A
    passing case in it is a warning, not a change of verdict (``#554``). Each
    stage is ``SPYRES / MESA`` as the model number reached at the end of the
    stage.
    """
    rows = [r for r in records if r.step_count_differs]
    if not rows:
        return []
    lines = [
        "",
        "## Step counts that differ from MESA",
        "",
        "Model number at the end of each stage, SPYRES / MESA. A `pass` in "
        "this list is a warning: the trajectory is within tolerance but "
        "takes other steps than MESA.",
        "",
        "| Suite | Case | Verdict | Stages (SPYRES / MESA) |",
        "| :-- | :-- | :-- | :-- |",
    ]
    for r in rows:
        stages = ", ".join(
            f"{d.run} / {d.mesa if d.mesa is not None else '-'}"
            for d in r.stage_step_deltas
        )
        warn = (
            " (warning)" if r.verdict in ("pass", "pass (history only)") else ""
        )
        lines.append(
            f"| `{r.suite}` | `{r.case}` | {r.verdict}{warn} | {stages} |"
        )
    return lines


def _fmt_counter_pair(ours: int | None, theirs: Any) -> str:
    """Return ``SPYRES / MESA`` for one counter, ``-`` for a missing side."""
    left = "-" if ours is None else str(ours)
    right = "-" if theirs is None else str(theirs)
    mark = (
        " (differs)"
        if ours is not None and theirs is not None and ours != theirs
        else ""
    )
    return f"{left} / {right}{mark}"


def _render_stage_counter_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render SPYRES's per-stage counters beside MESA's ``testhub.yml``.

    The section appears only when a run reported stage counters (``star``
    cases). The shared counters have the same definition on both sides;
    the MESA-only counters are shown from MESA's block alone
    (:mod:`spyres.testing.harness.testhub_counters`).
    """
    rows = [r for r in records if r.executed and r.stage_counters]
    if not rows:
        return []
    shared = testhub_counters.SHARED_COUNTERS
    only = testhub_counters.MESA_ONLY_COUNTERS
    lines = [
        "",
        "## Per-stage counters beside MESA's `testhub.yml`",
        "",
        "One row per stage SPYRES ran, paired with MESA `26.4.1`'s "
        "`testhub.yml` block of the same inlist "
        "(`mesa_testhub_26_4_1.json`, `#1279`). "
        + ", ".join(f"`{n}`" for n in shared)
        + " are SPYRES / MESA with the same definition (`RSP` stages "
        "report no SPYRES `solver_calls_made`). "
        + ", ".join(f"`{n}`" for n in only)
        + " are MESA's alone: SPYRES keeps no counter with their "
        "definition (`spyres.testing.harness.testhub_counters`).",
        "",
        "| Suite | Case | Inlist | "
        + " | ".join(f"`{n}`" for n in shared)
        + " | MESA "
        + " | MESA ".join(f"`{n}`" for n in only)
        + " |",
        "| :-- | :-- | :-- | "
        + " | ".join("--:" for _ in shared + only)
        + " |",
    ]
    for r in rows:
        for pair in r.stage_counter_pairs:
            mesa = pair.mesa or {}
            cells = [
                _fmt_counter_pair(getattr(pair.run, n), mesa.get(n))
                for n in shared
            ]
            cells += [
                "-" if mesa.get(n) is None else str(mesa[n]) for n in only
            ]
            inlist = f"`{pair.run.inlist}`"
            if pair.note:
                inlist += f" ({pair.note})"
            lines.append(
                f"| `{r.suite}` | `{r.case}` | {inlist} | "
                + " | ".join(cells)
                + " |"
            )
    return lines


def _render_photo_restart_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render the photo-restart check of each case, when it was asked for."""
    rows = [r for r in records if r.photo_restart is not None]
    if not rows:
        return []
    lines = [
        "",
        "## Photo-restart check (`--photo-restart-check`)",
        "",
        "Upstream restarts a case from the photo named by the fourth "
        "`do_one` argument of `do1_test_source` and requires the final "
        "model to match the uninterrupted run's byte for byte "
        "(`each_test_run`, `check_restart`).",
        "",
        f"Selection policy: {photo_restart.INTERIM_V1_NOTE}",
        "",
        "| Suite | Case | Upstream photo | Selection rule | "
        "Interim v1 | Photo model | Remaining rows | Status | Time (s) | "
        "Reason |",
        "| :-- | :-- | :-- | :-- | :-- | --: | --: | :-- | --: | :-- |",
    ]
    for r in rows:
        chk = r.photo_restart
        assert chk is not None
        mnum = (
            str(chk.photo_model_number)
            if chk.photo_model_number is not None
            else "-"
        )
        rem = str(chk.remaining_rows) if chk.remaining_rows is not None else "-"
        dt = f"{chk.elapsed_sec:.2f}" if chk.elapsed_sec is not None else "-"
        src = chk.photo_source or "-"
        meta = chk.photo_selection_meta or {}
        is_interim = bool(
            meta.get("interim_v1_heuristic")
            or src.startswith(("v1_interim:", "fallback:"))
        )
        interim_flag = "yes (`#1756`)" if is_interim else "no"
        lines.append(
            f"| `{r.suite}` | `{r.case}` | `{chk.photo or '-'}` | "
            f"`{src}` | {interim_flag} | {mnum} | {rem} | {chk.status} | "
            f"{dt} | {chk.reason or '-'} |"
        )
    return lines


def _render_time_budget_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render the wall time per step of the runs cut off by their budget.

    The section appears only for rows that carry a measured wall time, so a
    normalized deterministic baseline (wall time zeroed) renders without it.
    A slow runner shows as a large time per step.
    """
    rows = [
        r
        for r in records
        if r.executed and r.run_status == "timeout" and r.wall_time_sec > 0.0
    ]
    if not rows:
        return []
    lines = [
        "",
        "## Runs cut off by the time budget",
        "",
        "Wall time divided by the steps of the history written when the run "
        "was cut off. `Stage` is the stage the run ended in, when known.",
        "",
        "| Suite | Case | Steps | Wall (s) | Wall per step (s) | Stage |",
        "| :-- | :-- | --: | --: | --: | :-- |",
    ]
    for r in rows:
        per = f"{r.wall_time_sec / r.steps:.2f}" if r.steps > 0 else "-"
        stage = (
            f"{r.stage_reached} of {r.stages_total}"
            if r.stages_total > 1 and r.stage_reached is not None
            else "-"
        )
        lines.append(
            f"| `{r.suite}` | `{r.case}` | {r.steps} | "
            f"{r.wall_time_sec:.0f} | {per} | {stage} |"
        )
    return lines


def _fmt_bit_identical(rec: _verdict_types.CaseHarnessRecord) -> str:
    if rec.bit_identical is True:
        return "yes"
    if rec.bit_identical is False:
        return "no"
    if rec.executed and rec.reference_status in (
        "mesa_26_4_1",
        "mesa_26_4_1_artifact",
    ):
        return "unmeasured"
    return "-"


def _fmt_first_diff(rec: _verdict_types.CaseHarnessRecord) -> str:
    diff = rec.first_diff
    if diff is None:
        if (
            rec.reference_status == "mesa_26_4_1_artifact"
            and rec.artifact_comparison is not None
            and not rec.artifact_comparison.byte_identical
        ):
            if rec.artifact_comparison.first_failure is not None:
                return f"`{rec.artifact_comparison.first_failure.label}`"
            return "bytes differ"
        return "-"
    if diff.model_number is not None:
        loc = f"m{diff.model_number}"
    elif diff.kind == "header_mismatch":
        loc = "header"
    elif diff.row_index >= 0:
        loc = f"row {diff.row_index}"
    else:
        loc = ""
    col = diff.column or diff.kind
    multi = (
        rec.full_comparison is not None and len(rec.full_comparison.parts) > 1
    )
    prefix = f"{diff.part}: " if multi else ""
    detail = f"{loc} {col}".strip()
    return f"`{prefix}{detail}`"


def _sorted_full_diff_cols(
    fc: _hist_types.FullHistoryComparison,
) -> list[str]:
    def _sort_key(col: str) -> tuple[int, float, float, str]:
        rel_v = fc.max_rel_diff_per_col.get(col)
        abs_v = fc.max_abs_diff_per_col.get(col, 0.0)
        rel_bad = rel_v is None or not math.isfinite(rel_v)
        abs_bad = not math.isfinite(abs_v)
        return (
            0 if rel_bad else 1,
            -(abs_v if not abs_bad else 0.0),
            -(rel_v if rel_v is not None and not rel_bad else 0.0),
            col,
        )

    return sorted(fc.differing_columns, key=_sort_key)


def _fmt_col_diff_brief(fc: _hist_types.FullHistoryComparison, col: str) -> str:
    rel_v = fc.max_rel_diff_per_col.get(col)
    abs_v = fc.max_abs_diff_per_col.get(col)
    if rel_v is not None:
        return f"rel {_fmt_abs_sci(rel_v)}"
    return f"abs {_fmt_abs_sci(abs_v)}"


def _fmt_full_max_diff(rec: _verdict_types.CaseHarnessRecord) -> str:
    fc = rec.full_comparison
    if fc is None:
        return "-"
    if fc.bit_identical:
        return "0"
    cols = _sorted_full_diff_cols(fc)
    if not cols:
        return fc.first_diff.kind if fc.first_diff is not None else "-"
    top = cols[0]
    brief = _fmt_col_diff_brief(fc, top)
    if len(cols) > 1:
        return f"`{top}`: {brief} (+{len(cols) - 1} more)"
    return f"`{top}`: {brief}"


def _render_full_history_diff_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render first-diff and per-column max diffs for non-identical cases."""
    rows = [
        r
        for r in records
        if r.full_comparison is not None
        and (r.full_comparison.differing_columns or r.first_diff is not None)
    ]
    if not rows:
        return []
    lines = [
        "",
        "## Full-History First Divergence and Per-Column Max Diffs",
        "",
        "| Suite | Case | Verdict | First Diff | Cols Identical | "
        "Per-Column Max Diffs (rel / abs / ulp) |",
        "| :--- | :--- | :--- | :--- | ---: | :--- |",
    ]
    for r in rows:
        fc = r.full_comparison
        assert fc is not None
        col_parts: list[str] = []
        for col in _sorted_full_diff_cols(fc):
            rel_s = _fmt_abs_sci(fc.max_rel_diff_per_col.get(col))
            abs_s = _fmt_abs_sci(fc.max_abs_diff_per_col.get(col))
            ulp_v = fc.max_ulp_diff_per_col.get(col)
            ulp_s = str(ulp_v) if ulp_v is not None else "n/a"
            col_parts.append(f"`{col}` (rel={rel_s}, abs={abs_s}, ulp={ulp_s})")
        cols_cell = "; ".join(col_parts) if col_parts else "-"
        lines.append(
            f"| `{r.suite}` | `{r.case}` | {r.verdict} | "
            f"{_fmt_first_diff(r)} | {fc.identical_cols}/{fc.total_ref_cols} | "
            f"{cols_cell} |"
        )
    return lines


def _render_declared_artifacts_section(
    records: list[_verdict_types.CaseHarnessRecord],
) -> list[str]:
    """Render declared non-history artifact byte-comparison summary."""
    comps = [
        r.artifacts_comparison
        for r in records
        if r.artifacts_comparison is not None
    ]
    if not comps:
        return []
    agg = declared_artifacts.aggregate_artifact_counts(comps)
    lines = [
        "",
        "## Declared Artifact Byte Comparisons",
        "",
        f"Checked {agg['cases_checked']} cases: "
        f"{agg['cases_ok']} byte-identical, "
        f"{agg['cases_differing']} differing, "
        f"{agg['cases_no_reference']} without reference artifacts.",
        "",
        "| Kind | Cases w/ Ref | Cases Differing | Ref Files | Identical | "
        "Differs | Missing | Extra | Unreferenced |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kind, row in agg["by_kind"].items():
        lines.append(
            f"| `{kind}` | {row['cases_with_ref']} | "
            f"{row['cases_differing']} | {row['ref_files']} | "
            f"{row['identical']} | {row['differs']} | "
            f"{row['missing_run_file']} | {row['extra_run_file']} | "
            f"{row['unreferenced_run_file']} |"
        )
    skip_rows = [c for c in comps if c.identical_with_skips_count > 0]
    if skip_rows:
        lines.extend(
            [
                "",
                "Files identical only with declared skips (provenance header "
                "values, `artifact_masks.toml`):",
                "",
                "| Suite | Case | Files | Skips applied |",
                "| :--- | :--- | ---: | :--- |",
            ]
        )
        for comp in skip_rows:
            applied = comp.effective_applied_skips
            lines.append(
                f"| `{comp.suite}` | `{comp.case}` | "
                f"{comp.identical_with_skips_count} | "
                f"`{', '.join(applied)}` |"
            )
    used_masks = {
        s.removeprefix("mask:")
        for c in comps
        for s in c.effective_applied_skips
        if s.startswith("mask:")
    }
    stale_rows = [
        (c, remaining)
        for c in comps
        if (remaining := [m for m in c.stale_masks if m not in used_masks])
    ]
    if stale_rows:
        lines.extend(
            [
                "",
                "Stale artifact masks (applied to matched files without "
                "hiding any difference):",
                "",
                "| Suite | Case | Stale masks |",
                "| :--- | :--- | :--- |",
            ]
        )
        for comp, stale in stale_rows:
            lines.append(
                f"| `{comp.suite}` | `{comp.case}` | `{', '.join(stale)}` |"
            )
    diff_rows = [c for c in comps if c.status == "differs"]
    if diff_rows:
        lines.extend(
            [
                "",
                "| Suite | Case | Ref/Id/Diff/Miss/Extra | First Diff |",
                "| :--- | :--- | :--- | :--- |",
            ]
        )
        for comp in diff_rows:
            counts = (
                f"{comp.total_ref_files}/{comp.identical_files}/"
                f"{comp.differing_files}/{comp.missing_run_files}/"
                f"{comp.extra_run_files}"
            )
            lines.append(
                f"| `{comp.suite}` | `{comp.case}` | `{counts}` | "
                f"`{comp.first_failure_summary()}` |"
            )
    return lines
