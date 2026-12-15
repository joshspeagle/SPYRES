# SPDX-License-Identifier: GPL-3.0-or-later
"""Manifest inventory loading, row reconstruction, and CLI progress lines."""

from __future__ import annotations

import dataclasses
import json
import pathlib
from typing import Any

from spyres.testing.compare import (
    artifact_compare,
    declared_artifacts,
    history_types,
)
from spyres.testing.compare.history import types as _hist_types
from spyres.testing.harness import (
    _case_verdict,
    _verdict_types,
    case_manifest,
    photo_restart,
    report_json,
    testhub_counters,
)


def format_trace_summary_line(
    *,
    suite: str,
    case: str,
    status: str,
    termination_code: str,
    steps: int,
    retries: int,
    wall_time_sec: float,
    peak_rss_gb: float,
    history_path: pathlib.Path | None,
    mesa_total_steps: int | None = None,
    mesa_total_retries: int | None = None,
) -> str:
    """Format the single-line summary printed by ``spyres trace``.

    When MESA's total across all executed stages is known, prints
    ``steps=<run>/<mesa_total_steps>`` and
    ``retries=<run>/<mesa_total_retries>`` rather than comparing total
    SPYRES steps against MESA's final stage.
    """
    hist_str = str(history_path) if history_path else "none"
    steps_txt = (
        f"{steps}/{mesa_total_steps}"
        if mesa_total_steps is not None
        else str(steps)
    )
    retries_txt = (
        f"{retries}/{mesa_total_retries}"
        if mesa_total_retries is not None
        else str(retries)
    )
    return (
        f"suite={suite} case={case} status={status} "
        f"term={termination_code or 'none'} steps={steps_txt} "
        f"retries={retries_txt} wall_s={wall_time_sec:.2f} "
        f"peak_rss_gb={peak_rss_gb:.2f} history={hist_str}"
    )


def format_harness_progress_line(
    done_count: int,
    total_count: int,
    rec: _verdict_types.CaseHarnessRecord,
) -> str:
    """Format one ``[harness] [i/N]`` progress summary line."""
    steps_txt = (
        f"{rec.steps}/{rec.mesa_total_steps}"
        if rec.mesa_total_steps is not None
        else str(rec.steps)
    )
    retries_txt = (
        f"{rec.retries}/{rec.mesa_total_retries}"
        if rec.mesa_total_retries is not None
        else str(rec.retries)
    )
    return (
        f"[harness] [{done_count}/{total_count}] "
        f"{rec.suite}/{rec.case}: verdict={rec.verdict} "
        f"mode={rec.run_mode} "
        f"term={rec.observed_termination or 'none'} "
        f"steps={steps_txt} retries={retries_txt} "
        f"wall={rec.wall_time_sec:.1f}s"
    )


def build_manifest_inventory_records(
    manifest_path: pathlib.Path | str | None = None,
    known_gaps_path: pathlib.Path | str | None = None,
    baseline_json_path: pathlib.Path | str | None = None,
) -> tuple[
    case_manifest.HarnessManifest,
    dict[tuple[str, str], case_manifest.KnownGapSpec],
    list[_verdict_types.CaseHarnessRecord],
]:
    """Build ``CaseHarnessRecord`` entries from manifest and baseline JSON.

    Re-evaluates verdicts dynamically against ``case_manifest.toml`` and
    ``known_gaps.toml`` using stored MESA ``26.4.1`` baseline measurements when
    present, judging stage step counts as ``#546`` requires (the
    committed baseline is a step-count-enforced snapshot).

    Args:
        manifest_path: Optional path to ``case_manifest.toml``.
        known_gaps_path: Optional path to ``known_gaps.toml``.
        baseline_json_path: Optional path to ``baseline_run_26_4_1.json``.

    Returns:
        Tuple ``(manifest, known_gaps, records)`` across all manifest entries.
    """
    manifest = case_manifest.load_case_manifest(manifest_path)
    gaps = case_manifest.load_known_gaps(known_gaps_path)

    resolved_baseline: pathlib.Path | None = None
    if baseline_json_path is not None:
        resolved_baseline = pathlib.Path(baseline_json_path)
        if not resolved_baseline.is_file():
            raise FileNotFoundError(
                f"missing baseline JSON: {resolved_baseline}"
            )
    elif (
        manifest_path is None
        or pathlib.Path(manifest_path).resolve()
        == case_manifest.default_manifest_path().resolve()
    ):
        cand = report_json.default_baseline_json_path()
        if cand.is_file():
            resolved_baseline = cand

    stored_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    summary_mode = "unknown"
    if resolved_baseline is not None and resolved_baseline.is_file():
        raw_payload = json.loads(resolved_baseline.read_text(encoding="utf-8"))
        raw_summary = raw_payload.get("summary")
        if isinstance(raw_summary, dict):
            raw_sm = raw_summary.get("numerics_mode")
            if isinstance(raw_sm, str) and raw_sm.strip():
                summary_mode = raw_sm.strip()
        for item in raw_payload.get("cases", ()):
            if item.get("executed"):
                stored_by_key[(str(item["suite"]), str(item["case"]))] = item

    base_dir = (
        pathlib.Path(manifest_path).parent
        if manifest_path is not None
        else None
    )
    has_artifacts_data = any(
        isinstance(item.get("artifacts_comparison"), dict)
        for item in stored_by_key.values()
    )
    records = records_from_stored_rows(
        manifest,
        gaps,
        stored_by_key,
        base_dir,
        enforce_step_counts=True,
        enforce_artifacts=has_artifacts_data,
        default_numerics_mode=summary_mode,
    )
    return manifest, gaps, records


def records_from_stored_rows(
    manifest: case_manifest.HarnessManifest,
    gaps: dict[tuple[str, str], case_manifest.KnownGapSpec],
    stored_by_key: dict[tuple[str, str], dict[str, Any]],
    base_dir: pathlib.Path | None = None,
    *,
    max_steps: int | None = None,
    enforce_step_counts: bool = False,
    enforce_artifacts: bool = False,
    default_numerics_mode: str = "unknown",
) -> list[_verdict_types.CaseHarnessRecord]:
    """Rebuild ``CaseHarnessRecord`` entries from stored JSON case rows.

    Verdicts are re-evaluated against ``manifest`` and ``gaps`` from the
    stored measurements and comparisons; no history file is read.

    Args:
        manifest: Loaded ``HarnessManifest``.
        gaps: Loaded ``known_gaps.toml`` mapping.
        stored_by_key: Executed case rows (as written by
            :func:`record_to_dict`) keyed by ``(suite, case)``.
        base_dir: Directory against which manifest reference paths resolve.
        max_steps: Step cap the stored runs used, or ``None`` when uncapped.
        enforce_step_counts: Judge stored stage step counts as ``#546``
            requires (see ``evaluate_case_record``).

    Returns:
        One record per manifest entry, in manifest order; entries without a
        stored row are not-executed records.
    """
    records: list[_verdict_types.CaseHarnessRecord] = []
    for entry in manifest.cases:
        stored = stored_by_key.get(entry.key)
        if stored is None:
            records.append(
                _case_verdict.evaluate_case_record(
                    entry, gaps, None, max_steps=max_steps, root_dir=base_dir
                )
            )
            continue
        raw_iters = stored.get("iters")
        raw_mean_iters = stored.get("mean_iters")
        raw_mode = stored.get("numerics_mode")
        row_mode = (
            raw_mode.strip()
            if isinstance(raw_mode, str) and raw_mode.strip()
            else default_numerics_mode
        )
        outcome = _verdict_types.TraceRunOutcome(
            suite=entry.suite,
            case=entry.case,
            status=str(stored.get("run_status", "error")),
            termination_code=str(stored.get("observed_termination", "")),
            steps=int(stored.get("steps", 0)),
            retries=int(stored.get("retries", 0)),
            wall_time_sec=float(stored.get("wall_time_sec", 0.0)),
            peak_rss_gb=float(stored.get("peak_rss_gb", 0.0)),
            history_path=None,
            error_message=str(stored.get("error_message", "")),
            controls_ignored=bool(stored.get("controls_ignored", False)),
            n_controls_ignored=int(stored.get("n_controls_ignored", 0)),
            strict_rejection=str(stored.get("strict_rejection", "")),
            numerics_mode=row_mode,
            stage_steps=tuple(int(n) for n in stored.get("stage_steps", ())),
            stage_counters=testhub_counters.counters_from_dicts(
                stored.get("stage_counters", ())
            ),
            stages_total=int(stored.get("stages_total", 0)),
            stage_reached=(
                int(stored["stage_reached"])
                if stored.get("stage_reached") is not None
                else None
            ),
            star1_final_model_number=(
                int(stored["star1_final_model_number"])
                if stored.get("star1_final_model_number") is not None
                else None
            ),
            iters=int(raw_iters) if raw_iters is not None else None,
            mean_iters=(
                float(raw_mean_iters) if raw_mean_iters is not None else None
            ),
        )
        has_mesa_meta = any(
            k in stored for k in ("mesa_steps", "mesa_retries", "mesa_iters")
        )
        pre_mesa = (
            history_types.HistoryRunStats(
                steps=(
                    int(stored["mesa_steps"])
                    if stored.get("mesa_steps") is not None
                    else None
                ),
                retries=(
                    int(stored["mesa_retries"])
                    if stored.get("mesa_retries") is not None
                    else None
                ),
                iters_sum=(
                    int(stored["mesa_iters"])
                    if stored.get("mesa_iters") is not None
                    else None
                ),
                mean_iters=(
                    float(stored["mesa_mean_iters"])
                    if stored.get("mesa_mean_iters") is not None
                    else None
                ),
                iters_rows=int(stored.get("mesa_iters_rows", 0)),
            )
            if has_mesa_meta
            else None
        )
        raw_comp = stored.get("comparison")
        comp = (
            history_types.comparison_from_dict(raw_comp)
            if isinstance(raw_comp, dict)
            else None
        )
        raw_art = stored.get("artifact_comparison")
        raw_arts = stored.get("artifacts_comparison")
        arts_comp = (
            declared_artifacts.comparison_from_dict(raw_arts)
            if isinstance(raw_arts, dict)
            else None
        )
        raw_full = stored.get("full_history_comparison")
        full_comp = (
            _hist_types.comparison_from_dict(raw_full)
            if isinstance(raw_full, dict)
            else None
        )
        has_strict_artifact = (
            entry.reference_status == "mesa_26_4_1_artifact"
            and isinstance(raw_art, dict)
            and isinstance(raw_art.get("byte_identical"), bool)
        )
        preserve_legacy = (
            "unmeasured (pre-strict)"
            if full_comp is None
            and "bit_identical" not in stored
            and not has_strict_artifact
            and stored.get("verdict")
            in ("pass", "pass (history only)", "unmeasured (pre-strict)")
            else None
        )
        raw_ccomps = stored.get("component_comparisons")
        ccomps = (
            {
                str(cname): history_types.comparison_from_dict(cval)
                for cname, cval in raw_ccomps.items()
                if isinstance(cval, dict)
            }
            if isinstance(raw_ccomps, dict)
            else None
        )
        rec = _case_verdict.evaluate_case_record(
            entry,
            gaps,
            outcome,
            max_steps=max_steps,
            root_dir=base_dir,
            precomputed_comparison=comp,
            precomputed_component_comparisons=ccomps,
            precomputed_has_component_error=bool(
                stored.get("has_component_error", False)
            ),
            precomputed_mesa_stats=pre_mesa,
            enforce_step_counts=enforce_step_counts,
            artifact_comparison=(
                artifact_compare.comparison_from_dict(raw_art)
                if isinstance(raw_art, dict)
                else None
            ),
            precomputed_full_comparison=full_comp,
            artifacts_comparison=arts_comp,
            enforce_artifacts=enforce_artifacts,
            preserve_legacy_verdict=preserve_legacy,
        )
        raw_tot_steps = stored.get("mesa_total_steps")
        raw_tot_retries = stored.get("mesa_total_retries")
        raw_final_steps = stored.get("final_stage_steps")
        if (
            raw_tot_steps is not None
            or raw_tot_retries is not None
            or raw_final_steps is not None
        ):
            rec = dataclasses.replace(
                rec,
                final_stage_steps=(
                    int(raw_final_steps)
                    if raw_final_steps is not None
                    else rec.final_stage_steps
                ),
                mesa_total_steps=(
                    int(raw_tot_steps)
                    if raw_tot_steps is not None
                    else rec.mesa_total_steps
                ),
                mesa_total_retries=(
                    int(raw_tot_retries)
                    if raw_tot_retries is not None
                    else rec.mesa_total_retries
                ),
            )
        raw_photo = stored.get("photo_restart")
        if isinstance(raw_photo, dict):
            raw_elapsed = raw_photo.get("elapsed_sec")
            raw_mnum = raw_photo.get("photo_model_number")
            raw_rows = raw_photo.get("remaining_rows")
            raw_n_ign = raw_photo.get("n_controls_ignored")
            raw_steps = raw_photo.get("steps_taken")
            raw_exp_steps = raw_photo.get("expected_steps")
            raw_sel_meta = raw_photo.get("photo_selection")
            raw_comp_rows = raw_photo.get("component_rows")
            raw_term_ok = raw_photo.get("termination_matches")
            raw_art_ok = raw_photo.get("artifact_verified")
            rec = dataclasses.replace(
                rec,
                photo_restart=photo_restart.RestartCheck(
                    status=str(raw_photo["status"]),
                    photo=str(raw_photo.get("photo", "")),
                    photo_source=str(raw_photo.get("photo_source", "")),
                    photo_selection_meta=(
                        dict(raw_sel_meta)
                        if isinstance(raw_sel_meta, dict)
                        else None
                    ),
                    reason=str(raw_photo.get("reason", "")),
                    elapsed_sec=(
                        float(raw_elapsed) if raw_elapsed is not None else None
                    ),
                    photo_model_number=(
                        int(raw_mnum) if raw_mnum is not None else None
                    ),
                    remaining_rows=(
                        int(raw_rows) if raw_rows is not None else None
                    ),
                    controls_ignored=bool(
                        raw_photo.get("controls_ignored", False)
                    ),
                    n_controls_ignored=(
                        int(raw_n_ign) if raw_n_ign is not None else 0
                    ),
                    strict_rejection=str(raw_photo.get("strict_rejection", "")),
                    observed_termination=str(
                        raw_photo.get("observed_termination", "")
                    ),
                    required_termination=str(
                        raw_photo.get("required_termination", "")
                    ),
                    termination_matches=(
                        bool(raw_term_ok) if raw_term_ok is not None else None
                    ),
                    steps_taken=(
                        int(raw_steps) if raw_steps is not None else None
                    ),
                    expected_steps=(
                        int(raw_exp_steps)
                        if raw_exp_steps is not None
                        else None
                    ),
                    artifact_verified=(
                        bool(raw_art_ok) if raw_art_ok is not None else None
                    ),
                    component_rows=(
                        {str(k): int(v) for k, v in raw_comp_rows.items()}
                        if isinstance(raw_comp_rows, dict)
                        else None
                    ),
                ),
            )
        records.append(rec)
    return records
