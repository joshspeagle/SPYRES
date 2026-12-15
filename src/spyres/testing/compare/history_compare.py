# SPDX-License-Identifier: GPL-3.0-or-later
"""Along-track float64 MESA trajectory comparator and re-evaluation helpers."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from spyres.testing.compare import history_types as _hist_types

if TYPE_CHECKING:
    from spyres.testing.harness import case_manifest


@dataclasses.dataclass(frozen=True, slots=True)
class TrackToleranceSpec:
    """Coordinate and tolerance contract for comparing two history tables.

    Satisfied structurally by :class:`~spyres.testing.harness.case_manifest
    .CaseManifestEntry` while allowing standalone user-run comparisons without a
    checkout manifest.

    Attributes:
        independent_var: Independent coordinate column used to align runs.
        final_tolerances: Mapping of column name to allowed final-row absolute
            difference.
        track_tolerances: Mapping of column name to allowed interpolated
            along-track maximum deviation.
        suite: Optional suite label for reporting and panel selection.
        case: Optional case label for reporting and provenance headers.
        reference_status: Optional provenance label for the reference history.
        reference_path: Optional path string for the reference history.
    """

    independent_var: str = "star_age"
    final_tolerances: Mapping[str, float] = dataclasses.field(
        default_factory=dict
    )
    track_tolerances: Mapping[str, float] = dataclasses.field(
        default_factory=dict
    )
    suite: str = ""
    case: str = ""
    reference_status: str = ""
    reference_path: str = ""


def _collapse_nondecreasing(
    x_arr: np.ndarray,
    cols_subset: dict[str, np.ndarray],
    label: str,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    if not np.all(np.isfinite(x_arr)) or np.any(
        np.abs(x_arr) >= _hist_types.SENTINEL_ABS_THRESHOLD
    ):
        raise ValueError(
            f"{label} independent coordinate contains NaN/sentinel"
        )
    if x_arr.size > 1 and np.any(np.diff(x_arr) < 0.0):
        raise ValueError(f"{label} independent coordinate is non-monotonic")

    if x_arr.size <= 1 or bool(np.all(np.diff(x_arr) > 0.0)):
        exact_bounds = {k: (v, v) for k, v in cols_subset.items()}
        return x_arr, cols_subset, exact_bounds

    uniq_x, inv_idx = np.unique(x_arr, return_inverse=True)
    n_u = uniq_x.size
    last_vals: dict[str, np.ndarray] = {}
    bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    last_pos = np.zeros(n_u, dtype=np.intp)
    last_pos[inv_idx] = np.arange(x_arr.size, dtype=np.intp)
    for k, arr in cols_subset.items():
        last_vals[k] = arr[last_pos]
        mins = np.full(n_u, np.inf, dtype=np.float64)
        maxs = np.full(n_u, -np.inf, dtype=np.float64)
        np.minimum.at(mins, inv_idx, arr)
        np.maximum.at(maxs, inv_idx, arr)
        bounds[k] = (mins, maxs)
    return uniq_x, last_vals, bounds


def _is_bad_value(val: float) -> bool:
    return (
        not math.isfinite(val) or abs(val) >= _hist_types.SENTINEL_ABS_THRESHOLD
    )


def _resolve_track_tolerance(
    col: str,
    track_tolerances: Mapping[str, float],
) -> tuple[float | None, bool, str]:
    """Resolve absolute ``<col>`` or relative ``rel_<col>`` track tolerance."""
    if col in track_tolerances:
        return track_tolerances[col], False, col
    rel_key = f"rel_{col}"
    if rel_key in track_tolerances:
        return track_tolerances[rel_key], True, rel_key
    return None, False, col


def _compare_scalar_track_tol(
    tol_key: str,
    tol: float,
    run_cols: dict[str, np.ndarray],
    ref_cols: dict[str, np.ndarray],
) -> bool:
    """Evaluate a single-point (``ref_span == 0``) track tolerance."""
    is_rel = tol_key.startswith("rel_")
    raw_col = tol_key[4:] if is_rel else tol_key
    if raw_col not in run_cols or raw_col not in ref_cols:
        return False
    r_val = float(run_cols[raw_col][-1])
    ref_val = float(ref_cols[raw_col][-1])
    if _is_bad_value(r_val) or _is_bad_value(ref_val):
        return False
    diff = abs(r_val - ref_val)
    if is_rel:
        if abs(ref_val) > 0.0:
            diff /= abs(ref_val)
        else:
            diff = 0.0 if r_val == 0.0 else float("inf")
    return math.isfinite(diff) and diff <= tol


def _reference_skips_models(ref: _hist_types.HistoryTable) -> bool:
    """Return whether ``ref`` omits models, as with ``history_interval > 1``.

    MESA writes a history row every ``history_interval`` models, so a
    reference whose ``model_number`` column advances by more than one between
    rows carries no information between those rows. A linear chord between
    them is not MESA's trajectory, so such references are compared only at
    their own rows (#459).

    Args:
        ref: Reference ``HistoryTable`` with arrays of shape ``(n_ref,)``.

    Returns:
        True when ``ref`` has a ``model_number`` column with at least two rows
        and some consecutive rows differ by more than one model.
    """
    model = ref.columns.get("model_number")
    if model is None or model.size < 2:
        return False
    return bool(np.any(np.diff(model) > 1.0))


def compare_histories(
    ref: _hist_types.HistoryTable,
    run: _hist_types.HistoryTable,
    spec: TrackToleranceSpec | case_manifest.CaseManifestEntry,
    num_grid: int = 400,
) -> _hist_types.HistoryComparison:
    """Compare a ``SPYRES`` history table against an upstream MESA reference.

    Args:
        ref: Reference ``HistoryTable`` with arrays of shape ``(n_ref,)``.
        run: Candidate ``HistoryTable`` with arrays of shape ``(n_run,)``.
        spec: ``TrackToleranceSpec`` or ``CaseManifestEntry`` providing
            ``independent_var`` and tolerance dictionaries.
        num_grid: Number of uniform interior grid samples combined with interior
            sample coordinates (default ``400``). Unused when the reference
            skips models (``history_interval > 1``): every along-track column
            is then compared only at the reference rows, with the run
            interpolated there (#459), as ``num_zones`` always is.

    Returns:
        Populated ``HistoryComparison`` with final differences, track
        deviations, tolerance outcomes, and ``first_diverging_step``.

    Raises:
        KeyError: If ``spec.independent_var`` is absent from ``ref`` or ``run``.
        ValueError: If coordinate arrays contain ``NaN``, ``Inf``, ``-1e99``
            sentinels, or non-monotonic reversals.
    """
    xcol = spec.independent_var
    if xcol not in ref.columns:
        raise KeyError(f"reference history lacks independent_var {xcol!r}")
    if xcol not in run.columns:
        raise KeyError(f"run history lacks independent_var {xcol!r}")

    shared_cols = [
        c for c in run.columns if c in ref.columns and c not in ("stage",)
    ]
    interp_names = [
        c
        for c in shared_cols
        if c not in _hist_types.SKIP_ALONG_TRACK and c != xcol
    ]

    ref_x, ref_cols, ref_bounds = _collapse_nondecreasing(
        ref.columns[xcol],
        {c: ref.columns[c] for c in interp_names},
        "reference",
    )
    run_x, run_cols, _ = _collapse_nondecreasing(
        run.columns[xcol],
        {c: run.columns[c] for c in interp_names},
        "run",
    )

    final_diffs: dict[str, float] = {}
    ref_x_end = float(ref.columns[xcol][-1])
    run_x_end = float(run.columns[xcol][-1])
    final_diffs[xcol] = run_x_end - ref_x_end
    if abs(ref_x_end) > 0.0:
        final_diffs[f"rel_{xcol}"] = (run_x_end - ref_x_end) / abs(ref_x_end)
    else:
        final_diffs[f"rel_{xcol}"] = 0.0 if run_x_end == 0.0 else float("inf")

    for col in shared_cols:
        if col in ("model_number", xcol):
            continue
        final_diffs[col] = float(run.columns[col][-1] - ref.columns[col][-1])
    final_run_values: dict[str, float] = {
        col: float(run.columns[col][-1])
        for col in _hist_types.ENERGY_ERROR_COLUMNS
        if col in run.columns and run.num_rows > 0
    }
    final_ref_values: dict[str, float] = {
        col: float(ref.columns[col][-1])
        for col in _hist_types.ENERGY_ERROR_COLUMNS
        if col in ref.columns and ref.num_rows > 0
    }
    if "num_zones" in shared_cols:
        ref_nz_end = float(ref.columns["num_zones"][-1])
        run_nz_end = float(run.columns["num_zones"][-1])
        if abs(ref_nz_end) > 0.0:
            final_diffs["rel_num_zones"] = (run_nz_end - ref_nz_end) / abs(
                ref_nz_end
            )
        else:
            final_diffs["rel_num_zones"] = (
                0.0 if run_nz_end == 0.0 else float("inf")
            )

    failed_final: list[str] = []
    for col, tol in spec.final_tolerances.items():
        if col not in final_diffs:
            failed_final.append(col)
            continue
        raw_col = (
            xcol
            if col == f"rel_{xcol}"
            else (col[4:] if col.startswith("rel_") else col)
        )
        run_end = (
            float(run.columns[raw_col][-1]) if raw_col in run.columns else 0.0
        )
        diff_val = final_diffs[col]
        if (
            not math.isfinite(diff_val)
            or _is_bad_value(run_end)
            or abs(diff_val) > tol
        ):
            failed_final.append(col)

    lo = float(max(ref_x[0], run_x[0]))
    hi = float(min(ref_x[-1], run_x[-1]))
    ref_span = float(ref_x[-1] - ref_x[0])
    span_tol = spec.final_tolerances.get(f"rel_{xcol}", 0.05)
    span_ok = (
        (hi - lo) >= max(0.0, 1.0 - 2.0 * span_tol) * ref_span
        if ref_span > 0.0
        else abs(float(run_x[-1] - ref_x[0])) <= span_tol
    )

    ref_sparse = _reference_skips_models(ref)
    deviations: list[_hist_types.TrackDeviation] = []
    failed_track: list[str] = []
    has_overlap = hi > lo and ref_x.size >= 2 and run_x.size >= 2

    if has_overlap:
        lin_grid = np.linspace(lo, hi, num_grid, dtype=np.float64)[1:-1]
        ref_in = ref_x[(ref_x > lo) & (ref_x < hi)]
        run_in = run_x[(run_x > lo) & (run_x < hi)]
        grid = np.unique(np.concatenate([lin_grid, ref_in, run_in]))
        ref_overlap_mask = (ref_x >= lo) & (ref_x <= hi)
        ref_node_grid = ref_x[ref_overlap_mask]
        for col in interp_names:
            if (
                ref_sparse or col in _hist_types.DISCRETE_TRACK_COLUMNS
            ) and ref_node_grid.size >= 2:
                col_grid = ref_node_grid
                ref_interp = ref_cols[col][ref_overlap_mask]
                run_interp = np.interp(col_grid, run_x, run_cols[col])
            else:
                col_grid = grid
                ref_interp = np.interp(col_grid, ref_x, ref_cols[col])
                run_interp = np.interp(col_grid, run_x, run_cols[col])
            abs_d = np.abs(run_interp - ref_interp)
            has_bad = bool(
                not np.all(np.isfinite(abs_d))
                or np.any(
                    np.abs(run_cols[col]) >= _hist_types.SENTINEL_ABS_THRESHOLD
                )
            )
            pos_ref = bool(
                col_grid.size > 0
                and np.all(np.isfinite(ref_interp))
                and np.all(np.abs(ref_interp) > 0.0)
            )
            max_rel: float | None = None
            if has_bad:
                max_d = float("inf")
                med_d = float("nan")
                x_max = float(col_grid[0]) if col_grid.size > 0 else lo
                if pos_ref:
                    max_rel = float("inf")
            else:
                idx_max = int(np.argmax(abs_d))
                max_d = float(abs_d[idx_max])
                med_d = float(np.median(abs_d))
                x_max = float(col_grid[idx_max])
                if pos_ref:
                    max_rel = float(np.max(abs_d / np.abs(ref_interp)))
            tol_opt, is_rel, tol_key = _resolve_track_tolerance(
                col, spec.track_tolerances
            )
            if tol_opt is None:
                ok = True
            elif is_rel:
                ok = (
                    not has_bad
                    and max_rel is not None
                    and math.isfinite(max_rel)
                    and max_rel <= tol_opt
                )
            else:
                ok = not has_bad and max_d <= tol_opt
            if not ok:
                failed_track.append(tol_key)
            deviations.append(
                _hist_types.TrackDeviation(
                    column=col,
                    max_abs_diff=max_d,
                    median_abs_diff=med_d,
                    x_at_max=x_max,
                    tolerance=tol_opt,
                    within_tolerance=ok,
                    max_rel_diff=max_rel,
                )
            )
        for tol_key in spec.track_tolerances:
            raw_col = tol_key[4:] if tol_key.startswith("rel_") else tol_key
            if raw_col not in run_cols and tol_key not in failed_track:
                failed_track.append(tol_key)
    elif ref_span == 0.0 and span_ok:
        for tol_key, tol in spec.track_tolerances.items():
            if not _compare_scalar_track_tol(
                tol_key, tol, run.columns, ref.columns
            ):
                failed_track.append(tol_key)
    else:
        failed_track.extend(spec.track_tolerances.keys())

    if not span_ok:
        for col in spec.track_tolerances:
            if col not in failed_track:
                failed_track.append(col)

    first_step: int | None = None
    first_x: float | None = None
    if has_overlap and spec.track_tolerances:
        raw_x = run.columns[xcol]
        in_range = (raw_x >= lo) & (raw_x <= hi)
        exceed_mask = np.zeros(run.num_rows, dtype=bool)
        for tol_key, tol in spec.track_tolerances.items():
            is_rel = tol_key.startswith("rel_")
            raw_col = tol_key[4:] if is_rel else tol_key
            if raw_col not in ref_bounds or raw_col not in run.columns:
                exceed_mask |= in_range
                continue
            if (
                ref_sparse or raw_col in _hist_types.DISCRETE_TRACK_COLUMNS
            ) and ref_node_grid.size >= 2:
                ref_lo_d = ref_bounds[raw_col][0][ref_overlap_mask]
                ref_hi_d = ref_bounds[raw_col][1][ref_overlap_mask]
                run_at_ref = np.interp(ref_node_grid, run_x, run_cols[raw_col])
                dist_d = np.maximum(
                    0.0,
                    np.maximum(ref_lo_d - run_at_ref, run_at_ref - ref_hi_d),
                )
                if is_rel:
                    scale_d = np.minimum(np.abs(ref_lo_d), np.abs(ref_hi_d))
                    metric_d = np.where(
                        scale_d > 0.0,
                        dist_d / np.where(scale_d > 0.0, scale_d, 1.0),
                        np.where(dist_d > 0.0, np.inf, 0.0),
                    )
                else:
                    metric_d = dist_d
                bad_ref = (
                    ~np.isfinite(metric_d)
                    | (np.abs(run_at_ref) >= _hist_types.SENTINEL_ABS_THRESHOLD)
                    | (metric_d > tol)
                )
                for bad_x in ref_node_grid[bad_ref]:
                    pos = int(np.searchsorted(raw_x, bad_x, side="left"))
                    if pos < run.num_rows:
                        exceed_mask[pos] = True
                continue
            r_arr = run.columns[raw_col]
            lo_b, hi_b = ref_bounds[raw_col]
            ref_lo = np.interp(raw_x, ref_x, lo_b)
            ref_hi = np.interp(raw_x, ref_x, hi_b)
            dist = np.maximum(0.0, np.maximum(ref_lo - r_arr, r_arr - ref_hi))
            if is_rel:
                scale = np.minimum(np.abs(ref_lo), np.abs(ref_hi))
                metric = np.where(
                    scale > 0.0,
                    dist / np.where(scale > 0.0, scale, 1.0),
                    np.where(dist > 0.0, np.inf, 0.0),
                )
            else:
                metric = dist
            bad_pt = (
                ~np.isfinite(metric)
                | (np.abs(r_arr) >= _hist_types.SENTINEL_ABS_THRESHOLD)
                | (metric > tol)
            )
            exceed_mask |= in_range & bad_pt
        hit_indices = np.flatnonzero(exceed_mask)
        if hit_indices.size > 0:
            idx0 = int(hit_indices[0])
            first_x = float(raw_x[idx0])
            if "model_number" in run.columns:
                first_step = round(float(run.columns["model_number"][idx0]))
            else:
                first_step = idx0 + 1

    return _hist_types.HistoryComparison(
        independent_var=xcol,
        ref_rows=ref.num_rows,
        run_rows=run.num_rows,
        overlap_min=lo,
        overlap_max=hi,
        final_diffs=final_diffs,
        within_final_tolerances=len(failed_final) == 0,
        failed_final_columns=tuple(failed_final),
        track_deviations=tuple(deviations),
        within_track_tolerances=(len(failed_track) == 0 and span_ok),
        failed_track_columns=tuple(failed_track),
        first_diverging_step=first_step,
        first_diverging_x=first_x,
        ref_span=ref_span,
        final_run_values=final_run_values,
        final_ref_values=final_ref_values,
    )


def re_evaluate_comparison(
    comp: _hist_types.HistoryComparison,
    spec: TrackToleranceSpec | case_manifest.CaseManifestEntry,
    *,
    component: str | None = None,
) -> _hist_types.HistoryComparison:
    """Re-evaluate ``comp`` against ``spec``'s current tolerances.

    Args:
        comp: Precomputed ``HistoryComparison`` (possibly slimmed).
        spec: Current tolerance spec or manifest entry.
        component: Optional component key (for binary or astero tracks) used to
            qualify missing-column errors when ``comp.slimmed`` is ``True``.

    Returns:
        Updated ``HistoryComparison`` reflecting ``spec`` tolerances.

    Raises:
        ValueError: When ``comp.slimmed`` is ``True`` and ``spec`` requires a
            final or track tolerance column that was stripped from ``comp``.
    """
    missing_final: list[str] = []
    failed_final: list[str] = []
    for col, tol in spec.final_tolerances.items():
        if col not in comp.final_diffs:
            missing_final.append(col)
            failed_final.append(col)
            continue
        diff_val = comp.final_diffs[col]
        if (
            not math.isfinite(diff_val)
            or abs(diff_val) >= _hist_types.SENTINEL_ABS_THRESHOLD
            or abs(diff_val) > tol
        ):
            failed_final.append(col)

    has_overlap = (
        comp.overlap_max > comp.overlap_min
        and comp.ref_rows >= 2
        and comp.run_rows >= 2
    )
    xcol = spec.independent_var
    span_tol = spec.final_tolerances.get(f"rel_{xcol}", 0.05)
    if comp.ref_span > 0.0:
        span_ok = (comp.overlap_max - comp.overlap_min) >= max(
            0.0, 1.0 - 2.0 * span_tol
        ) * comp.ref_span
    else:
        x_diff = abs(comp.final_diffs.get(xcol, 0.0))
        span_ok = math.isfinite(x_diff) and x_diff <= span_tol

    new_devs: list[_hist_types.TrackDeviation] = []
    failed_track: list[str] = []
    seen_cols: set[str] = set()
    for d in comp.track_deviations:
        seen_cols.add(d.column)
        tol_opt, is_rel, tol_key = _resolve_track_tolerance(
            d.column, spec.track_tolerances
        )
        bad_d = (
            not math.isfinite(d.max_abs_diff)
            or abs(d.max_abs_diff) >= _hist_types.SENTINEL_ABS_THRESHOLD
        )
        if tol_opt is None:
            ok = True
        elif is_rel:
            ok = (
                not bad_d
                and d.max_rel_diff is not None
                and math.isfinite(d.max_rel_diff)
                and d.max_rel_diff <= tol_opt
            )
        else:
            ok = not bad_d and d.max_abs_diff <= tol_opt
        if not ok:
            failed_track.append(tol_key)
        new_devs.append(
            _hist_types.TrackDeviation(
                column=d.column,
                max_abs_diff=d.max_abs_diff,
                median_abs_diff=d.median_abs_diff,
                x_at_max=d.x_at_max,
                tolerance=tol_opt,
                within_tolerance=ok,
                max_rel_diff=d.max_rel_diff,
            )
        )
    missing_track: list[str] = []
    if has_overlap:
        for tol_key in spec.track_tolerances:
            raw_col = tol_key[4:] if tol_key.startswith("rel_") else tol_key
            if raw_col not in seen_cols:
                missing_track.append(tol_key)
                if tol_key not in failed_track:
                    failed_track.append(tol_key)
    elif comp.ref_span == 0.0 and span_ok:
        for tol_key, tol in spec.track_tolerances.items():
            if tol_key not in comp.final_diffs:
                missing_track.append(tol_key)
            d_val = comp.final_diffs.get(tol_key, float("inf"))
            if (
                not math.isfinite(d_val)
                or abs(d_val) >= _hist_types.SENTINEL_ABS_THRESHOLD
                or abs(d_val) > tol
            ):
                failed_track.append(tol_key)
    else:
        for col in spec.track_tolerances:
            if col not in failed_track:
                failed_track.append(col)
    if comp.slimmed and (missing_final or missing_track):
        label = f"{spec.suite}/{spec.case}"
        if component:
            label = f"{label} (component {component!r})"
        parts: list[str] = []
        if missing_final:
            parts.append(f"final_tolerances={missing_final}")
        if missing_track:
            parts.append(f"track_tolerances={missing_track}")
        raise ValueError(
            f"{label}: slimmed baseline comparison lacks tolerance column(s) "
            + ", ".join(parts)
            + "; regenerate benchmarks/history_harness/baseline_run_26_4_1.json"
        )
    if not span_ok:
        for col in spec.track_tolerances:
            if col not in failed_track:
                failed_track.append(col)

    return dataclasses.replace(
        comp,
        within_final_tolerances=(len(failed_final) == 0),
        failed_final_columns=tuple(failed_final),
        track_deviations=tuple(new_devs),
        within_track_tolerances=(len(failed_track) == 0 and span_ok),
        failed_track_columns=tuple(failed_track),
    )
