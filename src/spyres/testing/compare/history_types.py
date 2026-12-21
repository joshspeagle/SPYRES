# SPDX-License-Identifier: GPL-3.0-or-later
"""Dataclasses, MESA history loaders, run-stats extraction, and JSON codecs."""

from __future__ import annotations

import dataclasses
import math
import pathlib
from typing import Any

import numpy as np

COLUMN_ALIASES: dict[str, str] = {
    "log_cntr_T": "log_center_T",
    "log_cntr_Rho": "log_center_Rho",
}


SKIP_ALONG_TRACK: frozenset[str] = frozenset(
    {"model_number", "num_retries", "num_iters", "log_dt", "stage"}
)


DISCRETE_TRACK_COLUMNS: frozenset[str] = frozenset({"num_zones"})


ENERGY_ERROR_COLUMNS: tuple[str, ...] = (
    "log_rel_run_E_err",
    "log_rel_cumulative_energy_error",
    "rel_run_E_err",
    "log_rel_E_err",
    "rel_E_err",
)


SENTINEL_ABS_THRESHOLD: float = 0.99e99


@dataclasses.dataclass(frozen=True)
class HistoryRunStats:
    """Step, retry, and Newton iteration statistics extracted from a history.

    Attributes:
        steps: Evolutionary steps spanned by the final stage, or ``None`` if
            ``model_number`` is absent.
        retries: Cumulative ``num_retries`` at the final logged step, or
            ``None`` if ``num_retries`` is absent.
        iters_sum: Sum of per-step ``num_iters`` across all logged rows, or
            ``None`` if ``num_iters`` is absent. Equals cumulative Newton
            iterations across the stage when ``iters_rows == steps``.
        mean_iters: Mean per-step ``num_iters`` across logged rows, or
            ``None`` if ``num_iters`` is absent.
        iters_rows: Number of logged rows averaged in ``mean_iters`` and
            summed in ``iters_sum`` (``0`` when ``num_iters`` is absent).
    """

    steps: int | None = None
    retries: int | None = None
    iters_sum: int | None = None
    mean_iters: float | None = None
    iters_rows: int = 0


def extract_history_run_stats(
    tbl: HistoryTable,
    suite: str,
) -> HistoryRunStats:
    """Extract final-stage step, retry, and iteration counts from ``tbl``.

    Args:
        tbl: Loaded ``HistoryTable`` for a single evolutionary stage.
        suite: Upstream suite name (``"star"``, ``"binary"``, or ``"astero"``).

    Returns:
        ``HistoryRunStats`` populated from ``model_number``, ``num_retries``,
        and ``num_iters`` where present.
    """
    steps: int | None = None
    if "model_number" in tbl.columns and tbl.num_rows > 0:
        m_arr = tbl.columns["model_number"]
        if math.isfinite(float(m_arr[0])) and math.isfinite(float(m_arr[-1])):
            m0 = round(float(m_arr[0]))
            m1 = round(float(m_arr[-1]))
            if suite == "binary":
                steps = m1
            elif tbl.num_rows == 1:
                steps = 1
            elif m0 <= 1:
                steps = m1
            elif (
                tbl.num_rows >= 3
                and round(float(m_arr[1])) - m0 == m0
                and round(float(m_arr[2])) - round(float(m_arr[1])) == m0
            ):
                # Run started at model_number = 0 with history_interval == m0.
                steps = m1
            else:
                steps = m1 - m0 + 1

    retries: int | None = None
    if "num_retries" in tbl.columns and tbl.num_rows > 0:
        r_end = float(tbl.columns["num_retries"][-1])
        if math.isfinite(r_end) and abs(r_end) < SENTINEL_ABS_THRESHOLD:
            retries = round(r_end)

    iters_sum: int | None = None
    mean_iters: float | None = None
    iters_rows = 0
    if "num_iters" in tbl.columns and tbl.num_rows > 0:
        i_arr = tbl.columns["num_iters"]
        valid = i_arr[
            np.isfinite(i_arr) & (np.abs(i_arr) < SENTINEL_ABS_THRESHOLD)
        ]
        if valid.size > 0:
            iters_sum = round(float(np.sum(valid)))
            mean_iters = round(float(np.mean(valid)), 2)
            iters_rows = int(valid.size)

    return HistoryRunStats(
        steps=steps,
        retries=retries,
        iters_sum=iters_sum,
        mean_iters=mean_iters,
        iters_rows=iters_rows,
    )


@dataclasses.dataclass(frozen=True)
class HistoryTable:
    """Columnar ``float64`` representation of a stellar or binary history file.

    Attributes:
        columns: Mapping from canonical column name to a 1D ``float64`` array
            of shape ``(n_models,)`` in MESA output units (ages in ``yr``,
            masses in ``M_sun``, logarithmic quantities in ``dex``).
        num_rows: Number of stored evolutionary rows ``n_models``.
        provenance_comment: Leading ``# ...`` provenance note when loaded from
            a thinned TSV file, or empty string for raw 6-line MESA logs.
        mesa_version_number: ``version_number`` token from a 6-line MESA header
            (such as ``"r26.4.1"``), or empty string for TSV files.
    """

    columns: dict[str, np.ndarray]
    num_rows: int
    provenance_comment: str = ""
    mesa_version_number: str = ""


@dataclasses.dataclass(frozen=True)
class TrackDeviation:
    """Summary of differences along the common independent-variable interval.

    Attributes:
        column: History column name.
        max_abs_diff: Maximum absolute difference ``max |run - ref|`` on the
            interior common grid.
        median_abs_diff: Median absolute difference on the interior common grid.
        x_at_max: Value of the independent coordinate where ``max_abs_diff``
            occurs (in ``yr`` for ``star_age``/``age`` or dimensionless step).
        tolerance: Configured track tolerance if constrained, else ``None``.
        within_tolerance: True when ``tolerance is None`` or all compared
            samples are finite, non-sentinel, and within the configured
            absolute (``<col>``) or relative (``rel_<col>``) tolerance.
        max_rel_diff: Maximum relative difference ``max |run - ref| / |ref|``
            on the interior common grid when ``|ref| > 0`` everywhere on the
            grid, else ``None``.
    """

    column: str
    max_abs_diff: float
    median_abs_diff: float
    x_at_max: float
    tolerance: float | None
    within_tolerance: bool
    max_rel_diff: float | None = None


@dataclasses.dataclass(frozen=True)
class HistoryComparison:
    """Quantitative comparison between a reference history and a run history.

    Attributes:
        independent_var: Coordinate column name used for alignment.
        ref_rows: Number of rows in the reference table.
        run_rows: Number of rows in the candidate run table.
        overlap_min: Lower bound of the shared coordinate range.
        overlap_max: Upper bound of the shared coordinate range.
        final_diffs: Mapping from column name (plus ``rel_<xcol>``) to
            ``run[-1] - ref[-1]`` (or signed relative error).
        within_final_tolerances: True when every configured final tolerance
            holds on finite non-sentinel values.
        failed_final_columns: Tuple of column names exceeding final tolerance.
        track_deviations: Tuple of ``TrackDeviation`` records across shared
            continuous columns.
        within_track_tolerances: True when every configured track tolerance
            holds across adequate coordinate-span coverage.
        failed_track_columns: Tuple of column names exceeding track tolerance.
        first_diverging_step: Earliest ``model_number`` (or 1-based row index)
            in ``run`` at which any tracked column exceeds its track tolerance,
            or ``None`` if no column diverges.
        first_diverging_x: Coordinate value at ``first_diverging_step``, or
            ``None``.
        ref_span: Independent-variable span of the reference history.
        final_run_values: Selected final candidate run values (such as
            ``log_rel_run_E_err``) captured for mechanical reporting.
        final_ref_values: Selected final reference values (such as
            ``log_rel_run_E_err``) captured alongside ``final_run_values``.
        slimmed: True when redundant all-zero entries absent from tolerance or
            report columns were stripped by deterministic baseline slimming.
    """

    independent_var: str
    ref_rows: int
    run_rows: int
    overlap_min: float
    overlap_max: float
    final_diffs: dict[str, float]
    within_final_tolerances: bool
    failed_final_columns: tuple[str, ...]
    track_deviations: tuple[TrackDeviation, ...]
    within_track_tolerances: bool
    failed_track_columns: tuple[str, ...]
    first_diverging_step: int | None
    first_diverging_x: float | None
    ref_span: float = 0.0
    final_run_values: dict[str, float] = dataclasses.field(default_factory=dict)
    final_ref_values: dict[str, float] = dataclasses.field(default_factory=dict)
    slimmed: bool = False


def _parse_float_fast(token: str) -> float:
    try:
        return float(token)
    except ValueError:
        from spyres.testing.compare import reference_output

        return reference_output.parse_fortran_float(token)


def load_history_file(path: pathlib.Path | str) -> HistoryTable:
    """Load a MESA 6-line ``history.data`` file or a thinned TSV history file.

    Filters multi-stage TSV logs to the final ``stage`` and scrubs superseded
    ``model_number`` backup rows (where an earlier row has ``model_number >=``
    a subsequent restarted row).

    Args:
        path: Path to a raw MESA 6-line ASCII log or ``#``-prefixed TSV file.

    Returns:
        ``HistoryTable`` containing 1D ``float64`` arrays of shape
        ``(n_models,)``.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file contains no header or zero data rows.
    """
    fpath = pathlib.Path(path)
    if not fpath.is_file():
        raise FileNotFoundError(f"missing history file: {fpath}")
    with fpath.open(encoding="utf-8") as fh:
        first_line = fh.readline()
    if not first_line:
        raise ValueError(f"{fpath}: empty history file")

    provenance = ""
    mesa_ver = ""
    if first_line.startswith("#") or "\t" in first_line:
        raw_lines = fpath.read_text(encoding="utf-8").splitlines()
        comments = [ln[1:].strip() for ln in raw_lines if ln.startswith("#")]
        provenance = " ".join(comments).strip()
        body = [ln for ln in raw_lines if ln.strip() and not ln.startswith("#")]
        if len(body) < 2:
            raise ValueError(f"{fpath}: TSV history has fewer than 2 lines")
        names = [n.strip() for n in body[0].split("\t")]
        rows = [
            [_parse_float_fast(tok) for tok in ln.split("\t")]
            for ln in body[1:]
        ]
        if not rows:
            raise ValueError(f"{fpath}: history file contains zero data rows")
        matrix = np.asarray(rows, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(names):
            raise ValueError(
                f"{fpath}: column mismatch ({matrix.shape} vs {len(names)})"
            )
    else:
        from spyres import _rust

        parsed = _rust.mesa_read_log_file(str(fpath))
        if int(parsed["num_rows"]) == 0:
            raise ValueError(f"{fpath}: history file contains zero data rows")
        mesa_ver = str(parsed["header"].get("version_number", "")).strip()
        names = [str(n) for n in parsed["column_names"]]
        col_vecs = [
            np.asarray(arr, dtype=np.float64) for arr in parsed["column_values"]
        ]
        matrix = np.column_stack(col_vecs)

    canon_names = [COLUMN_ALIASES.get(n, n) for n in names]
    if "stage" in canon_names:
        s_idx = canon_names.index("stage")
        s_col = matrix[:, s_idx]
        matrix = matrix[s_col == np.max(s_col)]

    if "model_number" in canon_names and matrix.shape[0] > 1:
        m_idx = canon_names.index("model_number")
        m_col = matrix[:, m_idx]
        if np.all(np.isfinite(m_col)):
            suffix_min = np.minimum.accumulate(m_col[::-1])[::-1]
            keep_rows = np.ones(matrix.shape[0], dtype=bool)
            keep_rows[:-1] = m_col[:-1] < suffix_min[1:]
            matrix = matrix[keep_rows]

    cols: dict[str, np.ndarray] = {}
    for idx, canon in enumerate(canon_names):
        if canon not in cols:
            cols[canon] = np.ascontiguousarray(matrix[:, idx], dtype=np.float64)

    num_rows = int(matrix.shape[0])
    return HistoryTable(
        columns=cols,
        num_rows=num_rows,
        provenance_comment=provenance,
        mesa_version_number=mesa_ver,
    )


MAP_HISTORY_NAME = "map_history.data"


def join_history_tables(tables: list[HistoryTable]) -> HistoryTable:
    """Join the history tables one MESA run wrote to several files, in order.

    Same rule as ``scripts/data/build_mesa_histories.py`` (#143).
    RSP runs with ``RSP_write_map`` switch ``star_history_name`` to the map
    history when the map period starts (MESA ``star/private/rsp.f90:534-535``).
    The files are concatenated in the given order, the columns must be
    identical, and the model numbers must increase across each boundary.

    Args:
        tables: Non-empty tables in file order, columns of shape
            ``(n_models,)``.

    Returns:
        One table; ``tables[0]`` itself when there is only one.

    Raises:
        ValueError: If the columns differ or a later file's first model does
            not follow the last model of the rows before it.
    """
    first = tables[0]
    if len(tables) == 1:
        return first
    for tbl in tables[1:]:
        if list(tbl.columns) != list(first.columns):
            raise ValueError("history files of one run differ in columns")
    if "model_number" in first.columns:
        last = float(first.columns["model_number"][-1])
        for tbl in tables[1:]:
            head = float(tbl.columns["model_number"][0])
            if head <= last:
                raise ValueError(
                    f"history file starts at model {head:g}, which does not "
                    f"follow model {last:g} of the file before it"
                )
            last = float(tbl.columns["model_number"][-1])
    cols = {
        name: np.concatenate([t.columns[name] for t in tables])
        for name in first.columns
    }
    return HistoryTable(
        columns=cols,
        num_rows=sum(t.num_rows for t in tables),
        provenance_comment=first.provenance_comment,
        mesa_version_number=first.mesa_version_number,
    )


def load_run_history(path: pathlib.Path | str) -> HistoryTable:
    """Load a run's ``history.data``, joined with a sibling map history.

    RSP runs with ``RSP_write_map`` write later models to
    ``map_history.data`` beside ``history.data``; the MESA reference joins
    both, so the run side must too. Other history files load unchanged.

    Args:
        path: Path to the run's history file.

    Returns:
        The joined table, see `join_history_tables`.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If a file is malformed or the two files do not join.
    """
    fpath = pathlib.Path(path)
    table = load_history_file(fpath)
    extra = fpath.parent / MAP_HISTORY_NAME
    if fpath.name != "history.data" or not extra.is_file():
        return table
    return join_history_tables([table, load_history_file(extra)])


def _json_safe_float(val: float | None) -> float | str | None:
    if val is None:
        return None
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    return val


def _track_dev_to_dict(d: TrackDeviation) -> dict[str, Any]:
    out: dict[str, Any] = {
        "column": d.column,
        "max_abs_diff": _json_safe_float(d.max_abs_diff),
        "median_abs_diff": _json_safe_float(d.median_abs_diff),
        "x_at_max": _json_safe_float(d.x_at_max),
        "tolerance": _json_safe_float(d.tolerance),
        "within_tolerance": d.within_tolerance,
    }
    if d.max_rel_diff is not None:
        out["max_rel_diff"] = _json_safe_float(d.max_rel_diff)
    return out


def comparison_to_dict(comp: HistoryComparison) -> dict[str, Any]:
    """Serialize a ``HistoryComparison`` into a strict JSON-safe dictionary."""
    out: dict[str, Any] = {
        "independent_var": comp.independent_var,
        "ref_rows": comp.ref_rows,
        "run_rows": comp.run_rows,
        "overlap_min": _json_safe_float(comp.overlap_min),
        "overlap_max": _json_safe_float(comp.overlap_max),
        "ref_span": _json_safe_float(comp.ref_span),
        "final_diffs": {
            k: _json_safe_float(v) for k, v in comp.final_diffs.items()
        },
        "within_final_tolerances": comp.within_final_tolerances,
        "failed_final_columns": list(comp.failed_final_columns),
        "track_deviations": [
            _track_dev_to_dict(d) for d in comp.track_deviations
        ],
        "within_track_tolerances": comp.within_track_tolerances,
        "failed_track_columns": list(comp.failed_track_columns),
        "first_diverging_step": comp.first_diverging_step,
        "first_diverging_x": _json_safe_float(comp.first_diverging_x),
    }
    if comp.final_run_values:
        out["final_run_values"] = {
            k: _json_safe_float(v) for k, v in comp.final_run_values.items()
        }
    if comp.final_ref_values:
        out["final_ref_values"] = {
            k: _json_safe_float(v) for k, v in comp.final_ref_values.items()
        }
    if comp.slimmed:
        out["slimmed"] = True
    return out


def _restore_json_float(val: Any) -> float:
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "+inf", "infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    fval = float(val)
    if abs(fval) >= SENTINEL_ABS_THRESHOLD:
        return float("inf") if fval > 0.0 else float("-inf")
    return fval


def _restore_json_opt_float(val: Any) -> float | None:
    if val is None:
        return None
    return _restore_json_float(val)


def comparison_from_dict(raw: dict[str, Any]) -> HistoryComparison:
    """Deserialize a ``HistoryComparison`` from ``comparison_to_dict``."""
    devs = tuple(
        TrackDeviation(
            column=str(d["column"]),
            max_abs_diff=_restore_json_float(d["max_abs_diff"]),
            median_abs_diff=_restore_json_float(d["median_abs_diff"]),
            x_at_max=_restore_json_float(d["x_at_max"]),
            tolerance=_restore_json_opt_float(d.get("tolerance")),
            within_tolerance=bool(d["within_tolerance"]),
            max_rel_diff=_restore_json_opt_float(d.get("max_rel_diff")),
        )
        for d in raw.get("track_deviations", ())
    )
    f_step_raw = raw.get("first_diverging_step")
    ov_min = _restore_json_float(raw["overlap_min"])
    ov_max = _restore_json_float(raw["overlap_max"])
    if "ref_span" in raw and raw["ref_span"] is not None:
        r_span = _restore_json_float(raw["ref_span"])
    else:
        r_span = (
            max(0.0, ov_max - ov_min) if math.isfinite(ov_max - ov_min) else 0.0
        )
    return HistoryComparison(
        independent_var=str(raw["independent_var"]),
        ref_rows=int(raw["ref_rows"]),
        run_rows=int(raw["run_rows"]),
        overlap_min=ov_min,
        overlap_max=ov_max,
        final_diffs={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("final_diffs", {})).items()
        },
        within_final_tolerances=bool(raw["within_final_tolerances"]),
        failed_final_columns=tuple(
            str(c) for c in raw.get("failed_final_columns", ())
        ),
        track_deviations=devs,
        within_track_tolerances=bool(raw["within_track_tolerances"]),
        failed_track_columns=tuple(
            str(c) for c in raw.get("failed_track_columns", ())
        ),
        first_diverging_step=int(f_step_raw)
        if f_step_raw is not None
        else None,
        first_diverging_x=_restore_json_opt_float(raw.get("first_diverging_x")),
        ref_span=r_span,
        final_run_values={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("final_run_values", {})).items()
        },
        final_ref_values={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("final_ref_values", {})).items()
        },
        slimmed=bool(raw.get("slimmed", False)),
    )
