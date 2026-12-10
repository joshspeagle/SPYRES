# SPDX-License-Identifier: GPL-3.0-or-later
"""Core types, ULP helpers, and JSON codecs for full-history comparison."""

from __future__ import annotations

import dataclasses
import math
import re
import struct
from typing import Any, Literal, cast

import numpy as np

EXIT_PARTIAL_IDENTICAL: int = 3


# Provenance header values ignored unless --strict-headers is given. The
# declared-artifact comparator (spyres.testing.compare.declared_artifacts)
# uses the same set for profiles and other files in the same layout.
DEFAULT_IGNORED_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "date",
        "compiler",
        "build",
        "MESA_SDK_version",
        "math_backend",
    }
)


StatusType = Literal[
    "bit_identical",
    "prefix_identical",
    "subset_identical",
    "diverged",
    "error",
    "no_history",
]


PartStatusType = StatusType


ReferenceKind = Literal["full", "thinned_track"]


HeaderDiffKind = Literal[
    "value",
    "missing_in_run",
    "missing_in_ref",
    "type_mismatch",
    "non_finite",
]


_VALID_STATUSES: frozenset[str] = frozenset(
    {
        "bit_identical",
        "prefix_identical",
        "subset_identical",
        "diverged",
        "error",
        "no_history",
    }
)


_VALID_REF_KINDS: frozenset[str] = frozenset({"full", "thinned_track"})


_VALID_HEADER_DIFF_KINDS: frozenset[str] = frozenset(
    {
        "value",
        "missing_in_run",
        "missing_in_ref",
        "type_mismatch",
        "non_finite",
    }
)


DiffKind = Literal[
    "value",
    "header_mismatch",
    "missing_run_row",
    "extra_run_rows",
    "row_count_mismatch",
    "row_order_mismatch",
    "missing_column",
    "extra_column",
    "missing_run_file",
    "missing_ref_file",
    "missing_run_dir",
    "extra_run_file",
    "asymmetric_stage_logs",
    "empty_history",
    "non_finite",
    "no_overlap",
    "parse_error",
]


MAP_HISTORY_NAME: str = "map_history.data"


_SIGN_BIT: np.uint64 = np.uint64(1 << 63)


_MAG_MASK: np.uint64 = np.uint64((1 << 63) - 1)


_TRACK_RE = re.compile(r"^track_(\d{4})\.data$")


_SAMPLE_RE = re.compile(r"^sample_(\d{4})_history\.data$")


@dataclasses.dataclass(frozen=True)
class FullHistoryTable:
    """Lossless positional representation of a 6-line MESA history file.

    Preserves raw column names (disambiguating repeated column names with
    ``#2``, ``#3``, ...) and all rows without scrubbing equal
    ``model_number`` rows from multi-star runs such as ``twin_studies``.

    Attributes:
        header: Scalar header metadata from lines 2 and 3 of the MESA file.
        column_names: Positional canonical column labels of length ``n_cols``.
        column_values: Tuple of 1D ``float64`` arrays of shape ``(n_models,)``
            in MESA output units (ages in ``yr``, masses in ``M_sun``,
            logarithmic quantities in ``dex``), aligned 1-to-1 with
            ``column_names``.
        num_rows: Number of data rows ``n_models``.
        mesa_version_number: ``version_number`` token from the header.
        extra_headers: Ordered ``(label, header)`` pairs from continuation
            files (such as ``map_history.data``) joined after the primary
            table.
    """

    header: dict[str, str | int | float]
    column_names: tuple[str, ...]
    column_values: tuple[np.ndarray, ...]
    num_rows: int
    mesa_version_number: str = ""
    extra_headers: tuple[tuple[str, dict[str, str | int | float]], ...] = ()

    def column_index(self) -> dict[str, int]:
        """Return a mapping from canonical column label to positional index."""
        return {name: idx for idx, name in enumerate(self.column_names)}


@dataclasses.dataclass(frozen=True)
class FirstDiff:
    """Earliest difference found between a reference history and a run history.

    Attributes:
        part: History part label (for example ``"LOGS/history.data"`` or
            ``"binary_history.data"``).
        kind: Category of mismatch (``"value"``, ``"header_mismatch"``,
            ``"missing_run_row"``, ``"extra_run_rows"``,
            ``"row_count_mismatch"``, ``"row_order_mismatch"``,
            ``"missing_column"``, ``"extra_column"``, ``"missing_run_file"``,
            ``"missing_ref_file"``, ``"missing_run_dir"``,
            ``"extra_run_file"``, ``"asymmetric_stage_logs"``,
            ``"empty_history"``, ``"non_finite"``, ``"no_overlap"``, or
            ``"parse_error"``).
        model_number: Evolutionary ``model_number`` at the divergence, or
            ``None`` for file-level or column-header mismatches.
        row_index: 0-based reference row index, or ``-1`` if not tied to a
            reference row.
        run_row_index: 0-based run row index, or ``None`` if absent.
        column: Differing column or header label, or empty string for
            row/file diffs.
        ref_value: Reference scalar value (or descriptor string), else ``None``.
        run_value: Candidate run scalar value (or descriptor), else ``None``.
        abs_diff: Absolute difference ``|run_value - ref_value|``, else
            ``None``.
        rel_diff: Relative difference ``abs_diff / |ref_value|`` when
            ``ref_value != 0``, ``0.0`` when both are zero, else ``None``.
        ulp_diff: IEEE-754 binary64 ULP distance when both values are finite,
            else ``None``.
    """

    part: str
    kind: str
    model_number: int | None
    row_index: int
    run_row_index: int | None
    column: str
    ref_value: float | int | str | None
    run_value: float | int | str | None
    abs_diff: float | None
    rel_diff: float | None
    ulp_diff: int | None


@dataclasses.dataclass(frozen=True)
class HeaderDiff:
    """Mismatch on a single non-ignored MESA history header scalar.

    Attributes:
        part: History part label.
        key: Header scalar name (for example ``"msun"`` or
            ``"version_number"``).
        kind: Mismatch category (``"value"``, ``"missing_in_run"``,
            ``"missing_in_ref"``, ``"type_mismatch"``, or ``"non_finite"``).
        ref_value: Reference header value, or ``None`` when absent.
        run_value: Candidate run header value, or ``None`` when absent.
        abs_diff: Absolute difference for numeric values, else ``None``.
        rel_diff: Relative difference for numeric values, else ``None``.
        ulp_diff: IEEE-754 binary64 ULP distance for finite floats, else
            ``None``.
    """

    part: str
    key: str
    kind: HeaderDiffKind
    ref_value: float | int | str | None
    run_value: float | int | str | None
    abs_diff: float | None = None
    rel_diff: float | None = None
    ulp_diff: int | None = None


@dataclasses.dataclass(frozen=True)
class PartComparison:
    """Bit-identity comparison summary for one history part.

    Attributes:
        part: Relative part label (for example ``"LOGS/history.data"``).
        ref_path: Reference file path string, or ``None`` for in-memory tables.
        run_path: Candidate run file path string, or ``None`` when absent.
        reference_kind: ``"full"`` for full-column references or
            ``"thinned_track"`` for thinned ``astero`` search track files.
        status: ``"bit_identical"``, ``"prefix_identical"``,
            ``"subset_identical"``, ``"diverged"``, ``"error"``, or
            ``"no_history"``.
        bit_identical: True iff all reference columns, rows, and values match
            bit-for-bit across all parsed IEEE-754 ``float64`` cells under
            ``prefix_only=False`` and ``exact_row_match=True`` (header text and
            column ordering are tracked separately by ``byte_identical``).
        byte_identical: True iff the underlying reference and run ASCII files
            are byte-for-byte identical (including headers and column order).
        ref_rows: Total data rows in the reference table.
        run_rows: Total data rows in the candidate run table.
        compared_rows: Number of reference rows aligned against the run.
        identical_rows: Number of aligned reference rows where every reference
            column is present and bit-identical.
        ref_columns: Ordered canonical column labels in the reference table.
        run_columns: Ordered canonical column labels in the run table.
        columns_only_in_ref: Columns present in reference only.
        columns_only_in_run: Columns present in run only.
        shared_cols: Count of aligned columns present on both sides.
        identical_cols: Count of shared columns identical on all compared rows.
        first_diff: Earliest discrepancy in this part, or ``None``.
        max_abs_diff_per_col: Maximum absolute difference per shared column.
        max_rel_diff_per_col: Maximum relative difference per shared column, or
            ``None`` when a non-identical cell occurs at ``ref_value == 0``.
        max_ulp_diff_per_col: Maximum IEEE-754 ULP distance per shared column,
            or ``None`` when a differing value is non-finite.
        differing_columns: Ordered shared columns with at least one difference.
        error: Diagnostic error message when ``status == "error"``.
        header_diffs: Non-ignored MESA header scalar discrepancies.
        ignored_header_keys: Sorted tuple of excluded header metadata keys
            (default excludes ``date``, ``compiler``, ``build``,
            ``MESA_SDK_version``, ``math_backend``).
    """

    part: str
    ref_path: str | None
    run_path: str | None
    reference_kind: ReferenceKind
    status: PartStatusType
    bit_identical: bool
    byte_identical: bool
    ref_rows: int
    run_rows: int
    compared_rows: int
    identical_rows: int
    ref_columns: tuple[str, ...]
    run_columns: tuple[str, ...]
    columns_only_in_ref: tuple[str, ...]
    columns_only_in_run: tuple[str, ...]
    shared_cols: int
    identical_cols: int
    first_diff: FirstDiff | None
    max_abs_diff_per_col: dict[str, float]
    max_rel_diff_per_col: dict[str, float | None]
    max_ulp_diff_per_col: dict[str, int | None]
    differing_columns: tuple[str, ...] = ()
    error: str = ""
    header_diffs: tuple[HeaderDiff, ...] = ()
    ignored_header_keys: tuple[str, ...] = tuple(
        sorted(DEFAULT_IGNORED_HEADER_KEYS)
    )
    _stored_total_ref_cols: int | None = dataclasses.field(
        default=None, repr=False, compare=False
    )
    _stored_total_run_cols: int | None = dataclasses.field(
        default=None, repr=False, compare=False
    )

    @property
    def total_ref_cols(self) -> int:
        """Total column count in the reference table."""
        if not self.ref_columns and self._stored_total_ref_cols is not None:
            return self._stored_total_ref_cols
        return len(self.ref_columns)

    @property
    def total_run_cols(self) -> int:
        """Total column count in the candidate run table."""
        if not self.run_columns and self._stored_total_run_cols is not None:
            return self._stored_total_run_cols
        return len(self.run_columns)


@dataclasses.dataclass(frozen=True)
class FullHistoryComparison:
    """Case-level full-history bit-identity result across all parts.

    Attributes:
        suite: Suite name (``"star"``, ``"binary"``, or ``"astero"``).
        case: Case directory name.
        status: ``"bit_identical"``, ``"prefix_identical"``,
            ``"subset_identical"``, ``"diverged"``, ``"error"``, or
            ``"no_history"``.
        bit_identical: True iff ``parts`` is non-empty, ``prefix_only=False``,
            ``exact_row_match=True``, zero ``extra_run_files``, zero asymmetric
            ``stage_logs``, and every part has ``bit_identical == True``. Header
            text and column order are tracked separately via
            ``byte_identical``.
        byte_identical: True iff ``parts`` is non-empty and every part file is
            byte-for-byte identical on disk (header, order, and rows).
        judged_part: Primary/final part label, or ``None`` if no history parts.
        identical_rows: Sum of ``identical_rows`` across ``parts``.
        total_ref_rows: Sum of ``ref_rows`` across ``parts``.
        total_run_rows: Sum of ``run_rows`` across ``parts``.
        compared_rows: Sum of ``compared_rows`` across ``parts``.
        identical_cols: Sum of ``identical_cols`` across ``parts``.
        total_ref_cols: Sum of ``total_ref_cols`` across ``parts``.
        total_run_cols: Sum of ``total_run_cols`` across ``parts``.
        columns_only_in_ref: Columns present in reference only (bare column
            names when ``len(parts) == 1``, else ``"<part>:<col>"``).
        columns_only_in_run: Columns present in run only (same naming rule).
        first_diff: Earliest discrepancy across ``parts``, or ``None``.
        max_abs_diff_per_col: Max absolute difference per column (same naming).
        max_rel_diff_per_col: Max relative difference per column (same naming).
        max_ulp_diff_per_col: Max ULP difference per column (same naming).
        differing_columns: Differing shared column keys across ``parts``.
        parts: Ordered tuple of ``PartComparison`` results.
        error: Diagnostic error summary if any part errored.
        prefix_only: Whether prefix/windowed comparison mode was enabled.
        exact_row_match: Whether strict 1-to-1 row count and ordering held.
        extra_run_files: Relative run-side history files absent from reference.
        header_diffs: Aggregated non-ignored header scalar discrepancies.
        ignored_header_keys: Sorted tuple of excluded build/run metadata keys.
        include_astero_tracks: Whether per-track ``astero`` search files were
            included in the comparison.
    """

    suite: str
    case: str
    status: StatusType
    bit_identical: bool
    byte_identical: bool
    judged_part: str | None
    identical_rows: int
    total_ref_rows: int
    total_run_rows: int
    compared_rows: int
    identical_cols: int
    total_ref_cols: int
    total_run_cols: int
    columns_only_in_ref: tuple[str, ...]
    columns_only_in_run: tuple[str, ...]
    first_diff: FirstDiff | None
    max_abs_diff_per_col: dict[str, float]
    max_rel_diff_per_col: dict[str, float | None]
    max_ulp_diff_per_col: dict[str, int | None]
    differing_columns: tuple[str, ...]
    parts: tuple[PartComparison, ...]
    error: str = ""
    prefix_only: bool = False
    exact_row_match: bool = True
    extra_run_files: tuple[str, ...] = ()
    header_diffs: tuple[HeaderDiff, ...] = ()
    ignored_header_keys: tuple[str, ...] = tuple(
        sorted(DEFAULT_IGNORED_HEADER_KEYS)
    )
    include_astero_tracks: bool = True


def _float_bits(val: float) -> int:
    """Return IEEE-754 binary64 bit pattern for scalar ``val``."""
    return int(struct.unpack("<Q", struct.pack("<d", float(val)))[0])


def _scalar_ulp_distance(a: float, b: float) -> int | None:
    """Return exact ULP distance between two finite floats, or ``None``."""
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    ua = _float_bits(a)
    ub = _float_bits(b)
    sign_bit = 1 << 63
    mag_mask = sign_bit - 1
    if ((ua ^ ub) & sign_bit) == 0:
        return abs(ua - ub)
    return (ua & mag_mask) + (ub & mag_mask)


def _ordered_ulp_distances(
    ref_bits: np.ndarray,
    run_bits: np.ndarray,
) -> np.ndarray:
    """Compute vectorized IEEE-754 ULP distances for finite ``uint64`` arrays.

    Args:
        ref_bits: Reference ``uint64`` bit patterns of shape ``(n_models,)``.
        run_bits: Run ``uint64`` bit patterns of shape ``(n_models,)``.

    Returns:
        Array of ``uint64`` ULP distances of shape ``(n_models,)``.
    """
    same_sign = ((ref_bits ^ run_bits) & _SIGN_BIT) == 0
    same_dist = np.maximum(ref_bits, run_bits) - np.minimum(ref_bits, run_bits)
    opp_dist = (ref_bits & _MAG_MASK) + (run_bits & _MAG_MASK)
    return np.where(same_sign, same_dist, opp_dist)


def _json_safe_float(val: float | None) -> float | str | None:
    """Convert non-finite floats into JSON-safe strings."""
    if val is None:
        return None
    if math.isnan(val):
        return "nan"
    if math.isinf(val):
        return "inf" if val > 0.0 else "-inf"
    return val


def _json_safe_scalar(
    val: float | int | str | None,
) -> float | int | str | None:
    """Convert a scalar value for strict ``allow_nan=False`` JSON."""
    if isinstance(val, float):
        return _json_safe_float(val)
    return val


def _restore_json_float(val: Any) -> float:
    """Restore a float from ``_json_safe_float`` output."""
    if isinstance(val, str):
        low = val.strip().lower()
        if low == "nan":
            return float("nan")
        if low in ("inf", "+inf", "infinity"):
            return float("inf")
        if low in ("-inf", "-infinity"):
            return float("-inf")
    return float(val)


def _restore_json_opt_float(val: Any) -> float | None:
    """Restore an optional float from JSON."""
    if val is None:
        return None
    return _restore_json_float(val)


def _first_diff_to_dict(diff: FirstDiff | None) -> dict[str, Any] | None:
    """Serialize ``FirstDiff`` into a JSON-safe dictionary."""
    if diff is None:
        return None
    return {
        "part": diff.part,
        "kind": diff.kind,
        "model_number": diff.model_number,
        "row_index": diff.row_index,
        "run_row_index": diff.run_row_index,
        "column": diff.column,
        "ref_value": _json_safe_scalar(diff.ref_value),
        "run_value": _json_safe_scalar(diff.run_value),
        "abs_diff": _json_safe_float(diff.abs_diff),
        "rel_diff": _json_safe_float(diff.rel_diff),
        "ulp_diff": diff.ulp_diff,
    }


def _first_diff_from_dict(raw: dict[str, Any] | None) -> FirstDiff | None:
    """Deserialize ``FirstDiff`` from ``_first_diff_to_dict``."""
    if raw is None:
        return None
    kind = str(raw["kind"])
    raw_ref = raw.get("ref_value")
    raw_run = raw.get("run_value")
    if kind in ("value", "non_finite"):
        raw_ref = _restore_json_opt_float(raw_ref)
        raw_run = _restore_json_opt_float(raw_run)
    return FirstDiff(
        part=str(raw["part"]),
        kind=kind,
        model_number=(
            int(raw["model_number"])
            if raw.get("model_number") is not None
            else None
        ),
        row_index=int(raw["row_index"]),
        run_row_index=(
            int(raw["run_row_index"])
            if raw.get("run_row_index") is not None
            else None
        ),
        column=str(raw["column"]),
        ref_value=raw_ref,
        run_value=raw_run,
        abs_diff=_restore_json_opt_float(raw.get("abs_diff")),
        rel_diff=_restore_json_opt_float(raw.get("rel_diff")),
        ulp_diff=(
            int(raw["ulp_diff"]) if raw.get("ulp_diff") is not None else None
        ),
    )


def _header_diff_to_dict(diff: HeaderDiff) -> dict[str, Any]:
    """Serialize ``HeaderDiff`` into a strict JSON-safe dictionary."""
    return {
        "part": diff.part,
        "key": diff.key,
        "kind": diff.kind,
        "ref_value": _json_safe_scalar(diff.ref_value),
        "run_value": _json_safe_scalar(diff.run_value),
        "abs_diff": _json_safe_float(diff.abs_diff),
        "rel_diff": _json_safe_float(diff.rel_diff),
        "ulp_diff": diff.ulp_diff,
    }


def _parse_header_diff_kind(value: Any) -> HeaderDiffKind:
    """Validate and narrow a serialized ``HeaderDiffKind`` value."""
    s = str(value)
    if s not in _VALID_HEADER_DIFF_KINDS:
        raise ValueError(f"invalid header diff kind: {s!r}")
    return cast(HeaderDiffKind, s)


def _header_diff_from_dict(raw: dict[str, Any]) -> HeaderDiff:
    """Deserialize ``HeaderDiff`` from ``_header_diff_to_dict``."""
    kind = _parse_header_diff_kind(raw["kind"])
    raw_ref = raw.get("ref_value")
    raw_run = raw.get("run_value")
    if kind == "non_finite":
        raw_ref = _restore_json_opt_float(raw_ref)
        raw_run = _restore_json_opt_float(raw_run)
    return HeaderDiff(
        part=str(raw["part"]),
        key=str(raw["key"]),
        kind=kind,
        ref_value=raw_ref,
        run_value=raw_run,
        abs_diff=_restore_json_opt_float(raw.get("abs_diff")),
        rel_diff=_restore_json_opt_float(raw.get("rel_diff")),
        ulp_diff=(
            int(raw["ulp_diff"]) if raw.get("ulp_diff") is not None else None
        ),
    )


_DEFAULT_IGNORED_HEADER_TUPLE: tuple[str, ...] = tuple(
    sorted(DEFAULT_IGNORED_HEADER_KEYS)
)


def _can_slim_part(part: PartComparison) -> bool:
    """Return True when ``part`` is bit-identical with no extra diagnostics."""
    return (
        part.bit_identical is True
        and not part.columns_only_in_ref
        and not part.columns_only_in_run
        and not part.differing_columns
        and not part.header_diffs
        and part.error == ""
    )


def _can_slim_full(comp: FullHistoryComparison) -> bool:
    """Return True when ``comp`` and all parts are purely bit-identical."""
    return (
        comp.bit_identical is True
        and not comp.columns_only_in_ref
        and not comp.columns_only_in_run
        and not comp.differing_columns
        and not comp.extra_run_files
        and not comp.header_diffs
        and comp.error == ""
        and all(_can_slim_part(part) for part in comp.parts)
    )


def part_comparison_to_dict(
    part: PartComparison,
    *,
    slim_bit_identical: bool = False,
) -> dict[str, Any]:
    """Serialize a ``PartComparison`` into a strict JSON-safe dictionary.

    Args:
        part: ``PartComparison`` instance to serialize.
        slim_bit_identical: When ``True`` and ``part`` is purely bit-identical
            with zero column/header/error diagnostics, omit redundant column
            name lists and all-zero per-column diff maps.

    Returns:
        Strict JSON-safe dictionary representation of ``part``.
    """
    if slim_bit_identical and _can_slim_part(part):
        out: dict[str, Any] = {
            "part": part.part,
            "ref_path": part.ref_path,
            "run_path": part.run_path,
            "reference_kind": part.reference_kind,
            "status": part.status,
            "bit_identical": part.bit_identical,
            "byte_identical": part.byte_identical,
            "ref_rows": part.ref_rows,
            "run_rows": part.run_rows,
            "compared_rows": part.compared_rows,
            "identical_rows": part.identical_rows,
            "total_ref_rows": part.ref_rows,
            "total_run_rows": part.run_rows,
            "total_ref_cols": part.total_ref_cols,
            "total_run_cols": part.total_run_cols,
            "shared_cols": part.shared_cols,
            "identical_cols": part.identical_cols,
            "first_diff": _first_diff_to_dict(part.first_diff),
        }
        if tuple(part.ignored_header_keys) != _DEFAULT_IGNORED_HEADER_TUPLE:
            out["ignored_header_keys"] = list(part.ignored_header_keys)
        return out
    return {
        "part": part.part,
        "ref_path": part.ref_path,
        "run_path": part.run_path,
        "reference_kind": part.reference_kind,
        "status": part.status,
        "bit_identical": part.bit_identical,
        "byte_identical": part.byte_identical,
        "ref_rows": part.ref_rows,
        "run_rows": part.run_rows,
        "compared_rows": part.compared_rows,
        "identical_rows": part.identical_rows,
        "total_ref_rows": part.ref_rows,
        "total_run_rows": part.run_rows,
        "ref_columns": list(part.ref_columns),
        "run_columns": list(part.run_columns),
        "total_ref_cols": part.total_ref_cols,
        "total_run_cols": part.total_run_cols,
        "columns_only_in_ref": list(part.columns_only_in_ref),
        "columns_only_in_run": list(part.columns_only_in_run),
        "shared_cols": part.shared_cols,
        "identical_cols": part.identical_cols,
        "first_diff": _first_diff_to_dict(part.first_diff),
        "header_diffs": [_header_diff_to_dict(h) for h in part.header_diffs],
        "ignored_header_keys": list(part.ignored_header_keys),
        "max_abs_diff_per_col": {
            k: _json_safe_float(v) for k, v in part.max_abs_diff_per_col.items()
        },
        "max_rel_diff_per_col": {
            k: _json_safe_float(v) for k, v in part.max_rel_diff_per_col.items()
        },
        "max_ulp_diff_per_col": dict(part.max_ulp_diff_per_col),
        "differing_columns": list(part.differing_columns),
        "error": part.error,
    }


def _parse_status(value: Any) -> StatusType:
    """Validate and narrow a serialized comparison status value."""
    s = str(value)
    if s not in _VALID_STATUSES:
        raise ValueError(f"invalid full-history comparison status: {s!r}")
    return cast(StatusType, s)


def _parse_ref_kind(value: Any) -> ReferenceKind:
    """Validate and narrow a serialized reference_kind value."""
    s = str(value)
    if s not in _VALID_REF_KINDS:
        raise ValueError(f"invalid reference_kind: {s!r}")
    return cast(ReferenceKind, s)


def part_comparison_from_dict(raw: dict[str, Any]) -> PartComparison:
    """Deserialize a ``PartComparison`` from ``part_comparison_to_dict``."""
    ref_columns = tuple(str(c) for c in raw.get("ref_columns", ()))
    run_columns = tuple(str(c) for c in raw.get("run_columns", ()))
    raw_ref_total = raw.get("total_ref_cols")
    raw_run_total = raw.get("total_run_cols")
    stored_ref_cols = (
        int(raw_ref_total)
        if not ref_columns and raw_ref_total is not None
        else None
    )
    stored_run_cols = (
        int(raw_run_total)
        if not run_columns and raw_run_total is not None
        else None
    )
    return PartComparison(
        part=str(raw["part"]),
        ref_path=(
            str(raw["ref_path"]) if raw.get("ref_path") is not None else None
        ),
        run_path=(
            str(raw["run_path"]) if raw.get("run_path") is not None else None
        ),
        reference_kind=_parse_ref_kind(raw.get("reference_kind", "full")),
        status=_parse_status(raw["status"]),
        bit_identical=bool(raw["bit_identical"]),
        byte_identical=bool(raw["byte_identical"]),
        ref_rows=int(raw["ref_rows"]),
        run_rows=int(raw["run_rows"]),
        compared_rows=int(raw["compared_rows"]),
        identical_rows=int(raw["identical_rows"]),
        ref_columns=ref_columns,
        run_columns=run_columns,
        columns_only_in_ref=tuple(
            str(c) for c in raw.get("columns_only_in_ref", ())
        ),
        columns_only_in_run=tuple(
            str(c) for c in raw.get("columns_only_in_run", ())
        ),
        shared_cols=int(raw["shared_cols"]),
        identical_cols=int(raw["identical_cols"]),
        first_diff=_first_diff_from_dict(raw.get("first_diff")),
        max_abs_diff_per_col={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("max_abs_diff_per_col", {})).items()
        },
        max_rel_diff_per_col={
            str(k): _restore_json_opt_float(v)
            for k, v in dict(raw.get("max_rel_diff_per_col", {})).items()
        },
        max_ulp_diff_per_col={
            str(k): (int(v) if v is not None else None)
            for k, v in dict(raw.get("max_ulp_diff_per_col", {})).items()
        },
        differing_columns=tuple(
            str(c) for c in raw.get("differing_columns", ())
        ),
        error=str(raw.get("error", "")),
        header_diffs=tuple(
            _header_diff_from_dict(h) for h in raw.get("header_diffs", ())
        ),
        ignored_header_keys=tuple(
            str(k)
            for k in raw.get(
                "ignored_header_keys", sorted(DEFAULT_IGNORED_HEADER_KEYS)
            )
        ),
        _stored_total_ref_cols=stored_ref_cols,
        _stored_total_run_cols=stored_run_cols,
    )


def comparison_to_dict(
    comp: FullHistoryComparison,
    *,
    slim_bit_identical: bool = False,
) -> dict[str, Any]:
    """Serialize a ``FullHistoryComparison`` into a strict JSON-safe dict.

    Args:
        comp: ``FullHistoryComparison`` instance to serialize.
        slim_bit_identical: When ``True`` and ``comp`` is purely bit-identical
            with zero column/file/header/error diagnostics across all parts,
            omit redundant per-column diff maps, part column-name lists, and
            empty diagnostic fields.

    Returns:
        Strict JSON-safe dictionary representation of ``comp``.
    """
    if slim_bit_identical and _can_slim_full(comp):
        out: dict[str, Any] = {
            "suite": comp.suite,
            "case": comp.case,
            "status": comp.status,
            "bit_identical": comp.bit_identical,
            "byte_identical": comp.byte_identical,
            "prefix_only": comp.prefix_only,
            "exact_row_match": comp.exact_row_match,
            "include_astero_tracks": comp.include_astero_tracks,
            "judged_part": comp.judged_part,
            "identical_rows": comp.identical_rows,
            "total_ref_rows": comp.total_ref_rows,
            "total_run_rows": comp.total_run_rows,
            "compared_rows": comp.compared_rows,
            "identical_cols": comp.identical_cols,
            "total_ref_cols": comp.total_ref_cols,
            "total_run_cols": comp.total_run_cols,
            "first_diff": _first_diff_to_dict(comp.first_diff),
            "parts": [
                part_comparison_to_dict(p, slim_bit_identical=True)
                for p in comp.parts
            ],
        }
        if tuple(comp.ignored_header_keys) != _DEFAULT_IGNORED_HEADER_TUPLE:
            out["ignored_header_keys"] = list(comp.ignored_header_keys)
        return out
    return {
        "suite": comp.suite,
        "case": comp.case,
        "status": comp.status,
        "bit_identical": comp.bit_identical,
        "byte_identical": comp.byte_identical,
        "prefix_only": comp.prefix_only,
        "exact_row_match": comp.exact_row_match,
        "include_astero_tracks": comp.include_astero_tracks,
        "ignored_header_keys": list(comp.ignored_header_keys),
        "judged_part": comp.judged_part,
        "identical_rows": comp.identical_rows,
        "total_ref_rows": comp.total_ref_rows,
        "total_run_rows": comp.total_run_rows,
        "compared_rows": comp.compared_rows,
        "identical_cols": comp.identical_cols,
        "total_ref_cols": comp.total_ref_cols,
        "total_run_cols": comp.total_run_cols,
        "columns_only_in_ref": list(comp.columns_only_in_ref),
        "columns_only_in_run": list(comp.columns_only_in_run),
        "extra_run_files": list(comp.extra_run_files),
        "header_diffs": [_header_diff_to_dict(h) for h in comp.header_diffs],
        "first_diff": _first_diff_to_dict(comp.first_diff),
        "max_abs_diff_per_col": {
            k: _json_safe_float(v) for k, v in comp.max_abs_diff_per_col.items()
        },
        "max_rel_diff_per_col": {
            k: _json_safe_float(v) for k, v in comp.max_rel_diff_per_col.items()
        },
        "max_ulp_diff_per_col": dict(comp.max_ulp_diff_per_col),
        "differing_columns": list(comp.differing_columns),
        "parts": [part_comparison_to_dict(p) for p in comp.parts],
        "error": comp.error,
    }


def comparison_from_dict(raw: dict[str, Any]) -> FullHistoryComparison:
    """Deserialize a ``FullHistoryComparison`` from ``comparison_to_dict``."""
    return FullHistoryComparison(
        suite=str(raw["suite"]),
        case=str(raw["case"]),
        status=_parse_status(raw["status"]),
        bit_identical=bool(raw["bit_identical"]),
        byte_identical=bool(raw["byte_identical"]),
        judged_part=(
            str(raw["judged_part"])
            if raw.get("judged_part") is not None
            else None
        ),
        identical_rows=int(raw["identical_rows"]),
        total_ref_rows=int(raw["total_ref_rows"]),
        total_run_rows=int(raw["total_run_rows"]),
        compared_rows=int(raw["compared_rows"]),
        identical_cols=int(raw["identical_cols"]),
        total_ref_cols=int(raw["total_ref_cols"]),
        total_run_cols=int(raw["total_run_cols"]),
        columns_only_in_ref=tuple(
            str(c) for c in raw.get("columns_only_in_ref", ())
        ),
        columns_only_in_run=tuple(
            str(c) for c in raw.get("columns_only_in_run", ())
        ),
        first_diff=_first_diff_from_dict(raw.get("first_diff")),
        max_abs_diff_per_col={
            str(k): _restore_json_float(v)
            for k, v in dict(raw.get("max_abs_diff_per_col", {})).items()
        },
        max_rel_diff_per_col={
            str(k): _restore_json_opt_float(v)
            for k, v in dict(raw.get("max_rel_diff_per_col", {})).items()
        },
        max_ulp_diff_per_col={
            str(k): (int(v) if v is not None else None)
            for k, v in dict(raw.get("max_ulp_diff_per_col", {})).items()
        },
        differing_columns=tuple(
            str(c) for c in raw.get("differing_columns", ())
        ),
        parts=tuple(part_comparison_from_dict(p) for p in raw.get("parts", ())),
        error=str(raw.get("error", "")),
        prefix_only=bool(raw.get("prefix_only", False)),
        exact_row_match=bool(raw.get("exact_row_match", True)),
        extra_run_files=tuple(str(f) for f in raw.get("extra_run_files", ())),
        header_diffs=tuple(
            _header_diff_from_dict(h) for h in raw.get("header_diffs", ())
        ),
        ignored_header_keys=tuple(
            str(k)
            for k in raw.get(
                "ignored_header_keys", sorted(DEFAULT_IGNORED_HEADER_KEYS)
            )
        ),
        include_astero_tracks=bool(raw.get("include_astero_tracks", True)),
    )
