#!/usr/bin/env python3
"""Score engine departures against self-convergence, conservation, and cost.

Supports both 2-level (``base``/``fine``) and arbitrary-length resolution
ladders (e.g. ``<case>.<variant>.m<1|0.7|0.5|0.35|0.25>``) using saved
``star_run`` output directories (``LOGS/history.data``, plus optional
``steps.tsv`` and ``energy.tsv``).

Unavailable files or all-NaN columns are reported as ``None`` / ``"n/a"`` and
never filled with synthetic values.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import re
import sys
from typing import Any

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import case_checks  # noqa: E402

DEFAULT_XC_TARGETS: tuple[float, ...] = (0.5, 0.3, 0.1, 0.01)
DEFAULT_YC_TARGETS: tuple[float, ...] = (0.8, 0.5, 0.2, 0.05)
H_EXHAUSTION_LIMIT = 1.0e-3
OBSERVABLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("log_L", ("log_L",)),
    ("log_Teff", ("log_Teff",)),
    ("log_Tc", ("log_cntr_T", "log_center_T")),
)
MESH_TAG_RE = re.compile(r"^m(\d+(?:\.\d+)?)$")


def _parse_float(raw: str) -> float:
    text = raw.strip().replace("D", "E").replace("d", "e")
    return float(text)


def _finite_max_abs(values: list[float]) -> float | None:
    finite = [abs(v) for v in values if math.isfinite(v)]
    return max(finite) if finite else None


def _pick_column(
    table: dict[str, list[float]], aliases: tuple[str, ...]
) -> list[float] | None:
    for name in aliases:
        if name in table:
            return table[name]
    return None


def read_history(path: pathlib.Path) -> dict[str, list[float]]:
    """Read a MESA-format ``LOGS/history.data`` into column lists.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file lacks the expected 6-line MESA header or has
            a malformed row.
    """
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: expected MESA history header + data rows")
    cols = lines[5].split()
    if not cols:
        raise ValueError(f"{path}: empty column header on line 6")
    data: list[list[float]] = [[] for _ in cols]
    for lineno, line in enumerate(lines[6:], start=7):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != len(cols):
            raise ValueError(
                f"{path}:{lineno}: expected {len(cols)} columns, "
                f"got {len(parts)}"
            )
        for idx, tok in enumerate(parts):
            data[idx].append(_parse_float(tok))
    return dict(zip(cols, data, strict=True))


@dataclasses.dataclass(frozen=True)
class TsvTable:
    """Parsed TSV table with 1-based source line numbers and tail status."""

    columns: dict[str, list[str]]
    line_numbers: list[int]
    incomplete_last_line: int


def read_tsv(path: pathlib.Path) -> TsvTable:
    """Strictly parse a tab-separated file, skipping ``#`` comment lines.

    Raises ``ValueError`` naming ``path`` and the 1-based line number on any
    mismatched row length except the very last non-empty line, which is
    counted in ``incomplete_last_line`` and skipped.
    """
    raw_entries: list[tuple[int, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            raw_entries.append((lineno, line))
    if not raw_entries:
        return TsvTable(columns={}, line_numbers=[], incomplete_last_line=0)
    header = next(csv.reader([raw_entries[0][1]], delimiter="\t"))
    out: dict[str, list[str]] = {col: [] for col in header}
    line_numbers: list[int] = []
    incomplete_last_line = 0
    data_entries = raw_entries[1:]
    last_idx = len(data_entries) - 1
    for idx, (lineno, line) in enumerate(data_entries):
        row = next(csv.reader([line], delimiter="\t"))
        if len(row) != len(header):
            if idx == last_idx:
                incomplete_last_line = 1
                continue
            raise ValueError(
                f"{path}:{lineno}: expected {len(header)} columns, "
                f"got {len(row)}"
            )
        line_numbers.append(lineno)
        for col, val in zip(header, row, strict=True):
            out[col].append(val)
    return TsvTable(
        columns=out,
        line_numbers=line_numbers,
        incomplete_last_line=incomplete_last_line,
    )


def _float_col(tsv: TsvTable, name: str) -> list[float]:
    if name not in tsv.columns:
        return []
    out: list[float] = []
    for raw in tsv.columns[name]:
        try:
            out.append(_parse_float(raw))
        except ValueError:
            out.append(math.nan)
    return out


def _int_col(tsv: TsvTable, name: str, path: pathlib.Path) -> list[int]:
    if name not in tsv.columns:
        return []
    out: list[int] = []
    for lineno, raw in zip(tsv.line_numbers, tsv.columns[name], strict=True):
        try:
            out.append(int(raw.strip()))
        except ValueError as exc:
            raise ValueError(
                f"{path}:{lineno}: column {name!r} invalid int {raw!r}"
            ) from exc
    return out


def _interp_row(
    hist: dict[str, list[float]], i0: int, i1: int, w: float
) -> dict[str, float]:
    age = hist["star_age"]
    point: dict[str, float] = {
        "star_age": age[i0] + w * (age[i1] - age[i0]),
    }
    for key, aliases in OBSERVABLES:
        col = _pick_column(hist, aliases)
        if col is not None and len(col) > i1:
            point[key] = col[i0] + w * (col[i1] - col[i0])
    return point


def _interp_at_xc(
    hist: dict[str, list[float]], xc: float
) -> dict[str, float] | None:
    xh = hist.get("center_h1")
    age = hist.get("star_age")
    if not xh or not age or len(xh) != len(age):
        return None
    idx = next(
        (i for i, v in enumerate(xh) if math.isfinite(v) and v <= xc), None
    )
    if idx is None:
        return None
    if idx == 0:
        return _interp_row(hist, 0, 0, 0.0)
    dx = xh[idx - 1] - xh[idx]
    w = 0.0 if dx == 0.0 else (xh[idx - 1] - xc) / dx
    return _interp_row(hist, idx - 1, idx, w)


def _interp_at_yc(
    hist: dict[str, list[float]], yc: float
) -> dict[str, float] | None:
    yhe = hist.get("center_he4")
    age = hist.get("star_age")
    xh = hist.get("center_h1")
    if not yhe or not age or len(yhe) != len(age):
        return None
    start = 0
    if xh and len(xh) == len(age):
        ex = next(
            (
                i
                for i, v in enumerate(xh)
                if math.isfinite(v) and v <= H_EXHAUSTION_LIMIT
            ),
            None,
        )
        if ex is None:
            return None
        start = ex
    idx = next(
        (
            i
            for i in range(start, len(yhe))
            if math.isfinite(yhe[i]) and yhe[i] <= yc
        ),
        None,
    )
    if idx is None:
        return None
    if idx == start:
        return _interp_row(hist, start, start, 0.0)
    dy = yhe[idx - 1] - yhe[idx]
    w = 0.0 if dy == 0.0 else (yhe[idx - 1] - yc) / dy
    return _interp_row(hist, idx - 1, idx, w)


def _interp_at_log_teff(
    hist: dict[str, list[float]], log_teff: float
) -> dict[str, float] | None:
    """Interpolate at the first downward crossing ``log_Teff <= target``.

    Intended for monotone cooling tracks (e.g. C/O white dwarfs where
    ``center_h1 == center_he4 == 0``). Returns ``None`` if the track starts
    strictly below ``log_teff``, never reaches ``log_teff``, or has a
    non-finite left bracket value.
    """
    lt = hist.get("log_Teff")
    age = hist.get("star_age")
    if not lt or not age or len(lt) != len(age):
        return None
    if math.isfinite(lt[0]) and lt[0] < log_teff:
        return None
    idx = next(
        (i for i, v in enumerate(lt) if math.isfinite(v) and v <= log_teff),
        None,
    )
    if idx is None:
        return None
    if idx == 0:
        return _interp_row(hist, 0, 0, 0.0)
    if not math.isfinite(lt[idx - 1]):
        return None
    dt = lt[idx - 1] - lt[idx]
    w = 0.0 if dt == 0.0 else (lt[idx - 1] - log_teff) / dt
    return _interp_row(hist, idx - 1, idx, w)


def _end_point(hist: dict[str, list[float]]) -> dict[str, float] | None:
    age = hist.get("star_age")
    if not age:
        return None
    last = len(age) - 1
    return _interp_row(hist, last, last, 0.0)


def _detect_run_error(run_dir: pathlib.Path) -> str | None:
    log_path = run_dir.with_suffix(run_dir.suffix + ".log")
    if not log_path.is_file():
        return None
    for line in log_path.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines():
        s = line.strip()
        if s.startswith("Error:") or "panicked at" in s:
            return s
    return None


def _is_run_finished(run_dir: pathlib.Path) -> bool:
    """Return ``False`` when ``run.txt`` records an early/errored stop."""
    run_txt_path = run_dir / "run.txt"
    if not run_txt_path.is_file():
        return _detect_run_error(run_dir) is None
    text = run_txt_path.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"(?m)^mode [^;]+;\s*stop:\s*(.+)$", text)
    if match is None:
        return False
    stop_low = match.group(1).strip().lower()
    if (
        stop_low.startswith("max_steps")
        or stop_low.startswith("engine error")
        or "timeout" in stop_low
        or "panicked" in stop_low
    ):
        return False
    return True


@dataclasses.dataclass(frozen=True)
class RunSummary:
    """Summary statistics extracted from one ``star_run`` output directory."""

    label: str
    path: str
    rows: int
    mean_zones: float | None
    end_zones: int | None
    end_age: float | None
    end_xc: float | None
    end_yc: float | None
    end_log_l: float | None
    end_log_teff: float | None
    end_log_tc: float | None
    steps: int | None
    retries_total: int | None
    max_retries_per_step: int | None
    retry_rate: float | None
    iterations_total: int | None
    residuals_total: int | None
    jacobians_total: int | None
    wall_s: float | None
    energy_conservative_max_abs: float | None
    energy_error_max_abs: float | None
    energy_remap_max_abs: float | None
    energy_unmeasured_total: int | None
    step_energy_err_max_abs: float | None
    species_remap_dm_max_abs: float | None
    species_remap_dx_max_abs: float | None
    incomplete_tsv_lines: int
    checkpoints: dict[str, dict[str, float]]
    end_point: dict[str, float] | None
    case_own_check: str = "—"


@dataclasses.dataclass(frozen=True)
class DiffAtPoint:
    """Difference ``lhs - rhs`` at one matched checkpoint or ``end``."""

    key: str
    dage_pct: float | None
    dlog_l: float | None
    dlog_teff: float | None
    dlog_tc: float | None


@dataclasses.dataclass(frozen=True)
class LevelError:
    """Error of one ladder level against the variant's finest valid run."""

    label: str
    diffs: list[DiffAtPoint]
    end_diff: DiffAtPoint | None
    max_abs_dage_pct: float | None
    max_abs_dlog_l: float | None
    max_abs_dlog_teff: float | None
    max_abs_dlog_tc: float | None
    wall_s: float | None
    iterations_total: int | None
    mean_zones: float | None


@dataclasses.dataclass(frozen=True)
class VariantLadder:
    """Full resolution ladder and self-convergence metrics for one variant."""

    levels: list[RunSummary]
    excluded: list[tuple[str, str]]
    ref_label: str
    errors: list[LevelError]
    base_err: LevelError | None


@dataclasses.dataclass(frozen=True)
class EqualErrorCost:
    """Cost of ``on`` vs ``off`` interpolated at a shared target error."""

    target_dage_pct: float | None
    status: str
    wall_s: float | None
    iterations: float | None
    mean_zones: float | None
    off_wall_s: float | None
    off_iterations: float | None
    off_mean_zones: float | None
    wall_ratio_vs_off_base: float | None
    iter_ratio_vs_off_base: float | None


@dataclasses.dataclass(frozen=True)
class CaseScorecard:
    """Complete departure scorecard for one stellar case."""

    case: str
    off_label: str
    on_label: str
    off: VariantLadder
    on: VariantLadder
    shift_fine: list[DiffAtPoint]
    shift_fine_end: DiffAtPoint | None
    shift_fine_max_dage_pct: float | None
    ranking_status: str
    equal_error_cost: EqualErrorCost
    cost_ratio_wall_base: float | None
    cost_ratio_iters_base: float | None


def _resolve_history_path(run_dir: pathlib.Path) -> pathlib.Path:
    """Resolve `history.data` via `case_result.json` `history_files` first."""
    meta_path = run_dir / "case_result.json"
    missing: list[str] = []
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"WARNING: failed to parse {meta_path}: {exc}",
                file=sys.stderr,
            )
            meta = {}
        entries = meta.get("history_files") if isinstance(meta, dict) else None
        if isinstance(entries, list):
            for raw in entries:
                if not isinstance(raw, str) or not raw.strip():
                    continue
                cand = run_dir / raw.strip()
                if cand.is_file():
                    return cand
                missing.append(raw.strip())
    if missing:
        print(
            f"WARNING: case_result.json lists missing history file(s) "
            f"{missing} under {run_dir}",
            file=sys.stderr,
        )
    hist_path = run_dir / "LOGS" / "history.data"
    if hist_path.is_file():
        return hist_path
    return run_dir / "history.data"


def summarize_run(
    run_dir: pathlib.Path,
    *,
    label: str = "",
    xc_targets: tuple[float, ...] = DEFAULT_XC_TARGETS,
    yc_targets: tuple[float, ...] = DEFAULT_YC_TARGETS,
    log_teff_targets: tuple[float, ...] = (),
    case: str | None = None,
    test_suite_dir: pathlib.Path | None = None,
) -> RunSummary:
    """Parse one saved ``star_run`` directory into a :class:`RunSummary`."""
    hist_path = _resolve_history_path(run_dir)
    hist = read_history(hist_path)

    age_col = hist.get("star_age", [])
    nz_col = hist.get("num_zones", [])
    xc_col = hist.get("center_h1", [])
    yc_col = hist.get("center_he4", [])
    ll_col = _pick_column(hist, ("log_L",))
    lt_col = _pick_column(hist, ("log_Teff",))
    tc_col = _pick_column(hist, ("log_cntr_T", "log_center_T"))

    rows = len(age_col)
    mean_zones = (sum(nz_col) / len(nz_col)) if nz_col else None
    end_zones = round(nz_col[-1]) if nz_col else None

    steps_path = run_dir / "steps.tsv"
    steps: int | None = None
    retries_total: int | None = None
    max_retries_per_step: int | None = None
    retry_rate: float | None = None
    iterations_total: int | None = None
    residuals_total: int | None = None
    jacobians_total: int | None = None
    wall_s: float | None = None
    step_energy_err_max_abs: float | None = None
    species_remap_dm_max_abs: float | None = None
    species_remap_dx_max_abs: float | None = None
    incomplete_tsv_lines = 0

    if steps_path.is_file():
        st = read_tsv(steps_path)
        incomplete_tsv_lines += st.incomplete_last_line
        tries = _int_col(st, "tries", steps_path)
        if tries:
            retries_list = [max(t - 1, 0) for t in tries]
            steps = len(tries)
            retries_total = sum(retries_list)
            max_retries_per_step = max(retries_list)
            retry_rate = retries_total / steps
        iters = _int_col(st, "iterations", steps_path)
        if iters:
            iterations_total = sum(iters)
            if steps is None:
                steps = len(iters)
        res = _int_col(st, "residuals", steps_path)
        if res:
            residuals_total = sum(res)
        jac = _int_col(st, "jacobians", steps_path)
        if jac:
            jacobians_total = sum(jac)
        walls = _float_col(st, "wall_s")
        finite_walls = [w for w in walls if math.isfinite(w)]
        if finite_walls:
            wall_s = sum(finite_walls)
        step_energy_err_max_abs = _finite_max_abs(
            _float_col(st, "step_energy_err")
        )
        species_remap_dm_max_abs = _finite_max_abs(_float_col(st, "remap_dm"))
        species_remap_dx_max_abs = _finite_max_abs(_float_col(st, "remap_dX"))
    elif hist.get("num_retries"):
        nr = [max(round(v), 0) for v in hist["num_retries"]]
        retries_total = max(nr)
        if rows > 0:
            steps = rows
            retry_rate = retries_total / steps

    energy_path = run_dir / "energy.tsv"
    energy_conservative_max_abs: float | None = None
    energy_error_max_abs: float | None = None
    energy_remap_max_abs: float | None = None
    energy_unmeasured_total: int | None = None
    if energy_path.is_file():
        en = read_tsv(energy_path)
        incomplete_tsv_lines += en.incomplete_last_line
        energy_conservative_max_abs = _finite_max_abs(
            _float_col(en, "conservative_abs")
        )
        energy_error_max_abs = _finite_max_abs(_float_col(en, "error_abs"))
        energy_remap_max_abs = _finite_max_abs(_float_col(en, "remap_abs"))
        unmeas = _int_col(en, "unmeasured", energy_path)
        if unmeas:
            energy_unmeasured_total = sum(unmeas)

    checkpoints: dict[str, dict[str, float]] = {}
    for xc in xc_targets:
        pt = _interp_at_xc(hist, xc)
        if pt is not None:
            checkpoints[f"Xc={xc:g}"] = pt
    for yc in yc_targets:
        pt = _interp_at_yc(hist, yc)
        if pt is not None:
            checkpoints[f"Yc={yc:g}"] = pt
    for lt in log_teff_targets:
        pt = _interp_at_log_teff(hist, lt)
        if pt is not None:
            checkpoints[f"logTeff={lt:g}"] = pt

    own_check = (
        case_checks.evaluate_case_dir(
            case,
            run_dir,
            test_suite_dir=test_suite_dir,
            finished=_is_run_finished(run_dir),
        ).summary
        if case is not None
        else "—"
    )

    return RunSummary(
        label=label or run_dir.name,
        path=str(run_dir),
        rows=rows,
        mean_zones=mean_zones,
        end_zones=end_zones,
        end_age=age_col[-1] if age_col else None,
        end_xc=xc_col[-1] if xc_col else None,
        end_yc=yc_col[-1] if yc_col else None,
        end_log_l=ll_col[-1] if ll_col else None,
        end_log_teff=lt_col[-1] if lt_col else None,
        end_log_tc=tc_col[-1] if tc_col else None,
        steps=steps,
        retries_total=retries_total,
        max_retries_per_step=max_retries_per_step,
        retry_rate=retry_rate,
        iterations_total=iterations_total,
        residuals_total=residuals_total,
        jacobians_total=jacobians_total,
        wall_s=wall_s,
        energy_conservative_max_abs=energy_conservative_max_abs,
        energy_error_max_abs=energy_error_max_abs,
        energy_remap_max_abs=energy_remap_max_abs,
        energy_unmeasured_total=energy_unmeasured_total,
        step_energy_err_max_abs=step_energy_err_max_abs,
        species_remap_dm_max_abs=species_remap_dm_max_abs,
        species_remap_dx_max_abs=species_remap_dx_max_abs,
        incomplete_tsv_lines=incomplete_tsv_lines,
        checkpoints=checkpoints,
        end_point=_end_point(hist),
        case_own_check=own_check,
    )


def _diff_point(
    key: str, lp: dict[str, float], rp: dict[str, float]
) -> DiffAtPoint:
    la = lp.get("star_age")
    ra = rp.get("star_age")
    dage_pct = (
        100.0 * (la - ra) / ra
        if la is not None and ra is not None and ra != 0.0
        else None
    )

    def _d(field: str) -> float | None:
        lv = lp.get(field)
        rv = rp.get(field)
        return (lv - rv) if lv is not None and rv is not None else None

    return DiffAtPoint(
        key=key,
        dage_pct=dage_pct,
        dlog_l=_d("log_L"),
        dlog_teff=_d("log_Teff"),
        dlog_tc=_d("log_Tc"),
    )


def _diff_checkpoints(lhs: RunSummary, rhs: RunSummary) -> list[DiffAtPoint]:
    keys = [k for k in lhs.checkpoints if k in rhs.checkpoints]
    return [
        _diff_point(k, lhs.checkpoints[k], rhs.checkpoints[k]) for k in keys
    ]


def _diff_end(lhs: RunSummary, rhs: RunSummary) -> DiffAtPoint | None:
    if lhs.end_point is None or rhs.end_point is None:
        return None
    return _diff_point("end", lhs.end_point, rhs.end_point)


def _max_abs_attr(diffs: list[DiffAtPoint], attr: str) -> float | None:
    vals = [
        abs(v)
        for d in diffs
        if (v := getattr(d, attr)) is not None and math.isfinite(v)
    ]
    return max(vals) if vals else None


def _build_ladder(
    entries: list[tuple[str, pathlib.Path]],
    xc_targets: tuple[float, ...],
    yc_targets: tuple[float, ...],
    log_teff_targets: tuple[float, ...] = (),
    *,
    case: str | None = None,
    test_suite_dir: pathlib.Path | None = None,
) -> VariantLadder:
    valid: list[RunSummary] = []
    excluded: list[tuple[str, str]] = []
    for label, path in entries:
        err = _detect_run_error(path)
        if err is not None:
            excluded.append((label, err))
            continue
        hist_path = _resolve_history_path(path)
        if not hist_path.is_file():
            excluded.append((label, "missing history.data"))
            continue
        try:
            summary = summarize_run(
                path,
                label=label,
                xc_targets=xc_targets,
                yc_targets=yc_targets,
                log_teff_targets=log_teff_targets,
                case=case,
                test_suite_dir=test_suite_dir,
            )
        except FileNotFoundError as exc:
            excluded.append((label, f"missing file: {exc.filename or exc}"))
            continue
        except ValueError as exc:
            if "expected MESA history header" in str(
                exc
            ) or "empty column header" in str(exc):
                excluded.append((label, f"unfinished history: {exc}"))
                continue
            raise
        valid.append(summary)
    if not valid:
        raise ValueError(f"no valid runs in ladder (excluded={excluded})")
    ref = valid[-1]
    errors: list[LevelError] = []
    for run in valid[:-1]:
        diffs = _diff_checkpoints(run, ref)
        errors.append(
            LevelError(
                label=run.label,
                diffs=diffs,
                end_diff=_diff_end(run, ref),
                max_abs_dage_pct=_max_abs_attr(diffs, "dage_pct"),
                max_abs_dlog_l=_max_abs_attr(diffs, "dlog_l"),
                max_abs_dlog_teff=_max_abs_attr(diffs, "dlog_teff"),
                max_abs_dlog_tc=_max_abs_attr(diffs, "dlog_tc"),
                wall_s=run.wall_s,
                iterations_total=run.iterations_total,
                mean_zones=run.mean_zones,
            )
        )
    return VariantLadder(
        levels=valid,
        excluded=excluded,
        ref_label=ref.label,
        errors=errors,
        base_err=errors[0] if errors else None,
    )


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0 or not math.isfinite(num):
        return None
    return num / den


def _log_interp(
    e_target: float,
    e0: float,
    e1: float,
    c0: float | None,
    c1: float | None,
) -> float | None:
    if c0 is None or c1 is None or c0 <= 0.0 or c1 <= 0.0:
        return None
    if e0 == e1:
        return None
    t = (math.log(e_target) - math.log(e0)) / (math.log(e1) - math.log(e0))
    return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0)))


def _eval_ladder_at_error(
    pts: list[LevelError], errs: list[float], target: float
) -> tuple[float | None, float | None, float | None]:
    if len(pts) == 1:
        p = pts[0]
        it = (
            float(p.iterations_total)
            if p.iterations_total is not None
            else None
        )
        return p.wall_s, it, p.mean_zones
    bracket = next(
        i for i in range(len(errs) - 1) if errs[i] >= target >= errs[i + 1]
    )
    p0, p1 = pts[bracket], pts[bracket + 1]
    e0, e1 = errs[bracket], errs[bracket + 1]
    if target == e0:
        it0 = (
            float(p0.iterations_total)
            if p0.iterations_total is not None
            else None
        )
        return p0.wall_s, it0, p0.mean_zones
    if target == e1:
        it1 = (
            float(p1.iterations_total)
            if p1.iterations_total is not None
            else None
        )
        return p1.wall_s, it1, p1.mean_zones
    it0 = (
        float(p0.iterations_total) if p0.iterations_total is not None else None
    )
    it1 = (
        float(p1.iterations_total) if p1.iterations_total is not None else None
    )
    return (
        _log_interp(target, e0, e1, p0.wall_s, p1.wall_s),
        _log_interp(target, e0, e1, it0, it1),
        _log_interp(target, e0, e1, p0.mean_zones, p1.mean_zones),
    )


def _equal_error_cost(off: VariantLadder, on: VariantLadder) -> EqualErrorCost:
    def _empty(status: str, target: float | None = None) -> EqualErrorCost:
        return EqualErrorCost(
            target, status, None, None, None, None, None, None, None, None
        )

    off_pts = [
        e
        for e in off.errors
        if e.max_abs_dage_pct is not None and e.max_abs_dage_pct > 0.0
    ]
    on_pts = [
        e
        for e in on.errors
        if e.max_abs_dage_pct is not None and e.max_abs_dage_pct > 0.0
    ]
    if not off_pts or not on_pts:
        return _empty("n/a (<1 non-ref level)")
    off_errs = [
        float(e.max_abs_dage_pct)
        for e in off_pts
        if e.max_abs_dage_pct is not None
    ]
    on_errs = [
        float(e.max_abs_dage_pct)
        for e in on_pts
        if e.max_abs_dage_pct is not None
    ]
    if len(off_errs) >= 2 and not all(
        off_errs[i] > off_errs[i + 1] for i in range(len(off_errs) - 1)
    ):
        return _empty("no trend (off)")
    if len(on_errs) >= 2 and not all(
        on_errs[i] > on_errs[i + 1] for i in range(len(on_errs) - 1)
    ):
        return _empty("no trend (on)")
    # Choose the largest error covered by both ladders' ranges.
    lo = max(off_errs[-1], on_errs[-1])
    hi = min(off_errs[0], on_errs[0])
    if lo > hi:
        return _empty("n/a (no overlap)")
    target = hi
    off_w, off_it, off_nz = _eval_ladder_at_error(off_pts, off_errs, target)
    on_w, on_it, on_nz = _eval_ladder_at_error(on_pts, on_errs, target)
    return EqualErrorCost(
        target_dage_pct=target,
        status="interpolated",
        wall_s=on_w,
        iterations=on_it,
        mean_zones=on_nz,
        off_wall_s=off_w,
        off_iterations=off_it,
        off_mean_zones=off_nz,
        wall_ratio_vs_off_base=_ratio(on_w, off_w),
        iter_ratio_vs_off_base=_ratio(on_it, off_it),
    )


def score_case_ladders(
    case: str,
    off_entries: list[tuple[str, pathlib.Path]],
    on_entries: list[tuple[str, pathlib.Path]],
    *,
    off_label: str = "off",
    on_label: str = "on",
    xc_targets: tuple[float, ...] = DEFAULT_XC_TARGETS,
    yc_targets: tuple[float, ...] = DEFAULT_YC_TARGETS,
    log_teff_targets: tuple[float, ...] = (),
    test_suite_dir: pathlib.Path | None = None,
) -> CaseScorecard:
    """Build a :class:`CaseScorecard` from coarsest-to-finest ladders."""
    off = _build_ladder(
        off_entries,
        xc_targets,
        yc_targets,
        log_teff_targets,
        case=case,
        test_suite_dir=test_suite_dir,
    )
    on = _build_ladder(
        on_entries,
        xc_targets,
        yc_targets,
        log_teff_targets,
        case=case,
        test_suite_dir=test_suite_dir,
    )
    off_fine = off.levels[-1]
    on_fine = on.levels[-1]
    shift_fine = _diff_checkpoints(on_fine, off_fine)
    shift_fine_end = _diff_end(on_fine, off_fine)
    shift_max = _max_abs_attr(shift_fine, "dage_pct")
    off_err = (
        off.base_err.max_abs_dage_pct if off.base_err is not None else None
    )
    on_err = on.base_err.max_abs_dage_pct if on.base_err is not None else None
    # Require shift_fine < 0.5 * min(self_err_off, self_err_on) to rank.
    if shift_max is None or off_err is None or on_err is None:
        ranking_status = "n/a"
    elif shift_max >= 0.5 * min(off_err, on_err):
        ranking_status = "cannot rank"
    elif abs(off_err - on_err) < shift_max:
        ranking_status = "tie"
    elif off_err < on_err:
        ranking_status = off_label
    else:
        ranking_status = on_label
    off_b = off.levels[0]
    on_b = on.levels[0]
    off_it_b = (
        float(off_b.iterations_total)
        if off_b.iterations_total is not None
        else None
    )
    on_it_b = (
        float(on_b.iterations_total)
        if on_b.iterations_total is not None
        else None
    )
    return CaseScorecard(
        case=case,
        off_label=off_label,
        on_label=on_label,
        off=off,
        on=on,
        shift_fine=shift_fine,
        shift_fine_end=shift_fine_end,
        shift_fine_max_dage_pct=shift_max,
        ranking_status=ranking_status,
        equal_error_cost=_equal_error_cost(off, on),
        cost_ratio_wall_base=_ratio(on_b.wall_s, off_b.wall_s),
        cost_ratio_iters_base=_ratio(on_it_b, off_it_b),
    )


def score_case(
    case: str,
    off_base_dir: pathlib.Path,
    off_fine_dir: pathlib.Path | None,
    on_base_dir: pathlib.Path,
    on_fine_dir: pathlib.Path | None,
    *,
    off_label: str = "off",
    on_label: str = "on",
    base_label: str = "base",
    fine_label: str = "fine",
    xc_targets: tuple[float, ...] = DEFAULT_XC_TARGETS,
    yc_targets: tuple[float, ...] = DEFAULT_YC_TARGETS,
    log_teff_targets: tuple[float, ...] = (),
    test_suite_dir: pathlib.Path | None = None,
) -> CaseScorecard:
    """Convenience wrapper for 2-level (``base``/``fine``) comparisons."""
    off_entries = [(base_label, off_base_dir)]
    if off_fine_dir is not None:
        off_entries.append((fine_label, off_fine_dir))
    on_entries = [(base_label, on_base_dir)]
    if on_fine_dir is not None:
        on_entries.append((fine_label, on_fine_dir))
    return score_case_ladders(
        case,
        off_entries,
        on_entries,
        off_label=off_label,
        on_label=on_label,
        xc_targets=xc_targets,
        yc_targets=yc_targets,
        log_teff_targets=log_teff_targets,
        test_suite_dir=test_suite_dir,
    )


def _fmt_num(val: float | int | None, spec: str) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, int):
        return str(val)
    if not math.isfinite(val):
        return "n/a"
    return format(val, spec)


def _fmt_ratio(val: float | None) -> str:
    return "n/a" if val is None or not math.isfinite(val) else f"{val:.2f}x"


def format_markdown(cards: list[CaseScorecard]) -> str:
    """Render scorecards as concise markdown tables."""
    lines: list[str] = [
        "| case | variant (base->ref) | self max \\|dage\\| (%) | "
        "self max \\|dlogL\\| | self max \\|dlogTeff\\| | "
        "self max \\|dlogTc\\| | energy cons max | remap dX max | "
        "retries (max/step) | steps | wall (s) | mean nz | excl / inc | "
        "Case's own check |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for card in cards:
        for vlabel, lad in (
            (card.off_label, card.off),
            (card.on_label, card.on),
        ):
            r = lad.levels[0]
            be = lad.base_err
            retries = (
                f"{r.retries_total} ({r.max_retries_per_step})"
                if r.retries_total is not None
                and r.max_retries_per_step is not None
                else _fmt_num(r.retries_total, "d")
            )
            tag = (
                f"`{vlabel}` ({r.label}->{lad.ref_label})"
                if be is not None
                else f"`{vlabel}` ({r.label}, no fine)"
            )
            excl_str = ",".join(lbl for lbl, _ in lad.excluded) or "-"
            inc_str = str(sum(x.incomplete_tsv_lines for x in lad.levels))
            lines.append(
                f"| `{card.case}` | {tag} | "
                f"{_fmt_num(be.max_abs_dage_pct if be else None, '.4f')} | "
                f"{_fmt_num(be.max_abs_dlog_l if be else None, '.5f')} | "
                f"{_fmt_num(be.max_abs_dlog_teff if be else None, '.5f')} | "
                f"{_fmt_num(be.max_abs_dlog_tc if be else None, '.5f')} | "
                f"{_fmt_num(r.energy_conservative_max_abs, '.2e')} | "
                f"{_fmt_num(r.species_remap_dx_max_abs, '.2e')} | "
                f"{retries} | "
                f"{_fmt_num(r.steps, 'd')} | "
                f"{_fmt_num(r.wall_s, '.2f')} | "
                f"{_fmt_num(r.mean_zones, '.0f')} | "
                f"{excl_str} / {inc_str} | "
                f"{r.case_own_check.replace('|', '\\|')} |"
            )
    lines.append("")
    lines.append(
        "| case | shift_fine max \\|dage\\| (%) | end \\|dage\\| (%) | "
        "self_err off / on (%) | ranking | eq-err target (%) | "
        "eq-err cost (on) | eq-err wall ratio | eq-err iter ratio |"
    )
    lines.append("|---|---:|---:|---|---|---:|---|---:|---:|")
    for card in cards:
        oe = (
            card.off.base_err.max_abs_dage_pct
            if card.off.base_err is not None
            else None
        )
        ne = (
            card.on.base_err.max_abs_dage_pct
            if card.on.base_err is not None
            else None
        )
        end_age = (
            abs(card.shift_fine_end.dage_pct)
            if card.shift_fine_end is not None
            and card.shift_fine_end.dage_pct is not None
            else None
        )
        eq = card.equal_error_cost
        eq_desc = (
            f"wall={_fmt_num(eq.wall_s, '.2f')}s "
            f"it={_fmt_num(eq.iterations, '.0f')} "
            f"nz={_fmt_num(eq.mean_zones, '.0f')}"
            if eq.status == "interpolated"
            else eq.status
        )
        lines.append(
            f"| `{card.case}` | "
            f"{_fmt_num(card.shift_fine_max_dage_pct, '.4f')} | "
            f"{_fmt_num(end_age, '.4f')} | "
            f"{_fmt_num(oe, '.4f')} / {_fmt_num(ne, '.4f')} | "
            f"{card.ranking_status} | "
            f"{_fmt_num(eq.target_dage_pct, '.4f')} | "
            f"{eq_desc} | "
            f"{_fmt_ratio(eq.wall_ratio_vs_off_base)} | "
            f"{_fmt_ratio(eq.iter_ratio_vs_off_base)} |"
        )
    return "\n".join(lines) + "\n"


def format_tsv(cards: list[CaseScorecard]) -> str:
    """Render scorecards as a flat TSV ledger (one row per case/variant)."""
    cols = (
        "case",
        "variant",
        "base_label",
        "ref_label",
        "self_max_dage_pct",
        "self_max_dlog_l",
        "self_max_dlog_teff",
        "self_max_dlog_tc",
        "energy_cons_max_abs",
        "energy_err_max_abs",
        "species_remap_dx_max_abs",
        "steps",
        "retries_total",
        "max_retries_per_step",
        "retry_rate",
        "wall_s",
        "mean_zones",
        "excluded",
        "incomplete_tsv_lines",
        "shift_fine_max_dage_pct",
        "ranking_status",
        "eq_err_target_dage_pct",
        "eq_err_status",
        "eq_err_wall_ratio",
        "eq_err_iter_ratio",
        "case_own_check",
    )
    rows = ["\t".join(cols)]
    for card in cards:
        eq = card.equal_error_cost
        for vlabel, lad in (
            (card.off_label, card.off),
            (card.on_label, card.on),
        ):
            r = lad.levels[0]
            be = lad.base_err
            vals = (
                card.case,
                vlabel,
                r.label,
                lad.ref_label,
                _fmt_num(be.max_abs_dage_pct if be else None, ".6f"),
                _fmt_num(be.max_abs_dlog_l if be else None, ".6f"),
                _fmt_num(be.max_abs_dlog_teff if be else None, ".6f"),
                _fmt_num(be.max_abs_dlog_tc if be else None, ".6f"),
                _fmt_num(r.energy_conservative_max_abs, ".3e"),
                _fmt_num(r.energy_error_max_abs, ".3e"),
                _fmt_num(r.species_remap_dx_max_abs, ".3e"),
                _fmt_num(r.steps, "d"),
                _fmt_num(r.retries_total, "d"),
                _fmt_num(r.max_retries_per_step, "d"),
                _fmt_num(r.retry_rate, ".4f"),
                _fmt_num(r.wall_s, ".4f"),
                _fmt_num(r.mean_zones, ".2f"),
                ",".join(lbl for lbl, _ in lad.excluded),
                str(sum(x.incomplete_tsv_lines for x in lad.levels)),
                _fmt_num(card.shift_fine_max_dage_pct, ".6f"),
                card.ranking_status,
                _fmt_num(eq.target_dage_pct, ".6f"),
                eq.status,
                _fmt_num(eq.wall_ratio_vs_off_base, ".4f"),
                _fmt_num(eq.iter_ratio_vs_off_base, ".4f"),
                r.case_own_check.replace("\t", " ").replace("\n", " "),
            )
            rows.append("\t".join(vals))
    return "\n".join(rows) + "\n"


def discover_ladders(
    root: pathlib.Path,
    off_label: str,
    on_label: str,
    base_label: str,
    fine_label: str,
) -> list[
    tuple[
        str,
        list[tuple[str, pathlib.Path]],
        list[tuple[str, pathlib.Path]],
    ]
]:
    """Discover ``m<coeff>`` ladders or ``base``/``fine`` pairs."""
    grouped: dict[str, dict[str, list[tuple[float, str, pathlib.Path]]]] = {}
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        parts = entry.name.split(".")
        if len(parts) < 3:
            continue
        for idx, tok in enumerate(parts):
            if tok not in (off_label, on_label) or idx == 0:
                continue
            tag = ".".join(parts[idx + 1 :])
            match = MESH_TAG_RE.match(tag)
            if match is None:
                continue
            case = ".".join(parts[:idx])
            coeff = float(match.group(1))
            grouped.setdefault(case, {}).setdefault(tok, []).append(
                (coeff, tag, entry)
            )
            break
    if grouped:
        out = []
        for case in sorted(grouped):
            variants = grouped[case]
            if off_label not in variants or on_label not in variants:
                continue
            # Sort coarsest (largest coeff) -> finest (smallest coeff).
            off_e = [
                (lbl, p)
                for _, lbl, p in sorted(
                    variants[off_label], key=lambda item: -item[0]
                )
            ]
            on_e = [
                (lbl, p)
                for _, lbl, p in sorted(
                    variants[on_label], key=lambda item: -item[0]
                )
            ]
            out.append((case, off_e, on_e))
        if out:
            return out

    # Fallback: 2-level <case>.<variant>.<base|fine> or <case>.<off_label>.
    suffix = f".{on_label}.{base_label}"
    quads = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir() or not entry.name.endswith(suffix):
            continue
        case = entry.name[: -len(suffix)]
        off_base = root / f"{case}.{off_label}.{base_label}"
        if not off_base.is_dir():
            off_base = root / f"{case}.{off_label}"
        if not off_base.is_dir():
            continue
        off_e = [(base_label, off_base)]
        off_fine = root / f"{case}.{off_label}.{fine_label}"
        if off_fine.is_dir():
            off_e.append((fine_label, off_fine))
        on_e = [(base_label, entry)]
        on_fine = root / f"{case}.{on_label}.{fine_label}"
        if on_fine.is_dir():
            on_e.append((fine_label, on_fine))
        quads.append((case, off_e, on_e))
    return quads


def _parse_targets(raw: str) -> tuple[float, ...]:
    return tuple(float(x.strip()) for x in raw.split(",") if x.strip())


def _parse_ladder_arg(raw: str) -> list[tuple[str, pathlib.Path]]:
    entries: list[tuple[str, pathlib.Path]] = []
    for item in raw.split(","):
        s = item.strip()
        if not s:
            continue
        p = pathlib.Path(s)
        entries.append((p.name, p))
    return entries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=pathlib.Path, help="Batch run root dir.")
    parser.add_argument(
        "--case", default="case", help="Case name (single mode)."
    )
    parser.add_argument(
        "--off-ladder", help="Comma-separated off dirs (coarse->fine)."
    )
    parser.add_argument(
        "--on-ladder", help="Comma-separated on dirs (coarse->fine)."
    )
    parser.add_argument("--off-base", type=pathlib.Path)
    parser.add_argument("--off-fine", type=pathlib.Path)
    parser.add_argument("--on-base", type=pathlib.Path)
    parser.add_argument("--on-fine", type=pathlib.Path)
    parser.add_argument("--off-label", default="off")
    parser.add_argument("--on-label", default="on")
    parser.add_argument("--base-label", default="base")
    parser.add_argument("--fine-label", default="fine")
    parser.add_argument("--xc", default=None)
    parser.add_argument("--yc", default=None)
    parser.add_argument(
        "--log-teff",
        default="",
        help=(
            "Comma-separated descending log_Teff thresholds (e.g. WDs); "
            "stars crossing log_Teff more than once record the first "
            "downward crossing only."
        ),
    )
    parser.add_argument("--format", choices=("md", "tsv", "json"), default="md")
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument(
        "--test-suite-dir",
        type=pathlib.Path,
        default=None,
        help="Optional MESA star/test_suite dir for case check thresholds.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    log_teff_targets = _parse_targets(args.log_teff)
    xc_targets = (
        _parse_targets(args.xc)
        if args.xc is not None
        else (() if log_teff_targets else DEFAULT_XC_TARGETS)
    )
    yc_targets = (
        _parse_targets(args.yc)
        if args.yc is not None
        else (() if log_teff_targets else DEFAULT_YC_TARGETS)
    )
    cards: list[CaseScorecard] = []
    if args.root is not None:
        discovered = discover_ladders(
            args.root,
            args.off_label,
            args.on_label,
            args.base_label,
            args.fine_label,
        )
        if not discovered:
            print(
                f"no {args.off_label}/{args.on_label} ladders in {args.root}",
                file=sys.stderr,
            )
            return 1
        for case, off_e, on_e in discovered:
            cards.append(
                score_case_ladders(
                    case,
                    off_e,
                    on_e,
                    off_label=args.off_label,
                    on_label=args.on_label,
                    xc_targets=xc_targets,
                    yc_targets=yc_targets,
                    log_teff_targets=log_teff_targets,
                    test_suite_dir=args.test_suite_dir,
                )
            )
    elif args.off_ladder and args.on_ladder:
        cards.append(
            score_case_ladders(
                args.case,
                _parse_ladder_arg(args.off_ladder),
                _parse_ladder_arg(args.on_ladder),
                off_label=args.off_label,
                on_label=args.on_label,
                xc_targets=xc_targets,
                yc_targets=yc_targets,
                log_teff_targets=log_teff_targets,
                test_suite_dir=args.test_suite_dir,
            )
        )
    else:
        if args.off_base is None or args.on_base is None:
            print(
                "specify --root, --off-ladder/--on-ladder, or "
                "--off-base/--on-base",
                file=sys.stderr,
            )
            return 2
        cards.append(
            score_case(
                args.case,
                args.off_base,
                args.off_fine,
                args.on_base,
                args.on_fine,
                off_label=args.off_label,
                on_label=args.on_label,
                base_label=args.base_label,
                fine_label=args.fine_label,
                xc_targets=xc_targets,
                yc_targets=yc_targets,
                log_teff_targets=log_teff_targets,
                test_suite_dir=args.test_suite_dir,
            )
        )

    if args.format == "md":
        text = format_markdown(cards)
    elif args.format == "tsv":
        text = format_tsv(cards)
    else:
        payload: list[dict[str, Any]] = [dataclasses.asdict(c) for c in cards]
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"

    if args.output is not None:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
