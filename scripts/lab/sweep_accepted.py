#!/usr/bin/env python3
"""Run accepted star cases in parallel and write a grouped S1 sweep table.

Reads a `spyres-lab scoreboard` JSON report, runs every accepted `star` case
with `case_run` under a per-case wall-time cap and memory-bounded concurrency,
compares each finished or timed-out run against its MESA reference history at
the same physical point, and writes both a TSV ledger and a markdown table
grouped by stop cause.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import dataclasses
import datetime as dt
import json
import math
import os
import pathlib
import re
import signal
import subprocess
import sys
import time
from typing import Any

_SCRIPT_DIR = str(pathlib.Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import case_checks  # noqa: E402

ACCEPTED_STATES = frozenset(
    {"settings_accepted", "starts_outputs_missing", "start"}
)
GROUP_ORDER: tuple[tuple[str, str], ...] = (
    ("1_reached_termination", "Reached required termination"),
    ("2_max_model_number", "Hit max_steps / max_model_number"),
    ("3_timeout", "Timed out (still advancing)"),
    ("4_mod_species_absent", ".mod species absent from target network"),
    (
        "5_net_change_bucket_nonempty",
        "net_change cannot inject into non-empty Z bucket",
    ),
    (
        "6_network_unsupported",
        "Network species count or reaction kind unsupported",
    ),
    ("7_create_pre_ms_needs_capture", "create_pre_ms needs capture"),
    ("8_engine_error", "Engine error"),
    ("9_other_error", "Other error"),
)
TSV_COLUMNS: tuple[str, ...] = (
    "group",
    "case",
    "start",
    "state",
    "required_termination",
    "how_far",
    "why_stopped",
    "steps_retries",
    "wall_s",
    "diff_same_point",
    "diff_end_vs_end",
    "case_own_check",
)


XC_TARGETS: tuple[float, ...] = (0.5, 0.3, 0.1, 0.01)
TINY_SHIFT_FRACTION = 0.25
RATIO_FLAG_THRESHOLD = 2.0
MAX_AGE_REL_GAP = 0.05
XC_OBSERVABLES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("logL", ("log_L",), "+.5f"),
    ("logTeff", ("log_Teff",), "+.5f"),
    ("logTc", ("log_cntr_T", "log_center_T"), "+.5f"),
)


@dataclasses.dataclass(frozen=True)
class XcComparisonRow:
    """Equal-`Xc` comparison of `SPY - MESA` against `MESA F - Base`.

    Attributes:
        case: Test-suite case name.
        xc: Target central hydrogen mass fraction.
        dage_pct: Relative age difference `100 * (SPY - MESA) / MESA`.
        dlog_l: `SPY - MESA` difference in `log_L` (dex).
        dlog_teff: `SPY - MESA` difference in `log_Teff` (dex).
        dlog_tc: `SPY - MESA` difference in `log_center_T` (dex).
        mesa_dage_pct: `MESA F - Base` relative age shift (%), if available.
        mesa_dlog_l: `MESA F - Base` `log_L` shift (dex), if available.
        mesa_dlog_teff: `MESA F - Base` `log_Teff` shift (dex), if available.
        mesa_dlog_tc: `MESA F - Base` `log_center_T` shift (dex), if available.
        age_ratio: `|SPY - MESA| / unit` for age.
        log_l_ratio: `|SPY - MESA| / unit` for `log_L`.
        log_teff_ratio: `|SPY - MESA| / unit` for `log_Teff`.
        log_tc_ratio: `|SPY - MESA| / unit` for `log_center_T`.
        max_unit_fields: Observable names that used the max-of-4-points unit.
        flagged_fields: Observable names with `ratio > RATIO_FLAG_THRESHOLD`.
    """

    case: str
    xc: float
    dage_pct: float | None
    dlog_l: float | None
    dlog_teff: float | None
    dlog_tc: float | None
    mesa_dage_pct: float | None = None
    mesa_dlog_l: float | None = None
    mesa_dlog_teff: float | None = None
    mesa_dlog_tc: float | None = None
    age_ratio: float | None = None
    log_l_ratio: float | None = None
    log_teff_ratio: float | None = None
    log_tc_ratio: float | None = None
    max_unit_fields: tuple[str, ...] = ()
    flagged_fields: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class SweepConfig:
    """Configuration for executing an accepted-case sweep.

    Attributes:
        case_run: Path to the `case_run` binary.
        test_suite_dir: Path to MESA's `star/test_suite` directory.
        mesa_dir: Path to `MESA_DIR`.
        data_dir: Path to `SPYRES_DATA_DIR`.
        out_dir: Directory for per-case output subdirectories.
        out_tsv: Path for the summary TSV output.
        mesa_histories_dir: Optional root of MESA reference histories
            (`<root>/<case>/LOGS/history.data`).
        ladders_dir: Optional root of MESA `Base`/`F` resolution ladders.
        out_md: Optional path for the grouped markdown table.
        engine_commit: Engine commit SHA shown in the markdown header.
        scoreboard_date: Scoreboard date string shown in the markdown header.
        timeout_s: Per-case wall-time cap in seconds.
        max_steps: Step limit passed to `case_run`.
        workers: Maximum concurrent worker processes.
        threads_per_worker: Rayon thread cap per worker process.
        extra_env: Additional `STAR_*` environment variable overrides from
            repeatable `--set STAR_X=y` flags.
    """

    case_run: pathlib.Path
    test_suite_dir: pathlib.Path
    mesa_dir: pathlib.Path
    data_dir: pathlib.Path
    out_dir: pathlib.Path
    out_tsv: pathlib.Path
    mesa_histories_dir: pathlib.Path | None = None
    ladders_dir: pathlib.Path | None = None
    out_md: pathlib.Path | None = None
    engine_commit: str = "unknown"
    scoreboard_date: str = "unknown"
    timeout_s: float = 90.0
    max_steps: int = 50000
    workers: int = 2
    threads_per_worker: int = 2
    extra_env: tuple[tuple[str, str], ...] = ()


@dataclasses.dataclass(frozen=True)
class SweepRecord:
    """Summary row for one swept case.

    Attributes:
        group: Canonical stop-cause group key from `GROUP_ORDER`.
        case: Test-suite case name.
        start: Starting `.mod` filename or start mode label.
        state: Scoreboard acceptance state.
        required_termination: Required termination code from the scoreboard.
        how_far: Compact progress string (models, age, logTc, Xc).
        why_stopped: Stop reason or first error line.
        steps_retries: Formatted `steps (retries)` count.
        wall_s: Wall-clock duration in seconds, formatted to two decimals.
        diff_same_point: Comparison against MESA at a matched point.
        diff_end_vs_end: End-to-end comparison against MESA's final row.
        case_own_check: Outcome of the case's own MESA extras check.
    """

    group: str
    case: str
    start: str
    state: str
    required_termination: str
    how_far: str
    why_stopped: str
    steps_retries: str
    wall_s: str
    diff_same_point: str
    diff_end_vs_end: str
    case_own_check: str = "—"

    def as_tsv_row(self) -> str:
        """Format this record as a single tab-separated row."""
        values = [str(getattr(self, col)) for col in TSV_COLUMNS]
        cleaned = [v.replace("\t", " ").replace("\n", " ") for v in values]
        return "\t".join(cleaned)


def parse_fortran_float(text: str) -> float:
    """Parse a float string that may use Fortran `D`/`d` exponents."""
    return float(text.replace("D", "E").replace("d", "e"))


def read_mem_available_gib(
    meminfo_path: pathlib.Path = pathlib.Path("/proc/meminfo"),
) -> float | None:
    """Read `MemAvailable` in GiB from `/proc/meminfo` when present."""
    if not meminfo_path.is_file():
        return None
    for line in meminfo_path.read_text(errors="replace").splitlines():
        if line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2:
                return float(parts[1]) / (1024.0 * 1024.0)
    return None


def choose_workers(
    requested: int | None,
    threads_per_worker: int,
    cpu_count: int | None = None,
    mem_available_gib: float | None = None,
    gib_per_worker: float = 2.0,
) -> int:
    """Bound concurrent workers by CPU count and available RAM.

    Args:
        requested: Explicit user worker cap, or `None` to auto-size.
        threads_per_worker: Thread count allocated to each worker process.
        cpu_count: Available logical CPU count (defaults to `os.cpu_count()`).
        mem_available_gib: Free/available RAM in GiB (read from `/proc/meminfo`
            when omitted).
        gib_per_worker: Conservative memory budget per worker in GiB.

    Returns:
        Positive integer worker count.
    """
    cpus = max(1, cpu_count if cpu_count is not None else (os.cpu_count() or 1))
    cpu_cap = max(1, cpus // max(1, threads_per_worker))
    mem = (
        read_mem_available_gib()
        if mem_available_gib is None
        else mem_available_gib
    )
    if mem is None:
        mem_cap = cpu_cap
    else:
        # Leave headroom for the OS and concurrent desktop/editor tasks.
        usable = max(gib_per_worker, mem - 2.0)
        mem_cap = max(1, int(usable // gib_per_worker))
    auto_cap = min(cpu_cap, mem_cap)
    if requested is None:
        return auto_cap
    return max(1, min(requested, auto_cap))


def select_accepted_cases(
    scoreboard: dict[str, Any], suite: str = "star"
) -> list[dict[str, Any]]:
    """Return accepted cases for `suite` from a parsed scoreboard JSON object.

    Args:
        scoreboard: Parsed JSON dict emitted by `spyres-lab scoreboard`.
        suite: Suite filter (default `"star"`).

    Returns:
        Sorted list of case entries in `ACCEPTED_STATES`.
    """
    selected = [
        entry
        for entry in scoreboard.get("cases", [])
        if entry.get("suite", "star") == suite
        and entry.get("state") in ACCEPTED_STATES
    ]
    selected.sort(key=lambda entry: str(entry.get("case", "")))
    return selected


def read_mesa_history(path: pathlib.Path) -> list[dict[str, float]]:
    """Parse a MESA `history.data` file into a list of numeric row dicts."""
    if not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 7:
        return []
    cols = lines[5].split()
    rows: list[dict[str, float]] = []
    for line in lines[6:]:
        parts = line.split()
        if len(parts) < len(cols):
            continue
        row: dict[str, float] = {}
        valid = True
        for name, token in zip(cols, parts, strict=False):
            try:
                row[name] = parse_fortran_float(token)
            except ValueError:
                valid = False
                break
        if valid:
            rows.append(row)
    return rows


def interp_history_row(
    rows: list[dict[str, float]],
    axis: str,
    target: float,
    max_rel_gap: float | None = None,
) -> dict[str, float] | None:
    """Linearly interpolate a history table at the first crossing of `target`.

    Args:
        rows: Ordered history rows from `read_mesa_history`.
        axis: Column name used as interpolation coordinate.
        target: Target coordinate value.
        max_rel_gap: Optional cap on relative spacing between bracketing rows
            (`|x1 - x0| / max(|x0|, |x1|, |target|, 1)`). When exceeded,
            returns `None` to avoid coarse-grid interpolation artifacts.

    Returns:
        Interpolated row dict, or `None` if `target` is outside the range or
        the bracketing interval exceeds `max_rel_gap`.
    """
    points = [
        (row[axis], row)
        for row in rows
        if axis in row and math.isfinite(row[axis])
    ]
    if not points:
        return None
    xs = [pt[0] for pt in points]
    lo, hi = min(xs), max(xs)
    tol = 1e-12 * max(1.0, abs(lo), abs(hi))
    if target < lo - tol or target > hi + tol:
        return None
    for i in range(len(points) - 1):
        x0, r0 = points[i]
        x1, r1 = points[i + 1]
        if (x0 <= target <= x1) or (x1 <= target <= x0):
            if max_rel_gap is not None:
                scale = max(abs(x0), abs(x1), abs(target), 1.0)
                if abs(x1 - x0) / scale > max_rel_gap:
                    return None
            if x1 == x0:
                return dict(r0)
            frac = (target - x0) / (x1 - x0)
            return {
                k: r0[k] + frac * (r1[k] - r0[k])
                for k in r0
                if k in r1 and math.isfinite(r0[k]) and math.isfinite(r1[k])
            }
    best_row = min(points, key=lambda pt: abs(pt[0] - target))[1]
    return dict(best_row)


def _get_observable(
    row: dict[str, float], keys: tuple[str, ...]
) -> float | None:
    for key in keys:
        val = row.get(key)
        if val is not None and math.isfinite(val):
            return val
    return None


def _rel_age_pct(
    spy_row: dict[str, float], mesa_row: dict[str, float]
) -> float | None:
    sa = _get_observable(spy_row, ("star_age",))
    ma = _get_observable(mesa_row, ("star_age",))
    if sa is None or ma is None or ma == 0.0:
        return None
    return (sa - ma) / ma * 100.0


def find_ladder_histories(
    ladders_dir: pathlib.Path | None, case: str
) -> tuple[pathlib.Path | None, pathlib.Path | None]:
    """Locate `Base` and `F` MESA `history.data` files for `case`.

    Supports `<ladders_dir>/<case>/{Base,F}/.../history.data` and flat names
    containing `<case>` ending in `-Base`/`-F` (or `_Base`/`_F`).
    """
    if ladders_dir is None or not ladders_dir.is_dir():
        return None, None

    def first_hist(root: pathlib.Path) -> pathlib.Path | None:
        if not root.is_dir():
            return None
        hits = sorted(root.rglob("history.data"))
        return hits[0] if hits else None

    nested = ladders_dir / case
    if nested.is_dir():
        return first_hist(nested / "Base"), first_hist(nested / "F")

    base_hist: pathlib.Path | None = None
    f_hist: pathlib.Path | None = None
    for child in sorted(ladders_dir.iterdir()):
        if not child.is_dir() or case not in child.name:
            continue
        if child.name.endswith(("-Base", "_Base")) and base_hist is None:
            base_hist = first_hist(child)
        elif child.name.endswith(("-F", "_F")) and f_hist is None:
            f_hist = first_hist(child)
    return base_hist, f_hist


def _ratio_with_tiny_guard(
    diff: float | None,
    mesa_shift: float | None,
    max_shift: float | None,
) -> tuple[float | None, bool, bool]:
    """Return `(ratio, used_max_unit, flagged)` with the tiny-shift guard."""
    if (
        diff is None
        or mesa_shift is None
        or max_shift is None
        or max_shift <= 0.0
    ):
        return None, False, False
    used_max = abs(mesa_shift) < TINY_SHIFT_FRACTION * max_shift
    unit = max_shift if used_max else abs(mesa_shift)
    ratio = abs(diff) / unit
    return ratio, used_max, ratio > RATIO_FLAG_THRESHOLD


def compute_xc_rows(
    case: str,
    spy_rows: list[dict[str, float]],
    mesa_rows: list[dict[str, float]],
    base_rows: list[dict[str, float]] | None = None,
    f_rows: list[dict[str, float]] | None = None,
    xc_targets: tuple[float, ...] = XC_TARGETS,
) -> list[XcComparisonRow]:
    """Build equal-`Xc` comparison rows with ladder ratios and guards.

    When `|MESA F - Base|` at a single `Xc` is smaller than
    `TINY_SHIFT_FRACTION` times the largest shift across the target `Xc`
    points, that observable's ratio uses the largest shift as its unit.
    """
    raw: list[dict[str, Any]] = []
    for xc in xc_targets:
        sr = interp_history_row(spy_rows, "center_h1", xc)
        mr = interp_history_row(mesa_rows, "center_h1", xc)
        if sr is None or mr is None:
            continue
        item: dict[str, Any] = {
            "xc": xc,
            "age": _rel_age_pct(sr, mr),
            "logL": None,
            "logTeff": None,
            "logTc": None,
            "m_age": None,
            "m_logL": None,
            "m_logTeff": None,
            "m_logTc": None,
        }
        for label, keys, _ in XC_OBSERVABLES:
            sv = _get_observable(sr, keys)
            mv = _get_observable(mr, keys)
            if sv is not None and mv is not None:
                item[label] = sv - mv
        if base_rows and f_rows:
            br = interp_history_row(base_rows, "center_h1", xc)
            fr = interp_history_row(f_rows, "center_h1", xc)
            if br is not None and fr is not None:
                item["m_age"] = _rel_age_pct(fr, br)
                for label, keys, _ in XC_OBSERVABLES:
                    fv = _get_observable(fr, keys)
                    bv = _get_observable(br, keys)
                    if fv is not None and bv is not None:
                        item[f"m_{label}"] = fv - bv
        raw.append(item)

    max_shifts: dict[str, float | None] = {}
    for field in ("age", "logL", "logTeff", "logTc"):
        vals = [
            abs(it[f"m_{field}"]) for it in raw if it[f"m_{field}"] is not None
        ]
        max_shifts[field] = max(vals) if vals else None

    rows: list[XcComparisonRow] = []
    for it in raw:
        ratios: dict[str, float | None] = {}
        used_max: list[str] = []
        flagged: list[str] = []
        for field in ("age", "logL", "logTeff", "logTc"):
            ratio, umax, flag = _ratio_with_tiny_guard(
                it[field], it[f"m_{field}"], max_shifts[field]
            )
            ratios[field] = ratio
            if umax:
                used_max.append(field)
            if flag:
                flagged.append(field)
        rows.append(
            XcComparisonRow(
                case=case,
                xc=it["xc"],
                dage_pct=it["age"],
                dlog_l=it["logL"],
                dlog_teff=it["logTeff"],
                dlog_tc=it["logTc"],
                mesa_dage_pct=it["m_age"],
                mesa_dlog_l=it["m_logL"],
                mesa_dlog_teff=it["m_logTeff"],
                mesa_dlog_tc=it["m_logTc"],
                age_ratio=ratios["age"],
                log_l_ratio=ratios["logL"],
                log_teff_ratio=ratios["logTeff"],
                log_tc_ratio=ratios["logTc"],
                max_unit_fields=tuple(used_max),
                flagged_fields=tuple(flagged),
            )
        )
    return rows


def detect_engine_commit(explicit: str | None) -> str:
    """Return explicit engine commit SHA, or `"unknown"` when omitted."""
    if explicit and explicit.strip():
        return explicit.strip()
    return "unknown"


def detect_scoreboard_date(
    explicit: str | None,
    scoreboard: dict[str, Any],
    scoreboard_path: pathlib.Path | None = None,
) -> str:
    """Resolve scoreboard date from flag, JSON metadata, mtime, or `unknown`."""
    if explicit:
        return explicit.strip()
    for key in ("date", "generated_at", "created_at"):
        val = scoreboard.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if scoreboard_path is not None and scoreboard_path.is_file():
        stamp = dt.datetime.fromtimestamp(
            scoreboard_path.stat().st_mtime, tz=dt.UTC
        )
        return stamp.strftime("%Y-%m-%d")
    return "unknown"


def _format_diffs(
    spy_row: dict[str, float],
    mesa_row: dict[str, float],
    include_age_pct: bool = False,
) -> str:
    """Format `SPY - MESA` differences across standard observables."""
    parts: list[str] = []
    if include_age_pct:
        dage = _rel_age_pct(spy_row, mesa_row)
        if dage is not None:
            parts.append(f"dage={dage:+.2f}%")
    specs: tuple[tuple[str, tuple[str, ...], str], ...] = (
        ("dlogL", ("log_L",), "+.4f"),
        ("dlogTeff", ("log_Teff",), "+.4f"),
        ("dlogTc", ("log_cntr_T", "log_center_T"), "+.4f"),
        ("dXc", ("center_h1",), "+.4f"),
        ("dM", ("star_mass",), "+.4g"),
    )
    for label, keys, fmt in specs:
        sv = _get_observable(spy_row, keys)
        mv = _get_observable(mesa_row, keys)
        if sv is not None and mv is not None:
            parts.append(f"{label}={sv - mv:{fmt}}")
    return " ".join(parts)


def classify_outcome(
    run_txt: str,
    stderr_text: str,
    timed_out: bool,
    timeout_s: float,
    exit_code: int | None,
    required_termination: str = "",
    spy_final_model: int | None = None,
    mesa_final_model: int | None = None,
) -> tuple[str, str]:
    """Classify a single case run into one of the canonical S1 stop groups.

    When a case's required termination includes `max_model_number` and it
    stopped at MESA's own final model number, it counts as having reached its
    required termination (group 1) even if `run.txt` prints `max_steps`.

    Args:
        run_txt: Contents of `run.txt` when the run completed normally.
        stderr_text: Captured stderr text.
        timed_out: Whether the subprocess hit its wall-time cap.
        timeout_s: Configured timeout in seconds.
        exit_code: Subprocess exit status, or `None` on timeout.
        required_termination: Scoreboard `required_termination` string.
        spy_final_model: Final SPYRES model number, when available.
        mesa_final_model: Final MESA reference model number, when available.

    Returns:
        `(group_key, reason_summary)` tuple.
    """
    err_lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    if run_txt:
        match = re.search(r"(?m)^mode [^;]+; stop: (.+)$", run_txt)
        stop = match.group(1).strip() if match else "exit_0"
        stop_low = stop.lower()
        if stop_low.startswith("engine error") or "panicked" in stop_low:
            return "8_engine_error", stop
        req_tokens = {
            tok.strip()
            for tok in required_termination.split("|")
            if tok.strip()
        }
        req_low = {tok.lower() for tok in req_tokens}
        if stop.startswith("max_steps"):
            if (
                "max_model_number" in req_tokens
                and spy_final_model is not None
                and mesa_final_model is not None
                and spy_final_model == mesa_final_model
            ):
                return "1_reached_termination", f"{stop} (== MESA end)"
            return "2_max_model_number", stop
        if stop_low.startswith("case hook:"):
            if req_tokens & {"extras_check_model", "extras_finish_step"}:
                return "1_reached_termination", stop
            return "9_other_error", stop
        if stop_low.startswith("stop_near_zams"):
            if req_low & {"lnuc_div_l_zams_limit", "stop_near_zams"}:
                return "1_reached_termination", stop
            return "9_other_error", stop
        if any(
            re.search(rf"(?<!\w){re.escape(tok)}(?!\w)", stop, re.IGNORECASE)
            for tok in req_tokens
        ):
            return "1_reached_termination", stop
        return "9_other_error", stop
    if timed_out:
        return (
            "3_timeout",
            f"timeout {timeout_s:g}s ({len(err_lines)} steps written)",
        )
    err = err_lines[0] if err_lines else f"exit_{exit_code}"
    if "is absent from target network" in err:
        return "4_mod_species_absent", re.sub(r"^Error:\s*", "", err)
    if "cannot inject solar abundance" in err:
        return "5_net_change_bucket_nonempty", re.sub(r"^Error:\s*", "", err)
    if (
        "composition solve is compiled for" in err
        or "paired reaclib kind" in err
    ):
        return "6_network_unsupported", re.sub(r"^Error:\s*", "", err)
    if "create_pre_main_sequence_model" in err:
        return "7_create_pre_ms_needs_capture", re.sub(r"^Error:\s*", "", err)
    err_low = err.lower()
    if "engine error:" in err_low or "panicked" in err_low:
        return "8_engine_error", re.sub(r"^Error:\s*", "", err)
    return "9_other_error", re.sub(r"^Error:\s*", "", err)


def _listed_history_files(
    case_dir: pathlib.Path, case: str
) -> tuple[pathlib.Path | None, list[str]]:
    """Read `case_result.json` `history_files` relative to `case_dir`.

    Returns `(first_existing_path, missing_rel_paths)`. Emits a warning to
    `stderr` for every listed file that does not exist on disk.
    """
    meta_path = case_dir / "case_result.json"
    if not meta_path.is_file():
        return None, []
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(
            f"WARNING: {case}: failed to parse {meta_path}: {exc}",
            file=sys.stderr,
        )
        return None, []
    entries = meta.get("history_files") if isinstance(meta, dict) else None
    if not isinstance(entries, list):
        return None, []
    missing: list[str] = []
    for raw in entries:
        if not isinstance(raw, str) or not raw.strip():
            continue
        rel = raw.strip()
        cand = case_dir / rel
        if cand.is_file():
            if missing:
                print(
                    f"WARNING: {case}: missing listed history file(s) "
                    f"{missing} under {case_dir}; using {cand}",
                    file=sys.stderr,
                )
            return cand, missing
        missing.append(rel)
    if missing:
        print(
            f"WARNING: {case}: case_result.json lists missing history "
            f"file(s) {missing} under {case_dir}",
            file=sys.stderr,
        )
    return None, missing


def find_mesa_history(
    mesa_histories_dir: pathlib.Path | None,
    case: str,
    suite: str = "star",
) -> pathlib.Path | None:
    """Locate the MESA reference history file for `case`.

    Checks `case_result.json` `"history_files"` first (relative to
    `<root>/<case>/` or `<root>/runs/<suite>/<case>/`), warning loudly to
    `stderr` if a listed reference file is missing. Falls back to
    `LOGS/history.data`, `history.data`, `<case>.data`, and
    `thinned/<suite>/<case>.{data,tsv}`.
    """
    if mesa_histories_dir is None:
        return None
    case_dirs = (
        mesa_histories_dir / case,
        mesa_histories_dir / "runs" / suite / case,
    )
    listed_missing: list[str] = []
    for case_dir in case_dirs:
        hit, missing = _listed_history_files(case_dir, case)
        if hit is not None:
            return hit
        listed_missing.extend(missing)
    candidates = (
        mesa_histories_dir / case / "LOGS" / "history.data",
        mesa_histories_dir / case / "history.data",
        mesa_histories_dir / f"{case}.data",
        mesa_histories_dir / "runs" / suite / case / "LOGS" / "history.data",
        mesa_histories_dir / "runs" / suite / case / "history.data",
        mesa_histories_dir / "thinned" / suite / f"{case}.data",
        mesa_histories_dir / "thinned" / suite / f"{case}.tsv",
    )
    for path in candidates:
        if path.is_file():
            if listed_missing:
                print(
                    f"WARNING: {case}: falling back to {path} after missing "
                    f"case_result.json history_files {listed_missing}",
                    file=sys.stderr,
                )
            return path
    return None


def _find_load_model(case_dir: pathlib.Path, header_name: str) -> str | None:
    """Scan header and included inlists for `load_model_filename`."""
    seen: set[pathlib.Path] = set()

    def scan(path: pathlib.Path) -> str | None:
        if not path.is_file() or path in seen:
            return None
        seen.add(path)
        text = path.read_text(errors="replace")
        found = re.search(
            r"""(?i)load_model_filename\s*=\s*['"]([^'"]+)['"]""",
            text,
        )
        if found:
            return found.group(1)
        includes = re.findall(
            r"""(?i)extra_\w+_inlist_name\s*\(\d+\)\s*=\s*['"]([^'"]+)['"]""",
            text,
        )
        for inc in includes:
            nested = scan(case_dir / inc)
            if nested:
                return nested
        return None

    return scan(case_dir / header_name)


def parse_star_env(items: list[str] | None) -> tuple[tuple[str, str], ...]:
    """Validate and parse repeatable `--set STAR_X=y` CLI entries.

    Raises:
        ValueError: If any entry omits `=`, has an empty or non-`STAR_` key,
            or contains invalid key characters.
    """
    if not items:
        return ()
    parsed: list[tuple[str, str]] = []
    for raw in items:
        if "=" not in raw:
            raise ValueError(
                f"invalid --set entry {raw!r}: expected STAR_NAME=VALUE"
            )
        key, val = raw.split("=", 1)
        if not re.fullmatch(r"STAR_[A-Za-z0-9_]+", key):
            raise ValueError(
                f"invalid --set key {key!r}: must start with STAR_ and "
                "contain only ASCII letters, digits, or '_'"
            )
        parsed.append((key, val))
    return tuple(parsed)


def _uses_create_pre_ms(
    case_dir: pathlib.Path,
    header_name: str,
    entry: dict[str, Any] | None = None,
) -> bool:
    """Return True when the case starts via `create_pre_main_sequence_model`."""
    seen: set[pathlib.Path] = set()
    last: bool | None = None

    def scan(path: pathlib.Path) -> None:
        nonlocal last
        if not path.is_file() or path in seen:
            return
        seen.add(path)
        code = "\n".join(
            ln.split("!", 1)[0]
            for ln in path.read_text(errors="replace").splitlines()
        )
        for match in re.finditer(
            r"(?i)\bcreate_pre_main_sequence_model\s*=\s*\.(true|false)\.",
            code,
        ):
            last = match.group(1).lower() == "true"
        for inc in re.findall(
            r"""(?i)extra_\w+_inlist_name\s*\(\d+\)\s*=\s*['"]([^'"]+)['"]""",
            code,
        ):
            scan(case_dir / inc)

    scan(case_dir / header_name)
    if last is not None:
        return last
    if entry is not None:
        start_val = str(entry.get("start", "")).strip().lower()
        return start_val in {
            "prems",
            "pre_ms",
            "create_pre_ms",
            "create_pre_main_sequence_model",
        }
    return False


def _match_same_point(
    hist: list[dict[str, float]],
    ref: list[dict[str, float]],
    max_age_rel_gap: float = MAX_AGE_REL_GAP,
) -> str:
    """Compare `hist[-1]` to `ref`, preferring `center_h1` over close age."""
    sr = hist[-1]
    mr_end = ref[-1]
    # Primary: center_h1 when both histories span a non-trivial H-burning range.
    s_xc = _get_observable(sr, ("center_h1",))
    ref_xcs = [
        v for r in ref if (v := _get_observable(r, ("center_h1",))) is not None
    ]
    if (
        s_xc is not None
        and s_xc > 1e-6
        and ref_xcs
        and (max(ref_xcs) - min(ref_xcs)) > 1e-6
    ):
        mr_xc = interp_history_row(ref, "center_h1", s_xc)
        if mr_xc is not None:
            return "@Xc " + _format_diffs(sr, mr_xc, include_age_pct=True)

    # Fallback 1: star_age only where adjacent MESA rows are close.
    s_age = _get_observable(sr, ("star_age",))
    if s_age is not None:
        mr_age = interp_history_row(
            ref, "star_age", s_age, max_rel_gap=max_age_rel_gap
        )
        if mr_age is not None:
            return "@SPY_age " + _format_diffs(sr, mr_age)
    m_age = _get_observable(mr_end, ("star_age",))
    if m_age is not None:
        sr_at_m = interp_history_row(
            hist, "star_age", m_age, max_rel_gap=max_age_rel_gap
        )
        if sr_at_m is not None:
            return "@MESA_age " + _format_diffs(sr_at_m, mr_end)

    # Fallback 2: model_number overlap.
    s_mod = _get_observable(sr, ("model_number",))
    if s_mod is not None:
        mr_mod = interp_history_row(ref, "model_number", s_mod)
        if mr_mod is not None:
            return f"@m={round(s_mod)} " + _format_diffs(
                sr, mr_mod, include_age_pct=True
            )
    return "no_close_match"


def _summarize_completed(
    run_txt: str,
    hist: list[dict[str, float]],
    ref: list[dict[str, float]],
) -> tuple[str, str, str, str]:
    """Extract progress, work counts, and MESA diffs for a finished run."""
    work_match = re.search(
        r"(?m)^steps (\d+) tries (\d+) iterations (\d+)", run_txt
    )
    if work_match:
        steps = int(work_match.group(1))
        tries = int(work_match.group(2))
        steps_retries = f"{steps} ({max(0, tries - steps)})"
    else:
        steps_retries = "-"

    if not hist:
        return "no_history", steps_retries, "-", "-"
    r0, sr = hist[0], hist[-1]
    tc = sr.get("log_cntr_T", sr.get("log_center_T", float("nan")))
    xc = sr.get("center_h1", float("nan"))
    how_far = (
        f"m={int(r0['model_number'])}->{int(sr['model_number'])}, "
        f"age={sr['star_age']:.4g}yr, logTc={tc:.3f}, Xc={xc:.4g}"
    )
    if not ref:
        return how_far, steps_retries, "no_mesa_history", "-"
    mr_end = ref[-1]
    diff_same = _match_same_point(hist, ref)
    dage_pct = _rel_age_pct(sr, mr_end)
    if dage_pct is not None:
        diff_end = f"{_format_diffs(sr, mr_end)} dage={dage_pct:+.2f}%"
    else:
        diff_end = _format_diffs(sr, mr_end)
    return how_far, steps_retries, diff_same, diff_end


def _summarize_timeout(
    stderr_text: str, ref: list[dict[str, float]]
) -> tuple[str, str, str, str]:
    """Extract progress and model-matched MESA diffs from stderr progress."""
    lines = [ln.strip() for ln in stderr_text.splitlines() if ln.strip()]
    count = len(lines)
    steps_retries = f"{count} (timeout)"
    if not lines:
        return "no_step", steps_retries, "-", "-"
    m0 = re.search(r"model\s+(\d+)", lines[0])
    ml = re.search(
        r"model\s+(\d+)\s+dt\s+([\d.eE+-]+)\s+yr\s+log_L\s+([\d.eE+-]+)"
        r"\s+log_Teff\s+([\d.eE+-]+)\s+Xc\s+([\d.eE+-]+)",
        lines[-1],
    )
    if not (m0 and ml):
        return f"{count} steps", steps_retries, "-", "-"
    im0, iml = int(m0.group(1)), int(ml.group(1))
    dt_yr = float(ml.group(2))
    log_l = float(ml.group(3))
    log_teff = float(ml.group(4))
    xc = float(ml.group(5))
    how_far = f"m={im0}->{iml}, dt={dt_yr:.3e}yr, logL={log_l:.3f}, Xc={xc:.3g}"
    if not ref:
        return how_far, steps_retries, "no_mesa_history", "-"
    rm = interp_history_row(ref, "model_number", float(iml))
    if rm is None:
        return how_far, steps_retries, "no_mod_overlap", "-"
    spy_row = {"log_L": log_l, "log_Teff": log_teff, "center_h1": xc}
    return how_far, steps_retries, f"@m={iml} {_format_diffs(spy_row, rm)}", "-"


def run_single_case(entry: dict[str, Any], cfg: SweepConfig) -> SweepRecord:
    """Execute one accepted star case and return its summary record."""
    case = str(entry["case"])
    header = str(entry["header"])
    state = str(entry.get("state", ""))
    req = str(entry.get("required_termination", ""))
    case_out = cfg.out_dir / case
    case_out.mkdir(parents=True, exist_ok=True)
    header_path = cfg.test_suite_dir / case / header

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("STAR_"):
            del env[key]
    env["MESA_DIR"] = str(cfg.mesa_dir)
    env["SPYRES_DATA_DIR"] = str(cfg.data_dir)
    env["STAR_INLISTS"] = str(header_path)
    if _uses_create_pre_ms(cfg.test_suite_dir / case, header, entry):
        env["STAR_START"] = "prems"
    for key, val in cfg.extra_env:
        env[key] = val
    env["RAYON_NUM_THREADS"] = str(cfg.threads_per_worker)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"

    cmd = [
        str(cfg.case_run),
        "-",
        str(case_out),
        "control",
        str(cfg.max_steps),
    ]
    t0 = time.monotonic()
    timed_out = False
    exit_code: int | None = None
    stdout_text = ""
    stderr_text = ""

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        start_new_session=True,
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=cfg.timeout_s)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            stdout_text, stderr_text = proc.communicate(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                stdout_text, stderr_text = proc.communicate(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
    wall_s = time.monotonic() - t0

    (case_out / "stdout.txt").write_text(stdout_text or "")
    (case_out / "stderr.txt").write_text(stderr_text or "")

    run_txt_path = case_out / "run.txt"
    run_txt = (
        run_txt_path.read_text(errors="replace")
        if run_txt_path.is_file()
        else ""
    )
    ref: list[dict[str, float]] = []
    ref_path = find_mesa_history(cfg.mesa_histories_dir, case)
    if ref_path is not None:
        ref = read_mesa_history(ref_path)
    elif cfg.mesa_histories_dir is not None:
        print(
            f"WARNING: {case}: no MESA reference history found under "
            f"{cfg.mesa_histories_dir}",
            file=sys.stderr,
        )
    hist = (
        read_mesa_history(case_out / "LOGS" / "history.data") if run_txt else []
    )
    spy_final_m = round(hist[-1]["model_number"]) if hist else None
    mesa_final_m = round(ref[-1]["model_number"]) if ref else None
    group, why = classify_outcome(
        run_txt,
        stderr_text or "",
        timed_out,
        cfg.timeout_s,
        exit_code,
        required_termination=req,
        spy_final_model=spy_final_m,
        mesa_final_model=mesa_final_m,
    )

    mod_match = re.search(r"(?m)^\s*start_path = .+/([^/\s]+)$", run_txt)
    if mod_match:
        start = mod_match.group(1)
    else:
        found_mod = _find_load_model(cfg.test_suite_dir / case, header)
        start = found_mod if found_mod else "create_pre_ms"

    if run_txt:
        how_far, steps_retries, diff_same, diff_end = _summarize_completed(
            run_txt, hist, ref
        )
        case_own_check = case_checks.evaluate_case_dir(
            case,
            case_out,
            test_suite_dir=cfg.test_suite_dir,
            finished=(group == "1_reached_termination"),
        ).summary
    elif timed_out:
        how_far, steps_retries, diff_same, diff_end = _summarize_timeout(
            stderr_text or "", ref
        )
        case_own_check = case_checks.evaluate_case_dir(
            case,
            case_out,
            test_suite_dir=cfg.test_suite_dir,
            finished=False,
        ).summary
    else:
        how_far, steps_retries, diff_same, diff_end = (
            "no_step",
            "0 (0)",
            "-",
            "-",
        )
        case_own_check = case_checks.evaluate_case_dir(
            case,
            case_out,
            test_suite_dir=cfg.test_suite_dir,
            finished=False,
        ).summary

    return SweepRecord(
        group=group,
        case=case,
        start=start,
        state=state,
        required_termination=req,
        how_far=how_far,
        why_stopped=why,
        steps_retries=steps_retries,
        wall_s=f"{wall_s:.2f}",
        diff_same_point=diff_same,
        diff_end_vs_end=diff_end,
        case_own_check=case_own_check,
    )


def write_tsv(
    records: list[SweepRecord],
    path: pathlib.Path,
    extra_env: tuple[tuple[str, str], ...] = (),
) -> None:
    """Write sorted sweep records to a tab-separated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    if extra_env:
        pairs = " ".join(f"{k}={v}" for k, v in extra_env)
        lines.append(f"# set: {pairs}")
    lines.append("\t".join(TSV_COLUMNS))
    lines.extend(rec.as_tsv_row() for rec in records)
    path.write_text("\n".join(lines) + "\n")


def _fmt_ratio_cell(
    ratio: float | None, field: str, row: XcComparisonRow
) -> str:
    if ratio is None:
        return "none"
    tags: list[str] = []
    if field in row.max_unit_fields:
        tags.append("*max")
    if field in row.flagged_fields:
        tags.append("[>2x]")
    suffix = " " + " ".join(tags) if tags else ""
    return f"{ratio:.2f}x{suffix}"


def render_xc_markdown(xc_rows: list[XcComparisonRow]) -> str:
    """Render equal-`Xc` comparison rows with ladder ratios and guards."""
    if not xc_rows:
        return ""
    lines = [
        "",
        "### Equal-Xc comparison (`SPY - MESA` vs `MESA F - Base`)",
        "*(`*max`: local `|MESA F - Base| < 0.25 * max_over_4_Xc`, "
        "so ratio uses the largest shift over the four `Xc` points; "
        "`[>2x]`: ratio exceeds 2.0.)*",
        "",
        "| Case | Xc | dage% | dlogL | dlogTeff | dlogTc "
        "| Ratio (age / logL / logTeff / logTc) |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in xc_rows:
        dage = f"{r.dage_pct:+.3f}%" if r.dage_pct is not None else "n/a"
        dl = f"{r.dlog_l:+.5f}" if r.dlog_l is not None else "n/a"
        dt_eff = f"{r.dlog_teff:+.5f}" if r.dlog_teff is not None else "n/a"
        dt_c = f"{r.dlog_tc:+.5f}" if r.dlog_tc is not None else "n/a"
        ratios = " / ".join(
            [
                _fmt_ratio_cell(r.age_ratio, "age", r),
                _fmt_ratio_cell(r.log_l_ratio, "logL", r),
                _fmt_ratio_cell(r.log_teff_ratio, "logTeff", r),
                _fmt_ratio_cell(r.log_tc_ratio, "logTc", r),
            ]
        )
        lines.append(
            f"| `{r.case}` | {r.xc:.2f} | {dage} | {dl} | {dt_eff} "
            f"| {dt_c} | {ratios} |"
        )
    return "\n".join(lines) + "\n"


def render_grouped_markdown(
    records: list[SweepRecord],
    engine_commit: str = "unknown",
    scoreboard_date: str = "unknown",
    xc_rows: list[XcComparisonRow] | None = None,
    extra_env: tuple[tuple[str, str], ...] = (),
) -> str:
    """Render sweep records as a grouped markdown summary table."""
    counts = collections.Counter(rec.group for rec in records)
    by_group: dict[str, list[SweepRecord]] = collections.defaultdict(list)
    for rec in records:
        by_group[rec.group].append(rec)

    lines = [
        f"Engine commit: `{engine_commit}` "
        f"| Scoreboard date: `{scoreboard_date}`",
        f"Total accepted cases swept: {len(records)}",
    ]
    if extra_env:
        pairs = " ".join(f"`{k}={v}`" for k, v in extra_env)
        lines.append(f"Set: {pairs}")
    lines.extend(
        [
            "",
            "| Case | Start | How far | Why it stopped | Steps (retries)"
            " | Wall (s) | Diff vs MESA @ same point | Case's own check |",
            "|---|---|---|---|---:|---:|---|---|",
        ]
    )
    for key, title in GROUP_ORDER:
        items = sorted(by_group.get(key, []), key=lambda r: r.case)
        if not items:
            continue
        lines.append(f"| **{title} ({counts[key]})** | | | | | | | |")
        for rec in items:
            why_short = rec.why_stopped.replace("|", "\\|")
            diff_text = rec.diff_same_point
            if rec.diff_end_vs_end not in ("-", ""):
                diff_text = f"{diff_text} (end: {rec.diff_end_vs_end})"
            check_short = rec.case_own_check.replace("|", "\\|")
            lines.append(
                f"| `{rec.case}` | `{rec.start}` | {rec.how_far} "
                f"| {why_short} | {rec.steps_retries} | {rec.wall_s} "
                f"| {diff_text} | {check_short} |"
            )
    body = "\n".join(lines) + "\n"
    if xc_rows:
        body += render_xc_markdown(xc_rows)
    return body


def collect_xc_rows(
    records: list[SweepRecord], cfg: SweepConfig
) -> list[XcComparisonRow]:
    """Collect equal-`Xc` rows for all completed cases in `records`."""
    if cfg.mesa_histories_dir is None:
        return []
    out: list[XcComparisonRow] = []
    for rec in records:
        if rec.group not in ("1_reached_termination", "2_max_model_number"):
            continue
        spy_hist = read_mesa_history(
            cfg.out_dir / rec.case / "LOGS" / "history.data"
        )
        ref_path = find_mesa_history(cfg.mesa_histories_dir, rec.case)
        ref_hist = read_mesa_history(ref_path) if ref_path is not None else []
        if not spy_hist or not ref_hist:
            continue
        base_path, f_path = find_ladder_histories(cfg.ladders_dir, rec.case)
        base_hist = read_mesa_history(base_path) if base_path else None
        f_hist = read_mesa_history(f_path) if f_path else None
        out.extend(
            compute_xc_rows(rec.case, spy_hist, ref_hist, base_hist, f_hist)
        )
    return out


def run_sweep(
    scoreboard: dict[str, Any], cfg: SweepConfig
) -> list[SweepRecord]:
    """Run all accepted star cases in `scoreboard` and emit outputs."""
    cases = select_accepted_cases(scoreboard)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    records: list[SweepRecord] = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, cfg.workers)
    ) as pool:
        futs = [pool.submit(run_single_case, entry, cfg) for entry in cases]
        for fut in concurrent.futures.as_completed(futs):
            records.append(fut.result())

    rank = {key: i for i, (key, _) in enumerate(GROUP_ORDER)}
    records.sort(key=lambda r: (rank.get(r.group, len(rank)), r.case))
    write_tsv(records, cfg.out_tsv, extra_env=cfg.extra_env)
    if cfg.out_md is not None:
        xc_rows = collect_xc_rows(records, cfg)
        cfg.out_md.parent.mkdir(parents=True, exist_ok=True)
        cfg.out_md.write_text(
            render_grouped_markdown(
                records,
                engine_commit=cfg.engine_commit,
                scoreboard_date=cfg.scoreboard_date,
                xc_rows=xc_rows,
                extra_env=cfg.extra_env,
            )
        )
    return records


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for `sweep_accepted.py`."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scoreboard",
        type=pathlib.Path,
        required=True,
        help="Path to JSON output from `spyres-lab scoreboard`.",
    )
    parser.add_argument(
        "--case-run",
        type=pathlib.Path,
        required=True,
        help="Path to the `case_run` executable.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
        help="Path to `MESA_DIR`.",
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        required=True,
        help="Path to `SPYRES_DATA_DIR`.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        required=True,
        help="Directory for per-case output folders.",
    )
    parser.add_argument(
        "--out-tsv",
        type=pathlib.Path,
        required=True,
        help="Path for the summary TSV file.",
    )
    parser.add_argument(
        "--out-md",
        type=pathlib.Path,
        default=None,
        help="Optional path for the grouped markdown table.",
    )
    parser.add_argument(
        "--mesa-histories",
        type=pathlib.Path,
        default=None,
        help="Optional root containing `<case>/LOGS/history.data`.",
    )
    parser.add_argument(
        "--ladders-dir",
        type=pathlib.Path,
        default=None,
        help="Optional root containing `Base`/`F` MESA ladder histories.",
    )
    parser.add_argument(
        "--engine-commit",
        type=str,
        default=None,
        help="Engine commit SHA to display in the markdown header.",
    )
    parser.add_argument(
        "--scoreboard-date",
        type=str,
        default=None,
        help="Scoreboard date string to display in the markdown header.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=90.0,
        help="Per-case wall-time limit in seconds.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=50000,
        help="Maximum step count passed to `case_run`.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Worker process cap (auto-sized by CPU/RAM when omitted).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="Rayon thread cap per worker.",
    )
    parser.add_argument(
        "--set",
        dest="extra_sets",
        action="append",
        default=[],
        metavar="STAR_X=y",
        help="Pass a STAR_* environment variable override to case_run "
        "(repeatable).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for running an accepted-case sweep."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        extra_env = parse_star_env(args.extra_sets)
    except ValueError as exc:
        parser.error(str(exc))
    scoreboard = json.loads(args.scoreboard.read_text())
    workers = choose_workers(args.workers, args.threads)
    cfg = SweepConfig(
        case_run=args.case_run,
        test_suite_dir=args.mesa_dir / "star" / "test_suite",
        mesa_dir=args.mesa_dir,
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        out_tsv=args.out_tsv,
        mesa_histories_dir=args.mesa_histories,
        ladders_dir=args.ladders_dir,
        out_md=args.out_md,
        engine_commit=detect_engine_commit(args.engine_commit),
        scoreboard_date=detect_scoreboard_date(
            args.scoreboard_date, scoreboard, args.scoreboard
        ),
        timeout_s=args.timeout,
        max_steps=args.max_steps,
        workers=workers,
        threads_per_worker=args.threads,
        extra_env=extra_env,
    )
    records = run_sweep(scoreboard, cfg)
    xc_rows = collect_xc_rows(records, cfg)
    sys.stdout.write(
        render_grouped_markdown(
            records,
            engine_commit=cfg.engine_commit,
            scoreboard_date=cfg.scoreboard_date,
            xc_rows=xc_rows,
            extra_env=cfg.extra_env,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
