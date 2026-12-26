#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone G2 (#2217) ladder & 9-mesh scatter scorer.

Scores downloaded ``ladder-overlay-*`` artifact directories for
``star/16M_predictive_mix``, ``star/1.5M_with_diffusion``,
``star/1.3M_ms_high_Z``, and ``star/timing`` using pinned drift specs from
``benchmarks/v030/drift/*.toml``, fixed-age-window time means (exact
piecewise-linear trapezoid + 2000-pt grid diagnostic), strict window-coverage
refusal, optional equal-age interpolated arrays, and optional profile
core-edge cell distinctness checks.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib
from typing import Any

import numpy as np

DEFAULT_WINDOWS: dict[str, tuple[float, float, str]] = {
    "16M_predictive_mix": (6.0e6, 9.0e6, "6e6_9e6"),
    "1.5M_with_diffusion": (1.20e9, 1.95e9, "1p2e9_1p95e9"),
    "1.3M_ms_high_Z": (2.50e9, 4.20e9, "2p5e9_4p2e9"),
    "timing": (5.0e8, 8.0e8, "5e8_8e8"),
}
EQUAL_AGE_COLS: tuple[str, ...] = (
    "log_L",
    "log_Teff",
    "log_R",
    "center_h1",
    "mass_conv_core",
)
DEFAULT_EQUAL_AGE_POINTS: dict[str, int] = {
    "16M_predictive_mix": 0,
    "1.5M_with_diffusion": 0,
    "1.3M_ms_high_Z": 200,
    "timing": 200,
}
_LOG10_RE = re.compile(r"^log10\(([^)]+)\)$")
_SUMMARY_RE = re.compile(
    r"^suite=(\S+)\s+case=(\S+)\s+status=(\S+)\s+term=(.+?)\s+"
    r"steps=(\S+)\s+retries=(\S+)\s+wall_s=([0-9.eE+-]+)\s+"
    r"peak_rss_gb=([0-9.eE+-]+)\b"
)


class WindowCoverageError(RuntimeError):
    """Raised when a run does not cover the required fixed-age window."""


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


def load_mesa_history(
    path: pathlib.Path,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Load a MESA ``history.data`` (or profile) file with strict checking."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blank_idx = next(i for i, ln in enumerate(lines) if not ln.strip())
    col_names_idx = blank_idx + 2
    cols = lines[col_names_idx].split()
    rows: list[list[float]] = []
    for line_no, ln in enumerate(
        lines[col_names_idx + 1 :], start=col_names_idx + 2
    ):
        toks = ln.split()
        if not toks:
            continue
        if len(toks) != len(cols):
            raise ValueError(
                f"{path}:{line_no}: expected {len(cols)} cols, got {len(toks)}"
            )
        rows.append(
            [float(t.replace("D", "E").replace("d", "e")) for t in toks]
        )
    if not rows:
        raise ValueError(f"{path}: no data rows found")
    arr = np.asarray(rows, dtype=np.float64)
    return cols, {c: arr[:, i] for i, c in enumerate(cols)}


def load_drift_spec(
    *, case: str, drift_toml: pathlib.Path | None, repo_root: pathlib.Path
) -> dict[str, Any]:
    """Load drift TOML from disk or via ``git show origin/lab/v030:...``."""
    if drift_toml is not None:
        return tomllib.loads(drift_toml.read_text(encoding="utf-8"))
    rel = f"benchmarks/v030/drift/{case}.toml"
    on_disk = repo_root / rel
    if on_disk.is_file():
        return tomllib.loads(on_disk.read_text(encoding="utf-8"))
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"origin/lab/v030:{rel}"],
        capture_output=True,
        text=True,
        check=True,
    )
    return tomllib.loads(proc.stdout)


def _clock_row_index_and_frac(
    data: dict[str, np.ndarray],
    clock: dict[str, Any],
    *,
    crossing_interp: str = "linear",
) -> tuple[int, float]:
    """Return ``(i, t)`` interpolating between row ``i`` and ``i+1``."""
    n = len(next(iter(data.values())))
    at = clock.get("at")
    if at == "start":
        return 0, 0.0
    if at == "end":
        return n - 1, 0.0
    col = str(clock["quantity"])
    target = float(clock["value"])
    direction = str(clock["direction"])
    interp = (
        str(clock.get("interp", "linear"))
        if crossing_interp == "toml"
        else "linear"
    )
    vals = data[col]
    for i in range(n - 1):
        v0, v1 = float(vals[i]), float(vals[i + 1])
        hit = (
            (v0 >= target >= v1 and v0 > v1)
            if direction == "falling"
            else (v0 <= target <= v1 and v0 < v1)
        )
        if hit:
            if interp == "log10":
                if min(v0, v1, target) <= 0.0:
                    raise ValueError(
                        f"log10 clock {clock['name']!r} hit non-positive value"
                    )
                t = (math.log10(target) - math.log10(v0)) / (
                    math.log10(v1) - math.log10(v0)
                )
            else:
                t = (target - v0) / (v1 - v0)
            return i, float(t)
    raise ValueError(
        f"clock {clock['name']!r} ({col}={target}, {direction}) not crossed"
    )


def _last_upward_crossing_index_and_frac(
    data: dict[str, np.ndarray],
    col: str,
    target: float,
    *,
    name: str,
) -> tuple[int, float]:
    """Return ``(i, t)`` for the last upward crossing of ``col = target``."""
    vals = data[col]
    best: tuple[int, float] | None = None
    for i in range(len(vals) - 1):
        v0, v1 = float(vals[i]), float(vals[i + 1])
        if (v0 <= target < v1) or (v0 < target <= v1):
            t = (target - v0) / (v1 - v0)
            best = (i, float(t))
    if best is None:
        raise ValueError(
            f"clock {name!r} ({col}={target}, last rising) not crossed"
        )
    return best


def compute_equal_age_arrays(
    arms: list[ArmScore],
    n_points: int,
    cols: tuple[str, ...] = EQUAL_AGE_COLS,
) -> tuple[list[float], dict[str, Any], dict[str, dict[str, list[float]]]]:
    """Interpolate each arm linearly onto a common overlap age grid."""
    if n_points < 2:
        raise ValueError(f"equal_age_points must be >= 2, got {n_points}")
    age_min = max(float(np.min(a.hist["star_age"])) for a in arms)
    age_max = min(float(np.max(a.hist["star_age"])) for a in arms)
    if not (age_min < age_max):
        raise ValueError(
            f"no common age overlap across arms: "
            f"age_min={age_min:.6e} >= age_max={age_max:.6e}"
        )
    grid = np.linspace(age_min, age_max, n_points, dtype=np.float64)
    meta = {
        "n_points": n_points,
        "bounds_rule": (
            "common_overlap_[max(min_age_across_arms),_min(max_age_across_arms)]"
        ),
        "age_min": age_min,
        "age_max": age_max,
        "interpolation": "linear_over_all_history_rows",
    }
    series_by_label: dict[str, dict[str, list[float]]] = {}
    for arm in arms:
        ages = arm.hist["star_age"]
        order = np.argsort(ages, kind="mergesort")
        uniq_ag, uniq_idx = np.unique(ages[order], return_index=True)
        arm_series: dict[str, list[float]] = {}
        for col in cols:
            if col not in arm.hist:
                continue
            yy = arm.hist[col][order][uniq_idx]
            arm_series[col] = [float(v) for v in np.interp(grid, uniq_ag, yy)]
        series_by_label[arm.label] = arm_series
    return [float(x) for x in grid], meta, series_by_label


def _eval_quantity(
    data: dict[str, np.ndarray], expr: str, idx: int, frac: float
) -> float:
    m = _LOG10_RE.match(expr.strip())
    col = m.group(1) if m else expr.strip()
    arr = data[col]
    if frac == 0.0 or idx + 1 >= len(arr):
        raw = float(arr[idx])
    else:
        raw = float(arr[idx] + frac * (arr[idx + 1] - arr[idx]))
    if m:
        if raw <= 0.0:
            raise ValueError(f"log10({col}) received non-positive value {raw}")
        return math.log10(raw)
    return raw


def check_window_coverage(
    label: str, ages: np.ndarray, w_start: float, w_end: float
) -> None:
    """Strictly refuse any run that does not span ``[w_start, w_end]``."""
    a0, a1 = float(ages[0]), float(ages[-1])
    if a0 > w_start:
        raise WindowCoverageError(
            f"{label}: star_age[0]={a0:.6e} > window_start={w_start:.6e}"
        )
    if a1 < w_end:
        raise WindowCoverageError(
            f"{label}: star_age[-1]={a1:.6e} < window_end={w_end:.6e}"
        )


def compute_fixed_age_means(
    label: str,
    data: dict[str, np.ndarray],
    w_start: float,
    w_end: float,
    suffix: str,
    n_grid: int = 2000,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute exact piecewise-linear trapezoid means + grid diagnostic."""
    ages = data["star_age"]
    check_window_coverage(label, ages, w_start, w_end)
    order = np.argsort(ages, kind="mergesort")
    ag = ages[order]
    uniq_ag, uniq_idx = np.unique(ag, return_index=True)
    grid = np.linspace(w_start, w_end, n_grid)
    span = w_end - w_start
    out: dict[str, float] = {}
    grid_diffs: dict[str, float] = {}
    for col in ("log_L", "log_Teff", "log_R", "center_h1", "mass_conv_core"):
        if col not in data:
            continue
        yy = data[col][order][uniq_idx]
        # Exact piecewise-linear trapezoid over [w_start, w_end] using exact
        # linear interpolation at w_start and w_end plus every interior step.
        inside = (uniq_ag > w_start) & (uniq_ag < w_end)
        seg_x = np.concatenate(([w_start], uniq_ag[inside], [w_end]))
        seg_y = np.interp(seg_x, uniq_ag, yy)
        mean_trapz = _trapz(seg_y, seg_x) / span
        # Diagnostic comparison against a 2000-pt uniform grid average.
        mean_grid = float(np.mean(np.interp(grid, uniq_ag, yy)))
        key = f"mean_{col}_{suffix}"
        out[key] = mean_trapz
        grid_diffs[key] = abs(mean_trapz - mean_grid)
    return out, grid_diffs


def _mean_age_over_xc(
    data: dict[str, np.ndarray], x_hi: float, x_lo: float, n_grid: int = 500
) -> float:
    xc = data["center_h1"]
    ag = data["star_age"]
    idx_start = max(i for i in range(len(xc)) if xc[i] >= x_hi)
    idx_end = next(i for i in range(idx_start, len(xc)) if xc[i] <= x_lo)
    seg_x = xc[idx_start : idx_end + 1][::-1]
    seg_a = ag[idx_start : idx_end + 1][::-1]
    uniq_x, uniq_idx = np.unique(seg_x, return_index=True)
    grid = np.linspace(x_lo, x_hi, n_grid)
    return float(np.mean(np.interp(grid, uniq_x, seg_a[uniq_idx])))


def _parse_run_log(path: pathlib.Path) -> tuple[float, float, int, int]:
    wall_s = float("nan")
    rss_gb = float("nan")
    steps = -1
    retries = -1
    if not path.is_file():
        return wall_s, rss_gb, steps, retries
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _SUMMARY_RE.match(raw.strip())
        if m:
            steps = int(m.group(5).split("/")[0])
            retries = int(m.group(6).split("/")[0])
            wall_s = float(m.group(7))
            rss_gb = float(m.group(8))
    return wall_s, rss_gb, steps, retries


@dataclasses.dataclass
class ArmScore:
    label: str
    path: pathlib.Path
    metrics: dict[str, float]
    grid_diffs: dict[str, float]
    meta: dict[str, Any]
    hist: dict[str, np.ndarray]


def score_arm(
    arm_dir: pathlib.Path,
    *,
    case: str = "",
    spec: dict[str, Any],
    w_start: float,
    w_end: float,
    suffix: str,
    crossing_interp: str = "linear",
) -> ArmScore:
    """Score one downloaded ``ladder-overlay-*`` directory."""
    ov = json.loads((arm_dir / "overlay_record.json").read_text("utf-8"))
    res = json.loads((arm_dir / "result.json").read_text("utf-8"))
    _, data = load_mesa_history(arm_dir / "trace" / "LOGS" / "history.data")
    label = str(ov["label"])
    wall_s, rss_gb, steps, retries = _parse_run_log(arm_dir / "run.log")

    clocks = {
        str(c["name"]): _clock_row_index_and_frac(
            data, c, crossing_interp=crossing_interp
        )
        for c in spec["clocks"]
    }
    metrics: dict[str, float] = {}
    for obs in spec["observables"]:
        if obs.get("kind") != "event":
            continue
        name = str(obs["name"])
        idx, frac = clocks[str(obs["clock"])]
        metrics[name] = _eval_quantity(data, str(obs["quantity"]), idx, frac)

    win_means, grid_diffs = compute_fixed_age_means(
        label, data, w_start, w_end, suffix
    )
    metrics.update(win_means)

    if case == "1.3M_ms_high_Z":
        for cname, target in (
            ("xc_0p5", 0.5),
            ("xc_0p3", 0.3),
            ("xc_0p1", 0.1),
            ("xc_1e-3", 1.0e-3),
        ):
            idx, frac = _clock_row_index_and_frac(
                data,
                {
                    "name": cname,
                    "quantity": "center_h1",
                    "value": target,
                    "direction": "falling",
                    "interp": "linear",
                },
                crossing_interp="linear",
            )
            metrics[f"age_at_{cname}"] = _eval_quantity(
                data, "star_age", idx, frac
            )
        idx, frac = _last_upward_crossing_index_and_frac(
            data, "log_L", 0.58, name="log_L_0p58_gb"
        )
        metrics["age_at_log_L_0p58_gb"] = _eval_quantity(
            data, "star_age", idx, frac
        )
        n_end = len(data["star_age"]) - 1
        metrics["age_at_end"] = _eval_quantity(data, "star_age", n_end, 0.0)
        for col in ("log_L", "log_Teff", "log_R", "he_core_mass"):
            if col in data:
                metrics[f"{col}_at_end"] = _eval_quantity(data, col, n_end, 0.0)
    elif case == "timing":
        idx, frac = _clock_row_index_and_frac(
            data,
            {
                "name": "xc_0p5",
                "quantity": "center_h1",
                "value": 0.5,
                "direction": "falling",
                "interp": "linear",
            },
            crossing_interp="linear",
        )
        metrics["age_at_xc_0p5"] = _eval_quantity(data, "star_age", idx, frac)
        metrics["mass_conv_core_at_xc_0p5"] = _eval_quantity(
            data, "mass_conv_core", idx, frac
        )
        n_end = len(data["star_age"]) - 1
        metrics["age_at_end"] = _eval_quantity(data, "star_age", n_end, 0.0)
        for col in ("log_L", "log_Teff", "log_R"):
            if col in data:
                metrics[f"{col}_at_end"] = _eval_quantity(data, col, n_end, 0.0)
    elif case == "1.5M_with_diffusion":
        for cname, target in (
            ("xc_0p5", 0.5),
            ("xc_0p3", 0.3),
            ("xc_0p1", 0.1),
        ):
            idx, frac = _clock_row_index_and_frac(
                data,
                {
                    "name": cname,
                    "quantity": "center_h1",
                    "value": target,
                    "direction": "falling",
                    "interp": "linear",
                },
                crossing_interp=crossing_interp,
            )
            for surf_col in ("surface_c12", "surface_o16"):
                key = f"log_{surf_col}_at_{cname}"
                if key not in metrics:
                    metrics[key] = _eval_quantity(
                        data, f"log10({surf_col})", idx, frac
                    )
            if cname == "xc_0p1" and "age_at_xc_0p1" not in metrics:
                metrics["age_at_xc_0p1"] = _eval_quantity(
                    data, "star_age", idx, frac
                )
        if "age_at_xc_0p5" not in metrics:
            idx, frac = _clock_row_index_and_frac(
                data,
                {
                    "name": "xc_0p5",
                    "quantity": "center_h1",
                    "value": 0.5,
                    "direction": "falling",
                    "interp": "linear",
                },
                crossing_interp=crossing_interp,
            )
            metrics["age_at_xc_0p5"] = _eval_quantity(
                data, "star_age", idx, frac
            )
        metrics["mean_age_xc_0p60_0p50"] = _mean_age_over_xc(data, 0.60, 0.50)
    else:
        if "age_at_xc_0p5" not in metrics:
            idx, frac = _clock_row_index_and_frac(
                data,
                {
                    "name": "xc_0p5",
                    "quantity": "center_h1",
                    "value": 0.5,
                    "direction": "falling",
                    "interp": "linear",
                },
                crossing_interp=crossing_interp,
            )
            metrics["age_at_xc_0p5"] = _eval_quantity(
                data, "star_age", idx, frac
            )
        metrics["mean_age_xc_0p60_0p50"] = _mean_age_over_xc(data, 0.60, 0.50)

    metrics["steps"] = float(steps if steps >= 0 else len(data["model_number"]))
    metrics["retries"] = float(max(retries, 0))
    metrics["num_zones_end"] = float(data["num_zones"][-1])
    metrics["wall_s"] = wall_s
    metrics["peak_rss_gb"] = rss_gb
    meta = {
        "verdict": res.get("verdict"),
        "finished": res.get("finished"),
        "termination_code": res.get("termination_code"),
        "overlay_sha256": ov.get("overlay_sha256"),
        "rendered_overlay": ov.get("rendered_overlay"),
    }
    return ArmScore(label, arm_dir, metrics, grid_diffs, meta, data)


def _read_profile_index(path: pathlib.Path) -> list[tuple[int, int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[tuple[int, int]] = []
    for ln in lines[1:]:
        toks = ln.split()
        if len(toks) >= 3:
            out.append((int(toks[0]), int(toks[2])))
    if not out:
        raise ValueError(f"{path}: no profile entries")
    return out


def _extract_core_edge_q(
    profile_data: dict[str, np.ndarray], q_core: float, delta_q: float = 0.05
) -> tuple[float, ...]:
    if "q" in profile_data:
        q = profile_data["q"]
    elif "mass" in profile_data:
        m = profile_data["mass"]
        q = m / float(np.max(m))
    elif "dm" in profile_data:
        dm = profile_data["dm"]
        # MESA profiles are surface-first; cumulative mass from centre.
        q = np.cumsum(dm[::-1])[::-1] / float(np.sum(dm))
    else:
        raise ValueError("profile lacks q, mass, and dm columns")
    mask = (q >= q_core - delta_q) & (q <= q_core + delta_q)
    return tuple(sorted(float(x) for x in q[mask]))


def check_profiles_core_edge(
    arms: list[ArmScore], delta_q: float = 0.05
) -> dict[str, Any]:
    """Compare zone mass coordinates near the convective core edge."""
    final_grids: dict[str, tuple[float, ...]] = {}
    matched_xc_grids: dict[str, tuple[float, ...]] = {}
    target_xc: float | None = None

    for arm in arms:
        logs = arm.path / "trace" / "LOGS"
        idx_path = logs / "profiles.index"
        if not idx_path.is_file():
            raise FileNotFoundError(f"missing {idx_path}")
        entries = _read_profile_index(idx_path)
        last_model, last_prof = entries[-1]
        _, pdata = load_mesa_history(logs / f"profile{last_prof}.data")
        m_hist = arm.hist["model_number"]
        row_i = int(np.argmin(np.abs(m_hist - last_model)))
        q_core = float(
            arm.hist["mass_conv_core"][row_i] / arm.hist["star_mass"][row_i]
        )
        final_grids[arm.label] = _extract_core_edge_q(pdata, q_core, delta_q)

        # Matched center_h1 profile: pick profile nearest target_xc (default
        # middle of first arm's available profile center_h1 values).
        if target_xc is None:
            mid_model = entries[len(entries) // 2][0]
            ri = int(np.argmin(np.abs(m_hist - mid_model)))
            target_xc = float(arm.hist["center_h1"][ri])
        best_model, best_prof = min(
            entries,
            key=lambda pair: abs(
                float(
                    arm.hist["center_h1"][
                        int(np.argmin(np.abs(m_hist - pair[0])))
                    ]
                )
                - target_xc
            ),
        )
        _, mdata = load_mesa_history(logs / f"profile{best_prof}.data")
        bm_i = int(np.argmin(np.abs(m_hist - best_model)))
        bm_q_core = float(
            arm.hist["mass_conv_core"][bm_i] / arm.hist["star_mass"][bm_i]
        )
        matched_xc_grids[arm.label] = _extract_core_edge_q(
            mdata, bm_q_core, delta_q
        )

    def summarize_grids(grids: dict[str, tuple[float, ...]]) -> dict[str, Any]:
        exact_unique = len(set(grids.values()))
        rounded_unique = len(
            {tuple(round(v, 12) for v in g) for g in grids.values()}
        )
        flag = (
            "IDENTICAL_LOADED_MODEL_CELLS"
            if exact_unique < len(grids)
            else "DISTINCT"
        )
        return {
            "n_arms": len(grids),
            "distinct_exact": exact_unique,
            "distinct_1e12": rounded_unique,
            "cell_counts": {k: len(v) for k, v in grids.items()},
            "flag": flag,
        }

    return {
        "delta_q": delta_q,
        "matched_target_center_h1": target_xc,
        "final_profile": summarize_grids(final_grids),
        "matched_xc_profile": summarize_grids(matched_xc_grids),
    }


def _discover_arms(root: pathlib.Path, case: str) -> list[pathlib.Path]:
    prefix = f"ladder-overlay-star-{case}-"
    dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)
    )
    if not dirs:
        raise FileNotFoundError(f"no {prefix}* directories under {root}")
    return dirs


def _format_resolution(arms: list[ArmScore], ref_label: str) -> str:
    by_label = {a.label: a for a in arms}
    ref = by_label[ref_label]
    t2 = by_label.get("T_plus2")
    base = by_label.get("Base")
    t1 = by_label.get("T_plus")
    keys = list(arms[0].metrics.keys())

    hdr = [
        f"## Resolution Ladder (ref = `{ref_label}`)",
        "",
        "| Metric | "
        + " | ".join(a.label for a in arms)
        + f" | Base-{ref_label} | T+-{ref_label} | |B|/|T+| |",
        "| :-- | " + " | ".join("--:" for _ in arms) + " | --: | --: | --: |",
    ]
    rows: list[str] = []
    for k in keys:
        vals = " | ".join(f"{a.metrics[k]:.6g}" for a in arms)
        db = f"{base.metrics[k] - ref.metrics[k]:+.4e}" if base else "—"
        dt = f"{t1.metrics[k] - ref.metrics[k]:+.4e}" if t1 else "—"
        if base and t1 and t1.metrics[k] != ref.metrics[k]:
            num = abs(base.metrics[k] - ref.metrics[k])
            den = abs(t1.metrics[k] - ref.metrics[k])
            ratio = f"{num / den:.2f}"
        elif t2 and base and t1 and t1.metrics[k] != t2.metrics[k]:
            num = abs(base.metrics[k] - t2.metrics[k])
            den = abs(t1.metrics[k] - t2.metrics[k])
            ratio = f"{num / den:.2f}"
        else:
            ratio = "—"
        rows.append(f"| `{k}` | {vals} | {db} | {dt} | {ratio} |")
    return "\n".join(hdr + rows)


def _format_scatter(
    arms: list[ArmScore], profile_report: dict[str, Any] | None
) -> str:
    keys = list(arms[0].metrics.keys())
    lines = [
        f"## 9-Mesh Scatter Summary (n = {len(arms)})",
        "",
        "| Metric | mean | std | IQR | min | max | span |",
        "| :-- | --: | --: | --: | --: | --: | --: |",
    ]
    for k in keys:
        arr = np.asarray([a.metrics[k] for a in arms], dtype=np.float64)
        mean = float(np.mean(arr))
        std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        q25, q75 = (float(x) for x in np.percentile(arr, [25, 75]))
        lo, hi = float(np.min(arr)), float(np.max(arr))
        lines.append(
            f"| `{k}` | {mean:.6g} | {std:.4e} | {q75 - q25:.4e} | "
            f"{lo:.6g} | {hi:.6g} | {hi - lo:.4e} |"
        )
    if profile_report is not None:
        fp = profile_report["final_profile"]
        mp = profile_report["matched_xc_profile"]
        lines.extend(
            [
                "",
                "### Profile Core-Edge Distinctness",
                f"- Final profile: `{fp['distinct_exact']}/{fp['n_arms']}` "
                f"exact (`{fp['distinct_1e12']}/{fp['n_arms']}` @ 1e-12) — "
                f"**{fp['flag']}**",
                f"- Matched `center_h1≈"
                f"{profile_report['matched_target_center_h1']:.4f}`: "
                f"`{mp['distinct_exact']}/{mp['n_arms']}` exact "
                f"(`{mp['distinct_1e12']}/{mp['n_arms']}` @ 1e-12) — "
                f"**{mp['flag']}**",
            ]
        )
    return "\n".join(lines)


def _write_synth_profile(
    logs: pathlib.Path, num: int, model: int, q_vals: list[float]
) -> None:
    lines = [
        "1 2",
        "model_number star_age",
        f"{model} 1.0E+06",
        "",
        "1 2",
        "zone q",
    ]
    for z, q in enumerate(q_vals, start=1):
        lines.append(f"{z} {q:.16E}")
    (logs / f"profile{num}.data").write_text("\n".join(lines) + "\n", "utf-8")


def _run_self_test() -> int:
    # 1. WindowCoverageError on truncated and late-start histories.
    with pytest_raises(WindowCoverageError):
        check_window_coverage(
            "trunc", np.array([0.0, 5.0e6, 8.5e6]), 6.0e6, 9.0e6
        )
    with pytest_raises(WindowCoverageError):
        check_window_coverage(
            "late_start", np.array([6.5e6, 8.0e6, 9.5e6]), 6.0e6, 9.0e6
        )
    check_window_coverage("ok", np.array([0.0, 6.0e6, 9.0e6]), 6.0e6, 9.0e6)

    # 2. Profile core-edge distinctness (identical vs shifted grids).
    with tempfile.TemporaryDirectory() as td:
        base = pathlib.Path(td)

        def make_arm(name: str, q_vals: list[float]) -> ArmScore:
            adir = base / name
            logs = adir / "trace" / "LOGS"
            logs.mkdir(parents=True)
            (logs / "profiles.index").write_text(
                "1\n10 1 1\n", encoding="utf-8"
            )
            _write_synth_profile(logs, 1, 10, q_vals)
            hist = {
                "model_number": np.array([10.0]),
                "center_h1": np.array([0.5]),
                "mass_conv_core": np.array([5.0]),
                "star_mass": np.array([16.0]),
            }
            return ArmScore(name, adir, {}, {}, {}, hist)

        same = check_profiles_core_edge(
            [
                make_arm("a1", [0.33, 0.3125, 0.29]),
                make_arm("a2", [0.33, 0.3125, 0.29]),
            ]
        )
        assert same["final_profile"]["flag"] == "IDENTICAL_LOADED_MODEL_CELLS"
        assert same["final_profile"]["distinct_exact"] == 1

        shifted = check_profiles_core_edge(
            [
                make_arm("b1", [0.33, 0.3125, 0.29]),
                make_arm("b2", [0.331, 0.3135, 0.291]),
            ]
        )
        assert shifted["final_profile"]["flag"] == "DISTINCT"
        assert shifted["final_profile"]["distinct_exact"] == 2

    # 3. Last upward crossing of log_L = 0.58 (multi-crossing + exact vertex).
    mc_data = {
        "star_age": np.array(
            [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], dtype=np.float64
        ),
        "log_L": np.array(
            [0.50, 0.58, 0.62, 0.54, 0.56, 0.60, 0.59, 0.55, 0.52],
            dtype=np.float64,
        ),
    }
    i_up, f_up = _last_upward_crossing_index_and_frac(
        mc_data, "log_L", 0.58, name="log_L_0p58_gb"
    )
    age_up = _eval_quantity(mc_data, "star_age", i_up, f_up)
    assert abs(age_up - 4.5) < 1e-12, f"expected 4.5, got {age_up}"

    v_data = {
        "star_age": np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64),
        "log_L": np.array(
            [0.50, 0.58, 0.61, 0.55, 0.58, 0.62], dtype=np.float64
        ),
    }
    i_v, f_v = _last_upward_crossing_index_and_frac(
        v_data, "log_L", 0.58, name="log_L_0p58_gb"
    )
    age_v = _eval_quantity(v_data, "star_age", i_v, f_v)
    assert abs(age_v - 4.0) < 1e-12, f"expected 4.0, got {age_v}"

    # 4. Equal-age linear interpolation across arms with different spans.
    eq_a1 = ArmScore(
        "a1",
        pathlib.Path("."),
        {},
        {},
        {},
        {
            "star_age": np.array([0.0, 2.0, 5.0, 10.0], dtype=np.float64),
            "log_L": np.array([1.0, 5.0, 11.0, 21.0], dtype=np.float64),
            "log_Teff": np.array([4.0, 4.2, 4.5, 5.0], dtype=np.float64),
        },
    )
    eq_a2 = ArmScore(
        "a2",
        pathlib.Path("."),
        {},
        {},
        {},
        {
            "star_age": np.array([1.0, 4.0, 8.0], dtype=np.float64),
            "log_L": np.array([10.0, 13.0, 17.0], dtype=np.float64),
            "log_Teff": np.array([3.5, 3.8, 4.2], dtype=np.float64),
        },
    )
    grid, eq_meta, eq_series = compute_equal_age_arrays(
        [eq_a1, eq_a2], 8, ("log_L", "log_Teff")
    )
    assert abs(eq_meta["age_min"] - 1.0) < 1e-12
    assert abs(eq_meta["age_max"] - 8.0) < 1e-12
    for j, t in enumerate(grid):
        assert abs(eq_series["a1"]["log_L"][j] - (2.0 * t + 1.0)) < 1e-12
        assert abs(eq_series["a1"]["log_Teff"][j] - (0.1 * t + 4.0)) < 1e-12
        assert abs(eq_series["a2"]["log_L"][j] - (t + 9.0)) < 1e-12
        assert abs(eq_series["a2"]["log_Teff"][j] - (0.1 * t + 3.4)) < 1e-12

    # 5. Linear surface interpolation followed by log10 (+ error on <= 0).
    s_data = {
        "center_h1": np.array([0.6, 0.4, 0.2], dtype=np.float64),
        "surface_c12": np.array([1.0e-3, 3.0e-3, 5.0e-3], dtype=np.float64),
        "surface_bad": np.array([1.0e-3, -1.0e-3, -2.0e-3], dtype=np.float64),
    }
    si, sf = _clock_row_index_and_frac(
        s_data,
        {
            "name": "xc_0p5",
            "quantity": "center_h1",
            "value": 0.5,
            "direction": "falling",
            "interp": "linear",
        },
        crossing_interp="linear",
    )
    lv = _eval_quantity(s_data, "log10(surface_c12)", si, sf)
    assert abs(lv - math.log10(2.0e-3)) < 1e-12, f"got {lv}"
    with pytest_raises(ValueError):
        _eval_quantity(s_data, "log10(surface_bad)", si, sf)

    print(
        "self-test: ok (window coverage refusal + profile distinctness + "
        "last upward crossing + equal-age interpolation + log10 surface)"
    )
    return 0


class pytest_raises:  # minimal stdlib context manager
    def __init__(self, exc: type[BaseException]) -> None:
        self._exc = exc

    def __enter__(self) -> None:
        return None

    def __exit__(self, exc_type: Any, _exc: Any, _tb: Any) -> bool:
        if exc_type is None or not issubclass(exc_type, self._exc):
            raise AssertionError(f"expected {self._exc.__name__}")
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dir", type=pathlib.Path)
    parser.add_argument("--case", choices=sorted(DEFAULT_WINDOWS))
    parser.add_argument("--mode", choices=("resolution", "scatter"))
    parser.add_argument("--drift-toml", type=pathlib.Path, default=None)
    parser.add_argument(
        "--repo-root", type=pathlib.Path, default=pathlib.Path.cwd()
    )
    parser.add_argument("--window-start", type=float, default=None)
    parser.add_argument("--window-end", type=float, default=None)
    parser.add_argument(
        "--crossing-interp",
        choices=("linear", "toml"),
        default="linear",
        help="Clock crossing interpolation rule (default: linear).",
    )
    parser.add_argument(
        "--equal-age-points",
        type=int,
        default=None,
        help=(
            "Common overlap equal-age grid size (default: 200 for "
            "1.3M_ms_high_Z and timing; 0/off for 16M and 1.5M)."
        ),
    )
    parser.add_argument("--ref", default="")
    parser.add_argument("--check-profiles", action="store_true")
    parser.add_argument("--delta-q", type=float, default=0.05)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if not (args.dir and args.case and args.mode):
        parser.error("--dir, --case, and --mode are required")

    w0, w1, suffix = DEFAULT_WINDOWS[args.case]
    w_start = args.window_start if args.window_start is not None else w0
    w_end = args.window_end if args.window_end is not None else w1
    spec = load_drift_spec(
        case=args.case, drift_toml=args.drift_toml, repo_root=args.repo_root
    )
    arm_dirs = _discover_arms(args.dir, args.case)
    try:
        arms = [
            score_arm(
                d,
                case=args.case,
                spec=spec,
                w_start=w_start,
                w_end=w_end,
                suffix=suffix,
                crossing_interp=args.crossing_interp,
            )
            for d in arm_dirs
        ]
    except WindowCoverageError as exc:
        print(f"ERROR (WindowCoverageError): {exc}", file=sys.stderr)
        return 2

    eq_points = (
        args.equal_age_points
        if args.equal_age_points is not None
        else DEFAULT_EQUAL_AGE_POINTS[args.case]
    )
    if eq_points > 0:
        eq_grid, eq_meta, eq_series = compute_equal_age_arrays(arms, eq_points)
    else:
        eq_grid, eq_meta, eq_series = None, None, None

    max_grid_diff = max(
        (v for a in arms for v in a.grid_diffs.values()), default=0.0
    )
    toml_non_linear_clocks = [
        f"{c['name']} ({c['interp']})"
        for c in spec["clocks"]
        if c.get("interp") and str(c.get("interp")) != "linear"
    ]
    interp_rules = {
        "crossing_rule": (
            "linear_between_bracketing_steps"
            if args.crossing_interp == "linear"
            else "drift_toml_per_clock"
        ),
        "window_edge_rule": "exact_linear_interpolation_at_w_start_and_w_end",
        "window_integrator": "exact_piecewise_linear_trapezoid",
        "toml_non_linear_clocks": toml_non_linear_clocks,
    }
    profile_report = (
        check_profiles_core_edge(arms, args.delta_q)
        if args.check_profiles
        else None
    )

    if args.mode == "resolution":
        labels = [a.label for a in arms]
        ref_label = args.ref or (
            "F"
            if "F" in labels
            else ("T_plus2" if "T_plus2" in labels else labels[-1])
        )
        text = _format_resolution(arms, ref_label)
    else:
        text = _format_scatter(arms, profile_report)

    print(text)
    print(f"\nmax |trapz_mean - grid_mean|: {max_grid_diff:.3e}")

    if args.json_out is not None:
        arm_payloads: list[dict[str, Any]] = []
        for a in arms:
            entry: dict[str, Any] = {
                "label": a.label,
                "metrics": a.metrics,
                "meta": a.meta,
                "grid_diffs": a.grid_diffs,
            }
            if eq_series is not None:
                entry["equal_age_series"] = eq_series[a.label]
            arm_payloads.append(entry)
        payload: dict[str, Any] = {
            "case": args.case,
            "mode": args.mode,
            "window": [w_start, w_end],
            "interpolation_rules": interp_rules,
            "max_trapz_vs_grid_diff": max_grid_diff,
            "arms": arm_payloads,
            "profiles": profile_report,
        }
        if eq_grid is not None and eq_meta is not None:
            payload["equal_age_grid"] = eq_grid
            payload["equal_age_grid_meta"] = eq_meta
        args.json_out.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
