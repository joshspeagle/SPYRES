#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build G2 (#2217) Decision 3 bands and cost-error tables for all 4 stars.

Reads scored resolution-ladder and 9-mesh scatter JSON files plus pinned
observable floors from ``benchmarks/v030/drift/*.toml`` and writes
``bands_summary.json`` and ``bands_summary.md``.

Decision 3 rule:
- ``decision3_limit = max(2 * |Base - lim|, sc_span)`` (or ``2 * |Base - lim|``
  when ``sc_span`` is unavailable).
- ``cap = 5 * |Base - lim|``.
- ``status = "not resolved"`` if ``u_extrap > 0.5 * |Base - lim|`` or
  ``(sc_span is not None and sc_span > 0.5 * |Base - lim|)``, else
  ``"resolved"``.
- No ``"not resolved"`` row may be used as a tier-1 judge until another
  observable is selected.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import subprocess
import tomllib
from typing import Any

import numpy as np

RUNGS_16M: tuple[str, ...] = (
    "C4",
    "C2",
    "T_minus",
    "M_minus",
    "Base",
    "M_plus",
    "T_plus",
    "F",
    "T_plus2",
    "F2",
)
RUNGS_9: tuple[str, ...] = (
    "C4",
    "C2",
    "T_minus",
    "M_minus",
    "Base",
    "M_plus",
    "T_plus",
    "F",
    "T_plus2",
)
RUNGS_15M: tuple[str, ...] = (
    "C4",
    "C2",
    "T_minus",
    "M_minus",
    "Base",
    "M_plus",
    "T_plus",
    "T_plus2",
    "T_plus3",
    "F",
)
SCATTER_ARMS: tuple[str, ...] = (
    "m0.44",
    "m0.455",
    "m0.47",
    "m0.485",
    "m0.50",
    "m0.515",
    "m0.53",
    "m0.545",
    "m0.56",
)
COST_KEYS: frozenset[str] = frozenset(
    {"steps", "retries", "num_zones_end", "wall_s", "peak_rss_gb"}
)
CONSERVATION_KEY = "log_rel_run_E_err_at_end"

METRICS_16M_SCIENCE: tuple[str, ...] = (
    "mass_conv_core_at_xc_0p5",
    "mass_conv_core_at_xc_0p2",
    "mass_conv_core_at_xc_0p05",
    "age_at_end",
    "he_core_mass_at_end",
    "log_L_at_end",
    "log_Teff_at_end",
    "age_at_xc_0p5",
    "conv_mx1_top_at_xc_0p2",
    "mean_log_L_6e6_9e6",
    "mean_log_Teff_6e6_9e6",
    "mean_log_R_6e6_9e6",
    "mean_center_h1_6e6_9e6",
    "mean_mass_conv_core_6e6_9e6",
    "mean_age_xc_0p60_0p50",
)
METRICS_15M_MAIN: tuple[str, ...] = (
    "age_at_end",
    "log_surface_c12_at_xc_0p5",
    "log_surface_c12_at_xc_0p3",
    "log_surface_c12_at_xc_0p1",
    "log_surface_o16_at_xc_0p5",
    "log_surface_o16_at_xc_0p3",
    "log_surface_o16_at_xc_0p1",
    "log_L_at_end",
    "log_Teff_at_end",
    "age_at_xc_0p3",
    "age_at_xc_0p1",
    "he_core_mass_at_end",
    "mass_conv_core_at_xc_0p3",
    "age_at_xc_0p5",
    "mean_log_L_1p2e9_1p95e9",
    "mean_log_Teff_1p2e9_1p95e9",
    "mean_log_R_1p2e9_1p95e9",
    "mean_center_h1_1p2e9_1p95e9",
    "mean_mass_conv_core_1p2e9_1p95e9",
    "mean_age_xc_0p60_0p50",
)
METRICS_15M_RETIRED: tuple[str, ...] = (
    "log_surface_c12_at_end",
    "log_surface_o16_at_end",
)


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_drift_meta(
    repo_root: pathlib.Path, case: str
) -> tuple[dict[str, float], dict[str, str]]:
    rel = f"benchmarks/v030/drift/{case}.toml"
    on_disk = repo_root / rel
    if on_disk.is_file():
        text = on_disk.read_text(encoding="utf-8")
    else:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "show", f"origin/lab/v030:{rel}"],
            capture_output=True,
            text=True,
            check=True,
        )
        text = proc.stdout
    spec = tomllib.loads(text)
    floors: dict[str, float] = {}
    units: dict[str, str] = {}
    for obs in spec["observables"]:
        name = str(obs["name"])
        floors[name] = float(obs["floor"])
        units[name] = str(obs.get("units", ""))
    return floors, units


def _scatter_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q25, q75 = (float(x) for x in np.percentile(arr, [25.0, 75.0]))
    lo = float(np.min(arr))
    hi = float(np.max(arr))
    full_span = hi - lo
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "iqr": q75 - q25,
        "half_span": 0.5 * full_span,
        "full_span": full_span,
        "min": lo,
        "max": hi,
    }


def _rel_pct(diff: float, ref: float) -> float | None:
    if ref == 0.0:
        return None
    return 100.0 * diff / abs(ref)


def _decision3(
    *,
    default_err: float,
    u_extrap: float,
    sc_span: float | None,
) -> dict[str, Any]:
    abs_err = abs(default_err)
    half_err = 0.5 * abs_err
    d3_limit = (
        max(2.0 * abs_err, sc_span) if sc_span is not None else 2.0 * abs_err
    )
    cap = max(5.0 * abs_err, d3_limit)
    not_resolved = (u_extrap > half_err) or (
        sc_span is not None and sc_span > half_err
    )
    reasons: list[str] = []
    if u_extrap > half_err:
        reasons.append("u_extrap>0.5*|Base-lim|")
    if sc_span is not None and sc_span > half_err:
        reasons.append("sc_span>0.5*|Base-lim|")
    return {
        "decision3_limit": d3_limit,
        "cap": cap,
        "status": "not resolved" if not_resolved else "resolved",
        "status_reasons": reasons,
    }


def _assert_finite_tree(obj: Any, path: str = "$") -> None:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"non-finite float at {path}: {obj}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_finite_tree(v, f"{path}[{i}]")


def _cost_error_front(
    by_arm: dict[str, dict[str, Any]],
    rungs: tuple[str, ...],
    lim_by_metric: dict[str, float],
) -> list[dict[str, Any]]:
    front: list[dict[str, Any]] = []
    for lbl in rungs:
        m = by_arm[lbl]["metrics"]
        front.append(
            {
                "arm": lbl,
                "steps": int(m["steps"]),
                "retries": int(m["retries"]),
                "num_zones_end": int(m["num_zones_end"]),
                "wall_s": float(m["wall_s"]),
                "peak_rss_gb": float(m["peak_rss_gb"]),
                "abs_err_vs_lim": {
                    k: abs(float(m[k]) - lim_by_metric[k])
                    for k in lim_by_metric
                },
            }
        )
    return front


def _analyze_joint_16m(
    *,
    repo_root: pathlib.Path,
    res_path: pathlib.Path,
    sc_path: pathlib.Path,
) -> dict[str, Any]:
    j_res = json.loads(res_path.read_text(encoding="utf-8"))
    j_sc = json.loads(sc_path.read_text(encoding="utf-8"))
    by_arm = {a["label"]: a for a in j_res["arms"]}
    sc_by_arm = {a["label"]: a for a in j_sc["arms"]}
    floors, units = _load_drift_meta(repo_root, "16M_predictive_mix")

    rows: list[dict[str, Any]] = []
    lim_by_metric: dict[str, float] = {}
    for metric in METRICS_16M_SCIENCE:
        base = float(by_arm["Base"]["metrics"][metric])
        f1 = float(by_arm["F"]["metrics"][metric])
        f2 = float(by_arm["F2"]["metrics"][metric])
        tp = float(by_arm["T_plus"]["metrics"][metric])
        tp2 = float(by_arm["T_plus2"]["metrics"][metric])

        d1_j = base - f1
        d2_j = f1 - f2
        r_j = (d1_j / d2_j) if d2_j != 0.0 else None
        p_obs = (
            math.log(r_j) / math.log(2.0)
            if (r_j is not None and r_j > 0.0)
            else None
        )
        lim_t = 2.0 * tp2 - tp

        if d1_j * d2_j > 0.0 and r_j is not None and r_j > 1.2:
            lim = 2.0 * f2 - f1
            lim_pobs = f2 - d2_j / (r_j - 1.0) if r_j >= 1.5 else lim
            u_extrap = max(abs(f2 - lim), abs(lim_pobs - lim))
            method = "joint_p1"
        else:
            lim = f2
            lim_pobs = None
            u_extrap = max(abs(f1 - f2), abs(tp2 - f2))
            method = "fallback_F2"

        sc = _scatter_stats(
            [float(sc_by_arm[a]["metrics"][metric]) for a in SCATTER_ARMS]
        )
        default_err = base - lim
        d3 = _decision3(
            default_err=default_err,
            u_extrap=u_extrap,
            sc_span=sc["full_span"],
        )
        lim_by_metric[metric] = lim
        rows.append(
            {
                "metric": metric,
                "units": units.get(metric, ""),
                "floor": floors.get(metric),
                "Base": base,
                "F": f1,
                "T_plus2": tp2,
                "F2": f2,
                "d1_J": d1_j,
                "d2_J": d2_j,
                "r_J": r_j,
                "p_obs": p_obs,
                "lim": lim,
                "lim_pobs": lim_pobs,
                "lim_T_crosscheck": lim_t,
                "method": method,
                "default_err": default_err,
                "default_err_rel_pct": _rel_pct(default_err, lim),
                "u_extrap": u_extrap,
                "sc_std": sc["std"],
                "sc_span": sc["full_span"],
                "scatter": sc,
                **d3,
            }
        )

    return {
        "case": "16M_predictive_mix",
        "rungs": list(RUNGS_16M),
        "notes": [
            "Joint ladder Base(1) -> F(0.5) -> F2(0.25) with 9-mesh scatter.",
            "he_core_mass_at_end: F and F2 agree to ~2.7e-14 (quantized cell "
            "boundary); status reflects sc_span > 0.5*|Base-lim|.",
        ],
        "window": j_res["window"],
        "interpolation_rules": j_res["interpolation_rules"],
        "profiles": j_sc["profiles"],
        "rows": rows,
        "conservation_gate": {
            "metric": CONSERVATION_KEY,
            "floor": floors.get(CONSERVATION_KEY),
            "by_rung": {
                lbl: float(by_arm[lbl]["metrics"][CONSERVATION_KEY])
                for lbl in RUNGS_16M
            },
            "scatter": _scatter_stats(
                [
                    float(sc_by_arm[a]["metrics"][CONSERVATION_KEY])
                    for a in SCATTER_ARMS
                ]
            ),
        },
        "cost_error_front": _cost_error_front(by_arm, RUNGS_16M, lim_by_metric),
    }


def _eval_tplus3_rule(
    *,
    base: float,
    tp: float,
    tp2: float,
    tp3: float,
    f1: float,
    sc_std: float | None,
) -> dict[str, Any]:
    """Non-extrapolated bracketing rule for 1.5M with T_plus3 present."""
    d1_t = base - tp
    d2_t = tp - tp2
    d3_t = tp2 - tp3
    r1_t = (d1_t / d2_t) if d2_t != 0.0 else None
    r2_t = (d2_t / d3_t) if d3_t != 0.0 else None
    p1_t = math.log2(abs(r1_t)) if (r1_t is not None and r1_t != 0.0) else None
    p2_t = math.log2(abs(r2_t)) if (r2_t is not None and r2_t != 0.0) else None
    d_mesh = f1 - tp
    sc_ok = True if sc_std is None else (abs(d1_t) > 1.5 * sc_std)
    if d2_t * d3_t > 0.0 and abs(d3_t) < abs(d2_t) and sc_ok:
        lim = tp3 + d_mesh
        u_extrap = abs(d3_t) + abs(d_mesh)
        method = "T_plus3+d_mesh"
    else:
        lim = f1
        u_extrap = max(abs(f1 - tp3), abs(tp2 - tp3), abs(tp - tp2))
        method = "fallback_F"
    return {
        "d1_T": d1_t,
        "d2_T": d2_t,
        "d3_T": d3_t,
        "r1_T": r1_t,
        "r2_T": r2_t,
        "p1_T": p1_t,
        "p2_T": p2_t,
        "d_mesh": d_mesh,
        "lim": lim,
        "u_extrap": u_extrap,
        "method": method,
    }


def _analyze_time_plus_mesh(
    *,
    case: str,
    repo_root: pathlib.Path,
    res_path: pathlib.Path,
    sc_path: pathlib.Path | None,
    metrics: tuple[str, ...],
    retired_metrics: tuple[str, ...] = (),
    notes: list[str] | None = None,
) -> dict[str, Any]:
    j_res = json.loads(res_path.read_text(encoding="utf-8"))
    by_arm = {a["label"]: a for a in j_res["arms"]}
    has_tplus3 = "T_plus3" in by_arm
    rungs = RUNGS_15M if has_tplus3 else RUNGS_9
    j_sc = (
        json.loads(sc_path.read_text(encoding="utf-8"))
        if sc_path is not None
        else None
    )
    sc_by_arm = {a["label"]: a for a in j_sc["arms"]} if j_sc else None
    floors, units = _load_drift_meta(repo_root, case)

    def build_row(metric: str) -> dict[str, Any]:
        base = float(by_arm["Base"]["metrics"][metric])
        mp = float(by_arm["M_plus"]["metrics"][metric])
        f1 = float(by_arm["F"]["metrics"][metric])
        tp = float(by_arm["T_plus"]["metrics"][metric])
        tp2 = float(by_arm["T_plus2"]["metrics"][metric])

        sc = (
            _scatter_stats(
                [float(sc_by_arm[a]["metrics"][metric]) for a in SCATTER_ARMS]
            )
            if sc_by_arm is not None
            else None
        )
        d_mesh_base = mp - base
        lim_t = 2.0 * tp2 - tp

        if has_tplus3:
            tp3 = float(by_arm["T_plus3"]["metrics"][metric])
            ev = _eval_tplus3_rule(
                base=base,
                tp=tp,
                tp2=tp2,
                tp3=tp3,
                f1=f1,
                sc_std=sc["std"] if sc is not None else None,
            )
            default_err = base - ev["lim"]
            d3 = _decision3(
                default_err=default_err,
                u_extrap=ev["u_extrap"],
                sc_span=sc["full_span"] if sc is not None else None,
            )
            return {
                "metric": metric,
                "units": units.get(metric, ""),
                "floor": floors.get(metric),
                "Base": base,
                "M_plus": mp,
                "T_plus": tp,
                "F": f1,
                "T_plus2": tp2,
                "T_plus3": tp3,
                "d1_T": ev["d1_T"],
                "d2_T": ev["d2_T"],
                "d3_T": ev["d3_T"],
                "r1_T": ev["r1_T"],
                "r2_T": ev["r2_T"],
                "p1_T": ev["p1_T"],
                "p2_T": ev["p2_T"],
                "r_T": ev["r1_T"],
                "p_obs_T": ev["p1_T"],
                "d_mesh": ev["d_mesh"],
                "d_mesh_base": d_mesh_base,
                "lim_T": lim_t,
                "lim": ev["lim"],
                "method": ev["method"],
                "default_err": default_err,
                "default_err_rel_pct": _rel_pct(default_err, ev["lim"]),
                "Base_minus_lim_T": base - lim_t,
                "Base_minus_T_plus3": base - tp3,
                "Base_minus_F": base - f1,
                "u_extrap": ev["u_extrap"],
                "sc_std": sc["std"] if sc is not None else None,
                "sc_span": sc["full_span"] if sc is not None else None,
                "scatter": sc,
                **d3,
            }

        d1_t = base - tp
        d2_t = tp - tp2
        r_t = (d1_t / d2_t) if d2_t != 0.0 else None
        p_obs_t = (
            math.log(r_t) / math.log(2.0)
            if (r_t is not None and r_t > 0.0)
            else None
        )
        d_mesh = f1 - tp
        sc_ok = True if sc is None else (abs(d1_t) > 1.5 * sc["std"])

        if d1_t * d2_t > 0.0 and r_t is not None and r_t > 1.1 and sc_ok:
            lim = 2.0 * tp2 - 2.0 * tp + f1
            u_extrap = abs(tp2 - tp) + abs(f1 - tp)
            method = "time_p1+d_mesh"
        else:
            lim = f1
            u_extrap = max(abs(f1 - tp2), abs(tp - tp2))
            method = "fallback_F"

        default_err = base - lim
        d3 = _decision3(
            default_err=default_err,
            u_extrap=u_extrap,
            sc_span=sc["full_span"] if sc is not None else None,
        )
        return {
            "metric": metric,
            "units": units.get(metric, ""),
            "floor": floors.get(metric),
            "Base": base,
            "M_plus": mp,
            "T_plus": tp,
            "F": f1,
            "T_plus2": tp2,
            "d1_T": d1_t,
            "d2_T": d2_t,
            "r_T": r_t,
            "p_obs_T": p_obs_t,
            "d_mesh": d_mesh,
            "d_mesh_base": d_mesh_base,
            "lim_T": lim_t,
            "lim": lim,
            "method": method,
            "default_err": default_err,
            "default_err_rel_pct": _rel_pct(default_err, lim),
            "Base_minus_lim_T": base - lim_t,
            "Base_minus_F": base - f1,
            "u_extrap": u_extrap,
            "sc_std": sc["std"] if sc is not None else None,
            "sc_span": sc["full_span"] if sc is not None else None,
            "scatter": sc,
            **d3,
        }

    rows = [build_row(m) for m in metrics]
    retired_rows = [build_row(m) for m in retired_metrics]
    lim_by_metric = {r["metric"]: float(r["lim"]) for r in rows}

    cons_gate = None
    if CONSERVATION_KEY in by_arm["Base"]["metrics"]:
        cons_gate = {
            "metric": CONSERVATION_KEY,
            "floor": floors.get(CONSERVATION_KEY),
            "by_rung": {
                lbl: float(by_arm[lbl]["metrics"][CONSERVATION_KEY])
                for lbl in rungs
            },
            "scatter": (
                _scatter_stats(
                    [
                        float(sc_by_arm[a]["metrics"][CONSERVATION_KEY])
                        for a in SCATTER_ARMS
                    ]
                )
                if sc_by_arm is not None
                else None
            ),
        }

    return {
        "case": case,
        "rungs": list(rungs),
        "notes": notes or [],
        "window": j_res["window"],
        "interpolation_rules": j_res["interpolation_rules"],
        "profiles": j_sc["profiles"] if j_sc is not None else None,
        "rows": rows,
        "retired_rows": retired_rows,
        "conservation_gate": cons_gate,
        "cost_error_front": _cost_error_front(by_arm, rungs, lim_by_metric),
    }


def _fmt_opt(val: float | None, spec: str = ".3e") -> str:
    if val is None:
        return "n/a"
    return format(val, spec)


def _format_row_table(
    rows: list[dict[str, Any]], *, include_tplus3: bool = False
) -> list[str]:
    t3_hdr = " `T_plus3` |" if include_tplus3 else ""
    t3_sep = " --: |" if include_tplus3 else ""
    lines = [
        f"| Metric | `Base` |{t3_hdr} `lim` | method | `default_err` (`%`) | "
        "`u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |",
        f"| :-- | --: |{t3_sep} --: | :-- | --: | --: | --: | --: | --: "
        "| :-- |",
    ]
    for r in rows:
        rel = (
            f"{r['default_err_rel_pct']:+.3f}%"
            if r["default_err_rel_pct"] is not None
            else "n/a"
        )
        t3_col = (
            f" {r['T_plus3']:.7g} |"
            if include_tplus3 and "T_plus3" in r
            else ""
        )
        lines.append(
            f"| `{r['metric']}` | {r['Base']:.7g} |{t3_col} {r['lim']:.7g} | "
            f"`{r['method']}` | {r['default_err']:+.3e} ({rel}) | "
            f"{r['u_extrap']:.3e} | {_fmt_opt(r['sc_span'])} | "
            f"**{r['decision3_limit']:.3e}** | {r['cap']:.3e} | "
            f"`{r['status']}` |"
        )
    return lines


def _format_tplus3_diffs_table(diffs: dict[str, Any]) -> list[str]:
    lines = [
        "| Observable | `d1=Base-T+` | `d2=T+-T+2` | `d3=T+2-T+3` | "
        "`r1=d1/d2` | `r2=d2/d3` | `p1` | `p2` | `mono` |",
        "| :-- | --: | --: | --: | --: | --: | --: | --: | :-- |",
    ]
    for k, x in diffs.items():
        r1 = _fmt_opt(x["r1_d1_over_d2"], ".3f")
        r2 = _fmt_opt(x["r2_d2_over_d3"], ".3f")
        p1 = _fmt_opt(x["p1_eff"], ".2f")
        p2 = _fmt_opt(x["p2_eff"], ".2f")
        lines.append(
            f"| `{k}` | {x['d1_Base_minus_Tplus']:+.3e} | "
            f"{x['d2_Tplus_minus_Tplus2']:+.3e} | "
            f"{x['d3_Tplus2_minus_Tplus3']:+.3e} | {r1} | {r2} | "
            f"{p1} | {p2} | {x['same_sign_all3']} |"
        )
    return lines


def _format_fixed_age_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Rung | `0.5 Gyr` (`Xc / Mc`) | `1.0 Gyr` (`Xc / Mc`) | "
        "`1.5 Gyr` (`Xc / Mc`) | `2.0 Gyr` (`Xc / Mc`) |",
        "| :-- | --: | --: | --: | --: |",
    ]
    for r in rows:
        cells = []
        for akey in ("0.5Gyr", "1.0Gyr", "1.5Gyr", "2.0Gyr"):
            v = r["ages"][akey]
            xc = v["center_h1"]
            mc = v["mass_conv_core"]
            if xc is None or mc is None:
                cells.append("ended")
            else:
                cells.append(f"{xc:.6f} / {mc:.6f}")
        lines.append(f"| `{r['label']}` | {' | '.join(cells)} |")
    return lines


RUNGS_BINARY: tuple[str, ...] = ("Base", "T_plus", "T_plus2", "T_plus3", "F")


def _compute_mb_turnon_rows(
    scores: dict[str, Any],
    history_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    """Measure exact magnetic-braking turn-on and decay durations."""
    rows: list[dict[str, Any]] = []
    for arm in RUNGS_BINARY:
        hp = (
            history_dir
            / f"ladder-overlay-binary-evolve_both_stars-{arm}"
            / "trace"
            / "binary_history.data"
        )
        lines = hp.read_text(encoding="utf-8").splitlines()
        names = lines[5].split()
        idx_m = names.index("model_number")
        idx_age = names.index("age")
        idx_mb = names.index("jdot_mb")
        arr = np.asarray(
            [
                [
                    float(x)
                    for x in ln.replace("D", "E").replace("d", "e").split()
                ]
                for ln in lines[6:]
                if ln.strip()
            ],
            dtype=np.float64,
        )
        nz = np.where(arr[:, idx_mb] != 0.0)[0]
        if len(nz) == 0:
            raise ValueError(f"{arm}: no nonzero jdot_mb rows in {hp}")
        first = int(nz[0])
        age_mb_on = float(arr[first, idx_age])
        age_prev = float(arr[first - 1, idx_age]) if first > 0 else 0.0
        obs = scores["arms"][arm]["metrics"]
        age_rlof = float(obs["age_at_rlof_onset"])
        age_end = float(obs["age_at_end"])
        rows.append(
            {
                "arm": arm,
                "model_mb_on": int(arr[first, idx_m]),
                "age_prev_myr": age_prev / 1.0e6,
                "age_mb_on_myr": age_mb_on / 1.0e6,
                "post_mb_decay_myr": (age_rlof - age_mb_on) / 1.0e6,
                "age_rlof_myr": age_rlof / 1.0e6,
                "age_end_myr": age_end / 1.0e6,
                "mt_duration_myr": (age_end - age_rlof) / 1.0e6,
                "mt_duration_yr": age_end - age_rlof,
            }
        )
    return rows


def _analyze_binary_evolve_both_stars(
    *,
    scores_path: pathlib.Path,
    history_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Load scored 5-rung binary/evolve_both_stars summary."""
    raw = json.loads(scores_path.read_text(encoding="utf-8"))
    arms_out: list[dict[str, Any]] = []
    for arm in RUNGS_BINARY:
        a = raw["arms"][arm]
        arms_out.append(
            {
                "arm": arm,
                "steps": int(a["steps"]),
                "retries": int(a["retries"]),
                "wall_s": float(a["wall_s"]),
                "peak_rss_gb": float(a["peak_rss_gb"]),
                "termination_code": str(a["termination_code"]),
                "rl1_crossings_count": int(a["rl1_crossings_count"]),
                "rl1_monotone_nondec": bool(a["rl1_monotone_nondec"]),
                "rl1_min_diff": float(a["rl1_min_diff"]),
                "donor_0p98_crossings_count": int(
                    a["donor_0p98_crossings_count"]
                ),
            }
        )

    obs_rows: list[dict[str, Any]] = []
    for metric, info in raw["analysis"].items():
        dm = float(info["d_mesh"])
        fl = float(info["floor"])
        obs_rows.append(
            {
                "metric": metric,
                "tier": int(info["tier"]),
                "floor": fl,
                "Base": float(info["Base"]),
                "T_plus": float(info["T_plus"]),
                "T_plus2": float(info["T_plus2"]),
                "T_plus3": float(info["T_plus3"]),
                "F": float(info["F"]),
                "d1_T": float(info["d1_T"]),
                "d2_T": float(info["d2_T"]),
                "d3_T": float(info["d3_T"]),
                "r1": float(info["r1"]) if info["r1"] is not None else None,
                "r2": float(info["r2"]) if info["r2"] is not None else None,
                "same_sign_all3": bool(info["same_sign_all3"]),
                "d_mesh": dm,
                "abs_d_mesh_over_floor": abs(dm) / fl,
                "u_tplus3_plus_dmesh": float(info["u_tplus3_plus_dmesh"]),
                "u_over_floor": float(info["u_over_floor"]),
                "abs_Base_minus_Tplus3": float(info["abs_Base_minus_Tplus3"]),
                "Base_minus_Tplus3_over_floor": float(
                    info["Base_minus_Tplus3_over_floor"]
                ),
                "abs_F_minus_Tplus3": float(info["abs_F_minus_Tplus3"]),
                "F_minus_Tplus3_over_floor": float(
                    info["F_minus_Tplus3_over_floor"]
                ),
                "status": "resolved" if info["resolved"] else "not resolved",
            }
        )

    ref_in = raw["ref_v4_check"]
    ref_v4 = {
        "ref_rows": int(ref_in["ref_rows"]),
        "base_rows": int(ref_in["base_rows"]),
        "matched_models": int(ref_in["matched_models"]),
        "shared_cols": int(ref_in["shared_cols"]),
        "max_abs_diff": float(ref_in["max_abs_diff"]),
        "last_model_match": bool(ref_in["last_model_match"]),
        "ref_sha256": str(ref_in["ref_sha256"]),
    }

    mb_rows = (
        _compute_mb_turnon_rows(raw, history_dir)
        if history_dir is not None
        else []
    )

    return {
        "case": "evolve_both_stars",
        "suite": "binary",
        "workflow_run": str(raw["workflow_run"]),
        "registration_hash": str(raw["registration_hash"]),
        "rungs": list(RUNGS_BINARY),
        "resolved_count": int(raw["resolved_count"]),
        "total_observables": int(raw["total_observables"]),
        "rule": "u = |d3_T| + |d_mesh| <= floor",
        "ref_v4_check": ref_v4,
        "arms": arms_out,
        "rows": obs_rows,
        "mb_turnon_root_cause": mb_rows,
        "notes": [
            "5-rung hosted ladder (Base, T_plus, T_plus2, T_plus3, F; run "
            f"{raw['workflow_run']}); all arms terminate on "
            "`accretor_overflow_terminate` with 0 retries.",
            "`Base` matches stored `mesa-histories-v4` `binary_history.data` "
            f"to `max_abs_diff = {ref_v4['max_abs_diff']:.1f}` across "
            f"`{ref_v4['matched_models']}/{ref_v4['ref_rows']}` matched "
            f"models x `{ref_v4['shared_cols']}` shared columns "
            f"(`last_model_match={ref_v4['last_model_match']}`).",
            "Only `star_1_mass_at_end` and `star_2_mass_at_end` satisfy "
            "`u = |d3_T| + |d_mesh| <= floor` (`0.95x` floor).",
            "Root cause of the `~2.2 Myr` clock shift and `T_plus3` sign "
            "reversal (`age_at_rlof_onset`, `age_at_end`, "
            "`period_days_at_age_40myr`): discrete ZAMS `qconv_core <= 0.01` "
            "magnetic-braking turn-on shifts from `10.593 -> 7.954 -> 7.076 "
            "-> 7.009 Myr` (`F = 7.140 Myr`), whereas post-MB orbital decay "
            "converges monotonically (`42.532 -> 43.445 -> 43.781 -> "
            "43.920 Myr`) and mass-transfer duration `end - rlof` is "
            "`2.3612 Myr` (`~220 yr` between `T_plus2` and `T_plus3`).",
            "`period_days_at_rlof_onset`, `period_days_at_end`, "
            "`J_orb_at_end`, and `donor_log_R_at_end` barely move in time "
            "(`|Base - T_plus3|/floor <= 1.26x`) and are mesh-dominated "
            "(`|d_mesh|/floor = 1.15-7.2x`).",
        ],
    }


def _format_binary_section(bdata: dict[str, Any]) -> list[str]:
    n_res = bdata["resolved_count"]
    n_tot = bdata["total_observables"]
    lines = [
        f"## `binary/{bdata['case']}` ({n_res}/{n_tot} resolved; "
        f"`{bdata['rule']}`)",
        "",
    ]
    for note in bdata["notes"]:
        lines.append(f"- {note}")
    lines.extend(
        [
            "",
            "### `evolve_both_stars` 5-Rung Summary",
            "",
            "| Arm | `steps` | `retries` | `wall_s` | `peak_rss_gb` | "
            "`rl1` x | `rl1` non-dec (`min_diff`) | `donor_0p98` x |",
            "| :-- | --: | --: | --: | --: | --: | :-- | --: |",
        ]
    )
    for a in bdata["arms"]:
        lines.append(
            f"| `{a['arm']}` | {a['steps']} | {a['retries']} | "
            f"{a['wall_s']:.2f} | {a['peak_rss_gb']:.2f} | "
            f"{a['rl1_crossings_count']} | "
            f"{a['rl1_monotone_nondec']} ({a['rl1_min_diff']:+.3e}) | "
            f"{a['donor_0p98_crossings_count']} |"
        )

    lines.extend(
        [
            "",
            "### `evolve_both_stars` 11 Pinned Observables",
            "",
            "| Observable | Tier | `floor` | `Base` | `T_plus` | `T_plus2` | "
            "`T_plus3` | `F` | `d1_T` | `d2_T` | `d3_T` | `r1` | `r2` | "
            "`d_mesh` | `u` (`u/fl`) | `|B-T3|/fl` | `|F-T3|/fl` | Status |",
            "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | "
            "--: | --: | --: | --: | --: | --: | --: | :-- |",
        ]
    )
    for r in bdata["rows"]:
        lines.append(
            f"| `{r['metric']}` | T{r['tier']} | {r['floor']:.1e} | "
            f"{r['Base']:.8g} | {r['T_plus']:.8g} | {r['T_plus2']:.8g} | "
            f"{r['T_plus3']:.8g} | {r['F']:.8g} | {r['d1_T']:+.3e} | "
            f"{r['d2_T']:+.3e} | {r['d3_T']:+.3e} | "
            f"{_fmt_opt(r['r1'], '.3f')} | {_fmt_opt(r['r2'], '.3f')} | "
            f"{r['d_mesh']:+.3e} | {r['u_tplus3_plus_dmesh']:.3e} "
            f"({r['u_over_floor']:.2f}x) | "
            f"{r['Base_minus_Tplus3_over_floor']:.2f}x | "
            f"{r['F_minus_Tplus3_over_floor']:.2f}x | `{r['status']}` |"
        )

    if bdata.get("mb_turnon_root_cause"):
        lines.extend(
            [
                "",
                "### `evolve_both_stars` Magnetic-Braking Turn-On Root Cause",
                "",
                "| Arm | `m_mb_on` | `age_prev` (Myr) | `age_mb_on` (Myr) | "
                "`post_mb_decay` (Myr) | `age_rlof` (Myr) | "
                "`age_end` (Myr) | `end - rlof` (Myr) |",
                "| :-- | --: | --: | --: | --: | --: | --: | --: |",
            ]
        )
        for m in bdata["mb_turnon_root_cause"]:
            lines.append(
                f"| `{m['arm']}` | {m['model_mb_on']} | "
                f"{m['age_prev_myr']:.4f} | {m['age_mb_on_myr']:.3f} | "
                f"{m['post_mb_decay_myr']:.3f} | {m['age_rlof_myr']:.4f} | "
                f"{m['age_end_myr']:.4f} | {m['mt_duration_myr']:.4f} |"
            )
    lines.append("")
    return lines


def _format_per_rung_dt_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Rung | `age_at_end` (yr) | `steps` | `retries` | `nz_end` | "
        "`wall_s` | `rss_gb` | `dt_limit` (`max_inc / dX_X / lg_XH`) | "
        "`% at max` |",
        "| :-- | --: | --: | --: | --: | --: | --: | :-- | --: |",
    ]
    for r in rows:
        dt = r["dt_limit"]
        mi = int(dt["max_increase"])
        dx = int(dt["dX_X"])
        lh = int(dt["lg_XH_cntr"])
        steps = int(r["steps"])
        pct = 100.0 * mi / steps if steps > 0 else 0.0
        lines.append(
            f"| `{r['label']}` | {r['age_at_end']:.10e} | {steps} | "
            f"{int(r['retries'])} | {int(r['num_zones_end'])} | "
            f"{float(r['wall_s']):.2f} | {float(r['peak_rss_gb']):.2f} | "
            f"`{mi} / {dx} / {lh}` | {pct:.1f}% |"
        )
    return lines


def _format_cost_table(
    cost_front: list[dict[str, Any]], sample_metrics: list[str]
) -> list[str]:
    hdr_m = " | ".join(f"`|{m}-lim|`" for m in sample_metrics)
    sep_m = " | ".join("--:" for _ in sample_metrics)
    lines = [
        "| Arm | `steps` | `retries` | `num_zones_end` | `wall_s` | "
        f"`peak_rss_gb` | {hdr_m} |",
        f"| :-- | --: | --: | --: | --: | --: | {sep_m} |",
    ]
    for row in cost_front:
        ae = row["abs_err_vs_lim"]
        vals_m = " | ".join(f"{ae[m]:.3e}" for m in sample_metrics)
        lines.append(
            f"| `{row['arm']}` | {row['steps']} | {row['retries']} | "
            f"{row['num_zones_end']} | {row['wall_s']:.2f} | "
            f"{row['peak_rss_gb']:.2f} | {vals_m} |"
        )
    return lines


def render_markdown(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# G2 (#2217) Decision 3 Resolution Bands & Cost-Error Tables",
        "",
        '> **Policy:** No `"not resolved"` row may be used as a tier-1 '
        "judge until another observable is selected.",
        "",
        '> **Scope:** `"resolved"` compares MESA with itself and says '
        "nothing about the spyres engine.",
        "",
        "Rules: `decision3_limit = max(2 * |Base - lim|, sc_span)` "
        "(or `2 * |Base - lim|` when `sc_span` is `n/a`), "
        "`cap = max(5 * |Base - lim|, decision3_limit)`, "
        '`status = "not resolved"` if '
        "`u_extrap > 0.5 * |Base - lim|` or "
        '`sc_span > 0.5 * |Base - lim|`, else `"resolved"`.',
        "",
    ]

    sample_cols: dict[str, list[str]] = {
        "16M_predictive_mix": [
            "mass_conv_core_at_xc_0p05",
            "mean_mass_conv_core_6e6_9e6",
            "age_at_end",
        ],
        "1.5M_with_diffusion": [
            "age_at_end",
            "log_surface_c12_at_xc_0p3",
            "mean_log_L_1p2e9_1p95e9",
        ],
        "1.3M_ms_high_Z": [
            "age_at_log_L_0p58_gb",
            "age_at_xc_0p3",
            "mean_log_L_2p5e9_4p2e9",
        ],
        "timing": [
            "age_at_xc_0p5",
            "mass_conv_core_at_xc_0p5",
            "mean_log_L_5e8_8e8",
        ],
    }

    for case in (
        "16M_predictive_mix",
        "1.5M_with_diffusion",
        "1.3M_ms_high_Z",
        "timing",
    ):
        cdata = summary["cases"][case]
        n_res = sum(1 for r in cdata["rows"] if r["status"] == "resolved")
        n_tot = len(cdata["rows"])
        lines.extend(
            [
                f"## `star/{case}` ({n_res}/{n_tot} resolved)",
                "",
            ]
        )
        for note in cdata["notes"]:
            lines.append(f"- {note}")
        if cdata["notes"]:
            lines.append("")
        include_t3 = bool(cdata["rows"] and "T_plus3" in cdata["rows"][0])
        lines.extend(
            _format_row_table(cdata["rows"], include_tplus3=include_t3)
        )
        lines.append("")

        if cdata.get("retired_rows"):
            lines.extend(
                [
                    "### Retired End-Point Diagnostics (Not Usable)",
                    "",
                ]
            )
            lines.extend(
                _format_row_table(
                    cdata["retired_rows"], include_tplus3=include_t3
                )
            )
            lines.append("")

        if cdata.get("time_ladder_diffs"):
            lines.extend(
                [
                    "### `1.5M` Three Successive Time-Ladder Differences",
                    "",
                    "- Successive differences do NOT fall by a constant factor "
                    "across early-MS vs late-MS (`r1 = 1.12-1.50` -> "
                    "`r2 = 4.81-5.70` on late-MS clocks and `mean_center_h1`, "
                    "`r1 = 1.74-1.80` -> `r2 = 1.10-1.27` on early-MS, sign "
                    "reversal at `Xc = 0.1` for surface `c12`/`o16`), so "
                    "neither `p = 1` nor `p = 2` Richardson extrapolation is "
                    "applied.",
                    "",
                ]
            )
            lines.extend(_format_tplus3_diffs_table(cdata["time_ladder_diffs"]))
            lines.append("")

        if cdata.get("fixed_age_table"):
            lines.extend(
                [
                    "### `1.5M` Fixed-Age `center_h1` & `mass_conv_core` "
                    "(all 10 rungs reach > 2.0 Gyr)",
                    "",
                    "- Convective-core mass `Mc` exhibits discrete cell-"
                    "boundary plateaus across `T_plus`/`T_plus2`/`T_plus3` "
                    "(`0.122355` at `0.5 Gyr`, `0.130173` at `Xc = 0.3`, "
                    "`0.101571` at `2.0 Gyr`), driving non-monotone late-MS "
                    "differences.",
                    "",
                ]
            )
            lines.extend(_format_fixed_age_table(cdata["fixed_age_table"]))
            lines.append("")

        if cdata.get("per_rung_dt_limits"):
            lines.extend(
                [
                    "### `1.5M` Per-Rung End Age & `dt_limit` Counts",
                    "",
                ]
            )
            lines.extend(_format_per_rung_dt_table(cdata["per_rung_dt_limits"]))
            lines.append("")

        if cdata.get("step_limiter_context"):
            slc = cdata["step_limiter_context"]
            lines.extend(
                [
                    "### `1.5M` Step-Limiter & Overlay-Scaling Context",
                    "",
                    f"- Scaled controls (time rungs): {slc['scaled_controls']}",
                    f"- Unscaled limiters: {slc['unscaled_limiters']}",
                    "",
                    "| Arm | `max increase dt limit` | `dX/X dt limit` | "
                    "`lg_XH_cntr dt limit` | `dt_max (yr)` | `% at max` |",
                    "| :-- | --: | --: | --: | --: | --: |",
                ]
            )
            for row in slc["dt_limit_counts"]:
                lines.append(
                    f"| `{row['arm']}` | {row['max_increase']} | "
                    f"{row['dx_over_x']} | {row['lg_xh_cntr']} | "
                    f"{row['dt_max_yr']:.2e} | {row['pct_at_max']:.1f}% |"
                )
            lines.extend(["", f"- Next step: {slc['next_step_note']}", ""])

        lines.extend([f"### `{case}` Cost-Error Front", ""])
        lines.extend(
            _format_cost_table(cdata["cost_error_front"], sample_cols[case])
        )
        lines.append("")

    for bdata in summary.get("binary_cases", {}).values():
        lines.extend(_format_binary_section(bdata))

    lines.extend(
        [
            "## Conservation Gates (`log_rel_run_E_err_at_end`, separate)",
            "",
        ]
    )
    for case in ("16M_predictive_mix", "1.5M_with_diffusion"):
        cg = summary["cases"][case]["conservation_gate"]
        by_r = cg["by_rung"]
        extra_txt = ""
        if "F2" in by_r:
            extra_txt += f", `F2={by_r['F2']:.4f}`"
        if "T_plus3" in by_r:
            extra_txt += f", `T_plus3={by_r['T_plus3']:.4f}`"
        lines.append(
            f"- `{case}`: `Base={by_r['Base']:.4f}`, `F={by_r['F']:.4f}`"
            f"{extra_txt}, `T_plus2={by_r['T_plus2']:.4f}`, "
            f"`sc_span={cg['scatter']['full_span']:.3e}`"
        )

    lines.extend(
        [
            "",
            "## Provenance (Relative Artifacts & GitHub Run IDs)",
            "",
            "| Dataset | Run ID(s) | Artifact | SHA-256 |",
            "| :-- | :-- | :-- | :-- |",
        ]
    )
    for item in summary["provenance"]:
        lines.append(
            f"| `{item['dataset']}` | `{item['run_ids']}` | "
            f"`{item['artifact']}` | `{item['sha256']}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _discover_science_metrics(res_path: pathlib.Path) -> tuple[str, ...]:
    j_res = json.loads(res_path.read_text(encoding="utf-8"))
    keys = sorted(j_res["arms"][0]["metrics"].keys())
    return tuple(
        k for k in keys if k not in COST_KEYS and k != CONSERVATION_KEY
    )


def _run_self_test(json_path: pathlib.Path | None = None) -> int:
    # 1. Synthetic scatter-dominated row: cap must equal decision3_limit.
    sc_row = _decision3(default_err=0.1, u_extrap=0.01, sc_span=1.0)
    assert sc_row["decision3_limit"] == 1.0, sc_row
    assert sc_row["cap"] == 1.0, sc_row
    assert sc_row["cap"] >= 5.0 * 0.1, sc_row
    assert sc_row["status"] == "not resolved", sc_row

    # 2. Synthetic resolved error-dominated row: cap == 5*|default_err|.
    ok_row = _decision3(default_err=1.0, u_extrap=0.1, sc_span=0.2)
    assert ok_row["decision3_limit"] == 2.0, ok_row
    assert ok_row["cap"] == 5.0, ok_row
    assert ok_row["cap"] >= ok_row["decision3_limit"], ok_row
    assert ok_row["status"] == "resolved", ok_row

    # 3. Synthetic T_plus3+d_mesh contracting and fallback_F branches.
    t3_ok = _eval_tplus3_rule(
        base=10.0, tp=11.0, tp2=11.5, tp3=11.75, f1=11.1, sc_std=0.1
    )
    assert t3_ok["method"] == "T_plus3+d_mesh", t3_ok
    assert math.isclose(t3_ok["d_mesh"], 0.1)
    assert math.isclose(t3_ok["lim"], 11.85)
    assert math.isclose(t3_ok["u_extrap"], 0.35)
    t3_fb = _eval_tplus3_rule(
        base=10.0, tp=11.0, tp2=11.2, tp3=11.1, f1=11.1, sc_std=0.1
    )
    assert t3_fb["method"] == "fallback_F", t3_fb
    assert math.isclose(t3_fb["lim"], 11.1)
    assert math.isclose(t3_fb["u_extrap"], 0.2)

    # 4. Optional full-JSON assertion across all 4 stars + retired rows.
    n_checked = 0
    if json_path is not None:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        for case, cdata in data["cases"].items():
            for group in ("rows", "retired_rows"):
                for row in cdata.get(group, ()):
                    cap = float(row["cap"])
                    d3 = float(row["decision3_limit"])
                    assert cap >= d3, (
                        f"{case}/{group}/{row['metric']}: "
                        f"cap={cap} < decision3_limit={d3}"
                    )
                    n_checked += 1
        assert n_checked > 0, "no rows checked in JSON"

    print(
        "self-test: ok (synthetic scatter-dominated + resolved rows; "
        f"json_rows_checked={n_checked})"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--json", type=pathlib.Path, default=None)
    parser.add_argument("--repo-root", type=pathlib.Path)
    parser.add_argument("--s16-res", type=pathlib.Path)
    parser.add_argument("--s16-scatter", type=pathlib.Path)
    parser.add_argument("--s15-res", type=pathlib.Path)
    parser.add_argument("--s15-scatter", type=pathlib.Path)
    parser.add_argument("--tplus3-diag", type=pathlib.Path, default=None)
    parser.add_argument("--s13-res", type=pathlib.Path)
    parser.add_argument("--stiming-res", type=pathlib.Path)
    parser.add_argument("--binary-scores", type=pathlib.Path, default=None)
    parser.add_argument("--binary-history-dir", type=pathlib.Path, default=None)
    parser.add_argument("--out-json", type=pathlib.Path)
    parser.add_argument("--out-md", type=pathlib.Path)
    args = parser.parse_args()

    if args.self_test:
        return _run_self_test(args.json)

    required = (
        args.repo_root,
        args.s16_res,
        args.s16_scatter,
        args.s15_res,
        args.s15_scatter,
        args.s13_res,
        args.stiming_res,
        args.out_json,
        args.out_md,
    )
    if not all(x is not None for x in required):
        parser.error("all input/output flags are required unless --self-test")

    c16 = _analyze_joint_16m(
        repo_root=args.repo_root,
        res_path=args.s16_res,
        sc_path=args.s16_scatter,
    )
    t3_diag = (
        json.loads(args.tplus3_diag.read_text(encoding="utf-8"))
        if args.tplus3_diag is not None
        else None
    )
    c15_has_t3 = "T_plus3" in {
        a["label"] for a in json.loads(args.s15_res.read_text())["arms"]
    }
    c15_notes = [
        (
            "10-rung ladder (Base..T_plus3 + F) with 9-mesh scatter; "
            "non-extrapolated bracketing (`T_plus3+d_mesh` / `fallback_F`) "
            "replaces `time_p1+d_mesh` because successive time-ladder "
            "differences do NOT fall by a constant factor."
            if c15_has_t3
            else "9-rung ladder (Base..T_plus2 + F) with 9-mesh scatter."
        ),
        "1.5M F2 was not run due to hosted time limit: F took "
        "7930.56 s (132.2 min).",
        "Fixed-Xc surface abundances replace retired late-MS end-point "
        "surface diagnostics (c12 sc_span=1.03 dex, o16 sc_span=0.75 dex).",
    ]
    c15 = _analyze_time_plus_mesh(
        case="1.5M_with_diffusion",
        repo_root=args.repo_root,
        res_path=args.s15_res,
        sc_path=args.s15_scatter,
        metrics=METRICS_15M_MAIN,
        retired_metrics=METRICS_15M_RETIRED,
        notes=c15_notes,
    )
    if t3_diag is not None:
        c15["time_ladder_diffs"] = t3_diag["time_ladder_diffs"]
        c15["fixed_age_table"] = t3_diag["fixed_age_table"]
        c15["fixed_age_time_drift"] = t3_diag["fixed_age_time_drift"]
        c15["per_rung_dt_limits"] = t3_diag["per_rung"]
    c15["step_limiter_context"] = {
        "scaled_controls": (
            "time_delta_coeff = c, varcontrol_target = 1e-3 * c, "
            "max_timestep_factor = 1 + 0.2 * c, "
            "max_years_for_timestep = 5e6 * c"
        ),
        "unscaled_limiters": "dX/X, lg_XH_cntr limiters",
        "dt_limit_counts": [
            {
                "arm": "T_minus",
                "max_increase": 207,
                "dx_over_x": 7,
                "lg_xh_cntr": 3,
                "dt_max_yr": 1.0e7,
                "pct_at_max": 94.5,
            },
            {
                "arm": "Base",
                "max_increase": 415,
                "dx_over_x": 9,
                "lg_xh_cntr": 6,
                "dt_max_yr": 5.0e6,
                "pct_at_max": 95.8,
            },
            {
                "arm": "T_plus",
                "max_increase": 832,
                "dx_over_x": 16,
                "lg_xh_cntr": 15,
                "dt_max_yr": 2.5e6,
                "pct_at_max": 95.6,
            },
            {
                "arm": "T_plus2",
                "max_increase": 1675,
                "dx_over_x": 31,
                "lg_xh_cntr": 33,
                "dt_max_yr": 1.25e6,
                "pct_at_max": 95.0,
            },
            {
                "arm": "T_plus3",
                "max_increase": 3382,
                "dx_over_x": 52,
                "lg_xh_cntr": 69,
                "dt_max_yr": 6.25e5,
                "pct_at_max": 96.5,
            },
            {
                "arm": "F",
                "max_increase": 838,
                "dx_over_x": 16,
                "lg_xh_cntr": 16,
                "dt_max_yr": 2.5e6,
                "pct_at_max": 93.7,
            },
        ],
        "next_step_note": (
            "T_plus3 (c=0.125, hosted run 51879858570, 3503 steps, 0 retries, "
            "1534.40 s) completed; successive differences do NOT fall by a "
            "constant factor, so neither p=1 nor p=2 Richardson extrapolation "
            "is applied."
        ),
    }
    c13 = _analyze_time_plus_mesh(
        case="1.3M_ms_high_Z",
        repo_root=args.repo_root,
        res_path=args.s13_res,
        sc_path=None,
        metrics=_discover_science_metrics(args.s13_res),
        notes=[
            "9-rung ladder; sc_span = n/a at c=1.",
            "Note: benchmarks/v030/ladder_1.3M_ms_high_Z_c0p25.toml exists "
            "separately for c=0.25.",
        ],
    )
    ctim = _analyze_time_plus_mesh(
        case="timing",
        repo_root=args.repo_root,
        res_path=args.stiming_res,
        sc_path=None,
        metrics=_discover_science_metrics(args.stiming_res),
        notes=["9-rung ladder; sc_span = n/a."],
    )

    provenance = [
        {
            "dataset": "16M_predictive_mix_10rung",
            "run_ids": "51843479096+51859898856+51872768619",
            "artifact": "16M_predictive_mix/scores_10rung.json",
            "sha256": _sha256(args.s16_res),
        },
        {
            "dataset": "16M_predictive_mix_9mesh_scatter",
            "run_ids": "51867107051",
            "artifact": "16M_predictive_mix/scores_9mesh_scatter.json",
            "sha256": _sha256(args.s16_scatter),
        },
        {
            "dataset": (
                "1.5M_with_diffusion_10rung"
                if c15_has_t3
                else "1.5M_with_diffusion_9rung_fixed_xc"
            ),
            "run_ids": (
                "51843482421+51859907416+51879858570"
                if c15_has_t3
                else "51843482421+51859907416"
            ),
            "artifact": (
                "1.5M_with_diffusion/scores_10rung.json"
                if c15_has_t3
                else "1.5M_with_diffusion/scores_9rung_fixed_xc.json"
            ),
            "sha256": _sha256(args.s15_res),
        },
        *(
            [
                {
                    "dataset": "1.5M_with_diffusion_tplus3_diagnostics",
                    "run_ids": "51879858570",
                    "artifact": "1.5M_with_diffusion/tplus3_diagnostics.json",
                    "sha256": _sha256(args.tplus3_diag),
                }
            ]
            if args.tplus3_diag is not None
            else []
        ),
        {
            "dataset": "1.5M_with_diffusion_9mesh_scatter_fixed_xc",
            "run_ids": "51872776712",
            "artifact": (
                "1.5M_with_diffusion/scores_9mesh_scatter_fixed_xc.json"
            ),
            "sha256": _sha256(args.s15_scatter),
        },
        {
            "dataset": "1.3M_ms_high_Z_9rung",
            "run_ids": "51870540330",
            "artifact": "1.3M_ms_high_Z/scores_9rung.json",
            "sha256": _sha256(args.s13_res),
        },
        {
            "dataset": "timing_9rung",
            "run_ids": "51869354870",
            "artifact": "timing/scores_9rung.json",
            "sha256": _sha256(args.stiming_res),
        },
        *(
            [
                {
                    "dataset": "binary_evolve_both_stars_5rung",
                    "run_ids": str(
                        json.loads(args.binary_scores.read_text("utf-8"))[
                            "workflow_run"
                        ]
                    ),
                    "artifact": "binary/evolve_both_stars/scores_5rung.json",
                    "sha256": _sha256(args.binary_scores),
                }
            ]
            if args.binary_scores is not None
            else []
        ),
    ]

    summary: dict[str, Any] = {
        "schema": "spyres-g2-decision3-bands/1",
        "policy_note": (
            "No 'not resolved' row may be used as a tier-1 judge until "
            "another observable is selected."
        ),
        "interpretation_note": (
            "'resolved' compares MESA with itself and says nothing about "
            "the spyres engine."
        ),
        "cases": {
            "16M_predictive_mix": c16,
            "1.5M_with_diffusion": c15,
            "1.3M_ms_high_Z": c13,
            "timing": ctim,
        },
        "provenance": provenance,
    }
    if args.binary_scores is not None:
        summary["binary_cases"] = {
            "evolve_both_stars": _analyze_binary_evolve_both_stars(
                scores_path=args.binary_scores,
                history_dir=args.binary_history_dir,
            )
        }
    _assert_finite_tree(summary)

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    args.out_md.write_text(render_markdown(summary), encoding="utf-8")

    print(f"wrote {args.out_json.name} ({_sha256(args.out_json)})")
    print(f"wrote {args.out_md.name} ({_sha256(args.out_md)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
