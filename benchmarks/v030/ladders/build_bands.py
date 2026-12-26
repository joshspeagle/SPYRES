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
        d1_t = base - tp
        d2_t = tp - tp2
        r_t = (d1_t / d2_t) if d2_t != 0.0 else None
        p_obs_t = (
            math.log(r_t) / math.log(2.0)
            if (r_t is not None and r_t > 0.0)
            else None
        )
        d_mesh = f1 - tp
        d_mesh_base = mp - base
        lim_t = 2.0 * tp2 - tp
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
                for lbl in RUNGS_9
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
        "rungs": list(RUNGS_9),
        "notes": notes or [],
        "window": j_res["window"],
        "interpolation_rules": j_res["interpolation_rules"],
        "profiles": j_sc["profiles"] if j_sc is not None else None,
        "rows": rows,
        "retired_rows": retired_rows,
        "conservation_gate": cons_gate,
        "cost_error_front": _cost_error_front(by_arm, RUNGS_9, lim_by_metric),
    }


def _fmt_opt(val: float | None, spec: str = ".3e") -> str:
    if val is None:
        return "n/a"
    return format(val, spec)


def _format_row_table(rows: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| Metric | `Base` | `lim` | method | `default_err` (`%`) | "
        "`u_extrap` | `sc_span` | `decision3_limit` | `cap` | status |",
        "| :-- | --: | --: | :-- | --: | --: | --: | --: | --: | :-- |",
    ]
    for r in rows:
        rel = (
            f"{r['default_err_rel_pct']:+.3f}%"
            if r["default_err_rel_pct"] is not None
            else "n/a"
        )
        lines.append(
            f"| `{r['metric']}` | {r['Base']:.7g} | {r['lim']:.7g} | "
            f"`{r['method']}` | {r['default_err']:+.3e} ({rel}) | "
            f"{r['u_extrap']:.3e} | {_fmt_opt(r['sc_span'])} | "
            f"**{r['decision3_limit']:.3e}** | {r['cap']:.3e} | "
            f"`{r['status']}` |"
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
        lines.extend(_format_row_table(cdata["rows"]))
        lines.append("")

        if cdata.get("retired_rows"):
            lines.extend(
                [
                    "### Retired End-Point Diagnostics (Not Usable)",
                    "",
                ]
            )
            lines.extend(_format_row_table(cdata["retired_rows"]))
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

    lines.extend(
        [
            "## Conservation Gates (`log_rel_run_E_err_at_end`, separate)",
            "",
        ]
    )
    for case in ("16M_predictive_mix", "1.5M_with_diffusion"):
        cg = summary["cases"][case]["conservation_gate"]
        by_r = cg["by_rung"]
        f2_txt = f", `F2={by_r['F2']:.4f}`" if "F2" in by_r else ""
        lines.append(
            f"- `{case}`: `Base={by_r['Base']:.4f}`, `F={by_r['F']:.4f}`"
            f"{f2_txt}, `T_plus2={by_r['T_plus2']:.4f}`, "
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

    # 3. Optional full-JSON assertion across all 4 stars + retired rows.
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
    parser.add_argument("--s13-res", type=pathlib.Path)
    parser.add_argument("--stiming-res", type=pathlib.Path)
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
    c15 = _analyze_time_plus_mesh(
        case="1.5M_with_diffusion",
        repo_root=args.repo_root,
        res_path=args.s15_res,
        sc_path=args.s15_scatter,
        metrics=METRICS_15M_MAIN,
        retired_metrics=METRICS_15M_RETIRED,
        notes=[
            "9-rung ladder (Base..T_plus2 + F) with 9-mesh scatter.",
            "1.5M F2 was not run due to hosted time limit: F took "
            "7930.56 s (132.2 min).",
            "Fixed-Xc surface abundances replace retired late-MS end-point "
            "surface diagnostics (c12 sc_span=1.03 dex, o16 sc_span=0.75 dex).",
        ],
    )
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
                "arm": "F",
                "max_increase": 838,
                "dx_over_x": 16,
                "lg_xh_cntr": 16,
                "dt_max_yr": 2.5e6,
                "pct_at_max": 93.7,
            },
        ],
        "next_step_note": (
            "T_plus3 (c=0.125, hosted, timeout_sec=5400) is being dispatched "
            "next to inspect 3 successive differences (age_at_end, "
            "age_at_xc_{0p5,0p3,0p1}, mean_center_h1)."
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
            "dataset": "1.5M_with_diffusion_9rung_fixed_xc",
            "run_ids": "51843482421+51859907416",
            "artifact": "1.5M_with_diffusion/scores_9rung_fixed_xc.json",
            "sha256": _sha256(args.s15_res),
        },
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
