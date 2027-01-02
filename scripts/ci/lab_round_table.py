#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Closing-table builder for the hosted ``lab-round.yml`` workflow (Job 3).

Aggregates per-group ``results.jsonl`` and staged history files produced by
``lab_round_runner.py run``, compares against ``mesa_histories`` reference runs
at matched stop thresholds (linear relative percentages), reports ``counted``
vs ``not counted`` cases and ``scored`` status separately from per cent, and
emits:
    - ``results.jsonl`` (merged, sorted by ``run_id``)
    - ``closing_table.txt``
    - ``closing_table.tsv``
    - ``summary.md`` (suitable for ``$GITHUB_STEP_SUMMARY``)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
from typing import Any

csv.field_size_limit(10**9)

L_SUN_ERG_S = 3.828e33
SIGMA_SB = 5.670374419e-5
FOUR_PI = 12.566370614359172
CENTER_ISOS = ("h1", "he4", "c12", "o16", "ne20", "si28", "fe56")


def parse_mesa_mod(path: pathlib.Path | None) -> dict[str, float]:
    """Extract M/Msun, log_L, log_Teff, and center abundances from MESA .mod."""
    if path is None or not path.is_file():
        return {}
    lines = path.read_text(errors="replace").splitlines()
    hdr: dict[str, str] = {}
    col_names: list[str] = []
    first_row: list[str] = []
    last_row: list[str] = []
    in_table = False
    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("!"):
            continue
        if s.startswith("previous model"):
            break
        if not in_table:
            if s.startswith("lnd") and "lnT" in s and "dq" in s:
                col_names = s.split()
                in_table = True
                continue
            parts = s.split()
            if len(parts) >= 2 and parts[0] in (
                "M/Msun",
                "model_number",
                "star_age",
                "n_shells",
                "Teff",
            ):
                hdr[parts[0]] = parts[1]
        else:
            toks = s.split()
            if toks and toks[0].isdigit() and len(toks) == len(col_names) + 1:
                if not first_row:
                    first_row = toks[1:]
                last_row = toks[1:]

    def pf(raw: str | None) -> float | None:
        if not raw:
            return None
        try:
            return float(raw.replace("D", "e").replace("d", "e"))
        except ValueError:
            return None

    out: dict[str, float] = {}
    mass = pf(hdr.get("M/Msun"))
    if mass is not None:
        out["star_mass"] = mass
    age = pf(hdr.get("star_age"))
    if age is not None:
        out["star_age"] = age
    if col_names and first_row:
        surf = dict(zip(col_names, first_row, strict=True))
        lum = pf(surf.get("L"))
        if lum is not None and lum > 0.0:
            out["log_L"] = math.log10(lum / L_SUN_ERG_S)
        teff = pf(hdr.get("Teff"))
        if teff is not None and teff > 0.0:
            out["log_Teff"] = math.log10(teff)
        else:
            lnr = pf(surf.get("lnR"))
            if lum is not None and lum > 0.0 and lnr is not None:
                r = math.exp(lnr)
                t_eff = (lum / (FOUR_PI * r * r * SIGMA_SB)) ** 0.25
                if t_eff > 0.0:
                    out["log_Teff"] = math.log10(t_eff)
    if col_names and last_row:
        ctr = dict(zip(col_names, last_row, strict=True))
        for iso in CENTER_ISOS:
            v = pf(ctr.get(iso))
            if v is not None:
                out[f"center_{iso}"] = v
    return out


def compare_end_vs_mesa_mod(
    ours: dict[str, float], mesa_mod: dict[str, float]
) -> dict[str, Any]:
    """Compare end model (mass, log_L, log_Teff, center abundances) vs MESA .mod."""  # noqa: E501
    res: dict[str, Any] = {}
    for k in ("star_mass", "log_L", "log_Teff"):
        ov, mv = ours.get(k), mesa_mod.get(k)
        res[f"our_{k}"] = ov
        res[f"mesa_{k}"] = mv
        res[f"diff_{k}"] = (
            (ov - mv) if (ov is not None and mv is not None) else None
        )
    ab_diffs: list[str] = []
    max_ab_diff: float | None = None
    for iso in CENTER_ISOS:
        k = f"center_{iso}"
        ov, mv = ours.get(k), mesa_mod.get(k)
        if ov is not None and mv is not None:
            d = ov - mv
            if max_ab_diff is None or abs(d) > max_ab_diff:
                max_ab_diff = abs(d)
            if abs(mv) >= 1e-4 or abs(ov) >= 1e-4:
                ab_diffs.append(f"{iso}:{ov:.4f}/{mv:.4f}({d:+.4f})")
    res["max_center_x_abs_diff"] = max_ab_diff
    res["center_x_summary"] = "; ".join(ab_diffs) if ab_diffs else "-"
    return res

# Stage-specific history paths inside `<histories_dir>/runs`.
MESA_STAGE_OVERRIDE: dict[str, str | None] = {
    "make_o_ne_wd_p1": (
        "star/make_o_ne_wd/stage_logs/"
        "part_01_inlist_o_ne_wd_header/history.data"
    ),
    "make_o_ne_wd_p2": (
        "star/make_o_ne_wd/stage_logs/"
        "part_02_inlist_settle_envelope_header/history.data"
    ),
    "make_co_wd_p1": (
        "star/make_co_wd/stage_logs/part_01_inlist_zams_header/history.data"
    ),
    "make_co_wd_p2": (
        "star/make_co_wd/stage_logs/"
        "part_02_inlist_to_end_he_core_burn_header/history.data"
    ),
    "make_co_wd_p3": (
        "star/make_co_wd/stage_logs/part_03_inlist_co_core_header/history.data"
    ),
    "make_co_wd_p4": (
        "star/make_co_wd/stage_logs/"
        "part_04_inlist_remove_env_header/history.data"
    ),
    "make_co_wd_p5": (
        "star/make_co_wd/stage_logs/part_05_inlist_settle_header/history.data"
    ),
    "ccsn_IIp_p1": "star/ccsn_IIp/LOGS_part_infall/history.data",
    "ccsn_IIp_p2": "star/ccsn_IIp/LOGS_part_end_infall/history.data",
    "ccsn_IIp_p3": "star/ccsn_IIp/LOGS_part_edep/history.data",
    "ccsn_IIp_p4": "star/ccsn_IIp/LOGS_part1/history.data",
    "ccsn_IIp_p5": None,
    "ccsn_IIp_p6": None,
    "ccsn_IIp_p7": "star/ccsn_IIp/LOGS_part4/history.data",
    "ccsn_IIp_p8": "star/ccsn_IIp/LOGS_part5/history.data",
    "1M_pre_ms_to_wd_p1_start": "star/1M_pre_ms_to_wd/LOGS_start/history.data",
    "1M_pre_ms_to_wd": (
        "star/1M_pre_ms_to_wd/LOGS_to_end_core_h_burn/history.data"
    ),
    "1M_pre_ms_to_wd_p3_he_burn": (
        "star/1M_pre_ms_to_wd/LOGS_to_end_core_he_burn/history.data"
    ),
    "1M_pre_ms_to_wd_p4_agb": (
        "star/1M_pre_ms_to_wd/LOGS_to_end_agb/history.data"
    ),
    "1M_pre_ms_to_wd_p5_wd": "star/1M_pre_ms_to_wd/LOGS_to_wd/history.data",
    "R_CrB_star": "star/R_CrB_star/LOGS_R_CrB_star/history.data",
    "c13_pocket": "star/c13_pocket/LOGS_c13_pocket/history.data",
    "custom_rates": "star/custom_rates/LOGS_NCO_flash/history.data",
    "ns_h_p1": None,
    "ns_h_p2": "star/ns_h/LOGS/history.data",
    "pisn_p5": None,
    "pisn_p7": "star/pisn/LOGS/history.data",
    "ppisn_p2": "star/ppisn/LOGS/history.data",
    "tzo_p1_initial_make": None,
    "tzo_p2_initial_post_relax": None,
    "tzo_p3_evolve_tzo": "star/tzo/LOGS/history.data",
    "rsp_save_and_load_file_p1": None,
    "rsp_save_and_load_file_p2": (
        "star/rsp_save_and_load_file/LOGS/history.data"
    ),
    "gyre_in_mesa_envelope_p2_remove_center": None,
    "gyre_in_mesa_envelope_p3_pulse": None,
    "irradiated_planet_p1_create": None,
    "magnetic_braking_p1_zams": None,
    "make_he_wd_p1_remove_envelope": None,
    "make_planets_p1_create": None,
    "make_planets_p2_core": None,
    "wd_nova_burst_p1_setup": None,
    "15M_dynamo_p1_zams": None,
    "15M_dynamo_p2_to_he_burn": None,
}

# (label, x_col, x_target, y_col) for threshold-interpolated comparisons.
THRESHOLD_METRICS: dict[str, tuple[str, str, float, str]] = {
    "wd_cool_0.6M": ("age@lgTc=6.0", "log_center_T", 6.0, "star_age"),
    "make_o_ne_wd_p2": ("age@lgL=0.0", "log_L", 0.0, "star_age"),
    "make_co_wd_p5": ("age@lgL=0.0", "log_L", 0.0, "star_age"),
    "starspots": ("lgL@heC=0.20", "he_core_mass", 0.20, "log_L"),
    "1M_pre_ms_to_wd": ("age@h1=1e-4", "center_h1", 1.0e-4, "star_age"),
    "1M_thermohaline": ("age@h1=0.3", "center_h1", 0.3, "star_age"),
    "high_mass": ("lgT@h1=0.05", "center_h1", 0.05, "log_Teff"),
    "16M_conv_premix": ("heC@h1=1e-3", "center_h1", 1.0e-3, "he_core_mass"),
    "ns_he": ("lgL@0.01yr", "star_age", 0.01, "log_L"),
    "wd_he_shell_ignition": ("lgL@lgR=8.4", "log_center_Rho", 8.4, "log_L"),
}


def load_table(
    path: pathlib.Path | None, delim: str | None = None
) -> list[dict[str, float]]:
    """Parse a MESA ``history.data`` or TSV table into float dicts."""
    if path is None or not path.is_file():
        return []
    lines = path.read_text(errors="replace").splitlines()
    if delim == "\t":
        if len(lines) < 2:
            return []
        hdr = lines[0].split("\t")
        rows: list[dict[str, float]] = []
        for ln in lines[1:]:
            vals = ln.split("\t")
            if len(vals) != len(hdr):
                continue
            row: dict[str, float] = {}
            for k, v in zip(hdr, vals, strict=True):
                try:
                    row[k] = float(v)
                except ValueError:
                    pass
            rows.append(row)
        return rows
    if len(lines) < 7:
        return []
    hdr = lines[5].split()
    rows = []
    for ln in lines[6:]:
        vals = ln.split()
        if len(vals) != len(hdr):
            continue
        row = {}
        for k, v in zip(hdr, vals, strict=True):
            try:
                row[k] = float(v)
            except ValueError:
                pass
        rows.append(row)
    return rows


def load_scores(path: pathlib.Path | None) -> dict[str, str]:
    """Load optional per-part ``scored`` verdicts from a TSV file."""
    if path is None or not path.is_file():
        return {}
    out: dict[str, str] = {}
    with path.open(encoding="utf-8", errors="replace") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            key = (row.get("run_id") or row.get("part") or "").strip()
            verdict = (row.get("scored") or "").strip()
            if key and verdict:
                out[key] = verdict
    return out


def interp_at(
    rows: list[dict[str, float]], key: str, target: float, col: str
) -> float | None:
    """Linearly interpolate ``col`` where ``key`` first crosses ``target``."""
    for i in range(len(rows) - 1):
        a, b = rows[i].get(key), rows[i + 1].get(key)
        va, vb = rows[i].get(col), rows[i + 1].get(col)
        if a is None or b is None or va is None or vb is None:
            continue
        if (a >= target >= b) or (a <= target <= b):
            if a == b:
                return va
            t = (target - a) / (b - a)
            return va + t * (vb - va)
    return None


def lin_rel_pct(
    metric: str, val: float | None, ref: float | None
) -> float | None:
    """Return signed linear relative difference in percent."""
    if (
        val is None
        or ref is None
        or not (math.isfinite(val) and math.isfinite(ref))
    ):
        return None
    if metric.startswith(("log_", "lg")):
        return float(100.0 * (10.0 ** (val - ref) - 1.0))
    if abs(ref) > 1e-12:
        return 100.0 * (val - ref) / abs(ref)
    return 0.0 if val == 0.0 else math.inf


def col_last(rows: list[dict[str, float]], key: str) -> float | None:
    return rows[-1].get(key) if rows else None


def get_binary_val(rows: list[dict[str, float]], key: str) -> float | None:
    if not rows:
        return None
    last = rows[-1]
    aliases = {
        "age_yr": ("age_yr", "age"),
        "age": ("age", "age_yr"),
        "star_1_mass": ("star_1_mass", "m1_msun"),
        "m1_msun": ("m1_msun", "star_1_mass"),
    }
    for cand in aliases.get(key, (key,)):
        if cand in last:
            return last[cand]
    return None


def mesa_hist_path(
    mesa_runs_dir: pathlib.Path, runner: str, rid: str, case: str
) -> pathlib.Path | None:
    if rid in MESA_STAGE_OVERRIDE:
        rel = MESA_STAGE_OVERRIDE[rid]
        if rel is None:
            return None
        p = mesa_runs_dir / rel
    elif runner == "binary_case_run":
        p = mesa_runs_dir / "binary" / case / "binary_history.data"
    elif runner == "astero_run":
        p = mesa_runs_dir / "astero" / case / "LOGS/history.data"
    else:
        p = mesa_runs_dir / "star" / case / "LOGS/history.data"
    return p if p.is_file() else None


def find_staged_hist(
    part_dir: pathlib.Path | None, runner: str
) -> pathlib.Path | None:
    if part_dir is None:
        return None
    if runner == "binary_case_run":
        p = part_dir / "binary_history.tsv"
    elif runner == "multi_stars_run":
        p = part_dir / "star_1/history.data"
    else:
        p = part_dir / "history.data"
    return p if p.is_file() else None


def fmt(x: float | None) -> str:
    if x is None:
        return "-"
    if abs(x) >= 1e5 or (0.0 < abs(x) < 1e-2):
        return f"{x:.4e}"
    return f"{x:.4f}"


def fp(x: float | None) -> str:
    return f"{x:+.2f}%" if x is not None else "-"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Build hosted lab-round closing table."
    )
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--artifacts-dir", type=pathlib.Path, required=True)
    ap.add_argument("--mesa-runs-dir", type=pathlib.Path, required=True)
    ap.add_argument("--mesa-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--engine-commit", default="unknown")
    ap.add_argument("--ref2-dir", type=pathlib.Path, default=None)
    ap.add_argument("--scores-tsv", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    manifest: list[dict[str, Any]] = json.loads(
        args.manifest.read_text(encoding="utf-8")
    )["entries"]
    scores_map = load_scores(args.scores_tsv)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Collect per-group results.jsonl and staged history directories.
    records: dict[str, dict[str, Any]] = {}
    part_dirs: dict[str, pathlib.Path] = {}
    for jf in sorted(args.artifacts_dir.rglob("results.jsonl")):
        group_root = jf.parent
        for ln in jf.read_text(errors="replace").splitlines():
            if not ln.strip():
                continue
            rec: dict[str, Any] = json.loads(ln)
            rid = str(rec["run_id"])
            records[rid] = rec
            cand_dir = group_root / str(rec["runner"]) / rid
            if cand_dir.is_dir():
                part_dirs[rid] = cand_dir

    merged_path = args.out_dir / "results.jsonl"
    with merged_path.open("w", encoding="utf-8") as mf:
        for rid in sorted(records):
            mf.write(json.dumps(records[rid]) + "\n")

    # Optional secondary reference histories (e.g. if published separately).
    ref2_map: dict[str, tuple[str, pathlib.Path]] = {}
    if args.ref2_dir is not None and args.ref2_dir.is_dir():
        for rid, note, rel in (
            ("ppisn_p2", "ref2=mesa_cap2", "ppisn_p2/history.data"),
            (
                "wd_he_shell_ignition",
                "ref2=dedt_0p25x",
                "wd_he_shell_ignition/history.data",
            ),
            ("ccsn_IIp_p7", "ref2=ccsn_p7_2x_mesa", "ccsn_IIp_p7/history.data"),
        ):
            p = args.ref2_dir / rel
            if p.is_file():
                ref2_map[rid] = (note, p)

    entries = (
        list(manifest)
        if not records
        else [e for e in manifest if str(e["run_id"]) in records]
    )

    out_rows: list[dict[str, Any]] = []
    mod_cmp_rows: list[dict[str, Any]] = []
    for e in sorted(
        entries,
        key=lambda x: (x["runner"], x["case"], int(x.get("part_idx", 0)), x["run_id"]),  # noqa: E501
    ):
        rid = str(e["run_id"])
        case = str(e["case"])
        runner = str(e["runner"])
        counted = bool(e.get("counted", True))
        count_status = str(
            e.get("count_status", "counted" if counted else "not counted")
        )
        rec_opt = records.get(rid)
        start_model = (
            rec_opt.get("start_model") if rec_opt else None
        ) or e.get("start_model", "-")
        delim = "\t" if runner == "binary_case_run" else None
        rows = load_table(find_staged_hist(part_dirs.get(rid), runner), delim)
        m_rows = load_table(
            mesa_hist_path(args.mesa_runs_dir, runner, rid, case), None
        )
        ref2_rows: list[dict[str, float]] = []
        note = ""
        if rid in ref2_map:
            note, r2p = ref2_map[rid]
            ref2_rows = load_table(r2p, None)

        dt0_yr = 0.0
        if (
            rows
            and m_rows
            and rows[0].get("model_number") == 0.0
            and rows[0].get("star_age") == 0.0
            and (m_rows[0].get("model_number") or 0.0) >= 1.0
        ):
            dt0_yr = float((rec_opt or {}).get("first_dt_yr") or 0.0)

        eh = "-"
        if rec_opt and rec_opt.get("eos_bad_layers") is not None:
            eh = str(rec_opt["eos_bad_layers"])
        refused = rec_opt.get("refused") if rec_opt else None
        hlc = rec_opt.get("hlc", "-") if rec_opt else "-"
        rc = rec_opt.get("rc") if rec_opt else None
        wall_s = rec_opt.get("wall_s") if rec_opt else None
        own_stop = (
            (rec_opt.get("own_check") or rec_opt.get("stop") or "")
            if rec_opt
            else ""
        ).replace("\t", " ")[:70]

        val: float | None = None
        vm: float | None = None
        vm2: float | None = None
        if rid in THRESHOLD_METRICS:
            metric, xk, xv, yk = THRESHOLD_METRICS[rid]
            val = interp_at(rows, xk, xv, yk)
            if val is not None and yk == "star_age" and dt0_yr > 0.0:
                val += dt0_yr
                note = f"{note + '; ' if note else ''}age+dt0({dt0_yr:.2e}yr)"
            vm = interp_at(m_rows, xk, xv, yk)
            if ref2_rows:
                vm2 = interp_at(ref2_rows, xk, xv, yk)
        elif rid == "T_tau_gradr":
            metric = "log_L@M_end"
            m_end_age = col_last(m_rows, "star_age")
            vm = col_last(m_rows, "log_L")
            val = (
                interp_at(rows, "star_age", m_end_age, "log_L")
                if m_end_age
                else None
            )
        elif rid in ("ppisn_p2", "ccsn_IIp_p7"):
            metric = "log_L"
            val = col_last(rows, metric)
            vm = col_last(m_rows, metric)
            if ref2_rows:
                vm2 = col_last(ref2_rows, metric)
        elif runner == "binary_case_run":
            col = (
                "age_yr"
                if rid in ("evolve_both_stars", "double_bh")
                else "period_days"
            )
            metric = col
            val = get_binary_val(rows, col)
            vm = get_binary_val(m_rows, "age" if col == "age_yr" else col)
        elif rid in (
            "12M_pre_ms_to_core_collapse",
            "20M_pre_ms_to_core_collapse",
            "make_pre_ccsn_13bvn",
            "zams_to_cc_80",
        ):
            metric = "fe_core_mass"
            val = col_last(rows, metric)
            vm = col_last(m_rows, metric)
        elif rid in ("ns_c", "relax_composition_j_entropy", "hb_2M"):
            metric = "star_age"
            val = col_last(rows, metric)
            vm = col_last(m_rows, metric)
            if val is not None and dt0_yr > 0.0:
                val += dt0_yr
        elif runner == "astero_run":
            metric = (
                "uhz"
                if rid in ("astero_adipls", "astero_gyre")
                else ("star_age" if rid == "surface_effects" else "rc_check")
            )
            if metric == "star_age":
                val = col_last(rows, metric)
                vm = col_last(m_rows, metric)
        else:
            ml = col_last(m_rows, "log_L")
            metric = (
                "log_L" if (ml is not None and abs(ml) >= 0.5) else "log_Teff"
            )
            val = col_last(rows, metric)
            vm = col_last(m_rows, metric)

        pct = lin_rel_pct(metric, val, vm)
        pm2 = lin_rel_pct(metric, val, vm2) if vm2 is not None else None
        scored = scores_map.get(rid, "unscored")
        # Optional/checkpoint end-model comparison against MESA's stored .mod
        cmp_mod_name = e.get("compare_mod")
        if args.mesa_dir is not None and cmp_mod_name and rec_opt is not None:
            cmp_path = (
                args.mesa_dir
                / str(e.get("suite", "star"))
                / "test_suite"
                / case
                / str(cmp_mod_name)
            )
            mesa_mod = parse_mesa_mod(cmp_path)
            if mesa_mod:
                ours_end: dict[str, float] = {}
                ours_end.update(rec_opt.get("end") or {})
                ours_end.update(rec_opt.get("end_mod") or {})
                mc = compare_end_vs_mesa_mod(ours_end, mesa_mod)
                mod_cmp_rows.append(
                    {
                        "case": case,
                        "run_id": rid,
                        "compare_mod": cmp_mod_name,
                        "start_source_used": rec_opt.get(
                            "start_source_used", start_model
                        ),
                        "fallback_reason": rec_opt.get("fallback_reason", ""),
                        "rc": rc,
                        "stop": own_stop,
                        **mc,
                    }
                )
        out_rows.append(
            {
                "case": case,
                "run_id": rid,
                "runner": runner,
                "counted": counted,
                "count_status": count_status,
                "start_model": start_model,
                "rc": rc,
                "wall_s": wall_s,
                "refused": refused,
                "hlc": hlc,
                "eos_health": eh,
                "metric": metric,
                "val": val,
                "vm": vm,
                "vm2": vm2,
                "pct": pct,
                "scored": scored,
                "pm2": pm2,
                "own_stop": own_stop,
                "note": note,
            }
        )

    have = len(records)
    counted_rows = [r for r in out_rows if r["counted"]]
    not_counted_rows = [r for r in out_rows if not r["counted"]]
    counted_cases = len({r["case"] for r in counted_rows})
    not_counted_cases = sorted({str(r["case"]) for r in not_counted_rows})

    rc0 = sum(1 for r in counted_rows if r["rc"] == 0)
    eh0 = sum(1 for r in counted_rows if r["eos_health"] == "0")
    eh_bad = [
        f"{r['run_id']}:{r['eos_health']}"
        for r in out_rows
        if r["eos_health"] not in ("0", "-")
    ]
    hlc_warn = [
        f"{r['run_id']}:{r['hlc']}"
        for r in out_rows
        if r["hlc"] in ("WARN", "FAIL")
    ]
    fails = [
        f"{r['run_id']}:rc={r['rc']}"
        for r in out_rows
        if r["rc"] not in (0, None)
    ]

    # Per-cent buckets (counted parts only, kept separate from `scored`).
    b_le1 = sum(
        1 for r in counted_rows if r["pct"] is not None and abs(r["pct"]) <= 1.0
    )
    b_le5 = sum(
        1
        for r in counted_rows
        if r["pct"] is not None and 1.0 < abs(r["pct"]) <= 5.0
    )
    b_gt5 = sum(
        1 for r in counted_rows if r["pct"] is not None and abs(r["pct"]) > 5.0
    )
    b_nom = sum(1 for r in counted_rows if r["pct"] is None)

    # Scored verdicts (separate from per cent).
    s_in = sum(1 for r in counted_rows if r["scored"] == "pass")
    s_out = sum(1 for r in counted_rows if r["scored"] == "fail")
    s_other = sum(
        1
        for r in counted_rows
        if r["scored"] not in ("pass", "fail", "unscored")
    )
    s_unscored = sum(1 for r in counted_rows if r["scored"] == "unscored")

    total_cases = len({r["case"] for r in out_rows})
    missing_parts = [
        str(e["run_id"]) for e in manifest if str(e["run_id"]) not in records
    ]

    header_lines = [
        (
            f"HOSTED LAB ROUND ({args.engine_commit[:9]}) — "
            f"{have}/{len(manifest)} manifest parts recorded, "
            f"{total_cases} cases ({counted_cases} counted / "
            f"{len(counted_rows)} parts; {len(not_counted_cases)} not "
            f"counted: {not_counted_cases or 'none'})"
        ),
        (
            f"Counted rc=0: {rc0}/{len(counted_rows)}, "
            f"eh=0: {eh0}/{len(counted_rows)}, fails(all)={fails or 'none'}"
        ),
        (
            f"Per cent vs MESA v4 (counted): "
            f"<=1%={b_le1}, 1..5%={b_le5}, >5%={b_gt5}, no_MESA_scalar={b_nom}"
        ),
        (
            f"Scored (separate from per cent, counted): "
            f"pass={s_in}, fail={s_out}, other={s_other}, unscored={s_unscored}"
        ),
        (
            f"eos_health!=0: {eh_bad or 'none'} | "
            f"hlc WARN/FAIL: {hlc_warn or 'none'}"
        ),
        "",
        (
            f"{'case':28s} {'part':36s} {'count':11s} {'START MODEL':14s} "
            f"{'rc':>3s} {'wall':>7s} {'ref':>4s} {'hlc':>4s} {'eh':>3s} "
            f"{'metric':>12s} | {'run':>10s} {'MESA':>10s} {'MESA2':>10s} | "
            f"{'pct':>8s} {'scored':>9s} {'m2%':>8s} | own_stop"
        ),
    ]
    txt_lines = list(header_lines)
    for r in out_rows:
        wstr = (
            f"{r['wall_s']:.1f}s"
            if isinstance(r["wall_s"], (int, float))
            else "-"
        )
        txt_lines.append(
            f"{r['case']:28s} {r['run_id']:36s} {r['count_status']:11s} "
            f"{r['start_model']:14s} {r['rc']!s:>3s} {wstr:>7s} "
            f"{r['refused']!s:>4s} {r['hlc']:>4s} {r['eos_health']:>3s} "
            f"{r['metric']:>12s} | {fmt(r['val']):>10s} {fmt(r['vm']):>10s} "
            f"{fmt(r['vm2']):>10s} | {fp(r['pct']):>8s} {r['scored']:>9s} "
            f"{fp(r['pm2']):>8s} | {r['own_stop']}"
        )

    out_txt = args.out_dir / "closing_table.txt"
    out_tsv = args.out_dir / "closing_table.tsv"
    out_md = args.out_dir / "summary.md"
    out_txt.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    cols = (
        "case",
        "run_id",
        "runner",
        "counted",
        "count_status",
        "start_model",
        "rc",
        "wall_s",
        "refused",
        "hlc",
        "eos_health",
        "metric",
        "val",
        "vm",
        "vm2",
        "pct",
        "scored",
        "pm2",
        "own_stop",
        "note",
    )
    tsv_lines = ["\t".join(cols)]
    for r in out_rows:
        tsv_lines.append("\t".join(str(r[c]) for c in cols))
    out_tsv.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    if mod_cmp_rows:
        mod_cols = (
            "case",
            "run_id",
            "compare_mod",
            "start_source_used",
            "fallback_reason",
            "rc",
            "our_star_mass",
            "mesa_star_mass",
            "diff_star_mass",
            "our_log_L",
            "mesa_log_L",
            "diff_log_L",
            "our_log_Teff",
            "mesa_log_Teff",
            "diff_log_Teff",
            "max_center_x_abs_diff",
            "center_x_summary",
            "stop",
        )
        m_lines = ["\t".join(mod_cols)]
        for mr in mod_cmp_rows:
            m_lines.append("\t".join(str(mr.get(c, "")) for c in mod_cols))
        (args.out_dir / "end_model_vs_mesa_mod.tsv").write_text(
            "\n".join(m_lines) + "\n", encoding="utf-8"
        )

    md_lines = [
        f"## Hosted Lab Round (`{args.engine_commit[:9]}`)",
        "",
        (
            f"- **Parts recorded:** {have}/{len(manifest)} "
            f"({total_cases} cases: {counted_cases} counted, "
            f"{len(not_counted_cases)} not counted "
            f"`{not_counted_cases or 'none'}`)"
        ),
        (
            f"- **Counted `rc=0`:** {rc0}/{len(counted_rows)} | "
            f"**Counted `eos_health=0`:** {eh0}/{len(counted_rows)}"
        ),
        (
            f"- **Per cent vs MESA v4 (counted):** `<=1%`={b_le1}, "
            f"`1..5%`={b_le5}, `>5%`={b_gt5}, `no_MESA_scalar`={b_nom}"
        ),
        (
            f"- **Scored (separate from per cent, counted):** "
            f"`pass`={s_in}, `fail`={s_out}, `other`={s_other}, "
            f"`unscored`={s_unscored}"
        ),
        f"- **Failures (all):** `{fails or 'none'}`",
        (
            f"- **`eos_health!=0`:** `{eh_bad or 'none'}` | "
            f"**HLC WARN/FAIL:** `{hlc_warn or 'none'}`"
        ),
    ]
    if missing_parts and len(missing_parts) <= 20:
        md_lines.append(
            f"- **Not run in this dispatch:** `{', '.join(missing_parts)}`"
        )
    elif missing_parts:
        md_lines.append(
            f"- **Not run in this dispatch:** {len(missing_parts)} parts"
        )
    md_lines.extend(
        [
            "",
            (
                "| case | part | count | start | rc | wall | ref | hlc | eh | "
                "metric | run | MESA | pct | scored |"
            ),
            (
                "| :-- | :-- | :-- | :-- | --: | --: | --: | :-- | --: | "
                ":-- | --: | --: | --: | :-- |"
            ),
        ]
    )
    for r in out_rows:
        wstr = (
            f"{r['wall_s']:.1f}s"
            if isinstance(r["wall_s"], (int, float))
            else "-"
        )
        md_lines.append(
            f"| `{r['case']}` | `{r['run_id']}` | {r['count_status']} | "
            f"{r['start_model']} | {r['rc']} | {wstr} | {r['refused']} | "
            f"{r['hlc']} | {r['eos_health']} | `{r['metric']}` | "
            f"{fmt(r['val'])} | {fmt(r['vm'])} | {fp(r['pct'])} | "
            f"{r['scored']} |"
        )
    if mod_cmp_rows:
        md_lines.extend(
            [
                "",
                "### End Model vs MESA Stored `.mod` (`mass`, `log_L`, `log_Teff`, center abundances)",  # noqa: E501
                "",
                "| case | part | start_used | rc | dM | dlog_L | dlog_Teff | max|dX_c| | center X (ours/MESA) |",  # noqa: E501
                "| :-- | :-- | :-- | --: | --: | --: | --: | --: | :-- |",
            ]
        )
        for mr in mod_cmp_rows:
            md_lines.append(
                f"| `{mr['case']}` | `{mr['run_id']}` | "
                f"{mr['start_source_used']} | {mr['rc']} | "
                f"{fmt(mr['diff_star_mass'])} | {fmt(mr['diff_log_L'])} | "
                f"{fmt(mr['diff_log_Teff'])} | "
                f"{fmt(mr['max_center_x_abs_diff'])} | "
                f"{mr['center_x_summary']} |"
            )

    out_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(
        f"CLOSING_TABLE parts={have}/{len(manifest)} "
        f"counted={len(counted_rows)} not_counted={len(not_counted_rows)} "
        f"rc0={rc0} eh0={eh0} "
        f"pct(<=1={b_le1},1..5={b_le5},>5={b_gt5},none={b_nom}) "
        f"scored(pass={s_in},fail={s_out},other={s_other},"
        f"unscored={s_unscored}) fails={fails or 'none'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
