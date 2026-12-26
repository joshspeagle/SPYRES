#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bitwise MESA vs frozen-engine history comparator for G5 (#2218)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import sys
import tempfile
from typing import Any

import numpy as np

WALL_CLOCK_COLS: frozenset[str] = frozenset(
    {
        "elapsed_time",
        "step_time",
        "total_time",
        "step_loop_time",
        "time_step_loop",
        "cpu_time",
        "wall_time",
    }
)
DEFAULT_SCORER_PATH = (
    pathlib.Path(__file__).resolve().parents[1] / "ladders" / "score_ladder.py"
)
DEFAULT_REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
_SIGN_MASK = 1 << 63


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_float(tok: str) -> float:
    return float(tok.replace("D", "E").replace("d", "e"))


def _float64_bits(val: float) -> int:
    return int(np.float64(val).view(np.uint64))


def _ulp_diff(a: float, b: float) -> int | None:
    if not (math.isfinite(a) and math.isfinite(b)):
        return None
    if a == 0.0 and b == 0.0:
        return 0
    ba = _float64_bits(a)
    bb = _float64_bits(b)
    ka = -(ba - _SIGN_MASK) if (ba & _SIGN_MASK) else ba
    kb = -(bb - _SIGN_MASK) if (bb & _SIGN_MASK) else bb
    return abs(ka - kb)


def _load_history(
    path: pathlib.Path,
) -> tuple[list[str], list[list[str]], np.ndarray]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: expected >= 7 lines, got {len(lines)}")
    blank_idx = next(i for i, ln in enumerate(lines) if not ln.strip())
    col_names_idx = blank_idx + 2
    cols = lines[col_names_idx].split()
    raw_rows: list[list[str]] = []
    num_rows: list[list[float]] = []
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
        raw_rows.append(toks)
        num_rows.append([_parse_float(t) for t in toks])
    if not raw_rows:
        raise ValueError(f"{path}: no data rows found")
    arr = np.asarray(num_rows, dtype=np.float64)
    return cols, raw_rows, arr


def _load_scorer_module(
    score_ladder_path: pathlib.Path | None = None,
) -> Any:
    mod_name = "spyres_g2_score_ladder"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing
    target = (
        score_ladder_path
        if score_ladder_path is not None
        else DEFAULT_SCORER_PATH
    )
    if not target.is_file():
        raise FileNotFoundError(
            f"score_ladder.py not found at {target}; pass --score-ladder-path"
        )
    spec = importlib.util.spec_from_file_location(mod_name, target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load scorer from {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _score_history_metrics(
    mod: Any,
    case: str,
    repo_root: pathlib.Path,
    cols: list[str],
    arr: np.ndarray,
    label: str,
) -> dict[str, Any]:
    data = {c: arr[:, i] for i, c in enumerate(cols)}
    w_start, w_end, suffix = mod.DEFAULT_WINDOWS[case]
    spec = mod.load_drift_spec(case=case, drift_toml=None, repo_root=repo_root)
    clocks = {
        str(c["name"]): mod._clock_row_index_and_frac(
            data, c, crossing_interp="linear"
        )
        for c in spec["clocks"]
    }
    metrics: dict[str, float] = {}
    for obs in spec["observables"]:
        if obs.get("kind") != "event":
            continue
        name = str(obs["name"])
        idx, frac = clocks[str(obs["clock"])]
        metrics[name] = mod._eval_quantity(
            data, str(obs["quantity"]), idx, frac
        )
    try:
        win_means, _ = mod.compute_fixed_age_means(
            label, data, w_start, w_end, suffix
        )
        metrics.update(win_means)
        window_error = None
    except mod.WindowCoverageError as exc:
        window_error = str(exc)

    if case == "1.3M_ms_high_Z":
        for cname, target in (
            ("xc_0p5", 0.5),
            ("xc_0p3", 0.3),
            ("xc_0p1", 0.1),
            ("xc_1e-3", 1.0e-3),
        ):
            idx, frac = mod._clock_row_index_and_frac(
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
            metrics[f"age_at_{cname}"] = mod._eval_quantity(
                data, "star_age", idx, frac
            )
        idx, frac = mod._last_upward_crossing_index_and_frac(
            data, "log_L", 0.58, name="log_L_0p58_gb"
        )
        metrics["age_at_log_L_0p58_gb"] = mod._eval_quantity(
            data, "star_age", idx, frac
        )
        n_end = len(data["star_age"]) - 1
        metrics["age_at_end"] = mod._eval_quantity(data, "star_age", n_end, 0.0)
        for col in ("log_L", "log_Teff", "log_R", "he_core_mass"):
            if col in data:
                metrics[f"{col}_at_end"] = mod._eval_quantity(
                    data, col, n_end, 0.0
                )
    else:
        if "age_at_xc_0p5" not in metrics:
            idx, frac = mod._clock_row_index_and_frac(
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
            metrics["age_at_xc_0p5"] = mod._eval_quantity(
                data, "star_age", idx, frac
            )
        metrics["mean_age_xc_0p60_0p50"] = mod._mean_age_over_xc(
            data, 0.60, 0.50
        )

    return {"metrics": metrics, "window_error": window_error}


def _safe_json_num(val: float | None) -> float | str | None:
    if val is None:
        return None
    if math.isnan(val):
        return "NaN"
    if math.isinf(val):
        return "Inf" if val > 0 else "-Inf"
    return float(val)


def compare_histories(
    mesa_path: pathlib.Path,
    frozen_path: pathlib.Path,
    *,
    score_case: str | None = None,
    score_ladder_path: pathlib.Path | None = None,
    repo_root: pathlib.Path = DEFAULT_REPO_ROOT,
) -> dict[str, Any]:
    cols_m, raw_m, arr_m = _load_history(mesa_path)
    cols_f, raw_f, arr_f = _load_history(frozen_path)
    nrows_m, nrows_f = arr_m.shape[0], arr_f.shape[0]
    n_overlap = min(nrows_m, nrows_f)
    cols_exact_order = cols_m == cols_f
    if not cols_exact_order:
        raise ValueError(
            "column mismatch or order difference between MESA and frozen "
            f"histories (mesa={len(cols_m)}, frozen={len(cols_f)})"
        )

    cols = cols_m
    excluded_cols = [c for c in cols if c in WALL_CLOCK_COLS]
    physics_cols = [c for c in cols if c not in WALL_CLOCK_COLS]

    mn_m = arr_m[:n_overlap, cols.index("model_number")]
    mn_f = arr_f[:n_overlap, cols.index("model_number")]
    model_seq_match = bool(np.array_equal(mn_m, mn_f))

    raw_all_bit_equal = 0
    raw_all_token_equal = 0
    physics_bit_equal = 0
    physics_token_equal = 0
    diff_cols: list[dict[str, Any]] = []
    first_diff: dict[str, Any] | None = None
    max_abs_physics = 0.0
    max_rel_physics = 0.0

    for c_idx, col in enumerate(cols):
        vm = arr_m[:n_overlap, c_idx]
        vf = arr_f[:n_overlap, c_idx]
        bm = vm.view(np.uint64)
        bf = vf.view(np.uint64)
        bit_eq = bool(np.array_equal(bm, bf))
        tok_eq = all(
            raw_m[r][c_idx] == raw_f[r][c_idx] for r in range(n_overlap)
        )
        if bit_eq:
            raw_all_bit_equal += 1
        if tok_eq:
            raw_all_token_equal += 1

        if col in WALL_CLOCK_COLS:
            continue

        if bit_eq:
            physics_bit_equal += 1
        if tok_eq:
            physics_token_equal += 1

        if not bit_eq:
            col_max_abs = 0.0
            col_max_rel = 0.0
            col_max_ulp = 0
            col_has_nonfinite_ulp = False
            n_diff_rows = 0
            col_first_row: int | None = None
            for r in range(n_overlap):
                if bm[r] == bf[r]:
                    continue
                n_diff_rows += 1
                a = float(vm[r])
                b = float(vf[r])
                model_num = int(mn_m[r])
                ulp = _ulp_diff(a, b)
                if ulp is None:
                    col_has_nonfinite_ulp = True
                elif ulp > col_max_ulp:
                    col_max_ulp = ulp
                if math.isfinite(a) and math.isfinite(b):
                    ad = abs(a - b)
                    denom = max(abs(a), abs(b))
                    rd = (ad / denom) if denom > 0.0 else 0.0
                else:
                    ad = float("inf")
                    rd = float("inf")
                if ad > col_max_abs:
                    col_max_abs = ad
                if rd > col_max_rel:
                    col_max_rel = rd
                if col_first_row is None:
                    col_first_row = r
                if first_diff is None or (
                    model_num < first_diff["first_diff_model"]
                ):
                    first_diff = {
                        "first_diff_model": model_num,
                        "first_diff_row": r,
                        "first_diff_col": col,
                        "mesa_val": _safe_json_num(a),
                        "frozen_val": _safe_json_num(b),
                        "ulp_diff": ulp,
                        "abs_diff": _safe_json_num(ad),
                        "rel_diff": _safe_json_num(rd),
                    }
            if col_max_abs > max_abs_physics:
                max_abs_physics = col_max_abs
            if col_max_rel > max_rel_physics:
                max_rel_physics = col_max_rel
            diff_cols.append(
                {
                    "col": col,
                    "n_diff_rows": n_diff_rows,
                    "first_diff_model": (
                        int(mn_m[col_first_row])
                        if col_first_row is not None
                        else None
                    ),
                    "max_ulp": None if col_has_nonfinite_ulp else col_max_ulp,
                    "max_abs_diff": _safe_json_num(col_max_abs),
                    "max_rel_diff": _safe_json_num(col_max_rel),
                }
            )

    ncols_phys_diff = len(physics_cols) - physics_bit_equal
    scorer_cmp: dict[str, Any] | None = None
    if score_case is not None and (
        ncols_phys_diff > 0
        or score_ladder_path is not None
        or DEFAULT_SCORER_PATH.is_file()
    ):
        mod = _load_scorer_module(score_ladder_path)
        try:
            sm = _score_history_metrics(
                mod, score_case, repo_root, cols_m, arr_m, "mesa"
            )
            sf = _score_history_metrics(
                mod, score_case, repo_root, cols_f, arr_f, "frozen"
            )
            common = sorted(set(sm["metrics"]) & set(sf["metrics"]))
            rows_cmp: dict[str, dict[str, float | str | None]] = {}
            for k in common:
                va = float(sm["metrics"][k])
                vb = float(sf["metrics"][k])
                diff = va - vb
                denom = max(abs(va), abs(vb))
                rel = (diff / denom) if denom > 0.0 else 0.0
                rows_cmp[k] = {
                    "mesa": _safe_json_num(va),
                    "frozen": _safe_json_num(vb),
                    "diff": _safe_json_num(diff),
                    "rel_diff": _safe_json_num(rel),
                }
            scorer_cmp = {
                "case": score_case,
                "mesa_window_error": sm["window_error"],
                "frozen_window_error": sf["window_error"],
                "observables": rows_cmp,
            }
        except Exception as exc:
            scorer_cmp = {"case": score_case, "error": str(exc)}

    verdict = (
        "pass_bitwise"
        if (ncols_phys_diff == 0 and nrows_m == nrows_f and model_seq_match)
        else "diff_detected"
    )
    return {
        "schema": "spyres-g5-compare/1",
        "mesa_history_sha256": _sha256(mesa_path),
        "frozen_history_sha256": _sha256(frozen_path),
        "nrows_mesa": nrows_m,
        "nrows_frozen": nrows_f,
        "n_overlap": n_overlap,
        "cols_exact_order": cols_exact_order,
        "model_number_seq_match": model_seq_match,
        "ncols_total": len(cols),
        "excluded_wall_clock_cols": excluded_cols,
        "ncols_physics": len(physics_cols),
        "ncols_all_bitwise_equal": raw_all_bit_equal,
        "ncols_all_token_equal": raw_all_token_equal,
        "ncols_physics_bitwise_equal": physics_bit_equal,
        "ncols_physics_token_equal": physics_token_equal,
        "ncols_physics_diff": ncols_phys_diff,
        "first_diff": first_diff,
        "max_abs_diff_physics": _safe_json_num(max_abs_physics),
        "max_rel_diff_physics": _safe_json_num(max_rel_physics),
        "diff_cols": diff_cols,
        "scorer_comparison": scorer_cmp,
        "verdict": verdict,
    }


def _write_synth_history(
    path: pathlib.Path, cols: list[str], rows: list[list[str]]
) -> None:
    lines = [
        "1 2",
        "version_number",
        "26.4.1",
        "",
        " ".join(str(i + 1) for i in range(len(cols))),
        " ".join(cols),
    ]
    for r in rows:
        lines.append(" ".join(r))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_self_test() -> int:
    cols = ["model_number", "star_age", "log_L", "elapsed_time"]
    base_val = 4.5
    flipped = float(np.nextafter(np.float64(base_val), np.float64(5.0)))
    r0 = ["1", "1.0000000000000000E+06", repr(base_val), "1.00"]
    r1 = ["2", "2.0000000000000000E+06", repr(base_val), "2.00"]
    r1_flip = ["2", "2.0000000000000000E+06", repr(flipped), "2.00"]
    r1_wall = ["2", "2.0000000000000000E+06", repr(base_val), "9.99"]

    with tempfile.TemporaryDirectory() as td:
        td_p = pathlib.Path(td)
        p_ref = td_p / "ref.data"
        p_same = td_p / "same.data"
        p_flip = td_p / "flip.data"
        p_wall = td_p / "wall.data"
        _write_synth_history(p_ref, cols, [r0, r1])
        _write_synth_history(p_same, cols, [r0, r1])
        _write_synth_history(p_flip, cols, [r0, r1_flip])
        _write_synth_history(p_wall, cols, [r0, r1_wall])

        # 1. Identical histories -> 0 diffs.
        res_same = compare_histories(p_ref, p_same)
        assert res_same["verdict"] == "pass_bitwise", res_same
        assert res_same["ncols_physics_diff"] == 0
        assert res_same["ncols_all_bitwise_equal"] == 4
        assert res_same["first_diff"] is None

        # 2. 1-ULP bit flip -> exact (model_number, col_name) & ulp_diff == 1.
        res_flip = compare_histories(p_ref, p_flip)
        assert res_flip["verdict"] == "diff_detected", res_flip
        assert res_flip["ncols_physics_diff"] == 1
        fd = res_flip["first_diff"]
        assert fd is not None
        assert fd["first_diff_model"] == 2
        assert fd["first_diff_col"] == "log_L"
        assert fd["ulp_diff"] == 1

        # 3. Wall-clock-only diff -> 0 physics diffs, excluded col listed.
        res_wall = compare_histories(p_ref, p_wall)
        assert res_wall["verdict"] == "pass_bitwise", res_wall
        assert res_wall["ncols_physics_diff"] == 0
        assert res_wall["ncols_all_bitwise_equal"] == 3
        assert res_wall["excluded_wall_clock_cols"] == ["elapsed_time"]

    print(
        "self-test: ok (identical -> 0 diffs + 1-ULP exact catch + "
        "wall-clock-only excluded)"
    )
    return 0


def _print_summary(res: dict[str, Any]) -> None:
    print(
        f"verdict={res['verdict']} "
        f"nrows={res['nrows_mesa']}/{res['nrows_frozen']} "
        f"model_seq_match={res['model_number_seq_match']} "
        f"all_bit_eq={res['ncols_all_bitwise_equal']}/{res['ncols_total']} "
        f"phys_bit_eq={res['ncols_physics_bitwise_equal']}/"
        f"{res['ncols_physics']} "
        f"phys_diff={res['ncols_physics_diff']} "
        f"excluded={res['excluded_wall_clock_cols']}"
    )
    if res["first_diff"] is not None:
        fd = res["first_diff"]
        print(
            f"first_diff: model={fd['first_diff_model']} "
            f"col={fd['first_diff_col']} ulp={fd['ulp_diff']} "
            f"abs={fd['abs_diff']} rel={fd['rel_diff']}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--mesa-history", type=pathlib.Path)
    parser.add_argument("--frozen-history", type=pathlib.Path)
    parser.add_argument(
        "--score-case",
        choices=("1.3M_ms_high_Z", "16M_predictive_mix"),
        default=None,
    )
    parser.add_argument("--score-ladder-path", type=pathlib.Path, default=None)
    parser.add_argument(
        "--repo-root", type=pathlib.Path, default=DEFAULT_REPO_ROOT
    )
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    args = parser.parse_args(argv)

    if args.self_test:
        return _run_self_test()
    if not (args.mesa_history and args.frozen_history):
        parser.error("--mesa-history and --frozen-history are required")

    res = compare_histories(
        args.mesa_history,
        args.frozen_history,
        score_case=args.score_case,
        score_ladder_path=args.score_ladder_path,
        repo_root=args.repo_root,
    )
    _print_summary(res)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(res, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
