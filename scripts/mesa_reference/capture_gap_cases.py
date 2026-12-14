#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run and row-verify MESA 26.4.1 gap captures (12 star + 4 astero).

Executes ONLY the 16 test-suite cases whose earlier parts or search tracks were
overwritten in ``mesa-histories-v3``, preserving unmodified upstream inlists
and binaries via:
- ``CAPTURE_STAGE_LOGS=1`` (external ``do_one`` snapshot helper) for the 12
  multi-part ``star`` cases sharing ``LOGS/``; and
- ``HISTORY_TAP_OBJ`` (``benchmarks/fortran_mesa/astero_track_tap/``) for the
  4 multi-track ``astero`` search cases.

Enforces byte-for-byte identity of final-stage / final-track data rows (below
the 6-line MESA header) against the cached ``v3`` ``runs/`` directory and writes
per-case SHA-256 and compiler provenance to ``capture_meta.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from typing import Any

_SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))
import _release_config  # noqa: E402

# Ordered shortest/medium cases first (14 cases), heaviest two last.
GAP_CASES: tuple[tuple[str, str, str], ...] = (
    ("star", "irradiated_planet", "stage_logs"),
    ("star", "gyre_in_mesa_envelope", "stage_logs"),
    ("star", "rsp_save_and_load_file", "stage_logs"),
    ("star", "make_planets", "stage_logs"),
    ("star", "make_he_wd", "stage_logs"),
    ("star", "magnetic_braking", "stage_logs"),
    ("astero", "fast_from_file", "history_tap"),
    ("astero", "fast_scan_grid", "history_tap"),
    ("star", "ns_h", "stage_logs"),
    ("astero", "fast_simplex", "history_tap"),
    ("star", "wd_nova_burst", "stage_logs"),
    ("astero", "fast_newuoa", "history_tap"),
    ("star", "tzo", "stage_logs"),
    ("star", "make_o_ne_wd", "stage_logs"),
    ("star", "15M_dynamo", "stage_logs"),
    ("star", "make_co_wd", "stage_logs"),
)

_TRACK_RE = re.compile(r"^track_(\d{4})\.data$")
_PART_RE = re.compile(r"^part_(\d+)_")


def _sha256_file(path: pathlib.Path) -> str:
    """Compute hex SHA-256 of ``path``."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _rows_below_header(path: pathlib.Path) -> list[str]:
    """Return stripped lines starting at row 4 (column numbers/names + data)."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 7:
        raise ValueError(f"{path}: fewer than 7 lines ({len(lines)})")
    return lines[3:]


def _first_mismatch(ref_lines: list[str], got_lines: list[str]) -> str | None:
    """Return a concise description of the first mismatch, or ``None``."""
    if len(ref_lines) != len(got_lines):
        limit = min(len(ref_lines), len(got_lines))
        for idx in range(limit):
            if ref_lines[idx] != got_lines[idx]:
                return (
                    f"line_count {len(ref_lines)} != {len(got_lines)}; "
                    f"first diff at payload line {idx + 4}"
                )
        return f"line_count {len(ref_lines)} != {len(got_lines)}"
    for idx, (rline, gline) in enumerate(
        zip(ref_lines, got_lines, strict=True)
    ):
        if rline != gline:
            return f"first diff at file line {idx + 4}"
    return None


def _ensure_tap_objects(
    repo_root: pathlib.Path,
    gt_root: pathlib.Path,
    out_root: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    """Ensure ``pulse_tap`` and ``history_tap_wrap.o`` exist and return dirs."""
    build_dir = out_root / "_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    gt_build = gt_root / "build"

    # Reuse existing MESA build objects for pulse_tap if present; else build.
    pulse_build_root = out_root / "_pulse_root"
    pulse_build = pulse_build_root / "build"
    pulse_build.mkdir(parents=True, exist_ok=True)
    needed_pulse = (
        "pulse_tap_gyre.o",
        "pulse_tap_adipls.o",
        "pulse_tap_wrap_gyre.o",
        "pulse_tap_wrap_all.o",
    )
    if all((gt_build / name).is_file() for name in needed_pulse):
        for name in needed_pulse:
            dst = pulse_build / name
            if not dst.exists():
                shutil.copy2(gt_build / name, dst)
    else:
        script_dir = repo_root / "scripts" / "mesa_reference"
        fflags = '-O2 -ffree-form -ffree-line-length-none -I"$MESA_DIR/include"'
        cmd = (
            f"source {script_dir / 'env_mesa.sh'} && "
            f"gfortran {fflags} "
            f"-J{pulse_build} -c {script_dir / 'pulse_tap_gyre.f90'} "
            f"-o {pulse_build / 'pulse_tap_gyre.o'} && "
            f"gfortran {fflags} "
            f"-J{pulse_build} -c {script_dir / 'pulse_tap_adipls.f90'} "
            f"-o {pulse_build / 'pulse_tap_adipls.o'} && "
            f"gcc -O2 -c {script_dir / 'pulse_tap_wrap.c'} "
            f"-o {pulse_build / 'pulse_tap_wrap_gyre.o'} && "
            f"gcc -O2 -DPTAP_WITH_ADIPLS -c {script_dir / 'pulse_tap_wrap.c'} "
            f"-o {pulse_build / 'pulse_tap_wrap_all.o'}"
        )
        subprocess.run(["bash", "-c", cmd], check=True)

    htap_obj = build_dir / "history_tap_wrap.o"
    if not htap_obj.is_file():
        htap_src = (
            repo_root
            / "benchmarks"
            / "fortran_mesa"
            / "astero_track_tap"
            / "history_tap_wrap.c"
        )
        subprocess.run(
            ["gcc", "-O2", "-Wall", "-c", str(htap_src), "-o", str(htap_obj)],
            check=True,
        )
    return pulse_build_root, htap_obj


def _prune_transient_files(case_dir: pathlib.Path) -> None:
    """Remove bulky scratch artifacts after verification."""
    for sub in ("photos", ".mesa_temp_cache", "make", "src"):
        p = case_dir / sub
        if p.is_dir():
            shutil.rmtree(p)
    for exe in ("star", "binary", ".rn_stage_capture"):
        ep = case_dir / exe
        if ep.is_file():
            ep.unlink()
    for ldir in case_dir.glob("LOGS*"):
        if not ldir.is_dir():
            continue
        for pat in ("profile*.data", "profiles.index", "pgstar.dat"):
            for fp in ldir.glob(pat):
                if fp.is_file():
                    fp.unlink()


def _verify_captured_case(
    suite: str,
    case: str,
    mode: str,
    case_dir: pathlib.Path,
    v3_case_dir: pathlib.Path,
) -> dict[str, Any]:
    """Verify final LOGS against ``v3`` and collect capture metadata."""
    v3_hist = v3_case_dir / "LOGS" / "history.data"
    got_hist = case_dir / "LOGS" / "history.data"
    if not v3_hist.is_file():
        raise FileNotFoundError(f"missing v3 reference: {v3_hist}")
    if not got_hist.is_file():
        raise FileNotFoundError(f"missing captured output: {got_hist}")

    ref_lines = _rows_below_header(v3_hist)
    got_lines = _rows_below_header(got_hist)
    diff = _first_mismatch(ref_lines, got_lines)
    if diff is not None:
        raise ValueError(
            f"{suite}/{case} final LOGS/history.data mismatch vs v3: {diff}"
        )

    captured_files: dict[str, str] = {}
    if mode == "stage_logs":
        sdir = case_dir / "stage_logs"
        part_matches: list[tuple[int, pathlib.Path]] = []
        for p in sdir.iterdir():
            if p.is_dir():
                m = _PART_RE.match(p.name)
                if m is not None:
                    part_matches.append((int(m.group(1)), p))
        part_matches.sort(key=lambda item: item[0])
        part_dirs = [p for _, p in part_matches]
        if len(part_dirs) < 2:
            raise ValueError(
                f"{suite}/{case}: expected >=2 stages, got {len(part_dirs)}"
            )
        last_part = part_dirs[-1] / "history.data"
        if (
            _first_mismatch(ref_lines, _rows_below_header(last_part))
            is not None
        ):
            raise ValueError(
                f"{suite}/{case}: final stage {last_part} disagrees with v3"
            )
        for pdir in part_dirs:
            hp = pdir / "history.data"
            captured_files[f"stage_logs/{pdir.name}/history.data"] = (
                _sha256_file(hp)
            )
    elif mode == "history_tap":
        tdir = case_dir / "history_tap"
        track_matches: list[tuple[int, pathlib.Path]] = []
        for p in tdir.iterdir():
            if p.is_file():
                m = _TRACK_RE.match(p.name)
                if m is not None:
                    track_matches.append((int(m.group(1)), p))
        track_matches.sort(key=lambda item: item[0])
        tracks = [p for _, p in track_matches]
        if len(tracks) < 2:
            raise ValueError(
                f"{suite}/{case}: expected >=2 tracks, got {len(tracks)}"
            )
        if (
            _first_mismatch(ref_lines, _rows_below_header(tracks[-1]))
            is not None
        ):
            raise ValueError(
                f"{suite}/{case}: last track {tracks[-1]} disagrees with v3"
            )
        for tp in tracks:
            captured_files[f"history_tap/{tp.name}"] = _sha256_file(tp)

    header_vals = got_hist.read_text(encoding="utf-8").splitlines()[2]
    return {
        "suite": suite,
        "case": case,
        "capture_mode": mode,
        "status": "ok",
        "v3_final_rows_match": True,
        "final_history_sha256": _sha256_file(got_hist),
        "v3_final_history_sha256": _sha256_file(v3_hist),
        "header_line": header_vals.strip(),
        "captured_sha256": captured_files,
    }


def _select_cases(filter_arg: str) -> list[tuple[str, str, str]]:
    """Select requested subset of ``GAP_CASES``."""
    if filter_arg == "all":
        return list(GAP_CASES)
    if filter_arg == "short14":
        return list(GAP_CASES[:14])
    if filter_arg == "heavy2":
        return list(GAP_CASES[14:])
    wanted = {item.strip() for item in filter_arg.split(",") if item.strip()}
    selected = [
        entry
        for entry in GAP_CASES
        if f"{entry[0]}/{entry[1]}" in wanted or entry[1] in wanted
    ]
    if len(selected) != len(wanted):
        known = {f"{s}/{c}" for s, c, _ in GAP_CASES} | {
            c for _, c, _ in GAP_CASES
        }
        unknown = sorted(wanted - known)
        raise ValueError(f"Unknown gap cases: {unknown}")
    return selected


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for capturing and row-verifying the 16 gap cases."""
    parser = argparse.ArgumentParser(description=__doc__)
    _release_config.add_release_args(parser)
    parser.add_argument(
        "--out-root",
        type=pathlib.Path,
        required=True,
        help="Scratch capture output root directory (outside repo).",
    )
    parser.add_argument(
        "--v3-runs-root",
        type=pathlib.Path,
        default=pathlib.Path.home() / ".cache/spyres/mesa_histories/runs",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Built MESA checkout directory (default: $MESA_DIR or config).",
    )
    parser.add_argument(
        "--ground-truth-root",
        type=pathlib.Path,
        default=None,
        help="Ground-truth root directory (default: $MESA_GROUND_TRUTH_ROOT).",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cases", default="all")
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep build objects and profile files instead of pruning.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    cfg = _release_config.config_from_args(args)

    repo_root = args.repo_root.resolve()
    out_root = args.out_root.resolve()
    v3_runs_root = args.v3_runs_root.resolve()
    mesa_dir = (
        args.mesa_dir.resolve()
        if args.mesa_dir is not None
        else _release_config.default_mesa_dir(cfg).resolve()
    )
    gt_root = (
        args.ground_truth_root.resolve()
        if args.ground_truth_root is not None
        else _release_config.default_ground_truth_root(cfg).resolve()
    )
    runner = (
        repo_root / "scripts" / "mesa_reference" / "run_mesa_case_26_4_1.sh"
    )

    selected = _select_cases(args.cases)
    pulse_root, htap_obj = _ensure_tap_objects(repo_root, gt_root, out_root)

    for idx, (suite, case, mode) in enumerate(selected, 1):
        suite_out = out_root / suite
        case_dir = suite_out / case
        meta_path = case_dir / "capture_meta.json"
        if meta_path.is_file():
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
            if existing.get("status") == "ok" and existing.get(
                "v3_final_rows_match"
            ):
                print(
                    f"[{idx}/{len(selected)}] SKIP {suite}/{case} "
                    "(already captured & verified)"
                )
                continue
        if case_dir.exists():
            shutil.rmtree(case_dir)

        env = os.environ.copy()
        env["OUT"] = str(suite_out)
        env["MESA_DIR"] = str(mesa_dir)
        env["MESA_GROUND_TRUTH_ROOT"] = str(pulse_root)
        env["OMP_NUM_THREADS"] = str(args.threads)
        env["OPENBLAS_NUM_THREADS"] = str(args.threads)
        env["CAPTURE_STAGE_LOGS"] = "1" if mode == "stage_logs" else "0"
        if mode == "history_tap":
            env["HISTORY_TAP_OBJ"] = str(htap_obj)
        else:
            env.pop("HISTORY_TAP_OBJ", None)

        print(
            f"[{idx}/{len(selected)}] RUN  {suite}/{case} "
            f"(mode={mode}, threads={args.threads})",
            flush=True,
        )
        t0 = time.monotonic()
        proc = subprocess.run(
            ["bash", str(runner), suite, case],
            env=env,
            text=True,
        )
        wall_s = round(time.monotonic() - t0, 2)
        if proc.returncode != 0:
            print(
                f"ERROR {suite}/{case}: runner exited {proc.returncode}",
                file=sys.stderr,
            )
            return proc.returncode or 1

        try:
            meta = _verify_captured_case(
                suite, case, mode, case_dir, v3_runs_root / suite / case
            )
        except Exception as exc:
            err_meta = {
                "suite": suite,
                "case": case,
                "capture_mode": mode,
                "status": "v3_row_mismatch",
                "v3_final_rows_match": False,
                "error": str(exc),
                "omp_num_threads": args.threads,
                "wall_seconds": wall_s,
            }
            meta_path.write_text(
                json.dumps(err_meta, indent=2) + "\n", encoding="utf-8"
            )
            print(f"BLOCKED V3 ROW MISMATCH: {exc}", file=sys.stderr)
            return 3

        meta["omp_num_threads"] = args.threads
        meta["wall_seconds"] = wall_s
        mode_flag = (
            "CAPTURE_STAGE_LOGS=1 "
            if mode == "stage_logs"
            else "HISTORY_TAP_OBJ=history_tap_wrap.o "
        )
        meta["command"] = (
            f"OMP_NUM_THREADS={args.threads} {mode_flag}"
            f"scripts/mesa_reference/run_mesa_case_26_4_1.sh {suite} {case}"
        )
        meta_path.write_text(
            json.dumps(meta, indent=2) + "\n", encoding="utf-8"
        )
        if not args.keep_scratch:
            _prune_transient_files(case_dir)
        print(
            f"[{idx}/{len(selected)}] OK   {suite}/{case} "
            f"(wall={wall_s:.1f}s, v3_final_rows_match=True)",
            flush=True,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
