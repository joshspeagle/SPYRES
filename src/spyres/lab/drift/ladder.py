# SPDX-License-Identifier: GPL-3.0-or-later
"""Reusable resolution-ladder runner and summarizer for frozen MESA traces.

Runs a suite/case resolution ladder over ``mesh_delta_coeff`` values using
the frozen ``spyres.cli trace`` CLI, measures per-run wall time and peak
RSS via :func:`os.wait4`, extracts pinned science-target observables with
:func:`spyres.lab.drift.extract.extract_window`, and computes non-scattering
windowed/averaged diagnostics across the mesh ensemble.

No machine-specific paths are embedded in this module; pass the frozen
source root, MESA test-suite root, optional restart photo, and output
directory through the CLI or :class:`LadderSpec`.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from spyres.lab.drift import extract
from spyres.lab.drift import spec as _spec

DEFAULT_MESHES: tuple[float, ...] = (
    0.8,
    0.85,
    0.9,
    0.95,
    1.0,
    1.05,
    1.12,
    1.18,
    1.25,
)
"""Canonical nine-point ``mesh_delta_coeff`` ladder."""

_CONTROLS_START = re.compile(r"^\s*&controls\b", re.IGNORECASE)
_NAMELIST_END = re.compile(r"^\s*/\s*(?:!.*)?$")
_KEY_VAL_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=\s*[^!\n]*(.*)$")
_TRACE_KV = re.compile(r"([a-z_]+)=([^\s]+)")

type _Cols = dict[str, npt.NDArray[np.float64]]


@dataclasses.dataclass(frozen=True)
class RunRecord:
    """Metadata and execution metrics for one mesh run.

    Attributes:
        mesh: ``mesh_delta_coeff`` value.
        out_dir: Output directory containing ``LOGS/history.data``.
        exit_code: Subprocess return code.
        wall_s: Wall-clock duration in seconds.
        wait4_peak_rss_kib: Child peak RSS from :func:`os.wait4` in KiB.
        trace_status: Status reported on the ``suite=`` line, if present.
        termination_code: Termination code from ``suite=`` line or ``run.json``.
        steps: Step count reported by ``spyres.cli trace``.
        retries: Retry count reported by ``spyres.cli trace``.
        trace_peak_rss_gb: Peak RSS (GB) reported by ``spyres.cli trace``.
        controls: Applied ``&controls`` namelist overrides.
    """

    mesh: float
    out_dir: pathlib.Path
    exit_code: int
    wall_s: float
    wait4_peak_rss_kib: int
    trace_status: str
    termination_code: str
    steps: int
    retries: int
    trace_peak_rss_gb: float | None
    controls: dict[str, str]


def format_mesh_tag(mesh: float) -> str:
    """Format a ``mesh_delta_coeff`` value stably for directory names."""
    return f"{mesh:g}"


def format_fortran_real(value: float) -> str:
    """Format a float as a double-precision Fortran literal."""
    return f"{value:.15g}d0"


def build_inlist_overlay(base_text: str, controls: Mapping[str, str]) -> str:
    """Apply ``&controls`` namelist overrides without duplicating keys.

    Existing assignments for keys in ``controls`` are replaced in place
    (keeping the last occurrence removed if duplicates existed in the base
    file); missing keys are inserted right before the namelist terminator
    ``/``.

    Args:
        base_text: Contents of the original Fortran inlist file.
        controls: Mapping of control name to Fortran literal string.

    Returns:
        Updated inlist text.

    Raises:
        ValueError: If no ``&controls`` namelist block or terminator exists.
    """
    lines = base_text.splitlines(keepends=True)
    in_controls = False
    found_start = False
    end_idx: int | None = None
    lower_controls = {k.lower(): (k, v) for k, v in controls.items()}
    seen: set[str] = set()
    out: list[str] = []

    for line in lines:
        if not in_controls:
            if _CONTROLS_START.match(line):
                in_controls = True
                found_start = True
            out.append(line)
            continue

        if _NAMELIST_END.match(line):
            end_idx = len(out)
            in_controls = False
            out.append(line)
            continue

        match = _KEY_VAL_LINE.match(line)
        if match:
            indent, name, tail = match.groups()
            key = name.lower()
            if key in lower_controls:
                canon, val = lower_controls[key]
                if key not in seen:
                    newline = "\n" if line.endswith("\n") else ""
                    suffix = f" {tail}" if tail else ""
                    out.append(f"{indent}{canon} = {val}{suffix}{newline}")
                    seen.add(key)
                continue
        out.append(line)

    if not found_start or end_idx is None:
        raise ValueError("inlist is missing a terminated &controls namelist")

    missing = [
        f"   {canon} = {val}\n"
        for key, (canon, val) in lower_controls.items()
        if key not in seen
    ]
    if missing:
        out[end_idx:end_idx] = missing
    return "".join(out)


def stage_mesa_root(
    src_mesa_dir: pathlib.Path,
    dst_root: pathlib.Path,
    suite: str,
    case: str,
    inlist_rel: str,
    controls: Mapping[str, str],
) -> pathlib.Path:
    """Create a symlink-farm MESA root with one modified case inlist.

    Only ``<suite>/test_suite/<case>`` is copied; all other entries link
    read-only to ``src_mesa_dir`` so the upstream tree is never mutated.

    Args:
        src_mesa_dir: Upstream MESA root directory.
        dst_root: Target root directory to populate (must not hold stale
            target inlist; replaced cleanly if present).
        suite: Suite name (e.g. ``"star"``).
        case: Case directory name (e.g. ``"1.3M_ms_high_Z"``).
        inlist_rel: Relative inlist path inside the case directory.
        controls: ``&controls`` overrides to apply to ``inlist_rel``.

    Returns:
        ``dst_root``.
    """
    if dst_root.exists():
        shutil.rmtree(dst_root)
    dst_root.mkdir(parents=True)

    for entry in sorted(src_mesa_dir.iterdir()):
        if entry.name == suite:
            continue
        (dst_root / entry.name).symlink_to(entry)

    src_suite = src_mesa_dir / suite
    dst_suite = dst_root / suite
    dst_suite.mkdir()
    for entry in sorted(src_suite.iterdir()):
        if entry.name == "test_suite":
            continue
        (dst_suite / entry.name).symlink_to(entry)

    src_ts = src_suite / "test_suite"
    dst_ts = dst_suite / "test_suite"
    dst_ts.mkdir()
    for entry in sorted(src_ts.iterdir()):
        if entry.name == case:
            continue
        (dst_ts / entry.name).symlink_to(entry)

    src_case = src_ts / case
    dst_case = dst_ts / case
    shutil.copytree(src_case, dst_case, symlinks=True)

    inlist_path = dst_case / inlist_rel
    updated = build_inlist_overlay(
        inlist_path.read_text(encoding="utf-8"), controls
    )
    inlist_path.write_text(updated, encoding="utf-8")
    return dst_root


def parse_trace_summary(log_text: str) -> dict[str, str]:
    """Parse key-value pairs from the ``suite=`` line of a trace log."""
    for line in reversed(log_text.splitlines()):
        stripped = line.strip()
        if stripped.startswith("suite="):
            return dict(_TRACE_KV.findall(stripped))
    return {}


def _git_head(repo_dir: pathlib.Path) -> str:
    """Return ``git rev-parse HEAD`` or ``"unknown"`` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return proc.stdout.strip() if proc.returncode == 0 else "unknown"


def _last_history_raw_row(path: pathlib.Path) -> dict[str, str]:
    """Read the exact raw string tokens of the last row of a MESA history."""
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    if len(raw_lines) < 7:
        return {}
    names = raw_lines[5].split()
    data_lines = [ln for ln in raw_lines[6:] if ln.strip()]
    if not data_lines:
        return {}
    tokens = data_lines[-1].split()
    if len(names) != len(tokens):
        return {}
    return dict(zip(names, tokens, strict=True))


def _first_crossing(
    x: npt.NDArray[np.float64],
    y: npt.NDArray[np.float64],
    target: float,
    *,
    falling: bool,
) -> float:
    """Return ``y`` linearly interpolated at the first crossing of ``x``."""
    n = len(x)
    for i in range(1, n):
        x0, x1 = float(x[i - 1]), float(x[i])
        crossed = (x1 <= target < x0) if falling else (x0 < target <= x1)
        if crossed and math.isfinite(x0) and math.isfinite(x1):
            frac = (target - x0) / (x1 - x0)
            y0, y1 = float(y[i - 1]), float(y[i])
            return y0 + frac * (y1 - y0)
    return float("nan")


def extract_windowed_diagnostics(
    history: Mapping[str, npt.NDArray[np.float64]],
    *,
    log_l_end: float = 0.7,
    log_l_fixed: float = 0.58,
    xc_exhaust: float = 1e-3,
    n_grid: int = 2000,
) -> dict[str, float]:
    """Compute non-scattering windowed/averaged MS-to-SGB diagnostics.

    Matches the definitions used in the v0.3.0 ``1.3M_ms_high_Z`` accuracy
    scripts: crossings are linear in ``log_L`` (rising) or ``log10(center_h1)``
    (falling), and ``mean_log_L_ms`` averages ``log_L`` interpolated onto a
    uniform age grid from the first history row to ``age_xh``.

    Args:
        history: Mapping of MESA column name to ``float64`` array of shape
            ``(n_rows,)``.
        log_l_end: Termination ``log_L`` threshold (dex ``L/Lsun``).
        log_l_fixed: Post-exhaustion fixed-luminosity crossing (dex ``L/Lsun``).
        xc_exhaust: Core H exhaustion ``center_h1`` threshold.
        n_grid: Uniform age-grid sample count for averaged luminosity.

    Returns:
        Dictionary of diagnostic names to ``float`` values (``nan`` when a
        required crossing or column is unavailable).
    """
    age = np.asarray(history["star_age"], dtype=np.float64)
    log_l = np.asarray(history["log_L"], dtype=np.float64)
    xc = np.asarray(history["center_h1"], dtype=np.float64)
    mcc = np.asarray(history["mass_conv_core"], dtype=np.float64)
    log_r = np.asarray(history["log_R"], dtype=np.float64)

    age_end = _first_crossing(log_l, age, log_l_end, falling=False)
    log_xc = np.log10(np.maximum(xc, 1e-99))
    age_xh = _first_crossing(log_xc, age, math.log10(xc_exhaust), falling=True)

    if math.isfinite(age_xh) and age_xh > float(age[0]):
        grid = np.linspace(float(age[0]), age_xh, n_grid)
        mean_log_l_ms = float(np.interp(grid, age, log_l).mean())
    else:
        mean_log_l_ms = float("nan")

    if float(age[-1]) > float(age[0]):
        full_grid = np.linspace(float(age[0]), float(age[-1]), n_grid)
        mean_log_l_full = float(np.interp(full_grid, age, log_l).mean())
    else:
        mean_log_l_full = float("nan")

    if "mass_conv_env" in history:
        env = np.asarray(history["mass_conv_env"], dtype=np.float64)
    elif (
        "conv_mx1_top" in history
        and "conv_mx1_bot" in history
        and "star_mass" in history
    ):
        top = np.asarray(history["conv_mx1_top"], dtype=np.float64)
        bot = np.asarray(history["conv_mx1_bot"], dtype=np.float64)
        mass = np.asarray(history["star_mass"], dtype=np.float64)
        env = np.where(top > 0.999, (top - bot) * mass, 0.0)
    else:
        env = np.full_like(age, np.nan)

    menv_end = _first_crossing(log_l, env, log_l_end, falling=False)
    he_core_end = (
        float(history["he_core_mass"][-1])
        if "he_core_mass" in history and len(history["he_core_mass"]) > 0
        else float("nan")
    )

    age_lfix = float("nan")
    log_r_lfix = float("nan")
    exhausted = np.where(xc < xc_exhaust)[0]
    if exhausted.size > 0:
        start_idx = int(exhausted[0]) + int(np.argmin(log_l[exhausted[0] :]))
        age_lfix = _first_crossing(
            log_l[start_idx:], age[start_idx:], log_l_fixed, falling=False
        )
        log_r_lfix = _first_crossing(
            log_l[start_idx:], log_r[start_idx:], log_l_fixed, falling=False
        )

    return {
        "age_end_yr": age_end,
        "age_xh_yr": age_xh,
        "mean_log_L_ms": mean_log_l_ms,
        "mean_log_L_full": mean_log_l_full,
        "mcc_0p5_msun": _first_crossing(xc, mcc, 0.5, falling=True),
        "mcc_0p3_msun": _first_crossing(xc, mcc, 0.3, falling=True),
        "mcc_0p1_msun": _first_crossing(xc, mcc, 0.1, falling=True),
        "he_core_mass_end_msun": he_core_end,
        "menv_end_msun": menv_end,
        "age_L0p58_yr": age_lfix,
        "log_R_L0p58": log_r_lfix,
    }


def _stats(values: Sequence[float | None]) -> dict[str, float | int]:
    """Compute mean, sample sd, median, min, max, and finite count."""
    arr = np.asarray(
        [v for v in values if v is not None and math.isfinite(v)],
        dtype=np.float64,
    )
    if arr.size == 0:
        return {"n": 0}
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "sd": sd,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _run_subprocess_wait4(
    cmd: Sequence[str],
    *,
    env: Mapping[str, str],
    cwd: pathlib.Path,
    log_path: pathlib.Path,
) -> tuple[int, float, int]:
    """Run ``cmd`` capturing stdout/stderr to ``log_path`` and exact peak RSS.

    Uses :func:`os.wait4` so each child process reports its own peak RSS
    rather than the cumulative maximum across earlier children.
    """
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            list(cmd),
            cwd=cwd,
            env=dict(env),
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )
        _, status, rusage = os.wait4(proc.pid, 0)
    wall_s = time.monotonic() - t0
    exit_code = os.waitstatus_to_exitcode(status)
    return exit_code, wall_s, int(rusage.ru_maxrss)


def run_one_mesh(
    *,
    mesh: float,
    suite: str,
    case: str,
    inlist_rel: str,
    base_controls: Mapping[str, str],
    src_mesa_dir: pathlib.Path,
    frozen_src: pathlib.Path,
    out_root: pathlib.Path,
    photo_path: pathlib.Path | None,
    python_exe: pathlib.Path,
    numerics_mode: str = "strict",
    timeout_sec: int = 3600,
    shared_prestart_note: str = "",
    skip_existing: bool = False,
) -> RunRecord:
    """Stage and execute one mesh point of a frozen ``spyres.cli trace`` ladder.

    Profiles are intentionally disabled (``--write-profiles`` is never passed)
    to keep peak RSS low.
    """
    tag = format_mesh_tag(mesh)
    run_out = out_root / f"run_m{tag}"
    meta_path = run_out / "run.json"
    if skip_existing and meta_path.is_file():
        saved = json.loads(meta_path.read_text(encoding="utf-8"))
        return RunRecord(
            mesh=float(saved["mesh"]),
            out_dir=run_out,
            exit_code=int(saved["exit_code"]),
            wall_s=float(saved["wall_s"]),
            wait4_peak_rss_kib=int(saved["wait4_peak_rss_kib"]),
            trace_status=str(saved.get("trace_status", "")),
            termination_code=str(saved.get("termination_code", "")),
            steps=int(saved.get("steps", 0)),
            retries=int(saved.get("retries", 0)),
            trace_peak_rss_gb=saved.get("trace_peak_rss_gb"),
            controls=dict(saved.get("controls", {})),
        )

    controls = dict(base_controls)
    controls["mesh_delta_coeff"] = format_fortran_real(mesh)
    staged_root = out_root / f"root_m{tag}"
    stage_mesa_root(
        src_mesa_dir, staged_root, suite, case, inlist_rel, controls
    )

    if run_out.exists():
        shutil.rmtree(run_out)
    run_out.mkdir(parents=True)
    log_path = out_root / f"run_m{tag}.log"

    cmd = [
        str(python_exe),
        "-m",
        "spyres.cli",
        "trace",
        suite,
        case,
        "--mesa-dir",
        str(staged_root),
        "--out",
        str(run_out),
        "--numerics-mode",
        numerics_mode,
        "--timeout-sec",
        str(timeout_sec),
    ]
    if photo_path is not None:
        cmd.extend(["--photo", str(photo_path)])

    env = dict(os.environ)
    env["PYTHONPATH"] = str(frozen_src / "src")
    env.setdefault("RAYON_NUM_THREADS", "2")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    env.setdefault("MKL_NUM_THREADS", "2")
    env.setdefault("JAX_PLATFORMS", "cpu")

    exit_code, wall_s, peak_rss_kib = _run_subprocess_wait4(
        cmd, env=env, cwd=out_root, log_path=log_path
    )
    kv = parse_trace_summary(log_path.read_text(encoding="utf-8"))
    trace_rss = float(kv["peak_rss_gb"]) if "peak_rss_gb" in kv else None
    rec = RunRecord(
        mesh=mesh,
        out_dir=run_out,
        exit_code=exit_code,
        wall_s=wall_s,
        wait4_peak_rss_kib=peak_rss_kib,
        trace_status=kv.get("status", ""),
        termination_code=kv.get("term", ""),
        steps=int(kv["steps"]) if "steps" in kv else 0,
        retries=int(kv["retries"]) if "retries" in kv else 0,
        trace_peak_rss_gb=trace_rss,
        controls=controls,
    )
    payload: dict[str, Any] = {
        "mesh": rec.mesh,
        "suite": suite,
        "case": case,
        "exit_code": rec.exit_code,
        "wall_s": rec.wall_s,
        "wait4_peak_rss_kib": rec.wait4_peak_rss_kib,
        "wait4_peak_rss_gib": rec.wait4_peak_rss_kib / (1024.0 * 1024.0),
        "trace_status": rec.trace_status,
        "termination_code": rec.termination_code,
        "steps": rec.steps,
        "retries": rec.retries,
        "trace_peak_rss_gb": rec.trace_peak_rss_gb,
        "numerics_mode": numerics_mode,
        "write_profiles": False,
        "controls": controls,
        "frozen_engine_commit": _git_head(frozen_src),
        "shared_prestart_photo": shared_prestart_note,
        "recorded_utc": datetime.datetime.now(datetime.UTC).isoformat(),
    }
    meta_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return rec


def summarize_runs(
    *,
    note: _spec.Note,
    window_id: str,
    run_dirs: Sequence[tuple[float, pathlib.Path]],
    controls: Mapping[str, str],
    shared_prestart_photo: str,
    frozen_engine_commit: str,
    numerics_mode: str = "strict",
    write_profiles: bool = False,
) -> dict[str, Any]:
    """Extract pinned observables and windowed diagnostics for all runs."""
    win = note.window(window_id)
    members: list[dict[str, Any]] = []
    obs_names = [o.name for o in note.observables_in(window_id)]
    obs_series: dict[str, list[float | None]] = {k: [] for k in obs_names}
    diag_series: dict[str, list[float | None]] = {}

    for mesh, rdir in sorted(run_dirs, key=lambda item: item[0]):
        ext = extract.extract_window(note, window_id, rdir)
        hist_rel = win.histories["star"]
        hist_path = rdir / hist_rel
        cols = extract.read_history(hist_path)
        raw_last = _last_history_raw_row(hist_path)
        diags = extract_windowed_diagnostics(cols)
        meta = ext.run_meta

        models_col = cols["model_number"]
        pinned_vals: dict[str, float | None] = {}
        for name in obs_names:
            val = ext.values[name].value
            pinned_vals[name] = val
            obs_series[name].append(val)

        for key, val in diags.items():
            diag_series.setdefault(key, []).append(
                val if math.isfinite(val) else None
            )

        wait4_kib = int(meta.get("wait4_peak_rss_kib", 0))
        members.append(
            {
                "mesh": float(mesh),
                "models": int(models_col[-1]),
                "first_model": int(models_col[0]),
                "last_model": int(models_col[-1]),
                "rows": len(models_col),
                "steps": int(meta.get("steps", len(models_col))),
                "retries": int(meta.get("retries", 0)),
                "termination_code": ext.termination_code or "",
                "wall_s": float(meta.get("wall_s", math.nan)),
                "wait4_peak_rss_kib": wait4_kib,
                "wait4_peak_rss_gib": wait4_kib / (1024.0 * 1024.0),
                "trace_peak_rss_gb": meta.get("trace_peak_rss_gb"),
                "last_star_age_raw": raw_last.get("star_age", ""),
                "last_log_L_raw": raw_last.get("log_L", ""),
                "last_star_age": float(cols["star_age"][-1]),
                "last_log_L": float(cols["log_L"][-1]),
                "pinned": pinned_vals,
                "windowed": diags,
            }
        )

    raw_note = tomllib.loads(note.path.read_text(encoding="utf-8"))
    mesa_release = str(raw_note.get("mesa_release", ""))
    return {
        "schema": "spyres-resolution-ladder/1",
        "suite": win.suite,
        "case": win.case,
        "window": window_id,
        "note_sha256": note.spec_sha256,
        "mesa_release": mesa_release,
        "frozen_engine_commit": frozen_engine_commit,
        "numerics_mode": numerics_mode,
        "write_profiles": write_profiles,
        "shared_prestart_photo": shared_prestart_photo,
        "n_meshes": len(members),
        "controls": dict(controls),
        "members": members,
        "pinned_summary": {k: _stats(v) for k, v in obs_series.items()},
        "windowed_summary": {k: _stats(v) for k, v in diag_series.items()},
    }


def _toml_val(val: Any) -> str:
    """Format a scalar Python value for TOML output."""
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        return repr(val)
    if isinstance(val, str):
        return json.dumps(val)
    raise TypeError(f"unsupported TOML value type: {type(val).__name__}")


def render_summary_toml(summary: Mapping[str, Any]) -> str:
    """Render a ladder summary dictionary as clean TOML."""
    lines: list[str] = [
        "# Script-generated frozen-engine resolution ladder summary.",
        "# Regenerate via: python -m spyres.lab.drift.ladder summarize ...",
    ]
    top_keys = (
        "schema",
        "suite",
        "case",
        "window",
        "note_sha256",
        "mesa_release",
        "frozen_engine_commit",
        "numerics_mode",
        "write_profiles",
        "shared_prestart_photo",
        "n_meshes",
    )
    for key in top_keys:
        lines.append(f"{key} = {_toml_val(summary[key])}")

    lines.append("")
    lines.append("[controls]")
    for k, v in sorted(summary["controls"].items()):
        lines.append(f"{k} = {_toml_val(v)}")

    for section in ("pinned_summary", "windowed_summary"):
        lines.append("")
        lines.append(f"[{section}]")
        for name, stats in summary[section].items():
            inner = ", ".join(f"{k} = {_toml_val(v)}" for k, v in stats.items())
            lines.append(f"{name} = {{ {inner} }}")

    for member in summary["members"]:
        lines.append("")
        lines.append("[[members]]")
        for key in (
            "mesh",
            "models",
            "first_model",
            "last_model",
            "rows",
            "steps",
            "retries",
            "termination_code",
            "wall_s",
            "wait4_peak_rss_kib",
            "wait4_peak_rss_gib",
            "trace_peak_rss_gb",
            "last_star_age_raw",
            "last_log_L_raw",
            "last_star_age",
            "last_log_L",
        ):
            val = member.get(key)
            if val is not None:
                lines.append(f"{key} = {_toml_val(val)}")
        lines.append("[members.pinned]")
        for k, v in member["pinned"].items():
            if v is not None:
                lines.append(f"{k} = {_toml_val(v)}")
        lines.append("[members.windowed]")
        for k, v in member["windowed"].items():
            lines.append(f"{k} = {_toml_val(v)}")

    return "\n".join(lines) + "\n"


def _parse_controls(items: Sequence[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"control must be KEY=VALUE, got {item!r}")
        key, val = item.split("=", 1)
        out[key.strip()] = val.strip()
    return out


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m spyres.lab.drift.ladder",
        description="Run and summarize frozen MESA resolution ladders.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="Run one or more meshes serially.")
    run_p.add_argument("--suite", default="star")
    run_p.add_argument("--case", default="1.3M_ms_high_Z")
    run_p.add_argument("--inlist", default="inlist_1.3M_ms_high_Z")
    run_p.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    run_p.add_argument("--frozen-src", type=pathlib.Path, required=True)
    run_p.add_argument("--out-root", type=pathlib.Path, required=True)
    run_p.add_argument("--photo", type=pathlib.Path, default=None)
    run_p.add_argument(
        "--shared-prestart-photo",
        default="x009 (model 9, default mesh_delta_coeff=1.0)",
    )
    run_p.add_argument(
        "--meshes",
        type=float,
        nargs="+",
        default=list(DEFAULT_MESHES),
    )
    run_p.add_argument(
        "--control",
        action="append",
        default=[],
        help="Extra &controls override as KEY=VALUE (repeatable).",
    )
    run_p.add_argument("--numerics-mode", default="strict")
    run_p.add_argument("--timeout-sec", type=int, default=3600)
    run_p.add_argument("--skip-existing", action="store_true")

    sum_p = sub.add_parser(
        "summarize", help="Extract observables and write TOML summary."
    )
    sum_p.add_argument("--note", type=pathlib.Path, required=True)
    sum_p.add_argument("--window", default="main")
    sum_p.add_argument("--out-root", type=pathlib.Path, required=True)
    sum_p.add_argument("--out-toml", type=pathlib.Path, required=True)
    sum_p.add_argument("--frozen-src", type=pathlib.Path, required=True)
    sum_p.add_argument(
        "--meshes",
        type=float,
        nargs="+",
        default=list(DEFAULT_MESHES),
    )
    sum_p.add_argument(
        "--control",
        action="append",
        default=[],
        help="Recorded &controls override as KEY=VALUE (repeatable).",
    )
    sum_p.add_argument(
        "--shared-prestart-photo",
        default="x009 (model 9, default mesh_delta_coeff=1.0)",
    )
    sum_p.add_argument("--numerics-mode", default="strict")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running and summarizing resolution ladders."""
    args = _build_parser().parse_args(argv)
    controls = _parse_controls(args.control)
    if args.cmd == "run":
        args.out_root.mkdir(parents=True, exist_ok=True)
        py_exe = pathlib.Path(sys.executable)
        for mesh in args.meshes:
            rec = run_one_mesh(
                mesh=mesh,
                suite=args.suite,
                case=args.case,
                inlist_rel=args.inlist,
                base_controls=controls,
                src_mesa_dir=args.mesa_dir,
                frozen_src=args.frozen_src,
                out_root=args.out_root,
                photo_path=args.photo,
                python_exe=py_exe,
                numerics_mode=args.numerics_mode,
                timeout_sec=args.timeout_sec,
                shared_prestart_note=args.shared_prestart_photo,
                skip_existing=bool(args.skip_existing),
            )
            gib = rec.wait4_peak_rss_kib / (1024.0 * 1024.0)
            print(
                f"mesh={format_mesh_tag(mesh)} exit={rec.exit_code} "
                f"steps={rec.steps} term={rec.termination_code} "
                f"wall_s={rec.wall_s:.2f} wait4_rss_gib={gib:.2f} "
                f"trace_rss_gb={rec.trace_peak_rss_gb}",
                flush=True,
            )
            if rec.exit_code != 0:
                return rec.exit_code
        return 0

    note = _spec.load_note(args.note)
    run_dirs = [
        (float(m), args.out_root / f"run_m{format_mesh_tag(m)}")
        for m in args.meshes
    ]
    summary = summarize_runs(
        note=note,
        window_id=args.window,
        run_dirs=run_dirs,
        controls=controls,
        shared_prestart_photo=args.shared_prestart_photo,
        frozen_engine_commit=_git_head(args.frozen_src),
        numerics_mode=args.numerics_mode,
        write_profiles=False,
    )
    args.out_toml.parent.mkdir(parents=True, exist_ok=True)
    args.out_toml.write_text(render_summary_toml(summary), encoding="utf-8")
    print(f"wrote {args.out_toml}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
