#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate the inputs of the ``mesa-overlay`` workflow and plan its jobs.

The workflow builds MESA 26.4.1 with the MESA SDK on a hosted runner and runs
upstream test cases against one of two instrumented overlays, the gcov
coverage overlay (``benchmarks/fortran_mesa/coverage/``) or the record/replay
capture overlay (``benchmarks/fortran_mesa/replay/``), or, in ``artifacts``
mode, against the pristine tree to keep every declared output
(``scripts/mesa_reference/capture_mesa_artifacts.py``, ``#1024``). Its
free-text inputs reach this script only through environment variables, never
through shell interpolation.

``plan``
    Reads ``MODE``, ``CASES``, ``BUILD_RUN_ID``, ``TIMEOUT_SEC``,
    ``MAX_RSS_GB``, ``MODELS``, ``FIRST_MODEL``, ``WINDOW_MODELS``,
    ``ZONES``, ``FAMILIES`` and ``PROBES`` from the environment, validates
    them, and appends the job matrix, the capture options and the build
    decision to the file named by ``--github-output``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import sys
import tomllib
from collections.abc import Mapping

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from case_run_inputs import (
    InputError,
    manifest_keys,
    parse_cases,
)

MODES = ("build", "gcov", "capture", "artifacts")
# Time added to a case's run limit for the build download, the overlay
# build of a capture run, the data unpacking and the uploads (minutes;
# measured about 7 minutes before a gcov run starts on a hosted runner).
HEADROOM_MIN = 25
# One hosted job runs at most 360 minutes; keep 5 of them spare.
MAX_JOB_MIN = 355
MAX_TIMEOUT_SEC = (MAX_JOB_MIN - HEADROOM_MIN) * 60
# run_gcov_cases.py defaults: --timeout-sec 1800, --timeout-mult 6,
# --max-timeout-sec 14400 (the local census used these).
GCOV_BASE_TIMEOUT_SEC = 1800
GCOV_TIMEOUT_MULT = 6.0
GCOV_MAX_TIMEOUT_SEC = 14400
# Per-case memory cap of a gcov run (GiB); the local census passed
# --max-rss-gb 8 to every case, and a hosted runner has 16 GiB.
GCOV_DEFAULT_RSS_GB = 8.0
GCOV_MAX_RSS_GB = 14.0
# run_capture.py default --timeout-sec.
CAPTURE_TIMEOUT_SEC = 1800
# artifacts mode: the gcov rule (max(1800, 6 x MESA wall time)) capped by the
# job limit instead of 14400 s; a hosted runner ran the slowest case,
# star/20M_z2m2_high_rotation, in 15581 s under gcov.
ARTIFACTS_TIMEOUT_MULT = 6.0
MAX_MODELS = 1000
_RUN_ID_RE = re.compile(r"[1-9][0-9]{0,19}")
_ZONES_RE = re.compile(r"[0-9]+(-[0-9]+)?(,[0-9]+(-[0-9]+)?)*")
_FAMILIES_RE = re.compile(r"[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*")
_PROBES_RE = re.compile(r"benchmarks/fortran_mesa/replay/[A-Za-z0-9_.-]+\.toml")


def mesa_wall_table(root: pathlib.Path) -> dict[tuple[str, str], float]:
    """Returns MESA 26.4.1 wall times in seconds (``s``) per case.

    Reads ``mesa_wall_sec`` of ``case_timings.toml`` as
    ``run_gcov_cases.load_timings`` does (positive values only).

    Args:
        root: Repository root.
    """
    path = root / "benchmarks" / "history_harness" / "case_timings.toml"
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    out: dict[tuple[str, str], float] = {}
    for entry in data.get("cases", ()):
        wall = entry.get("mesa_wall_sec")
        if isinstance(wall, (int, float)) and wall > 0:
            out[(str(entry["suite"]), str(entry["case"]))] = float(wall)
    return out


def manifest_data_bundles(
    root: pathlib.Path,
) -> dict[tuple[str, str], list[str]]:
    """Returns the on-demand data bundles each manifest case declares.

    Args:
        root: Repository root.
    """
    path = root / "benchmarks" / "history_harness" / "case_manifest.toml"
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return {
        (str(c["suite"]), str(c["case"])): [
            str(b) for b in c.get("data_bundles", ())
        ]
        for c in data["cases"]
    }


def gcov_timeout(wall: float | None, override: int | None) -> int:
    """Returns the per-case limit ``run_gcov_cases.py`` would apply (s).

    Args:
        wall: MESA wall time of the case in seconds, if measured.
        override: Explicit limit in seconds, which replaces the rule.
    """
    if override is not None:
        return override
    eff = GCOV_BASE_TIMEOUT_SEC
    if wall is not None:
        eff = max(eff, int(GCOV_TIMEOUT_MULT * wall))
    return min(GCOV_MAX_TIMEOUT_SEC, eff)


def artifacts_timeout(wall: float | None, override: int | None) -> int:
    """Returns the per-case limit of an ``artifacts`` run (s).

    Args:
        wall: MESA wall time of the case in seconds, if measured.
        override: Explicit limit in seconds, which replaces the rule.
    """
    if override is not None:
        return override
    eff = GCOV_BASE_TIMEOUT_SEC
    if wall is not None:
        eff = max(eff, int(ARTIFACTS_TIMEOUT_MULT * wall))
    return min(MAX_TIMEOUT_SEC, eff)


def gcov_rss_gb(env: Mapping[str, str]) -> float:
    """Returns the validated ``--max-rss-gb`` of a gcov or artifacts run (GiB).

    Args:
        env: Workflow inputs (``MAX_RSS_GB``, empty for the default).

    Raises:
        InputError: On a value that is not a number in 0.5..14.
    """
    raw = env.get("MAX_RSS_GB", "").strip()
    if not raw:
        return GCOV_DEFAULT_RSS_GB
    try:
        val = float(raw)
    except ValueError as exc:
        raise InputError(f"bad max_rss_gb: {raw!r}") from exc
    if not (math.isfinite(val) and 0.5 <= val <= GCOV_MAX_RSS_GB):
        raise InputError(f"max_rss_gb must be in 0.5..{GCOV_MAX_RSS_GB}")
    return val


def capture_refusal(suite: str, case: str) -> str | None:
    """Returns why a case cannot run in capture mode here, or ``None``.

    ``scripts/mesa_reference/run_mesa_case_26_4_1.sh`` links the pulse-tap
    objects for ``astero`` cases and for ``gyre_in_mesa_*`` and ``rsp_gyre``;
    the workflow does not build them, so those cases would fail to link.

    Args:
        suite: ``star``, ``binary`` or ``astero``.
        case: Case name.
    """
    if (
        suite == "astero"
        or case.startswith("gyre_in_mesa_")
        or case == "rsp_gyre"
    ):
        return (
            f"{suite}/{case} links the pulse-tap objects, which this "
            "workflow does not build"
        )
    return None


def _optional_int(env: Mapping[str, str], key: str, lo: int) -> int | None:
    raw = env.get(key, "").strip()
    if not raw:
        return None
    try:
        val = int(raw)
    except ValueError as exc:
        raise InputError(f"{key.lower()} is not an integer: {raw!r}") from exc
    if not lo <= val <= MAX_MODELS * 1000:
        raise InputError(f"{key.lower()} out of range: {val}")
    return val


def capture_options(env: Mapping[str, str], root: pathlib.Path) -> str:
    """Validates the capture options; returns them as a JSON list.

    Args:
        env: Workflow inputs (``MODELS``, ``FIRST_MODEL``, ``WINDOW_MODELS``,
            ``ZONES``, ``FAMILIES``, ``PROBES``).
        root: Repository root.

    Returns:
        ``run_capture.py`` arguments, as compact JSON.

    Raises:
        InputError: On an invalid option.
    """
    raw_models = env.get("MODELS", "").strip() or "2"
    try:
        models = int(raw_models)
    except ValueError as exc:
        raise InputError(f"models is not an integer: {raw_models!r}") from exc
    if not 1 <= models <= MAX_MODELS:
        raise InputError(f"models must be in 1..{MAX_MODELS}")
    args = ["--models", str(models)]
    first = _optional_int(env, "FIRST_MODEL", 0)
    if first is not None:
        args += ["--first-model", str(first)]
    window = _optional_int(env, "WINDOW_MODELS", 1)
    if window is not None:
        args += ["--window-models", str(window)]
    zones = env.get("ZONES", "").strip()
    if zones:
        if not _ZONES_RE.fullmatch(zones):
            raise InputError(f"bad zones: {zones!r}")
        args += ["--zones", zones]
    families = env.get("FAMILIES", "").strip()
    if families:
        if not _FAMILIES_RE.fullmatch(families):
            raise InputError(f"bad families: {families!r}")
        args += ["--families", families]
    probes = env.get("PROBES", "").strip()
    if probes:
        if not _PROBES_RE.fullmatch(probes) or not (root / probes).is_file():
            raise InputError(
                "probes must name a .toml file in "
                f"benchmarks/fortran_mesa/replay/: {probes!r}"
            )
        args += ["--probes", probes]
    return json.dumps(args, separators=(",", ":"))


def plan(env: Mapping[str, str], root: pathlib.Path) -> dict[str, str]:
    """Validates all inputs and builds the workflow outputs.

    Args:
        env: Workflow inputs (see the module docstring).
        root: Repository root of the checked-out ref.

    Returns:
        Output name to string value: ``build`` (``true`` when this run
        builds MESA), ``build_run_id`` (run holding the build artifacts,
        empty for this run), ``has_cases``, ``matrix`` (JSON),
        ``capture_args`` (JSON list).

    Raises:
        InputError: On an invalid input.
    """
    mode = env.get("MODE", "")
    if mode not in MODES:
        raise InputError(f"mode must be one of {MODES}, got {mode!r}")
    run_id = env.get("BUILD_RUN_ID", "").strip()
    if run_id and not _RUN_ID_RE.fullmatch(run_id):
        raise InputError(f"build_run_id is not a run id: {run_id!r}")
    raw_cases = env.get("CASES", "").strip()
    if mode == "build":
        if raw_cases:
            raise InputError("mode=build takes no cases")
        if run_id:
            raise InputError("mode=build cannot reuse build_run_id")
        return {
            "build": "true",
            "build_run_id": "",
            "has_cases": "false",
            "matrix": json.dumps({"include": []}),
            "capture_args": "[]",
        }
    cases = parse_cases(raw_cases, manifest_keys(root))
    raw_timeout = env.get("TIMEOUT_SEC", "").strip()
    try:
        override = int(raw_timeout) if raw_timeout else None
    except ValueError as exc:
        raise InputError(f"bad timeout_sec: {raw_timeout!r}") from exc
    if override is not None and not 1 <= override <= MAX_TIMEOUT_SEC:
        raise InputError(f"timeout_sec must be in 1..{MAX_TIMEOUT_SEC}")
    rss_gb = gcov_rss_gb(env)
    capture_args = "[]"
    if mode == "capture":
        refused = [r for s, c in cases if (r := capture_refusal(s, c))]
        if refused:
            raise InputError("; ".join(refused))
        capture_args = capture_options(env, root)
    walls = mesa_wall_table(root)
    bundles = manifest_data_bundles(root)
    include = []
    for suite, case in cases:
        if mode == "gcov":
            timeout = gcov_timeout(walls.get((suite, case)), override)
        elif mode == "artifacts":
            timeout = artifacts_timeout(walls.get((suite, case)), override)
        else:
            timeout = override if override is not None else CAPTURE_TIMEOUT_SEC
        include.append(
            {
                "suite": suite,
                "case": case,
                "id": f"{suite}-{case}",
                "timeout_sec": timeout,
                "job_minutes": min(
                    MAX_JOB_MIN, math.ceil(timeout / 60) + HEADROOM_MIN
                ),
                "data_bundles": " ".join(bundles.get((suite, case), [])),
                "max_rss_gb": rss_gb,
            }
        )
    return {
        "build": "false" if run_id else "true",
        "build_run_id": run_id,
        "has_cases": "true",
        "matrix": json.dumps({"include": include}, separators=(",", ":")),
        "capture_args": capture_args,
    }


def main(argv: list[str] | None = None) -> int:
    """Runs the ``plan`` subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--github-output", type=pathlib.Path, required=True)
    ns = parser.parse_args(argv)
    try:
        outputs = plan(os.environ, pathlib.Path.cwd())
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    with ns.github_output.open("a", encoding="utf-8") as fh:
        for key, val in outputs.items():
            fh.write(f"{key}={val}\n")
    print(json.dumps(outputs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
