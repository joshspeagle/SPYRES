#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate the inputs of the ``case-run`` workflow and resolve step dumps.

The workflow's free-text inputs reach this script only through environment
variables or arguments, never through shell interpolation. Two subcommands:

``plan``
    Reads ``CASES``, ``MODE``, ``WINDOW``, ``TIMEOUT_SEC``, ``MAX_RSS_GB``,
    ``RESPECT_INTERVALS``, ``COMPARE_ARTIFACTS`` and ``ARTIFACTS_RUN_ID``
    from the environment, validates them against the case manifest, and
    appends the job matrix, the per-job timeout and the artifact comparison
    settings to the file named by ``--github-output``.

``dump``
    Prints the path of the MESA step dump that ``spyres trace --compare``
    should read for one case, from the ``mesa_stepdumps`` bundle or, with a
    window, from the ``mesa_stepdump_windows`` bundle.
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
from collections.abc import Iterable, Mapping

MAX_CASES = 16
MODES = ("harness", "trace", "compare", "determinism")
# determinism mode: most 1-thread/4-thread pairs one job may run.
MAX_REPEAT = 50
# Time added to the case budget for the build artifact download, the data
# fetch and the post-step uploads (CLAUDE.md: at least 45 minutes headroom).
HEADROOM_MIN = 45
# One hosted job runs at most 360 minutes; keep 5 of them spare, as
# mesa-overlay.yml does (scripts/ci/mesa_overlay_inputs.py).
MAX_JOB_MIN = 355
# The longest case keeps the headroom mesa-overlay.yml keeps (25 minutes),
# so both workflows give one case up to 19800 s; shorter cases keep the full
# 45 minutes.
MIN_HEADROOM_MIN = 25
MAX_TIMEOUT_SEC = (MAX_JOB_MIN - MIN_HEADROOM_MIN) * 60
MAX_RSS_LIMIT_GB = 14.0
WINDOWS_BUNDLE = "mesa_stepdump_windows"
ARTIFACTS_BUNDLE = "mesa_artifacts"
_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+-]*")
_RUN_ID_RE = re.compile(r"[1-9][0-9]{0,19}")
_WINDOW_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
# <case>_s<stage>_k<occurrence>_m<first model>_n<models>; the case name may
# itself contain underscores, so the four trailing fields anchor the match.
_WINDOW_FIELDS_RE = re.compile(r"_s(\d+)_k(\d+)_m(\d+)_n(\d+)")


class InputError(ValueError):
    """Raised when a workflow input is invalid."""


def manifest_keys(root: pathlib.Path) -> set[tuple[str, str]]:
    """Returns the ``(suite, case)`` pairs of the case manifest.

    Args:
        root: Repository root.
    """
    path = root / "benchmarks" / "history_harness" / "case_manifest.toml"
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return {(str(c["suite"]), str(c["case"])) for c in data["cases"]}


def case_budget_table(root: pathlib.Path) -> dict[tuple[str, str], int]:
    """Returns the generated per-case budgets in seconds (``s``).

    Args:
        root: Repository root.

    Raises:
        InputError: If a budget exceeds what one hosted job holds.
    """
    path = root / "benchmarks" / "history_harness" / "case_budgets.toml"
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    out = {
        (str(c["suite"]), str(c["case"])): int(c["budget_sec"])
        for c in data["cases"]
    }
    too_long = sorted(k for k, v in out.items() if v > MAX_TIMEOUT_SEC)
    if too_long:
        raise InputError(f"budgets beyond one hosted job: {too_long}")
    return out


def declared_bundles(root: pathlib.Path) -> set[str]:
    """Returns the bundle names declared in ``bundles.toml``.

    Args:
        root: Repository root.
    """
    path = root / "src" / "spyres" / "data" / "bundles.toml"
    with path.open("rb") as fh:
        data = tomllib.load(fh)
    return {str(b["name"]) for b in data["bundles"]}


def parse_cases(
    raw: str, known: Iterable[tuple[str, str]]
) -> list[tuple[str, str]]:
    """Validates a space-separated ``suite/case`` list.

    Args:
        raw: The ``cases`` input.
        known: ``(suite, case)`` pairs of the case manifest.

    Returns:
        The cases in input order, without duplicates.

    Raises:
        InputError: On an empty list, more than ``MAX_CASES`` cases, a
            malformed token or a case absent from the manifest.
    """
    known_set = set(known)
    tokens = raw.split()
    if not tokens:
        raise InputError("cases is empty")
    out: list[tuple[str, str]] = []
    for tok in tokens:
        suite, sep, case = tok.partition("/")
        if (
            not sep
            or not _NAME_RE.fullmatch(suite)
            or not _NAME_RE.fullmatch(case)
        ):
            raise InputError(f"not a suite/case token: {tok!r}")
        if (suite, case) not in known_set:
            raise InputError(f"{tok!r} is not in the case manifest")
        if (suite, case) not in out:
            out.append((suite, case))
    if len(out) > MAX_CASES:
        raise InputError(f"{len(out)} cases requested, at most {MAX_CASES}")
    return out


def plan(env: Mapping[str, str], root: pathlib.Path) -> dict[str, str]:
    """Validates all inputs and builds the workflow outputs.

    Args:
        env: Mapping with ``CASES``, ``MODE``, ``WINDOW``, ``TIMEOUT_SEC``
            (empty: the per-case budget of ``case_budgets.toml``),
            ``MAX_RSS_GB``, and optional ``RESPECT_INTERVALS``,
            ``COMPARE_ARTIFACTS`` (``true`` keeps every declared output and
            compares it byte for byte, ``#1024``, ``#1735``; defaults to
            ``true`` in ``harness`` mode and is ignored in other modes) and
            ``ARTIFACTS_RUN_ID`` (optional ``mesa-overlay`` ``artifacts`` run
            holding the MESA outputs; empty uses the ``mesa_artifacts`` release
            bundle, non-empty overrides it; allowed only in ``harness`` mode
            with ``COMPARE_ARTIFACTS`` enabled), and ``REPEAT`` (determinism
            mode: how many 1-thread/4-thread pairs to run; each pair is
            budgeted at twice the case timeout).
        root: Repository root of the checked-out ref.

    Returns:
        Output name to string value: ``matrix`` (JSON), ``job_minutes``,
        ``compare_artifacts`` (``true`` or ``false``),
        ``artifacts_run_id``.

    Raises:
        InputError: On an invalid input.
    """
    cases = parse_cases(env.get("CASES", ""), manifest_keys(root))
    mode = env.get("MODE", "")
    if mode not in MODES:
        raise InputError(f"mode must be one of {MODES}, got {mode!r}")
    window = env.get("WINDOW", "").strip()
    if window:
        if mode != "compare":
            raise InputError("window applies to mode=compare only")
        if not _WINDOW_RE.fullmatch(window):
            raise InputError(f"bad window id: {window!r}")
        if WINDOWS_BUNDLE not in declared_bundles(root):
            raise InputError(
                f"window given, but the {WINDOWS_BUNDLE} bundle is not "
                "declared on this ref"
            )
    raw_timeout = env.get("TIMEOUT_SEC", "").strip()
    try:
        override = int(raw_timeout) if raw_timeout else None
        rss = float(env.get("MAX_RSS_GB", ""))
    except ValueError as exc:
        raise InputError(f"bad number: {exc}") from exc
    if override is not None and not 1 <= override <= MAX_TIMEOUT_SEC:
        raise InputError(f"timeout_sec must be in 1..{MAX_TIMEOUT_SEC}")
    if not (math.isfinite(rss) and 0.5 <= rss <= MAX_RSS_LIMIT_GB):
        raise InputError(f"max_rss_gb must be in 0.5..{MAX_RSS_LIMIT_GB}")
    raw_ri = env.get("RESPECT_INTERVALS", "").strip().lower()
    if raw_ri not in ("", "true", "false"):
        raise InputError(f"bad respect_intervals: {raw_ri!r}")
    raw_ca = env.get("COMPARE_ARTIFACTS", "").strip().lower()
    if raw_ca not in ("", "true", "false"):
        raise InputError(f"bad compare_artifacts: {raw_ca!r}")
    raw_pr = env.get("PHOTO_RESTART_CHECK", "").strip().lower()
    if raw_pr not in ("", "true", "false"):
        raise InputError(f"bad photo_restart_check: {raw_pr!r}")
    photo_restart_check = raw_pr == "true"
    raw_vc = env.get("VIA_CONFIG", "").strip().lower()
    if raw_vc not in ("", "true", "false"):
        raise InputError(f"bad via_config: {raw_vc!r}")
    via_config = raw_vc == "true"
    raw_rx = env.get("RUST_EXTRAS", "").strip().lower()
    if raw_rx not in ("", "true", "false"):
        raise InputError(f"bad rust_extras: {raw_rx!r}")
    rust_extras = raw_rx == "true"
    raw_sr = env.get("SPYRES_RUN", "").strip().lower()
    if raw_sr not in ("", "true", "false"):
        raise InputError(f"bad spyres_run: {raw_sr!r}")
    spyres_run = raw_sr == "true"
    run_id = env.get("ARTIFACTS_RUN_ID", "").strip()
    if mode != "harness":
        if run_id:
            raise InputError("artifacts_run_id applies to mode=harness only")
        if photo_restart_check:
            raise InputError("photo_restart_check applies to mode=harness only")
        if via_config:
            raise InputError("via_config applies to mode=harness only")
        if rust_extras:
            raise InputError("rust_extras applies to mode=harness only")
        if spyres_run:
            raise InputError("spyres_run applies to mode=harness only")
        compare_artifacts = False
    else:
        if sum((via_config, rust_extras, spyres_run)) > 1:
            raise InputError(
                "via_config, rust_extras, and spyres_run cannot be combined"
            )
        compare_artifacts = raw_ca != "false"
        if compare_artifacts or photo_restart_check:
            if run_id:
                if not _RUN_ID_RE.fullmatch(run_id):
                    raise InputError(f"bad artifacts_run_id: {run_id!r}")
            elif ARTIFACTS_BUNDLE not in declared_bundles(root):
                need_what = (
                    "compare_artifacts"
                    if compare_artifacts
                    else "photo_restart_check"
                )
                raise InputError(
                    f"{need_what} needs the {ARTIFACTS_BUNDLE} bundle "
                    "or artifacts_run_id, but the bundle is not declared on "
                    "this ref"
                )
        elif run_id:
            raise InputError(
                "artifacts_run_id given without compare_artifacts or "
                "photo_restart_check"
            )
    raw_repeat = env.get("REPEAT", "").strip()
    try:
        repeat = int(raw_repeat) if raw_repeat else 1
    except ValueError as exc:
        raise InputError(f"bad repeat: {raw_repeat!r}") from exc
    if not 1 <= repeat <= MAX_REPEAT:
        raise InputError(f"repeat must be in 1..{MAX_REPEAT}")
    if repeat != 1 and mode != "determinism":
        raise InputError("repeat applies to mode=determinism only")
    # Two evolutions (1 and 4 threads) per repeat.
    runs_per_job = 2 * repeat if mode == "determinism" else 1
    budgets = case_budget_table(root) if override is None else {}
    include: list[dict[str, object]] = []
    max_job_minutes = 0
    for suite, case in cases:
        timeout = (
            override if override is not None else budgets.get((suite, case))
        )
        if timeout is None:
            raise InputError(
                f"{suite}/{case} has no row in case_budgets.toml; give "
                "timeout_sec"
            )
        job_sec = timeout * runs_per_job
        if job_sec > MAX_TIMEOUT_SEC:
            raise InputError(
                f"{suite}/{case}: {runs_per_job} runs of {timeout} s exceed "
                f"the {MAX_TIMEOUT_SEC} s a job may run; lower repeat"
            )
        job_minutes = min(MAX_JOB_MIN, math.ceil(job_sec / 60) + HEADROOM_MIN)
        max_job_minutes = max(max_job_minutes, job_minutes)
        include.append(
            {
                "suite": suite,
                "case": case,
                "id": f"{suite}-{case}",
                "timeout_sec": timeout,
                "job_minutes": job_minutes,
            }
        )
    matrix = {"include": include}
    return {
        "matrix": json.dumps(matrix, separators=(",", ":")),
        "job_minutes": str(max_job_minutes),
        "compare_artifacts": "true" if compare_artifacts else "false",
        "photo_restart_check": "true" if photo_restart_check else "false",
        "via_config": "true" if via_config else "false",
        "rust_extras": "true" if rust_extras else "false",
        "spyres_run": "true" if spyres_run else "false",
        "artifacts_run_id": run_id,
    }


def resolve_dump(
    mesa_dir: pathlib.Path,
    suite: str,
    case: str,
    window: str,
    known: Iterable[tuple[str, str]],
) -> pathlib.Path:
    """Returns the MESA step dump to compare one case with.

    Args:
        mesa_dir: Directory holding the unpacked test bundles.
        suite: ``star``, ``binary`` or ``astero``.
        case: Case name.
        window: Window id, or empty for the first window of the run.
        known: ``(suite, case)`` pairs of the case manifest.

    Raises:
        InputError: If the case is unknown or no dump exists for it.
    """
    if (suite, case) not in set(known):
        raise InputError(f"{suite}/{case} is not in the case manifest")
    if window:
        if not _WINDOW_RE.fullmatch(window):
            raise InputError(f"bad window id: {window!r}")
        path = mesa_dir / WINDOWS_BUNDLE / window / suite / f"{case}.stepdump"
    else:
        path = mesa_dir / "mesa_stepdumps" / suite / f"{case}.stepdump"
    if not path.is_file():
        raise InputError(f"no MESA step dump at {path}")
    return path


def window_trace_args(window: str) -> list[str]:
    """Returns the ``spyres trace`` options that select a window.

    Args:
        window: Window id ``<case>_s<S>_k<K>_m<M>_n<N>`` (stage, occurrence,
            first model, models), or empty for the first window of the run.

    Returns:
        ``--stage S`` when ``S > 1`` and ``--occurrence K`` when ``K > 1``;
        empty for the default window.

    Raises:
        InputError: If a non-empty id has no such fields.
    """
    if not window:
        return []
    found = _WINDOW_FIELDS_RE.search(window)
    if found is None or found.end() != len(window):
        raise InputError(
            f"window id has no _s<S>_k<K>_m<M>_n<N> fields: {window!r}"
        )
    stage, occ = int(found.group(1)), int(found.group(2))
    args: list[str] = []
    if stage > 1:
        args += ["--stage", str(stage)]
    if occ > 1:
        args += ["--occurrence", str(occ)]
    return args


def main(argv: list[str] | None = None) -> int:
    """Runs the ``plan`` or ``dump`` subcommand."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--github-output", type=pathlib.Path, required=True)
    p_dump = sub.add_parser("dump")
    p_dump.add_argument("--suite", required=True)
    p_dump.add_argument("--case", required=True)
    p_dump.add_argument("--window", default="")
    p_dump.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    p_args = sub.add_parser("window-args")
    p_args.add_argument("--window", default="")
    ns = parser.parse_args(argv)
    root = pathlib.Path.cwd()
    try:
        if ns.cmd == "window-args":
            print(" ".join(window_trace_args(ns.window)))
        elif ns.cmd == "plan":
            outputs = plan(os.environ, root)
            with ns.github_output.open("a", encoding="utf-8") as fh:
                for key, val in outputs.items():
                    fh.write(f"{key}={val}\n")
        else:
            path = resolve_dump(
                ns.mesa_dir,
                ns.suite,
                ns.case,
                ns.window,
                manifest_keys(root),
            )
            print(path)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
