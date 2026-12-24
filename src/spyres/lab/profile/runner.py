# SPDX-License-Identifier: GPL-3.0-or-later
"""Profiled runs of the frozen engine, with ledger rows (``I0.5``, ``#2215``).

:func:`profile_run` records one sampling profile of the frozen
``mesa-26.4.1`` engine, measured from outside: the engine runs as a child
process and ``samply`` samples it. Two kinds of run:

- **from the start** (no window): ``samply record`` launches the engine, so
  setup and the step loop are both profiled; ``max_steps`` caps each stage;
- **a model window** (``window = (first, last)``): the engine starts
  unprofiled, and when its history reaches model ``first`` ``samply record
  --pid`` attaches to it; at model ``last`` the profiler is stopped with
  ``SIGINT`` (it then saves the profile) and the engine is stopped. This
  profiles any phase of a long stage without running the profiler before
  it.

Afterwards the profile is symbolicated
(:func:`~spyres.lab.profile.samply.symbolicate`) and folded
(:func:`~spyres.lab.profile.buckets.fold`). A ``run_started`` row is written
before the engine starts and a ``run_finished`` row after the fold
(``spyres-exp-ledger/1``, ``#2212``), under :func:`registration_request`.
"""

from __future__ import annotations

import dataclasses
import json
import os
import pathlib
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from spyres.lab import ledger as lg
from spyres.lab.profile import buckets as bk
from spyres.lab.profile import samply as sp
from spyres.lab.timing.load import LoadSnapshot, probe_load
from spyres.lab.timing.measure import pinned_env
from spyres.lab.timing.outputs import (
    find_histories,
    parse_show_times,
    read_history,
    sum_show_times,
)

#: Experiment id of the standard frozen-engine profile registration.
EXPERIMENT = "lab-profile/mesa-26.4.1"

#: The one arm: the frozen engine.
ARM = "mesa-26.4.1"

#: Environment variable naming the ``samply`` executable.
SAMPLY_ENV = "SPYRES_LAB_SAMPLY"

#: Default sampling rate (Hz); a prime, so sampling does not lock onto a
#: periodic part of the step loop.
DEFAULT_RATE_HZ = 499

#: Unbucketed fraction of step CPU time below which a profile counts as
#: accounted for (``#2215``).
UNBUCKETED_LIMIT = 0.05

_METRICS = (
    ("phase", "phase of the run the profile covers, as stated by the user"),
    ("window", "model window profiled, or null for a run from the start"),
    ("max_steps", "per-stage step cap of a run from the start, or null"),
    ("rate_hz", "sampling rate (Hz)"),
    ("map_sha256", "SHA-256 of the bucket map file"),
    ("samples", "on-CPU samples in the step phase"),
    ("cpu_s", "CPU seconds sampled in the step phase"),
    ("phases", "samples and CPU seconds of setup, steps and teardown"),
    ("threads", "CPU seconds per thread in the step phase"),
    ("buckets", "fraction of step CPU time per bucket"),
    ("bucket_cpu_s", "CPU seconds per bucket in the step phase"),
    ("unbucketed_fraction", "fraction of step CPU time no rule matched"),
    ("anchor_fraction", "fraction of step CPU time assigned by anchors"),
    ("context_fraction", "fraction of step CPU time assigned by context"),
    ("fallback_fraction", "fraction of step CPU time assigned by fallbacks"),
    ("generic_fraction", "fraction of step CPU time assigned by generic"),
    ("top_fallback", "largest fallback- or generic-assigned stacks"),
    ("truncated_fraction", "fraction of step CPU time in truncated stacks"),
    ("top_unbucketed", "largest unbucketed stack signatures"),
    ("show_times", "the engine's show_times bucket self-times (s), if any"),
    ("show_times_profile", "profile fractions summed by show_times row"),
    ("models", "first and last model and rows of the profiled history"),
    ("wall_s", "wall time of the profiled run (s), profiler included"),
    ("exit_code", "engine exit code, or minus the signal number"),
    ("load", "machine-load snapshot taken before the run"),
    ("profile_command", "the profiler command line"),
)


def registration_request() -> dict[str, Any]:
    """Return the standard frozen-engine profile registration request.

    Returns:
        A request for :meth:`spyres.lab.ledger.Ledger.register`.
    """
    return {
        "experiment": EXPERIMENT,
        "hypothesis": (
            "The component buckets of the symbol-to-component map account "
            "for the sampled step-loop CPU time of the frozen mesa-26.4.1 "
            "engine: on every v0.3.0 canary less than 5% of it is "
            "unbucketed."
        ),
        "arms": [
            {
                "name": ARM,
                "description": (
                    "the frozen engine run as a child process and sampled "
                    "by samply; case, window and rate are in each recipe"
                ),
            }
        ],
        "metrics": [{"name": n, "description": d} for n, d in _METRICS],
        "kill_criterion": (
            "An unbucketed fraction of 5% or more on a canary: its bucket "
            "fractions are not used to rank components until the map "
            "covers the missing stacks."
        ),
        "author": "spyres.lab.profile",
    }


def ensure_registered(ledger: lg.Ledger) -> str:
    """Return the standard registration's hash, registering it if absent.

    Raises:
        LedgerError: If the ledger holds an altered registration of
            :data:`EXPERIMENT` or one with other arms or metrics.
    """
    want = registration_request()
    for _, row in lg.parse_lines(ledger.read_text()):
        if (
            isinstance(row, dict)
            and row["kind"] == "registration"
            and row["experiment"] == EXPERIMENT
        ):
            if (
                lg.registration_hash(row) != row["hash"]
                or row["arms"] != want["arms"]
                or row["metrics"] != want["metrics"]
            ):
                raise lg.LedgerError(
                    f"the ledger's registration of `{EXPERIMENT}` differs "
                    "from the standard one; use a fresh ledger"
                )
            return str(row["hash"])
    return ledger.register(want)


@dataclasses.dataclass(frozen=True)
class ProfileSpec:
    """One profiled run.

    Attributes:
        suite: ``star``, ``binary`` or ``astero``.
        case: Case name or directory.
        out_root: Directory receiving one directory per run.
        engine_cmd: Engine command; ``<suite> <case> --out <dir>`` and the
            options below are appended.
        samply: The ``samply`` executable.
        map_path: Bucket map.
        phase: Free-text name of the phase covered (recorded as given).
        rate_hz: Sampling rate (Hz).
        numerics_mode: ``strict`` or ``fast``; None for the engine default.
        max_steps: Per-stage step cap of a run from the start, or None.
        window: ``(first, last)`` model window, or None.
        threads: Thread count every thread variable is pinned to.
        nice: Niceness added to the engine (and profiler) process.
        timeout_s: Wall limit (s), or None. A run from the start gets
            ``SIGINT`` at the limit, so the profile is still saved.
        poll_s: History polling period of a window run (s).
        extra_args: Further engine arguments, appended last.
    """

    suite: str
    case: str
    out_root: pathlib.Path
    engine_cmd: tuple[str, ...]
    samply: str = "samply"
    map_path: pathlib.Path = bk.DEFAULT_MAP
    phase: str = ""
    rate_hz: int = DEFAULT_RATE_HZ
    numerics_mode: str | None = "strict"
    max_steps: int | None = None
    window: tuple[int, int] | None = None
    threads: int = 1
    nice: int = 10
    timeout_s: float | None = None
    poll_s: float = 1.0
    extra_args: tuple[str, ...] = ()

    def engine_argv(self, out_dir: pathlib.Path) -> list[str]:
        """Return the engine command line for one run into ``out_dir``."""
        argv = [*self.engine_cmd, self.suite, self.case, "--out", str(out_dir)]
        if self.numerics_mode is not None:
            argv += ["--numerics-mode", self.numerics_mode]
        if self.max_steps is not None:
            argv += ["--max-steps", str(self.max_steps)]
        return [*argv, *self.extra_args]

    def recipe(self) -> dict[str, Any]:
        """Return the run settings recorded in the ``run_started`` row."""
        return {
            "engine": ARM,
            "suite": self.suite,
            "case": self.case,
            "phase": self.phase,
            "rate_hz": self.rate_hz,
            "numerics_mode": self.numerics_mode,
            "max_steps": self.max_steps,
            "window": None if self.window is None else list(self.window),
            "threads": self.threads,
            "timeout_s": self.timeout_s,
            "engine_cmd": list(self.engine_cmd),
            "extra_args": list(self.extra_args),
            "map": self.map_path.name,
        }


def history_path(out_dir: pathlib.Path, suite: str) -> pathlib.Path | None:
    """Return the history file whose model numbers bound a window.

    ``binary_history.data`` for a binary run, else the primary star
    history (``LOGS/history.data`` first).
    """
    found = find_histories(out_dir)
    if suite == "binary":
        found = [p for p in found if p.name == "binary_history.data"]
    return found[0] if found else None


def latest_model(path: pathlib.Path) -> int | None:
    """Return the ``model_number`` of the last fully written history row.

    Args:
        path: A MESA history file that may still be growing.

    Returns:
        The model number, or None before the first data row.
    """
    try:
        with path.open("rb") as fh:
            head = [fh.readline() for _ in range(6)]
            if len(head) < 6 or not head[5].endswith(b"\n"):
                return None
            names = head[5].split()
            if b"model_number" not in names:
                return None
            col = names.index(b"model_number")
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            fh.seek(max(0, size - 65536))
            tail = fh.read()
    except OSError:
        return None
    lines = tail.split(b"\n")[:-1]  # the last piece is incomplete or empty
    for line in reversed(lines):
        tokens = line.split()
        if len(tokens) == len(names):
            try:
                return int(float(tokens[col].replace(b"D", b"E")))
            except ValueError:
                return None
    return None


def window_totals(
    path: pathlib.Path, window: tuple[int, int] | None
) -> dict[str, Any]:
    """Total the work columns of history rows inside a model window.

    Args:
        path: The history file.
        window: ``(first, last)``, inclusive; None takes every row.

    Returns:
        ``rows``, ``first_model``, ``last_model`` and, when the columns
        exist, ``iterations`` and ``zone_iterations`` over those rows.
    """
    names, rows = read_history(path)
    col = {n: i for i, n in enumerate(names)}
    if "model_number" not in col:
        return {"rows": len(rows), "first_model": None, "last_model": None}

    def num(row: list[str], name: str) -> float:
        return float(row[col[name]].replace("D", "E").replace("d", "e"))

    if window is not None:
        rows = [
            r for r in rows if window[0] <= num(r, "model_number") <= window[1]
        ]
    out: dict[str, Any] = {
        "rows": len(rows),
        "first_model": int(num(rows[0], "model_number")) if rows else None,
        "last_model": int(num(rows[-1], "model_number")) if rows else None,
    }
    if "num_iters" in col:
        out["iterations"] = int(sum(num(r, "num_iters") for r in rows))
        if "num_zones" in col:
            out["zone_iterations"] = int(
                sum(num(r, "num_zones") * num(r, "num_iters") for r in rows)
            )
    return out


def _tree(root: int, proc: pathlib.Path = pathlib.Path("/proc")) -> list[int]:
    """Return ``root`` and its descendants."""
    parent: dict[int, int] = {}
    for d in proc.iterdir():
        if not d.name.isdigit():
            continue
        try:
            stat = (d / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2 :].split()
        parent[int(d.name)] = int(fields[1])
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo.extend(c for c, p in parent.items() if p == pid)
    return out


def busiest_process(
    root: int, proc: pathlib.Path = pathlib.Path("/proc")
) -> int:
    """Return the process of ``root``'s tree that has used the most CPU.

    The engine command may be a wrapper (``nice``, a launcher script); the
    profiler attaches to the process doing the work.
    """
    best, best_ticks = root, -1
    for pid in _tree(root, proc):
        try:
            stat = (proc / str(pid) / "stat").read_text()
        except OSError:
            continue
        fields = stat[stat.rfind(")") + 2 :].split()
        ticks = int(fields[11]) + int(fields[12])
        if ticks > best_ticks:
            best, best_ticks = pid, ticks
    return best


def _stop(proc: subprocess.Popen[bytes], sig: int, grace_s: float) -> None:
    """Send ``sig`` to ``proc``'s process group, then kill after a grace."""
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, sig)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=grace_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()


def _launch(
    argv: Sequence[str], env: Mapping[str, str], out_dir: pathlib.Path
) -> subprocess.Popen[bytes]:
    with (
        (out_dir / "stdout.txt").open("wb") as out,
        (out_dir / "stderr.txt").open("wb") as err,
    ):
        return subprocess.Popen(
            list(argv),
            env=dict(env),
            cwd=out_dir,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )


def _run_from_start(
    spec: ProfileSpec, out_dir: pathlib.Path, env: Mapping[str, str]
) -> tuple[int, list[str], bool]:
    profile = out_dir / "profile.json.gz"
    argv = [
        "nice", "-n", str(spec.nice),
        spec.samply, "record", "--save-only",
        "--rate", str(spec.rate_hz), "-o", str(profile),
        "--", *spec.engine_argv(out_dir),
    ]  # fmt: skip
    proc = _launch(argv, env, out_dir)
    try:
        return proc.wait(timeout=spec.timeout_s), argv, False
    except subprocess.TimeoutExpired:
        # SIGINT lets the engine stop and samply save what it recorded.
        _stop(proc, signal.SIGINT, 120.0)
        return proc.returncode, argv, True


def _run_window(
    spec: ProfileSpec,
    out_dir: pathlib.Path,
    env: Mapping[str, str],
    clock: Callable[[], float] = time.monotonic,
) -> tuple[int, list[str], str | None]:
    assert spec.window is not None
    first, last = spec.window
    engine = ["nice", "-n", str(spec.nice), *spec.engine_argv(out_dir)]
    proc = _launch(engine, env, out_dir)
    deadline = None if spec.timeout_s is None else clock() + spec.timeout_s
    recorder: subprocess.Popen[bytes] | None = None
    argv: list[str] = []
    problem: str | None = None
    try:
        while True:
            if proc.poll() is not None:
                problem = (
                    f"the engine exited (code {proc.returncode}) before "
                    f"model {first if recorder is None else last}"
                )
                break
            if deadline is not None and clock() > deadline:
                problem = "timeout"
                break
            hist = history_path(out_dir, spec.suite)
            model = None if hist is None else latest_model(hist)
            if recorder is None and model is not None and model >= first:
                pid = busiest_process(proc.pid)
                argv = [
                    spec.samply, "record", "--save-only",
                    "--rate", str(spec.rate_hz),
                    "-o", str(out_dir / "profile.json.gz"),
                    "--pid", str(pid),
                ]  # fmt: skip
                with (out_dir / "samply.txt").open("wb") as log:
                    recorder = subprocess.Popen(
                        argv, stdout=log, stderr=log, start_new_session=True
                    )
            if recorder is not None and model is not None and model >= last:
                break
            time.sleep(spec.poll_s)
    finally:
        if recorder is not None:
            _stop(recorder, signal.SIGINT, 300.0)
        _stop(proc, signal.SIGTERM, 30.0)
    rc = proc.returncode
    if recorder is None and problem is None:
        problem = "the profiler never started"
    return rc, argv, problem


def _fold_outputs(
    spec: ProfileSpec, out_dir: pathlib.Path, bmap: bk.BucketMap
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Symbolicate and fold a saved profile; return (fold, extra metrics)."""
    profile = out_dir / "profile.json.gz"
    sp.symbolicate(profile, samply=spec.samply)
    prof = sp.load_profile(profile)
    symbols = sp.load_symbols(sp.symbols_path(profile))
    result = bk.fold(sp.iter_samples(prof, symbols), bmap)
    stdout = (out_dir / "stdout.txt").read_text(errors="replace")
    tables = parse_show_times(stdout)
    hist = history_path(out_dir, spec.suite)
    models = None if hist is None else window_totals(hist, spec.window)
    extra = {
        "show_times": sum_show_times(tables) if tables else None,
        "show_times_profile": bk.show_times_fractions(result, bmap),
        "models": models,
    }
    return result, extra


def profile_run(
    spec: ProfileSpec,
    ledger: lg.Ledger,
    env: Mapping[str, str] | None = None,
    probe: Callable[[], LoadSnapshot] | None = None,
) -> dict[str, Any]:
    """Record, symbolicate and fold one profile, writing ledger rows.

    The machine load is recorded before the run but does not stop it:
    bucket fractions, unlike timings, do not need a quiet machine.

    Args:
        spec: The run.
        ledger: Ledger receiving the run rows.
        env: Base environment; defaults to ``os.environ``.
        probe: Load probe; defaults to a one-second
            :func:`~spyres.lab.timing.load.probe_load`.

    Returns:
        The run record (also written to ``record.json`` in the run
        directory): ``run``, ``out_dir``, ``exit_status``, ``recipe``,
        ``metrics`` and ``cost`` as written to the ledger, and the full
        ``fold`` result.
    """
    bmap = bk.load_map(spec.map_path)
    reg_hash = ensure_registered(ledger)
    run_env = pinned_env(spec.threads, env)
    out_root = spec.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    load = (probe or (lambda: probe_load(1.0)))().to_json()
    start = lg.make_run_start(EXPERIMENT, reg_hash, ARM, spec.recipe())
    out_dir = out_root / start["run"]
    out_dir.mkdir()
    ledger.start_run(start)
    t0 = time.monotonic()
    problem: str | None = None
    try:
        if spec.window is None:
            rc, argv, timed_out = _run_from_start(spec, out_dir, run_env)
            problem = "timeout" if timed_out else None
        else:
            rc, argv, problem = _run_window(spec, out_dir, run_env)
    except OSError as exc:
        ledger.finish_run(
            lg.make_run_end(start, "failed", {"phase": spec.phase})
        )
        raise RuntimeError(f"cannot start the profiled run: {exc}") from exc
    wall = time.monotonic() - t0
    metrics: dict[str, Any] = {
        "phase": spec.phase,
        "window": None if spec.window is None else list(spec.window),
        "max_steps": spec.max_steps,
        "rate_hz": spec.rate_hz,
        "map_sha256": bmap.sha256,
        "wall_s": wall,
        "exit_code": rc,
        "load": load,
        "profile_command": shlex.join(argv) if argv else None,
    }
    result: dict[str, Any] | None = None
    cost: dict[str, int] | None = None
    extra: dict[str, Any] = {}
    fold_error: str | None = None
    if (out_dir / "profile.json.gz").is_file():
        try:
            result, extra = _fold_outputs(spec, out_dir, bmap)
        except Exception as exc:
            # Any fold error still closes the run, so it is not left
            # without a result in the ledger.
            fold_error = f"{type(exc).__name__}: {exc}"
    else:
        fold_error = "no profile was saved"
    if result is not None:
        st = result["steps"]
        metrics.update(
            {
                "samples": st["samples"],
                "cpu_s": st["seconds"],
                "phases": result["phases"],
                "threads": result["threads"],
                "buckets": {k: v["fraction"] for k, v in st["buckets"].items()},
                "bucket_cpu_s": {
                    k: v["seconds"] for k, v in st["buckets"].items()
                },
                "unbucketed_fraction": st["unbucketed"]["fraction"],
                "anchor_fraction": st["anchor_fraction"],
                "context_fraction": st["context_fraction"],
                "fallback_fraction": st["fallback_fraction"],
                "generic_fraction": st["generic_fraction"],
                "top_fallback": st["fallback_top"],
                "truncated_fraction": st["truncated_fraction"],
                "top_unbucketed": st["unbucketed"]["top"],
                **extra,
            }
        )
        models = extra["models"]
        if models:
            cost = {
                k: int(models[k])
                for k in ("rows", "iterations", "zone_iterations")
                if models.get(k) is not None
            }
            if "rows" in cost:
                cost["steps"] = cost.pop("rows")
    reached = problem is None if spec.window is not None else rc == 0
    if fold_error is not None or result is None:
        status = "failed"
    elif problem == "timeout":
        status = "timeout"
    else:
        status = "ok" if reached else ("killed" if rc < 0 else "failed")
    ledger.finish_run(lg.make_run_end(start, status, metrics, cost=cost))
    record = {
        "run": start["run"],
        "out_dir": str(out_dir),
        "exit_status": status,
        "problem": problem,
        "fold_error": fold_error,
        "recipe": spec.recipe(),
        "metrics": metrics,
        "cost": cost,
        "fold": result,
    }
    (out_dir / "record.json").write_text(json.dumps(record, indent=1))
    return record


__all__ = [
    "ARM",
    "DEFAULT_RATE_HZ",
    "EXPERIMENT",
    "SAMPLY_ENV",
    "UNBUCKETED_LIMIT",
    "ProfileSpec",
    "busiest_process",
    "ensure_registered",
    "history_path",
    "latest_model",
    "profile_run",
    "registration_request",
    "window_totals",
]
