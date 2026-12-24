# SPDX-License-Identifier: GPL-3.0-or-later
"""Timing series for the frozen engine, with ledger rows (``I0.4``).

:func:`time_series` times repeats of one frozen-engine case at one thread
count. Before each repeat it checks the machine load
(:mod:`spyres.lab.timing.load`) and refuses on a busy machine unless
``allow_busy`` is set; the load is recorded either way. Each repeat that
runs writes a ``run_started`` row before the engine starts and a
``run_finished`` row after it ends (``spyres-exp-ledger/1``, ``#2212``),
under the standard registration :func:`registration_request`
(experiment :data:`EXPERIMENT`). Measurements come from outside the engine
(:mod:`spyres.lab.timing.measure`) and from what the run wrote
(:mod:`spyres.lab.timing.outputs`).
"""

from __future__ import annotations

import dataclasses
import math
import pathlib
import shlex
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from spyres.lab import ledger as lg
from spyres.lab.timing.load import LoadLimits, LoadSnapshot, assess
from spyres.lab.timing.measure import Measurement, pinned_env, run_measured
from spyres.lab.timing.outputs import (
    find_histories,
    history_totals,
    parse_run_summaries,
    parse_show_times,
    sum_show_times,
)

#: Experiment id of the standard frozen-engine timing registration.
EXPERIMENT = "lab-time/mesa-26.4.1"

#: The one arm: the frozen engine; case and settings are in each recipe.
ARM = "mesa-26.4.1"

#: Environment variable holding the engine command.
ENGINE_CMD_ENV = "SPYRES_LAB_ENGINE_CMD"

#: Engine command when neither ``--engine-cmd`` nor the variable is set.
DEFAULT_ENGINE_CMD = "spyres trace"

#: Default repeats by run kind (``#2214``).
REPEATS = {"micro": 3, "window": 3, "long": 1}

#: Thread counts speed claims are made at (``spyres-engine-v030.md`` 5.4).
THREAD_COUNTS = (1, 4)

#: Coefficient of variation below which a series counts as repeatable.
CV_LIMIT = 0.05

_METRICS = (
    ("wall_s", "wall time of the engine process (s); lower is better"),
    ("user_s", "user CPU time of the engine process tree (s)"),
    ("sys_s", "system CPU time of the engine process tree (s)"),
    ("cpu_s", "user plus system CPU time (s); lower is better"),
    ("peak_rss_kib", "peak RSS of the largest engine process (KiB)"),
    ("peak_rss_source", "rusage (exact ru_maxrss) or sampled (VmHWM)"),
    ("rusage_maxrss_kib", "ru_maxrss as reported, launcher included (KiB)"),
    ("launcher_peak_rss_kib", "the harness's own VmHWM at launch (KiB)"),
    ("tree_peak_rss_kib", "largest sampled tree VmRSS sum (KiB), or null"),
    ("exit_code", "engine exit code, or minus the signal number"),
    ("repeat", "index of the repeat in its series (0-based)"),
    ("threads", "thread count every thread variable was pinned to"),
    ("load", "machine-load snapshot taken just before the run"),
    ("busy_reasons", "load thresholds exceeded before the run, if any"),
    ("timers", "show_times bucket self-times summed over tables (s)"),
    ("show_times", "every show_times table the run printed"),
    ("history", "work-column totals per history file"),
    ("run_summaries", "the engine's runtime, retries, steps lines"),
    ("profile_command", "sampling-profiler command, or null"),
)


def registration_request() -> dict[str, Any]:
    """Return the standard frozen-engine timing registration request.

    Returns:
        A request for :meth:`spyres.lab.ledger.Ledger.register`.
    """
    return {
        "experiment": EXPERIMENT,
        "hypothesis": (
            "Outside timing of the frozen mesa-26.4.1 engine at a fixed "
            "thread count on a quiet machine is repeatable: the coefficient "
            "of variation of wall time over 3 repeats of a micro canary or "
            "window is below 5% at 1 and at 4 threads."
        ),
        "arms": [
            {
                "name": ARM,
                "description": (
                    "the frozen engine run as a child process; case, "
                    "numerics mode, step cap and thread count are in each "
                    "run's recipe"
                ),
            }
        ],
        "metrics": [{"name": n, "description": d} for n, d in _METRICS],
        "kill_criterion": (
            "A coefficient of variation of wall time of 5% or more over 3 "
            "repeats at fixed threads on the timing micro canary: frozen "
            "timings are then not used as the speed baseline until the "
            "noise source is found and removed."
        ),
        "author": "spyres.lab.timing",
    }


def ensure_registered(ledger: lg.Ledger) -> str:
    """Return the standard registration's hash, registering it if absent.

    Args:
        ledger: The ledger.

    Returns:
        The registration hash.

    Raises:
        LedgerError: If the ledger holds a registration of
            :data:`EXPERIMENT` that is altered or lists other arms or
            metrics.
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


def resolve_engine_cmd(cli: str | None, env: Mapping[str, str]) -> list[str]:
    """Return the engine command as an argument list.

    Args:
        cli: ``--engine-cmd`` value, if given.
        env: Environment holding :data:`ENGINE_CMD_ENV`.

    Returns:
        ``cli``, else the variable, else :data:`DEFAULT_ENGINE_CMD`, split
        with :func:`shlex.split`.

    Raises:
        ValueError: If the command is empty.
    """
    text = cli or env.get(ENGINE_CMD_ENV) or DEFAULT_ENGINE_CMD
    argv = shlex.split(text)
    if not argv:
        raise ValueError("the engine command is empty")
    return argv


@dataclasses.dataclass(frozen=True)
class Spread:
    """Mean, sample standard deviation and coefficient of variation.

    Attributes:
        n: Number of values.
        mean: Arithmetic mean.
        sd: Sample standard deviation (divisor ``n - 1``); None for n < 2.
        cv: ``sd / |mean|``; None for n < 2 or a zero mean.
    """

    n: int
    mean: float
    sd: float | None
    cv: float | None

    @classmethod
    def of(cls, xs: Sequence[float]) -> Spread | None:
        """Return the spread of ``xs``, or None when empty."""
        if not xs:
            return None
        n = len(xs)
        mean = math.fsum(xs) / n
        sd = (
            math.sqrt(math.fsum((x - mean) ** 2 for x in xs) / (n - 1))
            if n >= 2
            else None
        )
        cv = sd / abs(mean) if sd is not None and mean != 0.0 else None
        return cls(n, mean, sd, cv)


@dataclasses.dataclass(frozen=True)
class SeriesSpec:
    """One timing series: repeats of one case at one thread count.

    Attributes:
        suite: ``star``, ``binary`` or ``astero``.
        case: Case name or directory, as the engine command takes it.
        threads: Thread count (one of :data:`THREAD_COUNTS`).
        repeats: Number of repeats.
        engine_cmd: Engine command; the harness appends
            ``<suite> <case> --out <dir>`` and the options below.
        out_root: Directory receiving one output directory per run.
        numerics_mode: ``strict`` or ``fast``; None for the engine default.
        max_steps: Per-stage step cap (windows), or None.
        timeout_s: Wall limit per run (s), or None.
        extra_args: Further engine arguments, appended last.
        profile: Wrap each run in ``samply record``.
        allow_busy: Time even when the load check fails.
        limits: Load thresholds.
    """

    suite: str
    case: str
    threads: int
    repeats: int
    engine_cmd: tuple[str, ...]
    out_root: pathlib.Path
    numerics_mode: str | None = "strict"
    max_steps: int | None = None
    timeout_s: float | None = None
    extra_args: tuple[str, ...] = ()
    profile: bool = False
    allow_busy: bool = False
    limits: LoadLimits = dataclasses.field(default_factory=LoadLimits)

    def engine_argv(self, out_dir: pathlib.Path) -> list[str]:
        """Return the engine command line for one run into ``out_dir``."""
        argv = [*self.engine_cmd, self.suite, self.case, "--out", str(out_dir)]
        if self.numerics_mode is not None:
            argv += ["--numerics-mode", self.numerics_mode]
        if self.max_steps is not None:
            argv += ["--max-steps", str(self.max_steps)]
        return [*argv, *self.extra_args]

    def recipe(self) -> dict[str, Any]:
        """Return the run settings recorded in every ``run_started`` row."""
        return {
            "engine": ARM,
            "suite": self.suite,
            "case": self.case,
            "threads": self.threads,
            "numerics_mode": self.numerics_mode,
            "max_steps": self.max_steps,
            "timeout_s": self.timeout_s,
            "engine_cmd": list(self.engine_cmd),
            "extra_args": list(self.extra_args),
            "profile": self.profile,
        }


def _run_metrics(
    m: Measurement,
    out_dir: pathlib.Path,
    stdout_text: str,
) -> tuple[dict[str, Any], dict[str, int] | None]:
    """Collect metrics and the cost map of one finished run."""
    tables = parse_show_times(stdout_text)
    histories: dict[str, Any] = {}
    for path in find_histories(out_dir):
        rel = path.relative_to(out_dir).as_posix()
        try:
            histories[rel] = history_totals(path)
        except ValueError as exc:
            histories[rel] = {"error": str(exc)}
    metrics = {
        "wall_s": m.wall_s,
        "user_s": m.user_s,
        "sys_s": m.sys_s,
        "cpu_s": m.cpu_s,
        "peak_rss_kib": m.peak_rss_kib,
        "peak_rss_source": m.peak_rss_source,
        "rusage_maxrss_kib": m.rusage_maxrss_kib,
        "launcher_peak_rss_kib": m.launcher_peak_rss_kib,
        "tree_peak_rss_kib": m.tree_peak_rss_kib,
        "exit_code": m.returncode,
        "timers": sum_show_times(tables),
        "show_times": tables,
        "history": histories,
        "run_summaries": parse_run_summaries(stdout_text),
    }
    primary = next(iter(histories.values()), None)
    cost = None
    if primary is not None and "error" not in primary:
        cost = {"steps": primary["rows"]}
        for key in ("retries", "iterations", "zone_iterations"):
            if key in primary:
                cost[key] = primary[key]
    return metrics, cost


Probe = Callable[[], LoadSnapshot]


def time_series(
    spec: SeriesSpec,
    ledger: lg.Ledger,
    probe: Probe,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Run one timing series and return its record.

    Args:
        spec: The series.
        ledger: Ledger receiving the run rows.
        probe: Returns a load snapshot (:func:`~.load.probe_load`).
        env: Base environment; defaults to ``os.environ``.

    Returns:
        The series record: settings, one entry per run (or the refusal),
        ``refused`` (bool), ``error`` (the engine could not be started),
        ``repeatable`` (wall-time CV below :data:`CV_LIMIT` over all
        requested repeats; None for fewer than two), and the spread of
        wall, CPU and peak RSS over the runs that finished with status
        ``ok``.
    """
    reg_hash = ensure_registered(ledger)
    run_env = pinned_env(spec.threads, env)
    out_root = spec.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    refused: dict[str, Any] | None = None
    error: str | None = None
    for repeat in range(spec.repeats):
        snap = probe()
        reasons = assess(snap, spec.limits)
        if reasons and not spec.allow_busy:
            refused = {
                "repeat": repeat,
                "load": snap.to_json(),
                "busy_reasons": reasons,
            }
            break
        start = lg.make_run_start(EXPERIMENT, reg_hash, ARM, spec.recipe())
        out_dir = out_root / start["run"]
        out_dir.mkdir()
        argv = spec.engine_argv(out_dir)
        profile_cmd = None
        if spec.profile:
            prof = ["samply", "record", "--save-only", "-o"]
            argv = [*prof, str(out_dir / "profile.json.gz"), "--", *argv]
            profile_cmd = shlex.join(argv)
        context = {
            "repeat": repeat,
            "threads": spec.threads,
            "load": snap.to_json(),
            "busy_reasons": reasons,
            "profile_command": profile_cmd,
        }
        ledger.start_run(start)
        try:
            m = run_measured(
                argv,
                env=run_env,
                cwd=out_dir,
                stdout_path=out_dir / "stdout.txt",
                stderr_path=out_dir / "stderr.txt",
                timeout_s=spec.timeout_s,
            )
        except OSError as exc:
            # The engine never started; close the run so it is not left
            # without a result, and stop the series.
            ledger.finish_run(lg.make_run_end(start, "failed", context))
            error = f"cannot start {argv[0]!r}: {exc}"
            break
        stdout_text = (out_dir / "stdout.txt").read_text(errors="replace")
        metrics, cost = _run_metrics(m, out_dir, stdout_text)
        metrics.update(context)
        ledger.finish_run(
            lg.make_run_end(start, m.exit_status, metrics, cost=cost)
        )
        runs.append(
            {
                "run": start["run"],
                "exit_status": m.exit_status,
                "out_dir": str(out_dir),
                "argv": argv,
                "metrics": metrics,
                "cost": cost,
            }
        )
    ok = [r["metrics"] for r in runs if r["exit_status"] == "ok"]

    def spread(key: str) -> dict[str, Any] | None:
        s = Spread.of([float(x[key]) for x in ok])
        return None if s is None else dataclasses.asdict(s)

    wall = spread("wall_s")
    cv = None if wall is None else wall["cv"]
    complete = len(ok) == spec.repeats
    return {
        "suite": spec.suite,
        "case": spec.case,
        "threads": spec.threads,
        "repeats_requested": spec.repeats,
        "recipe": spec.recipe(),
        "experiment": EXPERIMENT,
        "arm": ARM,
        "registration_hash": reg_hash,
        "runs": runs,
        "refused": refused is not None,
        "refusal": refused,
        "error": error,
        "spread": {
            k: spread(k)
            for k in ("wall_s", "cpu_s", "user_s", "sys_s", "peak_rss_kib")
        },
        "repeatable": None if cv is None or not complete else cv < CV_LIMIT,
    }


__all__ = [
    "ARM",
    "CV_LIMIT",
    "DEFAULT_ENGINE_CMD",
    "ENGINE_CMD_ENV",
    "EXPERIMENT",
    "REPEATS",
    "THREAD_COUNTS",
    "SeriesSpec",
    "Spread",
    "ensure_registered",
    "registration_request",
    "resolve_engine_cmd",
    "time_series",
]
