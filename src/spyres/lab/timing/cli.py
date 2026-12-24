# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of the frozen-engine timing harness (``I0.4``, ``#2214``).

.. code-block:: text

    python -m spyres.lab.timing <suite> <case> --out-root DIR
        [--threads 1 4] [--kind micro|window|long] [--repeats N]
        [--max-steps N] [--numerics-mode strict|fast] [--timeout-sec S]
        [--engine-cmd CMD] [--allow-busy] [--profile] [--ledger PATH]
        [--json-out PATH] [--md-out PATH] [-- EXTRA ENGINE ARGS]

Exit status: 0 when every run finished ``ok``, 1 when a run did not, 2 for
usage errors, 3 when the load check refused to time.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from collections.abc import Sequence

from spyres.lab import ledger as lg
from spyres.lab.timing.harness import (
    DEFAULT_ENGINE_CMD,
    ENGINE_CMD_ENV,
    REPEATS,
    THREAD_COUNTS,
    Probe,
    SeriesSpec,
    resolve_engine_cmd,
    time_series,
)
from spyres.lab.timing.load import LoadLimits, LoadSnapshot, probe_load
from spyres.lab.timing.record import make_record, render_markdown, write_record

EXIT_REFUSED = 3


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    p = argparse.ArgumentParser(
        prog="python -m spyres.lab.timing",
        description=(
            "Time the frozen mesa-26.4.1 engine from outside: wall and CPU "
            "time, peak RSS, its show_times timers and history-column "
            "totals, with a load check first and ledger rows per run."
        ),
    )
    p.add_argument("suite", choices=("star", "binary", "astero"))
    p.add_argument("case", help="Case name or directory.")
    p.add_argument(
        "--out-root",
        type=pathlib.Path,
        required=True,
        help="Directory receiving one output directory per run.",
    )
    p.add_argument(
        "--threads",
        type=int,
        nargs="+",
        choices=THREAD_COUNTS,
        default=[1],
        help="Thread counts, one series each (default: 1).",
    )
    p.add_argument(
        "--kind",
        choices=tuple(REPEATS),
        default="micro",
        help="Run kind setting the default repeats: micro and window 3, "
        "long 1.",
    )
    p.add_argument("--repeats", type=int, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument(
        "--numerics-mode", choices=("strict", "fast"), default="strict"
    )
    p.add_argument("--timeout-sec", type=float, default=None)
    p.add_argument(
        "--engine-cmd",
        default=None,
        help=f"Engine command (default: ${ENGINE_CMD_ENV}, else "
        f"'{DEFAULT_ENGINE_CMD}').",
    )
    p.add_argument("--allow-busy", action="store_true")
    p.add_argument(
        "--profile",
        action="store_true",
        help="Wrap each run in 'samply record --save-only'; the profile "
        "stays in the run's output directory. Profiled timings include the "
        "profiler's overhead.",
    )
    p.add_argument("--load-sample-sec", type=float, default=1.0)
    p.add_argument("--max-other-cores", type=float, default=None)
    p.add_argument("--max-load-per-cpu", type=float, default=None)
    p.add_argument("--min-available-gib", type=float, default=None)
    p.add_argument("--ledger", default=None)
    p.add_argument("--json-out", type=pathlib.Path, default=None)
    p.add_argument("--md-out", type=pathlib.Path, default=None)
    return p


def _limits(args: argparse.Namespace) -> LoadLimits:
    base = LoadLimits()
    return LoadLimits(
        max_other_cores=(
            base.max_other_cores
            if args.max_other_cores is None
            else args.max_other_cores
        ),
        max_load_per_cpu=(
            base.max_load_per_cpu
            if args.max_load_per_cpu is None
            else args.max_load_per_cpu
        ),
        min_available_gib=(
            base.min_available_gib
            if args.min_available_gib is None
            else args.min_available_gib
        ),
    )


def main(
    argv: Sequence[str] | None = None, *, probe: Probe | None = None
) -> int:
    """Run the timing harness.

    Args:
        argv: Arguments; defaults to ``sys.argv[1:]``.
        probe: Load probe (tests pass a fake); defaults to
            :func:`~spyres.lab.timing.load.probe_load`.

    Returns:
        The exit status.
    """
    parser = build_parser()
    argv = list(sys.argv[1:] if argv is None else argv)
    # Everything after the first `--` goes to the engine unparsed.
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    args = parser.parse_args(argv)
    repeats = args.repeats if args.repeats is not None else REPEATS[args.kind]
    if repeats < 1:
        parser.error("--repeats must be positive")
    try:
        engine_cmd = resolve_engine_cmd(args.engine_cmd, os.environ)
    except ValueError as exc:
        parser.error(str(exc))
    limits = _limits(args)
    if probe is None:
        sample = args.load_sample_sec

        def probe() -> LoadSnapshot:
            return probe_load(sample, limits=limits)

    ledger = lg.Ledger(args.ledger)
    series = []
    for threads in args.threads:
        spec = SeriesSpec(
            suite=args.suite,
            case=args.case,
            threads=threads,
            repeats=repeats,
            engine_cmd=tuple(engine_cmd),
            out_root=args.out_root,
            numerics_mode=args.numerics_mode,
            max_steps=args.max_steps,
            timeout_s=args.timeout_sec,
            extra_args=tuple(extra),
            profile=args.profile,
            allow_busy=args.allow_busy,
            limits=limits,
        )
        s = time_series(spec, ledger, probe)
        series.append(s)
        if s["refused"]:
            break
    record = make_record(series)
    write_record(record, args.json_out, args.md_out)
    print(render_markdown(record))
    if any(s["refused"] for s in series):
        return EXIT_REFUSED
    ok = all(
        not s["error"]
        and len(s["runs"]) == s["repeats_requested"]
        and all(r["exit_status"] == "ok" for r in s["runs"])
        for s in series
    )
    return 0 if ok else 1


__all__ = ["EXIT_REFUSED", "build_parser", "main"]

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
