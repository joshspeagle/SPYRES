# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of ``python -m spyres.lab.profile`` (``I0.5``, ``#2215``).

.. code-block:: text

    python -m spyres.lab.profile run <suite> <case> --out-root DIR
        [--max-steps N | --window FIRST:LAST] [--phase TEXT]
        [--rate HZ] [--map PATH] [--engine-cmd CMD] [--samply PATH]
        [--nice N] [--timeout-sec S] [--ledger PATH] [-- EXTRA ENGINE ARGS]
    python -m spyres.lab.profile run --target NAME --out-root DIR [...]
    python -m spyres.lab.profile targets [--targets PATH]
    python -m spyres.lab.profile fold PROFILE [--map PATH] [--samply PATH]
        [--show-times STDOUT] [--json-out PATH]
    python -m spyres.lab.profile table RECORD... [--map PATH]
        [--md-out PATH]

``run`` records, symbolicates and folds one profile and writes ledger rows;
``targets`` lists the canary profile targets; ``fold`` re-folds a saved
profile (after a map change, for instance) without the ledger; ``table``
renders the bucket table of several ``record.json`` files. The engine
command is ``--engine-cmd``, else ``$SPYRES_LAB_ENGINE_CMD``, else
``spyres trace``; the profiler is ``--samply``, else ``$SPYRES_LAB_SAMPLY``,
else ``samply``.

Exit status: 0 on success, 1 when the run or fold failed or the profile
leaves 5% or more of its step CPU time unbucketed, 2 for usage errors.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.lab import ledger as lg
from spyres.lab.profile import buckets as bk
from spyres.lab.profile import samply as sp
from spyres.lab.profile.runner import (
    DEFAULT_RATE_HZ,
    SAMPLY_ENV,
    UNBUCKETED_LIMIT,
    ProfileSpec,
    profile_run,
)
from spyres.lab.timing.harness import resolve_engine_cmd
from spyres.lab.timing.outputs import parse_show_times, sum_show_times

#: Profile targets used when none are given, relative to the repository root.
DEFAULT_TARGETS = pathlib.Path("benchmarks/v030/profile_targets.toml")

#: Schema tag of the targets file.
TARGETS_SCHEMA = "spyres-profile-targets/1"

_TARGET_KEYS = frozenset(
    {"name", "suite", "case", "phase", "max_steps", "window", "notes"}
)


def load_targets(path: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read the profile targets file.

    Args:
        path: ``spyres-profile-targets/1`` TOML.

    Returns:
        Targets keyed by name, in file order.

    Raises:
        ValueError: For a wrong schema, unknown keys, repeated names, or a
            target with both ``max_steps`` and ``window``.
    """
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != TARGETS_SCHEMA:
        raise ValueError(f"{path}: schema must be {TARGETS_SCHEMA!r}")
    out: dict[str, dict[str, Any]] = {}
    for i, t in enumerate(doc.get("targets", [])):
        extra = set(t) - _TARGET_KEYS
        name = t.get("name")
        if extra or not name or name in out:
            raise ValueError(
                f"{path}: targets[{i}]: bad or repeated name {name!r} or "
                f"unknown keys {sorted(extra)}"
            )
        if "max_steps" in t and "window" in t:
            raise ValueError(f"{path}: target {name}: max_steps or window")
        w = t.get("window")
        if w is not None and (len(w) != 2 or not w[0] <= w[1]):
            raise ValueError(f"{path}: target {name}: bad window {w!r}")
        out[name] = dict(t)
    return out


def _window(text: str) -> tuple[int, int]:
    first, sep, last = text.partition(":")
    if not sep:
        raise argparse.ArgumentTypeError("expected FIRST:LAST")
    a, b = int(first), int(last)
    if a > b:
        raise argparse.ArgumentTypeError("FIRST must not exceed LAST")
    return a, b


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser."""
    p = argparse.ArgumentParser(
        prog="python -m spyres.lab.profile",
        description=(
            "Sampling profiles of the frozen mesa-26.4.1 engine, folded "
            "into component buckets, with ledger rows per run."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Record, symbolicate and fold a profile.")
    r.add_argument("suite", nargs="?", choices=("star", "binary", "astero"))
    r.add_argument("case", nargs="?")
    r.add_argument("--target", default=None, help="Profile target name.")
    r.add_argument("--targets", type=pathlib.Path, default=DEFAULT_TARGETS)
    r.add_argument("--out-root", type=pathlib.Path, required=True)
    g = r.add_mutually_exclusive_group()
    g.add_argument("--max-steps", type=int, default=None)
    g.add_argument(
        "--window",
        type=_window,
        default=None,
        metavar="FIRST:LAST",
        help="Profile only models FIRST to LAST (attach and detach).",
    )
    r.add_argument("--phase", default=None, help="Phase covered (recorded).")
    r.add_argument("--rate", type=int, default=DEFAULT_RATE_HZ)
    r.add_argument("--map", type=pathlib.Path, default=bk.DEFAULT_MAP)
    r.add_argument(
        "--numerics-mode", choices=("strict", "fast"), default="strict"
    )
    r.add_argument("--threads", type=int, default=1)
    r.add_argument("--nice", type=int, default=10)
    r.add_argument("--timeout-sec", type=float, default=None)
    r.add_argument("--engine-cmd", default=None)
    r.add_argument("--samply", default=None)
    r.add_argument("--ledger", default=None)
    r.add_argument("--md-out", type=pathlib.Path, default=None)

    t = sub.add_parser("targets", help="List the profile targets.")
    t.add_argument("--targets", type=pathlib.Path, default=DEFAULT_TARGETS)

    f = sub.add_parser("fold", help="Fold a saved profile.")
    f.add_argument("profile", type=pathlib.Path)
    f.add_argument("--map", type=pathlib.Path, default=bk.DEFAULT_MAP)
    f.add_argument("--samply", default=None)
    f.add_argument("--show-times", type=pathlib.Path, default=None)
    f.add_argument("--json-out", type=pathlib.Path, default=None)

    tb = sub.add_parser("table", help="Bucket table of run records.")
    tb.add_argument("records", type=pathlib.Path, nargs="+")
    tb.add_argument("--map", type=pathlib.Path, default=bk.DEFAULT_MAP)
    tb.add_argument("--md-out", type=pathlib.Path, default=None)
    return p


def _samply(cli: str | None, env: Mapping[str, str]) -> str:
    return cli or env.get(SAMPLY_ENV) or "samply"


def _pct(x: Any) -> str:
    return "" if x is None else f"{100.0 * float(x):.1f}"


def _weak(m: Mapping[str, Any]) -> float | None:
    """Return the fraction assigned by fallback and generic rules."""
    fb = m.get("fallback_fraction")
    if fb is None:
        return None
    return float(fb) + float(m.get("generic_fraction") or 0.0)


def render_table(
    records: Sequence[Mapping[str, Any]], bmap: bk.BucketMap
) -> str:
    """Render the bucket table of several run records as Markdown.

    One row per record: case, phase covered, on-CPU samples and CPU
    seconds of the step phase, the percentage of step CPU time per bucket
    (buckets that are zero in every record are left out), and the
    unbucketed, fallback-assigned (fallback and generic rules together) and
    truncated percentages.
    """
    used = [
        b.name
        for b in bmap.buckets
        if any(
            (r["metrics"].get("buckets") or {}).get(b.name, 0.0) > 0.0
            for r in records
        )
    ]
    head = [
        "case", "phase", "samples", "step CPU s", *used,
        "unbucketed", "fallback", "truncated",
    ]  # fmt: skip
    lines = [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join([":--", ":--"] + ["--:"] * (len(head) - 2)) + " |",
    ]
    for r in records:
        m = r["metrics"]
        rc = r["recipe"]
        fr = m.get("buckets") or {}
        cpu = m.get("cpu_s")
        cells = [
            f"{rc['suite']}/{rc['case']}",
            str(m.get("phase", "")),
            str(m.get("samples", "")),
            "" if cpu is None else f"{float(cpu):.1f}",
            *(_pct(fr.get(n)) for n in used),
            _pct(m.get("unbucketed_fraction")),
            _pct(_weak(m)),
            _pct(m.get("truncated_fraction")),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        "Percentages are of the step phase's sampled CPU time (all threads)."
    )
    return "\n".join(lines) + "\n"


def _cmd_run(args: argparse.Namespace, extra: list[str]) -> int:
    spec_kw: dict[str, Any] = {}
    if args.target is not None:
        targets = load_targets(args.targets)
        if args.target not in targets:
            print(f"unknown target {args.target!r}", file=sys.stderr)
            return 2
        tg = targets[args.target]
        spec_kw = {
            "suite": tg["suite"],
            "case": tg["case"],
            "phase": tg.get("phase", ""),
            "max_steps": tg.get("max_steps"),
            "window": None if "window" not in tg else tuple(tg["window"]),
        }
    elif args.suite is None or args.case is None:
        print("give <suite> <case> or --target", file=sys.stderr)
        return 2
    else:
        spec_kw = {"suite": args.suite, "case": args.case}
    if args.max_steps is not None or args.window is not None:
        spec_kw["max_steps"] = args.max_steps
        spec_kw["window"] = args.window
    if args.phase is not None:
        spec_kw["phase"] = args.phase
    spec = ProfileSpec(
        out_root=args.out_root,
        engine_cmd=tuple(resolve_engine_cmd(args.engine_cmd, os.environ)),
        samply=_samply(args.samply, os.environ),
        map_path=args.map,
        rate_hz=args.rate,
        numerics_mode=args.numerics_mode,
        threads=args.threads,
        nice=args.nice,
        timeout_s=args.timeout_sec,
        extra_args=tuple(extra),
        **spec_kw,
    )
    record = profile_run(spec, lg.Ledger(args.ledger))
    table = render_table([record], bk.load_map(args.map))
    print(table)
    if args.md_out is not None:
        args.md_out.write_text(table)
    for key in ("problem", "fold_error"):
        if record[key]:
            print(f"{key}: {record[key]}", file=sys.stderr)
    unb = record["metrics"].get("unbucketed_fraction")
    ok = record["exit_status"] == "ok" and unb is not None
    return 0 if ok and unb < UNBUCKETED_LIMIT else 1


def _cmd_fold(args: argparse.Namespace) -> int:
    sidecar = sp.symbols_path(args.profile)
    if not sidecar.is_file():
        sp.symbolicate(args.profile, samply=_samply(args.samply, os.environ))
    bmap = bk.load_map(args.map)
    prof = sp.load_profile(args.profile)
    result = bk.fold(sp.iter_samples(prof, sp.load_symbols(sidecar)), bmap)
    result["show_times_profile"] = bk.show_times_fractions(result, bmap)
    if args.show_times is not None:
        tables = parse_show_times(args.show_times.read_text(errors="replace"))
        result["show_times"] = sum_show_times(tables) if tables else None
    text = json.dumps(result, indent=1)
    if args.json_out is not None:
        args.json_out.write_text(text)
    else:
        print(text)
    return (
        0 if result["steps"]["unbucketed"]["fraction"] < UNBUCKETED_LIMIT else 1
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line.

    Args:
        argv: Arguments; defaults to ``sys.argv[1:]``.

    Returns:
        The exit status.
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return _cmd_run(args, extra)
    if args.command == "targets":
        for name, t in load_targets(args.targets).items():
            span = (
                f"window {t['window'][0]}-{t['window'][1]}"
                if "window" in t
                else f"max_steps {t.get('max_steps', 'none')}"
            )
            print(
                f"{name}: {t['suite']}/{t['case']} {span}; {t.get('phase', '')}"
            )
        return 0
    if args.command == "fold":
        return _cmd_fold(args)
    records = [json.loads(p.read_text()) for p in args.records]
    table = render_table(records, bk.load_map(args.map))
    print(table)
    if args.md_out is not None:
        args.md_out.write_text(table)
    return 0


__all__ = [
    "DEFAULT_TARGETS",
    "TARGETS_SCHEMA",
    "build_parser",
    "load_targets",
    "main",
    "render_table",
]

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
