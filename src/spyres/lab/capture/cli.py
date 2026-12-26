# SPDX-License-Identifier: GPL-3.0-or-later
"""Command line of ``python -m spyres.lab.capture`` (``#2219``).

Subcommands:

- ``list``: the recipe's targets and windows;
- ``plan``: the frozen-engine runs a capture would make, without running;
- ``run``: run them and write verified snapshots;
- ``verify``: re-check the hashes of existing snapshots.

The engine command comes from ``--engine-cmd``, else
``SPYRES_LAB_ENGINE_CMD``, else ``spyres``; the snapshot root from
``--capture-dir``, else ``SPYRES_LAB_CAPTURE_DIR``, else
``.spyres-lab/captures``. Snapshots stay local and are never committed.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys
from collections.abc import Sequence

from spyres.lab.capture import manifest as mf
from spyres.lab.capture.plan import (
    CAPTURE_DIR_ENV,
    ENGINE_CMD_ENV,
    Run,
    capture_root,
    engine_command,
    plan_run,
)
from spyres.lab.capture.recipe import Target, load_recipe
from spyres.lab.capture.runner import ENGINE_NAME, engine_version, execute

DEFAULT_RECIPE = pathlib.Path("benchmarks/v030/capture_targets.toml")
"""Recipe path, relative to the repository root, used by default."""

COMMIT_ENV = "SPYRES_LAB_ENGINE_COMMIT"
"""Environment variable with the frozen engine's git commit."""

CAPTURE_COMMIT_ENV = "SPYRES_LAB_CAPTURE_COMMIT"
"""Environment variable with the capture tooling's git commit, if known."""


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m spyres.lab.capture",
        description=(
            "Capture frozen-engine states, Jacobians and microphysics "
            "inputs into local spyres-capture/1 snapshots."
        ),
    )
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--recipe",
            type=pathlib.Path,
            default=DEFAULT_RECIPE,
            help="Capture recipe TOML (default: %(default)s).",
        )
        sp.add_argument(
            "targets",
            nargs="*",
            help="Target names, or target:window (default: all).",
        )
        sp.add_argument(
            "--include-optional",
            action="store_true",
            help="Also select windows marked optional.",
        )

    sp_list = sub.add_parser("list", help="List targets and windows.")
    common(sp_list)
    for name, help_text in (
        ("plan", "Print the planned runs."),
        ("run", "Run the frozen engine and write snapshots."),
    ):
        sp = sub.add_parser(name, help=help_text)
        common(sp)
        sp.add_argument(
            "--engine-cmd",
            default=None,
            help=f"Frozen engine command (default: ${ENGINE_CMD_ENV} or "
            "'spyres').",
        )
        sp.add_argument(
            "--capture-dir",
            default=None,
            help=f"Snapshot root (default: ${CAPTURE_DIR_ENV} or "
            "'.spyres-lab/captures').",
        )
        sp.add_argument("--mesa-dir", default=None)
        sp.add_argument("--timeout-sec", type=float, default=None)
        sp.add_argument("--max-rss-gb", type=float, default=None)
        if name == "run":
            sp.add_argument(
                "--threads",
                type=int,
                default=None,
                help="Set OMP_NUM_THREADS and RAYON_NUM_THREADS.",
            )
            sp.add_argument(
                "--nice",
                type=int,
                default=0,
                help="Niceness added to the engine process.",
            )
            sp.add_argument(
                "--engine-commit",
                default=None,
                help=f"Engine git commit to record (required; default: "
                f"${COMMIT_ENV}).",
            )
            sp.add_argument(
                "--capture-commit",
                default=None,
                help=f"Capture tooling git commit to record (optional; "
                f"default: ${CAPTURE_COMMIT_ENV}).",
            )
            sp.add_argument(
                "--keep-raw",
                action="store_true",
                help="Keep the unfiltered dump next to the snapshot.",
            )
    sp_verify = sub.add_parser("verify", help="Re-check snapshot hashes.")
    sp_verify.add_argument("snapshots", nargs="+", type=pathlib.Path)
    return p


def _select(
    targets: dict[str, Target], names: Sequence[str], optional: bool
) -> list[tuple[Target, str]]:
    picked: list[tuple[Target, str]] = []
    for spec in names or list(targets):
        tname, _, wlabel = spec.partition(":")
        if tname not in targets:
            raise SystemExit(f"error: unknown target {tname!r}")
        t = targets[tname]
        if wlabel:
            t.window(wlabel)
            picked.append((t, wlabel))
            continue
        picked += [
            (t, w.label) for w in t.windows if optional or not w.optional
        ]
    return picked


def _plan(ns: argparse.Namespace) -> list[Run]:
    targets = load_recipe(ns.recipe)
    root = capture_root(ns.capture_dir)
    cmd = engine_command(ns.engine_cmd)
    return [
        plan_run(
            t,
            t.window(label),
            root,
            cmd,
            mesa_dir=ns.mesa_dir,
            timeout_sec=ns.timeout_sec,
            max_rss_gb=ns.max_rss_gb,
        )
        for t, label in _select(targets, ns.targets, ns.include_optional)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Runs the capture command line.

    Args:
        argv: Arguments after the program name (default ``sys.argv[1:]``).

    Returns:
        Exit status: 0 on success, 1 when a run failed or a snapshot is
        incomplete or does not verify.
    """
    ns = _parser().parse_args(argv)
    if ns.command == "verify":
        status = 0
        for s in ns.snapshots:
            problems = mf.verify(s)
            print(f"{s}: {'ok' if not problems else 'FAILED'}")
            for msg in problems:
                print(f"  {msg}")
            status |= bool(problems)
        return status
    if ns.command == "list":
        targets = load_recipe(ns.recipe)
        for t, label in _select(targets, ns.targets, True):
            w = t.window(label)
            flags = [w.status] + (["optional"] if w.optional else [])
            print(
                f"{t.name}:{w.label}  {t.suite}/{t.case} part {t.part} "
                f"models {w.first}-{w.last}  [{', '.join(flags)}]"
            )
        return 0
    runs = _plan(ns)
    if ns.command == "plan":
        for r in runs:
            print(f"# {r.target.name}:{r.window.label} -> {r.snapshot_dir}")
            print(r.describe())
        return 0
    cmd = engine_command(ns.engine_cmd)
    engine_commit = (
        ns.engine_commit
        if ns.engine_commit is not None
        else os.environ.get(COMMIT_ENV, "")
    ).strip()
    if not engine_commit:
        raise ValueError(
            f"engine commit is required: pass --engine-commit or set "
            f"{COMMIT_ENV}"
        )
    capture_commit = (
        ns.capture_commit
        if ns.capture_commit is not None
        else os.environ.get(CAPTURE_COMMIT_ENV, "")
    ).strip()
    version, line = engine_version(cmd)
    engine: dict[str, object] = {
        "name": ENGINE_NAME,
        "version": version,
        "version_line": line,
        "commit": engine_commit,
        "command": cmd,
        "numerics_mode": "strict",
    }
    if capture_commit:
        engine["capture_commit"] = capture_commit
    status = 0
    for r in runs:
        print(f"capture {r.target.name}:{r.window.label} -> {r.snapshot_dir}")
        out = execute(
            r,
            engine=engine,
            threads=ns.threads,
            niceness=ns.nice,
            keep_raw=ns.keep_raw,
        )
        verdict = "ok" if out.ok else "INCOMPLETE"
        print(
            f"  {verdict}: exit {out.returncode}, missing models "
            f"{out.missing_models or 'none'}, incomplete "
            f"{out.incomplete_models or 'none'}"
        )
        for msg in out.problems:
            print(f"  {msg}")
        status |= not out.ok
    return status


if __name__ == "__main__":
    sys.exit(main())
