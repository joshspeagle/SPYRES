#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every-call MESA 26.4.1 step dump of the original binary RLOF fixture (#342).

Builds a private overlay of a compiled MESA 26.4.1 tree whose
``star/private/star_solver.f90`` carries the step-dump records of
``benchmarks/fortran_mesa/stepdumps/stepdump_patch.py``, with one change: the
``STATE``, ``DM``, ``AUX`` and ``EQU`` records are written at every solver
call, not only at the first call of a model. The patch adds ``write``
statements only. It then runs the original ``(1.5, 1.0, 0.45 d)`` case of the
parent directory (``max_number_retries = 40``) for models 1 and 2 and leaves
in ``--scratch``:

* ``mesa.stepdump``: the dump (about 100 MB);
* ``work/run.log``: the terminal output, whose ``retry:`` and
  ``retry because of fr_hard`` lines classify each retry.

The SPYRES side is
``crates/spyres-binary/examples/binary_rlof_every_call_dump.rs``; compare
the two with ``compare_calls.py``.

Usage::

    python run_every_call_dump.py --mesa-dir "$MESA_DIR" \\
        --mesasdk-root "$MESASDK_ROOT" --scratch <empty directory>

Linking may need ``LIBRARY_PATH`` to point at a ``libz`` the SDK can use; it
is passed through from the calling environment.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
FIXTURE_DIR = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(FIXTURE_DIR.parent / "stepdumps"))

import run_instrumented  # noqa: E402
import stepdump_patch  # noqa: E402

FIRST_CALL_ONLY = (
    "               if (sd_new) then\n                  do sd_k = 1, nz\n"
)
EVERY_CALL = (
    "               if (.true.) then\n                  do sd_k = 1, nz\n"
)


def build_overlay(mesa_dir: pathlib.Path, overlay: pathlib.Path) -> None:
    """Creates the every-call step-dump overlay of ``mesa_dir``."""
    overlay.mkdir(parents=True)
    for entry in mesa_dir.iterdir():
        target = overlay / entry.name
        if entry.name in ("star", "lib", "include"):
            shutil.copytree(entry, target, symlinks=True)
        else:
            target.symlink_to(entry)
    solver = overlay / "star" / "private" / "star_solver.f90"
    text = stepdump_patch.patch_text(solver.read_text(encoding="utf-8"))
    if text.count(FIRST_CALL_ONLY) != 1:
        raise SystemExit("per-model record gate not found exactly once")
    solver.write_text(
        text.replace(FIRST_CALL_ONLY, EVERY_CALL), encoding="utf-8"
    )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    parser.add_argument("--mesasdk-root", type=pathlib.Path, required=True)
    parser.add_argument("--scratch", type=pathlib.Path, required=True)
    args = parser.parse_args()
    mesa_dir = args.mesa_dir.resolve()
    scratch = args.scratch.resolve()
    if scratch.exists() and any(scratch.iterdir()):
        raise SystemExit("--scratch must be empty or absent")
    overlay = scratch / "mesa_overlay"
    build_overlay(mesa_dir, overlay)
    env = run_instrumented._sdk_env(args.mesasdk_root.resolve(), overlay)
    subprocess.run(["bash", "./mk"], cwd=overlay / "star", env=env, check=True)
    subprocess.run(
        ["bash", "./export"], cwd=overlay / "star", env=env, check=True
    )
    if (
        stepdump_patch.MARKER.encode()
        in (mesa_dir / "lib" / "libstar.a").read_bytes()
    ):
        raise SystemExit("pristine libstar.a carries the step-dump marker")

    work = scratch / "work"
    shutil.copytree(mesa_dir / "binary" / "work", work, symlinks=True)
    for name in ("inlist", "inlist_project", "inlist1", "inlist2"):
        shutil.copy2(FIXTURE_DIR / name, work / name)
    shutil.copy2(
        FIXTURE_DIR / "run_binary_extras.f90",
        work / "src" / "run_binary_extras.f90",
    )
    subprocess.run(["bash", "./mk"], cwd=work, env=env, check=True)
    run_env = {
        **env,
        "SPYRES_STEPDUMP": str(scratch / "mesa.stepdump"),
        "SPYRES_STEPDUMP_STEPS": "2",
    }
    with (work / "run.log").open("w", encoding="utf-8") as log:
        run = subprocess.run(
            ["bash", "./rn"],
            cwd=work,
            env=run_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
            timeout=3600,
        )
    check_outputs(run.returncode, scratch)


def check_outputs(returncode: int, scratch: pathlib.Path) -> None:
    """Raises unless the run exited cleanly and left a non-empty dump and a
    log that ends the run on ``max_number_retries``."""
    if returncode != 0:
        raise SystemExit(f"MESA ./rn exited with code {returncode}")
    dump = scratch / "mesa.stepdump"
    log = scratch / "work" / "run.log"
    for path in (dump, log):
        if not path.is_file() or path.stat().st_size == 0:
            raise SystemExit(f"missing or empty MESA output: {path}")
    text = log.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"termination code:\s*max_number_retries", text):
        raise SystemExit(f"{log} does not end the run on max_number_retries")


if __name__ == "__main__":
    main()
