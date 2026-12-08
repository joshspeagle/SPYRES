#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-routine scorecard of state replay over the committed samples.

Runs the ``spyres-replay-state`` binary on every committed sample of real
MESA 26.4.1 state records (``crates/spyres-replay-state/tests/data/
*_state_sample.replay``, in name order) with ``--scorecard`` and writes
the tab-separated result: one line per wrapped routine and sample with
the calls replayed; the calls identical to MESA's exit record (every
written field compared and equal), partial (compared fields equal, but a
written field has no counterpart), differing, and failed on both sides;
the Rust errors, the unpaired records, the fields compared and differing,
the written fields not compared, the entry cells whose integer the Rust
type cannot hold (started as the marker), and the first mismatch
(``unbound`` for
a routine without a SPYRES counterpart).
The label of a sample is its file name without ``_state_sample.replay``.

The committed output is ``state_scorecard.tsv`` beside this script;
``--check`` regenerates it in memory and fails when it differs. The Rust
test ``committed_scorecard_matches_samples``
(``crates/spyres-replay-state/tests/state/main.rs``) makes the same
comparison in the workspace test run.

Usage::

    python benchmarks/fortran_mesa/replay/state_scorecard.py [--check]
        [--binary <path to spyres-replay-state>]
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[2]
SAMPLES = REPO / "crates" / "spyres-replay-state" / "tests" / "data"
SUFFIX = "_state_sample.replay"
OUT = HERE / "state_scorecard.tsv"


def samples(directory: pathlib.Path) -> list[pathlib.Path]:
    """Committed state samples, in name order."""
    return sorted(directory.glob("*" + SUFFIX))


def replay_command(binary: str | None) -> list[str]:
    """The replay binary, or ``cargo run`` of it."""
    if binary:
        return [binary]
    return [
        "cargo",
        "run",
        "--quiet",
        "--release",
        "-p",
        "spyres-replay-state",
        "--bin",
        "spyres-replay-state",
        "--",
    ]


def scorecard(binary: str | None, directory: pathlib.Path) -> str:
    """The scorecard TSV of every sample in ``directory``.

    Raises:
        SystemExit: when the binary reports a malformed sample (status 2)
            or there is no sample.
    """
    found = samples(directory)
    if not found:
        raise SystemExit(f"no *{SUFFIX} in {directory}")
    with tempfile.TemporaryDirectory() as tmp:
        tsv = pathlib.Path(tmp) / "scorecard.tsv"
        for path in found:
            label = path.name.removesuffix(SUFFIX)
            # Status 1 means some call is not identical: a result, not a
            # failure.
            run = subprocess.run(
                [
                    *replay_command(binary),
                    str(path),
                    "--scorecard",
                    str(tsv),
                    "--label",
                    label,
                ],
                cwd=REPO,
                stdout=subprocess.DEVNULL,
                check=False,
            )
            if run.returncode not in (0, 1):
                raise SystemExit(f"{path.name}: replay status {run.returncode}")
        return tsv.read_text(encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """Writes or checks ``state_scorecard.tsv``; returns the exit status."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--binary", help="spyres-replay-state executable")
    ap.add_argument("--samples", type=pathlib.Path, default=SAMPLES)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument(
        "--check",
        action="store_true",
        help="fail when the committed scorecard differs",
    )
    args = ap.parse_args(argv)
    text = scorecard(args.binary, args.samples)
    if args.check:
        old = args.out.read_text(encoding="utf-8") if args.out.exists() else ""
        if old != text:
            print(
                f"{args.out} is stale; rerun without --check", file=sys.stderr
            )
            return 1
        print(f"{args.out}: up to date")
        return 0
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text.splitlines()) - 1} routine rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
