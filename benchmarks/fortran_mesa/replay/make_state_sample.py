#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cuts a small test sample from a state capture (``state_patch.py``).

Keeps the ``#`` header, ``RUN``, the ``SCHEMA`` lines of the state record
families, ``CONFIG EOS``, the ``SST_*`` records, and ``--calls`` complete
calls per routine, evenly spaced in file order (an entry record and its
exit record, matched by ``seq``; ``0`` leaves a routine out, with its
``SCHEMA`` and ``SST_`` lines). Nested calls keep their own pairs.

Usage::

    python make_state_sample.py <capture> <sample> [--calls 40] \\
        [--calls-for DO1_MLT_2=6 ...]
"""

from __future__ import annotations

import argparse
import pathlib

STATE = ("SIN_", "SOUT_", "SST_")


def main() -> None:
    """CLI entry point."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=pathlib.Path)
    p.add_argument("sample", type=pathlib.Path)
    p.add_argument("--calls", type=int, default=40)
    p.add_argument(
        "--calls-for",
        action="append",
        default=[],
        help="<FAMILY>=<n>: calls kept for one routine (records with whole "
        "columns are large); repeatable.",
    )
    args = p.parse_args()
    calls = {
        fam: int(n)
        for fam, n in (item.split("=", 1) for item in args.calls_for)
    }
    lines = args.capture.read_text(encoding="utf-8").splitlines()
    if sum(1 for ln in lines if ln == "RUN") != 1:
        raise SystemExit("sample needs a single-run capture")
    seqs: dict[str, list[str]] = {}
    for ln in lines:
        if ln.startswith("SIN_"):
            tok = ln.split(" ")
            seqs.setdefault(tok[0][4:], []).append(tok[5])
    keep: dict[str, set[str]] = {}
    for fam, s in seqs.items():
        n = calls.get(fam, args.calls)
        if n <= 0:  # routine left out of the sample
            keep[fam] = set()
            continue
        step = max(1, len(s) // n)
        keep[fam] = set(s[::step][:n])

    def kept(tag: str) -> bool:
        """Whether the sample keeps calls of the routine of ``tag``."""
        return bool(keep.get(tag.split("_", 1)[1]))

    out = []
    for ln in lines:
        tag = ln.split(" ", 1)[0]
        if ln.startswith("#") or ln == "RUN" or ln.startswith("CONFIG EOS"):
            out.append(ln)
        elif tag == "SCHEMA" and ln.split(" ")[1].startswith(STATE):
            if kept(ln.split(" ")[1]):
                out.append(ln)
        elif tag.startswith("SST_"):
            if kept(tag):
                out.append(ln)
        elif tag.startswith(("SIN_", "SOUT_")):
            fam = tag.split("_", 1)[1]
            if ln.split(" ")[5] in keep.get(fam, set()):
                out.append(ln)
    args.sample.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(
        f"{args.sample}: {len(out)} lines, "
        f"{sum(len(x) + 1 for x in out) / 1e3:.0f} kB"
    )


if __name__ == "__main__":
    main()
