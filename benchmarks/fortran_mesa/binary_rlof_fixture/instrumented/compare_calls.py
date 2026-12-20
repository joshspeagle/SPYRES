#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Call-by-call comparison of the every-call MESA and SPYRES dumps (#342).

Inputs come from ``run_every_call_dump.py`` (MESA: ``mesa.stepdump`` and
``work/run.log``) and from
``crates/spyres-binary/examples/binary_rlof_every_call_dump.rs`` (SPYRES:
``dump.txt`` and ``trace.jsonl``). Only star 1 (the donor) is read.

Subcommands::

    compare_calls.py calls   MESA.stepdump SPYRES.dump
        CALL records (dt, residual_norm, max_residual) of every solver call,
        in hexadecimal, with the relative difference.
    compare_calls.py records MESA.stepdump SPYRES.dump [--calls 23,44]
        Per call, the number of differing STATE/DM/AUX/EQU values, the
        differing columns and zone range, and the first difference.
    compare_calls.py zones   MESA.stepdump SPYRES.dump CALL RECORD COLUMN
        Per zone, the two values of one column and their ULP distance.
    compare_calls.py classify MESA_run.log SPYRES_trace.jsonl
        Per model-2 call: bound, give-up subtype or fr_hard on each side.

Every subcommand fails closed: different call counts (unless
``--allow-length-mismatch``), zone sets or row lengths exit with an error
instead of reading as no difference.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from typing import Any

Call = dict[str, Any]

RECORDS = ("STATE", "DM", "AUX", "EQU")


def _f(h: str) -> float:
    return float(struct.unpack(">d", bytes.fromhex(h))[0])


def _ulps(a: str, b: str) -> int:
    ib = int(struct.unpack(">q", bytes.fromhex(b))[0])
    return ib - int(struct.unpack(">q", bytes.fromhex(a))[0])


def load(path: str) -> list[Call]:
    """Returns the donor's solver calls of a dump, in order.

    Each call is ``{"call": [dt, residual_norm, max_residual], RECORD:
    {zone: [hex, ...]}}``.
    """
    calls: list[Call] = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            p = line.split()
            if not p or p[0] not in ("CALL", *RECORDS) or p[1] != "1":
                continue
            if p[0] == "CALL":
                calls.append({"call": p[3:6], **{r: {} for r in RECORDS}})
            elif calls:
                calls[-1][p[0]][int(p[3])] = p[4:]
    return calls


class ShapeMismatch(SystemExit):
    """The two dumps do not hold the same calls, zones or columns."""


def check_call_counts(
    mesa: list[Call], spy: list[Call], allow_mismatch: bool = False
) -> tuple[list[Call], list[Call]]:
    """Raises unless both dumps hold the same number of donor calls; with
    ``allow_mismatch``, warns and returns the common prefix instead."""
    if len(mesa) != len(spy):
        msg = f"call counts differ: MESA {len(mesa)}, SPYRES {len(spy)}"
        if not allow_mismatch:
            raise ShapeMismatch(
                msg + " (--allow-length-mismatch compares the common prefix)"
            )
        n = min(len(mesa), len(spy))
        print(f"WARNING: {msg}; comparing the first {n}")
        return mesa[:n], spy[:n]
    return mesa, spy


def check_call_shape(m: Call, s: Call, c: int, rec: str) -> None:
    """Raises unless call ``c`` holds the same zones and row lengths of
    ``rec`` in both dumps."""
    mk, sk = set(m[rec]), set(s[rec])
    if mk != sk:
        only_m = sorted(mk - sk)[:5]
        only_s = sorted(sk - mk)[:5]
        raise ShapeMismatch(
            f"call {c} {rec}: zone sets differ (MESA {len(mk)}, SPYRES "
            f"{len(sk)}; only in MESA {only_m}, only in SPYRES {only_s})"
        )
    for k in sorted(mk):
        if len(m[rec][k]) != len(s[rec][k]):
            raise ShapeMismatch(
                f"call {c} {rec} zone {k}: row lengths differ (MESA "
                f"{len(m[rec][k])}, SPYRES {len(s[rec][k])})"
            )


def cmd_calls(mesa: list[Call], spy: list[Call]) -> None:
    print(f"calls: {len(mesa)}")
    print(
        "call\tdt\tresidual_norm MESA\tSPYRES\trel"
        "\tmax_residual MESA\tSPYRES\trel"
    )
    for i, (m, s) in enumerate(zip(mesa, spy, strict=True), 1):
        dt = (
            "eq"
            if m["call"][0] == s["call"][0]
            else f"{m['call'][0]}/{s['call'][0]}"
        )
        cols = [str(i), dt]
        for j in (1, 2):
            a, b = _f(m["call"][j]), _f(s["call"][j])
            rel = (b - a) / abs(a) if a else b - a
            cols += [m["call"][j], s["call"][j], f"{rel:.3e}"]
        print("\t".join(cols))


def cmd_records(mesa: list[Call], spy: list[Call], calls: list[int]) -> None:
    for c in calls:
        m, s = mesa[c - 1], spy[c - 1]
        out = [
            f"call {c}: CALL " + ("eq" if m["call"] == s["call"] else "differs")
        ]
        for rec in RECORDS:
            check_call_shape(m, s, c, rec)
            n, first, cols, zones = 0, None, set(), set()
            for k, a in m[rec].items():
                for j, (x, y) in enumerate(zip(a, s[rec][k], strict=True)):
                    if x != y:
                        n += 1
                        cols.add(j)
                        zones.add(k)
                        first = first or (k, j, x, y)
            zr = (min(zones), max(zones)) if zones else None
            out.append(
                f"{rec}: n={n} cols={sorted(cols)} zones={zr} first={first}"
            )
        print(" | ".join(out))


def cmd_zones(
    mesa: list[Call], spy: list[Call], call: int, rec: str, col: int, limit: int
) -> None:
    check_call_shape(mesa[call - 1], spy[call - 1], call, rec)
    if not mesa[call - 1][rec]:
        raise ShapeMismatch(f"call {call} has no {rec} records")
    width = len(next(iter(mesa[call - 1][rec].values())))
    if not 0 <= col < width:
        raise ShapeMismatch(f"{rec} has {width} columns; column {col} is out")
    rows = []
    for k in sorted(mesa[call - 1][rec]):
        a = mesa[call - 1][rec][k][col]
        b = spy[call - 1][rec][k][col]
        if a != b:
            rows.append((k, a, b, _ulps(a, b)))
    worst = max((abs(r[3]) for r in rows), default=0)
    print(f"{len(rows)} zones differ; max |ulp| = {worst}")
    for k, a, b, u in rows[:limit]:
        print(
            k, a, b, u, f"{(_f(b) - _f(a)) / abs(_f(a)):.3e}" if _f(a) else ""
        )


def mesa_classes(run_log: str) -> list[str]:
    """Model-2 retry classes in MESA's terminal output."""
    lines = open(run_log, encoding="utf-8").read().splitlines()
    start = next(
        i
        for i, line in enumerate(lines)
        if re.search(r"s% num_retries\s+3$", line)
    )
    out = []
    for line in lines[start:]:
        if line.startswith(" retry because of fr_hard"):
            out.append("fr_hard")
        elif line.startswith(" retry: "):
            r = line[len(" retry: ") :].strip()
            if "hydro_mtx" in r:
                out.append("bound")
            else:
                out.append("giveup:" + re.sub(r"\s+-- give up.*", "", r))
    return out


def spyres_classes(trace: str) -> list[str]:
    """Model-2 retry classes in a SPYRES step trace."""
    out: list[str | None] = []
    with open(trace, encoding="utf-8") as fh:
        for line in fh:
            e = json.loads(line)
            if e.get("model") != 2:
                continue
            if e["event"] == "solver":
                out.append("fr_hard" if e["converged"] else None)
            elif e["event"] == "star_retry" and out and out[-1] is None:
                w = e["why"]
                if "hydro_mtx" in w:
                    out[-1] = "bound"
                else:
                    m = re.search(r"\((.*) -- give up\)", w) or re.search(
                        r"^(.*) -- give up", w
                    )
                    out[-1] = "giveup:" + (m.group(1) if m else w)
    return [c or "?" for c in out]


def cmd_classify(run_log: str, trace: str, first_call: int) -> None:
    mesa, spy = mesa_classes(run_log), spyres_classes(trace)
    if not mesa or not spy:
        raise ShapeMismatch(
            f"no model-2 retries found: MESA {len(mesa)}, SPYRES {len(spy)}"
        )
    print("call\tMESA\tSPYRES")
    for i in range(max(len(mesa), len(spy))):
        a = mesa[i] if i < len(mesa) else "-"
        b = spy[i] if i < len(spy) else "-"
        print(first_call + i, a, b, "" if a == b else "<-- differs", sep="\t")
    for name, c in (("MESA", mesa), ("SPYRES", spy)):
        print(
            f"{name}: fr_hard {c.count('fr_hard')}, bound {c.count('bound')}, "
            f"give-up {sum(x.startswith('giveup') for x in c)}"
        )
    if len(mesa) != len(spy):
        raise ShapeMismatch(
            f"model-2 call counts differ: MESA {len(mesa)}, SPYRES {len(spy)}"
        )
    if "?" in spy:
        raise ShapeMismatch("a SPYRES model-2 call has no retry class")


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("calls")
    p.add_argument("mesa")
    p.add_argument("spyres")
    p = sub.add_parser("records")
    p.add_argument("mesa")
    p.add_argument("spyres")
    p.add_argument("--calls", default=None, help="comma-separated, 1-based")
    for name in ("calls", "records"):
        sub.choices[name].add_argument(
            "--allow-length-mismatch",
            action="store_true",
            help="compare the common prefix when the call counts differ",
        )
    p = sub.add_parser("zones")
    p.add_argument("mesa")
    p.add_argument("spyres")
    p.add_argument("call", type=int)
    p.add_argument("record", choices=RECORDS)
    p.add_argument("column", type=int, help="0-based value column")
    p.add_argument("--limit", type=int, default=20)
    p = sub.add_parser("classify")
    p.add_argument("run_log")
    p.add_argument("trace")
    p.add_argument(
        "--first-call", type=int, default=45, help="first model-2 call"
    )
    a = ap.parse_args()
    if a.cmd == "classify":
        cmd_classify(a.run_log, a.trace, a.first_call)
        return
    mesa, spy = check_call_counts(
        load(a.mesa),
        load(a.spyres),
        getattr(a, "allow_length_mismatch", False),
    )
    if a.cmd == "calls":
        cmd_calls(mesa, spy)
    elif a.cmd == "records":
        calls = (
            [int(x) for x in a.calls.split(",")]
            if a.calls
            else list(range(1, len(mesa) + 1))
        )
        if not all(1 <= c <= len(mesa) for c in calls):
            raise ShapeMismatch(f"--calls must lie in 1..{len(mesa)}")
        cmd_records(mesa, spy, calls)
    else:
        if not 1 <= a.call <= len(mesa):
            raise ShapeMismatch(f"CALL must lie in 1..{len(mesa)}")
        cmd_zones(mesa, spy, a.call, a.record, a.column, a.limit)


if __name__ == "__main__":
    main()
