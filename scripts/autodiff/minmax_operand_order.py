#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the operand order of ``maxsd``/``minsd`` in MESA's compiled auto_diff.

gfortran chooses the destination and source operand of ``maxsd``/``minsd`` per
call site, and the choice decides the result for NaN and signed-zero ties
(``maxsd src, dst`` returns ``dst > src ? dst : src``). For each module in
``auto_diff/make/*.o`` this script disassembles the eight routines
``{max,min}_{self_real,self_int,real_self,int_self}``, follows the loads that
feed the instruction, and reports which operand is the destination (the dual's
value ``x%val``, the real argument, or the converted integer).

It checks that the integer routines agree with
``translate_mesa_dual.INT_MINMAX_DST_FIRST`` and exits non-zero otherwise.

Usage::

    python scripts/autodiff/minmax_operand_order.py --mesa-dir <built MESA>
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import translate_mesa_dual as t  # noqa: E402

ROUTINES = [
    f"{op}_{kind}"
    for op in ("max", "min")
    for kind in ("self_real", "self_int", "real_self", "int_self")
]
# Position (0-based) of the dual among the Fortran arguments.
DUAL_POS = {"self_real": 0, "self_int": 0, "real_self": 1, "int_self": 1}


def _disassemble(obj: Path, sym: str) -> str:
    return subprocess.run(
        ["objdump", "-dr", "--no-show-raw-insn", str(obj), f"--disassemble={sym}"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def operands(obj: Path, module: str, routine: str) -> tuple[str, str, str]:
    """Return ``(instruction, destination base, source base)`` of the sole
    ``maxsd``/``minsd`` of a routine, as ``rXX`` base registers of the loads
    that feed them, with ``INT`` marking a converted integer."""
    reg: dict[str, str] = {}
    mem: dict[int, str] = {}
    found: list[tuple[str, str, str]] = []

    def load(s: str) -> str:
        if s.startswith("%xmm"):
            return reg.get(s, "?")
        m = re.match(r"(-?0x[0-9a-f]+|-?\d*)\((%r\w+)\)", s)
        if not m:
            return "?"
        off = int(m.group(1), 16) if m.group(1).startswith(("0x", "-0x")) else int(m.group(1) or 0)
        if m.group(2) == "%rsp":
            return mem.get(off, "?")
        return m.group(2) if off == 0 else f"{m.group(2)}+{off}"

    for line in _disassemble(obj, f"__{module}_module_MOD_{routine}").splitlines():
        m = re.match(r"\s*[0-9a-f]+:\s+(\w+)\s*(.*)", line)
        if not m:
            continue
        op = m.group(1)
        a = [x.strip() for x in re.split(r",(?![^()]*\))", m.group(2).split("#")[0].strip())] if m.group(2).strip() else []
        if op in ("movsd", "movapd", "movaps", "movq") and len(a) == 2:
            v = load(a[0])
            if a[1].startswith("%xmm"):
                reg[a[1]] = v
            else:
                mm = re.match(r"(-?0x[0-9a-f]+|-?\d*)\(%rsp\)", a[1])
                if mm:
                    off = int(mm.group(1), 16) if mm.group(1).startswith(("0x", "-0x")) else int(mm.group(1) or 0)
                    mem[off] = v
        elif op == "cvtsi2sdl":
            reg[a[1]] = "INT" + load(a[0])
        elif op == "pxor":
            reg[a[1]] = "0"
        elif op in ("maxsd", "minsd"):
            found.append((op, load(a[1]), load(a[0])))
            reg[a[1]] = "RES"
        elif op in ("subsd", "mulsd", "addsd", "divsd") and len(a) == 2:
            reg[a[1]] = "tmp"
        elif op == "call":
            reg = {k: "clob" for k in reg}
    if len(found) != 1:
        raise ValueError(f"{module}.{routine}: expected one maxsd/minsd, found {found}")
    return found[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesa-dir", type=Path, required=True)
    a = ap.parse_args()
    obj_dir = a.mesa_dir / "auto_diff" / "make"
    bad = 0
    for module, want_first in t.INT_MINMAX_DST_FIRST.items():
        obj = obj_dir / f"{module}_module.o"
        print(f"== {module}")
        for r in ROUTINES:
            op, dst, src = operands(obj, module, r)
            print(f"  {r:15} {op} dst={dst:10} src={src}")
        for r in ("max_self_int", "max_int_self", "min_self_int", "min_int_self"):
            op, dst, src = operands(obj, module, r)
            first = dst.startswith("INT")
            if first != want_first or not (src.startswith("INT") or dst.startswith("INT")):
                print(f"  MISMATCH {module}.{r}: dst={dst} src={src}, table says {want_first}")
                bad += 1
    print("table agrees with the objects" if not bad else f"{bad} mismatches")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
