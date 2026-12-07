#!/usr/bin/env python3
"""Section and initial value of module variables in a MESA gfortran object.

MESA 26.4.1 is built with `-finit-real=snan` (`utils/makefile_header:132`).
Whether a module-level real holds `7FF4000000000000` or zero in the reference
process depends on the symbol: some are placed in `.data` with the signalling
NaN, others in `.bss` (zero), and the declaration does not predict which.
This probe reads the object itself.

Usage:
    objvar_probe.py <object.o> <substring> [<substring> ...]

For every symbol whose name contains one of the substrings (case-insensitive)
it prints name, a type letter (`D` for `.data`, `B` for `.bss`), size in
bytes and, for `.data` symbols, the first 8-byte word as a big-endian hex
string and the number of distinct words in the first 4 KiB. A `.data` symbol
shorter than 8 bytes prints its whole value instead, marked as shorter than
one word. Requires `objdump`. Exits
nonzero when a substring matches no symbol, a matched symbol lives in any
other section, or a `.data` symbol reaches past the section contents.
"""

from __future__ import annotations

import re
import subprocess
import sys


def data_section(obj: str) -> bytearray:
    """Contents of `.data`, indexed by section offset."""
    headers = subprocess.run(
        ["objdump", "-h", obj], check=True, capture_output=True, text=True
    ).stdout
    if not re.search(r"\s\.data\s", headers):
        return bytearray()
    dump = subprocess.run(
        ["objdump", "-s", "-j", ".data", obj],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    data = bytearray()
    for line in dump.splitlines():
        m = re.match(r" ([0-9a-f]+) ((?:[0-9a-f]{2,8} ?){1,4})", line)
        if m is None:
            continue
        off = int(m.group(1), 16)
        chunk = bytes.fromhex(m.group(2).replace(" ", ""))
        if len(data) < off + len(chunk):
            data.extend(b"\0" * (off + len(chunk) - len(data)))
        data[off : off + len(chunk)] = chunk
    return data


def object_symbols(obj: str) -> list[tuple[str, str, int, int]]:
    """`(name, section, value, size)` of the object's data symbols.

    Read from `objdump -t`, whose section column is the symbol's real
    section (`.data`, `.bss`, `.data.rel.local`, ...), not a guess from `nm`.
    """
    out = subprocess.run(
        ["objdump", "-t", obj], check=True, capture_output=True, text=True
    ).stdout
    syms = []
    for line in out.splitlines():
        m = re.match(
            r"([0-9a-f]+)\s+\S+\s+(?:\S+\s+)?O\s+(\S+)\s+([0-9a-f]+)\s+(\S+)$",
            line,
        )
        if m is None:
            continue
        syms.append(
            (m.group(4), m.group(2), int(m.group(1), 16), int(m.group(3), 16))
        )
    return syms


def main(argv: list[str]) -> int:
    """Prints one line per matching symbol; nonzero when anything is off.

    Fails (exit 1) when a pattern matches no symbol, when a symbol that is
    neither `.data` nor `.bss` is matched, and when a `.data` symbol reaches
    past the section contents.
    """
    if len(argv) < 3:
        print(__doc__)
        return 2
    obj, pats = argv[1], [p.lower() for p in argv[2:]]
    data = data_section(obj)
    symbols = object_symbols(obj)
    status = 0
    for pat in pats:
        if not any(pat in name.lower() for name, _, _, _ in symbols):
            print(f"ERROR: no symbol matches `{pat}` in {obj}", file=sys.stderr)
            status = 1
    for name, sect, addr, size in symbols:
        if not any(p in name.lower() for p in pats):
            continue
        extra = ""
        if sect == ".data":
            if addr + size > len(data):
                print(f"ERROR: {name} reads past .data", file=sys.stderr)
                status = 1
                continue
            first = bytes(data[addr : addr + min(size, 8)])[::-1].hex().upper()
            if size < 8:
                # A logical or integer(4) flag, say: no 8-byte word to count.
                extra = f"{first} ({size}-byte value, shorter than one word)"
            else:
                words = {
                    bytes(data[addr + i : addr + i + 8])
                    for i in range(0, min(size, 4096) - 7, 8)
                }
                extra = f"{first} (distinct words in first 4 KiB: {len(words)})"
        elif sect != ".bss":
            print(
                f"ERROR: {name} is in {sect}, not .data or .bss",
                file=sys.stderr,
            )
            status = 1
            continue
        kind = "D" if sect == ".data" else "B"
        print(f"{name}\t{kind}\tsize={size}\t{extra}")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv))
