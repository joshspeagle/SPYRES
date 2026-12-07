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
it prints name, `nm` type letter (`D` data, `B` bss), size in bytes and, for
`.data` symbols, the first 8-byte word as a big-endian hex string and the
number of distinct words in the first 4 KiB. Requires `nm` and `objdump`.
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


def main(argv: list[str]) -> int:
    """Prints one line per matching symbol."""
    if len(argv) < 3:
        print(__doc__)
        return 2
    obj, pats = argv[1], [p.lower() for p in argv[2:]]
    data = data_section(obj)
    symbols = subprocess.run(
        ["nm", "-S", obj], check=True, capture_output=True, text=True
    ).stdout.splitlines()
    for line in symbols:
        f = line.split()
        if len(f) != 4 or not any(p in f[3].lower() for p in pats):
            continue
        addr, size, kind, name = int(f[0], 16), int(f[1], 16), f[2], f[3]
        extra = ""
        if kind == "D":
            first = bytes(data[addr : addr + 8])[::-1].hex().upper()
            words = {
                bytes(data[addr + i : addr + i + 8])
                for i in range(0, min(size, 4096), 8)
            }
            extra = f"{first} (distinct words in first 4 KiB: {len(words)})"
        print(f"{name}\t{kind}\tsize={size}\t{extra}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
