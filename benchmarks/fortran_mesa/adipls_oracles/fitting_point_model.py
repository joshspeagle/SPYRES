#!/usr/bin/env python3
"""Model arrays for the fitting-point reset oracle rows (#1489).

  extract <bundle .amdl.bin> <out .tsv>   (x, aa rows 1-5 and 10, data) as hex
  bin <in .tsv> <out .bin>                the binary file adipls_oracle_driver reads

`extract` writes only the rows ADIPLS reads. Rows 6 to 9 of `aa` hold
uninitialised memory in MESA's arrays (see README.md, Findings), and
`bin` sets them to zero.
"""

import struct
import sys


def extract(src: str, tsv: str) -> None:
    raw = open(src, "rb").read()
    n, iaa = struct.unpack("<ii", raw[:8])
    assert iaa == 10
    vals = struct.unpack(f"<{8 + n + 10 * n}d", raw[8 : 8 + 8 * (8 + n + 10 * n)])
    data, x, aa = vals[:8], vals[8 : 8 + n], vals[8 + n :]
    h = lambda v: "%016X" % struct.unpack("<Q", struct.pack("<d", v))[0]
    with open(tsv, "w") as f:
        f.write("DATA\t" + "\t".join(h(v) for v in data) + "\n")
        for k in range(n):
            col = aa[10 * k : 10 * k + 10]
            f.write("\t".join([h(x[k])] + [h(col[r]) for r in (0, 1, 2, 3, 4, 9)]) + "\n")


def to_bin(tsv: str, out: str) -> None:
    lines = [ln.rstrip("\n").split("\t") for ln in open(tsv)]
    data = [int(v, 16) for v in lines[0][1:]]
    rows = lines[1:]
    buf = bytearray(struct.pack("<ii", len(rows), 10))
    for v in data:
        buf += struct.pack("<Q", v)
    for r in rows:
        buf += struct.pack("<Q", int(r[0], 16))
    for r in rows:
        q = [int(v, 16) for v in r[1:]]
        for v in q[:5] + [0, 0, 0, 0] + [q[5]]:
            buf += struct.pack("<Q", v)
    open(out, "wb").write(buf)


if __name__ == "__main__":
    cmd, a, b = sys.argv[1:4]
    {"extract": extract, "bin": to_bin}[cmd](a, b)
