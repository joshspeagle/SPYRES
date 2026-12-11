"""Reduce a run of ``srdist_oracle_driver`` to committed references (#171).

The driver (``srdist_oracle_driver.f90``) leaves ``call_<k>/`` directories
holding the files MESA 26.4.1's ``srdist`` wrote during call ``k`` and the
redistributed model ``redist.bin``. This script writes, into ``--out``:

* ``summary.tsv``: per call, the capture call number of the model file,
  ``nn`` of the new model, ``data(8)`` as
  big-endian IEEE-754 hex, a 64-bit FNV-1a hash of the little-endian bytes
  of ``xn(1:nn)`` and of each row ``an(i, 1:nn)``, ``i = 1..10`` (the
  driver fills the new arrays with a quiet NaN before the call, so the
  cells ``srdist`` leaves unset are NaN), and the FNV-1a hash
  and byte length of each text file the call left behind;
* ``call_001/``: the text files of the first call, byte for byte, so that a
  mismatch can be located.

Usage::

    python srdist_oracle_refs.py --run <run dir> --out <reference dir> \\
        [--models 1,5,9] [--no-first-call-files]
"""

from __future__ import annotations

import argparse
import shutil
import struct
from pathlib import Path

FILES = (
    "adipls.stdout",
    "ttt.redistrb.out",
    "ttt.adimesh",
    "ttt.xsi1",
    "ttt.xsi2",
)
ROWS = 10
FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3


def fnv1a64(data: bytes) -> int:
    """64-bit FNV-1a hash of ``data``."""
    h = FNV_OFFSET
    for b in data:
        h ^= b
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h


def read_xaa(path: Path) -> tuple[int, list[float], list[float], list[float]]:
    """Read ``int32 nn, iaa`` then ``data(8), x(nn), aa(iaa, nn)``."""
    raw = path.read_bytes()
    nn, iaa = struct.unpack_from("<2i", raw, 0)
    vals = struct.unpack_from(f"<{8 + nn + iaa * nn}d", raw, 8)
    data = list(vals[:8])
    x = list(vals[8 : 8 + nn])
    aa = list(vals[8 + nn :])
    assert iaa == 10
    return nn, data, x, aa


def hash_f64(vals: list[float]) -> str:
    """FNV-1a hash of the little-endian bytes of ``vals``, as 16 hex digits."""
    return f"{fnv1a64(struct.pack(f'<{len(vals)}d', *vals)):016X}"


def main() -> None:
    """Write ``summary.tsv`` and ``call_001/`` from a driver run."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--models",
        default="",
        help="comma-separated capture call numbers of the model files, in "
        "call order (default: 1, 2, ...)",
    )
    ap.add_argument(
        "--no-first-call-files",
        action="store_true",
        help="do not copy the first call's files",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    header = ["call", "model", "nn", "data_hex", "xn_fnv"]
    header += [f"an{i}_fnv" for i in range(1, ROWS + 1)]
    for f in FILES:
        header += [f"{f}:len", f"{f}:fnv"]
    lines = ["\t".join(header)]
    calls = sorted(args.run.glob("call_[0-9][0-9][0-9]"))
    models = [m for m in args.models.split(",") if m]
    if not models:
        models = [str(k) for k in range(1, len(calls) + 1)]
    assert len(models) == len(calls)
    for d, model in zip(calls, models, strict=True):
        nn, data, x, aa = read_xaa(d / "redist.bin")
        row = [str(int(d.name[5:])), model, str(nn)]
        row.append(",".join(struct.pack(">d", v).hex().upper() for v in data))
        row.append(hash_f64(x))
        for i in range(ROWS):
            row.append(hash_f64(aa[i::10]))
        for f in FILES:
            p = d / f
            if p.is_file():
                b = p.read_bytes()
                row += [str(len(b)), f"{fnv1a64(b):016X}"]
            else:
                row += ["-", "-"]
        lines.append("\t".join(row))
    (args.out / "summary.tsv").write_text("\n".join(lines) + "\n")
    if args.no_first_call_files:
        return
    first = args.out / "call_001"
    first.mkdir(exist_ok=True)
    for f in FILES:
        src = calls[0] / f
        if src.is_file():
            shutil.copyfile(src, first / f)


if __name__ == "__main__":
    main()
