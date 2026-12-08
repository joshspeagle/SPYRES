# SPDX-License-Identifier: GPL-3.0-or-later
"""Write or check the stored models of the five committed ADIPLS tap rows.

`extract` reads the five `call_*.amdl.bin` files the tap rows replay from a
`mesa_adipls_captures` bundle and writes them, with their `calls.tsv` rows,
to `data/tap_inputs/` as text (every IEEE-754 binary64 word as hex, no
arithmetic). `check` rebuilds the binary payload from the text and compares
its SHA-256 with the bundle's file.

Usage:
    python3 -I tap_inputs.py extract <captures_dir>
    python3 -I tap_inputs.py check <captures_dir>

File format of `<case>__<file>.amdl.tsv`: `NN<TAB>nn<TAB>iaa`, then
`DATA` and the 8 words of `data(1:8)`, then one line per mesh point with
`x(n)` followed by the `iaa` words of `aa(1:iaa, n)`.
"""

import hashlib
import pathlib
import struct
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "data" / "tap_inputs"
ROWS = (
    ("astero_adipls", 1),
    ("example_astero", 29),
    ("fast_scan_grid", 211),
    ("surface_effects", 2),
    ("surface_effects", 4),
)


def _calls_row(captures: pathlib.Path, case: str, call_id: int):
    lines = (captures / case / "a0tap" / "calls.tsv").read_text().split("\n")
    row = next(
        ln for ln in lines[1:] if ln and ln.split("\t")[0] == str(call_id)
    )
    return lines[0], row


def _to_text(raw: bytes) -> str:
    nn, iaa = struct.unpack("<ii", raw[:8])
    words = struct.unpack(f"<{(len(raw) - 8) // 8}Q", raw[8:])
    assert len(words) == 8 + nn + iaa * nn
    hexw = [f"{w:016X}" for w in words]
    out = [f"NN\t{nn}\t{iaa}", "DATA\t" + "\t".join(hexw[:8])]
    for n in range(nn):
        aa = hexw[8 + nn + n * iaa : 8 + nn + (n + 1) * iaa]
        out.append("\t".join([hexw[8 + n], *aa]))
    return "\n".join(out) + "\n"


def _to_bin(text: str) -> bytes:
    lines = text.rstrip("\n").split("\n")
    _, nn, iaa = lines[0].split("\t")
    nn, iaa = int(nn), int(iaa)
    data = [int(w, 16) for w in lines[1].split("\t")[1:]]
    xs, aas = [], []
    for ln in lines[2:]:
        f = ln.split("\t")
        xs.append(int(f[0], 16))
        aas.extend(int(w, 16) for w in f[1:])
    words = data + xs + aas
    return struct.pack("<ii", nn, iaa) + struct.pack(f"<{len(words)}Q", *words)


def main(argv):
    if len(argv) != 3 or argv[1] not in ("extract", "check"):
        raise SystemExit(__doc__)
    captures = pathlib.Path(argv[2])
    rows = []
    header = None
    for case, call_id in ROWS:
        header, row = _calls_row(captures, case, call_id)
        rows.append(row)
        name = row.split("\t")[5]
        raw = (captures / case / "a0tap" / name).read_bytes()
        target = OUT / f"{case}__{name.replace('.amdl.bin', '.amdl.tsv')}"
        if argv[1] == "extract":
            OUT.mkdir(parents=True, exist_ok=True)
            target.write_text(_to_text(raw))
        back = _to_bin(target.read_text())
        same = (
            hashlib.sha256(back).hexdigest() == hashlib.sha256(raw).hexdigest()
        )
        print(
            f"{target.name}: {'identical' if same else 'DIFFERS'} "
            f"sha256={hashlib.sha256(raw).hexdigest()}"
        )
        if not same:
            raise SystemExit(1)
    text = header + "\n" + "\n".join(rows) + "\n"
    if argv[1] == "extract":
        (OUT / "calls.tsv").write_text(text)
    elif (OUT / "calls.tsv").read_text() != text:
        raise SystemExit("calls.tsv differs")


if __name__ == "__main__":
    main(sys.argv)
