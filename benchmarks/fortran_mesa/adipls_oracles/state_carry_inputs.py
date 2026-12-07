#!/usr/bin/env python3
"""Inputs of the two-call state rows (#1504), derived from fitting_point_reset/.

  state_carry_inputs.py <data/ directory>

Writes into <data>/state_carry/:
  pruned_X.in  pruned_B.in with ibotbc = 0 (truncated model, xtrnct 0.1)
  pruned_V.in  pruned_X.in with ivarf = 3
  pruned_I.in  pruned_E.in with unit 10 = trial.gsm and itsord = 1
  calls_X.list four calls, degrees 1, 0, 1, 0 (scan of sigma**2 540 to 700)
  calls_S.list two calls, degrees 0 and 2 (pruned_X.in)
  calls_I.list three calls: scan (itrsig 1), trial (itrsig 2), trial again
  calls_T.list two scans of degree 1 (pruned_X.in): model A (data(8) = 20,
               so res_adimod sets iturpr = 8), then the model of the other
               rows (data(8) = 0)
  pruned_N.in  pruned_X.in without truncation (xtrnct 0), itmax 0, nfmode 11
               and unit 4 = ttt.amde (opened because nfmode >= 10)
  calls_N.list two scans of degree 1 (pruned_N.in), the second on the same
               model
  trial.gsm    four-record trial grand summary (orders 1 to 4, sigma**2
               556 + 5 order), gfortran unformatted sequential

  state_carry_inputs.py model-a <data/ directory> <out.bin>
Writes model A as the driver's binary model file: the model of
fitting_point_reset/ with data(8) = 20 and aa(6, n) = 1 (g/gtilde, read when
data(8) selects it); the other rows are those of model.tsv.

Run inputs only: every expected value comes from the MESA driver output.
"""

import struct
import sys
from pathlib import Path


def replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) == 1, old
    return text.replace(old, new)


def controls(el: int, itrsig: int, iscan: int) -> str:
    """The 24 control fields `adipls_oracle_driver` reads (hex reals, ints).

    Values are those of `set_adipls_controls` for `nsel = 1`, `els1 = el`,
    `dels = 1`, `sig1 = 540`, `sig2 = 700`, `dfsig = 1.995e12`, `nsig = 2`.
    """
    degree = {
        0: "0000000000000000",
        1: "3FF0000000000000",
        2: "4000000000000000",
    }[el]
    reals = [degree, degree, "3FF0000000000000", "0000000000000000",
             "0000000000000000", "4080E00000000000", "4085E00000000000",
             "427D07F442E00000", "0000000000000000", "BFF0000000000000",
             "0000000000000000", "BFF0000000000000"]
    ints = ["1", "1", "1", str(itrsig), "2", "1", "1", str(iscan),
            "0", "0", "0", "0"]
    return "\t".join(reals + ints)


def call_list(rows) -> str:
    """Call lines; a row is (el, itrsig, iscan) or with a model file name.

    The model is read again (`stored` T) when its name differs from the
    previous call's.
    """
    out = []
    prev = None
    for k, row in enumerate(rows):
        model = row[3] if len(row) == 4 else "model.bin"
        stored = "T" if model != prev else "F"
        out.append(
            f"{k + 1}\t{stored}\t{model}\t-\t{controls(*row[:3])}\n"
        )
        prev = model
    return "".join(out)


def model_a_bin(data: Path, dest: Path) -> None:
    """Writes model A (see the module docstring) as the driver's binary."""
    lines = [
        ln.rstrip("\n").split("\t")
        for ln in (data / "fitting_point_reset" / "model.tsv").open()
    ]
    words = [int(v, 16) for v in lines[0][1:]]
    words[7] = struct.unpack("<Q", struct.pack("<d", 20.0))[0]
    rows = lines[1:]
    one = struct.unpack("<Q", struct.pack("<d", 1.0))[0]
    buf = bytearray(struct.pack("<ii", len(rows), 10))
    for v in words:
        buf += struct.pack("<Q", v)
    for r in rows:
        buf += struct.pack("<Q", int(r[0], 16))
    for r in rows:
        q = [int(v, 16) for v in r[1:]]
        for v in q[:5] + [one, 0, 0, 0] + [q[5]]:
            buf += struct.pack("<Q", v)
    dest.write_bytes(bytes(buf))


def trial_file() -> bytes:
    buf = bytearray()
    for k in range(1, 5):
        cs = [0.0] * 50
        cs[1] = 2.0
        cs[18] = float(k)
        cs[19] = 556.0 + 5.0 * k
        cs[24] = 1.0
        rec = struct.pack("<50d", *cs)
        buf += struct.pack("<i", len(rec)) + rec + struct.pack("<i", len(rec))
    return bytes(buf)


def main(data: Path) -> None:
    src = data / "fitting_point_reset"
    out = data / "state_carry"
    out.mkdir(exist_ok=True)
    pruned_b = (src / "pruned_B.in").read_text()
    pruned_e = (src / "pruned_E.in").read_text()
    x = replace_once(pruned_b, "1,,1,,,,,,,,,,,,,\n", "1,,0,,,,,,,,,,,,,\n")
    v = replace_once(x, "1,,,,,,,,,,,,,,,\n", "1,3,,,,,,,,,,,,,,\n")
    i = replace_once(pruned_e, "-1 ''\n", "10 'trial.gsm'\n-1 ''\n")
    i = replace_once(i, ",,,,,-1,,,,,,,,,,,,,,\n", ",,,,,1,,,,,,,,,,,,,,\n")
    n = replace_once(x, "0.1,,1,,,,,,,,,,,,,,,,,,,,\n", "0,,1,,,,,,,,,,,,,,,,,,,,\n")
    n = replace_once(n, "5,0,0.02,,,,,,,,,,,,,,\n", "5,0,0.02,,,,0,,,,,,,,,,\n")
    n = replace_once(n, "1,,,,,,,,,,,,,,,\n", "1,,,,11,,,,,,,,,,,\n")
    n = replace_once(n, "-1 ''\n", "4  'ttt.amde'\n-1 ''\n")
    (out / "pruned_N.in").write_text(n)
    (out / "calls_N.list").write_text(call_list([(1, 1, 61), (1, 1, 61)]))
    (out / "pruned_X.in").write_text(x)
    (out / "pruned_V.in").write_text(v)
    (out / "pruned_I.in").write_text(i)
    (out / "calls_X.list").write_text(
        call_list([(1, 1, 61), (0, 1, 61), (1, 1, 61), (0, 1, 61)])
    )
    (out / "calls_S.list").write_text(call_list([(0, 1, 61), (2, 1, 61)]))
    (out / "calls_I.list").write_text(
        call_list([(0, 1, 61), (0, 2, 1), (0, 2, 1)])
    )
    (out / "calls_T.list").write_text(
        call_list([(1, 1, 61, "modelA.bin"), (1, 1, 61, "model.bin")])
    )
    (out / "trial.gsm").write_bytes(trial_file())


if __name__ == "__main__":
    if sys.argv[1] == "model-a":
        model_a_bin(Path(sys.argv[2]), Path(sys.argv[3]))
    else:
        main(Path(sys.argv[1]))
