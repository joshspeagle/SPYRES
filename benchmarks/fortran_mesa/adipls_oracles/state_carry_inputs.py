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
  trial.gsm    four-record trial grand summary (orders 1 to 4, sigma**2
               556 + 5 order), gfortran unformatted sequential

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
    return "".join(
        f"{k + 1}\t{'T' if k == 0 else 'F'}\tmodel.bin\t-\t{controls(*row)}\n"
        for k, row in enumerate(rows)
    )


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
    (out / "trial.gsm").write_bytes(trial_file())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
