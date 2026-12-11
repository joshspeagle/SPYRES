#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the `rates_data` fixture of `crates/spyres-rates/tests/rates_state.rs`.

Copies, unchanged, `weak_info.list`, `skip_warnings.list`,
`rate_tables/weak_rate_list.txt` and `rate_tables/S13_r_be7_wk_li7.h5` from
`$MESA_DIR/data/rates_data` (MESA release 26.4.1), and writes
`weakreactions.tables` as the first `NUM` reactions of MESA's file: the header,
the count line with `462` replaced by `NUM`, and the records
`private_load_weak_tables` reads for reactions 1..NUM
(`rates/private/load_weak.f90:194-276`). `NUM` is even, so every pair block
is whole.

Usage: python scripts/data/make_rates_state_fixture.py --mesa-dir $MESA_DIR
"""

import argparse
import pathlib
import shutil

NUM = 40
OUT = pathlib.Path("crates/spyres-rates/tests/data/rates_state/rates_data")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesa-dir", required=True)
    args = ap.parse_args()
    src = pathlib.Path(args.mesa_dir) / "data" / "rates_data"
    (OUT / "rate_tables").mkdir(parents=True, exist_ok=True)
    for rel in [
        "weak_info.list",
        "skip_warnings.list",
        "rate_tables/weak_rate_list.txt",
        "rate_tables/S13_r_be7_wk_li7.h5",
    ]:
        shutil.copyfile(src / rel, OUT / rel)
    lines = (src / "weakreactions.tables").read_bytes().split(b"\n")
    k = 0
    while not lines[k].startswith(b"="):
        k += 1
    k += 1  # skip_line
    count_line = k + 1
    k = count_line + 1
    for i in range(1, NUM + 1):
        k += 1  # skip_line
        if i % 2 == 1:
            k += 2 + 2 + 2  # two skips, lhs1/rhs1, lhs2/rhs2, two skips
        k += 3 * (1 + 11)  # skip_line + 11 table rows, three tables
    out = lines[:k]
    old = out[count_line]
    assert b" 462 rates total" in old, old
    out[count_line] = old.replace(b" 462 rates", b" %d rates" % NUM, 1)
    (OUT / "weakreactions.tables").write_bytes(b"\n".join(out) + b"\n")


if __name__ == "__main__":
    main()
