"""Summarize word 7 of the ADIPLS short-summary records (#171).

Usage:
    python summarize.py <run dir> [<run dir> ...] > word7.tsv

Each run dir holds one directory per astero case made by run_case.sh. For
every case the script reads the records of unit 15 that the run kept
(ttt.adipls.ssm from the first ADIPLS call, fort.15 from the last) and, for a
tapped run, every sigout array write in ssm_tap.txt. It prints one row per
distinct word-7 value: run, case, source, record kind (model = ssmmod,
mode = ssummm), word 7 as IEEE-754 hex, the number of records holding it and
the index of the first of them.
"""

import collections
import pathlib
import struct
import sys


def unformatted_records(path: pathlib.Path) -> list[bytes]:
    """Return the payloads of a gfortran unformatted sequential file."""
    data = path.read_bytes()
    out = []
    i = 0
    while i < len(data):
        (n,) = struct.unpack("<i", data[i : i + 4])
        out.append(data[i + 4 : i + 4 + n])
        i += 8 + n
    return out


def kind(words: list[int]) -> str:
    """ssmmod starts with -1.0; ssummm starts with the degree (>= 0)."""
    return "model" if words[0] == 0xBFF0000000000000 else "mode"


def main() -> None:
    print(
        "# MESA 26.4.1 (c8c2026), MESA SDK x86_64-linux-26.6.1, "
        "GNU Fortran 15.2.0; see README.md"
    )
    print("run\tcase\tsource\tkind\tword7\trecords\tfirst")
    rows: list[tuple[str, str, str, int, str, str]] = []
    for run in map(pathlib.Path, sys.argv[1:]):
        for case in sorted(p for p in run.iterdir() if p.is_dir()):
            for name in ("ttt.adipls.ssm", "fort.15"):
                f = case / name
                if not f.is_file():
                    continue
                for k, rec in enumerate(unformatted_records(f), 1):
                    words = list(struct.unpack(f"<{len(rec) // 8}Q", rec))
                    rows.append(
                        (
                            run.name,
                            case.name,
                            name,
                            k,
                            kind(words),
                            f"{words[6]:016x}",
                        )
                    )
            tap = case / "ssm_tap.txt"
            if not tap.is_file():
                continue
            k = 0
            for line in tap.read_text().splitlines():
                tok = line.split()
                # seq line unit n words... address
                if tok[1] not in ("365", "366"):
                    continue
                k += 1
                words = [int(t, 16) for t in tok[4:-1]]
                rows.append(
                    (
                        run.name,
                        case.name,
                        "tap",
                        k,
                        kind(words),
                        f"{words[6]:016x}",
                    )
                )
    count: collections.Counter[tuple[str, ...]] = collections.Counter()
    first: dict[tuple[str, ...], int] = {}
    for run_name, case_name, source, k, knd, w7 in rows:
        key: tuple[str, ...] = (run_name, case_name, source, knd, w7)
        count[key] += 1
        first.setdefault(key, k)
    for k2 in sorted(count, key=lambda t: (*t[:4], first[t])):
        print("\t".join(k2) + f"\t{count[k2]}\t{first[k2]}")


if __name__ == "__main__":
    main()
