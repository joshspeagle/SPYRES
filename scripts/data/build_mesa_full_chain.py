#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a ``mesa-<name>-full-chain-<version>.tar.zst`` provenance bundle.

Packs the outputs of one full-chain MESA ``26.4.1`` run of a ``star`` test
case (``MESA_SKIP_OPTIONAL`` unset, every part run from upstream's own
inlists) whose part model replaces a shipped ``standard_*.mod`` in the
harness (``#866``). The archive is provenance only: the harness
reads the committed regenerated model and never fetches this bundle
(``on_demand = true`` in ``bundles.toml``).

Members, under ``<root>/``: the archive name without its version and
extension, with ``-`` replaced by ``_`` (``mesa_13bvn_full_chain``).

* ``PROVENANCE.json``: release, SDK, run configuration, per-part counters
  from ``testhub.yml`` and the SHA-256 of the regenerated model;
* the run's ``out.txt``, ``testhub.yml``, ``mk.log``, ``run.env``,
  ``timings.txt``, ``LOGS/history.data`` (the last part only; upstream's
  ``rn`` gives ``do_one`` no ``LOGS`` directory, so each part overwrote it),
  ``LOGS/profile*.data`` and ``LOGS/profiles.index``;
* every ``*.mod`` the run wrote (the part outputs and ``final.mod``).

Text members are scrubbed of host paths with the histories builder's
sanitizer; a member that still holds one is an error. Members are sorted and
written with a fixed mtime and root ownership, so the archive is
reproducible from the same run.

Usage::

    python scripts/data/build_mesa_full_chain.py --run-dir <dir> \\
        --case make_pre_ccsn_13bvn --regenerated after_si_burn.mod \\
        --out mesa-13bvn-full-chain-v1.tar.zst [--manifest-out <tsv>]

Prints the archive SHA-256 and sizes for ``bundles.toml``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import sys
import tarfile
from typing import Any

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "data"))

import build_mesa_histories as bmh  # noqa: E402

_TOP_FILES = ("out.txt", "testhub.yml", "mk.log", "run.env", "timings.txt")
_INLIST_RE = re.compile(r"^\s*- inlist:\s*(\S+)\s*$")
_FIELD_RE = re.compile(r"^\s+(\w+):\s+(\S+)\s*$")


def parse_testhub(text: str) -> list[dict[str, Any]]:
    """Return one counter block per inlist of a MESA ``testhub.yml``.

    Args:
        text: Contents of ``testhub.yml``.

    Returns:
        Blocks in file order, each with ``inlist`` and its numeric fields.
    """
    blocks: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = _INLIST_RE.match(line)
        if m:
            blocks.append({"inlist": m.group(1)})
            continue
        f = _FIELD_RE.match(line)
        if f and blocks:
            raw = f.group(2).replace("D", "E")
            val: Any = int(raw) if re.fullmatch(r"-?\d+", raw) else float(raw)
            blocks[-1][f.group(1)] = val
    return blocks


def members(run_dir: pathlib.Path) -> list[tuple[str, bytes, bool]]:
    """Return ``(relpath, payload, is_binary)`` for every packed file.

    Args:
        run_dir: Directory of the full-chain MESA run.

    Returns:
        Members sorted by relative path.

    Raises:
        FileNotFoundError: If a required top-level file is missing.
    """
    out: list[tuple[str, bytes, bool]] = []
    for name in _TOP_FILES:
        path = run_dir / name
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}")
        out.append((name, bmh.sanitize_text_bytes(path.read_bytes()), False))
    logs = run_dir / "LOGS"
    for path in [*sorted(logs.glob("*.data")), logs / "profiles.index"]:
        if path.name == "pgstar.dat" or not path.is_file():
            continue
        rel = f"LOGS/{path.name}"
        out.append((rel, bmh.sanitize_text_bytes(path.read_bytes()), False))
    for path in sorted(run_dir.glob("*.mod")):
        if path.name.startswith("standard_"):
            continue
        out.append((path.name, path.read_bytes(), False))
    return sorted(out)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=pathlib.Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--regenerated", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--manifest-out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    run_dir = args.run_dir.resolve()
    bundle = args.out.name.removesuffix(".tar.zst")
    root = re.sub(r"-v\d+$", "", bundle).replace("-", "_")
    packed = members(run_dir)
    by_name = {rel: payload for rel, payload, _ in packed}
    if args.regenerated not in by_name:
        raise SystemExit(f"{args.regenerated} is not among the run's models")
    env = dict(
        line.split("=", 1)
        for line in by_name["run.env"].decode().splitlines()
        if "=" in line
    )
    provenance = {
        "bundle": bundle,
        "case": f"star/{args.case}",
        "purpose": "provenance of a part model regenerated by MESA 26.4.1 "
        "that replaces a shipped standard_*.mod in the harness "
        "(#866); the harness never fetches this bundle",
        "mesa_release": "26.4.1",
        "mesa_git_commit": "c8c202662922a22b3efefa824473ad615c623afd",
        "mesasdk_version": env.get("MESASDK_VERSION", ""),
        "compiler": "gfortran 15.2.0",
        "omp_num_threads": env.get("OMP_NUM_THREADS", ""),
        "run_configuration": "upstream case directory unmodified, built with "
        "make -C make, run with upstream ./rn; MESA_SKIP_OPTIONAL, "
        "MESA_FPE_CHECKS_ON and MESA_TEST_SUITE_RESOLUTION_FACTOR unset",
        "recipe": "OUT=<dir> scripts/mesa_reference/run_mesa_case_26_4_1.sh "
        f"star {args.case} full",
        "regenerated_model": {
            "file": args.regenerated,
            "sha256": hashlib.sha256(by_name[args.regenerated]).hexdigest(),
        },
        "history_note": "LOGS/history.data holds the last part only: "
        "upstream's rn gives do_one no LOGS directory, so each part "
        "overwrote it; out.txt has every part's terminal output",
        "parts": parse_testhub(by_name["testhub.yml"].decode()),
    }
    rows: list[tuple[str, int, str]] = []
    with bmh._open_zstd_writer(args.out, level=19) as zfh:
        with tarfile.open(
            fileobj=zfh, mode="w|", format=tarfile.PAX_FORMAT
        ) as tf:
            rel = f"{root}/PROVENANCE.json"
            doc = (json.dumps(provenance, indent=2) + "\n").encode("utf-8")
            rows.append((*bmh._add_member(tf, rel, doc), rel))
            for name, payload, is_bin in packed:
                rel = f"{root}/{name}"
                rows.append(
                    (*bmh._add_member(tf, rel, payload, is_binary=is_bin), rel)
                )
    if args.manifest_out is not None:
        args.manifest_out.write_text(
            "# sha256\tsize_bytes\trelpath\n"
            + "\n".join(f"{s}\t{n}\t{r}" for s, n, r in rows)
            + "\n",
            encoding="utf-8",
        )
    print(f"archive:             {args.out.name}")
    print(f"archive_sha256:      {bmh._sha256_file(args.out)}")
    print(f"archive_size_bytes:  {args.out.stat().st_size}")
    print(f"unpacked_size_bytes: {sum(n for _, n, _ in rows)}")
    print(f"members:             {len(rows)}")


if __name__ == "__main__":
    main()
