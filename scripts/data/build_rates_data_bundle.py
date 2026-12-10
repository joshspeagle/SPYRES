#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the `rates_data` bundle: MESA 26.4.1's `data/rates_data`, unchanged.

The bundle holds every file of `$MESA_DIR/data/rates_data` (MESA release
26.4.1, Zenodo record 19722306) except the `cache/` directory, which MESA
writes at run time (`rates_cache_dir`, `rates/public/rates_def.f90:871-890`).
The files are byte-identical copies, so the faithful readers of
`crates/spyres-rates/src/rates_state` read exactly what MESA reads:
`reactions.list`, `skip_warnings.list`, `weak_info.list`,
`weakreactions.tables`, the `jina_reaclib_results*` REACLIB files,
`rate_tables/` and `suzuki/`.

Unpacked under the SPYRES data directory as `rates_data/`, so the data
directory plays the role of `mesa_data_dir` for `rates`.

Writes `<out-dir>/rates_data_raw_v1.tar.zst` (deterministic tar, members
sorted, mtime/uid/gid zeroed, zstd level 19) and
`src/spyres/data/bundle_hashes/rates_data.sha256.tsv`, and prints the
archive SHA-256, sizes and the SHA-256 of the unpacked tar stream.

Usage:
    python scripts/data/build_rates_data_bundle.py --mesa-dir $MESA_DIR \
        --out-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from build_physics_bundles import (
    decompress_zst,
    pack_deterministic_tar_zst,
)

ARCHIVE = "rates_data_raw_v1.tar.zst"
MANIFEST = pathlib.Path("src/spyres/data/bundle_hashes/rates_data.sha256.tsv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    args = ap.parse_args()
    data = args.mesa_dir / "data"
    src = data / "rates_data"
    if not src.is_dir():
        raise SystemExit(f"missing {src}")
    rel_files = sorted(
        str(p.relative_to(data))
        for p in src.rglob("*")
        if p.is_file() and "cache" not in p.relative_to(src).parts[:1]
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / ARCHIVE
    sha = pack_deterministic_tar_zst(data, rel_files, out, MANIFEST)
    tar = args.out_dir / "rates_data_raw_v1.tar"
    decompress_zst(out, tar)
    h = hashlib.sha256(tar.read_bytes()).hexdigest()
    unpacked = sum((data / r).stat().st_size for r in rel_files)
    tar.unlink()
    print(f"{ARCHIVE}: archive_sha256={sha}")
    print(f"archive_size_bytes={out.stat().st_size}")
    print(f"unpacked_tar_sha256={h}")
    print(f"unpacked_size_bytes={unpacked}")
    print(f"members={len(rel_files)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
