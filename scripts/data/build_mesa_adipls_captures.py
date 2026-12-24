#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``mesa-adipls-captures-<version>.tar.zst`` and its manifest.

Stages the MESA 26.4.1 ADIPLS A0 glue-tap captures that the A2b parity test
and the G1 measurement replay (``<case>/a0tap/{calls.tsv,modes.tsv,
call_*.amdl.bin}`` plus ``astero_adipls/a0tap/store_000001.fgong.bin``) into
``--stage``, writes ``PROVENANCE.json`` there, packs the staged tree into a
deterministic tar archive (sorted members, fixed mtime, root ownership)
compressed with zstd, and writes the per-file manifest
``src/spyres/data/bundle_hashes/mesa_adipls_captures.sha256.tsv``.

The capture runs follow ``benchmarks/fortran_mesa/adipls_oracles/``
(``build_mesa_overlay.sh`` then ``run_mesa_captures.sh <case>``). The
``--captures`` directory holds ``<case>/a0tap`` and ``<case>/pulse_tap`` for
the five cases plus the hand-written ``PROVENANCE.toml`` of the runs; the
``pulse_tap/modes.tsv`` of each case is compared byte for byte with the one
in the ``mesa-histories`` bundle (``--histories``).

Usage::

    python scripts/data/build_mesa_adipls_captures.py --captures <dir> \\
        --histories <dir> --stage <dir>/data/mesa_adipls_captures \\
        --out <archive> [--version v2]

Prints the archive SHA-256 and the sizes for ``bundles.toml``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import shutil
import tarfile
import tomllib
from typing import BinaryIO

REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = "mesa_adipls_captures"
CANONICAL_MTIME = 0
FORBIDDEN = (b"/home/", b"/tmp/", b"/mnt/", b"/Users/")
MANIFEST = REPO / "src/spyres/data/bundle_hashes/mesa_adipls_captures.sha256.tsv"
CASES = (
    "astero_adipls",
    "example_astero",
    "fast_scan_grid",
    "fast_simplex",
    "surface_effects",
)
EXTRA_CASE_FILES: dict[str, tuple[str, ...]] = {
    "astero_adipls": ("store_000001.fgong.bin",),
}


def _zstd_writer(path: pathlib.Path) -> BinaryIO:
    from compression import zstd  # Python >= 3.14

    return zstd.open(path, "wb", level=19)  # type: ignore[return-value]


def _sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _stage(captures: pathlib.Path, histories: pathlib.Path, stage: pathlib.Path):
    """Copy the replayed files; returns the per-case provenance records."""
    cases: dict[str, dict[str, object]] = {}
    for case in CASES:
        src = captures / case / "a0tap"
        dst = stage / case / "a0tap"
        dst.mkdir(parents=True, exist_ok=True)
        amdl_files = sorted(p.name for p in src.glob("call_*.amdl.bin"))
        extra_files = list(EXTRA_CASE_FILES.get(case, ()))
        for name in extra_files:
            if not (src / name).is_file():
                raise SystemExit(f"{case}: missing required extra file {name}")
        files = ["calls.tsv", "modes.tsv", *amdl_files, *extra_files]
        for name in files:
            shutil.copyfile(src / name, dst / name)
        tap = captures / case / "pulse_tap" / "modes.tsv"
        ref = histories / "runs" / "astero" / case / "pulse_tap" / "modes.tsv"
        if tap.read_bytes() != ref.read_bytes():
            raise SystemExit(f"{case}: pulse_tap/modes.tsv differs from histories")
        rec: dict[str, object] = {
            "calls_tsv_sha256": _sha256(dst / "calls.tsv"),
            "modes_tsv_sha256": _sha256(dst / "modes.tsv"),
            "amdl_bin_files": len(amdl_files),
            "pulse_tap_modes_tsv_sha256": _sha256(tap),
        }
        if extra_files:
            rec["extra_files"] = {
                name: _sha256(dst / name) for name in extra_files
            }
        cases[case] = rec
    return cases


def _provenance(
    captures: pathlib.Path, cases: dict[str, dict[str, object]], version: str
) -> bytes:
    run = tomllib.loads((captures / "PROVENANCE.toml").read_text())
    for case, rec in cases.items():
        want = run["cases"][case]
        for k in ("calls_tsv_sha256", "modes_tsv_sha256"):
            if rec[k] != want[k]:
                raise SystemExit(f"{case}: {k} differs from PROVENANCE.toml")
    doc = {
        "bundle": f"mesa-adipls-captures-{version}",
        "date": run["recipe"]["date"],
        "date_note": run["recipe"]["date_note"],
        "mesa": {
            "release": run["mesa"]["release"],
            "git_tag": run["mesa"]["git_tag"],
            "git_commit": run["mesa"]["git_commit"],
            "git_commit_short": run["mesa"]["git_commit"][:7],
            "version_number_file": run["mesa"]["source_tree_version_number"],
            "zenodo_record": "19722306",
        },
        "sdk_and_compiler": {
            "mesasdk_version": run["sdk_and_compiler"]["mesasdk_version"],
            "compiler": run["sdk_and_compiler"]["compiler"],
            "compiler_note": run["sdk_and_compiler"]["compiler_note"],
        },
        "run_configuration": {
            "OMP_NUM_THREADS": run["recipe"]["OMP_NUM_THREADS"],
            "MESA_SKIP_OPTIONAL": run["recipe"]["MESA_SKIP_OPTIONAL"],
            "set_by": run["recipe"]["set_by"],
        },
        "recipe": {
            "build": run["recipe"]["build"],
            "run": run["recipe"]["run"],
        },
        "contents": "<case>/a0tap/{calls.tsv,modes.tsv,call_*.amdl.bin} plus "
        "astero_adipls/a0tap/store_000001.fgong.bin: the ADIPLS A0 glue-tap "
        "captures (the inputs and the modes of every get_modes call, plus the "
        "first astero_adipls FGONG store); other store_*.bin files and the "
        "rest of the run directories are not included",
        "taps_change_nothing": "the runs' pulse_tap/modes.tsv are "
        "byte-identical to runs/astero/<case>/pulse_tap/modes.tsv of the "
        "mesa-histories bundle, so the taps changed nothing",
        "per_file_sha256": "bundle_hashes/mesa_adipls_captures.sha256.tsv",
        "cases": cases,
    }
    return (json.dumps(doc, indent=2) + "\n").encode("utf-8")


def _add(tf: tarfile.TarFile, rel: str, payload: bytes) -> tuple[str, int]:
    for needle in FORBIDDEN:
        if needle in payload and rel.endswith((".json", ".tsv")):
            raise ValueError(f"forbidden {needle!r} in {rel}")
    info = tarfile.TarInfo(name=rel)
    info.size = len(payload)
    info.mtime = CANONICAL_MTIME
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    tf.addfile(info, io.BytesIO(payload))
    return hashlib.sha256(payload).hexdigest(), len(payload)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=pathlib.Path, required=True)
    parser.add_argument("--histories", type=pathlib.Path, required=True)
    parser.add_argument("--stage", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--version", default="v2")
    args = parser.parse_args()
    cases = _stage(args.captures, args.histories, args.stage)
    prov = _provenance(args.captures, cases, args.version)
    (args.stage / "PROVENANCE.json").write_bytes(prov)
    members = sorted(p for p in args.stage.rglob("*") if p.is_file())
    rows: list[tuple[str, int, str]] = []
    with _zstd_writer(args.out) as zfh:
        with tarfile.open(
            fileobj=zfh, mode="w|", format=tarfile.PAX_FORMAT
        ) as tf:
            rel = f"{ROOT}/PROVENANCE.json"
            rows.append((*_add(tf, rel, prov), rel))
            for p in members:
                r = p.relative_to(args.stage).as_posix()
                if r == "PROVENANCE.json":
                    continue
                rel = f"{ROOT}/{r}"
                rows.append((*_add(tf, rel, p.read_bytes()), rel))
    MANIFEST.write_text(
        "# sha256\tsize_bytes\trelpath\n"
        + "\n".join(f"{s}\t{n}\t{r}" for s, n, r in rows)
        + "\n",
        encoding="utf-8",
    )
    arc = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"archive:             {args.out.name}")
    print(f"archive_sha256:      {arc}")
    print(f"archive_size_bytes:  {args.out.stat().st_size}")
    print(f"unpacked_size_bytes: {sum(n for _, n, _ in rows)}")
    print(f"members:             {len(rows)}")


if __name__ == "__main__":
    main()
