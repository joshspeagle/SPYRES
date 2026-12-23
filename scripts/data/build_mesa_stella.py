#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build ``mesa-stella-<version>.tar.zst`` and its SHA-256 manifest (#172).

Stages the MESA 26.4.1 STELLA reference run produced from ``star/test_suite/``
``ccsn_IIp`` (``part5`` outputs ``mesa.hyd`` and ``mesa.abn``) separated by
program directory so each stage serves as a standalone oracle:

- ``mesa_stella/inputs/``: ``mesa.hyd``, ``mesa.abn``
- ``mesa_stella/strad_run/``: unmodified MESA ``26.4.1`` ``xstella6_mesa`` run
  configs (``strad.1``, ``mesa.dat``)
- ``mesa_stella/res_inputs/``: unmodified MESA ``26.4.1`` ``stella_extras``
  data table (``FeII_5169_eta.dat``)
- ``mesa_stella/eve2/``: ``eve2.exe`` outputs
- ``mesa_stella/vladsf/``: unmodified MESA ``26.4.1`` ``xronfict`` data tables
  (``lineatom.dat`` and ``yakovlev/{1sfits,2sfits,2pfits,3sfits,3pfits,3dfits,
  4sfits,second.fit}``, excluding ``ghindex.html``)
- ``mesa_stella/xronfict/``: ``xronfict.exe 1..6`` outputs and logs
- ``mesa_stella/xstella6_mesa/``: ``xstella6_mesa.exe`` outputs (including
  files written into ``res/`` before ``stella_extras`` runs)
- ``mesa_stella/stella_extras/``: ``stella_extras`` outputs

Writes ``PROVENANCE.json`` and ``SHA256SUMS.tsv`` into the archive root, packs
the staged tree into a deterministic tar archive (sorted members, fixed mtime,
root ownership, PAX format) compressed with zstd level 19, and writes
``src/spyres/data/bundle_hashes/mesa_stella.sha256.tsv``.

Usage::

    python scripts/data/build_mesa_stella.py \\
        --stella-run <staged>/stella --ccsn-run <staged>/ccsn \\
        --mesa-dir <MESA_DIR> --stage <dir>/mesa_stella \\
        --out <dir>/mesa-stella-v4.tar.zst [--version v4]

    python scripts/data/build_mesa_stella.py \\
        --from-stage <prev>/mesa_stella --mesa-dir <MESA_DIR> \\
        --stage <dir>/mesa_stella --out <dir>/mesa-stella-v4.tar.zst \\
        [--version v4]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import shutil
import tarfile
from typing import BinaryIO, cast

REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = "mesa_stella"
MESA_SOURCE_TAG = "26.4.1"
CANONICAL_MTIME = 0
FORBIDDEN = (b"/home/", b"/tmp/", b"/mnt/", b"/Users/", b"file://")
MANIFEST = REPO / "src/spyres/data/bundle_hashes/mesa_stella.sha256.tsv"

EXPECTED_INPUT_SHA256: dict[str, tuple[str, int]] = {
    "mesa.hyd": (
        "7f60e1c46df360d5cd5d68ac56752268e8871bc2fb6d9e6f8a7391614768b3d3",
        117263,
    ),
    "mesa.abn": (
        "2569cb9730400af933927ad08f83271d9a3319f4b32bbf4967c6fccf6f3b8b2f",
        107200,
    ),
}

SKIP_SUFFIXES = frozenset({".o"})
COMPILER_SUFFIXES = frozenset({".o", ".mod"})
SKIP_NAMES = frozenset(
    {"eve2.exe", "xronfict.exe", "xstella6_mesa.exe", "stella_extras"}
)
XSTELLA_RES_FILES = frozenset(
    {"mesa.res", "mesa.swd", "mesa.ph", "mesa.tt", "mesa.lbol"}
)
# Unmodified MESA 26.4.1 (tag 26.4.1) data tables read by xronfict (#172, S1b)
# from stella/vladsf/ (excludes ghindex.html).
VLADSF_DATA_FILES = (
    "lineatom.dat",
    "yakovlev/1sfits",
    "yakovlev/2sfits",
    "yakovlev/2pfits",
    "yakovlev/3sfits",
    "yakovlev/3pfits",
    "yakovlev/3dfits",
    "yakovlev/4sfits",
    "yakovlev/second.fit",
)


# Unmodified MESA 26.4.1 (tag 26.4.1) static inputs read by xstella6_mesa
# (S1c) and stella_extras (S1d): (bundle_relpath, mesa_relpath, sha256, size).
STATIC_MESA_INPUT_FILES: tuple[tuple[str, str, str, int], ...] = (
    (
        "strad_run/strad.1",
        "stella/strad/run/strad.1",
        "fa795f5cc9f24e51a6f8afe52737f4aac660ae117d1ae138abb7b68c650d8096",
        159,
    ),
    (
        "strad_run/mesa.dat",
        "stella/strad/run/mesa.dat",
        "dd8fa46b1640c6d19cb1a2f58bd260c4808f5f0d19d7146665087d013dbdc9f1",
        2169,
    ),
    (
        "res_inputs/FeII_5169_eta.dat",
        "stella/res/FeII_5169_eta.dat",
        "a705aed1d0b960b764af1b23ac06d42c63b32b54b8330e6cf010d484d2944378",
        145291,
    ),
)
EXISTING_STAGE_GROUPS = (
    "inputs",
    "eve2",
    "vladsf",
    "xronfict",
    "xstella6_mesa",
    "stella_extras",
)


def _copy_static_mesa_inputs(
    mesa_dir: pathlib.Path,
    stage: pathlib.Path,
) -> dict[str, list[str]]:
    """Copy pinned MESA 26.4.1 static inputs after SHA-256 and size checks."""
    grouped: dict[str, list[str]] = {}
    for bundle_rel, mesa_rel, want_sha, want_size in STATIC_MESA_INPUT_FILES:
        src = mesa_dir / mesa_rel
        if not src.is_file():
            raise SystemExit(f"missing static MESA input file: {src}")
        data = src.read_bytes()
        got_sha = _sha256_bytes(data)
        if got_sha != want_sha or len(data) != want_size:
            raise SystemExit(
                f"{mesa_rel}: mismatch (got {got_sha} / {len(data)} B, "
                f"expected {want_sha} / {want_size} B)"
            )
        dst = stage / bundle_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(data)
        group_name, rel_name = bundle_rel.split("/", 1)
        grouped.setdefault(group_name, []).append(rel_name)
    for items in grouped.values():
        items.sort()
    return grouped


def _load_manifest_hashes(
    manifest_path: pathlib.Path,
) -> dict[str, tuple[str, int]]:
    """Parse ``sha256\\tsize_bytes\\trelpath`` rows from a manifest file."""
    entries: dict[str, tuple[str, int]] = {}
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        sha, size_s, rel = raw.split("\t")
        entries[rel] = (sha, int(size_s))
    return entries


def _stage_from_existing(
    from_stage: pathlib.Path,
    mesa_dir: pathlib.Path,
    stage: pathlib.Path,
    manifest_path: pathlib.Path,
) -> dict[str, list[str]]:
    """Reuse an existing stage (checked against manifest) and add statics."""
    if stage.exists():
        raise SystemExit(f"stage directory already exists: {stage}")
    expected = _load_manifest_hashes(manifest_path)
    stage.mkdir(parents=True)
    groups: dict[str, list[str]] = {}
    for grp in EXISTING_STAGE_GROUPS:
        src_grp = from_stage / grp
        if not src_grp.is_dir():
            raise SystemExit(
                f"missing group directory in from-stage: {src_grp}"
            )
        rels: list[str] = []
        for p in sorted(src_grp.rglob("*")):
            if not p.is_file():
                continue
            sub_rel = p.relative_to(from_stage).as_posix()
            manifest_key = f"{ROOT}/{sub_rel}"
            if manifest_key not in expected:
                raise SystemExit(
                    f"unexpected file absent from manifest: {manifest_key}"
                )
            want_sha, want_size = expected[manifest_key]
            data = p.read_bytes()
            got_sha = _sha256_bytes(data)
            if got_sha != want_sha or len(data) != want_size:
                raise SystemExit(
                    f"{manifest_key}: mismatch (got {got_sha} / {len(data)} B, "
                    f"expected {want_sha} / {want_size} B)"
                )
            dst = stage / sub_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)
            rels.append(p.relative_to(src_grp).as_posix())
        groups[grp] = rels
    groups.update(_copy_static_mesa_inputs(mesa_dir, stage))
    return groups


def _zstd_writer(path: pathlib.Path) -> BinaryIO:
    from compression import zstd  # Python >= 3.14

    return cast(BinaryIO, zstd.open(path, "wb", level=19))


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _copy_new_or_changed(
    src_dir: pathlib.Path,
    orig_dir: pathlib.Path,
    dst_dir: pathlib.Path,
    *,
    only_names: frozenset[str] | None = None,
    exclude_names: frozenset[str] | None = None,
    skip_suffixes: frozenset[str] = SKIP_SUFFIXES,
) -> list[str]:
    """Copy generated files that are absent or changed relative to MESA."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for p in sorted(src_dir.iterdir()):
        if not p.is_file():
            continue
        if p.suffix in skip_suffixes or p.name in SKIP_NAMES:
            continue
        if only_names is not None and p.name not in only_names:
            continue
        if exclude_names is not None and p.name in exclude_names:
            continue
        orig = orig_dir / p.name
        if orig.exists() and orig.read_bytes() == p.read_bytes():
            continue
        shutil.copyfile(p, dst_dir / p.name)
        copied.append(p.name)
    return copied


def _stage(
    stella_run: pathlib.Path,
    ccsn_run: pathlib.Path,
    mesa_dir: pathlib.Path,
    stage: pathlib.Path,
) -> dict[str, list[str]]:
    """Stage inputs and per-program outputs under ``stage``."""
    if stage.exists():
        raise SystemExit(f"stage directory already exists: {stage}")
    stage.mkdir(parents=True)
    orig_stella = mesa_dir / "stella"

    inputs_dir = stage / "inputs"
    inputs_dir.mkdir()
    input_files: list[str] = []
    for name, (want_sha, want_size) in sorted(EXPECTED_INPUT_SHA256.items()):
        src = ccsn_run / name
        data = src.read_bytes()
        got_sha = _sha256_bytes(data)
        if got_sha != want_sha or len(data) != want_size:
            raise SystemExit(
                f"{name}: mismatch (got {got_sha} / {len(data)} B, "
                f"expected {want_sha} / {want_size} B)"
            )
        (inputs_dir / name).write_bytes(data)
        input_files.append(name)

    eve2_files = _copy_new_or_changed(
        stella_run / "eve" / "run",
        orig_stella / "eve" / "run",
        stage / "eve2",
    )
    xronfict_files = _copy_new_or_changed(
        stella_run / "vladsf",
        orig_stella / "vladsf",
        stage / "xronfict",
    )
    xstella_strad = _copy_new_or_changed(
        stella_run / "strad" / "run",
        orig_stella / "strad" / "run",
        stage / "xstella6_mesa",
    )
    xstella_res = _copy_new_or_changed(
        stella_run / "res",
        orig_stella / "res",
        stage / "xstella6_mesa",
        only_names=XSTELLA_RES_FILES,
        skip_suffixes=COMPILER_SUFFIXES,
    )
    extras_files = _copy_new_or_changed(
        stella_run / "res",
        orig_stella / "res",
        stage / "stella_extras",
        exclude_names=XSTELLA_RES_FILES,
        skip_suffixes=COMPILER_SUFFIXES,
    )
    vladsf_data_dir = stage / "vladsf"
    vladsf_files: list[str] = []
    for rel in VLADSF_DATA_FILES:
        src = orig_stella / "vladsf" / rel
        if not src.is_file():
            raise SystemExit(f"missing MESA vladsf data file: {src}")
        dst = vladsf_data_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        vladsf_files.append(rel)
    result: dict[str, list[str]] = {
        "inputs": input_files,
        "eve2": eve2_files,
        "vladsf": vladsf_files,
        "xronfict": xronfict_files,
        "xstella6_mesa": sorted(xstella_strad + xstella_res),
        "stella_extras": extras_files,
    }
    result.update(_copy_static_mesa_inputs(mesa_dir, stage))
    return result


def _provenance(
    groups: dict[str, list[str]],
    version: str,
) -> bytes:
    """Build deterministic ``PROVENANCE.json`` payload."""
    doc = {
        "bundle_name": f"mesa-stella-{version}",
        "mesa": {
            "release": "26.4.1",
            "version_number_file": "r26.4.1",
            "git_tag": "26.4.1",
            "git_commit": "c8c202662922a22b3efefa824473ad615c623afd",
            "git_commit_short": "c8c2026",
            "zenodo_record": "19722306",
            "archive_name": "mesa-26.04.1.zip",
            "archive_md5": "994fd28f38da92efc80e38ca11d8317b",
        },
        "sdk_and_compiler": {
            "mesasdk_version": "x86_64-linux-26.6.1",
            "mesasdk_zenodo_record": "20598423",
            "compiler": "GNU Fortran (GCC) 15.2.0",
            "math_backend": "CRMATH",
        },
        "run_configuration": {
            "case": "star/test_suite/ccsn_IIp (inlist_shock_part5_header)",
            "nfreq": 40,
            "mzon": 400,
            "OMP_NUM_THREADS": 1,
            "OPENBLAS_NUM_THREADS": 1,
            "xronfict_mode": "sequential (1..6)",
        },
        "inputs": {
            name: {"sha256": sha, "size_bytes": sz}
            for name, (sha, sz) in sorted(EXPECTED_INPUT_SHA256.items())
        },
        "static_mesa_inputs": [
            {
                "bundle_relpath": bundle_rel,
                "mesa_relpath": mesa_rel,
                "mesa_git_tag": MESA_SOURCE_TAG,
                "sha256": sha,
                "size_bytes": sz,
            }
            for bundle_rel, mesa_rel, sha, sz in STATIC_MESA_INPUT_FILES
        ],
        "wall_time_seconds": {
            "ccsn_part5_build": 3,
            "ccsn_part5_run": 642,
            "stella_build": 15,
            "eve2": 0,
            "xronfict_1": 184,
            "xronfict_2": 191,
            "xronfict_3": 183,
            "xronfict_4": 189,
            "xronfict_5": 182,
            "xronfict_6": 174,
            "xronfict_total": 1103,
            "xstella6_mesa": 447,
            "stella_extras": 0,
            "stella_pipeline_total": 1550,
        },
        "contents": (
            "Per-program MESA 26.4.1 STELLA reference outputs for ccsn_IIp "
            "(inputs/, eve2/, vladsf/, xronfict/, xstella6_mesa/, "
            "stella_extras/, strad_run/, res_inputs/), PROVENANCE.json, and "
            "SHA256SUMS.tsv. vladsf/ holds unmodified MESA 26.4.1 "
            "stella/vladsf/ data tables read by xronfict; strad_run/ holds "
            "unmodified stella/strad/run/{strad.1,mesa.dat} read by "
            "xstella6_mesa; res_inputs/ holds unmodified "
            "stella/res/FeII_5169_eta.dat read by stella_extras."
        ),
        "per_file_sha256": "bundle_hashes/mesa_stella.sha256.tsv",
        "file_counts": {k: len(v) for k, v in groups.items()},
    }
    return (json.dumps(doc, indent=2) + "\n").encode("utf-8")


def _add(tf: tarfile.TarFile, rel: str, payload: bytes) -> tuple[str, int]:
    """Add one deterministic PAX tar entry after path-hygiene checks."""
    for needle in FORBIDDEN:
        if needle in payload and rel.endswith(
            (".json", ".tsv", ".txt", ".res", ".out", ".log")
        ):
            raise ValueError(f"forbidden {needle!r} in {rel}")
    info = tarfile.TarInfo(name=rel)
    info.size = len(payload)
    info.mtime = CANONICAL_MTIME
    info.mode = 0o644
    info.uid = info.gid = 0
    info.uname = info.gname = "root"
    tf.addfile(info, io.BytesIO(payload))
    return _sha256_bytes(payload), len(payload)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stella-run", type=pathlib.Path)
    parser.add_argument("--ccsn-run", type=pathlib.Path)
    parser.add_argument("--from-stage", type=pathlib.Path)
    parser.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    parser.add_argument("--stage", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--version", default="v4")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    args = parser.parse_args()

    if args.from_stage is not None:
        if args.stella_run is not None or args.ccsn_run is not None:
            parser.error(
                "--from-stage cannot be combined with --stella-run/--ccsn-run"
            )
        groups = _stage_from_existing(
            args.from_stage, args.mesa_dir, args.stage, args.manifest
        )
    else:
        if args.stella_run is None or args.ccsn_run is None:
            parser.error(
                "provide --from-stage or both --stella-run and --ccsn-run"
            )
        groups = _stage(
            args.stella_run, args.ccsn_run, args.mesa_dir, args.stage
        )
    prov = _provenance(groups, args.version)
    (args.stage / "PROVENANCE.json").write_bytes(prov)

    payload_files = sorted(
        p
        for p in args.stage.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS.tsv"
    )
    sum_lines = ["# sha256\tsize_bytes\trelpath"]
    for p in payload_files:
        data = p.read_bytes()
        rel = p.relative_to(args.stage).as_posix()
        sum_lines.append(f"{_sha256_bytes(data)}\t{len(data)}\t{rel}")
    sha_sums_bytes = ("\n".join(sum_lines) + "\n").encode("utf-8")
    (args.stage / "SHA256SUMS.tsv").write_bytes(sha_sums_bytes)

    all_files = sorted(p for p in args.stage.rglob("*") if p.is_file())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, int, str]] = []
    with _zstd_writer(args.out) as zfh:
        with tarfile.open(
            fileobj=zfh, mode="w|", format=tarfile.PAX_FORMAT
        ) as tf:
            for p in all_files:
                r = p.relative_to(args.stage).as_posix()
                rel = f"{ROOT}/{r}"
                rows.append((*_add(tf, rel, p.read_bytes()), rel))

    rows.sort(key=lambda item: item[2])
    manifest_lines = ["# sha256\tsize_bytes\trelpath"]
    manifest_lines.extend(f"{sha}\t{sz}\t{rel}" for sha, sz, rel in rows)
    args.manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    arch_bytes = args.out.read_bytes()
    unpacked_size = sum(sz for _, sz, _ in rows)
    print(f"archive={args.out}")
    print(f"archive_sha256={_sha256_bytes(arch_bytes)}")
    print(f"archive_size_bytes={len(arch_bytes)}")
    print(f"unpacked_size_bytes={unpacked_size}")
    print(f"member_count={len(rows)}")
    for k, v in groups.items():
        print(f"group[{k}]={len(v)}")


if __name__ == "__main__":
    main()
