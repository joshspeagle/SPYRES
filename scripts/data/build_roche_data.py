#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the default ``roche_data`` bundle from MESA 26.4.1 (#1841).

Stages the four unmodified MESA ``26.4.1`` (tag ``26.4.1``) tidal distortion
tables from ``data/roche_data/`` (``fp_data.txt``, ``ft_data.txt``,
``irot_data.txt``, ``psi_data.txt``), checks their SHA-256 digests and byte
sizes against both pinned constants and
``src/spyres/data/bundle_hashes/mesa_test_inputs.sha256.tsv``, writes
``PROVENANCE.json`` and ``SHA256SUMS.tsv``, and packs a deterministic PAX
``.tar.zst`` (level 19, mtime 0, root ownership) alongside
``src/spyres/data/bundle_hashes/roche_data.sha256.tsv``.

Usage::

    python scripts/data/build_roche_data.py \\
        --mesa-dir <MESA_DIR> \\
        --stage <dir>/roche_data \\
        --out <dir>/roche-data-v1.tar.zst
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import pathlib
import shutil
import subprocess
import tarfile
import tempfile
from typing import BinaryIO

REPO = pathlib.Path(__file__).resolve().parents[2]
ROOT = "roche_data"
CANONICAL_MTIME = 0
FORBIDDEN: tuple[bytes, ...] = (
    *(b"/" + tok + b"/" for tok in (b"home", b"tmp", b"mnt", b"Users")),
    b"file:" + b"//",
)
MANIFEST = REPO / "src/spyres/data/bundle_hashes/roche_data.sha256.tsv"
MESA_TEST_INPUTS_MANIFEST = (
    REPO / "src/spyres/data/bundle_hashes/mesa_test_inputs.sha256.tsv"
)

EXPECTED_ROCHE_FILES: dict[str, tuple[str, int]] = {
    "fp_data.txt": (
        "9b23d289b1623f58e3804662e4921c5873e355bfe72b54ca9f0661d75f825d94",
        1176947,
    ),
    "ft_data.txt": (
        "4ec8ce1adca03617f68ad65a8d12ad016bc9764da9a1cb5169a9291ceccf631b",
        1168709,
    ),
    "irot_data.txt": (
        "f5176e40fae883ab5cf8f8b585fd7cac1c242c5dc88a4130f41f1e9b218a34d0",
        1176904,
    ),
    "psi_data.txt": (
        "7742d609f62ceb66db989965aad8b9d2cdadedaa05e28d30edb5deb0c52202e5",
        1322853,
    ),
}


def _sha256_bytes(data: bytes) -> str:
    """Return lowercase hex SHA-256 of ``data``."""
    return hashlib.sha256(data).hexdigest()


def _compress_zst(src: pathlib.Path, dst: pathlib.Path, level: int = 19) -> str:
    """Compress ``src`` to ``dst`` with Zstandard and return its SHA-256."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        from compression import zstd as std_zstd

        with (
            src.open("rb") as fin,
            std_zstd.open(dst, "wb", level=level) as fout,
        ):
            shutil.copyfileobj(fin, fout, length=8 * 1024 * 1024)
        return _sha256_bytes(dst.read_bytes())
    except ImportError:
        pass
    try:
        import zstandard

        cctx = zstandard.ZstdCompressor(level=level, threads=1)
        with src.open("rb") as fin, dst.open("wb") as fout:
            cctx.copy_stream(fin, fout)
        return _sha256_bytes(dst.read_bytes())
    except ImportError:
        pass
    subprocess.run(
        ["zstd", f"-{level}", "-T1", "-f", "-q", str(src), "-o", str(dst)],
        check=True,
    )
    return _sha256_bytes(dst.read_bytes())


def _cross_check_mesa_test_inputs_manifest(manifest_path: pathlib.Path) -> None:
    """Confirm pinned hashes match ``mesa_test_inputs.sha256.tsv``."""
    if not manifest_path.is_file():
        raise SystemExit(f"missing reference manifest: {manifest_path}")
    seen: dict[str, tuple[str, int]] = {}
    for raw in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sha_s, sz_s, rel_s = line.split("\t")
        if rel_s.startswith("data/roche_data/"):
            name = rel_s.removeprefix("data/roche_data/")
            seen[name] = (sha_s.lower(), int(sz_s))
    if seen != EXPECTED_ROCHE_FILES:
        raise SystemExit(
            f"EXPECTED_ROCHE_FILES differs from {manifest_path}:\n"
            f"  manifest={seen}\n  pinned={EXPECTED_ROCHE_FILES}"
        )


def _provenance(version: str) -> bytes:
    """Build deterministic ``PROVENANCE.json`` payload."""
    doc = {
        "bundle_name": f"roche-data-{version}",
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
        "source_directory": "data/roche_data",
        "files": {
            name: {"sha256": sha, "size_bytes": sz}
            for name, (sha, sz) in sorted(EXPECTED_ROCHE_FILES.items())
        },
        "contents": (
            "Unmodified MESA 26.4.1 data/roche_data tidal distortion tables "
            "(fp_data.txt, ft_data.txt, irot_data.txt, psi_data.txt), "
            "PROVENANCE.json, and SHA256SUMS.tsv."
        ),
        "per_file_sha256": "bundle_hashes/roche_data.sha256.tsv",
        "file_count": len(EXPECTED_ROCHE_FILES),
    }
    return (json.dumps(doc, indent=2) + "\n").encode("utf-8")


def _stage(mesa_dir: pathlib.Path, stage: pathlib.Path) -> list[str]:
    """Copy and digest-check the four Roche tables into ``stage``."""
    if stage.exists():
        raise SystemExit(f"stage directory already exists: {stage}")
    src_dir = mesa_dir / "data" / "roche_data"
    if not src_dir.is_dir():
        raise SystemExit(f"missing MESA roche_data directory: {src_dir}")
    stage.mkdir(parents=True)
    staged: list[str] = []
    for name, (want_sha, want_size) in sorted(EXPECTED_ROCHE_FILES.items()):
        src = src_dir / name
        if not src.is_file():
            raise SystemExit(f"missing MESA Roche table: {src}")
        data = src.read_bytes()
        got_sha = _sha256_bytes(data)
        if got_sha != want_sha or len(data) != want_size:
            raise SystemExit(
                f"{name}: mismatch (got {got_sha} / {len(data)} B, "
                f"expected {want_sha} / {want_size} B)"
            )
        (stage / name).write_bytes(data)
        staged.append(name)
    return staged


def _add(tf: tarfile.TarFile, rel: str, payload: bytes) -> tuple[str, int]:
    """Add one deterministic PAX tar entry after path-hygiene checks."""
    for needle in FORBIDDEN:
        if needle in payload:
            raise ValueError(f"forbidden {needle!r} in {rel}")
    info = tarfile.TarInfo(name=rel)
    info.size = len(payload)
    info.mtime = CANONICAL_MTIME
    info.mode = 0o644
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    fh: BinaryIO = io.BytesIO(payload)
    tf.addfile(info, fh)
    return _sha256_bytes(payload), len(payload)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    parser.add_argument("--stage", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--version", default="v1")
    parser.add_argument("--manifest", type=pathlib.Path, default=MANIFEST)
    parser.add_argument(
        "--mesa-test-inputs-manifest",
        type=pathlib.Path,
        default=MESA_TEST_INPUTS_MANIFEST,
    )
    args = parser.parse_args()

    _cross_check_mesa_test_inputs_manifest(args.mesa_test_inputs_manifest)
    _stage(args.mesa_dir, args.stage)
    (args.stage / "PROVENANCE.json").write_bytes(_provenance(args.version))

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
    (args.stage / "SHA256SUMS.tsv").write_bytes(
        ("\n".join(sum_lines) + "\n").encode("utf-8")
    )

    all_files = sorted(p for p in args.stage.rglob("*") if p.is_file())
    rows: list[tuple[str, int, str]] = []
    with tempfile.NamedTemporaryFile(suffix=".tar", delete=False) as tmp_tar:
        tar_path = pathlib.Path(tmp_tar.name)
    try:
        with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tf:
            for p in all_files:
                r = p.relative_to(args.stage).as_posix()
                rel = f"{ROOT}/{r}"
                rows.append((*_add(tf, rel, p.read_bytes()), rel))
        archive_sha = _compress_zst(tar_path, args.out, level=19)
    finally:
        tar_path.unlink(missing_ok=True)

    rows.sort(key=lambda item: item[2])
    manifest_lines = ["# sha256\tsize_bytes\trelpath"]
    manifest_lines.extend(f"{sha}\t{sz}\t{rel}" for sha, sz, rel in rows)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    unpacked_size = sum(sz for _, sz, _ in rows)
    print(f"archive={args.out}")
    print(f"archive_sha256={archive_sha}")
    print(f"archive_size_bytes={args.out.stat().st_size}")
    print(f"unpacked_size_bytes={unpacked_size}")
    print(f"member_count={len(rows)}")


if __name__ == "__main__":
    main()
