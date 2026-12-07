# SPDX-License-Identifier: GPL-3.0-or-later
"""Internal archive I/O, decompression, and manifest hashing helpers."""

from __future__ import annotations

import contextlib
import hashlib
import lzma
import os
import pathlib
import shutil
import subprocess
import tarfile
import tomllib
import urllib.request
from collections.abc import Iterator
from typing import IO, TYPE_CHECKING

if TYPE_CHECKING:
    from spyres.data.fetch import ReleaseBundle

RUNTIME_CACHE_SCHEMA_VERSION: int = 1
# Bundle kinds: one compressed file, or a tar archive, compressed with
# Zstandard (SPYRES release archives) or xz (verbatim upstream archives
# such as the OP monochromatic opacity data on Zenodo).
SINGLE_FILE_KINDS: frozenset[str] = frozenset({"single_zst", "single_xz"})
TAR_KINDS: frozenset[str] = frozenset({"tar_zst", "tar_xz"})
_LEGACY_DATA_CACHE_ENTRIES: tuple[str, ...] = (
    "eos_4d_slices",
    "ionization_full.bin",
    "aesopus_section.bin",
)


def _sha256_file(path: pathlib.Path) -> str:
    """Compute the lowercase 64-character SHA-256 hex digest of ``path``."""
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _collect_manifest_relpaths(
    manifest_relpath: str,
    manifest_dir: pathlib.Path | None = None,
) -> tuple[bool, list[tuple[str, int, str]]]:
    """Parse ``(sha256, size_bytes, relpath)`` entries from a bundle TSV."""
    base_dir = (
        manifest_dir
        if manifest_dir is not None
        else pathlib.Path(__file__).with_name("bundles.toml").parent
    )
    mpath = base_dir / manifest_relpath
    if not mpath.is_file():
        return False, []
    entries: list[tuple[str, int, str]] = []
    for raw in mpath.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 3:
            return False, []
        entries.append((parts[0].lower(), int(parts[1]), parts[2]))
    return True, entries


def _verify_per_file_manifest(
    root: pathlib.Path,
    manifest_relpath: str,
    manifest_dir: pathlib.Path | None = None,
) -> bool:
    """Verify every unpacked file listed in ``manifest_relpath`` (`#164`)."""
    parsed_ok, entries = _collect_manifest_relpaths(
        manifest_relpath, manifest_dir
    )
    if not parsed_ok:
        return False
    for exp_sha, exp_sz, rel in entries:
        fpath = root / rel
        if not fpath.is_file():
            return False
        if fpath.stat().st_size != exp_sz:
            return False
        if _sha256_file(fpath) != exp_sha:
            return False
    return True


def _load_valid_safetensors_relpaths(
    root: pathlib.Path, manifest_dir: pathlib.Path
) -> set[str]:
    """Return relative paths of valid Wave 0 ``.safetensors`` under ``root``."""
    allowed: set[str] = set()
    st_toml = manifest_dir / "manifest.toml"
    if not st_toml.is_file():
        return allowed
    raw = tomllib.loads(st_toml.read_text(encoding="utf-8"))
    for entry in raw.get("tables", ()):
        fname = str(entry.get("filename", ""))
        exp_sha = str(entry.get("sha256", "")).lower()
        exp_sz = int(entry.get("size_bytes", -1))
        fp = root / fname
        if (
            fname
            and fp.is_file()
            and fp.stat().st_size == exp_sz
            and _sha256_file(fp) == exp_sha
        ):
            allowed.add(pathlib.PurePosixPath(fname).as_posix())
    return allowed


def _find_unexpected_entries(
    root: pathlib.Path,
    expected_relpaths: set[str],
) -> list[str]:
    """Scan ``root`` for any files or legacy cache folders outside manifests."""
    unexpected: list[str] = []
    if not root.exists():
        return unexpected
    for legacy in _LEGACY_DATA_CACHE_ENTRIES:
        if (root / legacy).exists():
            unexpected.append(legacy)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        filenames.sort()
        p_dir = pathlib.Path(dirpath)
        rel_dir = p_dir.relative_to(root)
        # Do not double-report inside already flagged legacy folders
        if rel_dir.parts and rel_dir.parts[0] in _LEGACY_DATA_CACHE_ENTRIES:
            dirnames[:] = []
            continue
        for fname in filenames:
            rel_posix = (rel_dir / fname).as_posix()
            if rel_posix not in expected_relpaths:
                unexpected.append(rel_posix)
    return unexpected


@contextlib.contextmanager
def _open_zstd_reader(path: pathlib.Path) -> Iterator[IO[bytes]]:
    """Open a streaming binary reader for a ``.zst`` archive."""
    try:
        from compression import zstd as std_zstd

        with std_zstd.open(path, "rb") as reader:
            yield reader
        return
    except ImportError:
        pass

    try:
        import zstandard

        with path.open("rb") as fh:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                yield reader
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if zstd_bin is None:
        msg = (
            "Neither stdlib 'compression.zstd' (Python >=3.14), 'zstandard', "
            "nor the 'zstd' CLI is available to decompress .zst bundles."
        )
        raise RuntimeError(msg)
    proc = subprocess.Popen(
        [zstd_bin, "-dc", str(path)],
        stdout=subprocess.PIPE,
    )
    completed = False
    try:
        assert proc.stdout is not None
        yield proc.stdout
        proc.stdout.close()
        completed = True
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"zstd decompression exited with status {rc}")
    finally:
        if not completed:
            if proc.stdout is not None:
                proc.stdout.close()
            proc.wait()


@contextlib.contextmanager
def _open_decompressed(path: pathlib.Path, kind: str) -> Iterator[IO[bytes]]:
    """Open a streaming reader of the decompressed bytes of an archive.

    Args:
        path: Archive on disk.
        kind: Bundle kind; ``*_zst`` archives are Zstandard and ``*_xz``
            archives are xz.

    Raises:
        ValueError: If ``kind`` is not a known bundle kind.
    """
    if kind in {"single_zst", "tar_zst"}:
        with _open_zstd_reader(path) as reader:
            yield reader
    elif kind in {"single_xz", "tar_xz"}:
        with lzma.open(path, "rb") as reader:
            yield reader
    else:
        raise ValueError(f"Unsupported bundle kind: {kind!r}")


def _stamp_path(root: pathlib.Path, bundle: ReleaseBundle) -> pathlib.Path:
    short = bundle.archive_sha256[:16]
    return root / ".stamps" / f"{bundle.name}.{short}.ready"


def _download_archive(url: str, dst: pathlib.Path, expected_size: int) -> None:
    """Stream ``url`` to ``dst`` with optional ``GITHUB_TOKEN`` header."""
    headers = {"User-Agent": "SPYRES-Data-Fetch/1.0"}
    token = (
        os.environ.get("GITHUB_TOKEN", "").strip()
        or os.environ.get("GH_TOKEN", "").strip()
    )
    if token and "github.com/" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".part.{os.getpid()}")
    try:
        with (
            urllib.request.urlopen(req, timeout=120) as resp,
            tmp.open("wb") as out,
        ):
            while chunk := resp.read(4 * 1024 * 1024):
                out.write(chunk)
        actual_size = tmp.stat().st_size
        if expected_size > 0 and actual_size != expected_size:
            raise ValueError(
                f"Downloaded size mismatch for {dst.name}: "
                f"expected {expected_size} B, got {actual_size} B"
            )
        tmp.replace(dst)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def _install_archive(
    archive_path: pathlib.Path,
    dest_root: pathlib.Path,
    bundle: ReleaseBundle,
) -> None:
    """Verify ``archive_path`` SHA-256 and unpack it into ``dest_root``."""
    actual_arc_sha = _sha256_file(archive_path)
    if actual_arc_sha != bundle.archive_sha256:
        raise ValueError(
            f"Archive SHA-256 mismatch for {bundle.archive}: "
            f"expected {bundle.archive_sha256}, got {actual_arc_sha}"
        )

    dest_root.mkdir(parents=True, exist_ok=True)
    if bundle.kind in SINGLE_FILE_KINDS:
        out_path = dest_root / bundle.target_relpath
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_out = out_path.with_suffix(f".tmp.{os.getpid()}")
        h_raw = hashlib.sha256()
        raw_sz = 0
        try:
            with (
                _open_decompressed(archive_path, bundle.kind) as zin,
                tmp_out.open("wb") as fout,
            ):
                while chunk := zin.read(8 * 1024 * 1024):
                    h_raw.update(chunk)
                    raw_sz += len(chunk)
                    fout.write(chunk)
            if raw_sz != bundle.unpacked_size_bytes:
                raise ValueError(
                    f"Unpacked size mismatch for {out_path.name}: "
                    f"expected {bundle.unpacked_size_bytes}, got {raw_sz}"
                )
            if (
                bundle.unpacked_sha256
                and h_raw.hexdigest() != bundle.unpacked_sha256
            ):
                raise ValueError(
                    f"Unpacked SHA-256 mismatch for {out_path.name}: "
                    f"expected {bundle.unpacked_sha256}, "
                    f"got {h_raw.hexdigest()}"
                )
            tmp_out.replace(out_path)
        except BaseException:
            if tmp_out.exists():
                tmp_out.unlink()
            raise
    elif bundle.kind in TAR_KINDS:
        extracted_bytes = 0
        with _open_decompressed(archive_path, bundle.kind) as zin:
            with tarfile.open(fileobj=zin, mode="r|") as tf:
                for member in tf:
                    if member.isfile():
                        extracted_bytes += member.size
                    tf.extract(member, path=dest_root, filter="data")
        if (
            bundle.unpacked_size_bytes > 0
            and extracted_bytes != bundle.unpacked_size_bytes
        ):
            raise ValueError(
                f"Unpacked byte sum mismatch for {bundle.archive}: "
                f"expected {bundle.unpacked_size_bytes}, got {extracted_bytes}"
            )
    else:
        raise ValueError(f"Unsupported bundle kind: {bundle.kind!r}")

    stamp = _stamp_path(dest_root, bundle)
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(f"{bundle.archive_sha256}\n", encoding="utf-8")
