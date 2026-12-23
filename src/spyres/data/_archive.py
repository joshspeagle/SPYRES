# SPDX-License-Identifier: GPL-3.0-or-later
"""Internal archive I/O, decompression, and manifest hashing helpers."""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import lzma
import os
import pathlib
import shutil
import ssl
import subprocess
import tarfile
import time
import tomllib
import urllib.error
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
# Download retry policy for release archives (`#1930`): five attempts in
# total with exponential backoff of 2, 4, 8 and 16 s between them.
_DOWNLOAD_ATTEMPTS: int = 5
_DOWNLOAD_BACKOFF_SEC: float = 2.0
_DOWNLOAD_CHUNK_BYTES: int = 4 * 1024 * 1024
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


def _is_transient_download_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a network failure worth retrying (`#1930`).

    HTTP 429 and 5xx answers, dropped or reset connections (including
    ``BrokenPipeError`` and ``http.client.RemoteDisconnected``), timeouts,
    truncated bodies, TLS errors mid-stream and other URL errors are
    transient. Any other HTTP status is not, and neither is a failed
    certificate check, bare or wrapped in a ``URLError``.
    """
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code == 429 or 500 <= exc.code < 600
    if isinstance(exc, ssl.SSLCertVerificationError):
        return False
    if isinstance(exc, urllib.error.URLError):
        return not isinstance(exc.reason, ssl.SSLCertVerificationError)
    return isinstance(
        exc,
        (
            ConnectionError,
            TimeoutError,
            ssl.SSLError,
            http.client.IncompleteRead,
        ),
    )


def _content_range_start(value: str | None) -> int | None:
    """Parse the first byte offset of a ``Content-Range: bytes N-M/T``."""
    if value is None:
        return None
    unit, _, spec = value.strip().partition(" ")
    first, sep, _ = spec.partition("-")
    if unit.lower() != "bytes" or not sep or not first.strip().isdigit():
        return None
    return int(first)


def _download_archive(
    url: str,
    dst: pathlib.Path,
    expected_size: int,
    *,
    attempts: int = _DOWNLOAD_ATTEMPTS,
    backoff_sec: float = _DOWNLOAD_BACKOFF_SEC,
) -> None:
    """Stream ``url`` to ``dst`` with optional ``GITHUB_TOKEN`` header.

    Transient network failures are retried up to ``attempts`` times in
    total, sleeping ``backoff_sec * 2**k`` seconds before retry ``k + 1``
    (`#1930`). A stream that ends cleanly but short of ``expected_size``
    counts as a transient failure too. A retry resumes from the partial
    file with a ``Range`` request when the server answers ``206 Partial
    Content`` from the requested offset, and starts again from byte zero
    otherwise. The final file must match ``expected_size`` exactly (when
    positive); the archive checksum is verified afterwards by
    :func:`_install_archive`.

    Raises:
        ValueError: If ``attempts`` is below one, or the file differs from
            ``expected_size`` after the last attempt (short) or any
            attempt (long).
        RuntimeError: If the last attempt fails with a transient error.
    """
    if attempts < 1:
        raise ValueError(f"attempts must be at least 1, got {attempts}")
    headers = {"User-Agent": "SPYRES-Data-Fetch/1.0"}
    token = (
        os.environ.get("GITHUB_TOKEN", "").strip()
        or os.environ.get("GH_TOKEN", "").strip()
    )
    if token and "github.com/" in url:
        headers["Authorization"] = f"Bearer {token}"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(f".part.{os.getpid()}")
    try:
        tmp.unlink(missing_ok=True)
        last_exc: BaseException | None = None
        for attempt in range(attempts):
            if attempt > 0:
                time.sleep(backoff_sec * 2 ** (attempt - 1))
            offset = tmp.stat().st_size if tmp.exists() else 0
            if 0 < expected_size <= offset:
                # A previous attempt received every byte and then failed;
                # an oversized partial file is discarded and refetched.
                if offset == expected_size:
                    last_exc = None
                    break
                tmp.unlink()
                offset = 0
            req_headers = dict(headers)
            if offset > 0:
                req_headers["Range"] = f"bytes={offset}-"
            req = urllib.request.Request(url, headers=req_headers)
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status = getattr(resp, "status", 200)
                    resume = (
                        offset > 0
                        and status == 206
                        and _content_range_start(
                            resp.headers.get("Content-Range")
                        )
                        == offset
                    )
                    if offset > 0 and status == 206 and not resume:
                        # A partial answer from the wrong offset cannot be
                        # spliced in: drop the partial file and retry.
                        tmp.unlink()
                        raise urllib.error.URLError(
                            "server answered a Range request for byte "
                            f"{offset} with an unexpected Content-Range"
                        )
                    with tmp.open("ab" if resume else "wb") as out:
                        while chunk := resp.read(_DOWNLOAD_CHUNK_BYTES):
                            out.write(chunk)
            except Exception as exc:
                if not _is_transient_download_error(exc):
                    raise
                last_exc = exc
                continue
            last_exc = None
            if 0 < expected_size and tmp.stat().st_size < expected_size:
                # A clean early EOF: retry while attempts remain; after
                # the last one the size check below raises.
                continue
            break
        if last_exc is not None:
            raise RuntimeError(
                f"Download of {dst.name} failed after {attempts} attempts; "
                f"last error: {last_exc!r}"
            ) from last_exc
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
            # tarfile stops at the end-of-archive marker; draining trailing
            # record padding prevents SIGPIPE (-13) when closing the zstd -dc
            # stdout pipe.
            while zin.read(65536):
                pass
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
