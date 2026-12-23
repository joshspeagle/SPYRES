# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition offline tests for ``spyres.data`` modules."""

from __future__ import annotations

import hashlib
import io
import lzma
import pathlib
import shutil
import subprocess
import sys
import tarfile
import urllib.request

import pytest

from spyres.data import _archive, cli, fetch, manifest, verify


def _sample_bundle(
    name: str = "demo",
    *,
    kind: str = "single_xz",
    archive: str = "demo.bin.xz",
    target_relpath: str = "demo.bin",
    archive_sha256: str = "0" * 64,
    unpacked_size_bytes: int = 4,
    unpacked_sha256: str = "",
    manifest_file: str = "",
) -> fetch.ReleaseBundle:
    """Build a synthetic ``ReleaseBundle`` fixture for offline archive tests."""
    return fetch.ReleaseBundle(
        name=name,
        archive=archive,
        kind=kind,
        target_relpath=target_relpath,
        archive_sha256=archive_sha256,
        archive_size_bytes=0,
        unpacked_size_bytes=unpacked_size_bytes,
        unpacked_sha256=unpacked_sha256,
        sentinel_relpaths=(target_relpath,),
        test_only=False,
        description="demo bundle",
        manifest_file=manifest_file,
    )


def _write_xz_fixture(
    tmp_path: pathlib.Path, payload: bytes = b"mesa"
) -> tuple[pathlib.Path, str, str]:
    """Write compressed demo.bin.xz archive and return (path, xz_sha, sha)."""
    xz_path = tmp_path / "demo.bin.xz"
    with lzma.open(xz_path, "wb") as fh:
        fh.write(payload)
    xz_sha = hashlib.sha256(xz_path.read_bytes()).hexdigest()
    raw_sha = hashlib.sha256(payload).hexdigest()
    return xz_path, xz_sha, raw_sha


def _write_tar_xz_fixture(
    tmp_path: pathlib.Path, payload: bytes = b"mesa"
) -> tuple[pathlib.Path, str]:
    """Write a pack.tar.xz archive containing sub/item.txt."""
    tar_xz = tmp_path / "pack.tar.xz"
    with lzma.open(tar_xz, "wb") as xzf:
        with tarfile.open(fileobj=xzf, mode="w") as tf:
            info = tarfile.TarInfo("sub/item.txt")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    tar_sha = hashlib.sha256(tar_xz.read_bytes()).hexdigest()
    return tar_xz, tar_sha


def test_install_archive_single_xz_with_valid_hashes_writes_payload(
    tmp_path: pathlib.Path,
) -> None:
    """Valid single_xz archive decompresses atomically to target path."""
    payload = b"mesa"
    xz_path, xz_sha, raw_sha = _write_xz_fixture(tmp_path, payload)
    dest = tmp_path / "data"
    bundle = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=len(payload),
        unpacked_sha256=raw_sha,
    )
    _archive._install_archive(xz_path, dest, bundle)
    assert (dest / "demo.bin").read_bytes() == payload


def test_install_archive_with_unpacked_sha_mismatch_cleans_tmp_files(
    tmp_path: pathlib.Path,
) -> None:
    """Unpacked digest mismatch raises ValueError and removes .tmp files."""
    xz_path, xz_sha, _ = _write_xz_fixture(tmp_path)
    bad = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=4,
        unpacked_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="Unpacked SHA-256 mismatch"):
        _archive._install_archive(xz_path, tmp_path / "bad_sha", bad)
    assert not list((tmp_path / "bad_sha").glob("*.tmp.*"))


def test_install_archive_with_unpacked_size_mismatch_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """Unpacked byte-count mismatch raises ValueError."""
    xz_path, xz_sha, raw_sha = _write_xz_fixture(tmp_path)
    bad = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=999,
        unpacked_sha256=raw_sha,
    )
    with pytest.raises(ValueError, match="Unpacked size mismatch"):
        _archive._install_archive(xz_path, tmp_path / "bad_sz", bad)


def test_install_archive_with_archive_sha_mismatch_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """Archive digest mismatch fails before decompression."""
    xz_path, _, _ = _write_xz_fixture(tmp_path)
    wrong = _sample_bundle(archive_sha256="a" * 64)
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        _archive._install_archive(xz_path, tmp_path / "bad_arc", wrong)


def test_install_archive_with_unknown_bundle_kind_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """Unsupported bundle kind raises explicit ValueError."""
    xz_path, xz_sha, _ = _write_xz_fixture(tmp_path)
    with pytest.raises(ValueError, match="Unsupported bundle kind"):
        _archive._install_archive(
            xz_path,
            tmp_path / "bad_kind",
            _sample_bundle(kind="tar_bogus", archive_sha256=xz_sha),
        )


def test_install_archive_tar_xz_extracts_verified_tree(
    tmp_path: pathlib.Path,
) -> None:
    """Verified tar_xz archive extracts expected member files."""
    payload = b"mesa"
    tar_xz, tar_sha = _write_tar_xz_fixture(tmp_path, payload)
    bundle = _sample_bundle(
        name="pack",
        kind="tar_xz",
        archive="pack.tar.xz",
        target_relpath="sub",
        archive_sha256=tar_sha,
        unpacked_size_bytes=len(payload),
    )
    _archive._install_archive(tar_xz, tmp_path / "tar_ok", bundle)
    assert (tmp_path / "tar_ok" / "sub" / "item.txt").read_bytes() == payload


def test_install_archive_drains_trailing_tar_padding_through_zstd_cli_pipe(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Draining trailing tar padding avoids SIGPIPE (-13) on zstd CLI pipe."""
    payload = b"mesa"
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w") as tf:
        info = tarfile.TarInfo("sub/item.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    # Append 512 KiB of zero padding after the end-of-archive blocks so the
    # child remains blocked writing to stdout if the reader closes early.
    padded_tar_bytes = tar_buf.getvalue() + b"\x00" * (512 * 1024)
    padded_tar = tmp_path / "padded.tar.zst"
    padded_tar.write_bytes(padded_tar_bytes)
    padded_sha = hashlib.sha256(padded_tar_bytes).hexdigest()

    helper = tmp_path / "fake_zstd.py"
    helper.write_text(
        f"#!{sys.executable}\n"
        "import pathlib, signal, sys\n"
        "signal.signal(signal.SIGPIPE, signal.SIG_DFL)\n"
        "data = pathlib.Path(sys.argv[2]).read_bytes()\n"
        "out = sys.stdout.buffer\n"
        "for pos in range(0, len(data), 16384):\n"
        "    out.write(data[pos : pos + 16384])\n"
        "out.flush()\n",
        encoding="utf-8",
    )
    helper.chmod(0o755)

    real_zstd = shutil.which("zstd")
    monkeypatch.setitem(sys.modules, "compression", None)
    monkeypatch.setitem(sys.modules, "compression.zstd", None)
    monkeypatch.setitem(sys.modules, "zstandard", None)
    monkeypatch.setattr(shutil, "which", lambda _name: str(helper))

    fake_bundle = _sample_bundle(
        name="pack",
        kind="tar_zst",
        archive="padded.tar.zst",
        target_relpath="sub",
        archive_sha256=padded_sha,
        unpacked_size_bytes=len(payload),
    )
    fake_dest = tmp_path / "tar_zst_fake"
    _archive._install_archive(padded_tar, fake_dest, fake_bundle)
    assert (fake_dest / "sub" / "item.txt").read_bytes() == payload

    if real_zstd is not None:
        real_zst = tmp_path / "real.tar.zst"
        compressed = subprocess.run(
            [real_zstd, "-q", "-c", str(padded_tar)],
            check=True,
            capture_output=True,
        ).stdout
        real_zst.write_bytes(compressed)
        real_sha = hashlib.sha256(compressed).hexdigest()
        monkeypatch.setattr(shutil, "which", lambda _name: real_zstd)
        real_bundle = _sample_bundle(
            name="pack",
            kind="tar_zst",
            archive="real.tar.zst",
            target_relpath="sub",
            archive_sha256=real_sha,
            unpacked_size_bytes=len(payload),
        )
        real_dest = tmp_path / "tar_zst_real"
        _archive._install_archive(real_zst, real_dest, real_bundle)
        assert (real_dest / "sub" / "item.txt").read_bytes() == payload


def test_install_archive_tar_xz_with_size_mismatch_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """Tar byte-sum mismatch raises ValueError."""
    tar_xz, tar_sha = _write_tar_xz_fixture(tmp_path)
    bad = _sample_bundle(
        name="pack",
        kind="tar_xz",
        archive="pack.tar.xz",
        target_relpath="sub",
        archive_sha256=tar_sha,
        unpacked_size_bytes=999,
    )
    with pytest.raises(ValueError, match="Unpacked byte sum mismatch"):
        _archive._install_archive(tar_xz, tmp_path / "tar_bad", bad)


def _mock_urlopen_with(
    monkeypatch: pytest.MonkeyPatch, data: bytes
) -> list[str]:
    """Install mock urllib.request.urlopen returning data and capture Auth."""
    seen_auth: list[str] = []

    class _Resp:
        def __init__(self, buf: bytes) -> None:
            self._buf = io.BytesIO(buf)

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, n: int) -> bytes:
            return self._buf.read(n)

    def fake_urlopen(req: object, timeout: int = 120) -> _Resp:
        headers = getattr(req, "headers", {})
        seen_auth.append(headers.get("Authorization", ""))
        return _Resp(data)

    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return seen_auth


def test_download_archive_with_matching_size_saves_file_and_auth_header(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Matching download writes bytes and passes GITHUB_TOKEN bearer auth."""
    seen_auth = _mock_urlopen_with(monkeypatch, b"hello")
    dl_ok = tmp_path / "dl" / "ok.bin"
    _archive._download_archive("https://github.com/org/repo/ok.bin", dl_ok, 5)
    assert dl_ok.read_bytes() == b"hello"
    assert seen_auth == ["Bearer tok"]


def test_download_archive_with_size_mismatch_removes_part_file(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Short download raises ValueError and leaves no partial .part files."""
    _mock_urlopen_with(monkeypatch, b"hello")
    dl_bad = tmp_path / "dl" / "bad.bin"
    with pytest.raises(ValueError, match="Downloaded size mismatch"):
        _archive._download_archive(
            "https://github.com/org/repo/bad.bin", dl_bad, 10, attempts=1
        )
    assert not list((tmp_path / "dl").glob("*.part.*"))


def test_verify_file_sha256_with_invalid_hex_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """Non-64-char SHA string is rejected immediately."""
    with pytest.raises(ValueError, match="Invalid expected SHA-256"):
        manifest.verify_file_sha256(tmp_path / "none", "bad")


def test_verify_file_sha256_with_mismatched_digest_raises_value_error(
    tmp_path: pathlib.Path,
) -> None:
    """File digest mismatch raises explicit ValueError."""
    sample_file = tmp_path / "blob.bin"
    sample_file.write_bytes(b"abc")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        manifest.verify_file_sha256(sample_file, "a" * 64)


@pytest.mark.parametrize(
    "bad_toml",
    [
        "[broken",
        "other = 1\n",
        "tables = [1]\n",
        '[[tables]]\nname="x"\nextra=1\n',
        '[[tables]]\nname=""\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename=""\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="zz"\n'
        'size_bytes=1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=-1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=[]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=["t", "t"]\n',
    ],
)
def test_parse_manifest_text_with_invalid_schema_raises_value_error(
    bad_toml: str,
) -> None:
    """Invalid manifest TOML schemas fail loudly."""
    with pytest.raises(ValueError):
        manifest.parse_manifest_text(bad_toml)


def test_collect_manifest_relpaths_missing_or_short_tsv_returns_false(
    tmp_path: pathlib.Path,
) -> None:
    """Missing or malformed manifest TSV reports (False, [])."""
    bad_tsv = tmp_path / "bad.tsv"
    bad_tsv.write_text("only_two\tcols\n", encoding="utf-8")
    assert _archive._collect_manifest_relpaths("missing.tsv", tmp_path) == (
        False,
        [],
    )
    assert _archive._collect_manifest_relpaths("bad.tsv", tmp_path) == (
        False,
        [],
    )


def test_find_unexpected_entries_with_legacy_dir_lists_dirname(
    tmp_path: pathlib.Path,
) -> None:
    """_find_unexpected_entries lists unowned subdirectories under data root."""
    data_root = tmp_path / "data_root"
    legacy_dir = data_root / "eos_4d_slices"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "nested.bin").write_bytes(b"1")
    assert _archive._find_unexpected_entries(data_root, set()) == [
        "eos_4d_slices"
    ]


def test_find_unexpected_entries_with_absent_root_returns_empty(
    tmp_path: pathlib.Path,
) -> None:
    """_find_unexpected_entries returns [] when data root does not exist."""
    assert _archive._find_unexpected_entries(tmp_path / "absent", set()) == []


def test_clean_runtime_cache_with_purge_legacy_removes_file_and_legacy_dir(
    tmp_path: pathlib.Path,
) -> None:
    """clean_runtime_cache removes file cache_dir and legacy data subdir."""
    data_root = tmp_path / "data_root"
    legacy_dir = data_root / "eos_4d_slices"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "nested.bin").write_bytes(b"1")
    cache_file = tmp_path / "v1"
    cache_file.write_bytes(b"z")
    removed = verify.clean_runtime_cache(
        cache_dir=cache_file,
        data_dir=data_root,
        purge_legacy_in_data=True,
        quiet=False,
    )
    assert cache_file in removed and legacy_dir in removed


def test_clean_runtime_cache_version_dir_removes_v1_directory(
    tmp_path: pathlib.Path,
) -> None:
    """clean_runtime_cache removes v1 subdir under directory cache root."""
    data_root = tmp_path / "data_root"
    cache_dir = tmp_path / "cache_dir"
    (cache_dir / "v1").mkdir(parents=True)
    (cache_dir / "v1" / "dummy.bin").write_bytes(b"abc")
    removed = verify.clean_runtime_cache(
        cache_dir=cache_dir,
        data_dir=data_root,
        purge_legacy_in_data=False,
        quiet=False,
    )
    assert (cache_dir / "v1") in removed
    assert not (cache_dir / "v1").exists()


def test_data_cli_fetch_with_unknown_bundle_exits_nonzero() -> None:
    """spyres data fetch rejects unrecognized bundle names."""
    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--bundle", "does-not-exist"])
    assert exc.value.code != 0


def test_data_cli_path_returns_exit_zero(tmp_path: pathlib.Path) -> None:
    """spyres data path exits 0 cleanly."""
    assert cli.main(["path", "--dest", str(tmp_path / "data_root")]) == 0


def test_data_cli_clean_cache_missing_dir_returns_exit_zero(
    tmp_path: pathlib.Path,
) -> None:
    """spyres data clean-cache with non-existent directory exits 0 quietly."""
    assert (
        cli.main(
            [
                "clean-cache",
                "--cache-dir",
                str(tmp_path / "none_cache"),
                "--quiet",
            ]
        )
        == 0
    )
