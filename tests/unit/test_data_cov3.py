# SPDX-License-Identifier: GPL-3.0-or-later
"""Offline unit tests for ``spyres.data`` archive, manifest, and CLI."""

from __future__ import annotations

import hashlib
import io
import lzma
import pathlib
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


def test_archive_download_install_and_verify_error_paths(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise ``_archive`` download, decompression, and error paths."""
    payload = b"mesa"
    xz_path = tmp_path / "demo.bin.xz"
    with lzma.open(xz_path, "wb") as fh:
        fh.write(payload)
    xz_sha = hashlib.sha256(xz_path.read_bytes()).hexdigest()
    raw_sha = hashlib.sha256(payload).hexdigest()

    dest = tmp_path / "data"
    bundle = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=len(payload),
        unpacked_sha256=raw_sha,
    )
    _archive._install_archive(xz_path, dest, bundle)
    assert (dest / "demo.bin").read_bytes() == payload

    # Checksum & size mismatch paths remove partial temporary files cleanly.
    bad_raw_bundle = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=len(payload),
        unpacked_sha256="f" * 64,
    )
    with pytest.raises(ValueError, match="Unpacked SHA-256 mismatch"):
        _archive._install_archive(xz_path, tmp_path / "bad_sha", bad_raw_bundle)
    assert not list((tmp_path / "bad_sha").glob("*.tmp.*"))

    bad_sz_bundle = _sample_bundle(
        archive_sha256=xz_sha,
        unpacked_size_bytes=999,
        unpacked_sha256=raw_sha,
    )
    with pytest.raises(ValueError, match="Unpacked size mismatch"):
        _archive._install_archive(xz_path, tmp_path / "bad_sz", bad_sz_bundle)

    wrong_arc_bundle = _sample_bundle(archive_sha256="a" * 64)
    with pytest.raises(ValueError, match="Archive SHA-256 mismatch"):
        _archive._install_archive(
            xz_path, tmp_path / "bad_arc", wrong_arc_bundle
        )

    with pytest.raises(ValueError, match="Unsupported bundle kind"):
        _archive._install_archive(
            xz_path,
            tmp_path / "bad_kind",
            _sample_bundle(kind="tar_bogus", archive_sha256=xz_sha),
        )

    # Tar extraction and size mismatch verification.
    tar_xz = tmp_path / "pack.tar.xz"
    with lzma.open(tar_xz, "wb") as xzf:
        with tarfile.open(fileobj=xzf, mode="w") as tf:
            info = tarfile.TarInfo("sub/item.txt")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))
    tar_sha = hashlib.sha256(tar_xz.read_bytes()).hexdigest()
    tar_bundle = _sample_bundle(
        name="pack",
        kind="tar_xz",
        archive="pack.tar.xz",
        target_relpath="sub",
        archive_sha256=tar_sha,
        unpacked_size_bytes=len(payload),
    )
    _archive._install_archive(tar_xz, tmp_path / "tar_ok", tar_bundle)
    assert (tmp_path / "tar_ok" / "sub" / "item.txt").read_bytes() == payload
    with pytest.raises(ValueError, match="Unpacked byte sum mismatch"):
        _archive._install_archive(
            tar_xz,
            tmp_path / "tar_bad",
            _sample_bundle(
                name="pack",
                kind="tar_xz",
                archive="pack.tar.xz",
                target_relpath="sub",
                archive_sha256=tar_sha,
                unpacked_size_bytes=999,
            ),
        )

    # Mocked urllib download succeeds and size mismatch removes .part file.
    class _Resp:
        def __init__(self, data: bytes) -> None:
            self._buf = io.BytesIO(data)

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self, n: int) -> bytes:
            return self._buf.read(n)

    seen_auth: list[str] = []

    def fake_urlopen(req: object, timeout: int = 120) -> _Resp:
        headers = getattr(req, "headers", {})
        seen_auth.append(headers.get("Authorization", ""))
        return _Resp(b"hello")

    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    dl_ok = tmp_path / "dl" / "ok.bin"
    _archive._download_archive("https://github.com/org/repo/ok.bin", dl_ok, 5)
    assert dl_ok.read_bytes() == b"hello"
    assert seen_auth == ["Bearer tok"]

    dl_bad = tmp_path / "dl" / "bad.bin"
    with pytest.raises(ValueError, match="Downloaded size mismatch"):
        _archive._download_archive(
            "https://github.com/org/repo/bad.bin", dl_bad, 10
        )
    assert not list((tmp_path / "dl").glob("*.part.*"))


def test_manifest_validation_unexpected_entries_and_clean_cache(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise manifest errors, legacy cleanup, and ``spyres data`` CLI."""
    with pytest.raises(ValueError, match="Invalid expected SHA-256"):
        manifest.verify_file_sha256(tmp_path / "none", "bad")

    sample_file = tmp_path / "blob.bin"
    sample_file.write_bytes(b"abc")
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        manifest.verify_file_sha256(sample_file, "a" * 64)

    for bad_toml in (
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
        '[[tables]]\nname="x"\nfilename="a"\nsha256="zz"\nsize_bytes=1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=-1\ntensors=["t"]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=[]\n',
        '[[tables]]\nname="x"\nfilename="a"\nsha256="'
        + "a" * 64
        + '"\nsize_bytes=1\ntensors=["t", "t"]\n',
    ):
        with pytest.raises(ValueError):
            manifest.parse_manifest_text(bad_toml)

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

    data_root = tmp_path / "data_root"
    legacy_dir = data_root / "eos_4d_slices"
    legacy_dir.mkdir(parents=True)
    (legacy_dir / "nested.bin").write_bytes(b"1")
    assert _archive._find_unexpected_entries(data_root, set()) == [
        "eos_4d_slices"
    ]
    assert _archive._find_unexpected_entries(tmp_path / "absent", set()) == []

    cache_file = tmp_path / "v1"
    cache_file.write_bytes(b"z")
    removed = verify.clean_runtime_cache(
        cache_dir=cache_file,
        data_dir=data_root,
        purge_legacy_in_data=True,
        quiet=False,
    )
    assert cache_file in removed and legacy_dir in removed

    cache_dir = tmp_path / "cache_dir"
    (cache_dir / "v1").mkdir(parents=True)
    (cache_dir / "v1" / "dummy.bin").write_bytes(b"abc")
    removed_dir = verify.clean_runtime_cache(
        cache_dir=cache_dir,
        data_dir=data_root,
        purge_legacy_in_data=False,
        quiet=False,
    )
    assert (cache_dir / "v1") in removed_dir
    assert not (cache_dir / "v1").exists()

    with pytest.raises(SystemExit) as exc:
        cli.main(["fetch", "--bundle", "does-not-exist"])
    assert exc.value.code != 0
    assert cli.main(["path", "--dest", str(data_root)]) == 0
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
