# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for cache isolation in ``run_capture.py``."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType

import pytest

REPLAY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "fortran_mesa"
    / "replay"
)


def _load_run_capture() -> ModuleType:
    if str(REPLAY) not in sys.path:
        sys.path.insert(0, str(REPLAY))
    spec = importlib.util.spec_from_file_location(
        "run_capture", REPLAY / "run_capture.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    try:
        sys.modules["run_capture"] = mod
        spec.loader.exec_module(mod)
        return mod
    except ModuleNotFoundError as exc:
        if exc.name != "spyres._rust":
            raise
    # Pure-Python test runs without compiled spyres._rust cannot import
    # run_stepdumps's CLI bridge; install a minimal stub while loading.
    stub = ModuleType("run_stepdumps")
    stub.OMP_THREADS = 4  # type: ignore[attr-defined]
    stub._header = lambda *_a, **_kw: []  # type: ignore[attr-defined]
    prev = sys.modules.get("run_stepdumps")
    sys.modules["run_stepdumps"] = stub
    try:
        sys.modules["run_capture"] = mod
        spec.loader.exec_module(mod)
    finally:
        if prev is None:
            sys.modules.pop("run_stepdumps", None)
        else:
            sys.modules["run_stepdumps"] = prev
    return mod


rc = _load_run_capture()


def test_resolve_caches_dir_ignores_inherited_env_and_defaults_to_scratch(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesa_dir = tmp_path / "mesa"
    scratch = tmp_path / "scratch"
    mesa_dir.mkdir()
    monkeypatch.setenv("MESA_CACHES_DIR", str(mesa_dir / "data" / "kap_data"))
    resolved = rc.resolve_caches_dir(mesa_dir, scratch, None)
    assert resolved == (scratch / "mesa_caches").resolve()


def test_resolve_caches_dir_rejects_equal_or_nested_mesa_paths(
    tmp_path: pathlib.Path,
) -> None:
    mesa_dir = tmp_path / "mesa"
    mesa_dir.mkdir()
    scratch = tmp_path / "scratch"
    bad_paths = (
        mesa_dir,
        mesa_dir / "data" / "kap_data" / "cache",
        tmp_path,
    )
    for bad in bad_paths:
        with pytest.raises(ValueError, match="strictly outside --mesa-dir"):
            rc.resolve_caches_dir(mesa_dir, scratch, bad)


def test_resolve_caches_dir_accepts_explicit_external_path_and_header(
    tmp_path: pathlib.Path,
) -> None:
    mesa_dir = tmp_path / "mesa"
    scratch = tmp_path / "scratch"
    external = tmp_path / "shared_caches"
    mesa_dir.mkdir()
    resolved = rc.resolve_caches_dir(mesa_dir, scratch, external)
    assert resolved == external.resolve()

    case_dir = tmp_path / "case"
    case_dir.mkdir()
    base_meta = {
        "mesa_version": "r26.4.1",
        "compiler": "gfortran 15.2.0",
        "mesa_sdk_version": "x86_64-linux-26.6.1",
    }
    hdr_default = rc._header(
        case_dir,
        "star/ns_c",
        1,
        "first of run",
        {**base_meta, "mesa_caches": "isolated (default)"},
    )
    hdr_explicit = rc._header(
        case_dir,
        "star/ns_c",
        1,
        "first of run",
        {**base_meta, "mesa_caches": "isolated (explicit)"},
    )
    assert "# mesa_caches: isolated (default)" in hdr_default
    assert "# mesa_caches: isolated (explicit)" in hdr_explicit
    assert all(str(tmp_path) not in ln for ln in hdr_default + hdr_explicit)


def test_build_overlay_isolates_data_caches(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesa_dir = tmp_path / "mesa"
    (mesa_dir / "star" / "private").mkdir(parents=True)
    (mesa_dir / "star" / "private" / "star_solver.f90").write_text("! solver\n")
    (mesa_dir / "lib").mkdir()
    (mesa_dir / "lib" / "libstar.a").write_bytes(b"clean archive")
    (mesa_dir / "include").mkdir()
    (mesa_dir / "other").mkdir()
    for sub in ("eosPC_support_data", "kap_data"):
        (mesa_dir / "data" / sub / "cache").mkdir(parents=True)
        (mesa_dir / "data" / sub / "cache" / "old.bin").write_bytes(b"cached")
        (mesa_dir / "data" / sub / "table.dat").write_text("tbl\n")
    (mesa_dir / "data" / "misc").mkdir(parents=True)
    (mesa_dir / "data" / "misc" / "plain.dat").write_text("plain\n")

    class _DummyManifest:
        marker = "FM_REPLAY_TEST"

    monkeypatch.setattr(
        rc.replay_patch, "load_manifest", lambda _p, _f: _DummyManifest()
    )
    monkeypatch.setattr(
        rc.replay_patch,
        "required_package_dirs",
        lambda _m: {"star"},
    )
    monkeypatch.setattr(rc.replay_patch, "patch_tree", lambda _o, _m: None)
    monkeypatch.setattr(rc.stepdump_patch, "patch_text", lambda t: t)

    def _noop_run(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(rc.subprocess, "run", _noop_run)

    overlay = tmp_path / "scratch" / "mesa_overlay"
    rc.build_overlay(mesa_dir, overlay, env={"MESA_DIR": str(overlay)})

    ov_data = overlay / "data"
    assert ov_data.is_dir() and not ov_data.is_symlink()
    for sub in ("eosPC_support_data", "kap_data"):
        ov_sub = ov_data / sub
        ov_cache = ov_sub / "cache"
        assert ov_sub.is_dir() and not ov_sub.is_symlink()
        assert ov_cache.is_dir() and not ov_cache.is_symlink()
        assert list(ov_cache.iterdir()) == []
        assert (ov_sub / "table.dat").is_symlink()
    assert (ov_data / "misc").is_symlink()
    assert (overlay / "other").is_symlink()
    assert (
        mesa_dir / "data" / "eosPC_support_data" / "cache" / "old.bin"
    ).exists()
