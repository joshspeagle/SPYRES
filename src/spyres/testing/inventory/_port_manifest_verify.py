# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation helpers for ``port_manifest.verify_port_manifest`` (`#174`).

The manifest carries no status, so nothing here judges how far a file is
ported: the routine table derives that from the routine map. These checks
keep the manifest itself sound: upstream metadata against MESA 26.4.1,
implementing files and mapped symbols, and upstream metadata unchanged
relative to the base branch.
"""

from __future__ import annotations

import hashlib
import pathlib
import subprocess

from spyres.testing.inventory import _port_parsers, port_manifest


def _is_safe_relpath(rel: str) -> bool:
    """Return ``True`` when ``rel`` is a normalized relative POSIX path."""
    if not rel or rel.startswith("/") or "\\" in rel or ":" in rel:
        return False
    parts = rel.split("/")
    return all(part not in {"", ".", ".."} for part in parts)


def _git_tracked_files(repo_root: pathlib.Path) -> frozenset[str] | None:
    """Return Git-tracked relative paths when ``repo_root`` is a Git repo."""
    if not (repo_root / ".git").exists():
        return None
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-files", "-z"],
        check=False,
        capture_output=True,
    )
    if proc.returncode != 0:
        return None
    return frozenset(
        tok.decode("utf-8", errors="replace")
        for tok in proc.stdout.split(b"\x00")
        if tok
    )


def _verify_entry_spyres_files(
    entry: port_manifest.PortManifestEntry,
    repo_root: pathlib.Path,
    tracked: frozenset[str] | None,
    errors: list[str],
) -> None:
    up = entry.upstream_path
    if entry.routine_map and not entry.spyres_files:
        errors.append(f"{up}: routine_map requires spyres_files")
    for rel_fm in entry.spyres_files:
        if not _is_safe_relpath(rel_fm) or not rel_fm.startswith(
            ("crates/", "src/spyres/")
        ):
            errors.append(
                f"{up}: spyres_file {rel_fm!r} must be a safe path "
                "in crates/ or src/spyres/"
            )
            continue
        if not (repo_root / rel_fm).is_file():
            errors.append(f"{up}: missing spyres_file {rel_fm!r}")
        elif tracked is not None and rel_fm not in tracked:
            errors.append(f"{up}: spyres_file {rel_fm!r} is not tracked in git")


def _verify_entry_upstream_and_routines(
    entry: port_manifest.PortManifestEntry,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None,
    sym_cache: dict[str, set[str]],
    errors: list[str],
) -> None:
    up = entry.upstream_path
    if mesa_dir is not None:
        up_file = mesa_dir / up
        if up_file.is_file():
            raw_bytes = up_file.read_bytes()
            actual_lines = len(raw_bytes.splitlines())
            actual_sha = hashlib.sha256(raw_bytes).hexdigest()
            if actual_lines != entry.upstream_lines:
                errors.append(
                    f"{up}: upstream_lines={entry.upstream_lines} != "
                    f"actual {actual_lines}"
                )
            if actual_sha != entry.upstream_sha256:
                errors.append(
                    f"{up}: upstream_sha256 mismatch vs {mesa_dir.name}"
                )
        elif (
            entry.module not in port_manifest.BUNDLED_MODULES
            and not up.endswith((".c", ".h"))
        ):
            errors.append(
                f"{up}: missing upstream source file in {mesa_dir.name}"
            )

    keys = {k for k, _ in entry.routine_map}
    for name in entry.routine_map_partial:
        if name not in keys:
            errors.append(
                f"{up}: routine_map_partial[{name!r}] is not a routine_map key"
            )
    allowed_files = frozenset(entry.spyres_files)
    for proc, target in entry.routine_map:
        if "::" not in target:
            errors.append(
                f"{up}: routine_map[{proc!r}]={target!r} must use "
                "'<spyres_file>::<symbol>'"
            )
            continue
        rel_fm, syms_raw = target.split("::", 1)
        if rel_fm not in allowed_files:
            errors.append(
                f"{up}: routine_map[{proc!r}] file {rel_fm!r} not in "
                "spyres_files"
            )
            continue
        fm_path = repo_root / rel_fm
        if fm_path.is_file():
            if rel_fm not in sym_cache:
                sym_cache[rel_fm] = _port_parsers.extract_spyres_symbols(
                    fm_path
                )
            avail = sym_cache[rel_fm]
            for owner, clean_sym in _port_parsers.split_target_symbols(
                syms_raw
            ):
                if owner is not None:
                    found = clean_sym in _port_parsers.rust_impl_methods(
                        _port_parsers.strip_rust_comments_and_strings(
                            fm_path.read_text(encoding="utf-8")
                        )
                    ).get(owner, set())
                else:
                    found = bool(clean_sym) and clean_sym in avail
                if not found:
                    shown = f"{owner}::{clean_sym}" if owner else clean_sym
                    errors.append(
                        f"{up}: symbol {shown!r} not found in {rel_fm}"
                    )


def _verify_base_immutability(
    manifest: port_manifest.PortManifest,
    base_manifest: port_manifest.PortManifest,
    seen_paths: set[str],
    errors: list[str],
) -> None:
    base_by_path = base_manifest.by_upstream_path()
    same_commit = manifest.upstream_commit == base_manifest.upstream_commit
    if same_commit and set(base_by_path) != seen_paths:
        errors.append(
            "upstream_path inventory differs from base_manifest while "
            "upstream_commit is unchanged"
        )
    for entry in manifest.entries:
        prev = base_by_path.get(entry.upstream_path)
        if prev is None:
            continue
        if same_commit and (
            entry.module != prev.module
            or entry.upstream_lines != prev.upstream_lines
            or entry.upstream_sha256 != prev.upstream_sha256
        ):
            errors.append(
                f"{entry.upstream_path}: upstream metadata "
                "(module/upstream_lines/upstream_sha256) modified relative to "
                "base_manifest"
            )


def verify_port_manifest_impl(
    manifest: port_manifest.PortManifest,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path | None = None,
    base_manifest: port_manifest.PortManifest | None = None,
) -> list[str]:
    """Run all schema, routine-map, and base-diff invariants."""
    errors: list[str] = []
    if manifest.upstream_version != port_manifest.EXPECTED_UPSTREAM_VERSION:
        errors.append(
            f"upstream_version={manifest.upstream_version!r} != "
            f"{port_manifest.EXPECTED_UPSTREAM_VERSION!r}"
        )
    if manifest.upstream_commit != port_manifest.EXPECTED_UPSTREAM_COMMIT:
        errors.append(
            f"upstream_commit={manifest.upstream_commit!r} != "
            f"{port_manifest.EXPECTED_UPSTREAM_COMMIT!r}"
        )
    if manifest.archive_md5 != port_manifest.EXPECTED_ARCHIVE_MD5:
        errors.append(
            f"archive_md5={manifest.archive_md5!r} != "
            f"{port_manifest.EXPECTED_ARCHIVE_MD5!r}"
        )

    valid_modules = frozenset(port_manifest.MODULE_ORDER)
    seen_paths: set[str] = set()
    sym_cache: dict[str, set[str]] = {}
    tracked = _git_tracked_files(repo_root)

    entry_paths = [e.upstream_path for e in manifest.entries]
    if entry_paths != sorted(entry_paths):
        errors.append("[[files]] entries must be sorted by upstream_path")

    for entry in manifest.entries:
        up = entry.upstream_path
        if not _is_safe_relpath(up):
            errors.append(f"{up!r}: unsafe or non-normalized upstream_path")
        if up in seen_paths:
            errors.append(f"{up}: duplicate upstream_path")
        seen_paths.add(up)

        if entry.module not in valid_modules:
            errors.append(f"{up}: unknown module {entry.module!r}")
        expected_mod = _port_parsers.classify_upstream_relpath(up)
        if expected_mod is not None and entry.module != expected_mod:
            errors.append(
                f"{up}: module={entry.module!r} != classified {expected_mod!r}"
            )
        if entry.upstream_lines < 0:
            errors.append(f"{up}: negative upstream_lines")

        _verify_entry_spyres_files(entry, repo_root, tracked, errors)
        _verify_entry_upstream_and_routines(
            entry, repo_root, mesa_dir, sym_cache, errors
        )

    if mesa_dir is not None and mesa_dir.is_dir():
        for disk_path in sorted(mesa_dir.rglob("*")):
            if not disk_path.is_file():
                continue
            rel = disk_path.relative_to(mesa_dir).as_posix()
            if (
                _port_parsers.classify_upstream_relpath(rel) is not None
                and rel not in seen_paths
            ):
                errors.append(
                    f"{rel}: upstream MESA 26.4.1 file missing from "
                    "port_manifest.toml"
                )

    if base_manifest is not None:
        _verify_base_immutability(manifest, base_manifest, seen_paths, errors)
    return errors
