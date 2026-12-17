#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-executable LCOV export and stale-binary cleanup for Rust shards.

When ``cargo llvm-cov report`` passes dozens of workspace test binaries to a
single ``llvm-cov export -object ...`` invocation, LLVM deduplicates coverage
mappings by function name across objects compiled with different dependency
hashes, triggering ``functions have mismatched data`` warnings and zeroing
covered lines in crates such as ``spyres-autodiff`` (``#345``).

This helper gives two subcommands used by ``scripts/dashboard/run_coverage.sh``:

- ``clean-stale``: removes cached instrumented workspace test executables under
  ``target/<profile>/build/`` (Cargo v2 layout) and ``target/<profile>/deps/``
  before a coverage run so restored target caches cannot feed stale binaries
  into reporting while keeping third-party build artifacts intact.
- ``export``: merges shard ``.profraw`` files once with ``llvm-profdata``, runs
  ``llvm-cov export --format=lcov`` separately on each instrumented workspace
  executable, and unions the per-binary LCOV reports with
  ``scripts/dashboard/merge_lcov.py``.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import re
import subprocess
import tempfile
import tomllib
from collections.abc import Sequence
from typing import Protocol

DEFAULT_IGNORE_FILENAME_REGEX = (
    r"(/\.cargo/|/\.rustup/|/lib/rustlib/|/rustc/|(^|/)crates/spyres-py/|"
    r"(^|/)(unit_tests/|tests/|tests\.rs$|[^/]*_tests\.rs$))"
)
_ELF_MAGIC = b"\x7fELF"
_COVMAP_NEEDLE = b"__llvm_covmap"
_CHUNK_BYTES = 1024 * 1024
_HEX_HASH_RE = re.compile(r"^[0-9a-f]{8,}$")
_SKIP_EXACT_NAMES = frozenset({"build_script_build"})
_SKIP_SUFFIXES = (
    ".so",
    ".dylib",
    ".dll",
    ".rlib",
    ".rmeta",
    ".d",
    ".o",
    ".a",
    ".pdb",
    ".exp",
    ".lib",
    ".profraw",
    ".profdata",
    ".lcov",
    ".json",
    ".txt",
)


class _MergeLcovModule(Protocol):
    """Typed subset of ``scripts/dashboard/merge_lcov.py`` used here."""

    def read_lcov(
        self,
        path: pathlib.Path,
        lines: dict[str, dict[int, int]],
        *,
        exclude_tests: bool = True,
        repo_root: pathlib.Path | None = None,
        exclude_crates: frozenset[str] = ...,
        _cfg_test_cache: dict[pathlib.Path, frozenset[int]] | None = None,
        _external_test_cache: dict[
            pathlib.Path,
            tuple[frozenset[pathlib.Path], frozenset[pathlib.Path]],
        ]
        | None = None,
    ) -> None: ...

    def write_lcov(
        self,
        lines: dict[str, dict[int, int]],
        out_path: pathlib.Path,
    ) -> None: ...


def _load_merge_lcov() -> _MergeLcovModule:
    """Load sibling ``merge_lcov.py`` reliably under any entrypoint."""
    path = pathlib.Path(__file__).with_name("merge_lcov.py")
    spec = importlib.util.spec_from_file_location("merge_lcov", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load merge_lcov module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _binary_stem(filename: str) -> str:
    """Strip Cargo's trailing ``-<hash>`` from an executable filename."""
    stem, sep, tail = filename.rpartition("-")
    if sep and _HEX_HASH_RE.match(tail):
        return stem
    return filename


def _is_candidate_name(name: str) -> bool:
    """Return ``True`` when ``name`` looks like a Cargo test or bin binary."""
    if name in _SKIP_EXACT_NAMES or name.startswith("build_script_build-"):
        return False
    if ".so." in name or name.endswith(_SKIP_SUFFIXES):
        return False
    return True


def _has_llvm_covmap(path: pathlib.Path) -> bool:
    """Return ``True`` for executable ELF files carrying coverage maps."""
    if path.is_symlink() or not path.is_file():
        return False
    if not os.access(path, os.X_OK):
        return False
    overlap = len(_COVMAP_NEEDLE) - 1
    try:
        with path.open("rb") as fh:
            head = fh.read(4)
            if head != _ELF_MAGIC:
                return False
            buf = head + fh.read(_CHUNK_BYTES)
            while buf:
                if _COVMAP_NEEDLE in buf:
                    return True
                nxt = fh.read(_CHUNK_BYTES)
                if not nxt:
                    break
                buf = buf[-overlap:] + nxt
    except OSError:
        return False
    return False


def _collect_workspace_targets(
    repo_root: pathlib.Path | None,
    exclude_crates: frozenset[str],
) -> tuple[frozenset[str], frozenset[str]]:
    """Collect ``(allowed_stems, excluded_stems)`` across ``crates/*/``."""
    if repo_root is None or not (repo_root / "crates").is_dir():
        return frozenset(), frozenset()
    allowed: set[str] = set()
    excluded: set[str] = set()
    for crate_dir in sorted((repo_root / "crates").iterdir()):
        cargo_toml = crate_dir / "Cargo.toml"
        if not crate_dir.is_dir() or not cargo_toml.is_file():
            continue
        data = tomllib.loads(cargo_toml.read_text(encoding="utf-8"))
        pkg_name = str(data.get("package", {}).get("name", crate_dir.name))
        is_excluded = (
            crate_dir.name in exclude_crates or pkg_name in exclude_crates
        )
        stems: set[str] = {
            crate_dir.name.replace("-", "_"),
            pkg_name.replace("-", "_"),
        }
        lib_tbl = data.get("lib")
        if isinstance(lib_tbl, dict) and lib_tbl.get("name"):
            stems.add(str(lib_tbl["name"]).replace("-", "_"))
        for section in ("bin", "test"):
            for entry in data.get(section, ()):
                if isinstance(entry, dict) and entry.get("name"):
                    stems.add(str(entry["name"]).replace("-", "_"))
        bin_dir = crate_dir / "src" / "bin"
        if bin_dir.is_dir():
            for p in bin_dir.glob("*.rs"):
                stems.add(p.stem.replace("-", "_"))
            for p in bin_dir.glob("*/main.rs"):
                stems.add(p.parent.name.replace("-", "_"))
        tests_dir = crate_dir / "tests"
        if tests_dir.is_dir():
            for p in tests_dir.glob("*.rs"):
                stems.add(p.stem.replace("-", "_"))
            for p in tests_dir.glob("*/main.rs"):
                stems.add(p.parent.name.replace("-", "_"))
        if is_excluded:
            excluded.update(stems)
        else:
            allowed.update(stems)
    excluded.difference_update(allowed)
    return frozenset(allowed), frozenset(excluded)


def discover_instrumented_executables(
    build_dir: pathlib.Path,
    profile: str,
    *,
    repo_root: pathlib.Path | None = None,
    exclude_crates: frozenset[str] = frozenset(),
) -> list[pathlib.Path]:
    """Find instrumented workspace executables under ``build_dir/<profile>``."""
    profile_dir = build_dir / profile
    if not profile_dir.is_dir():
        return []
    allowed_stems, excluded_stems = _collect_workspace_targets(
        repo_root, exclude_crates
    )
    found: dict[pathlib.Path, pathlib.Path] = {}

    v2_build = profile_dir / "build"
    if v2_build.is_dir():
        for pkg_dir in sorted(v2_build.iterdir()):
            if not pkg_dir.is_dir() or pkg_dir.name in exclude_crates:
                continue
            if not pkg_dir.name.startswith("spyres-"):
                continue
            for exe in sorted(pkg_dir.glob("*/out/*")):
                if not _is_candidate_name(exe.name):
                    continue
                if _binary_stem(exe.name) in excluded_stems:
                    continue
                if _has_llvm_covmap(exe):
                    found[exe.resolve()] = exe

    v1_deps = profile_dir / "deps"
    if v1_deps.is_dir():
        for exe in sorted(v1_deps.iterdir()):
            if not _is_candidate_name(exe.name):
                continue
            stem = _binary_stem(exe.name)
            if stem in excluded_stems:
                continue
            if allowed_stems:
                if stem not in allowed_stems:
                    continue
            elif not stem.startswith("spyres_"):
                continue
            if _has_llvm_covmap(exe):
                found[exe.resolve()] = exe

    return [found[key] for key in sorted(found, key=str)]


def resolve_llvm_tools() -> tuple[pathlib.Path, pathlib.Path]:
    """Resolve ``(llvm_profdata, llvm_cov)`` from env vars or sysroot."""
    env_profdata = os.environ.get("LLVM_PROFDATA")
    env_cov = os.environ.get("LLVM_COV")
    if env_profdata and env_cov:
        p_prof = pathlib.Path(env_profdata)
        p_cov = pathlib.Path(env_cov)
        if not os.access(p_prof, os.X_OK) or not os.access(p_cov, os.X_OK):
            raise RuntimeError(
                f"Configured LLVM tools are not executable: {p_prof}, {p_cov}"
            )
        return p_prof, p_cov

    sysroot = subprocess.check_output(
        ["rustc", "--print", "sysroot"], text=True
    ).strip()
    vv = subprocess.check_output(["rustc", "-vV"], text=True)
    host = ""
    for line in vv.splitlines():
        if line.startswith("host:"):
            host = line.split(":", 1)[1].strip()
            break
    if not host:
        raise RuntimeError(f"Could not determine host target from rustc:\n{vv}")
    bin_dir = pathlib.Path(sysroot) / "lib" / "rustlib" / host / "bin"
    p_prof = bin_dir / "llvm-profdata"
    p_cov = bin_dir / "llvm-cov"
    if not os.access(p_prof, os.X_OK) or not os.access(p_cov, os.X_OK):
        raise RuntimeError(
            f"Missing llvm-profdata/llvm-cov at {bin_dir}; "
            "install llvm-tools-preview"
        )
    return p_prof, p_cov


def collect_profraw_files(roots: Sequence[pathlib.Path]) -> list[pathlib.Path]:
    """Collect sorted, deduplicated ``*.profraw`` paths under ``roots``."""
    found: dict[pathlib.Path, pathlib.Path] = {}
    for root in roots:
        if not root.is_dir():
            continue
        for profraw in root.rglob("*.profraw"):
            if profraw.is_file():
                found[profraw.resolve()] = profraw
    return [found[key] for key in sorted(found, key=str)]


def cmd_clean_stale(
    build_dir: pathlib.Path,
    profile: str,
    *,
    repo_root: pathlib.Path | None = None,
    exclude_crates: frozenset[str] = frozenset({"spyres-py"}),
) -> int:
    """Remove cached instrumented workspace test executables."""
    targets = discover_instrumented_executables(
        build_dir,
        profile,
        repo_root=repo_root,
        exclude_crates=exclude_crates,
    )
    removed = 0
    for path in targets:
        try:
            path.unlink()
            removed += 1
        except FileNotFoundError:
            pass
    print(f"clean-stale: removed {removed} instrumented workspace binaries")
    return 0


def cmd_export(
    *,
    repo_root: pathlib.Path,
    target_dir: pathlib.Path,
    build_dir: pathlib.Path,
    profile: str,
    out_lcov: pathlib.Path,
    exclude_crates: frozenset[str] = frozenset({"spyres-py"}),
    ignore_filename_regex: str = DEFAULT_IGNORE_FILENAME_REGEX,
) -> int:
    """Merge ``.profraw`` files once and union per-executable LCOV exports."""
    profraws = collect_profraw_files([target_dir, build_dir])
    if not profraws:
        raise RuntimeError(
            f"No .profraw files produced under {target_dir} or {build_dir}"
        )
    executables = discover_instrumented_executables(
        build_dir,
        profile,
        repo_root=repo_root,
        exclude_crates=exclude_crates,
    )
    if not executables:
        raise RuntimeError(
            f"No instrumented workspace executables found under "
            f"{build_dir / profile}"
        )
    llvm_profdata, llvm_cov = resolve_llvm_tools()
    merge_lcov = _load_merge_lcov()

    merged_lines: dict[str, dict[int, int]] = {}
    cfg_cache: dict[pathlib.Path, frozenset[int]] = {}
    ext_cache: dict[
        pathlib.Path, tuple[frozenset[pathlib.Path], frozenset[pathlib.Path]]
    ] = {}

    with tempfile.TemporaryDirectory(prefix="spyres-shard-lcov-") as td:
        tmp_dir = pathlib.Path(td)
        profraw_list = tmp_dir / "profraw.list"
        profraw_list.write_text(
            "\n".join(str(p) for p in profraws) + "\n",
            encoding="utf-8",
        )
        profdata = tmp_dir / "shard.profdata"
        subprocess.run(
            [
                str(llvm_profdata),
                "merge",
                "-sparse",
                "-f",
                str(profraw_list),
                "-o",
                str(profdata),
            ],
            check=True,
        )
        for idx, exe in enumerate(executables):
            bin_lcov = tmp_dir / f"bin_{idx:04d}_{exe.name}.lcov"
            cmd = [
                str(llvm_cov),
                "export",
                "--format=lcov",
                f"--instr-profile={profdata}",
                f"--ignore-filename-regex={ignore_filename_regex}",
                str(exe),
            ]
            with bin_lcov.open("w", encoding="utf-8") as fh:
                subprocess.run(cmd, check=True, stdout=fh)
            merge_lcov.read_lcov(
                bin_lcov,
                merged_lines,
                exclude_tests=True,
                repo_root=repo_root,
                exclude_crates=exclude_crates,
                _cfg_test_cache=cfg_cache,
                _external_test_cache=ext_cache,
            )

    crates_prefix = f"{repo_root.resolve().as_posix()}/crates/"
    merged_lines = {
        k: v
        for k, v in merged_lines.items()
        if v and k.startswith(crates_prefix)
    }
    if not merged_lines:
        raise RuntimeError(
            "Per-executable llvm-cov export produced zero DA records"
        )
    out_lcov.parent.mkdir(parents=True, exist_ok=True)
    merge_lcov.write_lcov(merged_lines, out_lcov)
    total = sum(len(v) for v in merged_lines.values())
    covered = sum(1 for v in merged_lines.values() for h in v.values() if h > 0)
    print(
        f"exported {len(executables)} binaries -> {covered}/{total} lines "
        f"covered -> {out_lcov}"
    )
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_clean = sub.add_parser(
        "clean-stale",
        help="Remove cached instrumented workspace test binaries.",
    )
    p_clean.add_argument("--build-dir", type=pathlib.Path, required=True)
    p_clean.add_argument("--profile", default="ci")
    p_clean.add_argument("--repo-root", type=pathlib.Path, default=None)
    p_clean.add_argument(
        "--exclude-crate",
        action="append",
        default=[],
        help="Workspace crate name to ignore (default: spyres-py).",
    )

    p_exp = sub.add_parser(
        "export",
        help="Export per-executable LCOV reports and union them into one file.",
    )
    p_exp.add_argument("--repo-root", type=pathlib.Path, required=True)
    p_exp.add_argument("--target-dir", type=pathlib.Path, required=True)
    p_exp.add_argument("--build-dir", type=pathlib.Path, required=True)
    p_exp.add_argument("--profile", default="ci")
    p_exp.add_argument("--out-lcov", type=pathlib.Path, required=True)
    p_exp.add_argument(
        "--exclude-crate",
        action="append",
        default=[],
        help="Workspace crate name to exclude (default: spyres-py).",
    )
    p_exp.add_argument(
        "--ignore-filename-regex",
        default=DEFAULT_IGNORE_FILENAME_REGEX,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for stale-binary cleanup and per-binary LCOV export."""
    ns = _build_parser().parse_args(argv)
    exclude_crates = (
        frozenset(ns.exclude_crate)
        if ns.exclude_crate
        else frozenset({"spyres-py"})
    )
    if ns.subcommand == "clean-stale":
        return cmd_clean_stale(
            ns.build_dir,
            ns.profile,
            repo_root=ns.repo_root,
            exclude_crates=exclude_crates,
        )
    return cmd_export(
        repo_root=ns.repo_root,
        target_dir=ns.target_dir,
        build_dir=ns.build_dir,
        profile=ns.profile,
        out_lcov=ns.out_lcov,
        exclude_crates=exclude_crates,
        ignore_filename_regex=ns.ignore_filename_regex,
    )


if __name__ == "__main__":
    raise SystemExit(main())
