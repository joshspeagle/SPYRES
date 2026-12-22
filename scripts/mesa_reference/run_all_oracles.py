#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Catalog validator and batch regeneration runner for MESA Fortran oracles.

Reads ``benchmarks/fortran_mesa/oracle_suites.toml`` (linked to declarative
``benchmarks/fortran_mesa/recipes/*.toml``) and lists, checks, dry-runs, or
regenerates oracle, tap, and benchmark suites across MESA releases.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Sequence
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_DIR: pathlib.Path = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import _release_config  # noqa: E402

DEFAULT_MANIFEST_REL = "benchmarks/fortran_mesa/oracle_suites.toml"
RECIPES_DIR_REL = "benchmarks/fortran_mesa/recipes"
FORTRAN_MESA_REL = "benchmarks/fortran_mesa"
ALLOWED_META_SUBDIRS: frozenset[str] = frozenset({"recipes"})


@dataclasses.dataclass(frozen=True, slots=True)
class OracleSuiteSpec:
    """Single suite entry parsed from ``oracle_suites.toml``."""

    id: str
    kind: str
    description: str
    workdir: str
    modules: tuple[str, ...]
    commands: tuple[str, ...]
    requires_mesa: bool
    requires_sdk: bool
    runnable_in_batch: bool
    requires_on_demand: bool = False
    covered_subdirs: tuple[str, ...] = ()
    recipe: str = ""
    notes: str = ""
    env: tuple[tuple[str, str], ...] = ()
    non_runnable_reason: str = ""
    no_recipe_reason: str = ""


@dataclasses.dataclass(frozen=True, slots=True)
class ExemptSubdirSpec:
    """Explicit exemption entry under ``[[metadata.exempt_subdirs]]``."""

    subdir: str
    reason: str


@dataclasses.dataclass(frozen=True, slots=True)
class OracleManifest:
    """Parsed ``oracle_suites.toml`` manifest."""

    schema_version: int
    meta_subdirs: tuple[str, ...]
    suites: tuple[OracleSuiteSpec, ...]
    exempt_subdirs: tuple[ExemptSubdirSpec, ...] = ()


def _validate_direct_subdir_name(value: Any, *, field_label: str) -> str:
    """Validate that ``value`` is a non-empty direct subdirectory name."""
    if not isinstance(value, str):
        raise ValueError(
            f"{field_label} must be a string, got {type(value).__name__}"
        )
    if not value.strip() or value != value.strip():
        raise ValueError(f"{field_label} must be a non-empty trimmed string")
    if "/" in value or "\\" in value or value in {".", ".."}:
        raise ValueError(
            f"{field_label} ({value!r}) must be a direct subdirectory name"
        )
    return value


def _parse_meta_subdirs(
    meta: dict[str, Any], manifest_path: pathlib.Path
) -> tuple[str, ...]:
    """Parse and type-check ``metadata.meta_subdirs``."""
    raw = meta.get("meta_subdirs", [])
    if not isinstance(raw, list):
        raise ValueError(
            f"{manifest_path}: metadata.meta_subdirs must be a list of strings"
        )
    return tuple(
        _validate_direct_subdir_name(
            item, field_label=f"{manifest_path}: metadata.meta_subdirs[{idx}]"
        )
        for idx, item in enumerate(raw)
    )


def _parse_exempt_subdirs(
    meta: dict[str, Any], manifest_path: pathlib.Path
) -> tuple[ExemptSubdirSpec, ...]:
    """Parse and type-check ``metadata.exempt_subdirs`` entries."""
    raw = meta.get("exempt_subdirs", [])
    if not isinstance(raw, list):
        raise ValueError(
            f"{manifest_path}: metadata.exempt_subdirs must be a list of tables"
        )
    allowed_keys = frozenset({"subdir", "reason"})
    entries: list[ExemptSubdirSpec] = []
    for idx, item in enumerate(raw):
        prefix = f"{manifest_path}: metadata.exempt_subdirs[{idx}]"
        if not isinstance(item, dict):
            raise ValueError(f"{prefix} must be a table")
        extra_keys = sorted(set(item) - allowed_keys)
        if extra_keys:
            raise ValueError(
                f"{prefix} has unexpected key(s): {', '.join(extra_keys)}"
            )
        if "subdir" not in item:
            raise ValueError(f"{prefix} missing required 'subdir'")
        subdir = _validate_direct_subdir_name(
            item["subdir"], field_label=f"{prefix}.subdir"
        )
        if "reason" not in item:
            raise ValueError(f"{prefix} ({subdir!r}) missing required 'reason'")
        reason = item["reason"]
        if not isinstance(reason, str):
            raise ValueError(
                f"{prefix}.reason must be a string, got {type(reason).__name__}"
            )
        if not reason.strip():
            raise ValueError(
                f"{prefix}.reason for {subdir!r} must be non-empty"
            )
        entries.append(ExemptSubdirSpec(subdir=subdir, reason=reason))
    return tuple(entries)


def _parse_covered_subdirs(item: dict[str, Any]) -> tuple[str, ...]:
    """Parse and type-check ``covered_subdirs`` for one suite table."""
    raw = item.get("covered_subdirs", [])
    suite_id = item.get("id", "<unknown>")
    if not isinstance(raw, list):
        raise ValueError(
            f"{suite_id}: covered_subdirs must be a list of strings"
        )
    return tuple(
        _validate_direct_subdir_name(
            sd, field_label=f"{suite_id}.covered_subdirs[{idx}]"
        )
        for idx, sd in enumerate(raw)
    )


def _parse_optional_reason(item: dict[str, Any], field_name: str) -> str:
    """Parse and validate an optional non-empty reason string field."""
    if field_name not in item:
        return ""
    suite_id = item.get("id", "<unknown>")
    val = item[field_name]
    if not isinstance(val, str):
        raise ValueError(
            f"{suite_id}: {field_name} must be a string, "
            f"got {type(val).__name__}"
        )
    if not val.strip():
        raise ValueError(
            f"{suite_id}: {field_name} must be non-empty when present"
        )
    return val


def load_oracle_manifest(manifest_path: pathlib.Path) -> OracleManifest:
    """Load and parse ``oracle_suites.toml`` into an ``OracleManifest``.

    Args:
        manifest_path: Path to ``oracle_suites.toml``.

    Returns:
        Parsed ``OracleManifest`` instance.

    Raises:
        ValueError: If required schema fields are missing or malformed.
    """
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    raw_sv = raw.get("schema_version", 0)
    if type(raw_sv) is not int or raw_sv != 1:
        raise ValueError(
            f"{manifest_path}: expected schema_version=1, got {raw_sv!r}"
        )
    schema_version = raw_sv
    meta = raw.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError(f"{manifest_path}: [metadata] must be a table")
    meta_subdirs = _parse_meta_subdirs(meta, manifest_path)
    exempt_subdirs = _parse_exempt_subdirs(meta, manifest_path)

    suites_raw = raw.get("suites", [])
    if not isinstance(suites_raw, list) or not suites_raw:
        raise ValueError(f"{manifest_path}: expected non-empty [[suites]]")

    suites: list[OracleSuiteSpec] = []
    for item in suites_raw:
        if not isinstance(item, dict):
            raise ValueError(f"{manifest_path}: [[suites]] entry must be table")
        env_raw = item.get("env", {})
        if not isinstance(env_raw, dict):
            raise ValueError(f"{item.get('id')}: env must be a table")
        suites.append(
            OracleSuiteSpec(
                id=str(item["id"]),
                kind=str(item["kind"]),
                description=str(item.get("description", "")),
                workdir=str(item["workdir"]),
                modules=tuple(str(m) for m in item.get("modules", ())),
                commands=tuple(str(c) for c in item.get("commands", ())),
                requires_mesa=bool(item.get("requires_mesa", True)),
                requires_sdk=bool(item.get("requires_sdk", True)),
                runnable_in_batch=bool(item.get("runnable_in_batch", True)),
                requires_on_demand=bool(item.get("requires_on_demand", False)),
                covered_subdirs=_parse_covered_subdirs(item),
                recipe=str(item.get("recipe", "")),
                notes=str(item.get("notes", "")),
                env=tuple(sorted((str(k), str(v)) for k, v in env_raw.items())),
                non_runnable_reason=_parse_optional_reason(
                    item, "non_runnable_reason"
                ),
                no_recipe_reason=_parse_optional_reason(
                    item, "no_recipe_reason"
                ),
            )
        )
    return OracleManifest(
        schema_version=schema_version,
        meta_subdirs=meta_subdirs,
        suites=tuple(suites),
        exempt_subdirs=exempt_subdirs,
    )


def _git_ignored_subdirs(
    repo_root: pathlib.Path, subdirs: set[str]
) -> set[str]:
    """Return subdirectory names under ``FORTRAN_MESA_REL`` ignored by git."""
    if not subdirs or not (repo_root / ".git").exists():
        return set()
    rel_paths = [f"{FORTRAN_MESA_REL}/{sd}" for sd in sorted(subdirs)]
    proc = subprocess.run(
        ["git", "check-ignore", "-z", "--stdin"],
        cwd=repo_root,
        input="\0".join(rel_paths) + "\0",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return set()
    prefix = f"{FORTRAN_MESA_REL}/"
    ignored: set[str] = set()
    for entry in proc.stdout.split("\0"):
        if entry.startswith(prefix):
            ignored.add(entry[len(prefix) :])
    return ignored


def _validate_subdir_catalog(
    *,
    manifest: OracleManifest,
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path,
    bm_dir: pathlib.Path,
    covered_subdirs: set[str],
) -> list[str]:
    """Validate directory completeness, metadata subdirs, and exemptions."""
    errors: list[str] = []
    bm_exists = bm_dir.is_dir()
    if not bm_exists:
        errors.append(f"missing {FORTRAN_MESA_REL} directory")

    seen_meta: set[str] = set()
    for ms in manifest.meta_subdirs:
        if ms in seen_meta:
            errors.append(f"duplicate meta_subdir: {ms!r}")
        seen_meta.add(ms)
        if ms not in ALLOWED_META_SUBDIRS:
            allowed = sorted(ALLOWED_META_SUBDIRS)
            errors.append(
                f"disallowed meta_subdir {ms!r}; only {allowed} may be "
                "listed in metadata.meta_subdirs (use "
                "[[metadata.exempt_subdirs]] with a reason for other "
                "non-suite directories)"
            )
        if ms in covered_subdirs:
            errors.append(f"meta_subdir {ms!r} overlaps with covered_subdirs")
        if bm_exists and not (bm_dir / ms).is_dir():
            errors.append(
                f"meta_subdir {ms!r} missing under {FORTRAN_MESA_REL}"
            )

    seen_exempt: set[str] = set()
    for ex in manifest.exempt_subdirs:
        if ex.subdir in seen_exempt:
            errors.append(f"duplicate exempt_subdir: {ex.subdir!r}")
        seen_exempt.add(ex.subdir)
        if ex.subdir in seen_meta:
            errors.append(
                f"exempt_subdir {ex.subdir!r} overlaps with meta_subdirs"
            )
        if ex.subdir in covered_subdirs:
            errors.append(
                f"exempt_subdir {ex.subdir!r} overlaps with covered_subdirs"
            )
        if bm_exists and not (bm_dir / ex.subdir).is_dir():
            errors.append(
                f"exempt_subdir {ex.subdir!r} missing under {FORTRAN_MESA_REL}"
            )

    if bm_exists:
        disk_subdirs = {p.name for p in bm_dir.iterdir() if p.is_dir()}
        disk_subdirs -= _git_ignored_subdirs(repo_root, disk_subdirs)
        allowed_meta = seen_meta & ALLOWED_META_SUBDIRS
        accounted = covered_subdirs | allowed_meta | seen_exempt
        for sd in sorted(disk_subdirs - accounted):
            errors.append(
                f"{FORTRAN_MESA_REL}/{sd}: uncatalogued subdirectory not "
                f"listed in covered_subdirs, meta_subdirs, or "
                f"metadata.exempt_subdirs of {manifest_path.name}"
            )
    return errors


def validate_oracle_manifest(
    manifest_path: pathlib.Path,
    repo_root: pathlib.Path,
) -> list[str]:
    """Validate ``oracle_suites.toml`` completeness and recipe linkage.

    Args:
        manifest_path: Path to ``oracle_suites.toml``.
        repo_root: Repository root directory.

    Returns:
        List of human-readable validation error strings (empty when valid).
    """
    errors: list[str] = []
    try:
        manifest = load_oracle_manifest(manifest_path)
    except Exception as exc:
        return [str(exc)]

    seen_ids: set[str] = set()
    linked_recipes: set[str] = set()
    covered_subdirs: set[str] = set()
    bm_dir = repo_root / FORTRAN_MESA_REL

    for suite in manifest.suites:
        if suite.id in seen_ids:
            errors.append(f"duplicate suite id: {suite.id!r}")
        seen_ids.add(suite.id)

        wd = repo_root / suite.workdir
        if not wd.is_dir():
            errors.append(f"{suite.id}: missing workdir {suite.workdir!r}")

        if suite.non_runnable_reason:
            if suite.runnable_in_batch:
                errors.append(
                    f"{suite.id}: non_runnable_reason conflicts with "
                    "runnable_in_batch=true"
                )
            if suite.commands:
                errors.append(
                    f"{suite.id}: non_runnable_reason requires empty commands"
                )
        else:
            if not suite.commands:
                errors.append(
                    f"{suite.id}: empty commands without non_runnable_reason"
                )
            if suite.no_recipe_reason:
                if suite.recipe:
                    errors.append(
                        f"{suite.id}: no_recipe_reason conflicts with linked "
                        f"recipe {suite.recipe!r}"
                    )
            elif not suite.recipe:
                errors.append(
                    f"{suite.id}: missing recipe without non_runnable_reason "
                    "or no_recipe_reason"
                )

        for sd in suite.covered_subdirs:
            if not (bm_dir / sd).is_dir():
                errors.append(
                    f"{suite.id}: covered_subdir {sd!r} missing under "
                    f"{FORTRAN_MESA_REL}"
                )
            covered_subdirs.add(sd)

        if suite.recipe:
            r_path = repo_root / suite.recipe
            if not r_path.is_file():
                errors.append(f"{suite.id}: missing recipe {suite.recipe!r}")
            else:
                linked_recipes.add(suite.recipe)
                try:
                    r_data = tomllib.loads(
                        r_path.read_text(encoding="utf-8")
                    ).get("recipe", {})
                    if str(r_data.get("id", "")) != suite.id:
                        errors.append(
                            f"{suite.id}: recipe id mismatch "
                            f"({r_data.get('id')!r})"
                        )
                    if str(r_data.get("workdir", "")) != suite.workdir:
                        errors.append(
                            f"{suite.id}: workdir {suite.workdir!r} != recipe "
                            f"workdir {r_data.get('workdir')!r}"
                        )
                    if tuple(r_data.get("commands", ())) != suite.commands:
                        errors.append(
                            f"{suite.id}: commands differ from linked recipe "
                            f"{suite.recipe!r}"
                        )
                except Exception as exc:
                    errors.append(
                        f"{suite.id}: failed parsing recipe {suite.recipe!r}: "
                        f"{exc}"
                    )

    recipes_dir = repo_root / RECIPES_DIR_REL
    if recipes_dir.is_dir():
        for rec_file in sorted(recipes_dir.glob("*.toml")):
            rel_rec = rec_file.relative_to(repo_root).as_posix()
            if rel_rec not in linked_recipes:
                errors.append(
                    f"recipe {rel_rec!r} is not linked by any suite in "
                    f"{manifest_path.name}"
                )

    errors.extend(
        _validate_subdir_catalog(
            manifest=manifest,
            manifest_path=manifest_path,
            repo_root=repo_root,
            bm_dir=bm_dir,
            covered_subdirs=covered_subdirs,
        )
    )

    return errors


def filter_suites(
    manifest: OracleManifest,
    *,
    suite_ids: Sequence[str] = (),
    modules: Sequence[str] = (),
    kinds: Sequence[str] = (),
) -> tuple[list[OracleSuiteSpec], list[str]]:
    """Filter manifest suites by ID, MESA module, and suite kind.

    Args:
        manifest: Parsed ``OracleManifest``.
        suite_ids: Explicit suite IDs requested (comma-splitting supported).
        modules: Module filter names (match if suite touches any module).
        kinds: Kind filter names.

    Returns:
        Tuple of ``(selected_suites, unknown_suite_ids)``.
    """
    want_ids: list[str] = []
    for raw in suite_ids:
        for tok in raw.split(","):
            clean = tok.strip()
            if clean:
                want_ids.append(clean)

    by_id = {s.id: s for s in manifest.suites}
    unknown = [sid for sid in want_ids if sid not in by_id]
    if unknown:
        return [], unknown

    want_id_set = set(want_ids)
    want_mods = {m.strip() for m in modules if m.strip()}
    want_kinds = {k.strip() for k in kinds if k.strip()}

    selected: list[OracleSuiteSpec] = []
    for s in manifest.suites:
        if want_id_set and s.id not in want_id_set:
            continue
        if want_mods and not (set(s.modules) & want_mods):
            continue
        if want_kinds and s.kind not in want_kinds:
            continue
        selected.append(s)
    return selected, []


def _is_within(path: pathlib.Path, parent: pathlib.Path) -> bool:
    """Return True if resolved ``path`` is equal to or inside ``parent``."""
    return path.resolve().is_relative_to(parent.resolve())


def _sanitize_report_path(
    path: pathlib.Path | None,
    *,
    repo_root: pathlib.Path,
    label: str,
) -> str:
    """Return repo-relative POSIX path or redacted ``<label>`` placeholder."""
    if path is None:
        return ""
    resolved = path.resolve()
    try:
        return resolved.relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        return f"<{label}>"


def _redact_paths_in_text(
    text: str,
    *,
    replacements: Sequence[tuple[str, str]],
) -> str:
    """Replace absolute local filesystem prefixes with placeholder tokens."""
    out = text
    for raw, token in sorted(
        replacements, key=lambda pair: len(pair[0]), reverse=True
    ):
        if raw:
            out = out.replace(raw, token)
    return out


def _git_status_porcelain(repo_root: pathlib.Path) -> tuple[bool, list[str]]:
    """Return ``(is_git_repo, dirty_status_lines)`` for ``repo_root``."""
    if not (repo_root / ".git").exists():
        return False, []
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return False, []
    dirty = [line for line in proc.stdout.splitlines() if line]
    return True, dirty


def validate_overwrite_policy(
    *,
    repo_root: pathlib.Path,
    scratch_dir: pathlib.Path,
    out_dir: pathlib.Path | None,
    allow_overwrite: bool,
) -> tuple[bool, set[str]]:
    """Enforce scratch isolation unless ``--allow-overwrite`` + clean git.

    Returns:
        ``(is_git_repo, dirty_lines_baseline)`` for runtime clean-tree checks.

    Raises:
        ValueError: If scratch/output paths write into ``repo_root`` without
            ``allow_overwrite``, or ``allow_overwrite`` is requested on a dirty
            or non-git working tree.
    """
    is_git_repo, dirty_lines = _git_status_porcelain(repo_root)
    if allow_overwrite:
        if not is_git_repo:
            raise ValueError(
                "--allow-overwrite requires a git repository with a clean "
                "working tree; no .git directory found under --repo-root."
            )
        if dirty_lines:
            sample = ", ".join(dirty_lines[:5])
            raise ValueError(
                "--allow-overwrite refused on dirty git working tree; "
                f"commit or stash changes first ({sample})."
            )
        return is_git_repo, set()

    if out_dir is None:
        raise ValueError(
            "Scratch-isolated runs require a non-repo --out-dir unless "
            "--allow-overwrite is explicitly set on a clean git tree."
        )
    if _is_within(scratch_dir, repo_root):
        raise ValueError(
            "Refusing --scratch-dir inside repository root without "
            "--allow-overwrite."
        )
    if _is_within(out_dir, repo_root):
        raise ValueError(
            "Refusing --out-dir inside repository root without "
            "--allow-overwrite."
        )
    return is_git_repo, set(dirty_lines)


def _build_suite_env(
    *,
    base_env: dict[str, str],
    suite: OracleSuiteSpec,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    suite_scratch: pathlib.Path,
    suite_out_dir: pathlib.Path | None,
    mesa_release: str,
    sdk_version: str,
    allow_overwrite: bool,
) -> dict[str, str]:
    """Construct an isolated environment dictionary for one oracle suite."""
    env = dict(base_env)
    suite_build = suite_scratch / "build"
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["SCRATCH_DIR"] = str(suite_scratch)
    env["BUILD_DIR"] = str(suite_build)
    env["BUILD"] = str(suite_build)
    env["MESA_RELEASE"] = mesa_release
    env["RELEASE_SLUG"] = mesa_release.replace(".", "_")
    env["MESA_SDK_VERSION"] = sdk_version
    env["ALLOW_OVERWRITE"] = "1" if allow_overwrite else "0"
    if suite_out_dir is not None:
        env["OUT_DIR"] = str(suite_out_dir)
    else:
        env.pop("OUT_DIR", None)
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    sdk_bin = mesasdk_root / "bin"
    if sdk_bin.is_dir():
        cur_path = env.get("PATH", "")
        env["PATH"] = f"{sdk_bin}:{cur_path}" if cur_path else str(sdk_bin)
    for k, v in suite.env:
        env[k] = v
    return env


def _has_mesa_tree(mesa_dir: pathlib.Path) -> bool:
    """Return True if ``mesa_dir`` looks like an unpacked MESA tree."""
    return (mesa_dir / "data").is_dir() or (
        mesa_dir / "data" / "version_number"
    ).is_file()


def _validate_pinned_sdk(
    mesasdk_root: pathlib.Path,
    expected_sdk_version: str,
) -> tuple[bool, str]:
    """Verify ``mesasdk_root`` provides the exact pinned MESA SDK version."""
    gfortran = mesasdk_root / "bin" / "gfortran"
    init_sh = mesasdk_root / "bin" / "mesasdk_init.sh"
    ver_bin = mesasdk_root / "bin" / "mesasdk_version"
    if not gfortran.is_file():
        return False, "MESASDK_ROOT missing bin/gfortran: <mesasdk_root>"
    if not init_sh.is_file():
        return (
            False,
            "MESASDK_ROOT missing bin/mesasdk_init.sh: <mesasdk_root>",
        )
    if not ver_bin.is_file():
        return (
            False,
            "MESASDK_ROOT missing bin/mesasdk_version: <mesasdk_root>",
        )
    ver_env = dict(os.environ)
    ver_env["MESASDK_ROOT"] = str(mesasdk_root)
    proc = subprocess.run(
        ["bash", "-c", '"$MESASDK_ROOT/bin/mesasdk_version"'],
        env=ver_env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return (
            False,
            f"MESASDK_ROOT bin/mesasdk_version exited {proc.returncode}",
        )
    actual = proc.stdout.strip()
    if actual != expected_sdk_version:
        return (
            False,
            f"MESASDK_ROOT version mismatch: found {actual!r}, expected "
            f"{expected_sdk_version!r}",
        )
    return True, ""


def _build_bash_command(cmd: str, *, requires_sdk: bool) -> str:
    """Construct non-login ``bash -c`` command script for one suite step."""
    if requires_sdk:
        return (
            "set -eo pipefail\n"
            "set +u\n"
            'source "$MESASDK_ROOT/bin/mesasdk_init.sh"\n'
            "set -u\n"
            f"{cmd}"
        )
    return f"set -euo pipefail\n{cmd}"


def run_suites(
    *,
    suites: Sequence[OracleSuiteSpec],
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    scratch_dir: pathlib.Path,
    out_dir: pathlib.Path | None,
    mesa_release: str,
    sdk_version: str,
    bundle_tag: str,
    allow_overwrite: bool = False,
    explicit_suite_filter: bool = False,
    include_non_batch: bool = False,
    dry_run: bool = False,
    fail_fast: bool = False,
) -> dict[str, Any]:
    """Run or dry-run selected oracle suites and summarize results.

    Args:
        suites: Filtered list of ``OracleSuiteSpec`` entries.
        repo_root: Repository root directory.
        mesa_dir: Target MESA installation directory.
        mesasdk_root: Target MESA SDK installation directory.
        scratch_dir: Scratch directory for suite builds and temporary outputs.
        out_dir: Output root exported as per-suite ``OUT_DIR``, or ``None``
            when ``allow_overwrite=True`` writes to committed paths.
        mesa_release: Canonical or overridden MESA release string.
        sdk_version: Canonical or overridden MESA SDK version string.
        bundle_tag: Canonical or overridden SPYRES data release tag.
        allow_overwrite: Permit writing into committed repo paths (only
            allowed on a clean git working tree).
        explicit_suite_filter: True when ``--suite`` was passed explicitly.
        include_non_batch: True to include non-batch suites automatically.
        dry_run: True to log commands without executing subprocesses.
        fail_fast: True to abort immediately after first failing suite.

    Returns:
        Structured execution report dict with redacted local paths.
    """
    is_git_repo, dirty_baseline = validate_overwrite_policy(
        repo_root=repo_root,
        scratch_dir=scratch_dir,
        out_dir=out_dir,
        allow_overwrite=allow_overwrite,
    )
    redactions: list[tuple[str, str]] = [
        (str(out_dir.resolve()), "<out_dir>")
        if out_dir is not None
        else ("", ""),
        (str(scratch_dir.resolve()), "<scratch_dir>"),
        (str(mesa_dir.resolve()), "<mesa_dir>"),
        (str(mesasdk_root.resolve()), "<mesasdk_root>"),
        (str(repo_root.resolve()), "<repo_root>"),
        (str(pathlib.Path.home().resolve()), "$HOME"),
    ]

    results: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "total": len(suites),
        "passed": 0,
        "failed": 0,
        "skipped": 0,
        "dry_run": 0,
    }
    base_env = dict(os.environ)

    for suite in suites:
        suite_scratch = scratch_dir / suite.id
        suite_out = out_dir / suite.id if out_dir is not None else None
        suite_cwd = (repo_root / suite.workdir).resolve()
        should_skip = not suite.runnable_in_batch and not (
            include_non_batch or explicit_suite_filter
        )
        if should_skip:
            counts["skipped"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "skipped_non_batch",
                    "reason": suite.notes
                    or "Requires external archive or manual overlay.",
                    "commands": list(suite.commands),
                    "wall_seconds": 0.0,
                }
            )
            print(f"[SKIP] {suite.id} ({suite.kind}): non-batch suite")
            continue

        if not suite.commands:
            counts["skipped"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "skipped_no_commands",
                    "reason": suite.non_runnable_reason
                    or suite.notes
                    or "Static audit/reference table.",
                    "commands": [],
                    "wall_seconds": 0.0,
                }
            )
            print(f"[SKIP] {suite.id} ({suite.kind}): no commands")
            continue

        if dry_run:
            counts["dry_run"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "cwd": suite.workdir,
                    "scratch_dir": _sanitize_report_path(
                        suite_scratch,
                        repo_root=repo_root,
                        label=f"scratch_dir/{suite.id}",
                    ),
                    "out_dir": (
                        _sanitize_report_path(
                            suite_out,
                            repo_root=repo_root,
                            label=f"out_dir/{suite.id}",
                        )
                        if suite_out is not None
                        else "<committed_suite_dir>"
                    ),
                    "status": "dry_run",
                    "commands": list(suite.commands),
                    "wall_seconds": 0.0,
                }
            )
            print(
                f"[DRY-RUN] {suite.id} ({suite.kind}, cwd={suite.workdir}): "
                f"{len(suite.commands)} cmd(s)"
            )
            continue

        if suite.requires_mesa and not _has_mesa_tree(mesa_dir):
            counts["failed"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "failed",
                    "reason": "MESA_DIR missing valid tree: <mesa_dir>",
                    "commands": list(suite.commands),
                    "wall_seconds": 0.0,
                }
            )
            print(
                f"[FAIL] {suite.id}: MESA_DIR missing valid tree ({mesa_dir})",
                file=sys.stderr,
            )
            if fail_fast:
                break
            continue

        if suite.requires_sdk:
            sdk_ok, sdk_reason = _validate_pinned_sdk(mesasdk_root, sdk_version)
            if not sdk_ok:
                counts["failed"] += 1
                results.append(
                    {
                        "id": suite.id,
                        "kind": suite.kind,
                        "modules": list(suite.modules),
                        "workdir": suite.workdir,
                        "status": "failed",
                        "reason": sdk_reason,
                        "commands": list(suite.commands),
                        "wall_seconds": 0.0,
                    }
                )
                print(
                    f"[FAIL] {suite.id}: {sdk_reason} ({mesasdk_root})",
                    file=sys.stderr,
                )
                if fail_fast:
                    break
                continue

        (suite_scratch / "build").mkdir(parents=True, exist_ok=True)
        if suite_out is not None:
            suite_out.mkdir(parents=True, exist_ok=True)
        suite_env = _build_suite_env(
            base_env=base_env,
            suite=suite,
            mesa_dir=mesa_dir,
            mesasdk_root=mesasdk_root,
            suite_scratch=suite_scratch,
            suite_out_dir=suite_out,
            mesa_release=mesa_release,
            sdk_version=sdk_version,
            allow_overwrite=allow_overwrite,
        )

        t0 = time.monotonic()
        failed_cmd: str | None = None
        rc = 0
        stderr_tail = ""
        stdout_tail = ""
        for cmd in suite.commands:
            bash_script = _build_bash_command(
                cmd, requires_sdk=suite.requires_sdk
            )
            proc = subprocess.run(
                ["bash", "-c", bash_script],
                cwd=str(suite_cwd),
                env=suite_env,
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                rc = proc.returncode
                failed_cmd = cmd
                stderr_tail = proc.stderr[-1000:]
                stdout_tail = proc.stdout[-1000:]
                break
        wall_s = round(time.monotonic() - t0, 3)

        dirty_after_err = ""
        if failed_cmd is None and not allow_overwrite and is_git_repo:
            _, dirty_after = _git_status_porcelain(repo_root)
            new_dirty = sorted(set(dirty_after) - dirty_baseline)
            if new_dirty:
                dirty_after_err = (
                    "Suite modified repository files without "
                    f"--allow-overwrite: {', '.join(new_dirty[:5])}"
                )

        if failed_cmd is None and not dirty_after_err:
            counts["passed"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "passed",
                    "returncode": 0,
                    "commands": list(suite.commands),
                    "wall_seconds": wall_s,
                }
            )
            print(f"[PASS] {suite.id} ({wall_s:.2f}s)")
        elif dirty_after_err:
            counts["failed"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "failed",
                    "reason": _redact_paths_in_text(
                        dirty_after_err, replacements=redactions
                    ),
                    "commands": list(suite.commands),
                    "wall_seconds": wall_s,
                }
            )
            print(f"[FAIL] {suite.id}: {dirty_after_err}", file=sys.stderr)
            if fail_fast:
                break
        else:
            counts["failed"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "failed",
                    "returncode": rc,
                    "failed_command": _redact_paths_in_text(
                        failed_cmd or "", replacements=redactions
                    ),
                    "stdout_tail": _redact_paths_in_text(
                        stdout_tail, replacements=redactions
                    ),
                    "stderr_tail": _redact_paths_in_text(
                        stderr_tail, replacements=redactions
                    ),
                    "commands": list(suite.commands),
                    "wall_seconds": wall_s,
                }
            )
            print(
                f"[FAIL] {suite.id} (rc={rc}, {wall_s:.2f}s): {failed_cmd}",
                file=sys.stderr,
            )
            if fail_fast:
                break

    return {
        "schema_version": 1,
        "release_config": {
            "mesa_release": mesa_release,
            "sdk_version": sdk_version,
            "bundle_tag": bundle_tag,
        },
        "mesa_dir": _sanitize_report_path(
            mesa_dir, repo_root=repo_root, label="mesa_dir"
        ),
        "mesasdk_root": _sanitize_report_path(
            mesasdk_root, repo_root=repo_root, label="mesasdk_root"
        ),
        "scratch_dir": _sanitize_report_path(
            scratch_dir, repo_root=repo_root, label="scratch_dir"
        ),
        "out_dir": (
            _sanitize_report_path(out_dir, repo_root=repo_root, label="out_dir")
            if out_dir is not None
            else "<committed_suite_dirs>"
        ),
        "allow_overwrite": allow_overwrite,
        "dry_run": dry_run,
        "counts": counts,
        "results": results,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``run_all_oracles.py``.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    _release_config.add_release_args(parser)
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=None,
        help=(
            "Path to oracle_suites.toml manifest "
            f"(default: <repo-root>/{DEFAULT_MANIFEST_REL})."
        ),
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Target compiled MESA directory (default: $MESA_DIR or config).",
    )
    parser.add_argument(
        "--mesasdk-root",
        type=pathlib.Path,
        default=None,
        help="MESA SDK directory (default: $MESASDK_ROOT or config).",
    )
    parser.add_argument(
        "--scratch-dir",
        type=pathlib.Path,
        default=None,
        help="Scratch build/run directory (default: auto temp dir).",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=None,
        help=(
            "Per-suite scratch output root (default: <scratch-dir>/out; "
            "omitted with --allow-overwrite to update committed outputs)."
        ),
    )
    parser.add_argument(
        "--allow-overwrite",
        action="store_true",
        help=(
            "Allow writing regenerated oracles into committed repository "
            "files (refused unless the git working tree is clean)."
        ),
    )
    parser.add_argument(
        "--suite",
        action="append",
        default=[],
        help="Suite ID to run (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--module",
        action="append",
        default=[],
        help="Filter suites touching a MESA module (repeatable).",
    )
    parser.add_argument(
        "--kind",
        action="append",
        default=[],
        help="Filter suites by kind (driver, tap, suite, replay, bench, ...).",
    )
    parser.add_argument(
        "--include-non-batch",
        action="store_true",
        help="Also attempt non-batch overlay/on-demand suites with commands.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List matching suites and exit without executing.",
    )
    parser.add_argument(
        "--check",
        "--check-manifest",
        dest="check_manifest",
        action="store_true",
        help="Validate oracle_suites.toml completeness and recipe linkage.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved commands without executing subprocesses.",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop immediately when a suite fails.",
    )
    parser.add_argument(
        "--keep-scratch",
        action="store_true",
        help="Keep auto-created temporary scratch directory after running.",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Write structured execution or listing JSON report to path.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for listing, checking, or regenerating oracle suites."""
    args = parse_args(argv)
    repo_root = args.repo_root.resolve()
    manifest_path = (
        args.manifest
        if args.manifest is not None
        else repo_root / DEFAULT_MANIFEST_REL
    ).resolve()

    if args.check_manifest:
        errs = validate_oracle_manifest(manifest_path, repo_root)
        if errs:
            for err in errs:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        manifest = load_oracle_manifest(manifest_path)
        print(
            f"Validated {len(manifest.suites)} oracle suites in "
            f"{manifest_path.name}"
        )
        return 0

    try:
        cfg = _release_config.config_from_args(args)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    mesa_dir = (
        args.mesa_dir.resolve()
        if args.mesa_dir is not None
        else _release_config.default_mesa_dir(cfg).resolve()
    )
    mesasdk_root = (
        args.mesasdk_root.resolve()
        if args.mesasdk_root is not None
        else _release_config.default_mesasdk_root(cfg).resolve()
    )
    manifest = load_oracle_manifest(manifest_path)
    selected, unknown = filter_suites(
        manifest,
        suite_ids=args.suite,
        modules=args.module,
        kinds=args.kind,
    )
    if unknown:
        print(
            f"ERROR: unknown suite id(s): {', '.join(unknown)}",
            file=sys.stderr,
        )
        return 2

    if args.list:
        for s in selected:
            mods = ",".join(s.modules) or "-"
            batch_tag = "batch" if s.runnable_in_batch else "manual"
            print(
                f"{s.id:32s} {s.kind:10s} {batch_tag:6s} [{mods}] {s.workdir}"
            )
        if args.json_out is not None:
            payload = {
                "schema_version": 1,
                "count": len(selected),
                "suites": [dataclasses.asdict(s) for s in selected],
            }
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        return 0

    temp_scratch: tempfile.TemporaryDirectory[str] | None = None
    if args.scratch_dir is not None:
        scratch_dir = args.scratch_dir.resolve()
        scratch_dir.mkdir(parents=True, exist_ok=True)
    elif args.dry_run:
        scratch_dir = (
            pathlib.Path(tempfile.gettempdir()) / "spyres-oracle-dryrun"
        )
    elif args.keep_scratch:
        scratch_dir = pathlib.Path(
            tempfile.mkdtemp(prefix="spyres-oracles-")
        ).resolve()
    else:
        temp_scratch = tempfile.TemporaryDirectory(prefix="spyres-oracles-")
        scratch_dir = pathlib.Path(temp_scratch.name).resolve()

    try:
        run_out_dir: pathlib.Path | None
        if args.allow_overwrite and args.out_dir is None:
            run_out_dir = None
        elif args.out_dir is not None:
            run_out_dir = args.out_dir.resolve()
        else:
            run_out_dir = scratch_dir / "out"
        report = run_suites(
            suites=selected,
            repo_root=repo_root,
            mesa_dir=mesa_dir,
            mesasdk_root=mesasdk_root,
            scratch_dir=scratch_dir,
            out_dir=run_out_dir,
            mesa_release=cfg.mesa_release,
            sdk_version=cfg.upstream.sdk_version,
            bundle_tag=cfg.release.tag,
            allow_overwrite=bool(args.allow_overwrite),
            explicit_suite_filter=bool(args.suite),
            include_non_batch=args.include_non_batch,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    finally:
        if temp_scratch is not None:
            temp_scratch.cleanup()

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    c = report["counts"]
    print(
        f"Oracle run summary: total={c['total']}, passed={c['passed']}, "
        f"failed={c['failed']}, skipped={c['skipped']}, dry_run={c['dry_run']}"
    )
    return 1 if c["failed"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
