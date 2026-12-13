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
import shutil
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


@dataclasses.dataclass(frozen=True, slots=True)
class OracleManifest:
    """Parsed ``oracle_suites.toml`` manifest."""

    schema_version: int
    meta_subdirs: tuple[str, ...]
    suites: tuple[OracleSuiteSpec, ...]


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
    schema_version = int(raw.get("schema_version", 0))
    if schema_version != 1:
        raise ValueError(
            f"{manifest_path}: expected schema_version=1, got {schema_version}"
        )
    meta = raw.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError(f"{manifest_path}: [metadata] must be a table")
    meta_subdirs = tuple(str(x) for x in meta.get("meta_subdirs", ()))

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
                covered_subdirs=tuple(
                    str(d) for d in item.get("covered_subdirs", ())
                ),
                recipe=str(item.get("recipe", "")),
                notes=str(item.get("notes", "")),
                env=tuple(sorted((str(k), str(v)) for k, v in env_raw.items())),
            )
        )
    return OracleManifest(
        schema_version=schema_version,
        meta_subdirs=meta_subdirs,
        suites=tuple(suites),
    )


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

        if suite.runnable_in_batch and not suite.commands:
            errors.append(
                f"{suite.id}: runnable_in_batch requires non-empty commands"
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

    if bm_dir.is_dir():
        meta_set = set(manifest.meta_subdirs)
        disk_subdirs = {p.name for p in bm_dir.iterdir() if p.is_dir()}
        for sd in sorted(disk_subdirs - covered_subdirs - meta_set):
            errors.append(
                f"{FORTRAN_MESA_REL}/{sd}: subdirectory not covered by "
                f"{manifest_path.name}"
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


def _build_suite_env(
    *,
    base_env: dict[str, str],
    suite: OracleSuiteSpec,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    suite_scratch: pathlib.Path,
    out_dir: pathlib.Path,
    mesa_release: str,
    sdk_version: str,
) -> dict[str, str]:
    """Construct an isolated environment dictionary for one oracle suite."""
    env = dict(base_env)
    env["MESA_DIR"] = str(mesa_dir)
    env["MESASDK_ROOT"] = str(mesasdk_root)
    env["SCRATCH_DIR"] = str(suite_scratch)
    env["OUT_DIR"] = str(out_dir)
    env["MESA_RELEASE"] = mesa_release
    env["MESA_SDK_VERSION"] = sdk_version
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


def _has_sdk(mesasdk_root: pathlib.Path) -> bool:
    """Return True if MESA SDK directory or ``gfortran`` binary is usable."""
    if (mesasdk_root / "bin" / "gfortran").is_file():
        return True
    if mesasdk_root.is_dir() and (mesasdk_root / "bin").is_dir():
        return True
    return shutil.which("gfortran") is not None


def run_suites(
    *,
    suites: Sequence[OracleSuiteSpec],
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    mesasdk_root: pathlib.Path,
    scratch_dir: pathlib.Path,
    out_dir: pathlib.Path,
    mesa_release: str,
    sdk_version: str,
    bundle_tag: str,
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
        out_dir: Output root exported as ``OUT_DIR``.
        mesa_release: Canonical or overridden MESA release string.
        sdk_version: Canonical or overridden MESA SDK version string.
        bundle_tag: Canonical or overridden SPYRES data release tag.
        explicit_suite_filter: True when ``--suite`` was passed explicitly.
        include_non_batch: True to include non-batch suites automatically.
        dry_run: True to log commands without executing subprocesses.
        fail_fast: True to abort immediately after first failing suite.

    Returns:
        Structured execution report dict.
    """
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
                    "reason": suite.notes or "Static audit/reference table.",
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
                    "cwd": str(suite_cwd),
                    "scratch_dir": str(suite_scratch),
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
                    "reason": f"MESA_DIR missing valid tree: {mesa_dir}",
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

        if suite.requires_sdk and not _has_sdk(mesasdk_root):
            counts["failed"] += 1
            results.append(
                {
                    "id": suite.id,
                    "kind": suite.kind,
                    "modules": list(suite.modules),
                    "workdir": suite.workdir,
                    "status": "failed",
                    "reason": (
                        f"MESASDK_ROOT missing gfortran: {mesasdk_root}"
                    ),
                    "commands": list(suite.commands),
                    "wall_seconds": 0.0,
                }
            )
            print(
                f"[FAIL] {suite.id}: MESASDK_ROOT missing ({mesasdk_root})",
                file=sys.stderr,
            )
            if fail_fast:
                break
            continue

        suite_scratch.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        suite_env = _build_suite_env(
            base_env=base_env,
            suite=suite,
            mesa_dir=mesa_dir,
            mesasdk_root=mesasdk_root,
            suite_scratch=suite_scratch,
            out_dir=out_dir,
            mesa_release=mesa_release,
            sdk_version=sdk_version,
        )

        t0 = time.monotonic()
        failed_cmd: str | None = None
        rc = 0
        stderr_tail = ""
        stdout_tail = ""
        for cmd in suite.commands:
            proc = subprocess.run(
                ["bash", "-lc", f"set -euo pipefail\n{cmd}"],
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

        if failed_cmd is None:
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
                    "failed_command": failed_cmd,
                    "stdout_tail": stdout_tail,
                    "stderr_tail": stderr_tail,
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
        "mesa_dir": str(mesa_dir),
        "mesasdk_root": str(mesasdk_root),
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
        default=REPO_ROOT / DEFAULT_MANIFEST_REL,
        help="Path to oracle_suites.toml manifest.",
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
        help="Bundle capture OUT_DIR (default: <scratch-dir>/out).",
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
        "--check-manifest",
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
    manifest_path = args.manifest.resolve()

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

    cfg = _release_config.config_from_args(args)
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
        out_dir = (
            args.out_dir.resolve()
            if args.out_dir is not None
            else scratch_dir / "out"
        )
        report = run_suites(
            suites=selected,
            repo_root=repo_root,
            mesa_dir=mesa_dir,
            mesasdk_root=mesasdk_root,
            scratch_dir=scratch_dir,
            out_dir=out_dir,
            mesa_release=cfg.mesa_release,
            sdk_version=cfg.upstream.sdk_version,
            bundle_tag=cfg.release.tag,
            explicit_suite_filter=bool(args.suite),
            include_non_batch=args.include_non_batch,
            dry_run=args.dry_run,
            fail_fast=args.fail_fast,
        )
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
