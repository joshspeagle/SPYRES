#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Diff a target MESA release tree against pinned SPYRES reference metadata.

Compares an unpacked target MESA source tree (``--mesa-dir``) against:
1. ``benchmarks/dashboard/port_manifest/`` SHA-256 digests and line counts,
   detecting modified, removed, and newly added upstream files.
2. ``benchmarks/dashboard/routine_inventory.json`` using
   :mod:`spyres.testing.inventory._fortran_routines` to report added, removed,
   and modified Fortran routines in changed files without failing on SHA-256
   mismatches.
3. Upstream ``defaults/*.defaults`` files compared against either an explicit
   baseline MESA tree (``--base-mesa-dir``) or the committed MESA namelist key
   inventory.

Emits structured JSON (``--json-out``) and prioritized Markdown review reports
(``--markdown-out``) ranked by affected ``spyres_files`` and mapped routines.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
from collections.abc import Sequence
from typing import Any

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
_SRC_DIR: str = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from spyres.testing.inventory import (  # noqa: E402
    _fortran_routines,
    _port_parsers,
    port_manifest,
    routine_inventory,
)

# Canonical defaults files mapped to namelist inventory section names.
# Development-only defaults files map to ``None`` when no standalone
# namelist-keys section exists in ``mesa_26_4_1_namelist_keys.txt``.
DEFAULTS_SECTION_MAP: dict[str, str | None] = {
    "star/defaults/controls.defaults": "controls",
    "star/defaults/controls_dev.defaults": None,
    "star/defaults/star_job.defaults": "star_job",
    "star/defaults/star_job_dev.defaults": None,
    "star/defaults/pgstar.defaults": "pgstar",
    "binary/defaults/binary_controls.defaults": "binary_controls",
    "binary/defaults/binary_job.defaults": "binary_job",
    "binary/defaults/pgbinary.defaults": "pgbinary",
    "astero/defaults/astero_search.defaults": "astero_search_controls",
    "astero/defaults/astero_pgstar.defaults": "astero_pgstar_controls",
    "eos/defaults/eos.defaults": "eos",
    "kap/defaults/kap.defaults": "kap",
    "colors/defaults/colors.defaults": "colors",
}

DEFAULT_NAMELIST_KEYS_REL = (
    "crates/spyres-schema/data/mesa_26_4_1_namelist_keys.txt"
)


def _load_diff_mesa_defaults(repo_root: pathlib.Path) -> Any:
    """Import ``scripts/audit/diff_mesa_defaults.py`` without side effects."""
    mod_path = repo_root / "scripts" / "audit" / "diff_mesa_defaults.py"
    if not mod_path.is_file():
        mod_path = REPO_ROOT / "scripts" / "audit" / "diff_mesa_defaults.py"
    mod_name = "spyres_audit_diff_mesa_defaults"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _sha256_and_lines(path: pathlib.Path) -> tuple[str, int, bytes]:
    """Return ``(sha256_hex, line_count, raw_bytes)`` for ``path``."""
    raw = path.read_bytes()
    return (
        hashlib.sha256(raw).hexdigest(),
        len(raw.splitlines()),
        raw,
    )


def _routine_key(name: str, kind: str, parent: str) -> tuple[str, str, str]:
    """Return normalized case-insensitive key for matching Fortran routines."""
    return (name.lower(), kind.lower(), parent.lower())


def _group_baseline_routines(
    raw_routines: list[list[Any]],
) -> dict[tuple[str, str, str], list[tuple[str, str, str, int, int]]]:
    """Group baseline ``routine_inventory.json`` records by normalized key."""
    grouped: dict[
        tuple[str, str, str], list[tuple[str, str, str, int, int]]
    ] = {}
    for row in raw_routines:
        name = str(row[0])
        kind = str(row[1])
        parent = str(row[2])
        first = int(row[3])
        last = int(row[4])
        key = _routine_key(name, kind, parent)
        grouped.setdefault(key, []).append((name, kind, parent, first, last))
    for items in grouped.values():
        items.sort(key=lambda item: item[3])
    return grouped


def _group_parsed_routines(
    routines: tuple[_fortran_routines.Routine, ...],
) -> dict[tuple[str, str, str], list[_fortran_routines.Routine]]:
    """Group parsed target routines by normalized key ordered by line."""
    grouped: dict[tuple[str, str, str], list[_fortran_routines.Routine]] = {}
    for item in routines:
        key = _routine_key(item.name, item.kind, item.parent)
        grouped.setdefault(key, []).append(item)
    for items in grouped.values():
        items.sort(key=lambda item: item.first)
    return grouped


def _routine_record_from_baseline(
    item: tuple[str, str, str, int, int],
) -> dict[str, Any]:
    """Format a baseline routine tuple for JSON reporting."""
    name, kind, parent, first, last = item
    return {
        "name": name,
        "kind": kind,
        "parent": parent,
        "old_first": first,
        "old_last": last,
        "old_span": last - first + 1,
    }


def _routine_record_from_target(
    item: _fortran_routines.Routine,
) -> dict[str, Any]:
    """Format a target parsed ``Routine`` for JSON reporting."""
    return {
        "name": item.name,
        "kind": item.kind,
        "parent": item.parent,
        "new_first": item.first,
        "new_last": item.last,
        "new_span": item.last - item.first + 1,
    }


def _diff_file_routines(
    *,
    upstream_path: str,
    status: str,
    baseline_routines: list[list[Any]],
    target_file: pathlib.Path | None,
    base_file: pathlib.Path | None,
    routine_map: tuple[tuple[str, str], ...],
) -> dict[str, Any]:
    """Compare baseline and target Fortran routines for one changed file.

    Args:
        upstream_path: Relative upstream path.
        status: File diff status (``modified``, ``added``, or ``removed``).
        baseline_routines: Baseline ``[name, kind, parent, first, last]`` rows.
        target_file: Path to target upstream file when present.
        base_file: Optional path to baseline upstream file for body comparison.
        routine_map: Mapped ``(fortran_proc, spyres_target)`` pairs.

    Returns:
        Structured routine diff payload including warnings and mapped impacts.
    """
    added: list[dict[str, Any]] = []
    removed: list[dict[str, Any]] = []
    modified: list[dict[str, Any]] = []
    same_span: list[dict[str, Any]] = []
    parse_warnings: list[str] = []

    if not routine_inventory.is_covered(upstream_path):
        return {
            "covered": False,
            "added": added,
            "removed": removed,
            "modified": modified,
            "same_span_in_modified_file": same_span,
            "parse_warnings": parse_warnings,
            "mapped_routines_impacted": [],
        }

    base_grouped = _group_baseline_routines(baseline_routines)
    if status == "removed" or target_file is None or not target_file.is_file():
        for key in sorted(base_grouped):
            for row in base_grouped[key]:
                removed.append(_routine_record_from_baseline(row))
        impacted = [
            {"upstream_routine": proc, "spyres_target": target}
            for proc, target in routine_map
        ]
        return {
            "covered": True,
            "added": added,
            "removed": removed,
            "modified": modified,
            "same_span_in_modified_file": same_span,
            "parse_warnings": parse_warnings,
            "mapped_routines_impacted": impacted,
        }

    new_lines = target_file.read_text(
        encoding="utf-8", errors="replace"
    ).splitlines()
    suffix = pathlib.PurePosixPath(upstream_path).suffix
    parsed = _fortran_routines.parse_fortran(new_lines, suffix)
    parse_warnings = list(parsed.warnings)
    new_grouped = _group_parsed_routines(parsed.routines)

    old_lines: list[str] | None = None
    if base_file is not None and base_file.is_file():
        old_lines = base_file.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()

    all_keys = sorted(set(base_grouped) | set(new_grouped))
    for key in all_keys:
        old_list = base_grouped.get(key, [])
        new_list = new_grouped.get(key, [])
        paired = min(len(old_list), len(new_list))
        for idx in range(paired):
            old_row = old_list[idx]
            new_r = new_list[idx]
            old_span = old_row[4] - old_row[3] + 1
            new_span = new_r.last - new_r.first + 1
            base_rec = {
                "name": new_r.name,
                "kind": new_r.kind,
                "parent": new_r.parent,
                "old_first": old_row[3],
                "old_last": old_row[4],
                "new_first": new_r.first,
                "new_last": new_r.last,
                "old_span": old_span,
                "new_span": new_span,
            }
            if old_lines is not None:
                old_slice = old_lines[old_row[3] - 1 : old_row[4]]
                new_slice = new_lines[new_r.first - 1 : new_r.last]
                if old_slice != new_slice:
                    modified.append({**base_rec, "change_type": "body_changed"})
            elif old_span != new_span:
                modified.append({**base_rec, "change_type": "span_changed"})
            else:
                same_span.append(base_rec)

        for old_row in old_list[paired:]:
            removed.append(_routine_record_from_baseline(old_row))
        for new_r in new_list[paired:]:
            added.append(_routine_record_from_target(new_r))

    changed_names = {
        *(r["name"].lower() for r in added),
        *(r["name"].lower() for r in removed),
        *(r["name"].lower() for r in modified),
    }
    same_span_names = {r["name"].lower() for r in same_span}
    impacted_mapped: list[dict[str, str]] = []
    for proc, target in routine_map:
        proc_low = proc.lower()
        short_low = proc_low.split("::")[-1]
        if proc_low in changed_names or short_low in changed_names:
            impacted_mapped.append(
                {
                    "upstream_routine": proc,
                    "spyres_target": target,
                    "impact": "changed",
                }
            )
        elif proc_low in same_span_names or short_low in same_span_names:
            impacted_mapped.append(
                {
                    "upstream_routine": proc,
                    "spyres_target": target,
                    "impact": "possible_same_span",
                }
            )

    return {
        "covered": True,
        "added": added,
        "removed": removed,
        "modified": modified,
        "same_span_in_modified_file": same_span,
        "parse_warnings": parse_warnings,
        "mapped_routines_impacted": impacted_mapped,
    }


def _parse_namelist_keys_file(path: pathlib.Path) -> dict[str, frozenset[str]]:
    """Parse ``[section]`` bare-key blocks from ``mesa_*_namelist_keys.txt``."""
    sections: dict[str, set[str]] = {}
    cur_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur_section = line[1:-1].strip().lower()
            sections.setdefault(cur_section, set())
            continue
        if cur_section is not None:
            sections[cur_section].add(line.lower())
    return {sec: frozenset(keys) for sec, keys in sections.items()}


def _discover_defaults_relpaths(root: pathlib.Path) -> set[str]:
    """Discover module-level ``<module>/defaults/*.defaults`` under ``root``."""
    found: set[str] = set()
    if not root.is_dir():
        return found
    for path in root.glob("*/defaults/*.defaults"):
        if path.is_file():
            found.add(path.relative_to(root).as_posix())
    return found


def _scan_defaults_keys_and_values(
    dmd: Any, root: pathlib.Path, rel_file: str
) -> tuple[dict[str, str], frozenset[str]]:
    """Return ``(scalar_raw_values, all_keys)`` for ``root / rel_file``."""
    if not (root / rel_file).is_file():
        return {}, frozenset()
    scalars, array_only = dmd.scan_mesa_defaults_file(root, rel_file)
    values = {key: ent.raw_value for key, ent in scalars.items()}
    all_keys = frozenset(set(scalars) | set(array_only))
    return values, all_keys


def _diff_defaults(
    *,
    repo_root: pathlib.Path,
    mesa_dir: pathlib.Path,
    base_mesa_dir: pathlib.Path | None,
    namelist_keys_path: pathlib.Path | None,
) -> dict[str, Any]:
    """Compare target MESA ``*.defaults`` keys and values against baseline.

    Args:
        repo_root: Repository root used for locating helper audit scripts.
        mesa_dir: Target MESA checkout root.
        base_mesa_dir: Optional baseline MESA tree or ``mesa_test_inputs``.
        namelist_keys_path: Optional fallback bare namelist-keys file path.

    Returns:
        Structured defaults diff report dict.
    """
    dmd = _load_diff_mesa_defaults(repo_root)
    resolved_nml_path = namelist_keys_path
    if resolved_nml_path is None:
        candidate = repo_root / DEFAULT_NAMELIST_KEYS_REL
        if candidate.is_file():
            resolved_nml_path = candidate

    if base_mesa_dir is not None and base_mesa_dir.is_dir():
        baseline_mode = "base_mesa_dir"
        baseline_path_str = str(base_mesa_dir)
        rel_files = sorted(
            set(DEFAULTS_SECTION_MAP)
            | _discover_defaults_relpaths(base_mesa_dir)
            | _discover_defaults_relpaths(mesa_dir)
        )
        nml_sections: dict[str, frozenset[str]] = {}
    elif resolved_nml_path is not None and resolved_nml_path.is_file():
        baseline_mode = "namelist_keys_inventory"
        baseline_path_str = str(resolved_nml_path)
        nml_sections = _parse_namelist_keys_file(resolved_nml_path)
        rel_files = sorted(
            set(DEFAULTS_SECTION_MAP) | _discover_defaults_relpaths(mesa_dir)
        )
    else:
        baseline_mode = "none"
        baseline_path_str = ""
        nml_sections = {}
        rel_files = sorted(
            set(DEFAULTS_SECTION_MAP) | _discover_defaults_relpaths(mesa_dir)
        )

    file_diffs: list[dict[str, Any]] = []
    for rel_file in rel_files:
        new_vals, new_keys = _scan_defaults_keys_and_values(
            dmd, mesa_dir, rel_file
        )
        if baseline_mode == "base_mesa_dir" and base_mesa_dir is not None:
            old_vals, old_keys = _scan_defaults_keys_and_values(
                dmd, base_mesa_dir, rel_file
            )
            if not old_keys and not new_keys:
                continue
            added_keys = sorted(new_keys - old_keys)
            removed_keys = sorted(old_keys - new_keys)
            changed_values = [
                {
                    "key": key,
                    "old_value": old_vals[key],
                    "new_value": new_vals[key],
                }
                for key in sorted(set(old_vals) & set(new_vals))
                if old_vals[key] != new_vals[key]
            ]
            entry = {
                "rel_file": rel_file,
                "baseline_available": True,
                "target_key_count": len(new_keys),
                "added_keys": added_keys,
                "removed_keys": removed_keys,
                "changed_values": changed_values,
            }
        elif baseline_mode == "namelist_keys_inventory":
            sec = DEFAULTS_SECTION_MAP.get(rel_file)
            if sec is None or sec not in nml_sections:
                if not new_keys:
                    continue
                entry = {
                    "rel_file": rel_file,
                    "baseline_available": False,
                    "target_key_count": len(new_keys),
                    "added_keys": [],
                    "removed_keys": [],
                    "changed_values": [],
                }
            else:
                old_keys = nml_sections[sec]
                added_keys = sorted(new_keys - old_keys) if new_keys else []
                entry = {
                    "rel_file": rel_file,
                    "baseline_available": True,
                    "target_key_count": len(new_keys),
                    "added_keys": added_keys,
                    "removed_keys": [],
                    "changed_values": [],
                }
        else:
            if not new_keys:
                continue
            entry = {
                "rel_file": rel_file,
                "baseline_available": False,
                "target_key_count": len(new_keys),
                "added_keys": [],
                "removed_keys": [],
                "changed_values": [],
            }

        if (
            entry["added_keys"]
            or entry["removed_keys"]
            or entry["changed_values"]
        ):
            file_diffs.append(entry)

    return {
        "baseline_mode": baseline_mode,
        "baseline_path": baseline_path_str,
        "files": file_diffs,
    }


def _priority_for_spyres_entry(
    *, routine_hits: int, has_routine_map: bool, file_changed: bool
) -> tuple[int, str]:
    """Assign review priority tier for an affected SPYRES file."""
    if routine_hits > 0:
        return 0, "P0_mapped_routine_changed"
    if has_routine_map and file_changed:
        return 1, "P1_mapped_file_changed"
    return 2, "P2_linked_file_changed"


def compare_mesa_release(
    *,
    mesa_dir: pathlib.Path,
    repo_root: pathlib.Path = REPO_ROOT,
    port_manifest_path: pathlib.Path | None = None,
    routine_inventory_path: pathlib.Path | None = None,
    base_mesa_dir: pathlib.Path | None = None,
    namelist_keys_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Compare ``mesa_dir`` against baseline port manifest, routines, defaults.

    Args:
        mesa_dir: Unpacked target MESA checkout root.
        repo_root: SPYRES repository root holding dashboard metadata.
        port_manifest_path: Optional override path for ``port_manifest`` TOML
            file or fragment directory.
        routine_inventory_path: Optional override path for
            ``routine_inventory.json``.
        base_mesa_dir: Optional baseline MESA tree or ``mesa_test_inputs`` dir.
        namelist_keys_path: Optional fallback bare namelist-keys inventory file.

    Returns:
        Structured delta report dictionary suitable for JSON and Markdown
        rendering.
    """
    resolved_mesa = mesa_dir.resolve()
    resolved_repo = repo_root.resolve()
    manifest_src = (
        port_manifest_path.resolve()
        if port_manifest_path is not None
        else resolved_repo / "benchmarks" / "dashboard" / "port_manifest"
    )
    if port_manifest_path is not None:
        manifest = port_manifest.load_port_manifest(manifest_src)
    else:
        manifest = port_manifest.load_port_manifest_from_repo(resolved_repo)

    inv_path = (
        routine_inventory_path.resolve()
        if routine_inventory_path is not None
        else resolved_repo / routine_inventory.INVENTORY_RELPATH
    )
    baseline_inv: dict[str, Any] = (
        routine_inventory.load_inventory(inv_path)
        if inv_path.is_file()
        else {"files": {}}
    )
    inv_files: dict[str, Any] = baseline_inv.get("files", {})

    ver_file = resolved_mesa / "data" / "version_number"
    target_version = (
        ver_file.read_text(encoding="utf-8", errors="replace").strip()
        if ver_file.is_file()
        else "unknown"
    )

    seen_paths: set[str] = set()
    modified_files: list[dict[str, Any]] = []
    removed_files: list[dict[str, Any]] = []
    unchanged_count = 0

    mod_stats: dict[str, dict[str, Any]] = {}

    def _ensure_mod(mod: str) -> dict[str, Any]:
        return mod_stats.setdefault(
            mod,
            {
                "module": mod,
                "modified_files": 0,
                "removed_files": 0,
                "added_files": 0,
                "added_routines": 0,
                "removed_routines": 0,
                "modified_routines": 0,
                "same_span_routines": 0,
                "affected_spyres_files": set(),
            },
        )

    spyres_acc: dict[str, dict[str, Any]] = {}

    def _record_spyres_impact(
        entry: port_manifest.PortManifestEntry,
        r_diff: dict[str, Any],
        line_delta: int,
    ) -> None:
        hit_map = {
            item["spyres_target"].split("::", 1)[0]: item["upstream_routine"]
            for item in r_diff["mapped_routines_impacted"]
            if "::" in item["spyres_target"]
        }
        has_rmap = bool(entry.routine_map)
        for sf in entry.spyres_files:
            rec = spyres_acc.setdefault(
                sf,
                {
                    "spyres_file": sf,
                    "modules": set(),
                    "upstream_paths": [],
                    "mapped_routines_impacted": [],
                    "changed_routine_hits": 0,
                    "has_routine_map": False,
                    "abs_line_delta": 0,
                },
            )
            rec["modules"].add(entry.module)
            rec["upstream_paths"].append(entry.upstream_path)
            rec["has_routine_map"] = rec["has_routine_map"] or has_rmap
            rec["abs_line_delta"] += abs(line_delta)
            for item in r_diff["mapped_routines_impacted"]:
                if item["spyres_target"].startswith(f"{sf}::"):
                    rec["mapped_routines_impacted"].append(item)
                    if item.get("impact") != "possible_same_span":
                        rec["changed_routine_hits"] += 1
            if sf in hit_map and rec["changed_routine_hits"] == 0:
                rec["has_routine_map"] = True

    for entry in manifest.entries:
        up = entry.upstream_path
        seen_paths.add(up)
        target_file = resolved_mesa / up
        base_file = base_mesa_dir / up if base_mesa_dir is not None else None
        base_routines = list(inv_files.get(up, {}).get("routines", []))

        if not target_file.is_file():
            r_diff = _diff_file_routines(
                upstream_path=up,
                status="removed",
                baseline_routines=base_routines,
                target_file=None,
                base_file=base_file,
                routine_map=entry.routine_map,
            )
            removed_files.append(
                {
                    "upstream_path": up,
                    "module": entry.module,
                    "bundled_module": entry.module
                    in port_manifest.BUNDLED_MODULES,
                    "old_lines": entry.upstream_lines,
                    "old_sha256": entry.upstream_sha256,
                    "spyres_files": list(entry.spyres_files),
                    "routines": r_diff,
                }
            )
            ms = _ensure_mod(entry.module)
            ms["removed_files"] += 1
            ms["removed_routines"] += len(r_diff["removed"])
            ms["affected_spyres_files"].update(entry.spyres_files)
            _record_spyres_impact(entry, r_diff, -entry.upstream_lines)
            continue

        new_sha, new_lines, _ = _sha256_and_lines(target_file)
        if (
            new_sha == entry.upstream_sha256
            and new_lines == entry.upstream_lines
        ):
            unchanged_count += 1
            continue

        line_delta = new_lines - entry.upstream_lines
        r_diff = _diff_file_routines(
            upstream_path=up,
            status="modified",
            baseline_routines=base_routines,
            target_file=target_file,
            base_file=base_file,
            routine_map=entry.routine_map,
        )
        modified_files.append(
            {
                "upstream_path": up,
                "module": entry.module,
                "old_lines": entry.upstream_lines,
                "new_lines": new_lines,
                "line_delta": line_delta,
                "old_sha256": entry.upstream_sha256,
                "new_sha256": new_sha,
                "spyres_files": list(entry.spyres_files),
                "routines": r_diff,
            }
        )
        ms = _ensure_mod(entry.module)
        ms["modified_files"] += 1
        ms["added_routines"] += len(r_diff["added"])
        ms["removed_routines"] += len(r_diff["removed"])
        ms["modified_routines"] += len(r_diff["modified"])
        ms["same_span_routines"] += len(r_diff["same_span_in_modified_file"])
        ms["affected_spyres_files"].update(entry.spyres_files)
        _record_spyres_impact(entry, r_diff, line_delta)

    added_files: list[dict[str, Any]] = []
    if resolved_mesa.is_dir():
        for disk_path in sorted(resolved_mesa.rglob("*")):
            if not disk_path.is_file():
                continue
            rel = disk_path.relative_to(resolved_mesa).as_posix()
            if rel in seen_paths:
                continue
            mod = _port_parsers.classify_upstream_relpath(rel)
            if mod is None:
                continue
            new_sha, new_lines, _ = _sha256_and_lines(disk_path)
            r_diff = _diff_file_routines(
                upstream_path=rel,
                status="added",
                baseline_routines=[],
                target_file=disk_path,
                base_file=None,
                routine_map=(),
            )
            added_files.append(
                {
                    "upstream_path": rel,
                    "module": mod,
                    "new_lines": new_lines,
                    "new_sha256": new_sha,
                    "routines": r_diff,
                }
            )
            ms = _ensure_mod(mod)
            ms["added_files"] += 1
            ms["added_routines"] += len(r_diff["added"])

    ranked_spyres: list[dict[str, Any]] = []
    for rec in spyres_acc.values():
        tier, label = _priority_for_spyres_entry(
            routine_hits=int(rec["changed_routine_hits"]),
            has_routine_map=bool(rec["has_routine_map"]),
            file_changed=True,
        )
        ranked_spyres.append(
            {
                "spyres_file": rec["spyres_file"],
                "priority_rank": tier,
                "priority": label,
                "modules": sorted(rec["modules"]),
                "upstream_paths": sorted(set(rec["upstream_paths"])),
                "changed_routine_hits": rec["changed_routine_hits"],
                "mapped_routines_impacted": rec["mapped_routines_impacted"],
                "abs_line_delta": rec["abs_line_delta"],
            }
        )
    ranked_spyres.sort(
        key=lambda item: (
            int(item["priority_rank"]),
            -int(item["changed_routine_hits"]),
            -len(item["upstream_paths"]),
            -int(item["abs_line_delta"]),
            str(item["spyres_file"]),
        )
    )

    defaults_diff = _diff_defaults(
        repo_root=resolved_repo,
        mesa_dir=resolved_mesa,
        base_mesa_dir=base_mesa_dir.resolve()
        if base_mesa_dir is not None
        else None,
        namelist_keys_path=namelist_keys_path.resolve()
        if namelist_keys_path is not None
        else None,
    )

    modules_list: list[dict[str, Any]] = []
    for mod_name, ms in mod_stats.items():
        modules_list.append(
            {
                "module": mod_name,
                "modified_files": ms["modified_files"],
                "removed_files": ms["removed_files"],
                "added_files": ms["added_files"],
                "added_routines": ms["added_routines"],
                "removed_routines": ms["removed_routines"],
                "modified_routines": ms["modified_routines"],
                "same_span_routines": ms["same_span_routines"],
                "affected_spyres_files": sorted(ms["affected_spyres_files"]),
            }
        )
    modules_list.sort(
        key=lambda m: (
            -len(m["affected_spyres_files"]),
            -(m["modified_files"] + m["removed_files"] + m["added_files"]),
            -(
                m["modified_routines"]
                + m["added_routines"]
                + m["removed_routines"]
            ),
            str(m["module"]),
        )
    )

    total_r_added = sum(
        len(f["routines"]["added"]) for f in modified_files + added_files
    )
    total_r_removed = sum(
        len(f["routines"]["removed"]) for f in modified_files + removed_files
    )
    total_r_modified = sum(
        len(f["routines"]["modified"]) for f in modified_files
    )
    total_r_same_span = sum(
        len(f["routines"]["same_span_in_modified_file"]) for f in modified_files
    )
    def_added = sum(len(f["added_keys"]) for f in defaults_diff["files"])
    def_removed = sum(len(f["removed_keys"]) for f in defaults_diff["files"])
    def_changed = sum(len(f["changed_values"]) for f in defaults_diff["files"])

    has_diff = bool(
        modified_files or removed_files or added_files or defaults_diff["files"]
    )
    return {
        "schema_version": 1,
        "baseline": {
            "upstream_version": manifest.upstream_version,
            "upstream_commit": manifest.upstream_commit,
            "port_manifest_path": str(manifest_src),
            "routine_inventory_path": str(inv_path),
            "defaults_baseline_mode": defaults_diff["baseline_mode"],
            "defaults_baseline_path": defaults_diff["baseline_path"],
        },
        "target": {
            "mesa_dir": str(resolved_mesa),
            "version_number": target_version,
        },
        "summary": {
            "files_total_manifest": len(manifest.entries),
            "unchanged_files": unchanged_count,
            "modified_files": len(modified_files),
            "removed_files": len(removed_files),
            "added_files": len(added_files),
            "routine_added": total_r_added,
            "routine_removed": total_r_removed,
            "routine_modified": total_r_modified,
            "routine_same_span_in_modified_file": total_r_same_span,
            "affected_spyres_files": len(ranked_spyres),
            "defaults_files_changed": len(defaults_diff["files"]),
            "defaults_added_keys": def_added,
            "defaults_removed_keys": def_removed,
            "defaults_changed_values": def_changed,
            "has_diff": has_diff,
        },
        "modules": modules_list,
        "affected_spyres_files": ranked_spyres,
        "files": {
            "modified": modified_files,
            "removed": removed_files,
            "added": added_files,
        },
        "defaults": defaults_diff,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a ranked Markdown delta review report from a diff dictionary.

    Args:
        report: Output dictionary from :func:`compare_mesa_release`.

    Returns:
        Markdown document string.
    """
    base = report["baseline"]
    tgt = report["target"]
    summary = report["summary"]
    lines: list[str] = [
        "# MESA Release Delta Report",
        "",
        f"- **Baseline version**: `{base['upstream_version']}` "
        f"(`{base['upstream_commit'][:7]}`)",
        f"- **Target `version_number`**: `{tgt['version_number']}`",
        f"- **Defaults baseline mode**: `{base['defaults_baseline_mode']}`",
        "",
        "## Summary",
        "",
        "| Metric | Count |",
        "| :--- | ---: |",
        f"| Manifest upstream files | {summary['files_total_manifest']} |",
        f"| Unchanged files | {summary['unchanged_files']} |",
        f"| Modified files | {summary['modified_files']} |",
        f"| Removed files | {summary['removed_files']} |",
        f"| Added files | {summary['added_files']} |",
        f"| Added routines | {summary['routine_added']} |",
        f"| Removed routines | {summary['routine_removed']} |",
        f"| Modified routines | {summary['routine_modified']} |",
        "| Same-span routines in modified files | "
        f"{summary['routine_same_span_in_modified_file']} |",
        f"| Affected `spyres_files` | {summary['affected_spyres_files']} |",
        f"| Changed `*.defaults` files | {summary['defaults_files_changed']} |",
        f"| Added defaults keys | {summary['defaults_added_keys']} |",
        f"| Removed defaults keys | {summary['defaults_removed_keys']} |",
        f"| Changed defaults values | {summary['defaults_changed_values']} |",
        "",
    ]

    ranked_spyres = report["affected_spyres_files"]
    lines.extend(["## Priority `spyres_files` Review Queue", ""])
    if ranked_spyres:
        lines.extend(
            [
                "| Priority | `spyres_file` | Modules | Routine Hits | "
                "Upstream Files | Line Delta |",
                "| :--- | :--- | :--- | ---: | ---: | ---: |",
            ]
        )
        for item in ranked_spyres:
            mods = ", ".join(item["modules"])
            lines.append(
                f"| `{item['priority']}` | `{item['spyres_file']}` | "
                f"`{mods}` | {item['changed_routine_hits']} | "
                f"{len(item['upstream_paths'])} | {item['abs_line_delta']} |"
            )
    else:
        lines.append("No ported `spyres_files` were affected.")
    lines.append("")

    modules = report["modules"]
    lines.extend(["## Module Impact Summary", ""])
    if modules:
        lines.extend(
            [
                "| Module | Mod | Rem | Add | +Routines | -Routines | "
                "~Routines | Affected SPYRES Files |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for ms in modules:
            lines.append(
                f"| `{ms['module']}` | {ms['modified_files']} | "
                f"{ms['removed_files']} | {ms['added_files']} | "
                f"{ms['added_routines']} | {ms['removed_routines']} | "
                f"{ms['modified_routines']} | "
                f"{len(ms['affected_spyres_files'])} |"
            )
    else:
        lines.append("No upstream module changes detected.")
    lines.append("")

    files = report["files"]
    lines.extend(["## Changed Upstream Files & Routines", ""])
    for section_label, key in (
        ("Modified Files", "modified"),
        ("Removed Files", "removed"),
        ("Added Files", "added"),
    ):
        entries = files[key]
        lines.extend([f"### {section_label} ({len(entries)})", ""])
        if not entries:
            lines.append("None.")
            lines.append("")
            continue
        for ent in entries:
            up = ent["upstream_path"]
            mod = ent["module"]
            if key == "modified":
                span_info = (
                    f"{ent['old_lines']} -> {ent['new_lines']} "
                    f"({ent['line_delta']:+d} lines)"
                )
            elif key == "removed":
                span_info = f"{ent['old_lines']} lines removed"
            else:
                span_info = f"{ent['new_lines']} lines added"
            lines.append(f"- **`{up}`** (`{mod}`, {span_info})")
            r_info = ent["routines"]
            for bucket, label in (
                ("added", "+added"),
                ("removed", "-removed"),
                ("modified", "~modified"),
                ("same_span_in_modified_file", "?same-span"),
            ):
                names = [r["name"] for r in r_info[bucket]]
                if names:
                    joined = ", ".join(f"`{n}`" for n in names[:12])
                    suffix = (
                        f" (+{len(names) - 12} more)" if len(names) > 12 else ""
                    )
                    lines.append(f"  - {label}: {joined}{suffix}")
            if ent.get("spyres_files"):
                sfiles = ", ".join(f"`{s}`" for s in ent["spyres_files"])
                lines.append(f"  - `spyres_files`: {sfiles}")
        lines.append("")

    def_files = report["defaults"]["files"]
    lines.extend(["## `*.defaults` Key & Value Changes", ""])
    if not def_files:
        lines.append("No `*.defaults` key or value changes detected.")
    else:
        for df in def_files:
            lines.append(f"### `{df['rel_file']}`")
            if df["added_keys"]:
                keys = ", ".join(f"`{k}`" for k in df["added_keys"])
                lines.append(f"- Added keys ({len(df['added_keys'])}): {keys}")
            if df["removed_keys"]:
                keys = ", ".join(f"`{k}`" for k in df["removed_keys"])
                lines.append(
                    f"- Removed keys ({len(df['removed_keys'])}): {keys}"
                )
            if df["changed_values"]:
                lines.append(f"- Changed values ({len(df['changed_values'])}):")
                for ch in df["changed_values"]:
                    lines.append(
                        f"  - `{ch['key']}`: `{ch['old_value']}` -> "
                        f"`{ch['new_value']}`"
                    )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for ``diff_mesa_release.py``.

    Args:
        argv: Optional CLI argument list.

    Returns:
        Parsed ``argparse.Namespace``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mesa-dir",
        type=pathlib.Path,
        required=True,
        help="Target unpacked MESA release root directory.",
    )
    parser.add_argument(
        "--base-mesa-dir",
        type=pathlib.Path,
        default=None,
        help="Optional baseline MESA root or mesa_test_inputs dir.",
    )
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="SPYRES repository root (default: repo root).",
    )
    parser.add_argument(
        "--port-manifest",
        type=pathlib.Path,
        default=None,
        help="Override port_manifest.toml or fragment directory path.",
    )
    parser.add_argument(
        "--routine-inventory",
        type=pathlib.Path,
        default=None,
        help="Override routine_inventory.json path.",
    )
    parser.add_argument(
        "--namelist-keys",
        type=pathlib.Path,
        default=None,
        help="Optional fallback baseline bare namelist-keys file path.",
    )
    parser.add_argument(
        "--json-out",
        type=pathlib.Path,
        default=None,
        help="Write JSON delta report to this path.",
    )
    parser.add_argument(
        "--markdown-out",
        type=pathlib.Path,
        default=None,
        help="Write ranked Markdown delta report to this path.",
    )
    parser.add_argument(
        "--fail-on-diff",
        action="store_true",
        help="Exit 1 when any file, routine, or defaults diff exists.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for comparing a target MESA release tree."""
    args = parse_args(argv)
    report = compare_mesa_release(
        mesa_dir=args.mesa_dir,
        repo_root=args.repo_root,
        port_manifest_path=args.port_manifest,
        routine_inventory_path=args.routine_inventory,
        base_mesa_dir=args.base_mesa_dir,
        namelist_keys_path=args.namelist_keys,
    )
    md_text = render_markdown_report(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md_text, encoding="utf-8")

    s = report["summary"]
    print(
        f"MESA release diff ({report['baseline']['upstream_version']} -> "
        f"{report['target']['version_number']}): "
        f"modified={s['modified_files']}, removed={s['removed_files']}, "
        f"added={s['added_files']}, "
        f"routines(+{s['routine_added']}/-{s['routine_removed']}/"
        f"~{s['routine_modified']}), "
        f"affected_spyres_files={s['affected_spyres_files']}, "
        f"defaults_files_changed={s['defaults_files_changed']}"
    )
    if args.fail_on_diff and s["has_diff"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
