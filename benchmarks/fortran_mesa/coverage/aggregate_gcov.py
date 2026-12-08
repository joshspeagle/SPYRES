#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Parse gcov JSON outputs onto ``routine_inventory.json`` and aggregate TSVs.

Provides shared mapping and aggregation helpers for ``run_gcov_cases.py`` and
a standalone CLI to merge ``_overlay_gcno_catalog.json`` plus per-case JSON
files into ``r0_gcov_by_routine.tsv``.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import tomllib
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spyres.testing.inventory import (  # noqa: E402
    port_manifest,
    routine_gate,
    routine_inventory,
)

SCHEMA_VERSION = 3
TSV_HEADER = (
    "file\troutine\troutine_key\tmodule\tcoverage_status\tlines\t"
    "lines_executed\tpct_executed\tcases_count\tcases"
)
DEFAULT_MANIFEST = REPO_ROOT / "benchmarks/history_harness/case_manifest.toml"
GCOV_JSON_FLAG = "--json-format"
GCOV_CHUNK_SIZE = 40
_INCLUDE_SUBDIRS = ("public", "private", "job", "other", "defaults")
_FORTRAN_PRIMARY_SUFFIXES = (".f90", ".F90", ".f", ".fypp", ".fpp")
_INCLUDE_STMT_RE = re.compile(
    r"""^\s*(?:#\s*)?include\s+["']([^"']+)["']""", re.IGNORECASE
)
_LINE_SORT_TYPE = tuple[int, int, str]


def _env_path(var_name: str) -> pathlib.Path | None:
    """Return a Path from non-empty environment variable ``var_name``."""
    val = os.environ.get(var_name, "").strip()
    return pathlib.Path(val) if val else None


def sha256_file(path: pathlib.Path) -> str:
    """Return lowercase hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_relative_files(root: pathlib.Path) -> set[str]:
    """Return POSIX relative paths of regular files beneath ``root``."""
    if not root.is_dir():
        return set()
    rel_files: set[str] = set()
    for dirpath, _dirnames, filenames in os.walk(root):
        dir_p = pathlib.Path(dirpath)
        for fname in filenames:
            fpath = dir_p / fname
            if fpath.is_file():
                rel_files.add(fpath.relative_to(root).as_posix())
    return rel_files


def _line_sort_key(val: int | str) -> _LINE_SORT_TYPE:
    """Sort key supporting host integer lines and composite lines."""
    if isinstance(val, int):
        return (0, val, "")
    return (1, 0, str(val))


@dataclasses.dataclass(frozen=True)
class RoutineSpan:
    """Single routine span and canonical key inside an inventory file."""

    file: str
    routine: str
    routine_key: str
    module: str
    first: int
    last: int

    @property
    def span_len(self) -> int:
        """Inclusive source span length for innermost-span selection."""
        return self.last - self.first


def canonical_routine_id(row: list[Any], all_rows: list[list[Any]]) -> str:
    """Return an unambiguous ``routine_gate`` identifier for one routine row."""
    name = str(row[0])
    parent = str(row[2])
    first = int(row[3])
    base = f"{parent}::{name}" if parent else name
    if name and len(routine_gate.match_routines(base, all_rows)) == 1:
        return base
    return f"{base}@{first}"


class InventoryMapper:
    """Map gcov ``(file, line_number)`` entries onto MESA 26.4.1 routines."""

    def __init__(self, repo_root: pathlib.Path = REPO_ROOT) -> None:
        self.repo_root = repo_root
        inv_path = repo_root / routine_inventory.INVENTORY_RELPATH
        inv = routine_inventory.load_inventory(inv_path)
        manifest = port_manifest.load_port_manifest_from_repo(repo_root)
        self.inventory_path = inv_path
        self.inventory_header: dict[str, Any] = dict(inv.get("header", {}))
        self.module_by_file: dict[str, str] = {
            e.upstream_path: e.module for e in manifest.entries
        }
        self.files: dict[str, dict[str, Any]] = inv["files"]
        self.spans_by_file: dict[str, list[RoutineSpan]] = {}
        self.routines_by_key: dict[str, RoutineSpan] = {}
        self.by_basename: dict[str, list[str]] = collections.defaultdict(list)
        self.by_pkg_basename: dict[tuple[str, str], list[str]] = (
            collections.defaultdict(list)
        )

        for up_path, rec in self.files.items():
            rows = rec["routines"]
            mod = self.module_by_file.get(up_path, up_path.split("/", 1)[0])
            pkg = up_path.split("/", 1)[0]
            base = pathlib.PurePosixPath(up_path).name
            self.by_basename[base].append(up_path)
            self.by_pkg_basename[(pkg, base)].append(up_path)
            spans: list[RoutineSpan] = []
            for row in rows:
                r_id = canonical_routine_id(row, rows)
                if len(routine_gate.match_routines(r_id, rows)) != 1:
                    raise ValueError(
                        f"{up_path}: canonical routine {r_id!r} not unique"
                    )
                r_key = f"{up_path}:{r_id}"
                span = RoutineSpan(
                    file=up_path,
                    routine=r_id,
                    routine_key=r_key,
                    module=mod,
                    first=int(row[3]),
                    last=int(row[4]),
                )
                spans.append(span)
                self.routines_by_key[r_key] = span
            self.spans_by_file[up_path] = spans

    def lookup_span(self, up_path: str, line_no: int) -> RoutineSpan | None:
        """Return innermost span covering ``line_no`` in ``up_path``."""
        spans = self.spans_by_file.get(up_path, ())
        hits = [s for s in spans if s.first <= line_no <= s.last]
        if not hits:
            return None
        return min(hits, key=lambda s: (s.span_len, s.first, s.routine))

    def resolve_gcov_file(
        self,
        raw_file: str,
        cwd: str,
        overlay_dir: pathlib.Path,
        case_work_dir: pathlib.Path | None,
        primary_up_path: str | None,
        ofiles_lines: int | None,
    ) -> tuple[str | None, int]:
        """Resolve a gcov JSON file entry to ``(upstream_path, line_offset)``.

        Returns ``(None, 0)`` for files outside the MESA inventory (for example
        case-specific ``run_star_extras.f90`` or uninventoried helper code).
        """
        ov_norms = {
            os.path.normpath(str(overlay_dir)).rstrip("/"),
            str(overlay_dir.resolve()).rstrip("/"),
        }
        case_norms: set[str] = set()
        if case_work_dir is not None:
            case_norms = {
                os.path.normpath(str(case_work_dir)).rstrip("/"),
                str(case_work_dir.resolve()).rstrip("/"),
            }

        joined = (
            raw_file
            if os.path.isabs(raw_file)
            else os.path.normpath(os.path.join(cwd, raw_file))
        )
        norm_joined = os.path.normpath(joined)

        # Case-local extras/run drivers live outside the MESA inventory.
        for cn in case_norms:
            if norm_joined == cn or norm_joined.startswith(cn + "/"):
                if not raw_file.endswith((".dek", ".inc", ".incl")):
                    return (None, 0)

        rel: str | None = None
        for on in ov_norms:
            if norm_joined.startswith(on + "/"):
                rel = norm_joined[len(on) + 1 :]
                break

        if rel == "adipls/make/ofiles_blstio.f" and ofiles_lines is not None:
            # Concatenated ofiles.c.f + blstio.f handled line-by-line by caller.
            return ("__ADIPLS_OFILES_BLSTIO__", 0)

        if rel is not None and rel in self.files:
            return (rel, 0)

        real_joined = os.path.realpath(norm_joined)
        for on in ov_norms:
            if real_joined.startswith(on + "/"):
                real_rel = real_joined[len(on) + 1 :]
                if real_rel in self.files:
                    return (real_rel, 0)

        if rel is not None and rel.startswith("include/"):
            inc_name = pathlib.PurePosixPath(rel).name
            hits = self.by_basename.get(inc_name, [])
            if len(hits) == 1:
                return (hits[0], 0)

        # If the gcov path resolves to a real non-inventory file inside the
        # overlay (e.g. forum/, sample/, *.defaults), do not guess by basename.
        if rel is not None and (
            rel.startswith("forum/forum/") or (overlay_dir / rel).is_file()
        ):
            return (None, 0)

        # Bare Fortran INCLUDE filename resolved relative to compiler unit dir.
        base = pathlib.PurePosixPath(raw_file).name
        if primary_up_path is not None:
            sib = str(pathlib.PurePosixPath(primary_up_path).parent / base)
            if sib in self.files:
                return (sib, 0)

        pkg: str | None = None
        for on in ov_norms:
            if os.path.normpath(cwd).startswith(on + "/"):
                pkg = os.path.normpath(cwd)[len(on) + 1 :].split("/", 1)[0]
                break
        if pkg is not None:
            for sub in _INCLUDE_SUBDIRS:
                cand = f"{pkg}/{sub}/{base}"
                if cand in self.files:
                    return (cand, 0)
            pkg_hits = self.by_pkg_basename.get((pkg, base), [])
            if len(pkg_hits) == 1:
                return (pkg_hits[0], 0)

        global_hits = self.by_basename.get(base, [])
        if len(global_hits) == 1:
            return (global_hits[0], 0)

        return (None, 0)


def find_gcov_bin() -> str:
    """Locate MESA SDK ``gcov`` executable; never fall back to PATH."""
    sdk = os.environ.get("MESASDK_ROOT", "").strip()
    if not sdk:
        raise RuntimeError(
            "MESASDK_ROOT environment variable must be set for SDK gcov"
        )
    cand = pathlib.Path(sdk) / "bin" / "gcov"
    if not cand.is_file():
        raise FileNotFoundError(f"Expected MESA SDK gcov executable at {cand}")
    return str(cand)


def verify_overlay_inventory_sha256(
    overlay_dir: pathlib.Path,
    mapper: InventoryMapper,
) -> int:
    """Verify non-symlinked inventory sources in ``overlay_dir`` sha256."""
    checked = 0
    mismatches: list[str] = []
    for rel, rec in mapper.files.items():
        ov_src = overlay_dir / rel
        if not ov_src.is_file() or ov_src.is_symlink():
            mismatches.append(f"{rel}: missing or symlinked in overlay")
            continue
        checked += 1
        got = sha256_file(ov_src)
        want = str(rec.get("sha256", ""))
        if got != want:
            mismatches.append(f"{rel}: sha256 {got[:12]} != {want[:12]}")
    if mismatches:
        raise ValueError(
            "Overlay source files diverge from routine_inventory.json: "
            f"{mismatches[:5]}"
        )
    return checked


def compute_overlay_provenance(
    overlay_dir: pathlib.Path,
    mapper: InventoryMapper,
    *,
    verify_sources: bool = True,
) -> dict[str, Any]:
    """Build deterministic overlay and inventory fingerprint dict."""
    summary_path = overlay_dir / "gcov_build_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Overlay lacks gcov_build_summary.json: {summary_path}"
        )
    sources_checked = (
        verify_overlay_inventory_sha256(overlay_dir, mapper)
        if verify_sources
        else 0
    )
    return {
        "overlay_dir": str(overlay_dir.resolve()),
        "build_summary_sha256": sha256_file(summary_path),
        "inventory_sha256": sha256_file(mapper.inventory_path),
        "inventory_header": mapper.inventory_header,
        "source_files_checked": sources_checked,
    }


def run_gcov_staged(
    pairs: list[tuple[pathlib.Path, pathlib.Path | None]],
    gcov_bin: str,
) -> list[dict[str, Any]]:
    """Run ``gcov --json-format --stdout`` over staged ``(gcno, gcda)`` pairs.

    Groups by parent ``gcno`` directory and symlinks ``stem.gcno`` + optional
    ``stem.gcda`` into a temporary directory so GCC ``gcov`` reads runtime
    ``.gcda`` files placed under ``GCOV_PREFIX`` alongside overlay ``.gcno``.
    """
    docs: list[dict[str, Any]] = []
    by_dir: dict[
        pathlib.Path, list[tuple[pathlib.Path, pathlib.Path | None]]
    ] = collections.defaultdict(list)
    for gcno, gcda in pairs:
        by_dir[gcno.parent].append((gcno, gcda))

    with tempfile.TemporaryDirectory(prefix="gcov_stage_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        for idx, (_orig_dir, dir_pairs) in enumerate(sorted(by_dir.items())):
            stage_sub = tmp_root / f"d{idx}"
            stage_sub.mkdir()
            targets: list[str] = []
            seen_names: set[str] = set()
            for gcno, gcda in dir_pairs:
                if gcno.name in seen_names:
                    continue
                seen_names.add(gcno.name)
                os.symlink(gcno, stage_sub / gcno.name)
                if gcda is not None:
                    os.symlink(gcda, stage_sub / gcda.name)
                    targets.append(gcda.name)
                else:
                    targets.append(gcno.name)
            for off in range(0, len(targets), GCOV_CHUNK_SIZE):
                chunk = targets[off : off + GCOV_CHUNK_SIZE]
                proc = subprocess.run(
                    [gcov_bin, GCOV_JSON_FLAG, "--stdout", *chunk],
                    cwd=stage_sub,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                for raw_ln in proc.stdout.splitlines():
                    ln = raw_ln.strip()
                    if ln.startswith("{"):
                        docs.append(json.loads(ln))
    return docs


def _find_include_enclosing_spans(
    overlay_dir: pathlib.Path,
    mapper: InventoryMapper,
    host_up_path: str,
    inc_file: str,
    host_lines_cache: dict[str, list[str]],
) -> list[RoutineSpan]:
    """Return RoutineSpans in ``host_up_path`` that include ``inc_file``."""
    lines = host_lines_cache.get(host_up_path)
    if lines is None:
        host_src = overlay_dir / host_up_path
        if not host_src.is_file():
            host_lines_cache[host_up_path] = []
            return []
        lines = host_src.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        host_lines_cache[host_up_path] = lines

    want_base = pathlib.PurePosixPath(inc_file).name
    spans: list[RoutineSpan] = []
    seen_keys: set[str] = set()
    for idx, line in enumerate(lines, start=1):
        match = _INCLUDE_STMT_RE.match(line)
        if not match:
            continue
        if pathlib.PurePosixPath(match.group(1)).name != want_base:
            continue
        span = mapper.lookup_span(host_up_path, idx)
        if span is not None and span.routine_key not in seen_keys:
            seen_keys.add(span.routine_key)
            spans.append(span)
    return spans


def _is_compiler_helper_name(raw_name: str) -> bool:
    """Return True for gfortran compiler-generated copy/final helpers."""
    disp = raw_name.split("_MOD_", 1)[1] if "_MOD_" in raw_name else raw_name
    return raw_name.startswith(("__copy_", "__final_")) or disp.startswith(
        ("__copy_", "__final_")
    )


def _map_forum_file(
    rel: str,
    fe: dict[str, Any],
    forum_inst: dict[str, set[str]],
    forum_hit: dict[str, set[str]],
    forum_meta: dict[str, dict[str, Any]],
) -> None:
    """Map gcov data from ``forum/forum/`` sources using ``functions``."""
    funcs = fe.get("functions", [])
    disp_to_raws: dict[str, set[str]] = collections.defaultdict(set)
    for fn in funcs:
        raw_fn = str(fn.get("name", "")).strip()
        if raw_fn and not _is_compiler_helper_name(raw_fn):
            disp = raw_fn.split("_MOD_", 1)[1] if "_MOD_" in raw_fn else raw_fn
            disp_to_raws[disp].add(raw_fn)
    for ln_entry in fe.get("lines", []):
        raw_fn = str(ln_entry.get("function_name", "")).strip()
        if raw_fn and not _is_compiler_helper_name(raw_fn):
            disp = raw_fn.split("_MOD_", 1)[1] if "_MOD_" in raw_fn else raw_fn
            disp_to_raws[disp].add(raw_fn)

    def _func_ids(raw_name: str) -> tuple[str, str]:
        disp_name = (
            raw_name.split("_MOD_", 1)[1] if "_MOD_" in raw_name else raw_name
        )
        if len(disp_to_raws.get(disp_name, ())) > 1:
            return disp_name, raw_name
        return disp_name, disp_name

    span_fallbacks: list[tuple[int, int, str]] = []
    for fn in funcs:
        raw_fn = str(fn.get("name", "")).strip()
        if not raw_fn or _is_compiler_helper_name(raw_fn):
            continue
        disp_name, func_id = _func_ids(raw_fn)
        r_key = f"{rel}:{func_id}"
        forum_inst.setdefault(r_key, set())
        forum_meta.setdefault(
            r_key,
            {
                "file": rel,
                "routine": disp_name,
                "routine_key": r_key,
                "module": "forum",
                "first": int(fn.get("start_line", 0)),
            },
        )
        span_fallbacks.append(
            (int(fn.get("start_line", 0)), int(fn.get("end_line", 0)), raw_fn)
        )

    for ln_entry in fe.get("lines", []):
        ln_no = int(ln_entry["line_number"])
        cnt = int(ln_entry.get("count", 0))
        raw_fn = str(ln_entry.get("function_name", "")).strip()
        if not raw_fn:
            hits = [
                (e - s, s, fn_n)
                for s, e, fn_n in span_fallbacks
                if s <= ln_no <= e
            ]
            raw_fn = min(hits)[2] if hits else "<module>"
        if _is_compiler_helper_name(raw_fn):
            continue
        disp_name, func_id = _func_ids(raw_fn)
        r_key = f"{rel}:{func_id}"
        forum_meta.setdefault(
            r_key,
            {
                "file": rel,
                "routine": disp_name,
                "routine_key": r_key,
                "module": "forum",
                "first": ln_no,
            },
        )
        comp_ln = f"{ln_no}:{raw_fn}"
        forum_inst[r_key].add(comp_ln)
        if cnt > 0:
            forum_hit[r_key].add(comp_ln)


def _overlay_relative_path(
    raw_file: str,
    cwd: str,
    overlay_dir: pathlib.Path,
) -> str | None:
    """Return overlay-relative path if ``raw_file`` lies under overlay."""
    ov_norms = {
        os.path.normpath(str(overlay_dir)).rstrip("/"),
        str(overlay_dir.resolve()).rstrip("/"),
    }
    joined = (
        raw_file
        if os.path.isabs(raw_file)
        else os.path.normpath(os.path.join(cwd, raw_file))
    )
    norm_joined = os.path.normpath(joined)
    for on in ov_norms:
        if norm_joined.startswith(on + "/"):
            return norm_joined[len(on) + 1 :]
    real_joined = os.path.realpath(norm_joined)
    for on in ov_norms:
        if real_joined.startswith(on + "/"):
            return real_joined[len(on) + 1 :]
    return None


def extract_gcov_coverage(
    docs: list[dict[str, Any]],
    mapper: InventoryMapper,
    overlay_dir: pathlib.Path,
    case_work_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Map ``gcov`` JSON documents onto spans, forum, and fragments."""
    ofiles_path = overlay_dir / "adipls" / "adipack.c" / "gensr" / "ofiles.c.f"
    ofiles_lines = (
        ofiles_path.read_bytes().count(b"\n") if ofiles_path.is_file() else None
    )

    inst_by_routine: dict[str, set[int | str]] = collections.defaultdict(set)
    hit_by_routine: dict[str, set[int | str]] = collections.defaultdict(set)
    forum_inst: dict[str, set[str]] = collections.defaultdict(set)
    forum_hit: dict[str, set[str]] = collections.defaultdict(set)
    forum_meta: dict[str, dict[str, Any]] = {}
    frag_inst: dict[str, set[int]] = collections.defaultdict(set)
    frag_hit: dict[str, set[int]] = collections.defaultdict(set)
    frag_meta: dict[str, dict[str, Any]] = {}
    zero_inc_inst: dict[str, set[int]] = collections.defaultdict(set)
    zero_inc_hit: dict[str, set[int]] = collections.defaultdict(set)
    zero_inc_hosts: dict[str, set[str]] = collections.defaultdict(set)
    compiled_files: set[str] = set()
    unresolved_files: set[str] = set()
    host_lines_cache: dict[str, list[str]] = {}

    for doc in docs:
        cwd = str(doc.get("current_working_directory", ""))
        files_list = doc.get("files", [])
        data_file_raw = str(doc.get("data_file", ""))
        data_stem = (
            pathlib.PurePosixPath(data_file_raw).stem if data_file_raw else ""
        )
        primary_up_path: str | None = None
        fallback_up_path: str | None = None
        for fe in files_list:
            cand_raw = str(fe.get("file", ""))
            if cand_raw.endswith(_FORTRAN_PRIMARY_SUFFIXES):
                resolved, _ = mapper.resolve_gcov_file(
                    cand_raw,
                    cwd,
                    overlay_dir,
                    case_work_dir,
                    None,
                    ofiles_lines,
                )
                if resolved and not resolved.startswith("__"):
                    if fallback_up_path is None:
                        fallback_up_path = resolved
                    if data_stem and (
                        pathlib.PurePosixPath(resolved).stem == data_stem
                        or pathlib.PurePosixPath(cand_raw).stem == data_stem
                    ):
                        primary_up_path = resolved
                        break
        if primary_up_path is None:
            primary_up_path = fallback_up_path

        for fe in files_list:
            raw_file = str(fe.get("file", ""))
            resolved, _ = mapper.resolve_gcov_file(
                raw_file,
                cwd,
                overlay_dir,
                case_work_dir,
                primary_up_path,
                ofiles_lines,
            )
            if resolved is None:
                ov_rel = _overlay_relative_path(raw_file, cwd, overlay_dir)
                if ov_rel is not None and ov_rel.startswith("forum/forum/"):
                    compiled_files.add(ov_rel)
                    _map_forum_file(
                        ov_rel, fe, forum_inst, forum_hit, forum_meta
                    )
                elif ov_rel is not None:
                    unresolved_files.add(ov_rel)
                continue

            if resolved == "__ADIPLS_OFILES_BLSTIO__":
                compiled_files.update(
                    (
                        "adipls/adipack.c/gensr/ofiles.c.f",
                        "adipls/adipack.c/gensr/blstio.f",
                    )
                )
            else:
                compiled_files.add(resolved)

            enclosing_for_inc: list[RoutineSpan] | None = None
            if (
                resolved in mapper.files
                and not mapper.files[resolved]["routines"]
                and resolved.endswith((".dek", ".inc", ".incl"))
                and primary_up_path is not None
                and primary_up_path != resolved
            ):
                enclosing_for_inc = _find_include_enclosing_spans(
                    overlay_dir,
                    mapper,
                    primary_up_path,
                    resolved,
                    host_lines_cache,
                )

            for ln_entry in fe.get("lines", []):
                ln_no = int(ln_entry["line_number"])
                cnt = int(ln_entry.get("count", 0))
                target_file = resolved
                target_ln = ln_no
                if resolved == "__ADIPLS_OFILES_BLSTIO__":
                    assert ofiles_lines is not None
                    if ln_no <= ofiles_lines:
                        target_file = "adipls/adipack.c/gensr/ofiles.c.f"
                        target_ln = ln_no
                    else:
                        target_file = "adipls/adipack.c/gensr/blstio.f"
                        target_ln = ln_no - ofiles_lines

                rec = mapper.files.get(target_file)
                if rec is None:
                    continue
                if rec["routines"]:
                    span = mapper.lookup_span(target_file, target_ln)
                    if span is None:
                        continue
                    inst_by_routine[span.routine_key].add(target_ln)
                    if cnt > 0:
                        hit_by_routine[span.routine_key].add(target_ln)
                elif (
                    enclosing_for_inc is not None
                    and len(enclosing_for_inc) == 1
                ):
                    host_span = enclosing_for_inc[0]
                    comp_ln = f"{target_file}:{target_ln}"
                    inst_by_routine[host_span.routine_key].add(comp_ln)
                    if cnt > 0:
                        hit_by_routine[host_span.routine_key].add(comp_ln)
                elif (
                    enclosing_for_inc is not None and len(enclosing_for_inc) > 1
                ):
                    frag_key = f"{target_file}:<fragment>"
                    frag_inst[frag_key].add(target_ln)
                    if cnt > 0:
                        frag_hit[frag_key].add(target_ln)
                    frag_meta.setdefault(
                        frag_key,
                        {
                            "file": target_file,
                            "routine": "<fragment>",
                            "routine_key": frag_key,
                            "module": mapper.module_by_file.get(
                                target_file, target_file.split("/", 1)[0]
                            ),
                            "host_file": primary_up_path,
                            "enclosing_routines": [
                                s.routine_key for s in enclosing_for_inc
                            ],
                            "first": min(s.first for s in enclosing_for_inc),
                        },
                    )
                else:
                    zero_inc_inst[target_file].add(target_ln)
                    if cnt > 0:
                        zero_inc_hit[target_file].add(target_ln)
                    if primary_up_path:
                        zero_inc_hosts[target_file].add(primary_up_path)

    routines_out: dict[str, dict[str, Any]] = {}
    for r_key in sorted(inst_by_routine):
        span = mapper.routines_by_key[r_key]
        inst_set = inst_by_routine[r_key]
        hit_set = hit_by_routine.get(r_key, set())
        routines_out[r_key] = {
            "file": span.file,
            "routine": span.routine,
            "module": span.module,
            "instrumented_lines": sorted(inst_set, key=_line_sort_key),
            "hit_lines": sorted(hit_set, key=_line_sort_key),
        }

    forum_out: dict[str, dict[str, Any]] = {}
    for r_key in sorted(forum_meta):
        meta = forum_meta[r_key]
        forum_out[r_key] = {
            **meta,
            "instrumented_lines": sorted(forum_inst.get(r_key, set())),
            "hit_lines": sorted(forum_hit.get(r_key, set())),
        }

    frag_out: dict[str, dict[str, Any]] = {}
    for f_key in sorted(frag_meta):
        meta = frag_meta[f_key]
        frag_out[f_key] = {
            **meta,
            "instrumented_lines": sorted(frag_inst.get(f_key, set())),
            "hit_lines": sorted(frag_hit.get(f_key, set())),
        }

    zero_inc_out: dict[str, dict[str, Any]] = {}
    for inc_file in sorted(zero_inc_inst):
        zero_inc_out[inc_file] = {
            "file": inc_file,
            "module": mapper.module_by_file.get(
                inc_file, inc_file.split("/", 1)[0]
            ),
            "instrumented_lines": sorted(zero_inc_inst[inc_file]),
            "hit_lines": sorted(zero_inc_hit.get(inc_file, set())),
            "host_files": sorted(zero_inc_hosts.get(inc_file, set())),
        }

    return {
        "compiled_files": sorted(compiled_files),
        "routines": routines_out,
        "forum_routines": forum_out,
        "included_fragments": frag_out,
        "zero_routine_includes": zero_inc_out,
        "unresolved_overlay_files": sorted(unresolved_files),
    }


def build_overlay_catalog(
    overlay_dir: pathlib.Path,
    out_path: pathlib.Path,
    mapper: InventoryMapper,
    gcov_bin: str | None = None,
    *,
    verify_sources: bool = True,
) -> dict[str, Any]:
    """Scan all ``.gcno`` files in ``overlay_dir`` and write base catalog."""
    gcov_exe = gcov_bin or find_gcov_bin()
    provenance = compute_overlay_provenance(
        overlay_dir, mapper, verify_sources=verify_sources
    )
    gcnos = sorted(overlay_dir.rglob("*.gcno"))
    pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = [
        (p, None) for p in gcnos
    ]
    docs = run_gcov_staged(pairs, gcov_exe)
    mapped = extract_gcov_coverage(docs, mapper, overlay_dir, None)

    cat_routines: dict[str, dict[str, Any]] = {}
    for r_key, rec in mapped["routines"].items():
        cat_routines[r_key] = {
            "file": rec["file"],
            "routine": rec["routine"],
            "module": rec["module"],
            "instrumented_lines": rec["instrumented_lines"],
        }
    cat_forum: dict[str, dict[str, Any]] = {}
    for r_key, rec in mapped["forum_routines"].items():
        cat_forum[r_key] = {
            "file": rec["file"],
            "routine": rec["routine"],
            "routine_key": rec["routine_key"],
            "module": rec["module"],
            "first": rec.get("first", 0),
            "instrumented_lines": rec["instrumented_lines"],
        }
    cat_frags: dict[str, dict[str, Any]] = {}
    for f_key, rec in mapped["included_fragments"].items():
        cat_frags[f_key] = {
            "file": rec["file"],
            "routine": rec["routine"],
            "routine_key": rec["routine_key"],
            "module": rec["module"],
            "first": rec.get("first", 0),
            "host_file": rec.get("host_file", ""),
            "enclosing_routines": rec.get("enclosing_routines", []),
            "instrumented_lines": rec["instrumented_lines"],
        }
    cat_includes: dict[str, dict[str, Any]] = {}
    for f_key, rec in mapped["zero_routine_includes"].items():
        cat_includes[f_key] = {
            "file": rec["file"],
            "module": rec["module"],
            "instrumented_lines": rec["instrumented_lines"],
            "host_files": rec["host_files"],
        }
    payload = {
        "schema_version": SCHEMA_VERSION,
        "provenance": provenance,
        "gcno_count": len(gcnos),
        "compiled_files": mapped["compiled_files"],
        "routines_count": len(cat_routines),
        "forum_routines_count": len(cat_forum),
        "included_fragments_count": len(cat_frags),
        "routines": cat_routines,
        "forum_routines": cat_forum,
        "included_fragments": cat_frags,
        "zero_routine_includes": cat_includes,
        "unresolved_overlay_files": mapped["unresolved_overlay_files"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def _load_expected_case_ids(
    manifest_path: pathlib.Path,
) -> set[str]:
    """Load expected ``suite/case`` IDs from ``case_manifest.toml``."""
    raw = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    return {f"{c['suite']}/{c['case']}" for c in raw["cases"]}


def _provenance_matches(actual: Any, expected: dict[str, Any]) -> bool:
    """Compare provenance records ignoring ephemeral check counts."""
    if not isinstance(actual, dict):
        return False
    for key in (
        "overlay_dir",
        "build_summary_sha256",
        "inventory_sha256",
        "inventory_header",
    ):
        if actual.get(key) != expected.get(key):
            return False
    return True


def _format_tsv_row(
    file_path: str,
    routine: str,
    routine_key: str,
    module: str,
    coverage_status: str,
    n_inst: int,
    n_hit: int,
    cases_list: list[str],
) -> str:
    """Format one 10-column TSV data row."""
    pct_str = f"{round(100.0 * n_hit / n_inst, 2):.2f}" if n_inst > 0 else "-"
    cases_str = ",".join(cases_list) if cases_list else "-"
    return (
        f"{file_path}\t{routine}\t{routine_key}\t{module}\t"
        f"{coverage_status}\t{n_inst}\t{n_hit}\t{pct_str}\t"
        f"{len(cases_list)}\t{cases_str}"
    )


def aggregate_parsed_cases(
    parsed_dir: pathlib.Path,
    catalog_path: pathlib.Path | None,
    out_tsv: pathlib.Path,
    *,
    executed_only: bool = False,
    all_inventory: bool = False,
    allow_incomplete: bool = False,
    overlay_dir: pathlib.Path | None = None,
    caches_dir: pathlib.Path | None = None,
    manifest_path: pathlib.Path | None = None,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Merge ``_overlay_gcno_catalog.json`` and matching per-case JSONs."""
    if catalog_path is None or not catalog_path.is_file():
        raise FileNotFoundError(
            f"Missing required overlay catalog: {catalog_path}"
        )

    mapper = InventoryMapper(repo_root)
    cat = json.loads(catalog_path.read_text(encoding="utf-8"))
    if cat.get("schema_version") != SCHEMA_VERSION or not isinstance(
        cat.get("provenance"), dict
    ):
        raise ValueError(
            f"Catalog {catalog_path} has stale schema or missing provenance; "
            "rebuild catalog first"
        )
    expected_prov: dict[str, Any] = cat["provenance"]
    if expected_prov.get("inventory_sha256") != sha256_file(
        mapper.inventory_path
    ):
        raise ValueError(
            "Overlay catalog inventory_sha256 does not match current "
            f"{mapper.inventory_path}"
        )
    if overlay_dir is not None:
        live_prov = compute_overlay_provenance(
            overlay_dir, mapper, verify_sources=True
        )
        if not _provenance_matches(expected_prov, live_prov):
            raise ValueError(
                f"Overlay catalog provenance disagrees with {overlay_dir}"
            )

    eff_manifest = manifest_path or (
        repo_root / "benchmarks/history_harness/case_manifest.toml"
    )
    expected_ids = _load_expected_case_ids(eff_manifest)

    compiled_files: set[str] = set(cat.get("compiled_files", ()))
    inst_lines: dict[str, set[int | str]] = collections.defaultdict(set)
    hit_lines: dict[str, set[int | str]] = collections.defaultdict(set)
    cases_for_routine: dict[str, set[str]] = collections.defaultdict(set)

    forum_inst: dict[str, set[str]] = collections.defaultdict(set)
    forum_hit: dict[str, set[str]] = collections.defaultdict(set)
    forum_cases: dict[str, set[str]] = collections.defaultdict(set)
    forum_meta: dict[str, dict[str, Any]] = {}

    frag_inst: dict[str, set[int]] = collections.defaultdict(set)
    frag_hit: dict[str, set[int]] = collections.defaultdict(set)
    frag_cases: dict[str, set[str]] = collections.defaultdict(set)
    frag_meta: dict[str, dict[str, Any]] = {}

    if all_inventory:
        for r_key in mapper.routines_by_key:
            inst_lines.setdefault(r_key, set())

    for r_key, rec in cat.get("routines", {}).items():
        if r_key in mapper.routines_by_key:
            inst_lines[r_key].update(rec.get("instrumented_lines", []))

    for r_key, rec in cat.get("forum_routines", {}).items():
        forum_meta[r_key] = rec
        forum_inst[r_key].update(
            str(x) for x in rec.get("instrumented_lines", [])
        )

    for f_key, rec in cat.get("included_fragments", {}).items():
        frag_meta[f_key] = rec
        frag_inst[f_key].update(
            int(x) for x in rec.get("instrumented_lines", [])
        )

    cases_by_status: dict[str, list[str]] = collections.defaultdict(list)
    seen_expected: set[str] = set()
    unexpected_cases: list[str] = []
    caches_dirs: set[str] = set()
    cold_cache_cases: list[str] = []
    warm_cache_cases_count = 0
    cold_overlay_data_caches: dict[str, list[str]] = collections.defaultdict(
        list
    )
    ok_created_caches: set[str] = set()
    ok_created_ov_caches: dict[str, set[str]] = collections.defaultdict(set)
    non_ok_cache_creators: dict[str, dict[str, Any]] = {}
    cases_missing_cache_provenance: list[str] = []

    case_files = sorted(
        p for p in parsed_dir.glob("*.json") if not p.name.startswith("_")
    )
    for cf in case_files:
        data = json.loads(cf.read_text(encoding="utf-8"))
        case_id = str(data.get("case_id", cf.stem.replace("__", "/", 1)))
        if data.get("schema_version") != SCHEMA_VERSION or not (
            _provenance_matches(data.get("provenance"), expected_prov)
        ):
            if case_id in expected_ids:
                seen_expected.add(case_id)
            cases_by_status["stale"].append(case_id)
            continue

        status = str(data.get("status", "unknown"))
        raw_c_created = data.get("caches_dir_files_created")
        c_created: list[str] | None = (
            sorted({str(x) for x in raw_c_created if isinstance(x, str) and x})
            if isinstance(raw_c_created, list)
            else None
        )
        raw_ov_created = data.get("overlay_cache_files_created")
        ov_created: dict[str, list[str]] | None = None
        if isinstance(raw_ov_created, dict):
            ov_created = {
                str(k): sorted({str(x) for x in v if isinstance(x, str) and x})
                for k, v in raw_ov_created.items()
                if isinstance(v, list)
            }

        if case_id not in expected_ids:
            unexpected_cases.append(case_id)
            continue

        seen_expected.add(case_id)
        cases_by_status[status].append(case_id)
        if status != "ok":
            ov_nonempty = {k: v for k, v in (ov_created or {}).items() if v}
            if (c_created and len(c_created) > 0) or ov_nonempty:
                non_ok_cache_creators[case_id] = {
                    "caches_dir": c_created or [],
                    "overlay": ov_nonempty,
                }
            continue

        cdir = str(data.get("caches_dir", "")).strip()
        if cdir:
            caches_dirs.add(cdir)
        started_empty = data.get("caches_dir_started_empty")
        if started_empty is True:
            cold_cache_cases.append(case_id)
        elif started_empty is False:
            warm_cache_cases_count += 1
        ov_caches = data.get("overlay_data_caches_started_empty")
        if isinstance(ov_caches, dict):
            for sub_name, sub_empty in ov_caches.items():
                if sub_empty is True:
                    cold_overlay_data_caches[str(sub_name)].append(case_id)

        if c_created is None or ov_created is None:
            cases_missing_cache_provenance.append(case_id)
        else:
            ok_created_caches.update(c_created)
            for sub_name, created_files in ov_created.items():
                ok_created_ov_caches[sub_name].update(created_files)

        compiled_files.update(str(f) for f in data.get("compiled_files", ()))

        for r_key, rec in data.get("routines", {}).items():
            if r_key not in mapper.routines_by_key:
                continue
            inst_lines[r_key].update(rec.get("instrumented_lines", []))
            hits = rec.get("hit_lines", [])
            if hits:
                hit_lines[r_key].update(hits)
                cases_for_routine[r_key].add(case_id)

        for r_key, rec in data.get("forum_routines", {}).items():
            forum_meta.setdefault(r_key, rec)
            forum_inst[r_key].update(
                str(x) for x in rec.get("instrumented_lines", [])
            )
            hits = [str(x) for x in rec.get("hit_lines", [])]
            if hits:
                forum_hit[r_key].update(hits)
                forum_cases[r_key].add(case_id)

        for f_key, rec in data.get("included_fragments", {}).items():
            frag_meta.setdefault(f_key, rec)
            frag_inst[f_key].update(
                int(x) for x in rec.get("instrumented_lines", [])
            )
            hits = [int(x) for x in rec.get("hit_lines", [])]
            if hits:
                frag_hit[f_key].update(hits)
                frag_cases[f_key].add(case_id)

    missing_cases = sorted(expected_ids - seen_expected)
    if missing_cases:
        cases_by_status["missing"] = missing_cases
    for st_key in cases_by_status:
        cases_by_status[st_key].sort()
    unexpected_cases.sort()
    cold_cache_cases.sort()
    sorted_caches_dirs = sorted(caches_dirs)
    cold_ov_map = {
        k: sorted(v) for k, v in sorted(cold_overlay_data_caches.items())
    }

    ok_cases = cases_by_status.get("ok", [])
    non_ok_counts = {
        k: len(v) for k, v in cases_by_status.items() if k != "ok" and v
    }
    cases_missing_cache_provenance.sort()
    sorted_non_ok_creators = dict(sorted(non_ok_cache_creators.items()))

    caches_dir_consistent = bool(ok_cases) and len(sorted_caches_dirs) == 1
    if (
        caches_dir is not None
        and caches_dir_consistent
        and str(caches_dir.resolve()) != sorted_caches_dirs[0]
    ):
        caches_dir_consistent = False

    eff_caches_dir: pathlib.Path | None = None
    if caches_dir is not None:
        eff_caches_dir = caches_dir.resolve()
    elif caches_dir_consistent:
        eff_caches_dir = pathlib.Path(sorted_caches_dirs[0])

    live_caches_checked = eff_caches_dir is not None and eff_caches_dir.is_dir()
    unattributed_cache_files: list[str] = (
        sorted(list_relative_files(eff_caches_dir) - ok_created_caches)
        if live_caches_checked and eff_caches_dir is not None
        else []
    )

    prov_overlay_str = str(expected_prov.get("overlay_dir", "")).strip()
    eff_overlay_dir: pathlib.Path | None = None
    if overlay_dir is not None:
        eff_overlay_dir = overlay_dir.resolve()
    elif prov_overlay_str:
        eff_overlay_dir = pathlib.Path(prov_overlay_str)

    isolated_ov_subdirs: list[str] = []
    if eff_overlay_dir is not None:
        bsum_path = eff_overlay_dir / "gcov_build_summary.json"
        if bsum_path.is_file():
            try:
                bsum = json.loads(bsum_path.read_text(encoding="utf-8"))
                raw_iso = bsum.get("isolated_data_caches")
                if isinstance(raw_iso, list):
                    isolated_ov_subdirs = sorted(
                        {str(x) for x in raw_iso if isinstance(x, str) and x}
                    )
            except (OSError, json.JSONDecodeError):
                isolated_ov_subdirs = []

    live_overlay_caches_checked = (
        eff_overlay_dir is not None
        and bool(isolated_ov_subdirs)
        and "eosPC_support_data" in isolated_ov_subdirs
        and all(
            (eff_overlay_dir / "data" / sub / "cache").is_dir()
            for sub in isolated_ov_subdirs
        )
    )
    unattributed_ov_cache_files: dict[str, list[str]] = {}
    if live_overlay_caches_checked and eff_overlay_dir is not None:
        for sub in isolated_ov_subdirs:
            live_ov_files = list_relative_files(
                eff_overlay_dir / "data" / sub / "cache"
            )
            unattr = sorted(
                live_ov_files - ok_created_ov_caches.get(sub, set())
            )
            if unattr:
                unattributed_ov_cache_files[sub] = unattr

    expected_ov_cold = (
        tuple(isolated_ov_subdirs)
        if isolated_ov_subdirs
        else ("eosPC_support_data", "kap_data")
    )
    cold_cache_covered = bool(cold_cache_cases) and all(
        bool(cold_ov_map.get(sub)) for sub in expected_ov_cold
    )
    cache_provenance_clean = (
        live_caches_checked
        and live_overlay_caches_checked
        and not cases_missing_cache_provenance
        and not sorted_non_ok_creators
        and not unattributed_cache_files
        and not unattributed_ov_cache_files
    )
    complete = (
        len(ok_cases) == len(expected_ids)
        and not non_ok_counts
        and not unexpected_cases
        and caches_dir_consistent
        and cold_cache_covered
        and cache_provenance_clean
    )

    if not complete and not allow_incomplete:
        raise RuntimeError(
            "Incomplete or tainted coverage sweep; refusing to emit TSV "
            f"(ok={len(ok_cases)}/{len(expected_ids)}, "
            f"non_ok={non_ok_counts}, unexpected={len(unexpected_cases)}, "
            f"caches_dir_consistent={caches_dir_consistent}, "
            f"cold_cache_covered={cold_cache_covered}, "
            f"cache_provenance_clean={cache_provenance_clean}, "
            f"live_caches_checked={live_caches_checked}, "
            f"live_overlay_caches_checked={live_overlay_caches_checked}, "
            f"non_ok_cache_creators={sorted(sorted_non_ok_creators)}, "
            f"unattributed_caches={len(unattributed_cache_files)}, "
            f"unattributed_ov_caches={len(unattributed_ov_cache_files)}). "
            "Pass --allow-incomplete for partial reports."
        )

    rows_out: list[str] = [TSV_HEADER]
    status_counts: collections.Counter[str] = collections.Counter()
    total_lines = 0
    total_exec = 0
    routines_exec = 0
    forum_routines_exec = 0
    frag_exec = 0
    dek_inc_routines_exec = 0
    fypp_routines_exec = 0

    def _zero_status(is_compiled: bool, n_inst: int) -> str:
        if not is_compiled:
            return "no_gcno"
        if n_inst == 0:
            return "no_executable_lines"
        return "not_executed" if complete else "not_executed_incomplete"

    sorted_keys = sorted(
        inst_lines.keys(),
        key=lambda k: (
            mapper.routines_by_key[k].file,
            mapper.routines_by_key[k].first,
            mapper.routines_by_key[k].routine,
        ),
    )
    for r_key in sorted_keys:
        span = mapper.routines_by_key[r_key]
        n_inst = len(inst_lines[r_key])
        n_hit = len(hit_lines.get(r_key, set()))
        cs = sorted(cases_for_routine.get(r_key, set()))
        is_compiled = span.file in compiled_files or n_inst > 0
        cov_status = (
            "executed" if n_hit > 0 else _zero_status(is_compiled, n_inst)
        )
        if executed_only and n_hit == 0:
            continue
        status_counts[cov_status] += 1
        rows_out.append(
            _format_tsv_row(
                span.file,
                span.routine,
                span.routine_key,
                span.module,
                cov_status,
                n_inst,
                n_hit,
                cs,
            )
        )
        total_lines += n_inst
        total_exec += n_hit
        if n_hit > 0:
            routines_exec += 1
            if span.file.endswith((".dek", ".inc", ".incl")):
                dek_inc_routines_exec += 1
            elif span.file.endswith((".fypp", ".fpp")):
                fypp_routines_exec += 1

    for r_key in sorted(
        forum_meta,
        key=lambda k: (
            str(forum_meta[k]["file"]),
            int(forum_meta[k].get("first", 0)),
            str(forum_meta[k]["routine"]),
        ),
    ):
        meta = forum_meta[r_key]
        n_inst = len(forum_inst.get(r_key, set()))
        n_hit = len(forum_hit.get(r_key, set()))
        cs = sorted(forum_cases.get(r_key, set()))
        cov_status = "executed" if n_hit > 0 else _zero_status(True, n_inst)
        if executed_only and n_hit == 0:
            continue
        status_counts[cov_status] += 1
        rows_out.append(
            _format_tsv_row(
                str(meta["file"]),
                str(meta["routine"]),
                str(meta.get("routine_key", r_key)),
                str(meta.get("module", "forum")),
                cov_status,
                n_inst,
                n_hit,
                cs,
            )
        )
        total_lines += n_inst
        total_exec += n_hit
        if n_hit > 0:
            forum_routines_exec += 1
            if str(meta["file"]).endswith((".fypp", ".fpp")):
                fypp_routines_exec += 1

    for f_key in sorted(
        frag_meta,
        key=lambda k: (
            str(frag_meta[k]["file"]),
            int(frag_meta[k].get("first", 0)),
            str(frag_meta[k]["routine"]),
        ),
    ):
        meta = frag_meta[f_key]
        n_inst = len(frag_inst.get(f_key, set()))
        n_hit = len(frag_hit.get(f_key, set()))
        cs = sorted(frag_cases.get(f_key, set()))
        cov_status = "executed" if n_hit > 0 else _zero_status(True, n_inst)
        if executed_only and n_hit == 0:
            continue
        status_counts[cov_status] += 1
        rows_out.append(
            _format_tsv_row(
                str(meta["file"]),
                str(meta["routine"]),
                str(meta.get("routine_key", f_key)),
                str(meta["module"]),
                cov_status,
                n_inst,
                n_hit,
                cs,
            )
        )
        total_lines += n_inst
        total_exec += n_hit
        if n_hit > 0:
            frag_exec += 1
            dek_inc_routines_exec += 1

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(rows_out) + "\n", encoding="utf-8")

    summary: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "complete": complete,
        "allow_incomplete": allow_incomplete,
        "expected_cases_count": len(expected_ids),
        "ok_cases_count": len(ok_cases),
        "cases_parsed": len(ok_cases),
        "cases_by_status": dict(sorted(cases_by_status.items())),
        "unexpected_cases": unexpected_cases,
        "caches_dirs": sorted_caches_dirs,
        "caches_dir_consistent": caches_dir_consistent,
        "cold_cache_cases": cold_cache_cases,
        "warm_cache_cases_count": warm_cache_cases_count,
        "cold_overlay_data_cache_cases": cold_ov_map,
        "cold_cache_covered": cold_cache_covered,
        "live_caches_checked": live_caches_checked,
        "live_overlay_caches_checked": live_overlay_caches_checked,
        "cases_missing_cache_provenance": cases_missing_cache_provenance,
        "non_ok_cache_creators": sorted_non_ok_creators,
        "unattributed_cache_files": unattributed_cache_files,
        "unattributed_overlay_cache_files": unattributed_ov_cache_files,
        "cache_provenance_clean": cache_provenance_clean,
        "rows_written": len(rows_out) - 1,
        "rows_by_coverage_status": dict(sorted(status_counts.items())),
        "routines_executed": routines_exec,
        "forum_routines_executed": forum_routines_exec,
        "included_fragments_executed": frag_exec,
        "lines_instrumented": total_lines,
        "lines_executed": total_exec,
        "dek_inc_routines_executed": dek_inc_routines_exec,
        "fypp_routines_executed": fypp_routines_exec,
        "provenance": expected_prov,
    }
    summary_path = out_tsv.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to aggregate parsed per-case gcov JSON files."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--parsed-dir", type=pathlib.Path, default=_env_path("GCOV_PARSED")
    )
    ap.add_argument("--catalog", type=pathlib.Path, default=None)
    ap.add_argument(
        "--overlay-dir", type=pathlib.Path, default=_env_path("GCOV_OVERLAY")
    )
    ap.add_argument(
        "--caches-dir",
        type=pathlib.Path,
        default=_env_path("MESA_CACHES_DIR"),
        help="Optional live MESA_CACHES_DIR for end-state cache attribution.",
    )
    ap.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--build-catalog",
        action="store_true",
        help="Build _overlay_gcno_catalog.json before aggregating.",
    )
    ap.add_argument("--executed-only", action="store_true")
    ap.add_argument("--all-inventory", action="store_true")
    ap.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Allow partial TSV/summary before all manifest cases are ok.",
    )
    ns = ap.parse_args(argv)

    if ns.parsed_dir is None:
        ap.error("--parsed-dir or $GCOV_PARSED is required")
    parsed_dir: pathlib.Path = ns.parsed_dir
    catalog = ns.catalog or (parsed_dir / "_overlay_gcno_catalog.json")
    if ns.build_catalog:
        if ns.overlay_dir is None:
            ap.error(
                "--overlay-dir or $GCOV_OVERLAY is required "
                "with --build-catalog"
            )
        overlay_dir: pathlib.Path = ns.overlay_dir
        mapper = InventoryMapper(ns.repo_root)
        build_overlay_catalog(overlay_dir, catalog, mapper)

    summary = aggregate_parsed_cases(
        parsed_dir,
        catalog,
        ns.out,
        executed_only=ns.executed_only,
        all_inventory=ns.all_inventory,
        allow_incomplete=ns.allow_incomplete,
        overlay_dir=ns.overlay_dir,
        caches_dir=ns.caches_dir,
        manifest_path=ns.manifest,
        repo_root=ns.repo_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
