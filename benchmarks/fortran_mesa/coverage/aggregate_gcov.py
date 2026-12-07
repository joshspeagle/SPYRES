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
import json
import os
import pathlib
import subprocess
import sys
import tempfile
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

TSV_HEADER = (
    "file\troutine\troutine_key\tmodule\tlines\tlines_executed\t"
    "pct_executed\tcases_count\tcases"
)
GCOV_JSON_FLAG = "--json-format"
GCOV_CHUNK_SIZE = 40
_INCLUDE_SUBDIRS = ("public", "private", "job", "other", "defaults")
_FORTRAN_PRIMARY_SUFFIXES = (".f90", ".F90", ".f", ".fypp", ".fpp")


def _env_path(var_name: str) -> pathlib.Path | None:
    """Return a Path from non-empty environment variable ``var_name``."""
    val = os.environ.get(var_name, "").strip()
    return pathlib.Path(val) if val else None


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
        inv = routine_inventory.load_inventory(
            repo_root / routine_inventory.INVENTORY_RELPATH
        )
        manifest = port_manifest.load_port_manifest_from_repo(repo_root)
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
        if rel is not None and (overlay_dir / rel).is_file():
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
    """Locate MESA SDK ``gcov`` executable."""
    sdk = os.environ.get("MESASDK_ROOT", "").strip()
    if sdk:
        cand = pathlib.Path(sdk) / "bin" / "gcov"
        if cand.is_file():
            return str(cand)
    return "gcov"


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


def extract_gcov_coverage(
    docs: list[dict[str, Any]],
    mapper: InventoryMapper,
    overlay_dir: pathlib.Path,
    case_work_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Map ``gcov`` JSON documents onto routine spans and include files."""
    ofiles_path = overlay_dir / "adipls" / "adipack.c" / "gensr" / "ofiles.c.f"
    ofiles_lines = (
        len(
            ofiles_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()
        )
        if ofiles_path.is_file()
        else None
    )

    inst_by_routine: dict[str, set[int]] = collections.defaultdict(set)
    hit_by_routine: dict[str, set[int]] = collections.defaultdict(set)
    zero_inc_inst: dict[str, set[int]] = collections.defaultdict(set)
    zero_inc_hit: dict[str, set[int]] = collections.defaultdict(set)
    zero_inc_hosts: dict[str, set[str]] = collections.defaultdict(set)
    unresolved_files: set[str] = set()

    for doc in docs:
        cwd = str(doc.get("current_working_directory", ""))
        files_list = doc.get("files", [])
        primary_up_path: str | None = None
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
                    primary_up_path = resolved
                    break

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
                if raw_file and not raw_file.startswith("/usr/"):
                    joined = os.path.normpath(os.path.join(cwd, raw_file))
                    ov_str = str(overlay_dir)
                    if joined.startswith(
                        ov_str + "/"
                    ) and not joined.startswith(ov_str + "/forum/"):
                        unresolved_files.add(joined[len(ov_str) + 1 :])
                continue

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
            "instrumented_lines": sorted(inst_set),
            "hit_lines": sorted(hit_set),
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
        "routines": routines_out,
        "zero_routine_includes": zero_inc_out,
        "unresolved_overlay_files": sorted(unresolved_files),
    }


def build_overlay_catalog(
    overlay_dir: pathlib.Path,
    out_path: pathlib.Path,
    mapper: InventoryMapper,
    gcov_bin: str | None = None,
) -> dict[str, Any]:
    """Scan all ``.gcno`` files in ``overlay_dir`` and write base catalog."""
    gcov_exe = gcov_bin or find_gcov_bin()
    gcnos = sorted(overlay_dir.rglob("*.gcno"))
    pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = [
        (p, None) for p in gcnos
    ]
    docs = run_gcov_staged(pairs, gcov_exe)
    mapped = extract_gcov_coverage(docs, mapper, overlay_dir, None)
    # Catalog keeps instrumented line sets; drop per-run empty hit_lines.
    cat_routines: dict[str, dict[str, Any]] = {}
    for r_key, rec in mapped["routines"].items():
        cat_routines[r_key] = {
            "file": rec["file"],
            "routine": rec["routine"],
            "module": rec["module"],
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
        "schema_version": 1,
        "gcno_count": len(gcnos),
        "routines_count": len(cat_routines),
        "routines": cat_routines,
        "zero_routine_includes": cat_includes,
        "unresolved_overlay_files": mapped["unresolved_overlay_files"],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8"
    )
    return payload


def aggregate_parsed_cases(
    parsed_dir: pathlib.Path,
    catalog_path: pathlib.Path | None,
    out_tsv: pathlib.Path,
    *,
    executed_only: bool = False,
    all_inventory: bool = False,
    repo_root: pathlib.Path = REPO_ROOT,
) -> dict[str, Any]:
    """Merge ``_overlay_gcno_catalog.json`` and per-case JSONs into TSV."""
    mapper = InventoryMapper(repo_root)
    inst_lines: dict[str, set[int]] = collections.defaultdict(set)
    hit_lines: dict[str, set[int]] = collections.defaultdict(set)
    cases_for_routine: dict[str, set[str]] = collections.defaultdict(set)

    if all_inventory:
        for r_key in mapper.routines_by_key:
            inst_lines.setdefault(r_key, set())

    if catalog_path is not None and catalog_path.is_file():
        cat = json.loads(catalog_path.read_text(encoding="utf-8"))
        for r_key, rec in cat.get("routines", {}).items():
            inst_lines[r_key].update(int(x) for x in rec["instrumented_lines"])

    case_files = sorted(
        p for p in parsed_dir.glob("*.json") if not p.name.startswith("_")
    )
    for cf in case_files:
        data = json.loads(cf.read_text(encoding="utf-8"))
        case_id = str(data.get("case_id", cf.stem.replace("__", "/", 1)))
        for r_key, rec in data.get("routines", {}).items():
            inst_lines[r_key].update(
                int(x) for x in rec.get("instrumented_lines", [])
            )
            hits = [int(x) for x in rec.get("hit_lines", [])]
            if hits:
                hit_lines[r_key].update(hits)
                cases_for_routine[r_key].add(case_id)

    rows_out: list[str] = [TSV_HEADER]
    total_lines = 0
    total_exec = 0
    routines_exec = 0
    dek_inc_routines_exec = 0
    fypp_routines_exec = 0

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
        if executed_only and n_hit == 0:
            continue
        pct = round(100.0 * n_hit / n_inst, 2) if n_inst else 0.0
        cases_str = ",".join(cs) if cs else "-"
        rows_out.append(
            f"{span.file}\t{span.routine}\t{span.routine_key}\t{span.module}\t"
            f"{n_inst}\t{n_hit}\t{pct:.2f}\t{len(cs)}\t{cases_str}"
        )
        total_lines += n_inst
        total_exec += n_hit
        if n_hit > 0:
            routines_exec += 1
            if span.file.endswith((".dek", ".inc", ".incl")):
                dek_inc_routines_exec += 1
            elif span.file.endswith((".fypp", ".fpp")):
                fypp_routines_exec += 1

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(rows_out) + "\n", encoding="utf-8")

    return {
        "cases_parsed": len(case_files),
        "rows_written": len(rows_out) - 1,
        "routines_executed": routines_exec,
        "lines_instrumented": total_lines,
        "lines_executed": total_exec,
        "dek_inc_routines_executed": dek_inc_routines_exec,
        "fypp_routines_executed": fypp_routines_exec,
    }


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
    ap.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument(
        "--build-catalog",
        action="store_true",
        help="Build _overlay_gcno_catalog.json before aggregating.",
    )
    ap.add_argument("--executed-only", action="store_true")
    ap.add_argument("--all-inventory", action="store_true")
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
        repo_root=ns.repo_root,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
